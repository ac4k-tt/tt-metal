# SPDX-License-Identifier: Apache-2.0
"""Collectives for the model's folded DP4 x TP8 mesh. No TTNN operation overrides."""

from math import prod
from pathlib import Path
from types import MethodType

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import ccl_lean

from ..fabric_compat import mesh_args
from ..galaxy_topology import routed_num_links

_GATHER = Path(__file__).resolve().with_name("gather.cpp")


class GatherPlan:
    """Fixed peer endpoints and reusable enter/leave counters, one worker per rail."""

    def __init__(self, mesh, axis):
        if tuple(mesh.shape) != (4, 8) or axis not in (0, 1):
            raise ValueError("AC4K routed gather needs the DP4 x TP8 model mesh")
        self.ranks = mesh.shape[axis]
        self.workers = [ttnn.CoreCoord(i, 0) for i in range(routed_num_links(mesh, axis))]
        self.grid = ttnn.CoreRangeSet({ttnn.CoreRange(self.workers[0], self.workers[-1])})
        self.fences = [ttnn.create_global_semaphore(mesh, self.grid, 0) for _ in range(2)]
        ttnn.synchronize_device(mesh)
        self.words = [ttnn.get_global_semaphore_address(sem) for sem in self.fences]
        self.routes = []
        resolve = ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core
        for group in range(mesh.shape[1 - axis]):
            coords = [
                ttnn.MeshCoordinate(group, i) if axis else ttnn.MeshCoordinate(i, group) for i in range(self.ranks)
            ]
            nodes = [mesh.get_fabric_node_id(coord) for coord in coords]
            for rank, (coord, src) in enumerate(zip(coords, nodes, strict=True)):
                # The Fabric helper opens one connection per *direction*. All destinations
                # reached through that port share the sender, with individual packet headers.
                heads, slots = {}, []
                for q, dst in enumerate(nodes):
                    if q == rank:
                        slots.append(0)
                        continue
                    direction = ttnn.get_eth_forwarding_direction(*mesh_args(ttnn, mesh), src, dst)
                    if direction is None:
                        raise ValueError(f"No gather route from {src} to {dst}")
                    heads.setdefault(direction, dst)
                    slots.append(list(heads).index(direction))
                args = []
                for worker in self.workers:
                    peer_args = []
                    for dst, node, slot in zip(coords, nodes, slots, strict=True):
                        point = resolve(mesh, dst, worker)
                        peer_args.extend((int(node.chip_id), int(node.mesh_id), slot, point.x, point.y))
                    args.append(peer_args)
                self.routes.append((coord, src, rank, list(heads.values()), args))

    def run(self, mesh, tensor, output, pages, inner, page_bytes, widen):
        packet = min(8192, ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64
        if not packet or not page_bytes or not pages:
            raise ValueError("Empty input or no usable gather packet")
        cb = ttnn.CBDescriptor(
            total_size=packet,
            core_ranges=self.grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=packet)],
        )
        accessors = [v for t in (tensor, output) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        program = ttnn.MeshProgramDescriptor()
        for coord, src, rank, heads, args in self.routes:
            kernels = []
            for link, worker in enumerate(self.workers):
                rt = ttnn.RuntimeArgs()
                rt[worker.x][worker.y] = [
                    tensor.buffer_address(),
                    output.buffer_address(),
                    rank,
                    link,
                    *self.words,
                    *args[link],
                ]
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(_GATHER),
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=ttnn.CoreRangeSet({ttnn.CoreRange(worker, worker)}),
                        compile_time_args=[
                            self.ranks,
                            len(heads),
                            len(args),
                            pages,
                            inner,
                            page_bytes,
                            packet,
                            int(widen),
                            *accessors,
                        ],
                        runtime_args=rt,
                        config=ttnn.WriterConfigDescriptor(),
                    )
                )
            desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=[cb], semaphores=[])
            for link, worker in enumerate(self.workers):
                fabric = ttnn.setup_routing_plane_connection(
                    *mesh_args(ttnn, mesh), src, heads, [link] * len(heads), desc, link, worker
                )
                desc.kernels[link].runtime_args[worker.x][worker.y].extend(fabric)
            program[ttnn.MeshCoordinateRange(coord, coord)] = desc
        ttnn.generic_op([tensor, output], program)
        return output


def _plan(mesh, axis):
    if not hasattr(mesh, "_ac4k_gather_plans"):
        mesh._ac4k_gather_plans = {}
    plans = mesh._ac4k_gather_plans
    if axis not in plans:
        plans[axis] = GatherPlan(mesh, axis)
    return plans[axis]


def _page_geometry(tensor, dim):
    """Map a gather to contiguous tile or row pages. Partial pages need logical concatenation."""
    shape = list(tensor.padded_shape)
    if tensor.layout == ttnn.TILE_LAYOUT and len(shape) < 2:
        raise ValueError("A tiled gather needs at least two dimensions")
    if tensor.layout == ttnn.TILE_LAYOUT:
        tile = tuple(tensor.get_tile().tile_shape)
        if tile != (32, 32):
            raise ValueError(f"Unsupported gather tile {tile}")
        shape[-2] //= 32
        shape[-1] //= 32
        size = ttnn.tile_size(tensor.dtype)
        repack = tensor.shape[dim] != tensor.padded_shape[dim]
        return prod(shape), prod(shape[dim:]), size, False, repack
    size = shape.pop() * tensor.element_size()
    widen = dim == len(shape)
    return prod(shape), prod(shape[dim:]), size, widen, widen and size % 64 != 0


def gather(tensor, *, dim, cluster_axis, memory_config=None):
    """Gather in logical rank order, using addressed sends even across a row boundary."""
    mesh = tensor.device()
    if not -len(tensor.shape) <= dim < len(tensor.shape):
        raise ValueError(f"Invalid gather dimension {dim}")
    dim %= len(tensor.shape)
    mem = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if tensor.is_sharded():
        tensor = ttnn.to_memory_config(tensor, ttnn.DRAM_MEMORY_CONFIG)
    if mem.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        result = gather(tensor, dim=dim, cluster_axis=cluster_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.to_memory_config(result, mem)
    plan = _plan(mesh, cluster_axis)
    pages, inner, size, widen, repack = _page_geometry(tensor, dim)
    if repack:
        # Stack whole shards on an unpadded outer dimension. Concatenation must
        # consume only logical values (e.g. a two-element embedding or mask).
        # TTNN's padded concat uses untilization, which requires BF16 for BFP tiles.
        bfp = tensor.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b)
        source = ttnn.typecast(tensor, ttnn.bfloat16) if bfp else tensor
        expanded = ttnn.unsqueeze_to_4D(source) if len(source.shape) < 3 else source
        stacked = gather(expanded, dim=0, cluster_axis=cluster_axis, memory_config=mem)
        chunks = ttnn.split(stacked, int(expanded.shape[0]), dim=0, memory_config=mem)
        out = ttnn.concat(chunks, dim=dim + len(expanded.shape) - len(tensor.shape), memory_config=mem)
        if len(tensor.shape) != len(expanded.shape):
            out = ttnn.reshape(out, list(out.shape)[-len(tensor.shape) :])
        return ttnn.typecast(out, tensor.dtype) if bfp else out
    shape = list(tensor.shape)
    shape[dim] *= plan.ranks
    output = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), tensor.dtype, tensor.layout, mesh, mem)
    # A wider row has the same number of pages. Every other layout must
    # hold one complete input page sequence for each participant.
    actual_pages, _, actual_size, _, _ = _page_geometry(output, dim)
    if actual_pages != (pages if widen else pages * plan.ranks) or actual_size != (
        size * plan.ranks if widen else size
    ):
        raise ValueError("Unexpected padding for AC4K gather output")
    plan.run(mesh, tensor, output, pages, inner, size, widen)
    placements = list(tensor.tensor_topology().placements())
    if len(placements) == 2:
        placements[cluster_axis] = ttnn.PlacementReplicate()
        output.update_tensor_topology(
            ttnn.TensorTopology(ttnn.MeshShape(*mesh.shape), placements, tensor.device_coords())
        )
    return output


def _allgather(self, tensor, ccl_manager, memory_config=None, axis=0, dim=3, linear=False, lean_ag=False):
    return gather(tensor, dim=dim, cluster_axis=axis, memory_config=memory_config)


def _allreduce(self, tensor, ccl_manager, memory_config=None, pad_size=None, axis=0):
    mem = memory_config or ttnn.DRAM_MEMORY_CONFIG
    padded = pad_size and tensor.shape[-2] >= 32
    if padded:
        inp = tensor
        tensor = ttnn.pad(inp, [(0, 0), (0, 0), (0, 0), (0, pad_size)], 0)
        inp.deallocate(True)
    if getattr(self, "_dsv41_lean", False):
        scattered = ccl_lean.reduce_scatter_lean(tensor, ccl_manager, cluster_axis=axis, memory_config=mem)
    else:
        scattered = ttnn.experimental.reduce_scatter_minimal_async(
            tensor,
            dim=3,
            multi_device_global_semaphore=ccl_manager.get_rs_ping_pong_semaphore(),
            num_links=ccl_manager.num_links,
            memory_config=mem,
            topology=ccl_manager.topology,
            cluster_axis=axis,
            barrier_semaphore=ccl_manager.get_barrier_semaphore(),
        )
    tensor.deallocate(True)
    output = gather(scattered, dim=3, cluster_axis=axis, memory_config=mem)
    scattered.deallocate(True)
    if padded:
        trimmed = output[:, :, :, :-pad_size]
        output.deallocate(True)
        return trimmed
    return output


def two_row_collectives(config, mesh):
    """Configure this model instance only. Initialize peer state before trace capture."""
    for axis in (0, 1):
        _plan(mesh, axis)
    config.allgather = MethodType(_allgather, config)
    config.allreduce = MethodType(_allreduce, config)
    return config
