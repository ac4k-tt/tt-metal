# SPDX-License-Identifier: Apache-2.0
"""Sparse routing between the four endpoints of each logical Galaxy lane."""

from pathlib import Path

import ttnn

from ...fabric_compat import mesh_args
from ..buffers import circular_buffer

_KERNELS = Path(__file__).resolve().with_name("decode_kernels")


def _range(start, end=None):
    return ttnn.CoreRangeSet({ttnn.CoreRange(start, end or start)})


def _accessors(*tensors):
    return [v for t in tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


class _Endpoints:
    """One routing-plane connection per first hop and link. State belongs to the ordered scratch buffers."""

    def __init__(self, mesh, buffers, links):
        if tuple(mesh.shape) != (4, 8) or links not in (1, 2):
            raise ValueError("decode requires four logical groups of eight lanes and one or two links")
        packet = min(10240, ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64
        if not packet:
            raise ValueError("decode needs at least one aligned fabric payload")
        _, ids, scores = buffers.tt_dispatch_output_tensors
        (drain,) = ttnn.corerange_to_cores(ids.memory_config().shard_spec.grid, row_wise=True)
        if ids.memory_config() != scores.memory_config() or ids.memory_config().buffer_type != ttnn.BufferType.L1:
            raise ValueError("dispatch metadata must share a single L1 drain")
        self.workers = [ttnn.CoreCoord(x, 8) for x in range(links)]
        self.grid = _range(self.workers[0], self.workers[-1])
        self.sync = [ttnn.create_global_semaphore(mesh, self.grid, 0) for _ in range(5)]
        addresses = [ttnn.get_global_semaphore_address(s) for s in self.sync]
        self.fabric = mesh_args(ttnn, mesh)
        self.mesh = mesh
        self.plans = []
        resolve = ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core
        for lane in range(8):
            coords = [ttnn.MeshCoordinate(group, lane) for group in range(4)]
            nodes = [mesh.get_fabric_node_id(c) for c in coords]
            for group, (coord, src) in enumerate(zip(coords, nodes)):
                heads, slots, directions = [], [], {}
                for q, node in enumerate(nodes):
                    if q == group:
                        slots.append(0)
                        continue
                    direction = ttnn.get_eth_forwarding_direction(*self.fabric, src, node)
                    if direction not in directions:
                        directions[direction] = len(heads)
                        heads.append(node)
                    if not set(range(links)).issubset(ttnn.get_forwarding_link_indices(*self.fabric, src, node)):
                        raise ValueError("missing forwarding link on the decode route")
                    slots.append(directions[direction])
                args = []
                for w in self.workers:
                    row = [group * 8 + lane, *addresses]
                    for dest, node, slot in zip(coords, nodes, slots):
                        p = resolve(mesh, dest, w)
                        d = resolve(mesh, dest, drain)
                        row.extend([int(node.chip_id), int(node.mesh_id), slot, p.x, p.y, d.x, d.y])
                    row.append(packet)
                    args.append(row)
                self.plans.append((coord, src, heads, args))
        ttnn.synchronize_device(mesh)

    def run(self, name, tensors, ct, common, cbs, *, build_local=None, semaphores=(), defines=()):
        mp = ttnn.MeshProgramDescriptor()
        for coord, src, heads, args in self.plans:
            descriptors = build_local(args[0][0]) if build_local else []
            first = len(descriptors)
            for i, worker in enumerate(self.workers):
                rt = ttnn.RuntimeArgs()
                rt[worker.x][worker.y] = args[i].copy()
                descriptors.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(_KERNELS / name),
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=_range(worker),
                        compile_time_args=[i, len(self.workers), len(heads), *ct],
                        common_runtime_args=common,
                        defines=list(defines),
                        runtime_args=rt,
                        config=ttnn.WriterConfigDescriptor(),
                    )
                )
            program = ttnn.ProgramDescriptor(kernels=descriptors, cbs=cbs, semaphores=list(semaphores))
            for i, worker in enumerate(self.workers):
                fabric = ttnn.setup_routing_plane_connection(
                    *self.fabric, src, heads, [i] * len(heads), program, first + i, worker
                )
                program.kernels[first + i].runtime_args[worker.x][worker.y].extend(fabric)
            mp[ttnn.MeshCoordinateRange(coord, coord)] = program
        ttnn.generic_op(tensors, mp)


def _endpoints(mesh, buffers, links):
    cache = buffers.__dict__.setdefault("_decode_endpoints", {})
    if links not in cache:
        cache[links] = _Endpoints(mesh, buffers, links)
    return cache[links]


def dispatch(x, indices, scores, mapping, buffers, *, axis=0, links=1, draft_slots=None):
    """Fill the persistent sparse and metadata tensors. Single-lane diagnostics use the stock 1D CCL."""
    mesh = x.device()
    if tuple(mesh.shape) != (4, 8):
        return ttnn.experimental.all_to_all_dispatch_metadata(
            x,
            indices,
            scores,
            mapping,
            cluster_axis=axis,
            num_links=links,
            dispatch_algorithm=ttnn.DispatchAlgorithm.SPARSE_UNICAST,
            drain_sync_tilizer_core=None,
            output_tensors=buffers.tt_dispatch_output_tensors,
            cross_device_semaphore=buffers.dispatch_global_semaphore,
        )
    sparse, ids, weights = buffers.tt_dispatch_output_tensors
    rows = int(sparse.shape[-2]) // 4
    k, experts = int(indices.shape[-1]), int(mapping.shape[-1])
    if (
        axis != 0
        or not 0 < k <= 8
        or not 0 < rows <= 32
        or any(t.layout != ttnn.ROW_MAJOR_LAYOUT for t in (x, indices, scores, mapping))
        or x.volume() != rows * 5120
        or indices.volume() != rows * k
        or experts % 16
        or tuple(sparse.shape) != (1, 4 * rows, 5120)
        or tuple(ids.shape) != (1, 4 * rows, k)
        or tuple(weights.shape) != tuple(ids.shape)
        or tuple(scores.shape) != tuple(indices.shape)
        or int(mapping.shape[0]) != 32
        or int(x.shape[-1]) != 5120
        or x.dtype != ttnn.bfloat16
        or scores.dtype != ttnn.bfloat16
        or indices.dtype != ttnn.uint16
        or mapping.dtype != ttnn.uint16
    ):
        raise ValueError("expected BF16 [T,5120], UINT16/BF16 [T,K] and UINT16 [32,E] routing")
    plan = _endpoints(mesh, buffers, links)
    tensors = [x, indices, scores, mapping, sparse, ids, weights]
    size = 10240 + 2 * experts + 64
    if draft_slots is not None:
        out = buffers.tt_combine_output
        if (
            (rows, k, experts) not in ((10, 3, 128), (20, 3, 128))
            or tuple(draft_slots.shape) != (1, 32)
            or draft_slots.dtype != ttnn.int32
            or tuple(out.shape) != (k, rows, 5120)
            or out.dtype != ttnn.bfloat16
            or any(
                t.layout != ttnn.ROW_MAJOR_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                for t in (out, draft_slots)
            )
        ):
            raise ValueError("expected one Verify activity page and five Draft rows per slot")
        tensors.extend((draft_slots, out))
        size += 128 + 10240
    plan.run(
        "dispatch.cpp",
        tensors,
        [rows, k, experts, *_accessors(*tensors[:5], *tensors[7:])],
        [t.buffer_address() for t in tensors],
        [circular_buffer(plan.grid, 0, 1, size, ttnn.uint32)],
        defines=[("DRAFT_SLOTS", str(rows // 5))] if draft_slots is not None else [],
    )
    return sparse, ids, weights
