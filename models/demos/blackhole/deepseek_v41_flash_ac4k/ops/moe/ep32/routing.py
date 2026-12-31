# SPDX-License-Identifier: Apache-2.0
"""Exact top-six routing on a physical 8 by 4 Galaxy with no ETP slices."""

from typing import NamedTuple

import torch

import ttnn

from ...buffers import circular_buffer
from .. import ep32_down_return
from ..ep32_down_return.workspace import workspace
from ..prefill_mesh.router import _bits, _program
from . import activation, panels, return_path
from .program import DIR, DRAM, buffer, dispatch, run
from .projection import BF8, BF16, F32, U32, experts, project, project_rows

TOP = 6
HIDDEN = 5120
LOCAL = 12
RANKS = 32
EXPERTS = 384
STRIPE = 128
GROUP = 8


def rank_ids(mesh):
    rows, cols = tuple(mesh.shape)
    host = torch.arange(rows * cols, dtype=torch.int32).reshape(rows, cols, 1, 1).expand(rows, cols, 1, 16)
    return ttnn.from_torch(
        host.contiguous(),
        dtype=U32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=DRAM,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=(0, 1)),
    )


def top6(x, gate, bias, cutoff, scale):
    mesh = x.device()
    m = int(x.shape[-2])
    if m not in (32, 64, 96, 128) or x.dtype != BF16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError("Expected a 32..128-row BF16 hidden stripe")
    scores, ids = (buffer(mesh, (m, 1, 1, 6), dtype) for dtype in (BF16, ttnn.uint16))
    tensors = [x, gate, bias, scores, ids]
    shift, gain = _bits(cutoff), _bits(scale)
    dispatch(("router", m, shift, gain), tensors, 2, lambda: _program(mesh, m // 32, tensors, shift, gain))
    return ids, scores


class LastStripe(NamedTuple):
    """Read the shifted end count in the second word of a stripe's control page."""

    control: ttnn.Tensor


def tokens(ids, scores, valid):
    mesh = ids.device()
    m = int(ids.shape[0]) * int(ids.shape[2])
    meta = buffer(mesh, (1, 1, m, 16), U32)
    last = isinstance(valid, LastStripe)
    limits = valid.control if last else valid
    run("routes", [ids, scores, limits, meta], [m, int(last)], [(0, 4, 64, U32)], grid=(8, 4), compute=False)
    return meta


def _packet_ring(mesh):
    """The CQ serializes layer groups. The full-mesh gather returns both counters to zero."""
    cache = workspace(mesh)
    if cache.ring is None:
        rows, columns = tuple(mesh.shape)
        coords = [ttnn.MeshCoordinate(row, col) for row in range(rows) for col in range(columns)]
        topology = ttnn.TensorTopology(
            ttnn.MeshShape(rows, columns), [ttnn.PlacementShard(2), ttnn.PlacementShard(2)], coords
        )
        size = mesh.compute_with_storage_grid_size()
        workers = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(size.x - 1, size.y - 1))])
        ready, valid = (ttnn.create_global_semaphore(mesh, workers, 0, ttnn.BufferType.L1_SMALL) for _ in range(2))
        ttnn.synchronize_device(mesh)
        cache.ring = topology, ready, valid
    return cache.ring


def gather(t):
    mesh = t.device()
    if (
        t.layout == ttnn.ROW_MAJOR_LAYOUT
        and t.dtype in (U32, ttnn.uint8)
        and tuple(mesh.shape) == (8, 4)
        and return_path.supported()
    ):
        # Only the private packets from pack/scatter have this topology.
        # generic_op sees the allocation, but cannot infer the owning ranks.
        topology, ready, valid = _packet_ring(mesh)
        t.update_tensor_topology(topology)
        shape = list(t.shape)
        shape[2] *= RANKS
        out = buffer(mesh, tuple(shape), t.dtype)
        return ttnn.experimental.high_bw_all_gather(
            t,
            2,
            out,
            cluster_axis=None,
            num_links=2,
            full_mesh_outer_axis=0,
            ready_semaphore=ready,
            data_valid_semaphore=valid,
        )
    for axis in (1, 0):
        if t.device().shape[axis] > 1:
            t = ttnn.all_gather(t, dim=2, cluster_axis=axis, memory_config=DRAM)
    return t


def _segments(tensors, workers, rows, capacity, staged, local):
    mesh = tensors[0].device()
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, workers // 8 - 1))])
    rt = ttnn.RuntimeArgs()
    common = [t.buffer_address() for t in tensors]
    for worker in range(workers):
        y, x = divmod(worker, 8)
        rt[x][y] = [worker]
        core = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        common.append(core.x + (core.y << 8))
    ct = [workers, rows, *(n for t in tensors for n in ttnn.TensorAccessorArgs(t).get_compile_time_args())]
    head = 28 + 2 * workers if staged else 2 + workers
    cb = circular_buffer(grid, 0, head + 2 * (rows // workers) + capacity // 16, 64, U32)
    sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(3)]
    defines = [("EP32_EXPERTS", str(local))]
    if staged:
        defines.append(("TEMPORARY_EXPERTS", str(panels.COUNT)))
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(DIR / "plan_read.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        common_runtime_args=common,
        runtime_args=rt,
        compile_time_args=ct,
        config=ttnn.ReaderConfigDescriptor(),
        defines=defines,
    )
    return ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=sem)


def plan(all_routes, ranks, chosen=None, *, local=LOCAL):
    """At most six choices per token and one partial tile per internal expert boundary."""
    m = int(all_routes.shape[-2])
    if m % 32 or m > GROUP * STRIPE * RANKS:
        raise ValueError("EP32 route plan exceeds the stripe geometry")
    count = panels.COUNT if chosen is not None else 0
    if local not in (LOCAL, LOCAL + 1) or (count and local != LOCAL):
        raise ValueError("Unsupported EP32 record layout for this expert table")
    capacity = m * TOP + (local + count - 1) * 32
    mesh = all_routes.device()
    ends = buffer(mesh, (1, 32 if count else 16), U32)
    indices = buffer(mesh, (capacity // 32, 32), U32)
    returns = buffer(mesh, (m, 16), U32)
    workers = 64 if m % 64 == 0 else 32
    io = [all_routes, ranks, ends, indices, returns]
    if count:
        io.append(chosen)
    dispatch(("segments", workers, m, count, local), io, 1, lambda: _segments(io, workers, m, capacity, count, local))
    return ends, indices, returns


def weighted_sum(y, returns):
    """Weight the contributions of local experts in FP32 on each expert owner."""
    m = int(returns.shape[-2])
    out = buffer(y.device(), (1, 1, m, HIDDEN), F32, True)
    run(
        "combine",
        [y, returns, out],
        [m, 0],
        [(0, 12, 4096, F32), (1, 4, 64, U32), (16, 4, 4096, F32)],
        unpack=(0,),
        fidelity="HiFi4",
    )
    return out


def to_owners(partials, rows):
    """Transpose the origin/owner axes. No FP32 row crosses a BF16 conversion on the way."""
    mesh = partials.device()
    for axis in (0, 1):
        if mesh.shape[axis] > 1:
            partials = ttnn.experimental.all_to_all_async_generic(
                partials, in_dim=1, out_dim=2, cluster_axis=axis, num_links=2, memory_config=DRAM
            )
    if tuple(partials.shape) != (1, mesh.shape[0] * mesh.shape[1], rows, HIDDEN):
        raise RuntimeError(f"Invalid EP32 return shape {partials.shape}")
    return partials


def finish(partials):
    """Reduce all chip contributions in SFPU FP32, then convert at the model's routed-output boundary."""
    mesh = partials.device()
    ranks, rows = map(int, tuple(partials.shape)[1:3])
    out = buffer(mesh, (1, 1, rows, HIDDEN), BF16)
    run(
        "combine",
        [partials, partials, out],
        [rows, ranks],
        [(0, 64, 4096, F32), (1, 4, 64, U32), (16, 4, 2048, BF16)],
        unpack=(0,),
        fidelity="HiFi4",
    )
    return ttnn.to_layout(out, ttnn.TILE_LAYOUT, memory_config=DRAM)


def fused_exchange(x, local_routes, ranks, weights, config):
    """Use one placement for both projections. All routes can change on replay."""
    table = gather(activation.pack(x, local_routes))
    selectors = table if config.dense_layout else activation.headers(table)
    placement = ep32_down_return.prepare_layout(selectors, ranks, config, experts_per_rank=int(weights[0].shape[1]))
    del selectors
    # Reserve the longer-lived activation first to preserve the contiguous
    # region that the gathered input will return to the device allocator.
    middle = buffer(x.device(), (1, 1, placement.indices.shape[0] * 32, 2304), BF8, True)
    packed = ep32_down_return.gather_activations(table, placement.ends, placement.indices)
    del table
    project(packed, placement.ends, weights[0], False, target_buffer=middle)
    ttnn.deallocate(packed)
    inbox, result = ep32_down_return.allocate_outputs(placement)
    ep32_down_return.down_return(middle, weights[1], placement, inbox, result)
    ttnn.deallocate(middle)
    return ttnn.to_layout(result, ttnn.TILE_LAYOUT, memory_config=DRAM)


def exchange(x, local_routes, ranks, weights, *, staged=None):
    """Collect activation bytes and routing once, then consume the joint expert matrix in 512-row returns."""
    rows = int(x.shape[2])
    local = int(weights[0].shape[1])
    if rows >= STRIPE and return_path.supported():
        table = gather(activation.pack(x, local_routes))
        metadata = activation.headers(table)
        if staged is not None:
            staged.bind(metadata, weights, gather)
            ends, indices, back = plan(metadata, ranks, staged.ids)
        else:
            ends, indices, back = plan(metadata, ranks, local=local)
        # Allocate the smaller, longer-lived intermediate first. Otherwise
        # it separates the released input from the space needed by Down.
        middle = buffer(x.device(), (1, 1, indices.shape[0] * 32, 2304), BF8, True)
        packed = activation.place(table, ends, indices)
        del table
        y = project_rows(packed, ends, weights, staged.tiles if staged is not None else None, intermediate=middle)
        # The sparse return uses the owner masks from the plan for both
        # physical records and temporary panels. Only the latter move weights.
        mapped = staged is not None or local != LOCAL
        return return_path.combine(y, back, metadata, rows, local_panels=mapped)
    metadata = gather(local_routes)
    ends, indices, back = plan(metadata, ranks, local=local)
    table = gather(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM))
    y = experts(table, ends, indices, weights)
    return finish(to_owners(weighted_sum(y, back), rows))


def route(x, ids, scores, valid, ranks, weights):
    return exchange(x, tokens(ids, scores, valid), ranks, weights)
