# SPDX-License-Identifier: Apache-2.0
"""Rank-ordered TP8 gathers for P on pairs of adjacent Blackhole Galaxy rows."""

from functools import lru_cache
from pathlib import Path

from .recursive_halving import direct_links

AXES = (1, 3, 4)
PORTS = 6
_KERNEL = Path(__file__).with_name("tp8_gather.cpp")

# Packet counts from the two-row TP8 gather. Include the full tile padding.
_BINS = (8, 16, 32, 64, 128, 256, 384, 512, 768, 1024)
_PAGES = {
    False: (6, 6, 6, 8, 18, 42, 60, 84, 120, 168),  # FP32
    True: (6, 6, 6, 10, 18, 42, 60, 84, 120, 168),  # BF16
}


def _profile(size, bf16):
    if not 0 < size <= 2 * 1024**2 or size % 64:
        raise ValueError("TP8 needs whole 64-byte units up to 2 MiB")
    if size > 1024**2:
        # 160 x 5120 BF16 per rank in the larger SP4 chunk. Keep the
        # packet within 8 KiB and the packet number within eight bits.
        pages, wave = (size + 8191) // 8192, False
    else:
        i = next(i for i, k in enumerate(_BINS) if size <= 1024 * k)
        pages = _PAGES[bf16][i]
        wave = i >= 3 and not (bf16 and i in (4, 9))
    return _packets(size, pages, wave)


def _packets(size, pages, wave):
    units, extra = divmod(size // 64, pages)
    return pages, (units + bool(extra)) * 64, extra or pages, wave


def _transfers(rank, p, wave):
    """Yield (stage, direction, source rank) on one rank."""
    start = (p // 2) % 3
    dirs = [(start + j) % 3 for j in range(3)]
    known = [rank]
    for j, d in enumerate(dirs):
        if wave:
            yield 0, d, rank
            yield 1, d, rank ^ AXES[dirs[j - 1]]
            if j == 0:
                yield 2, d, rank ^ 6 ^ AXES[d]
        else:
            for src in known:
                yield j, d, src
            known += [src ^ AXES[d] for src in known]


@lru_cache(maxsize=64)
def _schedule(pages, workers, wave):
    """Compile the packet DAG once on the host. No device-side route search.

    The arrival of each slot releases only the senders that need it. Sorting
    all ports and receivers by stage prevents cycles in the blocking waits.
    """
    sends = [[[] for _ in range(PORTS)] for _ in range(8)]
    recvs = [[[] for _ in range(workers)] for _ in range(8)]
    for p in range(pages):
        w = p % workers
        dependencies = {}
        arrivals = []
        for rank in range(8):
            for stage, d, src in _transfers(rank, p, wave):
                port = 2 * d + p % 2
                peer = rank ^ AXES[d]
                wait = src != rank
                if wait:
                    key = (rank, src)
                    dependencies[key] = 16 * dependencies.get(key, 0) + port + 1
                sends[rank][port].append((stage, p | src << 8 | src << 11 | int(wait) << 14))
                arrivals.append((stage, peer, src))
        for stage, rank, slot in arrivals:
            notify = dependencies.pop((rank, slot), 0)
            recvs[rank][w].append((stage, p | slot << 8 | notify << 12))
        assert not dependencies
    for group in (sends, recvs):
        for rank in group:
            for row in rank:
                row.sort(key=lambda op: op[0])
                row[:] = [word for _, word in row]
    return sends, recvs


def _topology(mesh):
    import ttnn

    if ttnn.get_fabric_config() != ttnn.FabricConfig.FABRIC_2D_TORUS_XY or tuple(mesh.shape) != (4, 8):
        raise ValueError("TP8 requires TORUS_XY and four logical TP8 groups")
    cached = getattr(mesh, "_ac4k_tp8_gather_routes", None)
    if cached is not None:
        return cached
    system = ttnn._ttnn.multi_device.SystemMeshDescriptor()
    if tuple(system.shape()) != (8, 4):
        raise ValueError("TP8 expects the 8-row, 4-column Galaxy")
    coords = [ttnn.MeshCoordinate(*divmod(i, 8)) for i in range(32)]
    nodes = [mesh.get_fabric_node_id(c) for c in coords]
    for i, (coord, src) in enumerate(zip(coords, nodes)):
        if mesh.get_device_id(coord) != system.get_device_id(ttnn.MeshCoordinate(*divmod(i, 4))):
            raise ValueError(f"TP8 rank {i} is outside row-major physical order")
        peers = [nodes[i ^ mask] for mask in AXES]
        y, x = divmod(i, 4)
        other = nodes[4 * ((y + (1 if y % 2 else -1)) % 8) + x]
        dirs = [ttnn.get_eth_forwarding_direction(mesh, src, peer) for peer in peers + [other]]
        if None in dirs or len(set(dirs)) != 4:
            raise ValueError(f"TP8 missing distinct XY neighbors at {(y, x)}")
        for mask, peer in zip(AXES, peers):
            links = direct_links(mesh, src, peer)
            if not {0, 1}.issubset(links):
                raise ValueError(f"TP8 missing dual link for rank {i}, mask {mask}")
    # These six fixed sender cores own a persistent startup credit. The
    # allocation must outlive all traces that contain this collective.
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(5, 0))])
    credit = ttnn.create_global_semaphore(mesh, grid, 0)
    mesh._ac4k_tp8_gather_routes = coords, nodes, credit
    return coords, nodes, credit


def _run(x, memory_config, gather_dim, *, draft=False):
    import ttnn

    mesh = x.device()
    coords, nodes, credit = _topology(mesh)
    bf = x.dtype == ttnn.bfloat16
    tile_bytes = 2048 if bf else 4096
    height, width = tuple(x.padded_shape)[-2:]
    size = height * width * (2 if bf else 4)
    # Each of the six direct links starts one packet of the 40 KiB tap
    # shard. The shape and fabric profile are static over both K values.
    pages, page, long_count, wave = _packets(size, PORTS, False) if draft else _profile(size, bf)
    if page > min(8192, ttnn.get_tt_fabric_max_payload_size_bytes()):
        raise ValueError("TP8 packet too large for this router")
    workers = min(pages, 108)
    grid_width = next(w for w in (8, 12, 10, 9, 11, 7, 6, 5, 4) if workers % w == 0 and workers <= 9 * w)
    cores = [ttnn.CoreCoord(i, 0) for i in range(PORTS)] + [
        ttnn.CoreCoord(i % grid_width, 1 + i // grid_width) for i in range(workers)
    ]
    receivers = ttnn.CoreRange(cores[PORTS], cores[-1])
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[PORTS - 1]), receivers])
    xy = [mesh.worker_core_from_logical_core(c) for c in cores]
    packed = [c.x + 256 * c.y for c in xy]
    sends, recvs = _schedule(pages, workers, wave)
    slots = (pages + workers - 1) // workers
    stripe = page * slots
    shape = list(x.shape)
    shape[gather_dim] *= 8
    # The receiver interleaves contiguous runs of tiles from ranks 0..7.
    # For a token gather the run is the entire local matrix, including any
    # padding to the right of the last feature. No transpose or copy is needed.
    run_tiles = width // 32 * (height // 32 if gather_dim == 2 else 1)
    y = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), x.dtype, ttnn.TILE_LAYOUT, mesh, memory_config)
    credit_addr = ttnn.get_global_semaphore_address(credit)
    compile_args = [
        tile_bytes,
        *ttnn.TensorAccessorArgs(x).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(y).get_compile_time_args(),
    ]
    program = ttnn.MeshProgramDescriptor()
    fabric = list(ttnn.get_fabric_kernel_defines(mesh, "Mesh"))

    def cb(index, total, chunk=128):
        desc = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.uint32, page_size=chunk)
        return ttnn.CBDescriptor(total_size=total, core_ranges=grid, format_descriptors=[desc])

    for flat, (coord, src) in enumerate(zip(coords, nodes)):
        rank = flat % 8
        rt = ttnn.RuntimeArgs()
        for i, core in enumerate(cores):
            sending = i < PORTS
            dst = nodes[flat ^ AXES[i // 2]] if sending else src
            commands = sends[rank][i] if sending else recvs[rank][i - PORTS]
            rt[core.x][core.y] = [
                rank,
                i,
                x.buffer_address(),
                y.buffer_address(),
                run_tiles,
                page,
                workers,
                pages,
                credit_addr,
                page,
                long_count,
                int(dst.chip_id),
                int(dst.mesh_id),
                len(commands),
                *packed,
                *commands,
            ]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(_KERNEL),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            runtime_args=rt,
            config=ttnn.WriterConfigDescriptor(),
            defines=fabric,
            compile_time_args=compile_args,
        )
        desc = ttnn.ProgramDescriptor(
            kernels=[kernel],
            cbs=[cb(7, 65536), cb(0, 8 * stripe, 64)],
            semaphores=[ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, grid, 0)],
        )
        for i, core in enumerate(cores[:PORTS]):
            args = ttnn.fabric_connection_rt_args(mesh, src, [nodes[flat ^ AXES[i // 2]]], [i % 2], desc, 0, core)
            desc.kernels[0].runtime_args[core.x][core.y].extend(args)
        program[ttnn.MeshCoordinateRange(coord, coord)] = desc
    ttnn.generic_op([x, y], program)
    # Preserve the SP or DP placement and explicitly label the result replicated
    # on TP, even when the input uses sharding labels for both axes.
    topology = x.tensor_topology()
    placements = list(topology.placements())
    if len(placements) == 2 and tuple(topology.distribution_shape()) == tuple(mesh.shape):
        placements[1] = ttnn.PlacementReplicate()
        y.update_tensor_topology(ttnn.TensorTopology(mesh.shape, placements, topology.mesh_coords()))
    return y


def _validate(x, axis, memory_config, *, dim=3):
    import ttnn

    if axis != 1 or len(x.shape) != 4 or tuple(x.shape)[:2] != (1, 1) or x.shape[dim] % 32:
        raise ValueError("expected TP axis 1, [1,1,T,K] and a tile-aligned communication dimension")
    if x.dtype not in (ttnn.bfloat16, ttnn.float32) or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError("TP8 expects BF16 or FP32 TILE input")
    if tuple(x.get_tile().tile_shape) != (32, 32):
        raise ValueError("expected standard 32x32 tiles")
    if tuple(x.padded_shape) != (1, 1, (x.shape[2] + 31) // 32 * 32, (x.shape[3] + 31) // 32 * 32):
        raise ValueError("nonstandard padding")
    allowed = (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
    if x.memory_config() not in allowed or memory_config not in allowed:
        raise ValueError("TP8 requires interleaved input and output")


def tp8_all_gather(x, *, dim=3, cluster_axis=1, memory_config=None):
    """Gather whole tile rows (dim=2) or columns (dim=3) in ascending TP rank order."""
    import ttnn

    mem = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if dim not in (2, 3, -2, -1):
        raise ValueError("TP8 gathers tokens (dim=2) or features (dim=3)")
    dim %= 4
    _validate(x, cluster_axis, mem, dim=dim)
    return _run(x, mem, dim)


def gather_draft_taps(local):
    """Restore ascending TP columns from 640-column BF16 projections on each rank."""
    import ttnn

    _validate(local, 1, ttnn.DRAM_MEMORY_CONFIG, dim=3)
    if tuple(local.padded_shape) != (1, 1, 32, 640) or local.dtype != ttnn.bfloat16:
        raise ValueError("Draft TP8 requires a single BF16 tile row and 640 local columns")
    return _run(local, ttnn.DRAM_MEMORY_CONFIG, 3, draft=True)
