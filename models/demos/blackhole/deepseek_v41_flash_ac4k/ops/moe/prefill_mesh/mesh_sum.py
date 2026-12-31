# SPDX-License-Identifier: Apache-2.0
"""Return per-token local contributions to the SP4×TP8 owner over eight physical ports."""

from pathlib import Path

import ttnn

from ....fabric_compat import mesh_args
from ...buffers import circular_buffer
from .mesh_routes import DP_INBOX, PORTS, fixed_reduction, neighbor, origin, packed_commands, reduction
from .mesh_scatter import pack, port_groups, tensor_args, topology

DIR = Path(__file__).resolve().parent


def _returns(mesh, nodes, rank):
    """Use the router's first hop for the 2/4/2-hop returns, including the four-hop tie."""
    if rank >= 8:
        return (), [0, 0, 0]
    src = nodes[rank]
    args = mesh_args(ttnn, mesh)

    def direction(dst):
        return ttnn.get_eth_forwarding_direction(*args, src, dst)

    vertical = {direction(nodes[neighbor(rank, d)]): d for d in (0, 1)}
    targets = [nodes[rank + 8 * g] for g in (1, 2, 3)]
    routes = tuple(vertical.get(direction(dst)) for dst in targets)
    if None in vertical or None in routes or any(dst.mesh_id != src.mesh_id for dst in targets):
        raise ValueError(f"No vertical DP4 return route from rank {rank}")
    return routes, [int(dst.chip_id) for dst in targets]


def mesh_reduce(packed, down, *, fixed_origin=False, limits=None):
    """Weight local experts in Top-6 slot order and reduce them to each token's owner."""
    y, records = packed
    chunk = int(records.shape[-2]) * 32
    mesh = y.device()
    if fixed_origin and chunk != 1024:
        raise ValueError("Fixed-origin DP4 reduction requires the 1024-token geometry")
    assert chunk in (1024, 5120) and y.dtype == ttnn.float32 and y.shape[-1] == 5120
    assert y.layout == ttnn.ROW_MAJOR_LAYOUT and y.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    route = topology(mesh)
    out = ttnn.empty(
        [1, 1, chunk // 32, 5120],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        device=mesh,
    )
    io = [*packed, *down, out]
    if limits is not None:
        io.append(limits[0])
    key = ("fp32-reduce", chunk, fixed_origin, len(down), limits and limits[1])
    if route.replay(key, io):
        return out
    coords, nodes, credit = route.coords, route.nodes, route.credit
    sends, orders = reduction()
    short = chunk == 1024
    workers, slots = (40, 1) if short else (100, 2)
    window = 4

    def place(rects):
        cores = [ttnn.CoreCoord(x, y) for a, b, c, d in rects for y in range(b, d + 1) for x in range(a, c + 1)]
        ranges = [ttnn.CoreRange(ttnn.CoreCoord(a, b), ttnn.CoreCoord(c, d)) for a, b, c, d in rects]
        return cores, ranges

    endpoints = [(0, 0, 7, 0)]
    consumers = [(0, 1, 9, 4)] if short else [(0, 1, 11, 8), (0, 9, 3, 9)]
    ports, port_bands = place(endpoints)
    lanes, bands = place(consumers)
    assert len(ports) == PORTS and len(lanes) == workers
    channel, groups = port_groups(ports, dispatch=False)
    port_grid = ttnn.CoreRangeSet(port_bands)
    data_grid = ttnn.CoreRangeSet(bands)
    grid = ttnn.CoreRangeSet([*port_bands, *bands])
    xy = [pack(mesh.worker_core_from_logical_core(c)) for c in ports + lanes]
    packets = (DP_INBOX if fixed_origin else 31) * slots
    # All additions use the full FP32 sum. Only the destination rank
    # converts the completed result to BF16 before tilizing the output.
    cbs = [
        ttnn.CBDescriptor(
            total_size=packets * 8192,
            core_ranges=grid,
            format_descriptors=[
                ttnn.CBFormatDescriptor(1, ttnn.float32, 4096),
                ttnn.CBFormatDescriptor(10, ttnn.bfloat16, 2048),
            ],
        ),
        circular_buffer(grid, 16, window * slots * 2, 4096, ttnn.float32),
        circular_buffer(grid, 7, 320, 64, ttnn.uint32),
        circular_buffer(grid if fixed_origin else data_grid, 9, 32, 4096, ttnn.float32),
        circular_buffer(port_grid, 2, 16, 4096, ttnn.float32),
        circular_buffer(data_grid, 0, 12, 4096, ttnn.float32),
        circular_buffer(data_grid, 6, 4, 128, ttnn.uint32),
        circular_buffer(data_grid, 8, 1, 5248, ttnn.uint32),
        circular_buffer(data_grid, 11, 32, 2048, ttnn.bfloat16),
    ]
    owners = [y.buffer_address(), records.buffer_address()]
    read_args = tensor_args([y, records])
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for slot in (0, 1, 9):
        modes[slot] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(6)]
    defines = list(ttnn.get_fabric_kernel_defines(mesh, "Mesh"))
    defines.append(("PIPE_SEND", "1"))
    credit_addr = ttnn.get_global_semaphore_address(credit)
    from .second import descriptors

    extra = descriptors(down, cbs, ports + lanes)
    program = ttnn.MeshProgramDescriptor()
    for rank, (coord, src) in enumerate(zip(coords, nodes)):
        peers = [nodes[neighbor(rank, p // 2)] for p in range(PORTS)]
        if fixed_origin:
            routes, targets = _returns(mesh, nodes, rank)
            sends, orders = fixed_reduction(rank, routes)
        tr = [ttnn.RuntimeArgs() for _ in groups]
        rd, wr, math = (ttnn.RuntimeArgs() for _ in range(3))
        for p, (dst, core) in enumerate(zip(peers, ports)):
            commands = [*packed_commands(sends[p]), *targets] if fixed_origin else sends[p]
            if limits is not None:
                # All participants skip the same reduction tree. The owner
                # is in the high byte, below it the original routing command.
                commands = [
                    code | origin(rank, orders[(code & 7) // 2][(code >> 3) & 31][0]) << 24 for code in commands
                ]
            tr[channel[p]][core.x][core.y] = [
                p,
                credit_addr,
                int(dst.chip_id),
                int(dst.mesh_id),
                len(sends[p]),
                *commands,
            ]
        for w, c in enumerate(lanes):
            order = orders[w % 8 // 2]
            sources = [d if fixed_origin else origin(rank, d) for d, _, _ in order]
            rd[c.x][c.y] = [w, *sources]
            writes = [port + w % 2 + count * 16 for _, count, port in order]
            if limits is not None:
                writes = [code | src << 16 for code, src in zip(writes, sources)]
            wr[c.x][c.y] = [out.buffer_address(), w, *writes]
            math[c.x][c.y] = [count for _, count, _ in order] + [w]

        def kernel(name, run, args, config, ranges=data_grid):
            kind = "stream_sum" if name in ("reader", "compute") else "mesh_sum"
            flags = list(defines) if name == "port" else []
            if fixed_origin and name in ("port", "prefetch", "worker"):
                flags.append(("DP_INBOX", str(DP_INBOX)))
            flags.append(("RETURN_STEPS", str(window)))
            if name == "compute":
                flags.append(("PACKER_L1_ACC", "1"))
            common = owners if name == "reader" else ([] if name == "compute" else xy)
            if limits is not None:
                flags.append(("PREFILL_LENGTH_WORD", str(limits[1])))
                if name != "compute":
                    common = [*common, limits[0].buffer_address()]
            return ttnn.KernelDescriptor(
                kernel_source=str(DIR / f"{kind}_{name}.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=ranges,
                runtime_args=run,
                common_runtime_args=common,
                compile_time_args=args,
                config=config,
                defines=flags,
            )

        kernels = [
            kernel("port", tr[i], [workers, slots], writer, cells) for i, (cells, writer, _) in enumerate(groups)
        ] + [
            kernel("reader", rd, [workers, slots, *read_args], ttnn.ReaderConfigDescriptor()),
            kernel("worker", wr, [workers, slots, *tensor_args([out])], ttnn.WriterConfigDescriptor()),
            kernel(
                "compute",
                math,
                [slots, packets],
                cfg,
            ),
        ]
        kernels.extend(
            kernel("prefetch", tr[i], [workers, slots], reader, cells) for i, (cells, _, reader) in enumerate(groups)
        )
        kernels.extend(extra)
        desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        for p, (peer, core) in enumerate(zip(peers, ports)):
            link = ttnn.fabric_connection_rt_args(mesh, src, [peer], [p % 2], desc, channel[p], core)
            desc.kernels[channel[p]].runtime_args[core.x][core.y].extend(link)
        program[ttnn.MeshCoordinateRange(coord, coord)] = desc
    # Output addresses are per worker. The two routed inputs and shared
    # Down inputs and output are patched once per region.
    route.launch(key, io, program, len(coords) * (workers + 2 + len(down) + (6 if limits is not None else 0)))
    return out
