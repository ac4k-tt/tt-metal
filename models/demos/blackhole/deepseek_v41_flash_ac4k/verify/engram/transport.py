# SPDX-License-Identifier: Apache-2.0
"""Distribute 25 four-tile pages per TP8 rank over six physical links.

The 40 lanes on each chip each receive five gate values K0 through K3
and V. Two workers per lane split K0/K1 from K2/K3/V.
"""

from functools import lru_cache
from pathlib import Path

AXES = (1, 3, 4)
PORTS = 6
GATES = 40
PAGES = 25


def chain_priority(left, block):
    hops, second, value, prefix = (4, 3, 6, 1)
    stream, lane = divmod(block, GATES)
    kind = value if stream == 4 else second * (stream % 2)
    return hops * (2 - left) + kind + prefix * (lane // 10)


@lru_cache(maxsize=1)
def schedule():
    """Compile the 3 + 3 + 1 single-hop transfers for every rank and page.

    Send commands contain global block ID and a relay bit. Receive commands
    contain block ID and a bitmask of ports to wake after delivery. Sort both
    by an increasing per-block hop priority. An early block may take its
    second hop before a late one starts. A receive at a given priority
    can only unblock sends at a strictly greater priority.
    """
    commands = [[[] for _ in range(PORTS + 2 * GATES)] for _ in range(8)]
    arrivals = []
    wake = {}

    def priority(page):
        order = (0, 1, 0, 2, 0, 1, 0, 3)
        return order[page // 3] if page < 24 else max(order)

    for page in sorted(range(PAGES), key=priority):
        first = page // 2 % 3
        for rank in range(8):
            for j in range(3):
                axis = (first + j) % 3
                peer = rank ^ AXES[axis]
                sources = [rank, rank ^ AXES[axis - 1]]
                if j == 0:
                    sources.append(rank ^ AXES[0] ^ AXES[1] ^ AXES[2] ^ AXES[axis])
                for stage, source in enumerate(sources):
                    parity = page & 1
                    port = 2 * axis + parity
                    block = source * PAGES + page
                    if stage:
                        key = (rank, block)
                        wake[key] = wake.get(key, 0) | 1 << port
                    left = 1 + int(j == 1) if stage == 0 else int(stage == 1 and j == 2)
                    order = chain_priority(left, block)
                    commands[rank][port].append((order, block | int(stage > 0) << 8))
                    arrivals.append((order, peer, block))
    for stage, rank, block in arrivals:
        notify = wake.pop((rank, block), 0)
        worker = block % GATES + (GATES if block >= 2 * GATES else 0)
        commands[rank][PORTS + worker].append((stage, block | notify << 8))
    assert not wake
    return tuple(
        tuple(tuple((word for _, word in sorted(row, key=lambda item: item[0]))) for row in rank) for rank in commands
    )


def port_positions(plan):
    """For each block, map its six optional sends to distinct bits at each port."""
    shifts = [0] * (8 * PAGES)
    for port, commands in enumerate(plan[:PORTS]):
        blocks = [c & 255 for c in commands]
        for i, block in enumerate(blocks):
            shifts[block] |= i % 31 << 5 * port
            if i >= 31:
                shifts[block] |= 1 << 26 + port
    return shifts


def receiver_header(rank, worker, commands):
    """Preserve the order of the two or three split-gate slots in one word.

    The low byte carries the network worker id and local-slot flag. Each
    remaining byte selects a slot and six possible forwarding ports.
    """
    pair, lane = divmod(worker - PORTS, GATES)
    first, width = (2 * pair, 2 + pair)
    blocks = [GATES * j + lane for j in range(first, first + width)]
    expected = [b for b in blocks if b // PAGES != rank]
    header = worker | width - len(expected) << 7
    for i, cmd in enumerate(commands):
        slot = (cmd & 255) // GATES - first
        header |= (slot | cmd >> 8 << 2) << 8 + 8 * i
    return header


def receiver_table(rank, plan):
    """One header per gate, then one 16-bit position per global block."""
    positions = port_positions(plan)
    headers = [receiver_header(rank, i, plan[i]) for i in range(PORTS, PORTS + 2 * GATES)]

    def compact(s):
        x = s | s >> 5
        return x & 31 | x >> 5 & 992 | x >> 10 & 31744 | int(s >= 1073741824) << 15

    return headers + [compact(a) | compact(b) << 16 for a, b in zip(positions[::2], positions[1::2], strict=True)]


def _routes(mesh, packet_bytes):
    import ttnn

    shape = tuple(mesh.shape)
    if shape not in ((2, 4), (4, 8)):
        raise ValueError("Expected one physical pair of rows or logical DP4 x TP8")
    xy = ttnn.FabricConfig.FABRIC_2D_TORUS_XY
    allowed = (xy, ttnn.FabricConfig.FABRIC_2D_TORUS_X) if shape == (2, 4) else (xy,)
    if ttnn.get_fabric_config() not in allowed or ttnn.get_tt_fabric_max_payload_size_bytes() < packet_bytes:
        raise ValueError("Need X wrap and enough router payload, plus Y wrap on the full Galaxy")
    coords = [ttnn.MeshCoordinate(*divmod(i, shape[1])) for i in range(shape[0] * shape[1])]
    nodes = [mesh.get_fabric_node_id(coord) for coord in coords]
    # A lease restricted to eight devices can renumber the runtime IDs. The
    # launcher verifies their physical ASIC order before opening that mesh.
    if shape == (4, 8):
        system = ttnn._ttnn.multi_device.SystemMeshDescriptor()
        if tuple(system.shape()) != (8, 4):
            raise ValueError("Expected eight physical rows of four chips")
        for i, coord in enumerate(coords):
            if mesh.get_device_id(coord) != system.get_device_id(ttnn.MeshCoordinate(*divmod(i, 4))):
                raise ValueError(f"TP8 rank at {coord} is out of physical row-major order")
    direct = getattr(ttnn.experimental, "get_direct_forwarding_link_indices", None)
    for i, (coord, src) in enumerate(zip(coords, nodes)):
        dirs = set()
        for axis in AXES:
            dst = nodes[i ^ axis]
            dirs.add(ttnn.get_eth_forwarding_direction(src, dst))
            links = (
                direct(mesh, coord, coords[i ^ axis]) if direct else ttnn.get_forwarding_link_indices(mesh, src, dst)
            )
            if not {0, 1}.issubset(links):
                raise ValueError(f"Missing dual Fabric link at {coord} XOR {axis}")
        if None in dirs or len(dirs) != 3:
            raise ValueError(f"Expected three distinct forwarding directions at {coord}")
    return coords, nodes


def descriptors(kv, cores, grid, credit, output, ctrl, rows):
    """Build the transport kernel first, then bind the Fabric connection per port."""
    import ttnn

    mesh = kv.device()
    half = rows == 12
    coords, nodes = _routes(mesh, 4096 if half else 8192)
    physical = [mesh.worker_core_from_logical_core(core) for core in cores]
    packed = [c.x + 256 * c.y for c in physical]
    addr = ttnn.get_global_semaphore_address(credit)
    defines = list(ttnn.get_fabric_kernel_defines(mesh, "Mesh"))
    compile_args = list(ttnn.TensorAccessorArgs(kv).get_compile_time_args())
    defines.append(("ENGRAM_NET_XY", ",".join(map(str, packed))))
    defines.extend(
        ("ENGRAM_" + name, "1")
        for name in (
            "WINDOW",
            "POLL",
            "READY",
            "DENSE",
            "FOLDKV",
            "SLIM",
            "LIVE",
            "IDLE",
            "NETARGS",
            "DUAL",
            "HALF_TILE" if half else "TRIM",
            "SPLIT_GATE",
        )
    )
    output_addr = output.buffer_address()
    ports = cores[:PORTS]
    for flat, (coord, src) in enumerate(zip(coords, nodes, strict=True)):
        rank = flat % 8
        rt = ttnn.RuntimeArgs()
        peers = [nodes[flat ^ AXES[port // 2]] for port in range(PORTS)]
        plan = schedule()[rank]
        for i, core in enumerate(ports):
            dst = peers[i]
            commands = plan[i]
            rt[core.x][core.y] = [
                rank,
                i,
                output_addr,
                addr,
                int(dst.chip_id),
                int(dst.mesh_id),
                len(commands),
                ctrl.buffer_address(),
                *commands,
            ]
        role = [("ENGRAM_TALLGATE", "1")]
        sender = ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).with_name("transport.cpp")),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            runtime_args=rt,
            config=ttnn.WriterConfigDescriptor(),
            defines=defines + role,
            compile_time_args=compile_args,
            common_runtime_args=[rank, output_addr, *receiver_table(rank, plan)],
        )

        def finish(desc, src=src, peers=peers):
            for port, core in enumerate(ports):
                args = ttnn.fabric_connection_rt_args(mesh, src, [peers[port]], [port % 2], desc, 0, core)
                desc.kernels[0].runtime_args[core.x][core.y].extend(args)

        yield coord, sender, finish
