# SPDX-License-Identifier: Apache-2.0
"""Build one mesh program for the complete Down-to-BF16-return operation."""

import ttnn

from ...buffers import circular_buffer
from ..prefill_mesh.mesh_routes import neighbor
from ..prefill_mesh.mesh_scatter import pack, tensor_args
from .layout import GROUP_CORES, KERNELS, PORTS, UINT, ExpertPlacement, _allocate, _validate, tensor_signature
from .network import plane_share, topology

QUANTUM_TILES = 8  # Eight 32-column tiles of a Down panel on each core.
RING_DEPTH = 8
INTERLEAVE = 12
NUM_DATA_MOVERS = 9


def _region(points):
    """Group adjacent workers so program setup can multicast to a rectangle."""
    remaining = {(p.x, p.y) for p in points}
    regions = []
    while remaining:
        left, top = min(remaining, key=lambda xy: (xy[1], xy[0]))
        right = left
        while (right + 1, top) in remaining:
            right += 1
        bottom = top
        while all((x, bottom + 1) in remaining for x in range(left, right + 1)):
            bottom += 1
        regions.append(ttnn.CoreRange(ttnn.CoreCoord(left, top), ttnn.CoreCoord(right, bottom)))
        remaining.difference_update((x, y) for x in range(left, right + 1) for y in range(top, bottom + 1))
    return ttnn.CoreRangeSet(regions)


def _math(matmul):
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi if matmul else ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=True,
    )
    if not matmul:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[5] = ttnn.UnpackToDestMode.UnpackToDestFp32
        config.unpack_to_dest_mode = modes
    return config


def _cores(config):
    # Each half of the output has ten column groups. The matrix rectangle
    # is surrounded by port, weighting and final-reduction workers.
    lanes = config.down_lanes
    left = 6 - lanes
    dot = [ttnn.CoreCoord(left + (j // 10) * lanes + i, j % 10) for j in range(20) for i in range(lanes)]
    # Keep each plane on a different side, and alternate the two
    # north/south and east/west pairs at the ends of the worker grid.
    ports = [(0, 8), (11, 9), (0, 0), (11, 1), (0, 9), (11, 8), (0, 1), (11, 0)]
    sides = [
        (x, y) for y in range(10) for x in range(12) if (x < left or x >= left + 2 * lanes) and (x, y) not in ports
    ]
    # Place weighting and reduction workers in adjacent rows, starting
    # at the centre. Their membership is independent of the arrival order.
    sides.sort(key=lambda xy: (abs(2 * xy[1] - 9), xy[0], xy[1]))
    other = [ttnn.CoreCoord(x, y) for x, y in ports + sides[: GROUP_CORES + config.reducers]]
    return other[:PORTS], other[PORTS : PORTS + GROUP_CORES], other[PORTS + GROUP_CORES :], dot


def _matmul_args(points, physical, lanes):
    # Broadcast one weight panel across a row and one activation block
    # down a column. Vary the source of each multicast to spread DRAM reads.
    items = []
    for ix, point in enumerate(points):
        j, i = divmod(ix, lanes)
        # NoC X coordinates can include harvested columns. Use the actual
        # multicast endpoints and the logical recipient count.
        y0 = physical[j // 10 * 10 * lanes + i].y
        tile = physical[j * lanes : (j + 1) * lanes]
        if physical[ix].y != y0 + j % 10 or tile[-1].x <= tile[0].x:
            raise ValueError("Expected contiguous worker rows and ordered multicast endpoints")
        items.append(
            [i, j, physical[ix].x, physical[ix].y, tile[0].x, tile[-1].x, tile[j % lanes].x, y0, y0 + 9, y0 + i]
        )
    return items


def _send_depth(config):
    # Reserve one independent output packet per reducer on each port.
    # Trade each additional four FP32 rows per worker for one entry
    # on each of the four producer queues sharing an injection port.
    reserved = (config.down_rows_per_core - 32) // 4
    return RING_DEPTH - reserved - int(config.dynamic_reduction and config.down_rows_per_core > 32)


def _buffers(ports, groups, reducers, dot, placement, status_bytes):
    rows = placement.rows
    active = _region(ports + groups + reducers + dot)
    tx = _region(ports)
    mm = _region(dot)
    sfpu = _region(groups + reducers)
    dense = placement.config.dense_layout
    raw_rows = placement.config.down_rows_per_core
    wide = raw_rows == 40
    # CB 8 and 9 are identically placed on every active worker. A 32 by
    # 5120 FP32 block fits in each worker's CB 8. The rolling layout
    # reuses the same 96 workers, without any storage-only cores.
    cb = [
        circular_buffer(active, 8, raw_rows * 5, 4096, ttnn.float32),
        circular_buffer(active, 9, status_bytes // 64, 64, UINT),
        circular_buffer(tx, 10, 4 * _send_depth(placement.config) * 5, 4096, ttnn.float32),
        circular_buffer(tx, 11, 32, 128, UINT),
        circular_buffer(_region(ports[:1]), 3, 1, 128, UINT),
        circular_buffer(mm, 0, 72 * QUANTUM_TILES, 576, ttnn.bfloat4_b),
        circular_buffer(mm, 1, 72 * 2, 1088, ttnn.bfloat8_b),
        circular_buffer(mm, 2, 2 if dense else int(placement.schedule.shape[0]), 128, UINT),
        circular_buffer(mm, 3, 3 if dense else 1, 64, UINT),
        circular_buffer(mm, 19, 16, 4096, ttnn.float32),
    ]
    if dense:
        # Exchange up to four whole FP32 rows at a time. The streamed
        # schedule above replaces a 128 KiB resident schedule at S=4096.
        cb.append(circular_buffer(mm, 4, (2 if wide else 4) * 5, 4096, ttnn.float32))
    if placement.config.dynamic_reduction:
        cb.append(circular_buffer(tx, 12, len(reducers) * 5, 2048, ttnn.bfloat16))
    # Four peer spans, local tokens, descriptor and ten bucket lists.
    group_records = 4 * placement.config.batch_rows + (placement.config.batch_rows + GROUP_CORES - 1) // GROUP_CORES
    rows_per_reducer = (rows + len(reducers) - 1) // len(reducers)
    if placement.config.rolling_layout:
        # 96 single-tile notifications need 20 more 64-byte list pages.
        # Other release quanta fit the regular list area.
        if placement.config.ready_tiles == 1:
            group_records += 20
    if wide:
        # The receiver's scan table is shorter than the five producer
        # queues. Allocate these after the shared buffers to avoid a gap.
        cb.extend(
            [
                circular_buffer(sfpu, 6, 4, 64, UINT),
                circular_buffer(sfpu, 7, 32, 64, UINT),
                circular_buffer(_region(groups), 3, group_records + 42, 64, UINT),
                circular_buffer(_region(reducers), 3, rows_per_reducer, 64, UINT),
            ]
        )
    else:
        cb.extend(
            [
                circular_buffer(sfpu, 3, max(group_records + 42, rows_per_reducer), 64, UINT),
                circular_buffer(sfpu, 6, 4, 64, UINT),
                circular_buffer(sfpu, 7, 32, 64, UINT),
            ]
        )
    queue_rows = 9 if placement.config.rolling_layout else 13 if wide else 16
    cb.extend(
        [
            circular_buffer(_region(groups), 5, 60, 4096, ttnn.float32),
            circular_buffer(_region(reducers), 5, 120, 4096, ttnn.float32),
            circular_buffer(_region(reducers), 27, (rows + len(reducers) - 1) // len(reducers), 16, UINT),
            circular_buffer(_region(groups), 16, queue_rows * 5, 4096, ttnn.float32),
            circular_buffer(_region(reducers), 17, 4 * 5, 2048, ttnn.bfloat16),
        ]
    )
    return cb, [ttnn.SemaphoreDescriptor(id=i, core_ranges=active, initial_value=0) for i in range(12)]


def _arguments(net, rank, ports, groups, reducers, dot, blocks):
    credit = ttnn.get_global_semaphore_address(net.credit)
    tx = ttnn.RuntimeArgs()
    senders = ttnn.RuntimeArgs()
    recv = ttnn.RuntimeArgs()
    data = ttnn.RuntimeArgs()
    broker = ttnn.RuntimeArgs()
    broker[ports[1].x][ports[1].y] = [rank, credit]
    for point, args in zip(dot, blocks, strict=True):
        data[point.x][point.y] = args
    first = 0
    for p, point in enumerate(ports):
        targets = net.egress[rank][p // 2]
        count = (len(targets) + 3) // 4
        # The row-major rank is also the local Fabric node ID.
        peers = [d | (d << 8) for d in targets]
        tx[point.x][point.y] = [
            p,
            rank,
            credit,
            int(net.nodes[rank].mesh_id),
            first,
            count,
            len(peers),
            *peers,
        ]
        for i in range(count):
            worker = groups[first + i]
            assigned = [d | (d << 8) | (plane_share(rank, d) << 24) for d in targets[i::count]]
            senders[worker.x][worker.y] = [first + i, rank, p, i, len(assigned), *assigned]
        first += count
    if first != GROUP_CORES:
        raise ValueError("Inconsistent number of EP32 weighting workers")
    for i, point in enumerate(reducers):
        recv[point.x][point.y] = [i, rank]
    return tx, senders, recv, broker, data


def _program(mesh, net, placement, roles, io):
    ports, groups, reducers, dot = roles
    config = placement.config
    coords = [mesh.worker_core_from_logical_core(p) for p in ports + groups + reducers + dot]
    physical = [pack(p) for p in coords]
    if len(set(physical)) != config.cores:
        raise ValueError("Overlapping EP32 roles")
    blocks = _matmul_args(dot, coords[-len(dot) :], config.down_lanes)
    rows = placement.rows
    status_bytes = max(4096, ((rows + config.reducers - 1) // config.reducers + 3) // 4 * 64)
    nearby = config.dynamic_reduction
    if nearby or config.rolling_layout:
        status_bytes = max(status_bytes, 8192)
    buffers, semaphores = _buffers(*roles, placement, status_bytes)
    flags = dict(
        EP32_EXPERTS=placement.experts_per_rank,
        DENSE_EXPERTS=int(config.dense_layout),
        STORED_ROWS=config.down_rows_per_core,
        MAX_EPOCHS=int(placement.schedule.shape[0]),
        REQUEST_ROWS=rows,
        ROW_LANES=config.down_lanes,
        SEND_DEPTH=_send_depth(config),
        NEARBY_RETURN=int(nearby),
        BANKS=config.bank,
        GROUP_CORES=GROUP_CORES,
        REDUCERS=config.reducers,
        STATUS_BYTES=status_bytes,
        PACKET_RUN=INTERLEAVE,
        READY_TILES=config.ready_tiles,
        SPLIT_BANKS=int(config.split_banks),
    )
    defines = [(key, str(value)) for key, value in flags.items()]
    network = list(ttnn.get_fabric_kernel_defines(mesh, "Mesh"))
    common = physical + [0] * (120 - config.cores) + [t.buffer_address() for t in io]
    ct = tensor_args(io)

    def kernel(name, cores, setup, args):
        math = name.endswith("_math")
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / (name + ".cpp")),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=_region(cores),
            common_runtime_args=[] if math else common,
            compile_time_args=[] if math else ct,
            runtime_args=args,
            config=setup,
            defines=defines + (network if name == "send" else []),
        )

    program = ttnn.MeshProgramDescriptor()
    reader, writer = ttnn.ReaderConfigDescriptor, ttnn.WriterConfigDescriptor
    # Fabric uses NoC 1 for local writes and forwarding. Inject using NoC 0.
    inject = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
    coord = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1)
    for rank, (pos, node) in enumerate(zip(net.coords, net.nodes, strict=True)):
        tx, senders, recv, broker, data = _arguments(net, rank, *roles, blocks)
        if nearby:
            # The initial direction depends on the real owner, independently
            # of the peer that delivered any particular FP32 partial.
            direction = [0] * 32
            for axis, targets in enumerate(net.egress[rank]):
                for peer in targets:
                    direction[peer] = 2 * axis
            for i, point in enumerate(reducers):
                recv[point.x][point.y] = [i, rank, *direction]
        kernels = [
            kernel("send", ports, inject, tx),
            kernel("coord", ports[:1], coord, ttnn.RuntimeArgs()),
            kernel("peer_ready", ports[1:2], coord, broker),
            kernel("mm_weight", dot, reader(), data),
            kernel("mm_rows", dot, writer(), data),
            kernel("mm_math", dot, _math(True), data),
            kernel("group_read", groups, reader(), senders),
            kernel("group_write", groups, writer(), senders),
            kernel("group_math", groups, _math(False), ttnn.RuntimeArgs()),
            kernel("reduce_read", reducers, reader(), recv),
            kernel("reduce_write", reducers, writer(), recv),
            kernel("reduce_math", reducers, _math(False), recv),
        ]
        desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=semaphores)
        for p, point in enumerate(ports):
            edge = net.nodes[neighbor(rank, p // 2)]
            args = ttnn.fabric_connection_rt_args(mesh, node, [edge], [p % 2], desc, 0, point)
            desc.kernels[0].runtime_args[point.x][point.y].extend(args)
        program[ttnn.MeshCoordinateRange(pos, pos)] = desc
    return program


def _inbox_shape(placement):
    # One 20 KiB FP32 vector per possible source, with a second
    # physical pool when the two planes use disjoint DRAM banks.
    groups = 12 if placement.config.split_banks else 6
    return (1, 1, placement.rows * groups, 5120)


def allocate_outputs(placement: ExpertPlacement):
    """Allocate the FP32 contribution inbox and row-major BF16 result in DRAM."""
    mesh = placement.schedule.device()
    return (
        _allocate(mesh, _inbox_shape(placement), ttnn.float32),
        _allocate(mesh, (1, 1, placement.rows, 5120), ttnn.bfloat16),
    )


def down_return(x, weight, placement: ExpertPlacement, inbox, output):
    """Launch one device program from BFP8_B Gate/Up activations to BF16 rows.

    The caller supplies the model's packed Down tensor. Each page contains
    eight adjacent BFP4_B tiles. The page order is [expert, column panel, K].
    Local choices retain Top-6 order, then partials are added in column-major
    rank order. Delivery order is independent of both reduction orders.
    Dynamic reduction packs to BF16 only after the complete FP32 sum and sends
    the final row to its original position within the same device program.
    """
    config = placement.config
    mesh = x.device()
    rows = placement.rows
    _validate(x, mesh, (1, 1, int(placement.indices.shape[0]) * 32, 2304), ttnn.bfloat8_b, ttnn.TILE_LAYOUT)
    _validate(weight, mesh, (1, placement.experts_per_rank, 1440, 4608), ttnn.uint8)
    _validate(placement.schedule, mesh, (rows // config.unit, 32), UINT)
    _validate(placement.groups, mesh, (rows, 512), UINT)
    _validate(inbox, mesh, _inbox_shape(placement), ttnn.float32)
    _validate(output, mesh, (1, 1, rows, 5120), ttnn.bfloat16)
    io = [x, weight, placement.schedule, placement.groups, inbox, output]
    if len({t.buffer_address() for t in io}) != len(io):
        raise ValueError("EP32 arguments must have separate DRAM allocations")
    roles = _cores(config)
    _, weights, reduction, dot = roles
    net = topology(mesh, config, _region((weights + reduction + dot)[:32]))
    key = config, tensor_signature(io)
    if not net.replay(key, io):
        net.launch(key, io, _program(mesh, net, placement, roles, io), NUM_DATA_MOVERS * len(io) * 32)
    return output
