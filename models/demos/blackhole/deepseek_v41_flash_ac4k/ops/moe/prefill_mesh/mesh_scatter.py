# SPDX-License-Identifier: Apache-2.0
"""Single-dispatch full-mesh hidden row exchange and EP4 routing on a two-row TP8 layout."""

from pathlib import Path

import ttnn

from ....resources import Workspace
from ...buffers import circular_buffer
from ...recursive_halving import direct_links
from .mesh_routes import PORTS, neighbor, schedule

DIR = Path(__file__).resolve().parent
PACKET = 10304


class MeshPlan:
    """Keep the address-independent programs with their mesh and credit semaphore."""

    def __init__(self, coords, nodes, credit, workspace=None):
        self.coords, self.nodes, self.credit = coords, nodes, credit
        self._programs = {}
        # Verify reserves persistent L1 before the P programs are built.
        self.workspace = workspace or Workspace(0, False)

    @property
    def with_verify(self):
        return self.workspace.verify

    def replay(self, key, tensors):
        prepared = self._programs.get(key)
        if prepared is None:
            return False
        ttnn.bringup.run_prepared(prepared, tensors)
        return True

    def launch(self, key, tensors, program, bindings):
        if isinstance(program, ttnn.ProgramDescriptor):
            region = ttnn.MeshCoordinateRange(self.coords[0], self.coords[-1])
            program = ttnn.MeshProgramDescriptor({region: program})
        # v0.28.2 detects address slots by equality, including common
        # runtime arguments and sharded CBs. Never cache an ambiguous
        # plan (e.g. a static routing command equal to a tensor address).
        prepared = ttnn.bringup.prepare_program(program, tensors)
        if prepared.patch_count != bindings:
            ttnn.generic_op(tensors, program)
            return
        self._programs[key] = prepared
        ttnn.bringup.run_prepared(prepared, tensors)


def pack(core):
    return core.x + 256 * core.y


def tensor_args(tensors):
    return [a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def port_groups(ports, *, dispatch):
    """Split the eight senders between the two NoCs. Each prefetcher uses the other NoC."""
    # Keep port numbers and fabric links fixed across the mesh, including
    # the peer address used to return credits on the opposite port.
    # The first four links go up and down, the next four go left and right.
    # The two programs place different traffic on these links.
    use_noc0 = (0, 0, 0, 0, 1, 1, 1, 1) if dispatch else (1, 1, 1, 1, 0, 0, 0, 0)
    channels = []
    for reverse in (0, 1):
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for p, core in enumerate(ports) if use_noc0[p] == reverse])
        if reverse:
            writer = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
            reader = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1)
        else:
            writer, reader = ttnn.WriterConfigDescriptor(), ttnn.ReaderConfigDescriptor()
        channels.append((grid, writer, reader))
    return use_noc0, channels


def topology(mesh, *, workspace=None):
    cached = getattr(mesh, "_ac4k_prefill_mesh_routes", None)
    if cached is not None:
        if workspace is not None and cached.workspace != workspace:
            raise RuntimeError("Retire the previous Prefill workspace before changing the serving profile")
        return cached
    if tuple(mesh.shape) != (4, 8) or ttnn.get_fabric_config() != ttnn.FabricConfig.FABRIC_2D_TORUS_XY:
        raise ValueError("Expected four adjacent two-row TP8 groups on TORUS_XY")
    grid = mesh.compute_with_storage_grid_size()
    if grid.x < 12 or grid.y < 10 or ttnn.get_tt_fabric_max_payload_size_bytes() < PACKET:
        raise ValueError("EP4 P requires at least 12x10 workers and room for a full hidden row with its routing")
    system = ttnn._ttnn.multi_device.SystemMeshDescriptor()
    coords = [ttnn.MeshCoordinate(*divmod(i, 8)) for i in range(32)]
    nodes = [mesh.get_fabric_node_id(c) for c in coords]
    for i, coord in enumerate(coords):
        if tuple(system.shape()) != (8, 4) or mesh.get_device_id(coord) != system.get_device_id(
            ttnn.MeshCoordinate(*divmod(i, 4))
        ):
            raise ValueError(f"Mesh rank {i} must be at physical {divmod(i, 4)}")
        for d in range(4):
            peer = nodes[neighbor(i, d)]
            if not {0, 1}.issubset(direct_links(mesh, nodes[i], peer)):
                raise ValueError(f"Missing dual direct link from {i} direction {d}")
    # Both programs use the same eight endpoint cores. Keep the credits
    # alive until the last trace is released by the Prefill owner.
    ports = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(PORTS - 1, 0))])
    credit = ttnn.create_global_semaphore(mesh, ports, 0)
    mesh._ac4k_prefill_mesh_routes = MeshPlan(coords, nodes, credit, workspace)
    return mesh._ac4k_prefill_mesh_routes


def packet_cores(n):
    size = n // 32 * 20
    width = 12 if n == 160 else 10
    # Rows 0 and 1 hold ports and planners. In the long lane only 96
    # cores fit below them. Use the last four free cores in row 0.
    workers = [ttnn.CoreCoord(i % width, i // width + 2) for i in range(min(size, 96))]
    ranges = [ttnn.CoreRange(workers[0], workers[-1])]
    if size > 96:
        extra = [ttnn.CoreCoord(x, 0) for x in range(8, 12)]
        workers.extend(extra)
        ranges.append(ttnn.CoreRange(extra[0], extra[-1]))
    return workers, ranges


def all_x_cores():
    # The 100 packet workers precede the 8 ports and 12 routing planners.
    workers, _ = packet_cores(160)
    workers.extend(ttnn.CoreCoord(i, 0) for i in range(PORTS))
    workers.extend(ttnn.CoreCoord(i, 1) for i in range(12))
    return workers, [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 9))]


def spread_cores():
    workers = [ttnn.CoreCoord(i % 10, i // 10 + 2) for i in range(80)]
    return workers, [ttnn.CoreRange(workers[0], workers[-1])]


def spread_kernel(mesh, out):
    positions, _ = spread_cores()
    lanes, bands = packet_cores(32)
    rt = ttnn.RuntimeArgs()
    for i, core in enumerate(lanes):
        rt[core.x][core.y] = [pack(mesh.worker_core_from_logical_core(positions[i + 20 * j])) for j in range(4)]
    return ttnn.KernelDescriptor(
        kernel_source=str(DIR / "mesh_spread.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=ttnn.CoreRangeSet(bands),
        config=ttnn.ReaderConfigDescriptor(),
        common_runtime_args=[out.buffer_address()],
        runtime_args=rt,
    )


def mesh_dispatch(x, ids, scores, capacity, side, *, limits=None):
    """Broadcast 32-row packets and build per-expert ranges in the same program."""
    mesh, n = x.device(), int(x.shape[-2])
    if n not in (32, 160) or capacity < n * 32 * 6 + 95 * 32 or capacity % 32:
        raise ValueError("Invalid Prefill chunk or insufficient expert capacity")
    for t, shape, dtype in (
        (x, (1, 1, n, 5120), ttnn.bfloat16),
        (ids, (n, 1, 1, 6), ttnn.uint16),
        (scores, (n, 1, 1, 6), ttnn.bfloat16),
    ):
        layout = ttnn.TILE_LAYOUT if t is x else ttnn.ROW_MAJOR_LAYOUT
        if (
            t.device() != mesh
            or tuple(t.shape) != shape
            or t.dtype != dtype
            or t.layout != layout
            or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            raise ValueError(f"Expected {shape} {dtype} {layout} on the Prefill mesh")
    route = topology(mesh)

    def allocate(shape):
        return ttnn.empty(
            shape, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    spread = n == 32
    workers, packet_ranges = packet_cores(n)
    compact = route.with_verify and not spread
    if compact:
        # Recycle the first 160 rows of each 1024-row queue. The 20
        # communication cores each hold five such blocks for the FFN.
        storage, ranges = all_x_cores()
        rows = 864
    elif spread:
        storage, ranges = spread_cores()
        rows = 256
    else:
        storage, ranges, rows = workers, packet_ranges, 1024
    spec = ttnn.ShardSpec(ttnn.CoreRangeSet(ranges), [rows, 256], ttnn.ShardOrientation.ROW_MAJOR)
    config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    out = ttnn.empty(
        [len(storage) * rows, 256], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=config
    )
    meta = allocate([capacity // 32, 512])
    counts, starts = allocate([1, 384]), allocate([1, 384])
    records = allocate([n, 512])
    tensors = (x, ids, scores, out, meta, records)
    io = [*tensors, counts, starts, *side]
    if limits is not None:
        io.append(limits[0])
    # to_memory_config can return the shared branch's input directly.
    # A descriptor prepared with one buffer in both positions must keep
    # that alias when it is rebound to another layer's activations.
    key = (
        "dispatch",
        n,
        capacity,
        limits and limits[1],
        x.buffer_address() == side[0].buffer_address(),
        tuple(tensor_args(side)),
    )
    if route.replay(key, io):
        return out, meta, counts, starts, records
    coords, nodes = route.coords, route.nodes
    credit_addr = ttnn.get_global_semaphore_address(route.credit)
    cores = [[ttnn.CoreCoord(i, y) for i in range(w)] for y, w in enumerate((PORTS, 12))]
    bands = [[ttnn.CoreRange(line[0], line[-1])] for line in cores]
    cores.append(workers)
    bands.append(packet_ranges)
    grid = ttnn.CoreRangeSet([r for band in bands for r in band])
    xy = [pack(mesh.worker_core_from_logical_core(c)) for line in cores for c in line]
    args = [[n], [n, *tensor_args((counts, starts))], [n, *tensor_args(tensors)]]
    packet_grid = ttnn.CoreRangeSet(bands[2])
    staging = (
        circular_buffer(packet_grid, 16, 256, 512, ttnn.bfloat16)
        if spread
        else ttnn.cb_descriptor_from_sharded_tensor(16, out)
    )
    cbs = [
        circular_buffer(grid, 0, 34 * 9, 1088, ttnn.bfloat8_b),
        staging,
        circular_buffer(packet_grid, 11, 8, 2048, ttnn.bfloat16),
        circular_buffer(packet_grid, 12, 8, 1088, ttnn.bfloat8_b),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(4)]
    from .side import descriptors, residual_unpack

    extra = descriptors(side, cbs, sems)
    unpack = residual_unpack(n, bands[2])
    defines = [list(ttnn.get_fabric_kernel_defines(mesh, "Mesh")), [], []]
    defines[0].append(("PIPE_SEND", "1"))
    if spread:
        extra.append(spread_kernel(mesh, out))
        defines[2].append(("DISTRIBUTE_X", "1"))
    elif compact:
        defines[2].append(("SPREAD_LONG", "1"))
    cbs.append(circular_buffer(ttnn.CoreRangeSet(bands[0]), 2, 8, 9 * 1088, ttnn.uint32))
    channel, groups = port_groups(cores[0], dispatch=True)
    sends, relays = schedule()
    program = ttnn.MeshProgramDescriptor()
    for flat, (coord, src) in enumerate(zip(coords, nodes)):
        peers = [nodes[neighbor(flat, p // 2)] for p in range(PORTS)]
        transfer = [ttnn.RuntimeArgs() for _ in groups]
        plan, tiles = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for p, (dst, core) in enumerate(zip(peers, cores[0])):
            transfer[channel[p]][core.x][core.y] = [
                p,
                credit_addr,
                int(dst.chip_id),
                int(dst.mesh_id),
                len(sends[p]),
                *sends[p],
            ]
        for i, core in enumerate(cores[1]):
            plan[core.x][core.y] = [counts.buffer_address(), starts.buffer_address(), flat, i]
        for i, core in enumerate(cores[2]):
            codes = relays[i % 8]
            tiles[core.x][core.y] = [*(v.buffer_address() for v in tensors), 0, flat, i, len(codes), *codes]

        def dataflow(name, i, grid, rt, config):
            common = xy
            flags = [] if name == "prefetch" else defines[i]
            if limits is not None and name != "plan":
                common = [*xy, limits[0].buffer_address(), flat]
                flags = [*flags, ("PREFILL_LENGTH_WORD", str(limits[1]))]
            return ttnn.KernelDescriptor(
                kernel_source=str(DIR / f"mesh_scatter_{name}.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=grid,
                runtime_args=rt,
                common_runtime_args=common,
                compile_time_args=args[i],
                config=config,
                defines=flags,
            )

        kernels = [dataflow("port", 0, grid, transfer[i], writer) for i, (grid, writer, _) in enumerate(groups)]
        kernels.append(dataflow("plan", 1, ttnn.CoreRangeSet(bands[1]), plan, ttnn.WriterConfigDescriptor()))
        kernels.append(dataflow("tiles", 2, ttnn.CoreRangeSet(bands[2]), tiles, ttnn.WriterConfigDescriptor()))
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(DIR / "mesh_unpack.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=ttnn.CoreRangeSet(unpack),
                config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False),
            )
        )
        kernels.extend(extra)
        kernels.extend(dataflow("prefetch", 0, grid, transfer[i], reader) for i, (grid, _, reader) in enumerate(groups))
        desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        for p, (peer, core) in enumerate(zip(peers, cores[0])):
            routing = ttnn.fabric_connection_rt_args(mesh, src, [peer], [p % 2], desc, channel[p], core)
            desc.kernels[channel[p]].runtime_args[core.x][core.y].extend(routing)
        program[ttnn.MeshCoordinateRange(coord, coord)] = desc
    # Two addresses per planner, six per packet worker, three shared
    # projection arguments and either the spread destination or CB16.
    bindings = len(coords) * (
        2 * len(cores[1]) + len(tensors) * len(workers) + len(side) + 1 + (5 if limits is not None else 0)
    )
    route.launch(key, io, program, bindings)
    return out, meta, counts, starts, records
