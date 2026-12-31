# SPDX-License-Identifier: Apache-2.0
"""Sparse, unweighted expert output return on one logical EP axis of a 2-D fabric."""

from functools import lru_cache
from itertools import product
from pathlib import Path

import ttnn

from ...fabric_compat import mesh_args


def _one(c):
    return ttnn.CoreRangeSet({ttnn.CoreRange(c, c)})


def source_slot_memory_config(shards=8, tokens=12):
    """Source rows × six slots, evenly height-sharded across L1 workers."""
    if shards == 8:
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 7), ttnn.CoreCoord(7, 7))])
    elif shards == 72:
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 5))])
    else:
        raise ValueError("source L1 slots support 8 or 72 shards")
    shard = ttnn.ShardSpec(grid, [tokens * 6 // shards, 5120], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)


def _source_slot_shards(mem, tokens=12):
    for shards in (8, 72):
        if mem == source_slot_memory_config(shards, tokens):
            return shards
    return None


def source_slot_endpoints(mesh, coord, shards=8):
    """Packed virtual NoC (x,y) of the destination workers, queried on that chip."""
    physical = ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core
    cores = ttnn.corerange_to_cores(source_slot_memory_config(shards).shard_spec.grid, row_wise=True)
    workers = [physical(mesh, coord, c) for c in cores]
    return [w.x | (w.y << 8) for w in workers]


def sender_schedule(mesh, axis):
    """Select endpoint-disjoint links for symmetric EP peer pairs in each concurrent wave."""
    world = mesh.shape[axis]
    # For four ranks q=r XOR d is a disjoint pair matching for each d=1,2,3.
    # Both endpoints of every pair therefore enter exactly the same wave.
    waves = {
        1: [((),)],
        2: [((1,),)],
        4: [((1, 2, 3),), ((1, 2), (3,)), ((1, 3), (2,)), ((2, 3), (1,)), ((1,), (2,), (3,))],
    }
    if world not in waves:
        raise ValueError("source return supports EP sizes 1, 2 and 4")
    fabric_args = mesh_args(ttnn, mesh)
    choices = {}
    for here in product(range(mesh.shape[0]), range(mesh.shape[1])):
        src = mesh.get_fabric_node_id(ttnn.MeshCoordinate(*here))
        choices[here] = {}
        for delta in range(1, world):
            dst_coord = list(here)
            dst_coord[axis] ^= delta
            dst = mesh.get_fabric_node_id(ttnn.MeshCoordinate(*dst_coord))
            options = []
            for link in ttnn.get_forwarding_link_indices(*fabric_args, src, dst):
                # VC0 RT args begin [direction, first-hop ETH channel]. Each channel
                # holds one worker-XY/handshake record throughout open -> close.
                args = ttnn.compute_fabric_connection_rt_args(*fabric_args, src, [dst], [link], [0], [0])
                options.append((int(args[1]), int(link)))
            choices[here][delta] = options
    for pattern in waves[world]:
        links = {here: {} for here in choices}
        for here, by_delta in choices.items():
            for wave, deltas in enumerate(pattern):
                options = product(*(by_delta[d] for d in deltas))
                selection = next((s for s in options if len({channel for channel, _ in s}) == len(deltas)), None)
                if selection is None:
                    break
                for d, (channel, link) in zip(deltas, selection):
                    links[here][here[axis] ^ d] = (channel, link, wave)
            else:
                continue
            break
        else:
            return pattern, links
    raise ValueError("At least one source/destination pair has no fabric forwarding channel")


class ReturnWorkspace:
    """Persistent pairwise rendezvous words. Keep this object alive through trace replay."""

    def __init__(self, mesh, cluster_axis=0, *, producer_row=3, sender_origin=(0, 0)):
        if cluster_axis not in (0, 1):
            raise ValueError("cluster_axis must select a logical mesh axis")
        self.mesh = mesh
        self.axis = cluster_axis
        self.consumer_fence = None
        self.consumer_sites = {}
        peers = mesh.shape[cluster_axis]
        grid = mesh.compute_with_storage_grid_size()
        x0, y0 = sender_origin
        if x0 < 0 or x0 + peers > grid.x or not 0 <= y0 < grid.y:
            raise ValueError("the contiguous return workers must fit the device grid")
        if not 0 < producer_row < grid.y or grid.x < 8:
            raise ValueError("producer_row must identify the eight Down writers on the device")
        self.producer_row = producer_row
        self.waves, self.sender_links = sender_schedule(mesh, cluster_axis)
        self.cores = [ttnn.CoreCoord(x0 + p, y0) for p in range(peers)]
        workers = ttnn.CoreRangeSet({ttnn.CoreRange(self.cores[0], self.cores[-1])})
        self.words = [ttnn.create_global_semaphore(mesh, workers, 0) for _ in range(5)]
        self.addresses = [ttnn.get_global_semaphore_address(word) for word in self.words]
        self.wave_word = ttnn.create_global_semaphore(mesh, workers, 0)
        self.wave_address = ttnn.get_global_semaphore_address(self.wave_word)
        ttnn.synchronize_device(mesh)

    def bind_consumers(self, placement):
        """Allocate receipt and generation words for a tail sharing the return program."""
        if self.consumer_fence is not None:
            raise ValueError("a return workspace can bind its consumers only once")
        shape = tuple(self.mesh.shape)
        if set(placement) != set(product(range(shape[0]), range(shape[1]))):
            raise ValueError("return consumers must cover the complete logical mesh")
        occupied = {(c.x, c.y) for c in self.cores} | {(x, self.producer_row) for x in range(8)}
        size = self.mesh.compute_with_storage_grid_size()
        all_workers = set()
        physical = ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core
        sites = {}
        for here, points in placement.items():
            if not points or len(set(points)) != len(points) or occupied.intersection(points):
                raise ValueError("return consumers must be distinct from each other, senders and producer markers")
            if any(not (0 <= x < size.x and 0 <= y < size.y) for x, y in points):
                raise ValueError("return consumers must fit the device worker grid")
            coord = ttnn.MeshCoordinate(*here)
            workers = [physical(self.mesh, coord, ttnn.CoreCoord(x, y)) for x, y in points]
            sites[here] = [c.x | (c.y << 8) for c in workers]
            all_workers.update(points)
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in all_workers})
        self.consumer_words = [ttnn.create_global_semaphore(self.mesh, grid, 0) for _ in range(2)]
        ready, generation = [ttnn.get_global_semaphore_address(word) for word in self.consumer_words]
        self.consumer_workers = {here: tuple(points) for here, points in placement.items()}
        self.consumer_sites = sites
        self.consumer_fence = (ready, generation, shape[self.axis])
        ttnn.synchronize_device(self.mesh)


@lru_cache(maxsize=16)
def _workspace(mesh, cluster_axis):
    return ReturnWorkspace(mesh, cluster_axis)


def build_return_to_sources(
    partials,
    plan,
    output,
    *,
    cluster_axis=0,
    workspace=None,
    packet_bytes=None,
    read_ahead=None,
    notify_consumers=False,
    expert_progress=None,
    single_window_view=False,
    packed_view=None,
):
    """Write valid [slot, global_row, H] partials to [slot, source_local_row, H].

    Every ETP column returns its own shard. A transfer is complete on the receiver
    before its local program returns, including when one or both peers have zero hits.
    Warm up with an explicit ReturnWorkspace before capturing a reusable trace.
    For native H8 in the same program, expert_progress is (plan_generation, sender_cursor) in local L1.
    Use one ordered workspace for these generations. Initialize the plan generation and workspace epoch
    together, and zero the 32-word cursor row per sender. Supply semaphore 15 on senders and Down writers,
    and waits for four consumer acknowledgments on every writer before reusing its inputs.
    """
    mesh = partials.device()
    fabric_args = mesh_args(ttnn, mesh)
    shape = tuple(mesh.shape)
    if len(shape) != 2 or cluster_axis not in (0, 1):
        raise ValueError("expected a two-dimensional logical mesh and an EP axis")
    slots, rows, hidden = tuple(partials.shape)
    world = shape[cluster_axis]
    if slots != 6 or hidden != 5120 or rows < world or rows % world:
        raise ValueError("expected [6, ep_size*tokens_per_source, 5120] input")
    tokens = rows // world
    if single_window_view:
        if rows != 96 or world != 4:
            raise ValueError("expected a single dispatch into the paired Verify scratch")
        # The producer writes the first 48 rows of each 96-row owner slot.
        # Keep that physical stride and address only 12 rows per source.
        tokens = 12
    if tuple(output.shape) != (slots, tokens, hidden):
        raise ValueError("expected [6, tokens_per_source, 5120] output")
    for tensor in (partials, output):
        if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError("partial and output rows require row-major BF16")
    if partials.memory_config() not in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
        raise ValueError("partial rows require interleaved DRAM or L1")
    l1_output = output.memory_config() != ttnn.DRAM_MEMORY_CONFIG
    if output.device() != mesh:
        raise ValueError("return output and partials must use the same mesh")
    l1_shards = _source_slot_shards(output.memory_config(), tokens) if l1_output else None
    if l1_output and (tokens not in (12, 24) or l1_shards is None or (tokens == 24 and l1_shards != 72)):
        raise ValueError("expected source L1 shards for the configured window count or interleaved DRAM")
    if packed_view is not None:
        # The interleaved owner stores 3x80 within the paired allocation.
        # The height-sharded source stores 3x20 of 6x12 available pages.
        # No reshape or copy of the shared Verify buffers is needed.
        if packed_view != (3, 20) or world != 4 or tokens != 12 or not expert_progress or l1_shards != 72:
            raise ValueError("20-row return requires 72 source pages and a streamed EP4 plan")
        slots, tokens = packed_view
        rows = world * tokens
    # Both endpoints on L1 can pipeline four complete BF16 rows on the Galaxy fabric.
    # Keep the established packet geometry on DRAM paths and smaller Fabric configurations.
    l1_pair = l1_output and partials.memory_config() == ttnn.L1_MEMORY_CONFIG
    capacity = None
    if world > 1 and (l1_pair or packet_bytes is not None):
        capacity = ttnn.get_tt_fabric_max_payload_size_bytes()
    row_bytes = hidden * 2
    if packet_bytes is None:
        packet_bytes = 4096 if capacity is None else min(4096, (capacity // 32) * 32)
        if l1_pair and capacity is not None and capacity >= row_bytes:
            packet_bytes = row_bytes
    if packet_bytes <= 0 or packet_bytes % 32 or packet_bytes > row_bytes:
        raise ValueError("return packet size must be a positive 32-byte multiple no larger than one row")
    if capacity is not None and packet_bytes > capacity:
        raise ValueError("return packet exceeds the configured Fabric payload")
    if read_ahead is None:
        read_ahead = 4 if l1_pair and packet_bytes == row_bytes else 1
    if read_ahead not in (1, 2, 4):
        raise ValueError("return read-ahead must be one, two, or four packets")
    geometry = {}
    if l1_output:
        for location in product(range(shape[0]), range(shape[1])):
            geometry[location] = source_slot_endpoints(mesh, ttnn.MeshCoordinate(*location), l1_shards)
    memory = plan.memory_config()
    if (
        plan.dtype != ttnn.uint32
        or plan.layout != ttnn.ROW_MAJOR_LAYOUT
        or memory.buffer_type != ttnn.BufferType.L1
        or memory.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    ):
        raise ValueError("plan must be the height-sharded L1 output of prepare_routes")
    words = memory.shard_spec.shape[1]
    if words < 195 + slots * rows:
        raise ValueError("plan is too small for the source rows")
    donor = ttnn.corerange_to_cores(memory.shard_spec.grid, row_wise=True)[0]

    def worker_noc(coord, worker):
        if l1_output:
            return ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core(mesh, coord, worker)
        return mesh.worker_core_from_logical_core(worker)

    ws = workspace if workspace is not None else _workspace(mesh, cluster_axis)
    if ws.mesh is not mesh or ws.axis != cluster_axis:
        raise ValueError("workspace must belong to the same mesh and EP axis")
    if notify_consumers and (not l1_output or ws.consumer_fence is None):
        raise ValueError("the joined source tail requires a bound L1 return workspace")
    if expert_progress is not None:
        if (
            world != 4
            or not l1_output
            or not notify_consumers
            or set(ws.consumer_sites) != set(product(range(shape[0]), range(shape[1])))
            or any(len(sites) not in (16, 32) for sites in ws.consumer_sites.values())
        ):
            raise ValueError(
                "expert progress requires four EP owners and a joined L1 tail with 16 or 32 workers per rank"
            )
        if (
            not isinstance(expert_progress, tuple)
            or len(expert_progress) != 2
            or any(type(addr) is not int or not 0 < addr <= 0xFFFFFFFC or addr % 4 for addr in expert_progress)
        ):
            raise ValueError("expert_progress must contain two positive, word-aligned uint32 L1 addresses")
        planned, cursor = expert_progress
        if cursor > 0xFFFFFF80 or cursor <= planned < cursor + 128:
            raise ValueError("plan generation and the 32-word expert cursor must occupy distinct L1 storage")
        if any(addr == planned or cursor <= addr < cursor + 128 for addr in (*ws.addresses, ws.wave_address)):
            raise ValueError("expert progress storage overlaps a return rendezvous word")
        grid = mesh.compute_with_storage_grid_size()
        if grid.x < 10 or grid.y < 10:
            raise ValueError("expert progress requires the 16 native H8 Down writers on this worker grid")
    mp = ttnn.MeshProgramDescriptor()
    for r in range(shape[0]):
        for c in range(shape[1]):
            here = (r, c)
            rank = here[cluster_axis]
            coord = ttnn.MeshCoordinate(*here)
            src_node = mesh.get_fabric_node_id(coord)
            donor_noc = worker_noc(coord, donor)
            kernels = []
            if expert_progress is not None:
                writers = [worker_noc(coord, ttnn.CoreCoord(x, y)) for y in (8, 9) for x in range(2, 10)]
                down_sites = [w.x | (w.y << 8) for w in writers]
            for peer, worker in enumerate(ws.cores):
                serialized = peer != rank and len(ws.waves) > 1
                wave = ws.sender_links[here][peer][2] if peer != rank else 0
                previous_count = len(ws.waves[wave - 1]) if serialized else 0
                following = ws.waves[(wave + 1) % len(ws.waves)] if serialized else ()
                next_cores = [worker_noc(coord, ws.cores[rank ^ delta]) for delta in following]
                target = list(here)
                target[cluster_axis] = peer
                other_core = worker_noc(ttnn.MeshCoordinate(*target), ws.cores[rank])
                rt = ttnn.RuntimeArgs()
                rt[worker.x][worker.y] = [
                    partials.buffer_address(),
                    output.buffer_address(),
                    plan.buffer_address(),
                    donor_noc.x,
                    donor_noc.y,
                    other_core.x,
                    other_core.y,
                    *ws.addresses,
                    ws.wave_address,
                    *[v for core in next_cores for v in (core.x, core.y)],
                ]
                endpoint_args = list(geometry[tuple(target)]) if l1_output else []
                flags = [("RETURN_PACKET_BYTES", str(packet_bytes)), ("RETURN_READ_AHEAD", str(read_ahead))]
                if l1_output:
                    flags.append(("SOURCE_SLOT_L1", "1"))
                    if l1_shards != 8:
                        flags.extend(
                            [
                                ("SOURCE_SLOT_SHARDS", str(l1_shards)),
                                ("SOURCE_SLOT_ROWS", str(tokens * 6 // l1_shards)),
                            ]
                        )
                if notify_consumers:
                    sites = ws.consumer_sites[here]
                    endpoint_args.extend([ws.consumer_fence[0], *sites])
                    flags.append(("RETURN_NOTIFY_WORKERS", str(len(sites))))
                if expert_progress is not None:
                    flags.append(("RETURN_EXPERT_PROGRESS", "1"))
                    endpoint_args.extend([planned, cursor, *down_sites])
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(Path(__file__).resolve().with_name("moe_return_kernels") / "return_rows.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=_one(worker),
                        compile_time_args=[
                            rows,
                            tokens,
                            words,
                            peer,
                            int(peer != rank),
                            int(serialized),
                            previous_count,
                            int(wave == 0),
                            len(next_cores),
                            *ttnn.TensorAccessorArgs(partials).get_compile_time_args(),
                        ],
                        common_runtime_args=endpoint_args,
                        defines=flags,
                        runtime_args=rt,
                        config=ttnn.WriterConfigDescriptor(),
                    )
                )
            cores = ttnn.CoreRangeSet({ttnn.CoreRange(ws.cores[0], ws.cores[-1])})
            scratch_bytes = words * 4 + read_ahead * packet_bytes
            cb = ttnn.CBDescriptor(
                total_size=scratch_bytes,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch_bytes)
                ],
            )
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb])
            for peer, worker in enumerate(ws.cores):
                if peer == rank:
                    continue
                there = list(here)
                there[cluster_axis] = peer
                dest = mesh.get_fabric_node_id(ttnn.MeshCoordinate(*there))
                channel, link, _ = ws.sender_links[here][peer]
                args = ttnn.setup_routing_plane_connection(*fabric_args, src_node, [dest], [link], prog, peer, worker)
                if int(args[1]) != channel:
                    raise RuntimeError("Fabric route changed after return workspace allocation")
                prog.kernels[peer].runtime_args[worker.x][worker.y].extend(args)
            if expert_progress is None:
                # Queued programs can start on free A workers while the last B writer
                # is still draining its output. Start one marker on EACH producer's
                # BRISC. A marker can only execute after that writer has finished.
                ready = ttnn.RuntimeArgs()
                targets = [worker_noc(coord, w) for w in ws.cores]
                for x in range(8):
                    ready[x][ws.producer_row] = [ws.addresses[-1], *[v for w in targets for v in (w.x, w.y)]]
                lo = ttnn.CoreCoord(0, ws.producer_row)
                hi = ttnn.CoreCoord(7, ws.producer_row)
                marker = ttnn.KernelDescriptor(
                    kernel_source=str(Path(__file__).resolve().with_name("moe_return_kernels") / "producer_done.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=ttnn.CoreRangeSet({ttnn.CoreRange(lo, hi)}),
                    compile_time_args=[world],
                    runtime_args=ready,
                    config=ttnn.WriterConfigDescriptor(),
                )
                # Reassign the container property; the nanobind list getter is by value.
                prog.kernels = [*prog.kernels, marker]
            mp[ttnn.MeshCoordinateRange(coord, coord)] = prog
    return [partials, plan, output], mp


def return_to_sources(partials, plan, output, *, cluster_axis=0, workspace=None, packet_bytes=None, read_ahead=None):
    """Return each selected expert vector to its original source and slot."""
    tensors, program = build_return_to_sources(
        partials,
        plan,
        output,
        cluster_axis=cluster_axis,
        workspace=workspace,
        packet_bytes=packet_bytes,
        read_ahead=read_ahead,
    )
    ttnn.generic_op(tensors, program)
    return output
