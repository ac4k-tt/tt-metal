# SPDX-License-Identifier: Apache-2.0
"""TP8 attention output reduction over the two physical rows assigned to each DP group."""

from pathlib import Path

import ttnn

_HERE = Path(__file__).resolve().parent
_SHAPE = (1, 1, 32, 5120)


def _xy(core):
    return (core.x, core.y) if hasattr(core, "x") else tuple(core)


def _grid(cores):
    from ...attn_front.front import _merged_set

    return _merged_set([_xy(c) for c in cores])


def _distance(rank, peer):
    """Minimum hops on a row-major 2 x 4 mesh with X wrap."""
    column_delta = abs(rank % 4 - peer % 4)
    return abs(rank // 4 - peer // 4) + min(column_delta, 4 - column_delta)


def _kernel(name, grid, ct, rt, config, defines=()):
    return ttnn.KernelDescriptor(
        kernel_source=str(_HERE / name),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=ct,
        runtime_args=rt,
        config=config,
        common_runtime_args=[],
        defines=list(defines),
    )


class AttnOutputTP8:
    """Keep this object alive across repeated calls and through trace release.

    Distinct L1 source slots and persistent arrival counters survive skewed
    program starts. Reusing a sender's slot requires that sender to have
    received the previous owner's sum. Sending a new sum in turn requires
    a new contribution from every receiver. Use one ordered CQ per workspace.
    """

    def __init__(self, mesh, rows, excluded_cores):
        if rows not in (12, 24):
            raise ValueError("rows must be the static B8 or B16 capacity")
        if ttnn.get_fabric_config() not in (ttnn.FabricConfig.FABRIC_2D_TORUS_X, ttnn.FabricConfig.FABRIC_2D_TORUS_XY):
            raise ValueError("the two-row exchange needs TORUS_X or TORUS_XY")
        self.mesh = mesh
        self.rows = rows
        self.page = 1024 if rows == 12 else 2048
        blocked = {_xy(c) for c in excluded_cores}
        size = mesh.compute_with_storage_grid_size()
        free = [(x, y) for y in range(size.y) for x in range(size.x) if (x, y) not in blocked]
        self.cores = [ttnn.CoreCoord(*p) for p in free[:16]]
        if len(self.cores) != 16:
            raise ValueError("need 10 reducers and 6 senders")
        self.reducers = self.cores[:10]
        self.senders = self.cores[10:]
        self.all_grid = _grid(self.cores)
        self.red_grid = _grid(self.reducers)
        self.tx_grid = _grid(self.senders)
        self.routes = []
        # Each two-row TP group reduces independently. The full model
        # checks DP placement, the collective only requires a complete TP8.
        if mesh.shape[1] != 8:
            raise ValueError("attention output requires eight TP ranks")
        for dp in range(mesh.shape[0]):
            self._add_routes([ttnn.MeshCoordinate(dp, tp) for tp in range(8)])
        self.workspace = [self._workspace(self.red_grid, 10, 8 * self.page) for _ in range(2)]
        self.arrivals = [ttnn.create_global_semaphore(mesh, self.red_grid, 0) for _ in range(2)]
        ttnn.synchronize_device(mesh)

    def _workspace(self, grid, cores, width):
        config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [1, width], ttnn.ShardOrientation.ROW_MAJOR),
        )
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([cores, width]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, config
        )

    def _physical(self, coord, core):
        c = ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core(self.mesh, coord, core)
        return c.x | c.y << 8

    def _add_routes(self, group):
        nodes = [self.mesh.get_fabric_node_id(c) for c in group]
        targets = [[self._physical(coord, core) for core in self.reducers] for coord in group]
        for rank, (coord, src) in enumerate(zip(group, nodes)):
            lanes = []
            channels = set()
            for link in range(2):
                by_channel = {}
                for owner in sorted(range(8), key=lambda p: _distance(rank, p)):
                    if owner == rank:
                        continue
                    dst = nodes[owner]
                    if link not in ttnn.get_forwarding_link_indices(self.mesh, src, dst):
                        raise ValueError(f"missing link {link} from TP {rank} to {owner}")
                    rt = list(ttnn.compute_fabric_connection_rt_args(self.mesh, src, [dst], [link], [0], [1]))
                    if rt[0] != ttnn.get_eth_forwarding_direction(src, dst) or rt[2:4] != [0, 1]:
                        raise ValueError(f"unexpected first-hop connection arguments: {rt}")
                    channel = rt[1]
                    representative, peers = by_channel.setdefault(channel, (rt, []))
                    if representative[0] != rt[0] or (not peers and _distance(rank, owner) != 1):
                        raise ValueError(f"inconsistent first-hop channel {channel} at rank {rank}")
                    endpoints = targets[owner][5 * link : 5 * link + 5]
                    peers.append([owner, int(dst.chip_id), int(dst.mesh_id), *endpoints])
                if len(by_channel) != 3 or channels.intersection(by_channel):
                    raise ValueError("expected three independent directions on both links of the row pair")
                channels.update(by_channel)
                lanes.extend(((link, rt, peers) for rt, peers in by_channel.values()))
            self.routes.append((coord, rank, lanes))

    def _cb(self, index, grid, pages):
        return ttnn.CBDescriptor(
            total_size=pages * self.page,
            core_ranges=grid,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    buffer_index=index,
                    data_format=ttnn.bfloat16,
                    page_size=self.page,
                    tile=ttnn.TileDescriptor(self.page // 64, 32),
                )
            ],
        )

    def descriptors(self, partial, output, post):
        """One rank-specific descriptor per device, merged with rotation, projection and mHC.

        Each reducer waits for its eight segments and releases three senders.
        Each post worker waits for two increments on semaphore 3.
        """
        if ttnn.get_tt_fabric_max_payload_size_bytes() < self.page * 2:
            raise ValueError("fabric payload is too small for a 64-column TP8 block")
        for t in (partial, output):
            if (
                tuple(t.shape) != _SHAPE
                or t.dtype != ttnn.bfloat16
                or t.layout != ttnn.TILE_LAYOUT
                or (tuple(t.get_tile().tile_shape) != (32, 32))
                or (t.device() != self.mesh)
            ):
                raise ValueError("expected [1,1,32,5120] BF16 standard TILE tensors on the same mesh")
        if partial.buffer_address() == output.buffer_address() and partial.memory_config() == output.memory_config():
            raise ValueError("the output must not overwrite a live partial")
        points = {_xy(c) for c in post}
        if len(post) != 40 or len(points) != 40 or points.intersection(map(_xy, self.cores)):
            raise ValueError("expected one distinct post worker per 128 output columns")
        inbox, gathered = self.workspace[:2]
        counters = [ttnn.get_global_semaphore_address(s) for s in self.arrivals]
        src_ct = [self.page, 16, 1, 0, *ttnn.TensorAccessorArgs(partial).get_compile_time_args()]
        dst_ct = [self.page, 1, 0, 0, *ttnn.TensorAccessorArgs(output).get_compile_time_args()]
        fabric = ttnn.get_fabric_kernel_defines(self.mesh, "Mesh")
        result = []
        for (coord, rank, lanes), dev_inbox in zip(self.routes, ttnn.get_device_tensors(inbox), strict=True):
            recv = ttnn.cb_descriptor_from_sharded_tensor(0, dev_inbox)
            recv.core_ranges = self.red_grid
            recv.total_size = 16 * self.page
            recv.format_descriptors = self._cb(0, self.red_grid, 16).format_descriptors
            tx = self._cb(3, self.tx_grid, 70)
            cbs = [
                self._cb(4, self.all_grid, 10),
                recv,
                self._cb(1, self.red_grid, 4),
                self._cb(2, self.red_grid, 2),
                tx,
            ]
            rd, cp, wr, fetch, send = (ttnn.RuntimeArgs() for _ in range(5))
            for p, c in enumerate(self.reducers):
                first_sender = p // 5 * 3
                tx = [self._physical(coord, core) for core in self.senders[first_sender : first_sender + 3]]
                subscribers = [self._physical(coord, core) for core in post[p // 2 :: 5]]
                inputs = [partial.buffer_address(), rank, p, counters[0], *tx]
                cp[c.x][c.y] = [rank]
                rd[c.x][c.y] = inputs
                wr[c.x][c.y] = [
                    output.buffer_address(),
                    rank,
                    p,
                    gathered.buffer_address(),
                    counters[1],
                    *tx,
                    *subscribers,
                ]
            for c, (link, rt, peers) in zip(self.senders, lanes, strict=True):
                fetch[c.x][c.y] = [partial.buffer_address(), link, len(peers), *(peer[0] for peer in peers)]
                send[c.x][c.y] = [
                    rank,
                    len(peers),
                    inbox.buffer_address(),
                    gathered.buffer_address(),
                    *counters,
                    link,
                    *(v for peer in peers for v in peer),
                    *rt,
                ]
            receiver, publisher = (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())
            desc = ttnn.ProgramDescriptor(
                kernels=[
                    _kernel("receive.cpp", self.red_grid, src_ct, rd, receiver),
                    _kernel(
                        "linear.cpp",
                        self.red_grid,
                        [],
                        cp,
                        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False),
                    ),
                    _kernel(
                        "publish.cpp",
                        self.red_grid,
                        dst_ct,
                        wr,
                        publisher,
                    ),
                    _kernel("fetch.cpp", self.tx_grid, src_ct, fetch, ttnn.ReaderConfigDescriptor()),
                    _kernel(
                        "send.cpp",
                        self.tx_grid,
                        [self.page, 1, 0, 0, 0],
                        send,
                        ttnn.WriterConfigDescriptor(),
                        fabric,
                    ),
                ],
                cbs=cbs,
            )
            result.append((ttnn.MeshCoordinateRange(coord, coord), desc))
        return result
