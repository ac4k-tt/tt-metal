# SPDX-License-Identifier: Apache-2.0
"""FABRIC_2D ETP8 reduce-scatter + all-gather and 3D cube L1 torus all-reduce for Verify MoE."""

from pathlib import Path

import ttnn

from ...fabric_compat import mesh_args

_KERNELS = Path(__file__).resolve().with_name("moe_etp8_kernels")
_TILE_BYTES = 32 * 32 * 2
_OWNER_TILES = 20
_PEER_MASKS = (4, 2, 1)
SHAPE = (1, 1, 12, 5120)

# Physical 8-row x 4-column Blackhole Galaxy FABRIC_2D UMD IDs grouped into four two-row ETP8 domains.
TWO_ROW_TP8_UMD_IDS = (
    (0, 4, 12, 8, 1, 5, 13, 9),
    (2, 6, 14, 10, 3, 7, 15, 11),
    (27, 31, 23, 19, 26, 30, 22, 18),
    (25, 29, 21, 17, 24, 28, 20, 16),
)


def physical_coords(ep, lane):
    """Map logical (ep 0..3, lane 0..7) to Blackhole Galaxy physical (row 0..7, col 0..3)."""
    return 2 * ep + lane // 4, lane % 4


class MoeETP8AllReduce:
    """Sum BF16 partials over each TP8 group and write a full tiled DRAM output on every chip."""

    compact_rows = 16
    pipeline_tiles = 8
    full_tile = False
    store_policy = "waited"

    @property
    def packed_bytes(self):
        return 2048 if self.full_tile else 64 * self.compact_rows

    def __init__(self, mesh, *, worker_row=0):
        self.mesh = mesh
        self.fabric_args = mesh_args(ttnn, mesh)
        rows, cols = tuple(mesh.shape)
        if (rows, cols) == (2, 4):
            groups = [[ttnn.MeshCoordinate(r, c) for r in range(2) for c in range(4)]]
        elif cols == 8 and rows in (1, 4):
            groups = [[ttnn.MeshCoordinate(r, c) for c in range(8)] for r in range(rows)]
        else:
            raise ValueError(f"Expected an eight-chip test group or four logical TP8 groups, got {mesh.shape}")
        # The row wrap of XY affects EP4 traffic only. Each ETP8 group
        # still spans adjacent rows and needs the same three first hops.
        config = ttnn.get_fabric_config()
        torus_x = (ttnn.FabricConfig.FABRIC_2D_TORUS_X, ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
        if config not in (ttnn.FabricConfig.FABRIC_2D, *torus_x):
            raise ValueError("MoE ETP8 requires 2D fabric routing")

        self.torus = config in torus_x
        self.routes, self.links = self._routes(mesh, groups, _PEER_MASKS)
        self.cores = [ttnn.CoreCoord(i, 0) for i in range(len(self.links))]
        self.workers = ttnn.CoreRangeSet([ttnn.CoreRange(self.cores[0], self.cores[-1])])
        # Credits persist across program startup and trace replay. A distinct credit per stage
        # lets the next peer advertise readiness before this rank has finished the previous stage.
        self.credits = [ttnn.create_global_semaphore(mesh, self.workers, 0) for _ in range(6)]
        self.halving_cores = self.cores
        if self.torus:
            self.torus_routes, self.torus_links = self._routes(mesh, groups, (4, 3, 1))
        if self.torus and all(len(route[-1]) == 3 for route in self.torus_routes):
            self.torus_cores = [ttnn.CoreCoord(i, worker_row) for i in range(3 * len(self.torus_links))]
            self.torus_workers = ttnn.CoreRangeSet([ttnn.CoreRange(self.torus_cores[0], self.torus_cores[-1])])
            self.start_credit = ttnn.create_global_semaphore(mesh, self.torus_workers, 0)
        ttnn.synchronize_device(mesh)

    @staticmethod
    def _routes(mesh, groups, masks):
        routes = []
        fabric_args = mesh_args(ttnn, mesh)
        common_links = {0, 1}
        for group in groups:
            nodes = [mesh.get_fabric_node_id(coord) for coord in group]
            for rank, (coord, src) in enumerate(zip(group, nodes)):
                peers = [nodes[rank ^ mask] for mask in masks]
                directions = [ttnn.get_eth_forwarding_direction(*fabric_args, src, peer) for peer in peers]
                if None in directions:
                    raise ValueError(f"Missing ETP8 Fabric route from {coord}")
                # One connection per forwarding direction; different destinations may share its sender.
                exits = list(dict.fromkeys(directions))
                targets = [peers[directions.index(direction)] for direction in exits]
                slots = [exits.index(direction) for direction in directions]
                for peer in peers:
                    common_links.intersection_update(ttnn.get_forwarding_link_indices(*fabric_args, src, peer))
                routes.append((coord, src, rank, peers, slots, targets))
        if not common_links:
            raise ValueError("No common Fabric link for the ETP8 exchanges")
        return routes, sorted(common_links)

    def __call__(self, partial, output=None, *, defer=False):
        if output is None:
            output = ttnn.allocate_tensor_on_device(
                ttnn.Shape(SHAPE), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
            )
        for tensor in (partial, output):
            if (
                tuple(tensor.shape) != SHAPE
                or tensor.dtype != ttnn.bfloat16
                or tensor.layout != ttnn.TILE_LAYOUT
                or tuple(tensor.get_tile().tile_shape) != (32, 32)
                or tensor.device() != self.mesh
            ):
                raise ValueError("Expected a BF16 [1,1,12,5120] standard TILE tensor on this mesh")
        if output.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            raise ValueError("MoE ETP8 writes an interleaved DRAM output")
        mc = partial.memory_config()
        if mc.buffer_type == ttnn.BufferType.L1:
            if not hasattr(self, "torus_cores"):
                raise ValueError("The L1 MoE handoff needs three distinct forwarding directions on TORUS_X")
            if mc.memory_layout != ttnn.TensorMemoryLayout.WIDTH_SHARDED:
                raise ValueError("The producer must retain its contiguous hidden-column stripes in L1")
            self.cores = self.torus_cores
            return self._torus_all_reduce(partial, output, defer=defer)
        if defer:
            raise ValueError("only the L1 torus path supports descriptor composition")
        if mc != ttnn.DRAM_MEMORY_CONFIG:
            raise ValueError("Unsupported input memory configuration")
        self.cores = self.halving_cores
        lane_tiles = _OWNER_TILES // len(self.links)
        cbs = [
            ttnn.CBDescriptor(
                total_size=shards * lane_tiles * _TILE_BYTES,
                core_ranges=self.workers,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=_TILE_BYTES)
                ],
            )
            for i, shards in enumerate((8, 4, 2, 1, 4))
        ]
        credit_addresses = [ttnn.get_global_semaphore_address(sem) for sem in self.credits]
        fab_defines = list(ttnn.get_fabric_kernel_defines(*self.fabric_args, "Mesh")) + [("ETP8_ALL_GATHER", "1")]

        read_args = [lane_tiles, *ttnn.TensorAccessorArgs(partial).get_compile_time_args()]
        # One complete tile per packet fits the standard Blackhole fabric payload.
        write_args = [lane_tiles, 1, *ttnn.TensorAccessorArgs(output).get_compile_time_args()]
        program = ttnn.MeshProgramDescriptor()
        for coord, src, rank, peers, slots, targets in self.routes:
            rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for i, core in enumerate(self.cores):
                offset = i * lane_tiles
                rd[core.x][core.y] = [partial.buffer_address(), offset]
                cp[core.x][core.y] = [rank]
                xy = self.mesh.worker_core_from_logical_core(core)
                args = [output.buffer_address(), offset, rank, 0, *credit_addresses]
                for peer, slot in zip(peers, slots):
                    args.extend((int(peer.chip_id), int(peer.mesh_id), slot, xy.x, xy.y))
                wr[core.x][core.y] = [*args, len(targets)]
            desc = ttnn.ProgramDescriptor(
                kernels=[
                    self._kernel(self.workers, "reader.cpp", read_args, ttnn.ReaderConfigDescriptor(), rd),
                    self._kernel(
                        self.workers, "writer.cpp", write_args, ttnn.WriterConfigDescriptor(), wr, fab_defines
                    ),
                    self._kernel(
                        self.workers,
                        "compute.cpp",
                        [lane_tiles],
                        ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False),
                        cp,
                    ),
                ],
                cbs=cbs,
                semaphores=[ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, self.workers, 0)],
            )
            for core, link in zip(self.cores, self.links):
                rt = ttnn.fabric_connection_rt_args(*self.fabric_args, src, targets, [link], desc, 1, core)
                desc.kernels[1].runtime_args[core.x][core.y].extend(rt)
            program[ttnn.MeshCoordinateRange(coord, coord)] = desc
        return ttnn.generic_op([partial, output], program)

    @staticmethod
    def _kernel(workers, name, args, config, rt, defines=()):
        return ttnn.KernelDescriptor(
            kernel_source=str(_KERNELS / name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=workers,
            compile_time_args=args,
            runtime_args=rt,
            config=config,
            defines=list(defines),
        )

    def _torus_all_reduce(self, partial, output, *, defer=False):
        # For each direction, run one worker on every physical link. A column
        # stripe moves one direction clockwise around this local worker group
        # after each sum. Thus every stripe traverses the three cube axes and
        # all three directions carry different stripes concurrently.
        directions = 3
        links = len(self.torus_links)
        workers = self.torus_workers
        cores = self.torus_cores
        first_page = [i * 160 // len(cores) for i in range(len(cores) + 1)]
        pages = [end - start for start, end in zip(first_page, first_page[1:])]
        xy = [self.mesh.worker_core_from_logical_core(c) for c in cores]
        packed = self.packed_bytes
        cbs = [
            ttnn.CBDescriptor(
                total_size=packed * (1 if i >= 9 else max(pages)),
                core_ranges=workers,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=i,
                        data_format=ttnn.bfloat16,
                        page_size=packed,
                        tile=ttnn.TileDescriptor(packed // 64, 32),
                    )
                ],
            )
            for i in range(11)
        ]
        credit = ttnn.get_global_semaphore_address(self.start_credit)
        packet_pages = min(self.pipeline_tiles, ttnn.get_tt_fabric_max_payload_size_bytes() // packed)
        if not packet_pages:
            raise ValueError("Fabric payload must hold a compact BF16 tile")
        read_args = [
            packet_pages,
            *ttnn.TensorAccessorArgs(partial).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(output).get_compile_time_args(),
        ]
        write_args = [packet_pages, *ttnn.TensorAccessorArgs(output).get_compile_time_args()]
        fabric = ttnn.get_fabric_kernel_defines(*self.fabric_args, "Mesh")
        mode = [("TWO_WINDOWS", "1")] if packed == 2048 else []
        program = ttnn.MeshProgramDescriptor()
        for coord, src, _, peers, _, _ in self.torus_routes:
            rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for i, core in enumerate(cores):
                axis, lane = divmod(i, links)
                stripes = [((axis - stage) % directions) * links + lane for stage in range(3)]
                following = ((axis + 1) % directions) * links + lane
                counts = [pages[s] for s in stripes]
                peer = peers[axis]
                rd[core.x][core.y] = [
                    partial.buffer_address(),
                    first_page[i],
                    pages[i],
                    output.buffer_address(),
                    first_page[stripes[-1]],
                    xy[following].x,
                    xy[following].y,
                    *counts,
                ]
                cp[core.x][core.y] = counts
                wr[core.x][core.y] = [
                    credit,
                    int(peer.chip_id),
                    int(peer.mesh_id),
                    xy[i].x,
                    xy[i].y,
                    *counts,
                    output.buffer_address(),
                    first_page[stripes[-1]],
                ]
            desc = ttnn.ProgramDescriptor(
                kernels=[
                    self._kernel(workers, "torus_reader.cpp", read_args, ttnn.ReaderConfigDescriptor(), rd, mode),
                    self._kernel(
                        workers, "torus_writer.cpp", write_args, ttnn.WriterConfigDescriptor(), wr, [*fabric, *mode]
                    ),
                    self._kernel(
                        workers,
                        "torus_compute.cpp",
                        [packet_pages],
                        ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False),
                        cp,
                    ),
                ],
                cbs=cbs,
                semaphores=[
                    ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, workers, 0) for i in range(8 if defer else 6)
                ],
            )
            for i, core in enumerate(cores):
                axis, lane = divmod(i, links)
                rt = ttnn.fabric_connection_rt_args(
                    *self.fabric_args, src, [peers[axis]], [self.torus_links[lane]], desc, 1, core
                )
                desc.kernels[1].runtime_args[core.x][core.y].extend(rt)
            program[ttnn.MeshCoordinateRange(coord, coord)] = desc
        if defer:
            return program
        return ttnn.generic_op([partial, output], program)


class ETP8:
    """One submission sums the eight BF16 lane partials belonging to each source EP on an 8x4 Blackhole Galaxy."""

    def __init__(self, mesh, *, worker_row=0):
        if tuple(mesh.shape) != (4, 8):
            raise ValueError(f"expected logical mesh (4 EP, 8 ETP), got {mesh.shape}")
        self.mesh = mesh
        system = ttnn._ttnn.multi_device.SystemMeshDescriptor()
        physical_shape = tuple(system.shape())
        if physical_shape != (8, 4):
            raise ValueError(f"expected 8-row x 4-column physical Galaxy mesh, got {physical_shape}")
        self.placement = []
        for ep, expected_ids in enumerate(TWO_ROW_TP8_UMD_IDS):
            group = []
            for lane, expected_umd in enumerate(expected_ids):
                row, col = physical_coords(ep, lane)
                physical_id = system.get_device_id(ttnn.MeshCoordinate(row, col))
                logical_id = mesh.get_device_id(ttnn.MeshCoordinate(ep, lane))
                if physical_id != expected_umd or logical_id != expected_umd:
                    raise ValueError(
                        f"logical EP {ep} lane {lane} maps to the wrong physical row pair: "
                        f"expected UMD {expected_umd} at ({row}, {col}), "
                        f"system={physical_id}, mesh={logical_id}"
                    )
                group.append({"lane": lane, "physical_rc": [row, col], "full_galaxy_umd_id": logical_id})
            self.placement.append(group)
        self.collective = MoeETP8AllReduce(mesh, worker_row=worker_row)

    @staticmethod
    def producer_memory(cores):
        """Step 4 packs consecutive standard tiles per producer, in row-major core order."""
        coords = [(c.y, c.x) for c in cores]
        if len(coords) not in (16, 32) or sorted(set(coords)) != coords:
            raise ValueError("expected 16 or 32 distinct producer cores in row-major hidden-stripe order")
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, (32, 5120 // len(coords)), ttnn.ShardOrientation.ROW_MAJOR),
        )

    def _placement_kind(self, partial):
        mem = partial.memory_config()
        if mem == ttnn.DRAM_MEMORY_CONFIG:
            if ttnn.get_tt_fabric_max_payload_size_bytes() < 2048:
                raise ValueError("the DRAM exchange needs room for one 2048-byte standard tile")
            return "dram"
        if mem.buffer_type != ttnn.BufferType.L1 or mem.memory_layout != ttnn.TensorMemoryLayout.WIDTH_SHARDED:
            raise ValueError("expected interleaved DRAM or the step-4 width-sharded L1 output")
        cores = list(ttnn.corerange_to_cores(mem.shard_spec.grid, row_wise=True))
        if mem != self.producer_memory(cores):
            raise ValueError("step-4 L1 output must have 16 row-major (32, 320) or 32 row-major (32, 160) BF16 shards")
        if not hasattr(self.collective, "torus_cores"):
            raise ValueError("direct L1 transfer needs TORUS_X/TORUS_XY and three distinct forwarding directions")
        return "l1"

    def forward(self, partial, output=None):
        """Read this invocation's partial, return the full interleaved DRAM sum on all 32 ASICs."""
        self._placement_kind(partial)
        if output is None:
            output = ttnn.allocate_tensor_on_device(
                ttnn.Shape(SHAPE), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
            )
        self.collective(partial, output)
        return output

    def diagnostics(self, partial):
        """Report geometry and programmed packets."""
        kind = self._placement_kind(partial)
        op = self.collective
        report = {"input": kind, "placement_ep_lane": self.placement, "output_bytes_per_asic": 160 * 2048}
        if kind == "dram":
            report.update(
                algorithm="ETP8 reduce-scatter / all-gather",
                xor_masks=[4, 2, 1, 1, 2, 4],
                rails=op.links,
                input_bytes_per_asic=160 * 2048,
                packet_bytes=2048,
            )
        else:
            producers = len(ttnn.corerange_to_cores(partial.memory_config().shard_spec.grid, row_wise=True))
            count = len(op.torus_cores)
            edges = [i * 160 // count for i in range(count + 1)]
            pages = [b - a for a, b in zip(edges, edges[1:])]
            chunk = min(op.pipeline_tiles, ttnn.get_tt_fabric_max_payload_size_bytes() // 1024)
            if chunk == 0:
                raise ValueError("the compact path needs at least one 1024-byte tile per packet")
            report.update(
                algorithm="ETP8 compact leading packet",
                xor_masks_by_worker_axis=[4, 3, 1],
                rails=op.torus_links,
                input_bytes_per_asic=160 * 1024,
                producer_tiles=[160 // producers] * producers,
                stripe_tiles=pages,
                max_packet_tiles=chunk,
                first_packet_tiles=[1 + (n - 1) % chunk for n in pages],
            )
        return report
