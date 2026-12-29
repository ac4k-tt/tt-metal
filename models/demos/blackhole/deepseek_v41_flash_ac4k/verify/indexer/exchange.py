# SPDX-License-Identifier: Apache-2.0
"""Source-stable TP8 packets. One link per row parity."""

import ttnn

from .layer import xy
from .layout import block_planes, rectangles
from .projection import cb, core_set, dm, kernel
from .selection import buffer


def output(ws):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, ws.t, 512]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, ws.md, ttnn.DRAM_MEMORY_CONFIG
    )


class Exchange:
    def __init__(self, ws):
        self.ws = ws
        self.block_planes = block_planes(0x33)
        self.arrivals = ws.flags.buffer_address() + 4 * (ws.flags.shape[-1] - 32)
        md = ws.md
        if len(ws.free) < 2:
            raise ValueError("need two available worker cores for the TP8 exchange")
        self.links = ws.free[:2]
        self.routes = [xy(md, p) for p in self.links]
        self.cores = core_set(self.links)
        self.tx_bytes = ws.t // 2 * 1024 * 4
        self.tx_address = 0
        self.flags = buffer(md, self.links, 1, 160, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, zero=True)
        self.coordinates = [ttnn.MeshCoordinate(*divmod(i, md.shape[1])) for i in range(md.get_num_devices())]
        self.nodes = [md.get_fabric_node_id(c) for c in self.coordinates]
        shapes = ttnn.get_physical_mesh_shapes()
        self.extents = []
        for start in range(0, len(self.nodes), 8):
            self.extents.extend(rectangles(self.nodes[start : start + 8], shapes))
        ttnn.synchronize_device(md)

    def program(self, kernels, cbs, sems, *, pool=None, ctrl=None):
        ws = self.ws
        program = ttnn.MeshProgramDescriptor()
        args, block_args = ([ws.t // 2], [])
        defines = list(ttnn.get_fabric_kernel_defines("Mesh"))
        defines.append(("RANKED_PREFIX", "1"))
        if pool is not None:
            e = pool.e
            defines.append(("BUILD_BLOCKS", "1"))
            defines.append(("FUSED_BLOCK_SORT", "1"))
            defines.append(("PLAN_BLOCK_ROUTES", "1"))
            dense = [("DENSE_SCORES", "1")]
            defines.extend(dense)
            args.extend(
                [ws.u, e.stripe, e.stores, e.mask_bytes, *ttnn.TensorAccessorArgs(ctrl).get_compile_time_args()]
            )
            block_args = [
                ctrl.buffer_address(),
                pool.mask.buffer_address(),
                pool.ready.buffer_address(),
                pool.reply_address,
            ]
            for p in pool.sorters:
                vx, vy = xy(ws.md, p)
                block_args.append(vx * 256 + vy)
            cbs = [*cbs, cb(self.cores, 9, 1, 64 * ws.u, ttnn.uint32)]
            defines.append(("STREAM_BLOCKS", "1"))
            defines.append(("BLOCK_PRIORITY", "1"))
            defines.extend([("BLOCK_PACKETS", "4"), ("BLOCK_PAD", "160")])
            cbs.append(cb(self.cores, 23, 4, 4288, ttnn.uint32))
            rd = ttnn.RuntimeArgs()
            for link, (x, y) in enumerate(self.links):
                destinations = [xy(ws.md, p) for p in ws.rankers[link::2]]
                rd[x][y] = [
                    link,
                    self.flags.buffer_address(),
                    0,
                    *(vx * 256 + vy for vx, vy in destinations),
                ]
            opts = [("PAGE_WINDOW", "4")]
            reader_common = []
            opts.append(("BLOCK_PAD", "160"))
            kernels = [
                *kernels,
                kernel(
                    "peak_stream.cpp", self.cores, dm(1, 0), [ws.t // 2], rd, reader_common, defines=[*opts, *dense]
                ),
            ]
        for chip, node in enumerate(self.nodes):
            rank = chip % 8
            slots, targets, info = ({}, [], [0] * 24)
            for offset in (1, 4, 2, 5, 3, 6, 7):
                dest = self.nodes[chip ^ offset]
                direction = ttnn.get_eth_forwarding_direction(node, dest)
                if direction not in slots:
                    slots[direction] = len(slots)
                    targets.append(dest)
                loc = (rank ^ offset) * 3
                info[loc : loc + 3] = [int(dest.chip_id), int(dest.mesh_id), slots[direction]]
            rt = ttnn.RuntimeArgs()
            for link, (x, y) in enumerate(self.links):
                dest_cores = [xy(ws.md, p) for p in ws.rankers[link::2]]
                rt[x][y] = [
                    0,
                    0,
                    self.flags.buffer_address(),
                    0,
                    rank,
                    link,
                    *self.routes[link],
                    0,
                    len(targets),
                    *info,
                    *(vx * 256 + vy for vx, vy in dest_cores),
                    *block_args,
                    self.extents[chip],
                    self.arrivals,
                ]
            all_rankers = []
            tx = kernel("exchange.cpp", self.cores, ttnn.WriterConfigDescriptor(), args, rt, all_rankers, defines)
            desc = ttnn.ProgramDescriptor(kernels=[*kernels, tx], cbs=cbs, semaphores=sems)
            for link, (x, y) in enumerate(self.links):
                plane = self.block_planes[rank][link] if pool is not None else link
                conn = ttnn.fabric_connection_rt_args(
                    ws.md, node, targets, [plane], desc, len(kernels), ttnn.CoreCoord(x, y)
                )
                desc.kernels[len(kernels)].runtime_args[x][y].extend(conn)
            coord = self.coordinates[chip]
            program[ttnn.MeshCoordinateRange(coord, coord)] = desc
        return program
