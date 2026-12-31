# SPDX-License-Identifier: Apache-2.0
"""L20 block owners, partial-block pinning, and persistent consumer masks."""

import ttnn

from .layer import xy
from .layout import control_bytes, extent
from .projection import cb, core_set, dm, kernel
from .selection import buffer


class BlockPool:
    """Route each L20 row to worker t//8 on one chip."""

    def __init__(self, ws, net):
        self.ws, self.net = ws, net
        self.e = e = extent(ws.t, ws.width)
        md = ws.md
        self.mask = buffer(md, ws.rankers, 1, e.mask_bytes // 4, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, zero=True)
        available = ws.free[2:]
        self.pickers = available[e.groups : 2 * e.groups]
        self.sorters = available[: e.groups] + available[2 * e.groups : 4 * e.groups]
        if len(self.sorters) != 3 * e.groups:
            raise ValueError("each L20 group needs a picker and three sorters")
        flags = self.sorters + self.pickers
        self.ready = buffer(md, flags, 1, 256, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, zero=True)
        self.reply_address = net.tx_bytes

    def descriptors(self, ctrl):
        ws, md, e = (self.ws, self.ws.md, self.e)
        picks = core_set(self.pickers)
        pair = self.pickers + self.sorters
        pages = e.capacity // 2048
        slots = (pages + 3 - 1) // 3
        shared = [
            cb(core_set(self.sorters), 20, 16 * slots, 2048, ttnn.bfloat16),
            cb(picks, 22, 2 * pages, 4096, ttnn.uint32),
        ]
        senders = self.net.links
        shared.append(cb(core_set(senders), 20, 1, 2048, ttnn.bfloat16))
        controls = [cb(core_set(pair), 9, 1, control_bytes(ws.u), ttnn.uint32)]
        cbs = [*controls, cb(picks, 17, 1, 8192, ttnn.uint32), cb(picks, 15, 1, e.mask_bytes, ttnn.uint32)]
        order = ttnn.RuntimeArgs()
        pickup, src, dst = (ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs())
        cores = core_set(self.sorters)
        fifo = cb(cores, 26, 4, 4096, ttnn.uint32)
        cbs.append(fifo)
        route = [v for point in self.net.routes for v in point]
        for i, (a, b) in enumerate(self.pickers):
            order[a][b] = [i, *route]
            pickup[a][b] = [i]
        receivers = [c for p in self.pickers for c in xy(md, p)]
        for index, (u, v) in enumerate(self.sorters):
            src[u][v] = [index]
            dst[u][v] = receivers
        control = list(ttnn.TensorAccessorArgs(ctrl).get_compile_time_args())
        read = [ws.u, e.stripe, *control]
        read_rt = [ctrl.buffer_address(), self.ready.buffer_address()]
        write = [e.mask_bytes]
        write_rt = [self.reply_address, self.net.flags.buffer_address()]
        read_rt.append(0)
        write_rt.append(0)
        consume = [("REUSE_SORT", "1"), ("FUSED_BLOCK_SORT", "1")]
        control_args = [ws.u, e.mask_bytes, *control]
        control_rt = [ctrl.buffer_address(), 0, self.ready.buffer_address()]

        def config():
            return ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=True)

        sort = core_set(self.sorters)
        kernels = [
            kernel("block_peak_read.cpp", sort, dm(1, 0), read, src, read_rt),
            kernel("block_peak_sort.cpp", sort, config(), [], ttnn.RuntimeArgs()),
            kernel("block_peak_send.cpp", sort, dm(0, 1), [], dst, [0, self.ready.buffer_address()]),
        ]
        kernels.extend(
            [
                kernel("block_read.cpp", picks, dm(1, 0), control_args, pickup, control_rt, consume),
                kernel("block_mm.cpp", picks, config(), [22], ttnn.RuntimeArgs(), defines=consume),
                kernel(
                    "block_write.cpp",
                    picks,
                    dm(0, 1),
                    write,
                    order,
                    write_rt,
                ),
            ]
        )
        return (kernels, shared + cbs)
