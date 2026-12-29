# SPDX-License-Identifier: Apache-2.0
"""A sharded BF16 mailbox keeps the rank data in L1 through candidate packing."""

import torch
import ttnn

from .layout import control_bytes
from .projection import cb, core_set, dm, kernel


def buffer(md, work, height, width, dtype, layout, *, zero=False):
    cores = core_set(work)
    config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, [height, width], ttnn.ShardOrientation.ROW_MAJOR),
    )
    shape = [len(work) * height, width]
    if zero:
        return ttnn.from_torch(
            torch.zeros(shape, dtype=torch.int32),
            dtype=dtype,
            layout=layout,
            device=md,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
            memory_config=config,
        )
    return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, md, config)


def descriptors(work, ctrl, flags, packed, width, ratio, exchange, pool, sorters):
    u = ctrl.shape[0]
    workers = core_set(work)
    defines = [("SLOT_PAGES", "1"), ("DENSE_SCORES", "1"), ("BF16_REBUILD", "1"), ("REUSE_SORT", "1")]
    if u == 4:
        defines.append(("LOCAL_PRESORT", "1"))
    defines.append(("RANKED_PREFIX", "1"))
    rt = ttnn.RuntimeArgs()
    read_args = [ctrl.buffer_address(), flags.buffer_address(), 0]
    write_args = [packed.buffer_address(), read_args[2], 0]
    write_compile = list(ttnn.TensorAccessorArgs(packed).get_compile_time_args())
    read_args.append(0)
    write_args.append(0)
    write_args.extend((exchange.tx_address, exchange.flags.buffer_address()))
    if pool is not None:
        if ratio != 1:
            raise ValueError("L20 generation uses the full TP8 route")
        defines.append(("BUILD_BLOCKS", "1"))
        read_args.append(exchange.flags.buffer_address())
        write_args.extend((pool.mask.buffer_address(), pool.e.mask_bytes))
    read_args.append(exchange.arrivals)
    for i, (x, y) in enumerate(work):
        coords = exchange.routes[i % 2]
        pre_meta, targets = sorters
        ranker = ctrl.device().worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        spare = [a << 8 | b for a, b in targets]
        rt[x][y] = [i, *coords, 0, 0, ranker.x, ranker.y, pre_meta.buffer_address(), *spare]
    read = [width, 4, u, ratio, *ttnn.TensorAccessorArgs(ctrl).get_compile_time_args()]
    kernels = [
        kernel("select_read.cpp", workers, dm(1, 0), read, rt, read_args, defines),
        kernel(
            "select_mm.cpp",
            workers,
            ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=True),
            [],
            ttnn.RuntimeArgs(),
            defines=defines,
        ),
        kernel("select_write.cpp", workers, dm(0, 1), write_compile, rt, write_args, defines),
    ]
    cbs = [
        cb(workers, 9, 1, control_bytes(u), ttnn.uint32),
        cb(workers, 10, 1, 32, ttnn.uint32),
        cb(workers, 17, 1, 4096, ttnn.uint32),
        cb(workers, 23, 1, 1024, ttnn.uint32),
    ]
    dtype, size = (ttnn.uint16, 2048)
    cbs.append(cb(workers, 22, 1, size, dtype))
    cbs.append(cb(workers, 27, 1, 2048, ttnn.uint16))
    scores_in = cb(core_set([*work, *exchange.links]), 11, 8, 4096, ttnn.uint32)
    cbs += [
        scores_in,
        cb(workers, 12, 1, 4096, ttnn.uint32),
        cb(workers, 14, 1, 2048, ttnn.uint32),
        cb(workers, 18, 1, 4096, ttnn.uint32),
        cb(workers, 19, 1, 4096, ttnn.uint32),
    ]
    cbs.append(cb(workers, 25, 8, 4096, ttnn.uint32))
    return (kernels, cbs)
