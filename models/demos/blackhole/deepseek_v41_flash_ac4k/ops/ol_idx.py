# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set
from models.demos.blackhole.deepseek_v41_flash.tt.ol_idx import KDIR, _zdefs
from models.demos.blackhole.deepseek_v41_flash.tt.ol_idx import keyrows_ok as keyrows_ok

from .fp4 import fp4_compute_path


def _kern(path, core_set, ct, rt, cfg, common, defines=()):
    return ttnn.KernelDescriptor(
        kernel_source=path,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=common,
        config=cfg,
        defines=_zdefs() + list(defines),
    )


def key_rows(k, U, n, kcfg):
    """k [1,1,R,128] bf16 TILE (R = U * n key rows after RoPE, row u * n + j = block index j of user u) -> list of n tensors [1,U,1,128] bf16 TILE L1 height-sharded (``kcfg``), the update tiles of
    ``paged_update_cache`` (key in row 0, the rest zero) of the block indices j, the keys fp4-simulated: ONE program replaces pad + fp4_fused + slice + to_layout(RM) + n x (slice, to_layout(TILE),
    to_memory_config). One core per 32-column tile column of the key (the per-tile fp4 blocks are independent), the FP4 compute kernel is shared with AC4K prefill.
    """
    assert keyrows_ok(k, U, n, kcfg)
    md = k.device()
    outs = [
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, U, 1, 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, kcfg)
        for _ in range(n)
    ]
    grid = md.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    cores = allc[:4]
    cset = _merged_set(cores)
    bf = ttnn.bfloat16
    CB_X, CB_ONE, CB_ABS, CB_INV, CB_SC, CB_Q, CB_OUT, CB_Z = range(8)
    cbs = [
        _cb(cset, CB_X, 2, 2048, bf),
        _cb(cset, CB_ONE, 1, 2048, bf),
        _cb(cset, CB_ABS, 1, 2048, bf),
        _cb(cset, CB_INV, 1, 2048, bf),
        _cb(cset, CB_SC, 1, 2048, bf),
        _cb(cset, CB_Q, 1, 2048, bf),
        _cb(cset, CB_OUT, 2, 2048, bf),
        _cb(cset, CB_Z, 1, 2048, bf),
    ]
    rt = (
        crt
    ) = (
        wrt
    ) = ttnn.RuntimeArgs()  # no per-core runtime arguments: the tile column is the logical x of the core (ol_core_idx)
    ucores = ttnn.corerange_to_cores(
        ttnn.num_cores_to_corerangeset(U, ttnn.CoreCoord(8, 8), row_wise=True), row_wise=True
    )
    wcommon = [o.buffer_address() for o in outs]
    for cc in ucores[:U]:
        p = md.worker_core_from_logical_core(ttnn.CoreCoord(cc.x, cc.y))
        wcommon += [p.x, p.y]
    gx = int(grid.x)
    wcommon = wcommon + [gx]
    reader = _kern(
        f"{KDIR}/fp4n_reader.cpp",
        cset,
        [CB_X, CB_ONE, 1] + _acc(k),
        rt,
        ttnn.ReaderConfigDescriptor(),
        [k.buffer_address(), gx],
    )
    writer = _kern(
        f"{KDIR}/keyrows_writer.cpp",
        cset,
        [CB_OUT, CB_Z, U, n],
        wrt,
        ttnn.WriterConfigDescriptor(),
        wcommon,
    )
    compute_path, flags = fp4_compute_path(True)
    compute = _kern(
        compute_path,
        cset,
        [CB_X, CB_ONE, CB_ABS, CB_INV, CB_SC, CB_Q, CB_OUT, 1],
        crt,
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
        [],
        defines=flags,
    )
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(
        0x0A2, os.environ.get("DSV41_OL_ZONES", "0"), U, n, tuple(_acc(k)), tuple(wcommon[n:-1]), *flags
    )
    ttnn.generic_op([k] + outs, prog)
    return outs
