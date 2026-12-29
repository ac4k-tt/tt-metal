# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.moe_tail import KDIR, _acc, _cb, _v2
from models.demos.blackhole.deepseek_v41_flash.tt.moe_tail import make_col_tensor as make_col_tensor


def moe_tail(combine, scores, indices, mapping, col, n_cores=80, fold=None, *, expert_shards_in_every_column=False):
    fold_on = (
        fold is not None
    )  # DSV41_TAIL_FOLD=1: out = bf16(bf16(sum) + fold) in the kernel (fold bf16 TILE [1,1,T,H])
    sh = [int(v) for v in combine.shape]
    K, T, H = sh[0], sh[-2], sh[-1]
    assert T <= 32 and H % 32 == 0
    nt = H // 32
    n_cores = int(os.environ.get("DSV41_TAIL_CORES", n_cores))  # call-time arm: columns tiles per core = 160 / cores
    while nt % n_cores:
        n_cores -= 1
    tpc = nt // n_cores
    mesh = combine.device()
    mesh_cols = int(tuple(mesh.shape)[1])
    grid = mesh.compute_with_storage_grid_size()
    cores = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)][:n_cores]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)) for cx, cy in cores])
    from models.demos.blackhole.deepseek_v41_flash.tt import l1act

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, l1act.mc()
    )  # (DSV41_L1_ACT: L1 interleaved)
    rt = ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(cores):
        rt[cx][cy] = [i * tpc]
    A, S, TMP, O, RM = 0, 1, 2, 16, 4
    tilize = (
        os.environ.get("DSV41_TAIL_TILIZE", "0") == "1"
    )  # hardware tilize of row-major segments in the compute kernel (moe_tail2_*.cpp)
    bf = ttnn.bfloat16
    map_page = int(mapping.shape[-1]) * 2
    v2 = _v2()
    if v2:
        assert mesh_cols & (mesh_cols - 1) == 0
    tmp_bytes = (0 if tilize else K * T * tpc * 64) + 2 * T * 64
    if not expert_shards_in_every_column:
        tmp_bytes += 256 + map_page
    cbs = (
        [
            _cb(core_set, A, K * tpc, 2048, bf),
            _cb(core_set, S, K, 2048, bf),
            _cb(core_set, TMP, 1, (tmp_bytes + 63) // 64 * 64, bf),
            _cb(core_set, O, tpc, 2048, bf),
        ]
        + ([_cb(core_set, RM, 32 * K, tpc * 64, bf)] if tilize else [])
        + ([_cb(core_set, 5, tpc, 2048, bf), _cb(core_set, 6, tpc, 2048, bf)] if fold_on else [])
    )
    sc_page, idx_page, row_page = K * 2, K * 2, H * 2

    reader_dir = os.path.dirname(__file__) if expert_shards_in_every_column else KDIR
    debug = not expert_shards_in_every_column and bool(os.environ.get("DSV41_TAIL_DBG"))

    def kern(name, ct, cfg, common):
        row_pages = name == "record_tail_compute.cpp"
        directory = reader_dir if "reader" in name or row_pages else KDIR
        return ttnn.KernelDescriptor(
            kernel_source=f"{directory}/{name}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=ct,
            runtime_args=rt if "compute" not in name else ttnn.RuntimeArgs(),
            common_runtime_args=common,
            config=cfg,
            defines=(
                ([("TAIL_DBG", "1")] if debug and name == "moe_tail_reader.cpp" else [])
                + ([("TAIL_V2", "1")] if v2 and name == "moe_tail_reader.cpp" else [])
                + ([("TAIL_ROW_PAGES", "1")] if row_pages else [])
                + ([("TAIL_FOLD", "1"), ("CB_FOLD", "5")] if fold_on and "reader" in name else [])
                + ([("TAIL_FOLD", "1"), ("CB_FOLD", "5"), ("CB_MID", "6")] if fold_on and "compute" in name else [])
            ),
        )

    inputs = [combine, scores, indices]
    if not expert_shards_in_every_column:
        inputs.extend((mapping, col))
    if fold_on:
        inputs.append(fold)
    reader = kern(
        "moe_tail2_reader.cpp" if tilize else "moe_tail_reader.cpp",
        [RM if tilize else A, S, TMP, T, K, tpc, mesh_cols, sc_page, idx_page, map_page, row_page]
        + [arg for tensor in inputs for arg in _acc(tensor)],
        ttnn.ReaderConfigDescriptor(),
        [tensor.buffer_address() for tensor in inputs],
    )
    writer = kern("moe_tail_writer.cpp", [O, tpc] + _acc(out), ttnn.WriterConfigDescriptor(), [out.buffer_address()])
    compute_name = "moe_tail2_compute.cpp" if tilize else "moe_tail_compute.cpp"
    if tilize and expert_shards_in_every_column and K == 3:
        # EP4 Draft shares Verify's weighted reduction with an input page per row.
        compute_name = "record_tail_compute.cpp"
    compute = kern(
        compute_name,
        [tpc, K, A, S, O] + ([RM] if tilize else []),
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
        [],
    )
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    prog.custom_program_hash = (0x7A1 << 40) | (
        hash(
            (
                debug,
                v2,
                tilize,
                expert_shards_in_every_column,
                os.environ.get("DSV41_TAIL_STAGGER", "0"),
                T,
                K,
                H,
                n_cores,
                mesh_cols,
                tuple(_acc(combine)),
                tuple(_acc(scores)),
                tuple(_acc(indices)),
                map_page if expert_shards_in_every_column else tuple(_acc(mapping)),
                () if expert_shards_in_every_column else tuple(_acc(col)),
                fold_on,
                tuple(_acc(fold)) if fold_on else (),
                tuple(_acc(out)),
            )
        )
        & ((1 << 40) - 1)
    )
    ttnn.generic_op([*inputs, out], prog)
    return out
