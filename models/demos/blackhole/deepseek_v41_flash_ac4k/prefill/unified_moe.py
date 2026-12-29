# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import prefill_unified_moe as _tt
from models.demos.blackhole.deepseek_v41_flash.tt.prefill_unified_moe import (
    CHECK_N,
    COLS,
    EPC,
    NUM_ROUTED,
    ROWS,
    TOPK,
    _ckc,
    build_expert_weights,
    global_expert,
)
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping, compute_constants

from ..galaxy_topology import routed_num_links

_SHARED = {}  # (id(mesh), tokens per row, ep4) -> UnifiedMoEShared


class UnifiedMoEShared(_tt.UnifiedMoEShared):
    def __init__(self, md, n_tokens, cf=None, *, ep4=False):
        self.md, self.N = md, n_tokens
        self.cf = int(os.environ.get("DSV41_UNI_CF", "4")) if cf is None else cf
        dispatch_groups = 1 if ep4 else COLS
        if ep4:
            # Every column sees every expert. All TOPK selections may target one EP rank.
            self.cf = max(TOPK, self.cf)
        assert n_tokens % 64 == 0
        self.epc, self.meta_len, self.max_buf, self.max_per_expert = compute_constants(
            n_tokens, NUM_ROUTED, TOPK, ROWS * dispatch_groups, ROWS, self.cf
        )
        table = ExpertMapping.create_dispatch_table(NUM_ROUTED, ROWS, dispatch_groups)
        self.dispatch_table = ttnn.from_torch(
            table,
            device=md,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.int32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=(
                ttnn.ReplicateTensorToMesh(md)
                if ep4
                else ttnn.ShardTensor2dMesh(md, mesh_shape=md.shape, dims=(None, 0))
            ),
        )  # per device [1, 385]
        gidx = ExpertMapping.create_global_expert_idx_table(self.epc, ROWS, dispatch_groups)
        t = ttnn.from_torch(
            gidx,
            device=md,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.uint32,
            mesh_mapper=ttnn.ShardTensor2dMesh(md, mesh_shape=md.shape, dims=(1, None if ep4 else 0)),
        )
        self.gidx = ttnn.squeeze(ttnn.squeeze(t, 0), 0)
        self.ckc = _ckc()
        self.num_links = int(os.environ.get("DSV41_UNI_LINKS", "2"))
        self.num_links = min(self.num_links, routed_num_links(md, axis=0))
        self.workers = int(os.environ.get("DSV41_UNI_WORKERS", "2"))  # worker cores per sender of the dispatch op
        self.l1_small = (
            os.environ.get("DSV41_UNI_L1SMALL", "1") == "1"
        )  # global semaphores of the CCL ops in L1_SMALL (device opened with l1_small_size > 0)


def row_topology():
    """Address all four EP ranks along a logical mesh column."""
    return ttnn.Topology.Linear


def get_shared(md, n_tokens, *, ep4=False):
    key = (id(md), n_tokens, ep4)
    if key not in _SHARED:
        _SHARED[key] = UnifiedMoEShared(md, n_tokens, ep4=ep4)
    return _SHARED[key]


def shared_tables(md):
    return {key: shared for key, shared in _SHARED.items() if shared.md is md}


def release_shared(md, *, owned=None):
    """Drop the per-mesh dispatch tables after the last trace using them has been released."""
    from models.demos.blackhole.deepseek_v41_flash.tt.reconfigure import free_tensors

    for key, shared in shared_tables(md).items():
        if owned is None or owned.get(key) is shared:
            free_tensors((shared.dispatch_table, shared.gidx))
            del _SHARED[key]


class DSV41UnifiedMoE(_tt.DSV41UnifiedMoE):
    def __init__(
        self, md, layer_id, weights=None, log=print, ring=None, gate=None, wdtype=None, *, ep4=False, expert_groups=1
    ):
        """Share decode's expert buffers with unified prefill. A third element "down4"
        identifies EP4 Down tiles grouped by four output columns within each bank."""
        self.md, self.layer_id, self.ep4 = md, layer_id, ep4
        self.expert_groups = expert_groups
        self.splitk_down4 = ring is not None and len(ring) == 3
        if ring is not None and (len(ring) not in (2, 3) or (self.splitk_down4 and (not ep4 or ring[2] != "down4"))):
            raise ValueError("expected shared (gate_up,down) weights or EP4 (gate_up,down,'down4')")
        if ep4 and ring is None:
            raise ValueError("EP4 unified prefill requires the shared decode weights")
        if ring is not None:
            epc = NUM_ROUTED // ROWS if ep4 else EPC
            self.gate_projs = [ring[0]] * epc
            self.up_projs = [ring[0]] * epc
            self.down_projs = [ring[1]] * epc
            self.lut = None
            self.gate_view = None
            from models.demos.blackhole.deepseek_v41_flash.tt import moe_place

            pi = moe_place.relabel(layer_id) if moe_place.prefill_relabel_enabled() else None
            if (
                pi is not None
            ):  # DSV41_MOE_PLACE: the in-place weights follow the placement; router ids are relabelled by pi before bincount / dispatch
                lut = torch.zeros(NUM_ROUTED, 32)
                lut[:, 0] = torch.tensor(pi) // 16
                lut[:, 1] = torch.tensor(pi) % 16
                self.lut = ttnn.from_torch(
                    lut.to(torch.bfloat16),
                    device=md,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(md),
                )
                if (
                    gate is not None
                    and os.environ.get("DSV41_MOE_PLACE_PF_GATE", "1") == "1"
                    and os.environ.get("DSV41_ROUTER", "fused") == "fused"
                ):  # the router of the prefill ranks the PERMUTED columns: its ids come out already relabelled (no extra op per window)
                    self.gate_view = self._permuted_gate(gate, pi)
                    self.gate_src = gate
        else:
            self.lut = None
            self.gate_view = None
            self.gate_projs, self.up_projs, self.down_projs = (
                weights if weights is not None else build_expert_weights(md, layer_id, log=log, wdtype=wdtype)
            )

    def forward(self, x_rm, scores, indices, upto=99, overlap=None, relabelled=False):
        """x_rm [1,N,D] bf16 ROW_MAJOR; scores [N,1,1,k] bf16 RM; indices [N,1,1,k] uint16 RM (the router outputs, N = tokens of this row)."""
        md = self.md
        N = x_rm.shape[1]
        sh = get_shared(md, N, ep4=self.ep4)
        if self.lut is not None and not relabelled:
            indices = self._relabel(indices, N)
        self.mask = sh.dispatch_table  # experts_in_dispatch_group (same table as the dispatch op)
        idx2 = ttnn.reshape(indices, [N, TOPK])
        idx_t = ttnn.to_layout(idx2, ttnn.TILE_LAYOUT)
        hist = ttnn.experimental.deepseek_prefill.masked_bincount(idx_t, self.mask, NUM_ROUTED, TOPK)
        ttnn.deallocate(idx_t)
        offsets, counts, region_offsets, _ = ttnn.experimental.deepseek_prefill.offset_cumsum(
            hist,
            cluster_axis=0,
            num_links=sh.num_links,
            experts_per_chip=sh.epc,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            use_l1_small_for_semaphores=sh.l1_small,
        )
        ttnn.deallocate(hist)
        if (
            CHECK_N and DSV41UnifiedMoE._calls < CHECK_N
        ):  # DSV41_UNI_CHECK=<n>: eager-only capacity check of the first n calls (host read: never inside a trace capture)
            DSV41UnifiedMoE._calls += 1
            ttnn.synchronize_device(md)
            devs = ttnn.get_device_tensors(counts)
            load, cmax = 0, 0
            for r in range(ROWS):
                for c in range(COLS):
                    cnt = ttnn.to_torch(devs[r * COLS + c]).reshape(-1)[:NUM_ROUTED].long()
                    gids = (
                        list(range(r * sh.epc, (r + 1) * sh.epc))
                        if self.ep4
                        else [global_expert(r, c, l) for l in range(sh.epc)]
                    )
                    chip = int(sum(-(-int(cnt[g]) // 32) * 32 for g in gids))
                    load = max(load, chip)
                    cmax = max(cmax, int(cnt[gids].max()))
            print(
                f"UNI_CHECK layer {self.layer_id} N={N}: max chip load {load} rows of {sh.max_buf} ({'OVERFLOW' if load > sh.max_buf else 'ok'}), max expert count {cmax} of {sh.max_per_expert}",
                flush=True,
            )
        if upto == 1:
            return offsets, counts, region_offsets
        idx3 = ttnn.reshape(indices, [1, N, TOPK])
        ov = None
        if (
            overlap is not None
        ):  # (SDOverlap, hook): the hook (shared expert) runs on sub-device 1 while dispatch runs on sub-device 0
            ov = overlap[0]
            ov.load()
        disp, meta = ttnn.experimental.deepseek_prefill.dispatch(
            input_tensor=x_rm,
            indices_tensor=idx3,
            expert_offsets_tensor=offsets,
            expert_dispatch_table_tensor=sh.dispatch_table,
            padding_config=None,
            scales_tensor=None,
            fp8_scaled_input=False,
            dispatch_group_size=ROWS,
            experts_per_chip=sh.epc,
            num_routed_experts=NUM_ROUTED,
            num_experts_per_tok=TOPK,
            metadata_len=sh.meta_len,
            max_dispatch_buffer_token_size=sh.max_buf,
            cluster_axis=0,
            num_links=sh.num_links,
            topology=row_topology(),
            fp8_output=False,
            subdevice_id=ov.d_id if ov is not None else None,
            num_workers_per_sender=sh.workers,
            use_l1_small_for_semaphores=sh.l1_small,
        )
        if ov is not None:
            overlap[1]()
            ov.clear()
        ttnn.deallocate(offsets)
        if upto == 2:
            return disp, meta, counts, region_offsets
        disp2 = ttnn.reshape(disp, [sh.max_buf, x_rm.shape[2]])
        if self.ep4:
            from ..ops.moe.prefill_experts import ep4_routed_experts

            out = ep4_routed_experts(
                disp2,
                region_offsets,
                counts,
                sh.gidx,
                self.gate_projs[0],
                self.down_projs[0],
                max_dispatched_tokens_per_expert=sh.max_per_expert,
                compute_kernel_config=sh.ckc,
                splitk_down4=self.splitk_down4,
                expert_groups=self.expert_groups,
            )
        elif os.environ.get("DSV41_UNI_EXPERT", "unified") == "fused":
            # moe_fused_swiglu: plain SiLU (no clamp, as the moe_compute path), output dtype selectable (bf16 default); precision experiment, see the notes
            odt = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[os.environ.get("DSV41_UNI_FUSED_OUT", "bf16")]
            out = ttnn.empty(
                disp2.shape, dtype=odt, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            fid = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2}[
                os.environ.get("DSV41_UNI_FID", "lofi")
            ]
            ttnn.experimental.deepseek_prefill.moe_fused_swiglu(
                disp2,
                self.gate_projs,
                self.up_projs,
                self.down_projs,
                counts,
                sh.gidx,
                input_m_tiles=sh.max_per_expert // ttnn.TILE_SIZE,
                core_grid=ttnn.UNIFIED_ROUTED_EXPERT_CORE_GRID,
                compute_kernel_config=ttnn.WormholeComputeKernelConfig(
                    math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=False
                ),
                activation=ttnn.RoutedExpertActivation.Silu,
                output=out,
                expert_region_offsets=region_offsets,
                read_x_at_offset=True,
            )
        else:
            thr = getattr(self, "hybrid_thr", 0)
            out = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
                disp2,
                region_offsets,
                counts,
                sh.gidx,
                self.gate_projs,
                self.up_projs,
                self.down_projs,
                max_dispatched_tokens_per_expert=sh.max_per_expert,
                compute_kernel_config=sh.ckc,
                activation=ttnn.RoutedExpertActivation.ClampedSiluGlu,
                **({"min_active_tokens": thr + 1} if thr else {}),
            )
            if thr:
                # DSV41_UNI_HYBRID=<T> (copy layers only, default OFF; T16): experts with <= T tokens run on moe_fused_swiglu (fewer, wider cores; -41 % expert op at N=1024 vs the ring) into the
                # unified op's output buffer. Needs the T16 'fused' kernel overlay (TT_METAL_KERNEL_PATH=.../t16_kernels/fused|all): there SituGlu = clamped SiLU-GLU (limit 10). Same two-launch
                # split as tt_routed_expert's hybrid path.
                ttnn.experimental.deepseek_prefill.moe_fused_swiglu(
                    disp2,
                    self.gate_projs,
                    self.up_projs,
                    self.down_projs,
                    counts,
                    sh.gidx,
                    input_m_tiles=sh.max_per_expert // ttnn.TILE_SIZE,
                    core_grid=ttnn.UNIFIED_ROUTED_EXPERT_CORE_GRID,
                    compute_kernel_config=ttnn.WormholeComputeKernelConfig(
                        math_fidelity=ttnn.MathFidelity.LoFi,
                        math_approx_mode=False,
                        fp32_dest_acc_en=False,  # the fused op refuses fp32 dest accumulation (device_operation.cpp:284)
                        packer_l1_acc=False,
                    ),
                    activation=(
                        ttnn.RoutedExpertActivation.ClampedSiluGlu
                        if os.environ.get("DSV41_UNI_HYBRID_ACT", "situ")
                        == "clamped"  # native activation of the T16 C++ patch (moe_fused_swiglu accepts ClampedSiluGlu); default: SituGlu + kernel overlay
                        else ttnn.RoutedExpertActivation.SituGlu
                    ),
                    output=out,
                    expert_region_offsets=region_offsets,
                    read_x_at_offset=True,
                    max_active_tokens=thr,
                )
        ttnn.deallocate(disp)
        if upto == 3:
            return out, meta, counts, region_offsets
        out5 = ttnn.reshape(out, [1, 1, sh.max_buf, out.shape[-1]])
        combine_counts, combine_offsets = counts, region_offsets
        if self.ep4:
            from ..ops.moe.combine import lane_metadata

            combine_counts, combine_offsets = lane_metadata(counts, region_offsets, sh.epc)
        comb = ttnn.experimental.deepseek_prefill.combine(
            out5,
            meta,
            combine_counts,
            combine_offsets,
            dispatch_group_size=ROWS,
            experts_per_chip=sh.epc,
            num_experts_per_tok=TOPK,
            seq_len_per_chip=N,
            cluster_axis=0,
            num_links=sh.num_links,
            topology=row_topology(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            init_zeros=False,
            use_fp8_combine=False,
            use_l1_small_for_semaphores=sh.l1_small,
        )
        if self.ep4:
            ttnn.deallocate(combine_counts)
            ttnn.deallocate(combine_offsets)
        ttnn.deallocate(out)
        ttnn.deallocate(meta)
        ttnn.deallocate(counts)
        ttnn.deallocate(region_offsets)
        if upto == 4:
            return comb
        w5 = ttnn.reshape(scores, [1, 1, N, TOPK, 1])
        i5 = ttnn.reshape(indices, [1, 1, N, TOPK])
        summed = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            comb, w5, i5, sh.dispatch_table, expert_dim=3, output_memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(comb)
        return summed


def reduce_scatter_tokens(part, cc, piece=None, mode=None, free=True):
    """[1,1,N,D] per-column partial sums, rows ordered [column c][own chunk g][32] -> [1,1,N/8,D] = this column's own rows summed over the 8 columns
    (reduce-scatter over the token dim; ``piece`` > 0 splits it into reduce-scatters of 8 x piece/8 rows taken from every column block: larger
    reduce-scatters corrupted a tile-row block on this build in the attention all-reduce, see DSV41PrefillAttention._allreduce).
    """
    R = part.shape[2]
    mode = (
        os.environ.get("DSV41_UNI_RS", "hidden") if mode is None else mode
    )  # (rel7: default hidden as in rel6. tokens is slot-parity independent and ~2% faster, but on this build reduce_scatter_minimal_async over the token dim corrupted
    # 8-11 of 512 32-row blocks per N=4096 call on .46 (rel7/RESULT.md); hidden sums the 8 columns in a 256-row-block-parity dependent order -> slot-parity dependent prefill)
    if mode == "hidden":
        # reduce-scatter over the HIDDEN dim (the generic ttnn.reduce_scatter the deepseek_prefill reduce module uses) + all_to_all to own tokens
        rs_links = (
            int(os.environ.get("DSV41_UNI_RS_LINKS", "0")) or cc.num_links
        )  # parity probe: links of this reduce-scatter
        rs_fp32 = os.environ.get("DSV41_UNI_RS_FP32", "0") == "1"  # parity probe: the 8-column sum in fp32
        src = ttnn.typecast(part, ttnn.float32) if rs_fp32 else part
        r_ = ttnn.reduce_scatter(
            src,
            dim=3,
            cluster_axis=1,
            num_links=rs_links,
            topology=cc.topology,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if rs_fp32:
            ttnn.deallocate(src)
            r32, r_ = r_, ttnn.typecast(r_, ttnn.bfloat16)
            ttnn.deallocate(r32)
        if free:
            ttnn.deallocate(part)
        out = ttnn.experimental.all_to_all_async_generic(
            r_, in_dim=3, out_dim=2, num_links=cc.num_links, topology=cc.topology, cluster_axis=1
        )
        ttnn.deallocate(r_)
        return out
    piece = int(os.environ.get("DSV41_UNI_RS_PIECE", "0")) if piece is None else piece
    kw = dict(
        dim=2,
        multi_device_global_semaphore=None,
        num_links=cc.num_links,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        topology=cc.topology,
        cluster_axis=1,
        barrier_semaphore=None,
    )

    def rs(t):
        k = dict(
            kw,
            multi_device_global_semaphore=cc.get_rs_ping_pong_semaphore(),
            barrier_semaphore=cc.get_barrier_semaphore(),
        )
        return ttnn.experimental.reduce_scatter_minimal_async(t, **k)

    if not piece:
        out = rs(part)
        ttnn.deallocate(part)
        return out
    per = R // COLS  # rows per column block
    m = piece // COLS  # rows of every column block per piece
    outs = []
    for q in range(0, per, m):
        slabs = [ttnn.slice(part, [0, 0, c * per + q, 0], [1, 1, c * per + q + m, part.shape[3]]) for c in range(COLS)]
        pc = ttnn.concat(slabs, dim=2)
        for t in slabs:
            ttnn.deallocate(t)
        outs.append(rs(pc))
        ttnn.deallocate(pc)
    ttnn.deallocate(part)
    out = ttnn.concat(outs, dim=2)
    for o in outs:
        ttnn.deallocate(o)
    return out


def route_cols(gate, hh_own, h, mc, cc, mode=None, dbg=None, vl=None, pad=None, *, gather_rows=None):
    """Exchange the six IDs and BF16 weights in rank order using whole TP8 tiles."""
    mode = os.environ.get("DSV41_UNI_ROUTE", "own") if mode is None else mode
    if gather_rows is None or mode != "own" or os.environ.get("DSV41_UNI_ROUTER", "batched") != "batched":
        return _tt.route_cols(gate, hh_own, h, mc, cc, mode=mode, dbg=dbg, vl=vl, pad=pad)
    n = hh_own.shape[2]
    gy = int(os.environ.get("DSV41_PF_RT_GY", "0")) or min(4, max(1, n // 128))
    scores, ids = gate._forward_fused(hh_own, grid=(gy, 8), vl=vl)

    def tile(tensor):
        rows = ttnn.reshape(tensor, [1, 1, n, TOPK])
        return ttnn.typecast(ttnn.to_layout(rows, ttnn.TILE_LAYOUT), ttnn.float32)

    ix, sc = tile(ids), tile(scores)
    if pad is not None:
        keep = ttnn.rsub(pad, 1.0)
        masked_ix = ttnn.add(ttnn.multiply(ix, keep), ttnn.multiply(pad, float(NUM_ROUTED)))
        masked_sc = ttnn.multiply(sc, keep)
        for tensor in (ix, sc, keep):
            ttnn.deallocate(tensor)
        ix, sc = masked_ix, masked_sc
    packed = ttnn.concat([ix, sc], dim=3)
    gathered = gather_rows(packed)
    if dbg is not None:
        dbg.extend([packed, gathered])
    rows = ttnn.to_layout(gathered, ttnn.ROW_MAJOR_LAYOUT)

    def unpack(start, dtype):
        part = ttnn.slice(rows, [0, 0, 0, start], [1, 1, COLS * n, start + TOPK])
        return ttnn.reshape(ttnn.typecast(part, dtype), [COLS * n, 1, 1, TOPK])

    all_ids = unpack(0, ttnn.uint16)
    all_scores = unpack(TOPK, ttnn.bfloat16)
    return all_scores, all_ids, (scores, ids, ix, sc)


def moe_cols(um, gate, hh_own, mc, cc, overlap=None, vl=None, pad=None, *, gather_rows=None):
    """Column-split MoE of a whole chunk. hh_own [1,1,n,D] tile bf16: the (n = N/8) normed hidden rows THIS column owns (own 32-token chunks in order).
    Routes the own rows (router per 32 rows), all-gathers hidden + routing over the 8 columns (row order [column][own chunk][32]: dispatch does not
    care about the token order), runs the pipeline and reduce-scatters the column partial sums back -> [1,1,n,D] (own rows, same order).
    ``vl`` [1,1,n,1] fp32 tile (optional): 1 for the own rows inside an image span, which route with the gate's ``bias_vl``.
    """
    D = hh_own.shape[3]
    h = gather_rows(hh_own) if gather_rows is not None else mc.allgather(hh_own, cc, axis=1, dim=2)
    gv = getattr(um, "gate_view", None)
    pre = (
        gv is not None
        and gate is um.gate_src
        and os.environ.get("DSV41_UNI_ROUTE", "own") == "own"
        and os.environ.get("DSV41_UNI_ROUTER", "batched") == "batched"
    )  # placement: the permuted router already returns relabelled ids
    sc_all, ix_all, junk = route_cols(gv if pre else gate, hh_own, h, mc, cc, vl=vl, pad=pad, gather_rows=gather_rows)
    x_rm = ttnn.reshape(ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT), [1, h.shape[2], D])
    ttnn.deallocate(h)
    part = um.forward(x_rm, sc_all, ix_all, overlap=overlap, relabelled=pre)
    for t_ in (x_rm, sc_all, ix_all) + tuple(junk):
        ttnn.deallocate(t_)
    return reduce_scatter_tokens(part, cc)
