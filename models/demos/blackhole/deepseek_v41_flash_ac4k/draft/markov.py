# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Select five consecutive proposals and predict their acceptance probabilities."""

import os

import ttnn

from ..upstream.flash.tt import draft_fused as _DF
from . import BLOCK


def supports_chain(draft, logits):
    return (
        _DF.flag("DSV41_DRAFT_MCHAIN")
        and os.environ.get("DSV41_DRAFT_PAIRSEL_TILES", "1") == "1"
        and _DF.flag("DSV41_DRAFT_ARGPACK")
        and _DF.flag("DSV41_DRAFT_MADD")
        and _DF.mchain_ok(logits, draft.head_m, draft.embed_m, draft.U, int(logits.shape[2]))
    )


def supports_packet(draft):
    return (
        draft.blocks is not None
        and draft.blocks.users == draft.U
        and draft.projection is not None
        and os.environ.get("DSV41_DRAFT_CONF_RM", "1") == "1"
        and os.environ.get("DSV41_DRAFT_PAIRSEL", "0") == "1"
        and _DF.flag("DSV41_DRAFT_PAIRSEL_TILE")
        and _DF.flag("DSV41_DRAFT_CONFBF")
        and _DF.flag("DSV41_DRAFT_CONFQ")
        and supports_chain(draft, draft.projection.out)
    )


def run_chain(draft, tok_rows, lrm):
    """Each of the five positions consumes the preceding TP8 winner."""
    U, T, R = draft.U, draft.T_d, int(lrm.shape[2])
    kw = {"lean_ag": True} if getattr(draft.mesh_config, "_dsv41_lean", False) else {}
    drafts, me_all = _DF.mchain_alloc(draft.md, U, R)
    src = tok_rows
    trid = os.environ.get("DSV41_DRAFT_MCHAIN_TRID", "1") == "1"
    for i in range(BLOCK):
        pair = _DF.markov_step(
            i, src, lrm, draft.head_m, draft.embed_m, draft.head.shard, draft.cols, U, T, drafts, me_all, trid=trid
        )
        src = draft.mesh_config.allgather(pair, draft.ccl, axis=1, dim=3, **kw)
    _DF.markov_final(src, draft.embed_m, draft.head.shard, draft.cols, U, T, drafts)
    return drafts, me_all


def select_proposals(draft, tok_rows, xb, logits, *, row_major):
    """Read the local vocabulary shard and the hidden rows before the MTP norm."""
    U, T, R = draft.U, draft.T_d, int(logits.shape[2])
    toks, lgs, mes = [], [], []
    conf_rm = os.environ.get("DSV41_DRAFT_CONF_RM", "1") == "1"
    lrm = logits
    if row_major and logits.layout != ttnn.ROW_MAJOR_LAYOUT:
        lrm = ttnn.to_layout(
            logits, ttnn.ROW_MAJOR_LAYOUT
        )  # untilize once; the 5 steps slice / add / argmax in row-major
    V8 = logits.shape[3]
    # DSV41_DRAFT_PAIRSEL=1 (bit-identical): the 8-column reduction of the sampler + the markov-embedding lookup of the next step are ONE scalar-core program (pair_select.py)
    pairsel = row_major and conf_rm and os.environ.get("DSV41_DRAFT_PAIRSEL", "0") == "1" and U <= 32
    me_next = me_next_t = None
    sel_tile = pairsel and _DF.flag("DSV41_DRAFT_PAIRSEL_TILE")
    confbf = conf_rm and _DF.flag("DSV41_DRAFT_CONFBF")
    if sel_tile and confbf and supports_chain(draft, lrm):
        drafts, me_all = run_chain(draft, tok_rows, lrm)
        cx, cm = draft._conf_bf()
        conf = ttnn.add(
            ttnn.matmul(xb, cx, compute_kernel_config=draft.ckc, dtype=ttnn.float32),
            ttnn.matmul(me_all, cm, compute_kernel_config=draft.ckc, dtype=ttnn.float32),
        )
        return {"tokens": _DraftRows(drafts, U), "logits": [], "conf": conf, "drafts": drafts}
    tok = ttnn.slice(tok_rows, [0, 0], [U, 1])
    for i in range(BLOCK):
        if conf_rm:
            if me_next is not None:
                me_rm = me_next
            else:
                me_rm = ttnn.reshape(
                    ttnn.embedding(tok, draft.embed_m, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16),
                    [1, 1, U, 256],
                )  # row-major
            mes.append(me_rm)
            me = me_next_t if me_next_t is not None else ttnn.to_layout(me_rm, ttnn.TILE_LAYOUT)
        else:
            me = ttnn.reshape(
                ttnn.embedding(tok, draft.embed_m, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16), [1, 1, U, 256]
            )
            mes.append(me)
        bias = ttnn.matmul(me, draft.head_m, compute_kernel_config=draft.ckc, dtype=ttnn.float32, **draft._bias_kw)
        if row_major:
            tp = os.environ.get("DSV41_DRAFT_PAIRSEL_TILES", "1") == "1"
            madd = (
                pairsel
                and tp
                and _DF.flag("DSV41_DRAFT_ARGPACK")
                and _DF.flag("DSV41_DRAFT_MADD")
                and _DF.madd_ok(lrm, bias, U)
            )
            lg = None
            if (
                not madd
            ):  # (with DSV41_DRAFT_MADD the biased logits exist only inside the fused program; nothing reads them)
                lg = ttnn.add(
                    ttnn.slice(lrm, [0, 0, i * U, 0], [1, 1, (i + 1) * U, V8]),
                    ttnn.to_layout(bias, ttnn.ROW_MAJOR_LAYOUT),
                )
            if pairsel:
                from ..upstream.flash.tt.pair_select import pair_select

                if madd:
                    kw = {"lean_ag": True} if getattr(draft.mesh_config, "_dsv41_lean", False) else {}
                    pair = draft.mesh_config.allgather(
                        _DF.madd_argpack(lrm, i * U, bias), draft.ccl, axis=1, dim=3, **kw
                    )
                elif tp and _DF.flag("DSV41_DRAFT_ARGPACK") and U <= 16:
                    kw = {"lean_ag": True} if getattr(draft.mesh_config, "_dsv41_lean", False) else {}
                    pair = draft.mesh_config.allgather(_DF.argpack(lg), draft.ccl, axis=1, dim=3, **kw)
                else:
                    pair = draft.head.sample_pair_rm(lg, draft.mesh_config, draft.ccl, tile_pairs=tp)
                if sel_tile and i + 1 < BLOCK:
                    tok, me_next, me_next_t = pair_select(
                        pair, draft.head.shard, draft.embed_m, tile_pairs=tp, tile_out=True
                    )
                else:
                    tok, me_next = pair_select(pair, draft.head.shard, draft.embed_m, tile_pairs=tp)
            else:
                tok = draft.head.sample_global_rm(lg, draft.mesh_config, draft.ccl)
        else:
            lg = ttnn.add(ttnn.slice(logits, [0, 0, i * U, 0], [1, 1, (i + 1) * U, V8]), bias)
            tok = draft.head.sample_global(
                lg, draft.mesh_config, draft.ccl
            )  # [U,1] uint32 row-major, identical on every device
        if lg is not None:
            lgs.append(lg)
        toks.append(tok)
    # DSV41_DRAFT_CONFBF=1: bf16 operands with an fp32 output. The confidence weights, xb and the markov embeddings hold bf16 values, so the
    # products and the fp32 sums are those of the fp32 operands (one-chip test confbf) and the typecast of xb goes away.
    if conf_rm:  # [R,256] row-major (block-index-major like the rows, zero pad rows up to R), tilized once
        me_all = ttnn.to_layout(
            ttnn.concat(mes + ([draft.me_pad_rm] if R != T else []), dim=2),
            ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16 if confbf else ttnn.float32,
        )  # [1,1,R,256]
    else:
        me_all = ttnn.typecast(ttnn.concat(mes, dim=2), ttnn.float32)  # [1,1,T,256] block-index-major like the rows
        if R != T:
            me_all = ttnn.concat([me_all, draft.me_pad], dim=2)  # [1,1,R,256]: same row count as xb
    if confbf:
        cx, cm = draft._conf_bf()
        cxo = (
            _DF.xmm_spill("draft_conf", xb, cx, draft.ckc, ttnn.float32) if _DF.flag("DSV41_XMM_CONF") else None
        )  # (default off, bit-identical: the one-core spill-path matmul, its weight streamed with transaction ids in flight)
        conf = ttnn.add(
            cxo if cxo is not None else ttnn.matmul(xb, cx, compute_kernel_config=draft.ckc, dtype=ttnn.float32),
            ttnn.matmul(me_all, cm, compute_kernel_config=draft.ckc, dtype=ttnn.float32),
        )
    else:
        conf = ttnn.add(
            ttnn.matmul(ttnn.typecast(xb, ttnn.float32), draft.conf_x, compute_kernel_config=draft.ckc),
            ttnn.matmul(me_all, draft.conf_m, compute_kernel_config=draft.ckc),
        )
    return {"tokens": toks, "logits": lgs, "conf": conf}


class _DraftRows:
    """``tokens`` of a DSV41_DRAFT_MCHAIN draft: the drafts tensor [5U,1] (block-index-major) seen as the list of the 5 [U,1] token tensors; each
    item is a slice made when it is read (eager users: seeding, tests, the chunked drafter), so a traced round that only reads ``drafts`` runs none.
    """

    def __init__(self, drafts, U):
        self.drafts, self.U = drafts, U

    def __len__(self):
        return BLOCK

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(BLOCK))]
        if not -BLOCK <= i < BLOCK:
            raise IndexError(i)
        i %= BLOCK
        return ttnn.slice(self.drafts, [i * self.U, 0], [(i + 1) * self.U, 1])

    def __iter__(self):
        return (self[i] for i in range(BLOCK))
