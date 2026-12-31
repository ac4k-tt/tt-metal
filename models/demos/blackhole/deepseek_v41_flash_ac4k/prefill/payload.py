# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build the serving payload and convert BF16 cache entries without the bring-up test harness."""

import numpy as np
import torch

PAD_ID = 0xFFFFFFFF


def natural_ids(req_ids, start, end, chunk):
    """int64 [chunk]: ids[start:end] then PAD_ID (what the read-back returns)."""
    nat = np.full(chunk, PAD_ID, dtype=np.int64)
    nat[: end - start] = np.asarray(req_ids[start:end], dtype=np.int64) & 0xFFFFFFFF
    return nat


def ring_sdpa_reshuffle(tokens, c_start: int, intra: int, n_c: int, w: int) -> np.ndarray:
    """Literal port of engine/include/engine/runtime/ring_sdpa_reshuffle.hpp:31-68 (output device-major)."""
    inp = np.asarray(tokens).reshape(-1)
    vol = n_c * w
    assert inp.size == vol, (inp.size, vol)
    out = np.empty(vol, dtype=inp.dtype)
    out[c_start * w : c_start * w + (w - intra)] = inp[: w - intra]
    out[c_start * w + (w - intra) : c_start * w + w] = inp[vol - intra :]
    for k in range(1, n_c):
        col = (c_start + k) % n_c
        s = (w - intra) + (k - 1) * w
        out[col * w : col * w + w] = inp[s : s + w]
    return out


def server_payload(chunk_tokens, start: int, end: int, *, chunk: int, sp: int) -> np.ndarray:
    """What the H2D stream delivers for one chunk: the prompt slice padded with PAD_ID to `chunk`
    (prefill_writer.cpp:93-97), reshuffled with kv_offset = actual_start when sp > 1 (prefill_pipeline.cpp:146-153),
    as the [sp, 1, chunk / sp] uint32 global tensor (runner_utils.make_h2d_spec, sharded over mesh axis 0)."""
    w = chunk // sp
    t = np.asarray(chunk_tokens, dtype=np.int64).reshape(-1)[: end - start].astype(np.uint32)
    buf = np.full(chunk, PAD_ID, dtype=np.uint32)
    buf[: t.size] = t
    if sp > 1:
        buf = ring_sdpa_reshuffle(buf, (start // w) % sp, start % w, sp, w)
    return buf.reshape(sp, 1, w)


def payload_tensor(mesh_device, payload: np.ndarray):
    """The H2D global tensor [sp, 1, chunk / sp] uint32 ROW_MAJOR DRAM, sharded over mesh axis 0, replicated over
    axis 1 (prefill_runner.py H2D_MAPPER_CONFIG)."""
    import ttnn

    return ttnn.from_torch(
        torch.from_numpy(payload.astype(np.int64)).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.create_mesh_mapper(
            mesh_device, ttnn.MeshMapperConfig(placements=[ttnn.PlacementShard(0), ttnn.PlacementReplicate()])
        ),
    )


def bf16_to_e4m3_np(bits):
    """Match the device KV scatter conversion. uint16 bf16 bit patterns (any shape) -> uint8 e4m3fn bytes: RNE, saturating at 448 (0x7E), inf -> +-0x7E,
    NaN -> +-0x7F, bf16 subnormals (exponent 0) -> +-0, e4m3 subnormals by shift with RNE. (torch's float8_e4m3fn cast differs: out-of-range -> NaN, not saturation.)
    """
    b = np.asarray(bits, dtype=np.uint32)
    sign = (b >> 8) & 0x80
    e = (b >> 7) & 0xFF
    m = b & 0x7F
    ef = e.astype(np.int32) - 127 + 7
    mant = m >> 4
    rem = m & 0xF
    v = (ef.astype(np.int64) << 3) | mant
    up = (rem > 8) | ((rem == 8) & ((mant & 1) == 1))
    v = v + up
    v = np.minimum(v, 0x7E)
    norm = sign | v.astype(np.uint32)
    sh = 125 - e.astype(np.int32)
    M = (128 | m).astype(np.int64)
    shc = np.clip(sh, 1, 31)
    vs = M >> shc
    rems = M & ((1 << shc) - 1)
    half = 1 << (shc - 1)
    vs = vs + ((rems > half) | ((rems == half) & ((vs & 1) == 1)))
    sub = np.where(sh > 9, sign, sign | vs.astype(np.uint32))
    out = np.where(ef >= 1, norm, sub)
    out = np.where(e == 0, sign, out)
    out = np.where(e == 0xFF, sign | np.where(m != 0, 0x7F, 0x7E), out)
    return out.astype(np.uint8)
