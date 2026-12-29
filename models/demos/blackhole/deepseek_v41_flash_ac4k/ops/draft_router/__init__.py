# SPDX-License-Identifier: Apache-2.0
"""Prepare shared projections and publish each Top3 decision directly to the EP4 dispatch pair."""

import os
import struct
from pathlib import Path
from typing import NamedTuple

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as df
from models.demos.blackhole.deepseek_v41_flash.tt import fused_swiglu_glue as sg
from models.demos.blackhole.deepseek_v41_flash.tt.router import ROUTED_GAIN

from ..attn_front.front import _merged_set
from ..buffers import circular_buffer
from ..lm_head.readout import _rectangles

ROOT = Path(__file__).resolve().parent


def supported():
    """Keep the original path for graph configurations with other activation rules."""
    return df.flag("DSV41_DRAFT_ROUTER_PRE") and os.getenv("DSV41_DRAFT_ROUTER", "fused") == "fused" and sg.enabled()


def bits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


class Dispatch(NamedTuple):
    """The shared partial is written by the same program that sends the routed activations."""

    partial: ttnn.Tensor
    tensors: tuple
    program: ttnn.ProgramDescriptor


def prepare(h, gate, shared, activity):
    md = h.device()
    rows = int(h.shape[2])
    if tuple(h.shape) != (1, 1, rows, 5120) or rows not in (6, 12, 24) or h.layout != ttnn.TILE_LAYOUT:
        raise ValueError("Draft router requires 6, 12 or 24 dense tiled rows")
    assert h.memory_config() in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG) and h.dtype == ttnn.bfloat16
    assert tuple(gate._w.shape) == (1, 1, 5120, 128) and tuple(gate._bias.shape) == (1, 1, 1, 128)
    assert tuple(shared.w01.shape) == (1, 1, 5120, 576) and tuple(shared.w2.shape) == (1, 1, 288, 5120)
    assert shared.w01.dtype == shared.w2.dtype == ttnn.bfloat8_b and gate._w.dtype == ttnn.bfloat16
    users = rows // 6
    partial = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, 5120]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
    )
    # One issuer owns the 4x6 rectangle. The last two workers reserve
    # the same input queue, so the NoC sends a rectangular packet to all.
    matrix = [(i % 4, i // 4) for i in range(24)]
    down = [(4 + i % 8, i // 8) for i in range(40)]
    activation = [(i, 6) for i in range(9)]
    pre = [(i, 7) for i in range(4)]
    feeds = [(4, 5)]
    gatecores = matrix[:4]
    gu = matrix[4:22]
    # D0 owns the entire row table, D1 sends odd rows. Five rows per
    # slot are observable. The remaining dense padding has no recipient.
    senders = [(0, 8), (1, 8)]
    top = [(i % 12, 8 + i // 12) for i in range(2, 2 + 5 * users)]
    allcores = down + matrix + activation + pre + feeds + top
    assert len(set(allcores)) == len(allcores)

    def xy(loc):
        p = md.worker_core_from_logical_core(ttnn.CoreCoord(*loc))
        return p.x, p.y

    def dest(loc):
        x, y = xy(loc)
        return x | y << 16

    def rectangles(cores):
        rects = list(_rectangles([xy(c) for c in cores]))
        return [len(rects), *[a | b << 8 | c << 16 | d << 24 for a, b, c, d in rects]]

    # CB15 must be first on both senders and on every Top3 producer.
    width = 12 if users <= 2 else 20
    cbs = [circular_buffer(_merged_set(top + senders), 15, 1, width * 32, ttnn.uint32)]

    def cb(cores, index, n, dtype):
        size = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.float32: 4096}[dtype]
        cbs.append(circular_buffer(_merged_set(cores), index, n, size, dtype))

    bf, b8, fp = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
    for j in (0, 1):
        cb(gu + activation, j, 1, bf)
    cb(activation + down, 2, 9, bf)
    for j in (3, 4, 5):
        cb(activation, j, 1, bf)
    for j in (6, 7):
        cb(pre + top, j, 4, fp)
    cb(matrix + feeds, 10, 160, bf)
    cb(gu, 11, 160, b8)
    cb(gatecores, 12, 160, bf)
    cb(gu, 13, 1, bf)
    cb(gatecores + pre, 14, 1, fp)
    for j in (15, 16, 17, 18):
        cb(pre, j, 1, fp)
    cb(down, 19, 36, b8)
    cb(down, 20, 4, bf)
    cb(top, 21, 1, bf)
    sems = [
        ttnn.SemaphoreDescriptor(id=i, core_ranges=_merged_set(allcores + (senders if i == 2 else [])), initial_value=0)
        for i in range(10)
    ]
    kernels = []

    def compute(unpack=(), sgl=False):
        cfg = (
            ttnn.ComputeConfigDescriptor()
            if sgl
            else ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
            )
        )
        if unpack:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for i in unpack:
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cfg.unpack_to_dest_mode = modes
        return cfg

    def add(name, cores, rt, config, ct=(), tensors=(), flags=()):
        args = ttnn.RuntimeArgs()
        if rt:
            for i, (x, y) in enumerate(cores):
                args[x][y] = rt(i)
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(ROOT / (str(name) + ".cpp")),
                core_ranges=_merged_set(cores),
                compile_time_args=[
                    *ct,
                    *[a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
                ],
                common_runtime_args=[t.buffer_address() for t in tensors],
                runtime_args=args,
                config=config,
                defines=list(flags),
            )
        )

    def targets(coords):
        return [len(coords), *[dest(site) for site in coords]]

    rd, wr = ttnn.ReaderConfigDescriptor, ttnn.WriterConfigDescriptor
    tx = rectangles(matrix)
    add("broadcast", feeds, lambda i: [i, *tx], wr(), tensors=[h])
    for cores, wt, peer, cols, tile_size, wi, yi in (
        (gu, shared.w01, activation, 18, 1088, 11, 13),
        (gatecores, gate._w, pre, 4, 2048, 12, 14),
    ):
        add("fetch", cores, lambda i: [i], rd(), [wi, cols, tile_size], [wt])
        add("project", cores, None, compute(), [wi, yi])
        add("send", cores, lambda i: [dest(peer[i % len(peer)]), i // len(peer)], wr(), [yi])

    add("join", activation, None, rd())
    add(
        Path(sg.KDIR) / "sg_compute",
        activation,
        lambda _: [1],
        compute((0, 1, 4, 5), sgl=True),
        [0, 1, 3, 4, 5, bits(shared.limit), bits(-shared.limit)],
    )
    dx = targets(down)
    add("act", activation, lambda i: [i, *dx], wr())
    add("down_read", down, lambda i: [i], rd(), tensors=[shared.w2])
    add("down_write", down, lambda i: [i], wr(), tensors=[partial])
    add("down", down, None, compute())

    add("logit", pre, lambda i: [i], rd(), tensors=[gate._bias])
    add(
        Path(df.KDIR) / "rp_compute",
        pre,
        None,
        compute((14, 15, 16)),
        [14, 15, 16, 17, 18, bits(1.0), bits(1.0), bits(20.0)],
        flags=[("INP_FLOAT32", "1")],
    )
    rect = targets(top)
    add("votes", pre, lambda i: [i, *rect], wr())
    add(
        "top3",
        top,
        lambda i: [i, dest(senders[0]), dest(senders[1])],
        rd(),
        [bits(gate.scale / ROUTED_GAIN), bits(1e-20), users],
        [activity],
    )
    inputs = (h, gate._w, gate._bias, shared.w01, shared.w2, activity, partial)
    return Dispatch(partial, inputs, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
