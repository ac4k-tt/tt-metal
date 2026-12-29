# SPDX-License-Identifier: Apache-2.0
"""Verify Compressor. All runtime decisions use device buffers, including the separate commit."""

from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNELS = Path(__file__).resolve().parent / "kernels"
BF, FP = (ttnn.bfloat16, ttnn.float32)


def _commit(io, users, width):
    group = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))
    cores = ttnn.CoreRangeSet([group])
    ct = [users]
    for t in io:
        ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    addresses = [t.buffer_address() for t in io]

    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNELS / "commit.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=ct,
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=addresses,
        defines=[("ACCEPT_WIDTH", str(width))],
        config=ttnn.ReaderConfigDescriptor(),
    )
    page = ttnn.CBFormatDescriptor(buffer_index=0, data_format=BF, page_size=2048)
    cb = ttnn.CBDescriptor(total_size=2048, core_ranges=cores, format_descriptors=[page])
    # Keep the optional packet after the fixed arguments in the kernel ABI.
    # The last tensor passed to generic_op must remain an actual destination.
    tensors = [io[-1], *io[:-1]] if width else io
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[]))


def _allocate(x, width, dtype, mem=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, x.shape[-2], width]), dtype, ttnn.TILE_LAYOUT, x.device(), mem
    )


@dataclass
class Weights:
    compression: ttnn.Tensor
    gamma: ttnn.Tensor
    index: ttnn.Tensor
    index_gamma: ttnn.Tensor


@dataclass
class History:
    prev: ttnn.Tensor | None
    cache: ttnn.Tensor
    head: ttnn.Tensor


@dataclass
class Output:
    cs: ttnn.Tensor | None
    z: ttnn.Tensor
    latent: ttnn.Tensor


def commit_sources(outputs, ctrl, histories, *, packet=None):
    """Read m from the on-device acceptance packet, or the explicit standalone control."""
    users = int(ctrl.shape[0])
    if (
        users not in (1, 2, 4)
        or tuple(ctrl.shape) != (users, 8)
        or ctrl.layout != ttnn.ROW_MAJOR_LAYOUT
        or (ctrl.dtype != ttnn.int32)
    ):
        raise ValueError("expected row-major INT32 control [U,8]")
    sources = (2, 8, 14)
    candidates = [outputs[layer].cs for layer in sources]
    previous = [histories[layer].prev for layer in sources]
    for tensors, rows in ((candidates, 6 * users), (previous, users)):
        if any(
            t is None or tuple(t.shape) != (1, 1, rows, 1024) or t.dtype != FP or (t.layout != ttnn.TILE_LAYOUT)
            for t in tensors
        ):
            raise ValueError("expected all three FP32 tiled source histories")
    io = [ctrl, *candidates, *previous]
    width = 0
    if packet is not None:
        # Pack1 stores U*n selected tokens followed by U accepted draft counts.
        words = int(packet.shape[-1])
        if (
            tuple(packet.shape) != (1, words)
            or words not in (users * 5, users * 7)
            or packet.dtype != ttnn.uint32
            or packet.layout != ttnn.ROW_MAJOR_LAYOUT
        ):
            raise ValueError("expected a single [answer, accepted] packet")
        width = words // users - 1
        io.append(packet)
    _commit(io, users, width)
