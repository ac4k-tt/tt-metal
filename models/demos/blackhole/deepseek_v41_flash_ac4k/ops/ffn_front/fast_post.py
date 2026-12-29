# SPDX-License-Identifier: Apache-2.0
"""Post workers for FFNFront. One worker owns four fixed physical rows."""

from pathlib import Path

KDIR = Path(__file__).resolve().with_name("kernels")


def add_fast_post(
    kernels, cbs, q_set, post_cores, consts, control, pre, post, comb, *, full_rows=False, eps=1e-06, ss_eps=2.048e-16
):
    """Append the post stage. CB1 and the arrival semaphore are shared with 40 projection workers."""
    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _bits

    capacity = int(pre.shape[0])
    if capacity not in (12, 24) or capacity != 4 * len(post_cores) or tuple(consts.shape) != (5, 32, 32):
        raise ValueError("expected four rows per worker and five FP32 constants")
    for idx, pages in ((0, 5), (2, 1), (3, 1), (5, 1), (7, 1), (18, 1)):
        cbs.append(_cb(q_set, idx, pages, 4096, ttnn.float32))
    offsets = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(post_cores):
        offsets[x][y] = [4 * i]

    def add(name, args, runtime, config, tensors=()):
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / f"fast_post_{name}.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=q_set,
                defines=[("FFN_FULL_ROWS", "1")] if full_rows and name == "compute" else [],
                compile_time_args=args,
                runtime_args=runtime,
                common_runtime_args=[t.buffer_address() for t in tensors],
                config=config,
            )
        )

    add(
        "reader",
        [int(control.shape[-1]) * 4, capacity, 0] + _acc(consts) + _acc(control),
        offsets,
        ttnn.ReaderConfigDescriptor(),
        (consts, control),
    )
    add("writer", _acc(pre) + _acc(post) + _acc(comb), offsets, ttnn.WriterConfigDescriptor(), (pre, post, comb))
    add(
        "compute",
        [20, _bits(eps), _bits(ss_eps)],
        ttnn.RuntimeArgs(),
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
    )
