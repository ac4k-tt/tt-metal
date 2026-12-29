# SPDX-License-Identifier: Apache-2.0
"""Direct all-layer MTP ring publication. The final two tiles use exactly the QK rotation."""

from pathlib import Path

import ttnn

from ..buffers import circular_buffer

ROOT = Path(__file__).resolve().parent


def publish(kvs, caches, pos, c, s, indices, *, activity=None):
    md = pos.device()
    rows = int(pos.shape[0])
    width = len(indices)
    users = rows // width
    if users not in (1, 2, 4) or width not in (4, 6) or users * width != rows:
        raise ValueError("invalid MTP history geometry")
    if len(caches) != 3 or len(kvs) != 3:
        raise ValueError("expected three MTP layers")
    for values, cache in zip(kvs, caches, strict=True):
        if tuple(values.shape) != (1, 1, rows, 512) or tuple(cache.shape) != (users, 1, 192, 512):
            raise ValueError("expected 512 columns and one 192-row MTP page per slot")
    if any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT for t in (*kvs, *caches)):
        raise ValueError("MTP history requires tiled BF16")
    # SampleRows publishes 32 words. The compact handoff carries the
    # same ID and position in its first two words.
    control = tuple(pos.shape) in ((rows, 2), (rows, 32))
    if tuple(pos.shape) != (rows,) and not (control and int(pos.buffer_page_size()) == 4 * int(pos.shape[1])):
        raise ValueError("expected positions or one control page per row")
    if any(tuple(t.shape) != (rows,) for t in indices) or any(
        t.dtype != ttnn.int32 or t.layout != ttnn.ROW_MAJOR_LAYOUT for t in (pos, *indices)
    ):
        raise ValueError("expected int32 positions and a masked index per row")
    if int(pos.buffer_page_size()) > 128:
        raise ValueError("history position page exceeds the per-worker control region")
    if any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.ROW_MAJOR_LAYOUT or int(t.shape[-1]) != 64 for t in (c, s)):
        raise ValueError("expected compact 64-column BF16 angle tables")
    grid = ttnn.num_cores_to_corerangeset(rows * 3, md.compute_with_storage_grid_size(), row_wise=True)
    rt = ttnn.RuntimeArgs()
    for rank, core in enumerate(ttnn.corerange_to_cores(grid, row_wise=True)):
        rt[core.x][core.y] = [rank // rows, rank % rows]

    def kernel(name, cfg, tensors, accessors):
        return ttnn.KernelDescriptor(
            kernel_source=str(ROOT / (name + ".cpp")),
            core_ranges=grid,
            runtime_args=rt,
            config=cfg,
            compile_time_args=[rows, width, int(pos.buffer_page_size())]
            + [v for x in accessors for v in ttnn.TensorAccessorArgs(x).get_compile_time_args()],
            common_runtime_args=[x.buffer_address() for x in tensors],
        )

    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    flags = [] if activity is None else [activity]
    kernels = [
        kernel("rope", ttnn.ReaderConfigDescriptor(), [*kvs, pos, c, s, *indices], [kvs[0], pos, c, indices[0]]),
        kernel(
            "publish",
            ttnn.WriterConfigDescriptor(),
            [*kvs, *caches, *indices, *flags],
            [kvs[0], caches[0], indices[0], *flags],
        ),
        kernel("rotate", cc, [], []),
    ]
    if control:
        kernels[0].defines = [("DRAFT_CONTROL", "1")]
    if activity is not None:
        if tuple(activity.shape) != (1, 32) or activity.dtype != ttnn.int32 or activity.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError("expected a 128-byte Draft activity page")
        kernels[1].defines = [("DRAFT_ACTIVITY", "1")]
    cbs = [circular_buffer(grid, i, 2, 2048, ttnn.bfloat16) for i in range(3)]
    cbs.extend(circular_buffer(grid, i, 1, size, ttnn.uint32) for i, size in ((3, 512), (4, 3072)))
    ttnn.generic_op(
        [*kvs, *caches, pos, c, s, *indices, *flags], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    )
