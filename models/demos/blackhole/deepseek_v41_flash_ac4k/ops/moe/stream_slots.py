# SPDX-License-Identifier: Apache-2.0
"""Route one payload completion per token and ordered expert position to six independent L1 counters."""

from pathlib import Path


def bind(mesh, coord, control, senders, kernels, producers, occupied):
    import ttnn

    if any(k.compile_time_args[5] or dict(k.defines).get("RETURN_PACKET_BYTES") != "10240" for k in senders):
        # A multi-wave connection must be closed before the next wave can send.
        return
    watchers = [ttnn.CoreCoord(x, 7) for x in range(4, 10)]
    if occupied.intersection((c.x, c.y) for c in watchers):
        raise ValueError("return slot counters must be disjoint from EP and ETP workers")

    def packed(where, core):
        p = ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core(mesh, where, core)
        return p.x | (p.y << 8)

    word = ttnn.get_global_semaphore_address(control.receipts)
    endpoints = []
    for sender in senders:
        peer = sender.compile_time_args[3]
        target = ttnn.MeshCoordinate(peer, coord[1])
        args = list(sender.common_runtime_args)
        sender.defines = [*sender.defines, ("SLOT_RECEIPTS", str(len(args)))]
        sender.common_runtime_args = [*args, word, *(packed(target, core) for core in watchers)]
        (core,) = ttnn.corerange_to_cores(sender.core_ranges, row_wise=True)
        endpoints.append(core)
    (reader,) = [k for k in kernels if Path(k.kernel_source).name == "record_tail.cpp"]
    # A four-slot graph may also issue two separate 12-row programs. Only
    # the tail with two record buffers consumes both windows in one launch.
    windows = 2 if "SECOND_RECORD_ARG" in dict(reader.defines) else 1
    args = list(reader.common_runtime_args)
    reader.defines = [*reader.defines, ("SLOT_RECEIPTS", str(len(args)))]
    reader.common_runtime_args = [*args, word]

    rt = ttnn.RuntimeArgs()
    for slot, core in enumerate(watchers):
        rt[core.x][core.y] = [slot]
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).resolve().with_name("moe_return_kernels") / "slot_ready.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=ttnn.CoreRangeSet({ttnn.CoreRange(watchers[0], watchers[-1])}),
            compile_time_args=[windows, len(producers)],
            runtime_args=rt,
            common_runtime_args=[word, *(packed(coord, c) for c in (*producers, *endpoints))],
            config=ttnn.ReaderConfigDescriptor(),
        )
    )
