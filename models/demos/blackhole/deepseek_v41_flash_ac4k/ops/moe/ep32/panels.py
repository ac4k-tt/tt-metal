# SPDX-License-Identifier: Apache-2.0
"""Temporary full-K panels for whole-row assistance in one EP32 layer."""

from pathlib import Path

import ttnn

from ...buffers import circular_buffer
from ..prefill_mesh.mesh_routes import neighbor
from ..prefill_mesh.mesh_scatter import pack, port_groups, tensor_args
from . import program
from .return_path import topology

DIRECTORY = Path(__file__).with_name("panels")
WORKERS = 72
COUNT = 8


class LayerPanels:
    """Keep panel storage only until this layer has consumed every row group."""

    def __init__(self):
        self.ids = None
        self.tiles = None

    def bind(self, records, weights, gather):
        if self.ids is None:
            self.ids = choose(records)
            self.tiles = gather(scatter(weights, self.ids))


def choose(records):
    rows = int(records.shape[-2])
    mesh = records.device()
    slots = COUNT
    chosen = program.buffer(mesh, (1, 16), ttnn.uint32)
    io = [records, chosen]

    def plan():
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        root = mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        rtargs = ttnn.RuntimeArgs()
        for i in range(64):
            rtargs[i % 8][i // 8] = [i]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(DIRECTORY / "choose.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            config=ttnn.ReaderConfigDescriptor(),
            runtime_args=rtargs,
            compile_time_args=[slots, rows, *tensor_args(io)],
            common_runtime_args=[records.buffer_address(), chosen.buffer_address(), root.x, root.y],
        )
        return ttnn.ProgramDescriptor(
            kernels=[kernel],
            cbs=[circular_buffer(grid, 0, rows // 64 + 384 * 4 + 1, 64, ttnn.uint32)],
            semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=grid, initial_value=0)],
        )

    program.dispatch(("choose-hot", rows, slots), io, 1, plan)
    return chosen


def scatter(w, chosen):
    """One port pair per egress. Each destination receives 1/32 of each selected expert."""
    mesh = chosen.device()
    slots = COUNT
    out = program.buffer(mesh, (1, 1, slots * 135, 4608), ttnn.uint8)
    tx = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))
    data = ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(7, 9))
    ports, group, grid = (ttnn.CoreRangeSet(g) for g in ([tx], [data], [tx, data]))
    plan = topology(mesh, group, "_ac4k_ep32_panels")
    io = [*w, chosen, out]
    key = ("pass-owner-panels", slots)
    if plan.replay(key, io):
        return out
    nodes = plan.nodes
    xy = [pack(mesh.worker_core_from_logical_core(ttnn.CoreCoord(i % 8, i // 8))) for i in range(8 + WORKERS)]
    devices = [ttnn.CoreCoord(i, 0) for i in range(8)]
    cbs = [
        circular_buffer(grid, 0, slots * 15, 576, ttnn.bfloat4_b),
        circular_buffer(ports, 2, 15 * 8, 576, ttnn.bfloat4_b),
        circular_buffer(ports, 3, 2, 64, ttnn.uint32),
        circular_buffer(grid, 4, 1, 64, ttnn.uint32),
        circular_buffer(ports, 5, 32, 128, ttnn.uint32),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(5)]
    flags = list(ttnn.get_fabric_kernel_defines(mesh, "Mesh"))
    credit = ttnn.get_global_semaphore_address(plan.credit)
    which, planes = port_groups(devices, dispatch=False)
    program_list = ttnn.MeshProgramDescriptor()

    def kernel(name, setup, cores, args, refs):
        cpp = (DIRECTORY.parent / "sparse" / "send.cpp") if name == "send" else (DIRECTORY / (name + ".cpp"))
        return ttnn.KernelDescriptor(
            kernel_source=str(cpp),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            config=setup,
            runtime_args=args,
            common_runtime_args=xy + [t.buffer_address() for t in refs],
            compile_time_args=[WORKERS, slots, *tensor_args(refs)],
            defines=[("PANEL_EXCHANGE", "1")] + (flags if name == "send" else []),
        )

    for p, (coord, node) in enumerate(zip(plan.coords, nodes, strict=True)):
        outbound = [ttnn.RuntimeArgs() for _ in planes]
        inbound = ttnn.RuntimeArgs()
        for j, endpoint in enumerate(devices):
            cmd = plan.egress[p][j // 2]
            outbound[which[j]][endpoint.x][0] = [j, p, credit, int(node.mesh_id), 0, len(cmd), *cmd]
        for j in range(WORKERS):
            inbound[j % 8][1 + j // 8] = [j, p, credit]
        kernels = [kernel("send", sender, where, outbound[i], []) for i, (where, sender, _) in enumerate(planes)]
        kernels.extend(kernel("load", reader, where, outbound[i], io) for i, (where, _, reader) in enumerate(planes))
        kernels.append(kernel("recv", ttnn.ReaderConfigDescriptor(), group, inbound, io))
        desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        for j, endpoint in enumerate(devices):
            next_hop = nodes[neighbor(p, j // 2)]
            extra = ttnn.fabric_connection_rt_args(mesh, node, [next_hop], [j % 2], desc, which[j], endpoint)
            desc.kernels[which[j]].runtime_args[j][0].extend(extra)
        program_list[ttnn.MeshCoordinateRange(coord, coord)] = desc
    plan.launch(key, io, program_list, 12 * 32)
    return out
