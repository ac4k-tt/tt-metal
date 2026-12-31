# SPDX-License-Identifier: Apache-2.0
"""Eight-port EP32 return. FP32 words go directly to each token's owning reduction worker."""

from pathlib import Path

import ttnn

from ....fabric_compat import mesh_args
from ...buffers import circular_buffer
from ...recursive_halving import direct_links
from ..ep32_down_return.workspace import workspace
from ..prefill_mesh.mesh_routes import neighbor
from ..prefill_mesh.mesh_scatter import (
    MeshPlan,
    pack,
    port_groups,
    tensor_args,
)
from .program import buffer

DIR = Path(__file__).with_name("sparse")
WORKERS = 108
LINKS = 8


def topology(mesh, dg, cache):
    plans = workspace(mesh).networks
    if cache in plans:
        return plans[cache]
    if tuple(mesh.shape) != (8, 4):
        raise ValueError("Sparse return requires an 8 by 4 mesh")
    coords = [ttnn.MeshCoordinate(*divmod(i, 4)) for i in range(32)]
    nodes = [mesh.get_fabric_node_id(c) for c in coords]
    links = []
    options = mesh_args(ttnn, mesh)
    for rank, node in enumerate(nodes):
        by_direction = {}
        for d in range(4):
            edge = nodes[neighbor(rank, d)]
            if not {0, 1}.issubset(direct_links(mesh, node, edge)):
                raise ValueError(f"Two fabric links required from rank {rank} in direction {d}")
            direction = ttnn.get_eth_forwarding_direction(*options, node, edge)
            assert direction is not None and direction not in by_direction
            by_direction[direction] = d
        target = [[] for _ in range(4)]
        for i, endpoint in enumerate(nodes):
            if rank == i:
                continue
            assert endpoint.mesh_id == node.mesh_id
            d = by_direction[ttnn.get_eth_forwarding_direction(*options, node, endpoint)]
            target[d].append(i | (int(endpoint.chip_id) << 8))
        assert sum(map(len, target)) == 31
        links.append(target)
    credit = ttnn.create_global_semaphore(mesh, dg, 0)
    ttnn.synchronize_device(mesh)
    plan = MeshPlan(coords, nodes, credit)
    plan.egress = links
    plans[cache] = plan
    return plan


def _exchange(rows, y, records, meta, out, local_panels):
    mesh = y.device()
    assert tuple(records.shape) == (rows * 32, 16) and y.dtype == ttnn.float32
    assert tuple(meta.shape) == (1, 1, rows * 32, 16)
    if rows % 128 or not 128 <= rows <= 512:
        raise ValueError("Expected one to four complete routing stripes")

    def rect(x, y, width, height):
        return ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x + width - 1, y + height - 1))

    port_rect = rect(0, 0, 8, 1)
    work_rect = rect(0, 1, 12, 9)
    ports = ttnn.CoreRangeSet([port_rect])
    workers = ttnn.CoreRangeSet([work_rect])
    all_cores = ttnn.CoreRangeSet([port_rect, work_rect])
    plan = topology(mesh, workers, "_ac4k_ep32_return")
    io = [y, records, meta, out]
    key = ("ep32", rows, local_panels)
    if plan.replay(key, io):
        return
    coords, nodes = plan.coords, plan.nodes
    devices = [ttnn.CoreCoord(i, 0) for i in range(LINKS)]
    consumers = [ttnn.CoreCoord(i % 12, 1 + i // 12) for i in range(WORKERS)]
    xy = [pack(mesh.worker_core_from_logical_core(c)) for c in devices + consumers]
    slots = (rows + 63) // 64
    cb = [
        circular_buffer(all_cores, 0, slots * 6 * 5, 4096, ttnn.float32),
        circular_buffer(all_cores, 16, 4 * 5, 4096, ttnn.float32),
        circular_buffer(all_cores, 4, 544, 64, ttnn.uint32),
        circular_buffer(workers, 1, 1, 128, ttnn.uint32),
        circular_buffer(ports, 2, 5 * 8, 4096, ttnn.float32),
        circular_buffer(ports, 3, 2, 64, ttnn.uint32),
        circular_buffer(ports, 5, 32, 128, ttnn.uint32),
        circular_buffer(workers, 6, 60, 4096, ttnn.float32),
        circular_buffer(workers, 7, 2, 64, ttnn.uint32),
        circular_buffer(workers, 17, 10, 2048, ttnn.bfloat16),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in range(9)]
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[0] = modes[6] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True
    )
    cfg.unpack_to_dest_mode = modes
    flags = list(ttnn.get_fabric_kernel_defines(mesh, "Mesh"))
    gaddr = ttnn.get_global_semaphore_address(plan.credit)
    which, planes = port_groups(devices, dispatch=False)
    prog = ttnn.MeshProgramDescriptor()
    src_args = tensor_args([y, records, meta])
    common_in = xy + [y.buffer_address(), records.buffer_address(), meta.buffer_address()]

    def kernel(name, setup, cores, rt_args, common, args):
        return ttnn.KernelDescriptor(
            kernel_source=str(DIR / (name + ".cpp")),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            config=setup,
            compile_time_args=[WORKERS, rows, *args],
            common_runtime_args=common,
            runtime_args=rt_args,
            defines=(flags if name == "send" else []) + ([("LOCAL_PANELS", "1")] if local_panels else []),
        )

    for rank, (c, node) in enumerate(zip(coords, nodes, strict=True)):
        tx = [ttnn.RuntimeArgs() for _ in planes]
        a, b = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        dest = [plan.egress[rank][p // 2] for p in range(LINKS)]
        # Split 108 local producers between the eight physical senders
        # in proportion to the number of origins on each first hop.
        teams = [1] * LINKS
        for _ in range(WORKERS - LINKS):
            k = max(range(LINKS), key=lambda i: len(dest[i]) / teams[i])
            teams[k] += 1
        base = 0
        for p, port in enumerate(devices):
            cmd = dest[p]
            cnt = teams[p]
            tx[which[p]][port.x][port.y] = [p, rank, gaddr, int(node.mesh_id), base + (cnt << 8), len(cmd), *cmd]
            assert (len(cmd) * rows // 2 + cnt - 1) // cnt + 2 * slots <= 544
            for lane in range(cnt):
                w = base + lane
                core = consumers[w]
                a[core.x][core.y] = [w, rank, gaddr, p, lane, cnt, len(cmd), *cmd]
                b[core.x][core.y] = [w, rank, gaddr, p]
            base += cnt
        assert base == WORKERS
        terms = records if local_panels else meta
        kernels = [kernel("send", writer, cores, tx[i], xy, []) for i, (cores, writer, _) in enumerate(planes)]
        kernels.extend(
            kernel("load", reader, cores, tx[i], xy + [terms.buffer_address()], tensor_args([terms]))
            for i, (cores, _, reader) in enumerate(planes)
        )
        kernels.extend(
            [
                kernel("recv", ttnn.ReaderConfigDescriptor(), workers, a, common_in, src_args),
                kernel(
                    "write", ttnn.WriterConfigDescriptor(), workers, b, xy + [out.buffer_address()], tensor_args([out])
                ),
                kernel("math", cfg, workers, b, [], []),
            ]
        )
        desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cb, semaphores=sems)
        for p, port in enumerate(devices):
            edge = nodes[neighbor(rank, p // 2)]
            args = ttnn.fabric_connection_rt_args(mesh, node, [edge], [p % 2], desc, which[p], port)
            desc.kernels[which[p]].runtime_args[port.x][port.y].extend(args)
        prog[ttnn.MeshCoordinateRange(c, c)] = desc
    # Two endpoint readers each bind metadata, a worker reads three
    # tensors, and the writer binds the row-major result.
    plan.launch(key, io, prog, 6 * 32)


def supported():
    return (
        ttnn.get_fabric_config() == ttnn.FabricConfig.FABRIC_2D_TORUS_XY
        and ttnn.get_tt_fabric_max_payload_size_bytes() >= 10240
    )


def finish(y, records, meta, rows, *, local_panels=False):
    """Weight and exchange directly out of the producer L1 ring in one device program."""
    out = buffer(y.device(), (1, 1, rows, 5120), ttnn.bfloat16)
    _exchange(rows, y, records, meta, out, local_panels)
    return out


def _group(x, start, length, rows):
    """Take the same interval from each source's contiguous row range."""
    if length == rows:
        return x
    ordered = ttnn.reshape(x, [1, 32, rows, 16])
    part = ttnn.slice(ordered, [0, 0, start, 0], [1, 32, start + length, 16], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return ttnn.reshape(part, [1, 1, 32 * length, 16] if len(x.shape) == 4 else [32 * length, 16])


def combine(y, records, meta, rows, *, local_panels=False):
    """The intermediate map can be wider than an L1 return inbox."""
    outputs = []
    for i in range(0, rows, 512):
        n = min(512, rows - i)
        part = finish(y, _group(records, i, n, rows), _group(meta, i, n, rows), n, local_panels=local_panels)
        outputs.append(ttnn.to_layout(part, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    return outputs[0] if len(outputs) == 1 else ttnn.concat(outputs, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
