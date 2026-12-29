# SPDX-License-Identifier: Apache-2.0
"""Produce the five DSpark decisions and quantized confidence in one TP8 program."""

import struct
from pathlib import Path

import ttnn

from ...fabric_compat import mesh_args
from ..attn_front.front import _merged_set
from ..buffers import circular_buffer
from ..lm_head.readout import _rectangles
from ..recursive_halving import cube_routes

ROOT = Path(__file__).resolve().parent
COLUMNS = 16160
GROUP = 11


def _grid(points):
    return _merged_set([(p.x, p.y) for p in points])


def _encode(c):
    return c.x | c.y << 16


def _kernel(name, workers, cfg, ct=(), rt=None, tensors=(), flags=()):
    return ttnn.KernelDescriptor(
        kernel_source=str(ROOT / (name + ".cpp")),
        core_ranges=workers,
        config=cfg,
        compile_time_args=[*ct, *[a for x in tensors for a in ttnn.TensorAccessorArgs(x).get_compile_time_args()]],
        common_runtime_args=[t.buffer_address() for t in tensors],
        runtime_args=rt if rt is not None else ttnn.RuntimeArgs(),
        defines=list(flags),
    )


class DraftSelection:
    """Retain the model's weight handles. Credits are shared by all proposal widths."""

    def __init__(self, mesh, users, head, embedding, conf_x, conf_m):
        if users not in (1, 2, 4) or tuple(mesh.shape) not in ((1, 8), (4, 8)):
            raise ValueError("DSpark requires one, two or four slots per TP8 group")
        for weight, shape in ((head, (1, 1, 256, COLUMNS)), (conf_x, (1, 1, 5120, 32)), (conf_m, (1, 1, 256, 32))):
            if tuple(weight.shape) != shape or weight.layout != ttnn.TILE_LAYOUT or weight.dtype != ttnn.bfloat16:
                raise ValueError("unexpected DSpark Markov or confidence matrix")
        if (
            tuple(embedding.shape) != (8 * COLUMNS, 256)
            or embedding.dtype != ttnn.bfloat16
            or embedding.layout != ttnn.ROW_MAJOR_LAYOUT
        ):
            raise ValueError("expected the replicated Markov embedding table")
        self.users = users
        self.mesh = mesh
        self.head, self.embedding = head, embedding
        self.conf_x, self.conf_m = conf_x, conf_m
        self.out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 10 * users]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        self.ports = [ttnn.CoreCoord(i, 0) for i in range(3)]
        self.root = ttnn.CoreCoord(3, 0)
        # Five adjacent vocabulary tiles per worker, in ascending column order.
        self.workers = [ttnn.CoreCoord(i % 12, 1 + i // 12) for i in range(COLUMNS // 160)]
        self.leaves = _grid(self.workers)
        self.reducer = _grid([self.root])
        self.links = _grid(self.ports)
        self.grid = _grid([*self.workers, self.root, *self.ports])
        self.credit = ttnn.create_global_semaphore(mesh, self.links, 0)
        self.routes = cube_routes(mesh, 1)

    def _buffers(self):
        bf, fp, u32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
        # CB0 is first on every participating worker. The vote and exchange
        # mailboxes must be addressable at the same offset on all peers.
        return [
            circular_buffer(self.grid, 0, 1, 4096, u32),
            circular_buffer(self.leaves, 1, 8, 2048, bf),
            circular_buffer(self.leaves, 2, 40, 2048, bf),
            circular_buffer(self.leaves, 3, 5, 4096, fp),
            circular_buffer(self.leaves, 4, 2, 4096, fp),
            circular_buffer(self.leaves, 5, 3, 4096, fp),
            circular_buffer(self.leaves, 6, 1, 2048, u32),
            circular_buffer(self.reducer, 7, 8, 2048, bf),
            circular_buffer(self.reducer, 8, 64, 2048, bf),
            circular_buffer(self.reducer, 9, 64, 2048, bf),
            circular_buffer(self.reducer, 10, 1, 4096, fp),
            circular_buffer(self.reducer, 11, 1, 4096, u32),
            circular_buffer(self.leaves, 12, 1, 64, u32),
        ]

    def __call__(self, tokens, hidden, logits):
        users = self.users
        rows = 5 * users
        if tuple(tokens.shape) != (rows, 1) or tokens.dtype != ttnn.uint32 or tokens.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError("expected position-major DSpark input IDs")
        if (
            tuple(logits.shape) != (1, 1, rows, COLUMNS)
            or logits.dtype != ttnn.float32
            or logits.layout != ttnn.ROW_MAJOR_LAYOUT
        ):
            raise ValueError("expected local FP32 vocabulary logits in row-major order")
        if (
            tuple(hidden.shape) != (1, 1, rows, 5120)
            or hidden.dtype != ttnn.bfloat16
            or hidden.layout != ttnn.TILE_LAYOUT
        ):
            raise ValueError("expected tiled pre-normalization activations")
        mesh = self.mesh
        resolve = ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core
        credit = ttnn.get_global_semaphore_address(self.credit)
        scale = struct.unpack("<I", struct.pack("<f", 65535.0))[0]
        cbs = self._buffers()
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.grid, initial_value=0) for i in range(3)]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[3] = modes[10] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = modes
        reader, writer = ttnn.ReaderConfigDescriptor, ttnn.WriterConfigDescriptor
        program = ttnn.MeshProgramDescriptor()
        for coord, src, lane, targets, nodes, edges in self.routes:
            rr, wr, sr, er = [ttnn.RuntimeArgs() for _ in range(4)]

            def xy(c):
                return _encode(resolve(mesh, coord, c))

            sites = [resolve(mesh, coord, c) for c in self.workers]
            rects = list(_rectangles([(p.x, p.y) for p in sites]))
            destination = xy(self.ports[0])
            for i, c in enumerate(self.workers):
                rr[c.x][c.y] = [i]
                wr[c.x][c.y] = [i, _encode(sites[(i // GROUP) * GROUP]), _encode(sites[0]), destination]
            sr[self.root.x][self.root.y] = [
                len(rects),
                lane,
                *[x0 | y0 << 8 | x1 << 16 | y1 << 24 for x0, y0, x1, y1 in rects],
            ]
            # cube_routes orders masks as 4,3,1. The selection applies them
            # in the order 1,3,4, then restores TP rank order for ties.
            for port, worker in enumerate(self.ports):
                i = 2 - port
                peer = _encode(resolve(mesh, targets[i], worker))
                forward = xy(self.root if port == 2 else self.ports[port + 1])
                er[worker.x][worker.y] = [
                    port,
                    peer,
                    credit,
                    forward,
                    int(nodes[i].chip_id),
                    int(nodes[i].mesh_id),
                    xy(worker),
                ]
            kernels = [
                _kernel("reader", self.leaves, reader(), [users], rr, [logits]),
                _kernel("writer", self.leaves, writer(), [users], wr, [self.head]),
                _kernel("compute", self.leaves, cc),
                _kernel("select", self.reducer, writer(), [users, 8], sr, [tokens, self.embedding, self.out]),
                _kernel(
                    "exchange", self.links, writer(), [users], er, flags=ttnn.get_fabric_kernel_defines(mesh, "Mesh")
                ),
                _kernel("conf_stream", self.reducer, reader(), [scale], tensors=[hidden, self.conf_x, self.conf_m]),
                _kernel("conf_compute", self.reducer, cc),
            ]
            desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
            for port, worker in enumerate(self.ports):
                i = 2 - port
                extra = ttnn.fabric_connection_rt_args(
                    *mesh_args(ttnn, mesh), src, [nodes[i]], edges[i], desc, 4, worker
                )
                desc.kernels[4].runtime_args[worker.x][worker.y].extend(extra)
            program[ttnn.MeshCoordinateRange(coord, coord)] = desc
        ttnn.generic_op(
            [tokens, logits, self.head, self.embedding, self.out, hidden, self.conf_x, self.conf_m], program
        )
        return self.out
