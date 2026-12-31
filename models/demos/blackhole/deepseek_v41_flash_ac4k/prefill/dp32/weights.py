# SPDX-License-Identifier: Apache-2.0
"""Map the model's Down4 tiles to complete experts, without requantizing them."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import ttnn

from ...ops.moe import ep4_splitk_weights as legacy
from ...upstream.flash.tt.ckpt_stamp import ensure_stamp

EXPERTS = 384
LOCAL = 12
HIDDEN = 5120
INTER = 2304
MESH = (8, 4)


def _shape(down):
    return (1, LOCAL, INTER, HIDDEN) if down else (1, LOCAL, HIDDEN, 2 * INTER)


def regroup(source, target, down):
    """The old layout has 96 striped experts per TP group. Move only entire BFP4 pages."""
    pages = legacy._pages
    b = legacy.PAGE_BYTES
    for group in range(4):
        for stripe in range(8):
            old = pages(source, (group, stripe))
            for block in range(8):
                dest = pages(target, divmod(group * 8 + block, 4))
                if down:
                    # rank columns own disjoint groups of nine consecutive K tiles.
                    src = old.view(8, LOCAL, 5, 9, 4, 8, b)[block]
                    view = dest.view(LOCAL, 8, 9, 8, 5, 4, b)[:, stripe]
                    view.copy_(src.permute(0, 2, 4, 1, 3, 5))
                else:
                    # Store [K, gate | up] in native tiled row-major order.
                    src = old.view(8, LOCAL, 9, 2, 20, 8, b)[block]
                    view = dest.view(LOCAL, 8, 20, 2, 8, 9, b)[:, :, :, :, stripe]
                    view.copy_(src.permute(0, 4, 3, 2, 1, 5))


def repack(mesh, source, down):
    if tuple(mesh.shape) != MESH:
        raise ValueError("EP32 requires an 8 by 4 mesh")
    legacy._validate_table(source, legacy.DOWN_PAGES if down else legacy.GATE_PAGES, legacy.LOCAL_EXPERTS)
    target = ttnn.allocate_tensor_on_host(ttnn.Shape(_shape(down)), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh)
    regroup(source, target, down)
    return ttnn.from_host_shards(ttnn.get_device_tensors(target), ttnn.MeshShape(*MESH))


def convert(mesh, base, layer, down):
    directory = legacy.compact_dir(Path(base) / f"layer_{layer}", layout="down4")
    legacy.check_cache_layout(directory, "down4")
    archive = directory / ("w2.tensorbin" if down else "w0_w1.tensorbin")
    return repack(mesh, ttnn.load_tensor(str(archive)), down)


def prepare(mesh, checkpoint, source, cache, layers=range(40)):
    """Build a standalone EP32 cache from a stamped Down4 cache, one host tensor at a time."""
    source, cache = Path(source), Path(cache)
    if not (source / "ckpt_id.json").is_file() or source.resolve() == cache.resolve():
        raise ValueError("Choose a stamped Down4 source and a separate EP32 cache")
    ensure_stamp(source, str(checkpoint))
    if not (cache / "ckpt_id.json").is_file() and any(cache.glob("*/*.tensorbin")):
        raise ValueError("An existing expert table has no checkpoint stamp")
    ensure_stamp(cache, str(checkpoint))
    for layer in layers:
        dest = cache / str(layer)
        dest.mkdir(exist_ok=True)
        for down in (False, True):
            path = dest / ("down.tensorbin" if down else "gate_up.tensorbin")
            if path.exists():
                continue
            with TemporaryDirectory(dir=dest) as stage:
                temp = Path(stage) / path.name
                ttnn.dump_tensor(str(temp), convert(mesh, source, layer, down))
                temp.replace(path)


def panels(mesh, host, down):
    """Make the natural K traversal contiguous without touching any BFP4_B byte.

    Eight complete 576-byte tiles form one DRAM page. A panel contains
    all K tiles for one worker's output columns. Only this representation
    is uploaded, with the same storage size as the input tensor.
    """
    k, n, copies, cols = (72, 160, 1, 8) if down else (160, 72, 2, 2)
    shape = ttnn.Shape([1, LOCAL, k * n * copies // 8, 8 * legacy.PAGE_BYTES])
    out = ttnn.allocate_tensor_on_host(shape, ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, mesh)
    target = out.host_buffer()
    for rank in range(32):
        rc = divmod(rank, 4)
        tiles = legacy._pages(host, rc).view(LOCAL, k, copies, n // cols, cols, legacy.PAGE_BYTES)
        panel = tiles.permute(0, 2, 3, 1, 4, 5)
        raw = torch.from_dlpack(target.get_shard(ttnn.MeshCoordinate(*rc))).view(torch.uint8)
        raw.view(panel.shape).copy_(panel)
    return ttnn.from_host_shards(ttnn.get_device_tensors(out), mesh.shape)


class ExpertLayout:
    """Bind the stored panel order and its routing record format together."""

    def pack(self, mesh, tensor, down):
        return panels(mesh, tensor, down)

    def records(self, ids, scores, valid):
        from ...ops.moe.ep32 import routing

        return routing.tokens(ids, scores, valid)


def load(mesh, cache, layer, *, contiguous=True, layout=None):
    """Load the model's single EP32 layout. The caller owns these buffers for all graph sizes."""
    layout = ExpertLayout() if layout is None else layout
    tensors = []
    for down in (False, True):
        path = Path(cache) / str(layer) / ("down.tensorbin" if down else "gate_up.tensorbin")
        host = ttnn.load_tensor(str(path))
        if (tuple(host.shape), host.dtype, host.layout) != (_shape(down), ttnn.bfloat4_b, ttnn.TILE_LAYOUT):
            raise ValueError(f"Unexpected EP32 layout in {path}")
        if len(ttnn.get_device_tensors(host)) != 32:
            raise ValueError("An EP32 table must include every physical expert shard")
        if contiguous:
            host = layout.pack(mesh, host, down)
        tensors.append(ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG))
        del host
    return tuple(tensors)
