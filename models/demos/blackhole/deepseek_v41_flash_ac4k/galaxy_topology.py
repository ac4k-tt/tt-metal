# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek DP4 x TP8 placement on the measured Blackhole Galaxy."""

import os
from itertools import permutations
from logging import getLogger

from .config import EP4_PAYLOAD_BYTES, FABRICS, PREFILL_ENV, profile
from .fabric_compat import mesh_args
from .ops import recursive_halving

# Each DP group consists of two consecutive physical rows, with TP ranks in row-major order.
TWO_ROW_TP8_UMD_IDS = (
    (0, 4, 12, 8, 1, 5, 13, 9),
    (2, 6, 14, 10, 3, 7, 15, 11),
    (27, 31, 23, 19, 26, 30, 22, 18),
    (25, 29, 21, 17, 24, 28, 20, 16),
)

RECURSIVE_HALVING_SITES = {
    "off": frozenset(),
    "attention": frozenset({"attention"}),
    "moe": frozenset({"moe"}),
    "both": frozenset({"attention", "moe"}),
}


def ep4_etp8_enabled():
    """All EP4 profiles of this model shard the expert across the TP8 group."""
    return profile().ep4


def ac4k_prefill_enabled():
    """P uses SP4 on the same four TP8 groups that D uses for DP4."""
    if not profile().sp4_prefill:
        return False
    for key, value in PREFILL_ENV.items():
        if os.environ.get(key) != value:
            raise ValueError(f"sp4-prefill requires {key}={value}")
    return True


def validate_two_row_mesh(mesh_device):
    """Check the system's physical coordinates and the model's logical DP/TP ranks before loading weights."""
    import ttnn

    selected = profile()
    fabric = ttnn.get_fabric_config()
    expected = getattr(ttnn.FabricConfig, FABRICS[selected.fabric])
    if fabric != expected:
        raise ValueError(f"AC4K {selected.fabric} requires {expected}, got {fabric}")
    system = ttnn._ttnn.multi_device.SystemMeshDescriptor()
    physical_shape = tuple(system.shape())
    model_shape = tuple(mesh_device.shape)
    if physical_shape != (8, 4) or model_shape != (4, 8):
        raise ValueError(
            f"Expected an 8-row x 4-column Galaxy with logical DP4 x TP8, "
            f"got physical shape {physical_shape} and model shape {model_shape}"
        )
    if os.environ.get("DSV41_FUSE_TAIL", "0") == "1":
        raise ValueError("DSV41_FUSE_TAIL sends by 1D ring hop count; use the standard all-reduce for AC4K TP8")
    if os.environ.get("DSV41_IDX_CS_PUSH", "0") == "1":
        raise ValueError("DSV41_IDX_CS_PUSH sends by 1D ring hop count; use the indexer all-gathers for AC4K TP8")
    if os.environ.get("DSV41_AF_MINBYTE", "0") == "1":
        raise ValueError("DSV41_AF_MINBYTE uses 1D ring push and is incompatible with AC4K TP8")
    if os.environ.get("DSV41_MOE_RC", "0") not in ("", "0"):
        raise ValueError("DSV41_MOE_RC requires the official expert placement and routing")
    if ac4k_prefill_enabled():
        if ttnn.get_tt_fabric_max_payload_size_bytes() != EP4_PAYLOAD_BYTES:
            raise ValueError(f"SP4 prefill and EP4 decode require a {EP4_PAYLOAD_BYTES}-byte Fabric payload")
    elif os.environ.get("DSV41_PONE_APC", "0") == "1":
        raise ValueError("DSV41_PONE_APC requires P-only prefill and is incompatible with AC4K TP8")
    for dp, chip_ids in enumerate(TWO_ROW_TP8_UMD_IDS):
        for tp, expected_id in enumerate(chip_ids):
            row, col = 2 * dp + tp // 4, tp % 4
            physical_id = system.get_device_id(ttnn.MeshCoordinate(row, col))
            logical_id = mesh_device.get_device_id(ttnn.MeshCoordinate(dp, tp))
            if physical_id != expected_id or logical_id != expected_id:
                raise ValueError(
                    f"DP {dp} TP {tp} requires UMD {expected_id} at physical ({row}, {col}): "
                    f"system reports {physical_id}, model mesh reports {logical_id}"
                )
    if fabric == ttnn.FabricConfig.FABRIC_2D_TORUS_X:
        verify_recursive_halving_links(mesh_device)
    if fabric == ttnn.FabricConfig.FABRIC_2D_TORUS_XY:
        verify_torus_xy_wrap_links(mesh_device)
    mesh_device._dsv41_recursive_halving_sites = RECURSIVE_HALVING_SITES[selected.recursive_halving]
    if selected.sp4_prefill:
        from .ops.two_row_links import prepare_two_row_links

        prepare_two_row_links(mesh_device)


def verify_torus_xy_wrap_links(mesh_device):
    """Check the actual direct routes for both wrap axes after fabric discovery."""
    import ttnn

    # On the physical 8 x 4 grid, check (r,0) <-> (r,3) and (0,c) <-> (7,c).
    # A logical model coordinate is (r // 2, 4 * (r % 2) + c).
    x_wraps = [((r // 2, 4 * (r % 2)), (r // 2, 4 * (r % 2) + 3)) for r in range(8)]
    y_wraps = [((0, c), (3, 4 + c)) for c in range(4)]
    for first, last in (*x_wraps, *y_wraps):
        for src, dst in ((first, last), (last, first)):
            links = recursive_halving.direct_links(
                mesh_device,
                mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*src)),
                mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*dst)),
            )
            if not links:
                raise ValueError(f"FABRIC_2D_TORUS_XY needs a direct wrap route from {src} to {dst}")
    getLogger(__name__).info("Verified all 24 directed FABRIC_2D_TORUS_XY wrap routes")


def two_row_ccl_manager(mesh_device):
    """Allocate the shared CCL semaphores on every worker selectable by the model's default subdevice."""
    import ttnn
    from models.demos.gpt_oss.tt.ccl import CCLManager

    # The model starts on the full worker grid. Multi-link Linear reduce-scatter can place
    # workers beyond x=7 on Blackhole; each of those workers needs initialized local semaphores.
    class TwoRowManager(CCLManager):
        def _init_subdevice(self):
            grid = self.mesh_device.compute_with_storage_grid_size()
            self.ccl_cores = ttnn.CoreRangeSet(
                {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))}
            )
            self.ccl_sub_device_id = ttnn.SubDeviceId(0)

    return TwoRowManager(mesh_device, num_links=routed_num_links(mesh_device, axis=1), topology=ttnn.Topology.Linear)


def verify_recursive_halving_links(mesh_device):
    """Verify both forwarding lanes to all three peers in each logical TP8 group."""
    recursive_halving.cube_routes(mesh_device, num_links=2)


def try_recursive_halving(mesh_device, site, tensor, logical_rows, *, memory_config=None):
    """Run a supported decode RS on the original TP ranks; return None for the caller's regular path."""
    if site not in getattr(mesh_device, "_dsv41_recursive_halving_sites", ()):
        return None
    if not recursive_halving.supported_layout(tensor, memory_config):
        return None
    output = recursive_halving.reduce_scatter_recursive_halving(tensor, memory_config=memory_config, num_links=2)
    # Count Python dispatches (warm-up/capture/eager). Replays use the captured program directly.
    counts = mesh_device.__dict__.setdefault("_dsv41_recursive_halving_dispatches", {})
    key = (site, logical_rows)
    if key not in counts:
        getLogger(__name__).info("DSV4.1 TP8 recursive halving: %s, %d logical rows", site, logical_rows)
    counts[key] = counts.get(key, 0) + 1
    return output


def routed_num_links(mesh_device, axis):
    """Largest common prefix of the two baseline link indices along a logical mesh axis.

    CCL workers open link indices 0..num_links-1. The physical forwarding direction
    can vary by destination, including DP ranks more than one physical hop apart.
    """
    import ttnn

    # This MeshDevice owns the fabric for the lifetime of the running model. Query
    # each requested axis once, including alternate batch sizes and the draft model.
    link_counts = mesh_device.__dict__.setdefault("_dsv41_axis_num_links", {})
    if axis in link_counts:
        return link_counts[axis]
    rows, cols = mesh_device.shape
    grid = tuple(
        tuple(mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(row, col)) for col in range(cols))
        for row in range(rows)
    )
    fabric_args = mesh_args(ttnn, mesh_device)
    common = {0, 1}
    groups = grid if axis == 1 else zip(*grid)
    for group in groups:
        for src, dst in permutations(group, 2):
            common.intersection_update(ttnn.get_forwarding_link_indices(*fabric_args, src, dst))
            if 0 not in common:
                raise ValueError(f"No forwarding link 0 for axis {axis} from {src} to {dst}")
    link_counts[axis] = len(common)
    return link_counts[axis]
