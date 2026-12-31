# SPDX-License-Identifier: Apache-2.0
"""Physical port assignment on the 8-row by 4-column torus."""

import ttnn

from ....fabric_compat import mesh_args
from ...recursive_halving import direct_links
from ..prefill_mesh.mesh_routes import neighbor
from ..prefill_mesh.mesh_scatter import MeshPlan
from .workspace import workspace


def topology(mesh, config, credit_grid):
    cache = workspace(mesh).networks
    key = config.down_lanes, config.reducers
    if key in cache:
        return cache[key]
    grid = mesh.compute_with_storage_grid_size()
    if (
        tuple(mesh.shape) != (8, 4)
        or grid.x < 12
        or grid.y < 10
        or ttnn.get_fabric_config() != ttnn.FabricConfig.FABRIC_2D_TORUS_XY
        or ttnn.get_tt_fabric_max_payload_size_bytes() < 10240
    ):
        raise ValueError("Expected an 8 by 4 torus with a 12 by 10 worker grid and a 10 KiB Fabric payload")
    coords = [ttnn.MeshCoordinate(*divmod(i, 4)) for i in range(32)]
    nodes = [mesh.get_fabric_node_id(c) for c in coords]
    args = mesh_args(ttnn, mesh)
    if any(int(node.chip_id) != i or node.mesh_id != nodes[0].mesh_id for i, node in enumerate(nodes)):
        raise ValueError("EP32 requires row-major local Fabric node IDs")
    egress = []
    for rank, node in enumerate(nodes):
        by_direction = {}
        for d in range(4):
            edge = nodes[neighbor(rank, d)]
            if not {0, 1}.issubset(direct_links(mesh, node, edge)):
                raise ValueError(f"Expected dual direct links at rank {rank}, direction {d}")
            by_direction[ttnn.get_eth_forwarding_direction(*args, node, edge)] = d
        groups = [[] for _ in range(4)]
        for dst, endpoint in enumerate(nodes):
            if rank != dst:
                direction = ttnn.get_eth_forwarding_direction(*args, node, endpoint)
                groups[by_direction[direction]].append(dst)
        if sorted(map(len, groups[:2])) != [12, 16] or sorted(map(len, groups[2:])) != [1, 2]:
            raise ValueError("Unexpected routing table for the EP32 torus")

        def order(dest):
            dy = (dest // 4 - rank // 4) % 8
            return (dest - rank) % 4, -min(dy, 8 - dy)

        egress.append([sorted(group, key=order) for group in groups])

    credit = ttnn.create_global_semaphore(mesh, credit_grid, 0)
    ttnn.synchronize_device(mesh)
    plan = MeshPlan(coords, nodes, credit)
    plan.egress = egress
    cache[key] = plan
    return plan


def plane_share(rank, dest):
    """Number of groups assigned to plane 1 per 200 consecutive active groups."""
    row, col = divmod(rank, 4)
    dst_row, dst_col = divmod(dest, 4)
    corner = (dst_row == 0 and 1 <= row <= 4) or (dst_row == 7 and 3 <= row <= 6)
    # Relieve the busiest forwarding path at an outer-column turn.
    if corner and col in (0, 3) and col != dst_col:
        return 109
    return 100
