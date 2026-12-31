# SPDX-License-Identifier: Apache-2.0
"""Fabric ports for axis collectives on a two-row TP8 view of the 8 x 4 Galaxy."""

from itertools import product

from .recursive_halving import direct_links


def _sparse_ports(ports, wrap_x, wrap_y):
    """Supply the v0.28.2 sparse plans for WindowSend, snapshots, engrams and tails."""
    from ttnn.bringup.combine_rf.sparse_all_gather_2d import DIRS

    def neighbor(coord, direction):
        row, col = coord
        step = 1 if direction[1] == "+" else -1
        if direction[0] == "X":
            col += step
            if wrap_x:
                col %= 8
        else:
            row += step
            if wrap_y:
                row %= 4
        return (row, col) if 0 <= row < 4 and 0 <= col < 8 else None

    chips = {}
    for coord in product(range(4), range(8)):
        chips[coord] = {}
        for direction in DIRS:
            dst = neighbor(coord, direction)
            if dst is not None:
                chips[coord][direction] = dict(peer=dst, links=[ports[coord, dst]])
    return chips, neighbor, (wrap_x, wrap_y)


def _tp_line(mesh, lanes):
    """Prepare the official linear reduce-scatter on the TP line, including its two-hop middle edge."""
    import ttnn
    from ttnn.bringup.fabric_reduce_scatter_ttnn import fabric_all_gather_py as ag
    from ttnn.bringup.fabric_reduce_scatter_ttnn.fabric_reduce_scatter import _with_final_cores

    chips, connections = {}, {}
    for group in ag.build_groups(mesh.shape, 1):
        for p, coord in enumerate(group):
            fwd, bwd = ag._schedule(p, 8, False)
            ring = dict(p=p, next=group[p + 1] if p < 7 else None, prev=group[p - 1] if p else None, fwd=fwd, bwd=bwd)
            chips[coord] = dict(out=p, G=8, rings=[ring], n_rings=1, ports={}, copy=[])
            connections[coord] = []
            for d, dst in (("fwd", ring["next"]), ("bwd", ring["prev"])):
                if dst is not None:
                    ring[f"{d}_links"] = lanes[coord, dst]
                    connections[coord].extend((dst, lane) for lane in lanes[coord, dst])

    # Match the v0.28.2 auto placement. Probe the real first hop with the final
    # destination in the packet header. Never substitute the relay as a peer.
    allowed = ag.allowed_cores(mesh)
    eth = ag.probe_ethernet_cores(mesh, connections, allowed)
    ys = sorted({y for _, y in allowed})
    mid = len(ys) // 2
    for coord, chip in chips.items():
        ring = chip["rings"][0]
        taken = set()
        for d, dst in (("fwd", ring["next"]), ("bwd", ring["prev"])):
            for link in range(2):
                key = (0, d, link)
                core = None
                if dst is not None:
                    xy = ag.eth_noc_coord(mesh, coord, eth[coord, dst, ring[f"{d}_links"][link]])
                    core = ag._worker_nearest_noc1(mesh, coord, xy, taken, allowed)
                    chip.setdefault("eth_cols", {})[key] = xy[0]
                    taken.add((core.x, core.y))
                chip["ports"][key] = core
        for key, core in chip["ports"].items():
            if core is None:
                core = ag._worker_below(mesh, coord, 0, taken, allowed)
                chip["ports"][key] = core
                taken.add((core.x, core.y))
        free = ((x, y) for y in ys[mid:] + ys[:mid] for x, cy in sorted(allowed - taken) if cy == y)
        chip["copy"] = [ttnn.CoreCoord(*next(free)) for _ in range(2)]
    return _with_final_cores(mesh, chips, 2)


def prepare_two_row_links(mesh):
    """Opt a verified row-major view into routed unicast. Keep direct-only plans on other meshes.

    A logical TP edge crossing a row boundary takes a vertical hop followed by a
    horizontal hop. SP neighbours are two vertical hops apart. A single-axis
    line can use both lanes. A four-port program must give coincident first
    hops different lanes, even though their final destinations differ.
    """
    import ttnn
    from ttnn.bringup.combine_rf.sparse_all_gather_2d import _PLAN_CACHE as sparse
    from ttnn.bringup.fabric_reduce_scatter_ttnn.fabric_reduce_scatter import _PLAN_CACHE as scatter

    if tuple(mesh.shape) != (4, 8) or ttnn.get_fabric_config() != ttnn.FabricConfig.FABRIC_2D_TORUS_XY:
        raise ValueError("Two-row links require a 4 x 8 view and FABRIC_2D_TORUS_XY")
    if hasattr(mesh, "_two_row_fabric_ports"):
        return
    system = ttnn._ttnn.multi_device.SystemMeshDescriptor()
    if tuple(system.shape()) != (8, 4):
        raise ValueError("Two-row links require an 8-row x 4-column system")
    view = [ttnn.MeshCoordinate(*divmod(i, 8)) for i in range(32)]
    nodes = [mesh.get_fabric_node_id(c) for c in view]
    for i, coord in enumerate(view):
        if mesh.get_device_id(coord) != system.get_device_id(ttnn.MeshCoordinate(*divmod(i, 4))):
            raise ValueError(f"Rank {i} is outside the two-row view")

    def direction(src, dst):
        return ttnn.get_eth_forwarding_direction(mesh, nodes[src], nodes[dst])

    def require_link(src, dst):
        direct = direct_links(mesh, nodes[src], nodes[dst])
        if not {0, 1}.issubset(direct):
            raise ValueError(f"Missing physical two-lane link {src} -> {dst}")

    ports, lanes = {}, {}
    for i in range(32):
        s, t = divmod(i, 8)
        peers = (8 * s + (t + 1) % 8, 8 * s + (t - 1) % 8, (i + 8) % 32, (i - 8) % 32)
        exits = [direction(i, j) for j in peers]
        if None in exits or exits[0] == exits[1] or exits[2] == exits[3]:
            raise ValueError(f"Axis neighbours share a port at rank {i}")
        # WindowSend uses the X+ edge within a group and the Y+ edge at its end.
        if direction(i, (i + 1) % 32) != exits[2 if t == 7 else 0]:
            raise ValueError(f"Unexpected sequence handoff route at rank {i}")
        for k, dst in enumerate(peers):
            first = dst
            if k >= 2:
                first = (i + (4 if k == 2 else -4)) % 32
            elif i // 4 != dst // 4:
                first = i ^ 4
            require_link(i, first)
            if first != dst:
                require_link(first, dst)
                if direction(i, first) != exits[k]:
                    raise ValueError(f"Unexpected first hop {i} -> {dst}")
            links = ttnn.get_forwarding_link_indices(mesh, nodes[i], nodes[dst])
            if len(links) != 2 or set(links) != {0, 1}:
                raise ValueError(f"Missing routed two-lane link {i} -> {dst}")
            lane = exits[:k].count(exits[k])
            ports[((s, t), divmod(dst, 8))] = lane
            lanes[((s, t), divmod(dst, 8))] = list(links)

    # These are the v0.28.2 mesh_plan() and prepare() keys. Prepopulate only
    # this mesh's supported configurations. All other calls retain the stock
    # direct-link checks, scheduling, semaphore allocation and kernels.
    plans = {
        ("plan", id(mesh), tuple(mesh.shape), 1, wrap): (mesh, _sparse_ports(ports, *wrap))
        for wrap in product((False, True), repeat=2)
    }
    line = (id(mesh), 1, ttnn.Topology.Linear, 2, "ring", "auto")
    if line in scatter or any(key in sparse for key in plans):
        raise ValueError("Configure the two-row P mesh before preparing collective plans")
    tp = _tp_line(mesh, lanes)
    scatter[line] = mesh, tp, False
    sparse.update(plans)
    mesh._two_row_fabric_ports = ports
