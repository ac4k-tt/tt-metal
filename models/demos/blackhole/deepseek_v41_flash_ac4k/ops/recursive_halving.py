# SPDX-License-Identifier: Apache-2.0
"""AC4K TP8 recursive-halving reduce-scatter on Blackhole Galaxy."""

from pathlib import Path

from ..fabric_compat import mesh_args

# The AC4K ETP8 writer stops after reduce-scatter when ETP8_ALL_GATHER is absent.
_KERNELS = Path(__file__).resolve().parent / "moe" / "moe_etp8_kernels"
_TILE_BYTES = 32 * 32 * 2
_OWNER_TILES = 20
# On two rows of four ranks, XOR 3 uses the X wrap to flip the second
# ownership bit while preserving the high bit selected by XOR 4.
_MASKS = (4, 3, 1)


def direct_links(mesh, src, dst):
    """Only accept the direction Fabric will actually forward on to this neighbor."""
    import ttnn

    return _direct_links(ttnn, mesh_args(ttnn, mesh), src, dst)


def _direct_links(api, fabric_args, src, dst):
    if not hasattr(api, "get_neighbor_eth_directions"):
        raise RuntimeError("Direct Fabric route validation requires TTNN get_neighbor_eth_directions")
    direction = api.get_eth_forwarding_direction(*fabric_args, src, dst)
    if direction is None or direction not in api.get_neighbor_eth_directions(*fabric_args, src, dst):
        return ()
    return tuple(sorted(api.get_forwarding_link_indices(*fabric_args, src, dst)))


def cube_routes(mesh, num_links):
    """Validate and select one or two direct lanes for each directed cube edge."""
    import ttnn

    if tuple(mesh.shape) not in ((1, 8), (4, 8)):
        raise ValueError(f"Recursive halving requires a logical 1x8 or 4x8 mesh, got {mesh.shape}")
    if num_links not in (1, 2):
        raise ValueError("Recursive halving supports one or two links")
    fabric_args = mesh_args(ttnn, mesh)
    routes = []
    for dp in range(mesh.shape[0]):
        coords = [ttnn.MeshCoordinate(dp, tp) for tp in range(8)]
        nodes = [mesh.get_fabric_node_id(c) for c in coords]
        for rank, src in enumerate(nodes):
            peers = [rank ^ mask for mask in _MASKS]
            links = []
            for peer in peers:
                lanes = _direct_links(ttnn, fabric_args, src, nodes[peer])
                if not lanes or (num_links == 2 and lanes[:2] != (0, 1)):
                    raise ValueError(
                        f"DP {dp} TP {rank}->{peer} needs direct forwarding on {num_links} link(s), got {lanes}"
                    )
                links.append(lanes[:num_links])
            routes.append((coords[rank], src, rank, [coords[i] for i in peers], [nodes[i] for i in peers], links))
    return routes


def supported_layout(tensor, memory_config):
    import ttnn

    shape = tuple(tensor.shape)
    supported_memory = (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
    return (
        len(shape) == 4
        and shape[:2] == (1, 1)
        and 1 <= shape[2] <= 32
        and shape[3] == 5120
        and tuple(tensor.padded_shape) == (1, 1, 32, 5120)
        and tensor.dtype == ttnn.bfloat16
        and tensor.layout == ttnn.TILE_LAYOUT
        and tuple(tensor.get_tile().tile_shape) == (32, 32)
        and tensor.memory_config() in supported_memory
        and (memory_config is None or memory_config in supported_memory)
    )


class _Plan:
    """Persist Fabric credits and device-specific programs across capture and replay."""

    def __init__(self, mesh, num_links, input_args, output_args):
        import ttnn

        routes = cube_routes(mesh, num_links)
        packet_tiles = ttnn.get_tt_fabric_max_payload_size_bytes() // _TILE_BYTES
        if not packet_tiles:
            raise ValueError("A Fabric packet must hold at least one BF16 tile")
        self.cores = [ttnn.CoreCoord(lane, 0) for lane in range(num_links)]
        workers = ttnn.CoreRangeSet([ttnn.CoreRange(self.cores[0], self.cores[-1])])
        # One credit per stage allows a peer to advertise its inbox before the
        # receiver starts. Each writer consumes and clears its own credits.
        self.credits = [ttnn.create_global_semaphore(mesh, workers, 0) for _ in _MASKS]
        addresses = [ttnn.get_global_semaphore_address(sem) for sem in self.credits]
        ttnn.synchronize_device(mesh)

        lane_tiles = _OWNER_TILES // num_links
        # Identical static placement on every peer is required for the remote inbox (CB4).
        cbs = [
            ttnn.CBDescriptor(
                total_size=shards * lane_tiles * _TILE_BYTES,
                core_ranges=workers,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=_TILE_BYTES)
                ],
            )
            for i, shards in enumerate((8, 4, 2, 1, 4))
        ]
        fabric_args = mesh_args(ttnn, mesh)
        fabric = ttnn.get_fabric_kernel_defines(*fabric_args, "Mesh")
        resolve = ttnn._ttnn.multi_device.experimental.worker_core_from_logical_core

        def kernel(name, args, config, defines=()):
            return ttnn.KernelDescriptor(
                kernel_source=str(_KERNELS / name),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=workers,
                compile_time_args=args,
                config=config,
                defines=list(defines),
            )

        self.regions = []
        for coord, src, rank, peer_coords, peers, links in routes:
            desc = ttnn.ProgramDescriptor(
                kernels=[
                    kernel("reader.cpp", [lane_tiles, *input_args], ttnn.ReaderConfigDescriptor()),
                    kernel(
                        "writer.cpp", [lane_tiles, packet_tiles, *output_args], ttnn.WriterConfigDescriptor(), fabric
                    ),
                    kernel("compute.cpp", [lane_tiles], ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False)),
                ],
                cbs=cbs,
                semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=workers, initial_value=0)],
            )
            reader, writer, compute = desc.kernels
            for lane, core in enumerate(self.cores):
                offset = lane * lane_tiles
                reader.runtime_args[core.x][core.y] = [0, offset]
                compute.runtime_args[core.x][core.y] = [rank]
                args = [0, offset, rank, 0, *addresses]
                for stage, (dest, peer) in enumerate(zip(peer_coords, peers, strict=True)):
                    mirror = resolve(mesh, dest, core)
                    args.extend([int(peer.chip_id), int(peer.mesh_id), stage, mirror.x, mirror.y])
                args.append(len(peers))
                lanes = [edge[lane] for edge in links]
                args.extend(ttnn.fabric_connection_rt_args(*fabric_args, src, peers, lanes, desc, 1, core))
                writer.runtime_args[core.x][core.y] = args
            self.regions.append((ttnn.MeshCoordinateRange(coord, coord), desc))

    def submit(self, tensor, output):
        import ttnn

        # MeshProgramDescriptor takes a copy. Patch both addresses before
        # inserting each region, including repeated calls in a single trace.
        src, dst = tensor.buffer_address(), output.buffer_address()
        program = ttnn.MeshProgramDescriptor()
        for region, desc in self.regions:
            reader, writer, _ = desc.kernels
            for core in self.cores:
                reader.runtime_args[core.x][core.y][0] = src
                writer.runtime_args[core.x][core.y][0] = dst
            program[region] = desc
        return ttnn.generic_op([tensor, output], program)


def reduce_scatter_recursive_halving(input_tensor, *, memory_config=None, num_links=2):
    """Sum TP8 partials. Each rank owns its original 640-column shard."""
    import ttnn

    if not ttnn.is_tensor_storage_on_device(input_tensor) or not input_tensor.is_allocated():
        raise ValueError("Recursive halving requires an allocated device tensor")
    if not supported_layout(input_tensor, memory_config):
        raise ValueError("Expected interleaved BF16 tiled [1,1,T,5120] with 1 <= T <= 32 and DRAM or L1 buffers")
    if ttnn.get_fabric_config() != ttnn.FabricConfig.FABRIC_2D_TORUS_X:
        raise ValueError("Recursive halving requires FABRIC_2D_TORUS_X")
    mesh = input_tensor.device()
    coords = input_tensor.device_coords()
    if len(coords) != mesh.get_num_devices():
        raise ValueError("Recursive halving requires complete local TP8 groups")

    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, input_tensor.shape[2], 640]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh,
        input_tensor.memory_config() if memory_config is None else memory_config,
    )
    # The TTNN program cache handles JIT. Keep the host placement and semaphore
    # allocations on the mesh as well, without retaining the tensors or mesh.
    plans = mesh.__dict__.setdefault("_dsv41_recursive_halving_plans", {})
    key = (num_links, *(tuple(ttnn.TensorAccessorArgs(t).get_compile_time_args()) for t in (input_tensor, output)))
    if key not in plans:
        plans[key] = _Plan(mesh, *key)
    result = plans[key].submit(input_tensor, output)

    # Generic programs have no CCL topology inference. Preserve the DP
    # placement and replace the reduced TP axis with a hidden-axis shard.
    topology = input_tensor.tensor_topology()
    places = topology.placements()
    shard = ttnn.PlacementShard(3)
    if len(places) == 1 and mesh.shape[0] == 1:
        label = ttnn.TensorTopology(topology.distribution_shape(), [shard], coords)
    else:
        label = ttnn.TensorTopology(ttnn.MeshShape(*mesh.shape), [places[0], shard], coords)
    result.update_tensor_topology(label)
    return result
