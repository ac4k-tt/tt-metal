# SPDX-License-Identifier: Apache-2.0
"""Fixed-address control for the MoE part of one Verify trace."""

from dataclasses import dataclass
from operator import index
from pathlib import Path

from ...config import verify_rows


@dataclass(frozen=True)
class VerifyCapacity:
    """The serving limit selects the graph once, independently of the current occupancy."""

    max_num_seqs: int

    def __post_init__(self):
        verify_rows(self.max_num_seqs)

    @property
    def slots(self):
        return self.max_num_seqs // 4

    @property
    def rows(self):
        return verify_rows(self.max_num_seqs)

    @property
    def waves(self):
        return (self.rows + 11) // 12

    def pack(self, active_mask, n_valid):
        """Replicate all four groups so empty sources participate when another group needs EP."""
        if len(active_mask) != 4 or len(n_valid) != 4:
            raise ValueError("expected four source groups")
        words = []
        live_lengths = set()
        for mask, lengths in zip(active_mask, n_valid, strict=True):
            mask = index(mask)
            if not 0 <= mask < 1 << self.slots or len(lengths) != self.slots:
                raise ValueError("slot mask or lengths exceed the startup capacity")
            packed = 0
            for slot, value in enumerate(lengths):
                if mask & (1 << slot):
                    n = index(value)
                    if n not in (4, 6):
                        raise ValueError("each active slot needs four or six Verify rows")
                    packed |= n << (8 * slot)
                    live_lengths.add(n)
            words.extend((mask, packed))
        if len(live_lengths) > 1:
            raise ValueError("K must be uniform within a Verify round")
        return words


class MoEVerifyControl:
    """Allocate once per mesh, update before replay and capture prepare() once before layer zero."""

    def __init__(self, mesh, *, max_num_seqs):
        import ttnn

        if tuple(mesh.shape) != (4, 8):
            raise ValueError("expected EP4 x ETP8")
        self.capacity = VerifyCapacity(max_num_seqs)
        self.paired = None
        words = self.capacity.waves * 32
        self.mesh = mesh
        grid = mesh.compute_with_storage_grid_size()
        self.workers = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        memory = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.workers, [1, words], ttnn.ShardOrientation.ROW_MAJOR),
        )
        # A single zero-initialized L1 word per core. Producers, return endpoints
        # and stripe readers use disjoint physical cores.
        self.receipts = ttnn.create_global_semaphore(mesh, self.workers, 0)
        self.windows = ttnn.allocate_tensor_on_device(
            ttnn.Shape([grid.x * grid.y, words]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory
        )
        self.control = ttnn.zeros(
            [1, 8], device=mesh, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def update(self, active_mask, n_valid, *, cq_id=0):
        import torch
        import ttnn

        words = torch.tensor([self.capacity.pack(active_mask, n_valid)], dtype=torch.int32)
        host = ttnn.from_torch(
            words, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)
        )
        ttnn.copy_host_to_device_tensor(host, self.control, cq_id=cq_id)

    def prepare(self):
        import ttnn

        program = ttnn.MeshProgramDescriptor()
        for group in range(4):
            region = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(group, 0), ttnn.MeshCoordinate(group, 7))
            kernel = ttnn.KernelDescriptor(
                kernel_source=str(Path(__file__).with_name("moe_verify_plan.cpp")),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.workers,
                compile_time_args=[
                    self.capacity.slots,
                    *ttnn.TensorAccessorArgs(self.control).get_compile_time_args(),
                ],
                common_runtime_args=[self.control.buffer_address(), self.windows.buffer_address(), group],
                config=ttnn.ReaderConfigDescriptor(),
            )
            scratch = ttnn.CBDescriptor(
                total_size=32,
                core_ranges=self.workers,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=32)],
            )
            program[region] = ttnn.ProgramDescriptor(kernels=[kernel], cbs=[scratch], semaphores=[])
        ttnn.generic_op([self.control, self.windows], program)


def bind_window(inputs, program, window, *, owners=False):
    """Bind the same local L1 address on every participating core, including compute RISCs."""
    if window is None:
        return inputs, program
    import ttnn

    control, wave = window
    tensor = control.windows
    address = tensor.buffer_address() + 128 * wave
    bound = ttnn.MeshProgramDescriptor()
    for group in range(4):
        for lane in range(1 if owners else 8):
            region = ttnn.MeshCoordinateRange(
                ttnn.MeshCoordinate(group, lane), ttnn.MeshCoordinate(group, 7 if owners else lane)
            )
            desc = program[region]
            kernels = list(desc.kernels)
            for kernel in kernels:
                args = list(kernel.common_runtime_args)
                flags = dict(kernel.defines)
                if control.capacity.rows == 6 and "H8_EARLY_GU" in flags:
                    # The reader and owner writers must agree on when the
                    # first Gate/Up fetch was issued. Empty plans stay idle.
                    flags["H8_EARLY_GU"] = "1"
                    if "H8_OWNER_COMMON" in flags:
                        flags["H8_SINGLE_SLOT"] = "1"
                    kernel.defines = list(flags.items())
                index_arg = flags.get("MOE_WINDOW_ARG")
                if index_arg is None:
                    kernel.defines = [*kernel.defines, ("MOE_WINDOW_ARG", str(len(args)))]
                    args.append(address)
                else:
                    args[int(index_arg)] = address
                kernel.common_runtime_args = args
            bound[region] = ttnn.ProgramDescriptor(
                kernels=kernels, cbs=list(desc.cbs), semaphores=list(desc.semaphores)
            )
    return [*inputs[:-1], tensor, inputs[-1]], bound
