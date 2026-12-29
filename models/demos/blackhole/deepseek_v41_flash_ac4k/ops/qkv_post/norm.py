# SPDX-License-Identifier: Apache-2.0
"""Row-local Q_A and K0 RMSNorm. No global reduction buffers or barriers."""

import ttnn


def supported_input(x):
    """VerifyL0 and AttnFront publish 56 one-tile L1 shards."""
    mem = x.memory_config()
    return (
        mem.buffer_type == ttnn.BufferType.L1
        and mem.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
        and (mem.shard_spec is not None)
        and (tuple(mem.shard_spec.shape) == (32, 32))
        and (mem.shard_spec.orientation == ttnn.ShardOrientation.ROW_MAJOR)
        and (mem.shard_spec.grid.num_cores() == 56)
    )
