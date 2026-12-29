# SPDX-License-Identifier: Apache-2.0
"""Shared circular buffer descriptors for AC4K programs."""

import ttnn


def circular_buffer(cores, index, pages, page_size, dtype):
    """Create a single-format circular buffer. The page size is in bytes."""
    return ttnn.CBDescriptor(
        total_size=pages * page_size,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )
