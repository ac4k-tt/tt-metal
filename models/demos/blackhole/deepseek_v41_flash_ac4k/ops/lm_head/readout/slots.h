// SPDX-License-Identifier: Apache-2.0
#pragma once

// Both reader kernels must reach exactly the same decision using the trace's
// immutable control row. Ignore inactive slots and reject unsupported lengths.
template <uint32_t rows>
inline uint32_t lm_valid_rows(volatile tt_l1_ptr uint32_t* header) {
    static_assert(rows == 6 || rows == 12 || rows == 24);
    const uint32_t active = header[2];
    uint32_t valid = 0;
    for (uint32_t u = 0; u < rows / 6; ++u) {
        const uint32_t n = header[4 + u] & 255;
        if ((active & (1u << u)) && (n == 4 || n == 6)) {
            valid |= ((1u << n) - 1) << (6 * u);
        }
    }
    return valid;
}
