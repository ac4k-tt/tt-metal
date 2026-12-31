// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace splitk {
// BF16 tile memory order is TL, TR, BL, BR. Each active face row holds 16x2 bytes.
// Both ends of each request start at the same tile offset, aligned to at least 64 B.
template <typename Transfer>
inline void bf16_row_segments(uint32_t rows, const Transfer& transfer) {
    constexpr uint32_t face_bytes = 16 * 16 * 2;
    if (rows >= 16) {
        transfer(0, 2 * face_bytes);
        if (rows == 32) {
            transfer(2 * face_bytes, 2 * face_bytes);
        } else if (rows > 16) {
            transfer(2 * face_bytes, (rows - 16) * 32);
            transfer(3 * face_bytes, (rows - 16) * 32);
        }
    } else {
        transfer(0, rows * 32);
        transfer(face_bytes, rows * 32);
    }
}
}  // namespace splitk
