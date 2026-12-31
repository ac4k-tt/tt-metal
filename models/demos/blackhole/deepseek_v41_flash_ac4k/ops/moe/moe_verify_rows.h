// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace moe_verify {
// One local copy per worker. Same layout on all RISCs. Successive windows
// reuse the original 12-row expert workspace in command queue order.
struct alignas(16) Window {
    uint32_t any_source;
    uint32_t count;
    uint32_t row[12];
    uint32_t runs;
    struct Run {
        uint32_t compact, physical, bytes;
    } run[5];  // at most four slots and one split at the 16-row face boundary

    template <uint32_t CompactFaceBytes = 512, typename Copy>
    inline void transfer(Copy copy) const volatile {
        static_assert(CompactFaceBytes == 256 || CompactFaceBytes == 512);
        if constexpr (CompactFaceBytes == 256) {
            // One physical slot always starts at row zero. Each eight-row
            // face in the compact page maps to a standard sixteen-row face.
            const uint32_t bytes = count * 32;
            if (bytes) {
                copy(0, 0, bytes);
                copy(256, 512, bytes);
            }
            return;
        }
        for (uint32_t i = 0; i < runs; ++i) {
            const uint32_t src = run[i].compact, dst = run[i].physical, n = run[i].bytes;
            copy(src, dst, n);
            copy(src + 512, dst + 512, n);
        }
    }
};
static_assert(sizeof(Window) == 128);

template <uint32_t Slots>
inline void plan(volatile Window* out, const volatile uint32_t* control, uint32_t group) {
    // Pairs of (active_mask, four byte-sized n_valid fields), replicated on the 32 chips.
    static_assert(Slots == 1 || Slots == 2 || Slots == 4);
    constexpr uint32_t waves = (Slots + 1) / 2;
    uint32_t maximum = 0;
    for (uint32_t g = 0; g < 4; ++g) {
        const uint32_t mask = control[2 * g], lengths = control[2 * g + 1];
        uint32_t total = 0;
        for (uint32_t slot = 0; slot < Slots; ++slot) {
            const uint32_t n = (lengths >> (slot * 8)) & 255;
            if (!(mask & (1u << slot)) || n > 6) {
                continue;
            }
            if (g == group) {
                for (uint32_t q = 0; q < n; ++q) {
                    const uint32_t row = total + q;
                    out[row / 12].row[row % 12] = slot * 6 + q;
                }
            }
            total += n;
        }
        if (g == group) {
            out[0].count = total < 12 ? total : 12;
            if constexpr (waves == 2) {
                out[1].count = total > 12 ? total - 12 : 0;
            }
        }
        if (total > maximum) {
            maximum = total;
        }
    }
    for (uint32_t w = 0; w < waves; ++w) {
        auto& window = out[w];
        window.any_source = maximum > 12 * w;
        uint32_t runs = 0;
        for (uint32_t i = 0; i < window.count;) {
            const uint32_t first = window.row[i];
            uint32_t end = i + 1;
            while (end < window.count && window.row[end] != 16 && window.row[end] == first + end - i) {
                ++end;
            }
            auto& run = window.run[runs++];
            run.compact = i * 32;
            run.physical = (first / 16) * 1024 + (first % 16) * 32;
            run.bytes = (end - i) * 32;
            i = end;
        }
        window.runs = runs;
    }
}

#ifdef MOE_WINDOW_ARG
inline const volatile Window& window() {
    const auto* windows = reinterpret_cast<const volatile tt_l1_ptr Window*>(get_common_arg_val<uint32_t>(MOE_WINDOW_ARG));
#ifdef MOE_WINDOW_INDEX
    return windows[MOE_WINDOW_INDEX];
#else
    return windows[0];
#endif
}
#endif
}  // namespace moe_verify
