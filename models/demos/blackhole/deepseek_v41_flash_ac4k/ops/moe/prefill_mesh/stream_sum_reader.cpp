// SPDX-License-Identifier: Apache-2.0
#include "mesh_sum.hpp"
using namespace sum32;

void kernel_main() {
    constexpr auto ys = TensorAccessorArgs<2>();
    constexpr auto is = TensorAccessorArgs<ys.next_compile_time_args_offset()>();
    const auto y = TensorAccessor(ys, get_common_arg_val<uint32_t>(0), 5120 * 4u);
    const auto ids = TensorAccessor(is, get_common_arg_val<uint32_t>(1), 2048u);
    const uint32_t w = get_arg_val<uint32_t>(0), col = w % columns;
    const uint32_t index = get_write_ptr(8), zero = index + 1024;
    for (uint32_t k = 0; k < 1024; ++k) {
        words(zero)[k] = 0;
    }
#ifdef PREFILL_LENGTH_WORD
    const uint32_t valid = prefill_rows(get_common_arg_val<uint32_t>(2), index + 5120);
#endif
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t first = col / 5 * 32 + (w / columns * 2 + half) * (slots * burst);
        for (uint32_t step = 0; step < 32; ++step) {
            cb_reserve_back(6, 1);
            auto meta = words(get_write_ptr(6));
            const uint32_t owner = get_arg_val<uint32_t>(1 + step);
#ifdef PREFILL_LENGTH_WORD
            if (owner * rows >= valid) {
                meta[0] = 0;
                cb_push_back(6, 1);
                continue;
            }
#endif
            const uint32_t start = owner * rows + first;
            noc_async_read(ids.get_noc_addr(start / 32, start % 32 * 64), index, slots * burst * 64);
            noc_async_read_barrier();
            uint32_t sizes = 0;
            for (uint32_t r = 0; r < slots * burst; ++r) {
                const auto* a = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(index + r * 64 + 24);
                uint32_t n = 0;
                for (uint32_t k = 0; k < 6; ++k) {
                    if (words(index + r * 64)[k] != 0xffffffffu) {
                        meta[1 + r * 6 + n] = static_cast<uint32_t>(a[k]) << 16;
                        ++n;
                    }
                }
                if (!n) {
                    meta[1 + r * 6] = 0;
                }
                sizes |= (n ? n : 1) << (4 * r);
            }
            meta[0] = sizes;
            cb_push_back(6, 1);
            for (uint32_t r = 0; r < slots * burst; ++r) {
                cb_reserve_back(0, 6);
                const uint32_t buffer = get_write_ptr(0);
                uint32_t n = 0;
                for (uint32_t k = 0; k < 6; ++k) {
                    const uint32_t row = words(index + r * 64)[k];
                    if (row != 0xffffffffu) {
                        noc_async_read<tile>(y.get_noc_addr(row, (col % 5) * tile), buffer + n * tile, tile);
                        ++n;
                    }
                }
                if (!n) {
                    noc_async_read<tile>(get_noc_addr(zero), buffer, tile);
                }
                noc_async_read_barrier();
                cb_push_back(0, 6);
            }
        }
    }
}
