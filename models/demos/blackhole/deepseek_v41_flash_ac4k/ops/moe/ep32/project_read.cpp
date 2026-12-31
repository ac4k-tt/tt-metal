// SPDX-License-Identifier: Apache-2.0
#include "project_data.hpp"

void kernel_main() {
    using namespace project;
    const auto counts = TensorAccessor(ns, get_common_arg_val<uint32_t>(1), experts > 13 ? 128u : 64u);
    constexpr uint32_t page_tiles = contiguous ? 8 : 1;
    constexpr uint32_t page = page_tiles * wb;
    const auto w = TensorAccessor(ws, get_common_arg_val<uint32_t>(2), page);
#ifdef TEMPORARY_EXPERTS
    constexpr auto hs = TensorAccessorArgs<ys.next_compile_time_args_offset()>();
    const auto panels = TensorAccessor(hs, get_common_arg_val<uint32_t>(4), page);
#endif
    auto address = [&](uint32_t index) {
#ifdef TEMPORARY_EXPERTS
        // An exchange stripe contributes 90 pages of Gate/Up and 45
        // pages of Down. The receiver concatenates in chip-major order.
        constexpr uint32_t per_expert = k * pitch / page_tiles;
        if (index >= 12 * per_expert) {
            const uint32_t j = index - 12 * per_expert;
            const uint32_t slot = j / per_expert;
            const uint32_t local_page = j % per_expert;
            constexpr uint32_t stripe = down ? 45 : 90;
            const uint32_t base = (local_page / stripe * TEMPORARY_EXPERTS + slot) * 135;
            return panels.get_noc_addr(base + (down ? 90 : 0) + local_page % stripe);
        }
#endif
        return w.get_noc_addr(index);
    };
    const uint32_t lane = get_arg_val<uint32_t>(0);
    const uint32_t col = get_arg_val<uint32_t>(1) * ct;
    cb_reserve_back(meta, 1);
    auto* ends = ptr(get_write_ptr(meta));
    noc_async_read_page(0, counts, get_write_ptr(meta));
    noc_async_read_barrier();
    cb_push_back(meta, 1);
    Broadcast<true> send;
    uint32_t start = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t end = ends[1 + e];
        const bool use_group = contiguous || end - start >= lanes;
        const bool empty = skip(start, end, first_row(start, lane));
        start = end;
        if (empty) {
            continue;
        }
        cb_reserve_back(b, panel);
        if constexpr (!down) {
            cb_reserve_back(other, panel);
        }
        const uint32_t p = get_write_ptr(b);
        const uint32_t q = down ? 0 : get_write_ptr(other);
        if (use_group && !send.sender) {
            send.receive();
        } else {
            if constexpr (contiguous) {
                constexpr uint32_t chunks = panel / page_tiles;
                const uint32_t head = (e * k * pitch + col * k) / page_tiles;
                const uint32_t rotation = get_arg_val<uint32_t>(1) % 8;
                for (uint32_t u = 0; u < chunks; u++) {
                    // Offset simultaneous readers across the eight banks;
                    // the operand still reaches L1 in increasing K order.
                    const uint32_t t = (u + rotation) % chunks;
                    noc_async_read<page>(address(head + t), p + t * page, page);
                    if constexpr (!down) {
                        noc_async_read<page>(address(head + n * k / page_tiles + t), q + t * page, page);
                    }
                }
            } else {
                for (uint32_t r = 0; r < k; ++r) {
                    const uint32_t offset = (e * k + r) * pitch + col;
                    for (uint32_t c = 0; c < ct; ++c) {
                        const uint32_t tile = (r * ct + c) * wb;
                        noc_async_read<wb>(w.get_noc_addr(offset + c), p + tile, wb);
                        if constexpr (!down) {
                            noc_async_read<wb>(w.get_noc_addr(offset + n + c), q + tile, wb);
                        }
                    }
                }
            }
            noc_async_read_barrier();
            if (use_group) {
                send.publish(p, panel * wb, q);
            }
        }
        cb_push_back(b, panel);
        if constexpr (!down) {
            cb_push_back(other, panel);
        }
    }
    noc_async_full_barrier();
}
