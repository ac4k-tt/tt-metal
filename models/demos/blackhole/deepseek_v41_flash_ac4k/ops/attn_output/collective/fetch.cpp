// SPDX-License-Identifier: Apache-2.0
#include "marks.hpp"
#include "packets.hpp"
#include "../projection/direct.hpp"

void kernel_main() {
    constexpr uint32_t bytes = get_compile_time_arg_val(0);
    constexpr uint32_t producers = get_compile_time_arg_val(1);
    constexpr bool streamed = get_compile_time_arg_val(2) != 0;
    constexpr bool direct = get_compile_time_arg_val(3);
    constexpr auto spec = TensorAccessorArgs<4>();
    const auto src = TensorAccessor(spec, get_arg_val<uint32_t>(0), 2048);
    const uint32_t link = get_arg_val<uint32_t>(1), peers = get_arg_val<uint32_t>(2);
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    record_clock(0);
    if constexpr (producers != 0 && !streamed) {
        noc_semaphore_wait_min(ready, producers);
    }
    for (uint32_t k = 0; k < 5; ++k) {
        const tp8::Group group{link};
        const uint32_t count = group.span(false, k);
        const uint32_t offset = count == 2 && group.follower(k);
        if constexpr (streamed) {
            do {
                invalidate_l1_cache();
            } while (!(*ready & (1u << k)));
        }
        record_clock(1 + k);
        if (offset == 0)
            cb_reserve_back(3, count * 2 * peers);
        const uint32_t ptr = get_write_ptr(3);
        for (uint32_t d = 0; d < peers; ++d) {
            const uint32_t owner = get_arg_val<uint32_t>(3 + d);
            const uint32_t tile = 20 * owner + 2 * (k + 5 * link);
            const uint32_t dst = ptr + (count * d + offset) * tp8::payload(bytes);
            if constexpr (direct) {
                const auto xy = get_arg_val<uint32_t>(3 + peers + tile / 10);
                const uint32_t slot = k;
                for (uint32_t i = 0; i < 2; ++i) {
                    read_packed_column<bytes == 1024 ? 2 : 3>(
                        xy, get_arg_val<uint32_t>(0), tile % 10 + i, dst + i * bytes);
                }
            } else {
                noc_async_read(src.get_noc_addr(tile), dst, bytes);
                noc_async_read(src.get_noc_addr(tile + 1), dst + bytes, bytes);
            }
        }
        noc_async_read_barrier();
        if (offset + 1 == count)
            cb_push_back(3, count * 2 * peers);
        record_clock(6 + k);
    }
}
