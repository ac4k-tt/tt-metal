// SPDX-License-Identifier: Apache-2.0
#include "marks.hpp"
#include "packets.hpp"
#include "payload.hpp"
#include "../projection/direct.hpp"

void kernel_main() {
    constexpr uint32_t bytes = get_compile_time_arg_val(0);
    constexpr uint32_t producers = get_compile_time_arg_val(1);
    constexpr bool streamed = get_compile_time_arg_val(2) != 0;
    constexpr bool direct = get_compile_time_arg_val(3);
    constexpr auto spec = TensorAccessorArgs<4>();
    const auto src = TensorAccessor(spec, get_arg_val<uint32_t>(0), 2048);
    const uint32_t rank = get_arg_val<uint32_t>(1), block = get_arg_val<uint32_t>(2);
    auto* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(3));
    record_clock(0);
    if constexpr (producers != 0) {
        auto* local = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
        noc_semaphore_wait_min(local, streamed ? 8 : producers);
    }
    record_clock(1);
    if constexpr (streamed) {
        for (uint32_t d = 0; d < 3; ++d) {
            const uint32_t xy = get_arg_val<uint32_t>(4 + d);
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(2)), 1u << (block % 5));
        }
    }
    cb_reserve_back(0, 16);
    // Fabric writes the seven disjoint remote slots. Fill our own slot directly.
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t tile = 20 * rank + 2 * block + i;
        const uint32_t dst = get_write_ptr(0) + (2 * rank + i) * bytes;
        if constexpr (direct) {
            const auto xy = get_arg_val<uint32_t>(7 + tile / 10);
            read_packed_column<bytes == 1024 ? 2 : 3>(xy, get_arg_val<uint32_t>(0), tile % 10, dst);
        } else {
            noc_async_read(src.get_noc_addr(tile), dst, bytes);
        }
    }
    noc_async_read_barrier();
    record_clock(2);
    if constexpr (tp8::pair_reduce) {
        if (tp8::Group{block / 5}.receives_partial(block % 5)) {
            count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        }
    }
    noc_semaphore_wait(count, 7);
    if constexpr (tp8::pair_reduce) {
        if (tp8::Group{block / 5}.forwards_partial(block % 5)) {
            const uint32_t next = get_arg_val<uint32_t>(direct ? 23 : 7);
            noc_semaphore_inc(get_noc_addr(next & 255, next >> 8, get_semaphore(0)), *count);
        }
    }
    noc_semaphore_set(count, 0);
    cb_push_back(0, 16);
    record_clock(3);
    if constexpr (streamed || tp8::pair_reduce) {
        noc_async_atomic_barrier();
    }
}
