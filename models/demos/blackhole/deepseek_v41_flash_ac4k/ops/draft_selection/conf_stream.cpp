// SPDX-License-Identifier: Apache-2.0
// NCRISC fills both input streams while BRISC distributes the Markov embeddings.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t x = 8, w = 9, scalar = 10;
    constexpr uint32_t scale = get_compile_time_arg_val(0);
    constexpr auto xa = TensorAccessorArgs<1>();
    constexpr auto wa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ma = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    const auto hidden = TensorAccessor(xa, get_common_arg_val<uint32_t>(0), 2048);
    const auto weight = TensorAccessor(wa, get_common_arg_val<uint32_t>(1), 2048);
    const auto bias = TensorAccessor(ma, get_common_arg_val<uint32_t>(2), 2048);
    constexpr uint32_t length = 20, width = 8, distance = 4, capacity = 8;
    cb_reserve_back(x, width * capacity);
    cb_reserve_back(w, width * capacity);
    const uint32_t a = get_write_ptr(x), b = get_write_ptr(w);
    auto issue = [&](uint32_t block) {
        const uint32_t start = (block % capacity) * width * 2048;
        noc_async_read_set_trid(1 + block % distance);
        for (uint32_t k = 0; k < width; ++k) {
            const uint32_t q = block * width + k;
            const uint32_t offset = start + k * 2048;
            if (block < length) {
                noc_async_read_one_packet(hidden.get_noc_addr(q), a + offset, 2048);
                noc_async_read_one_packet(weight.get_noc_addr(q), b + offset, 2048);
            } else {
                noc_async_read_one_packet(bias.get_noc_addr(k), b + offset, 2048);
            }
        }
    };
    for (uint32_t i = 0; i < distance; ++i) {
        issue(i);
    }
    for (uint32_t i = 0; i <= length; ++i) {
        noc_async_read_barrier_with_trid(1 + i % distance);
        if (i < length) {
            cb_push_back(x, width);
        }
        cb_push_back(w, width);
        const uint32_t next = i + distance;
        if (next <= length) {
            if (next >= capacity) {
                if (next < length) {
                    cb_reserve_back(x, distance * width);
                }
                cb_reserve_back(w, distance * width);
            }
            issue(next);
        }
    }
    noc_async_read_set_trid(0);
    cb_reserve_back(scalar, 1);
    auto* packed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(scalar));
#pragma GCC unroll 8
    for (uint32_t j = 0; j < 1024; ++j) {
        packed[j] = scale;
    }
    cb_push_back(scalar, 1);
}
