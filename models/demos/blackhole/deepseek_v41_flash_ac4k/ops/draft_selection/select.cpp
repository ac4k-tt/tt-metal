// SPDX-License-Identifier: Apache-2.0
// The only core that consults the embedding table. Send the U unpadded
// rows to all projection workers, and store all 5U rows once for confidence.
#include "../draft_multicast.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

namespace {
// Unsigned IEEE ordering with identical keys for both zeros. A NaN in
// lane zero remains the winner. No later NaN displaces a numeric value.
inline uint32_t ranking_key(uint32_t x, uint32_t lane) {
    if ((x & 0x7fffffffu) > 0x7f800000u) {
        return lane ? 0u : 0xffffffffu;
    }
    const uint32_t sign = x >> 31;
    return (x ^ ((0u - sign) | 0x80000000u)) + sign;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t users = get_compile_time_arg_val(0);
    constexpr uint32_t lanes = get_compile_time_arg_val(1);
    constexpr auto ta = TensorAccessorArgs<2>();
    constexpr auto ea = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
    constexpr auto da = TensorAccessorArgs<ea.next_compile_time_args_offset()>();

    const auto token = TensorAccessor(ta, get_common_arg_val<uint32_t>(0), 4);
    const auto table = TensorAccessor(ea, get_common_arg_val<uint32_t>(1), 512);
    const auto output = TensorAccessor(da, get_common_arg_val<uint32_t>(2), 10 * users * 4);
    const uint32_t rects = get_arg_val<uint32_t>(0);
    const uint32_t rank = get_arg_val<uint32_t>(1);
    const uint32_t base = get_write_ptr(0);
    auto* rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    const auto* winners = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(base + 2048);
    const auto address = base + 3072;
    auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
    const uint32_t box = base + 3456;
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box);
    Noc noc;
    experimental::CB dest(7);
    dest.reserve_back(8);
    noc.async_write_zeros(dest, 16384, {.offset_bytes = 0});
    auto* packed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dest.get_write_ptr());
    for (uint32_t u = 0; u < users; ++u) {
        noc_async_read(token.get_noc_addr(u), address + u * 64, 4);
    }
    noc_async_read_barrier();
    noc.write_zeros_l1_barrier();
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    const uint32_t flag = get_semaphore(2);
    for (uint32_t step = 0; step < 5; ++step) {
        for (uint32_t u = 0; u < users; ++u) {
            noc_async_read(table.get_noc_addr(ids[u * 16]), base + 512 * u, 512);
        }
        noc_async_read_barrier();
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag), step + 1);
        dspark::publish<users * 512>(base, base, flag, rects, 2);
        for (uint32_t u = 0; u < users; ++u) {
            const uint32_t t = step * users + u;
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t offset = k * 512 + (t / 16) * 256 + (t % 16) * 8;
#pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t j = u * 128 + k * 16 + i;
                    packed[offset + i] = rows[j];
                    packed[offset + 128 + i] = rows[j + 8];
                }
            }
        }
        // The final Markov input is available before the final winner.
        if (step == 4) {
            dest.push_back(8);
        }
        noc_semaphore_wait_min(ready, step + 1);
        // XOR axes 1,3,4 concatenate halves. Recover rank order before
        // applying the release's strict comparison, including score ties.
        for (uint32_t u = 0; u < users; ++u) {
            uint32_t maximum = 0;
            uint32_t best = 0;
            for (uint32_t l = 0; l < lanes; ++l) {
                const uint32_t delta = rank ^ l;
                const uint32_t index = delta ^ ((delta >> 1) & 1u);
                const auto* pair = winners + (index * users + u) * 4;
                const uint32_t score = ranking_key(pair[0], l);
                if (!l || score > maximum) {
                    maximum = score;
                    best = l * 16160 + pair[1];
                }
            }
            ids[u * 16] = best;
            words[step * users + u] = best;
        }
    }
    cb_wait_front(11, 1);
    const auto* scores = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(11));
    for (uint32_t i = 0; i < 5 * users; ++i) {
        words[5 * users + i] = scores[(i / 16) * 512 + (i % 16) * 16];
    }
    noc_async_write(box, output.get_noc_addr(0), 10 * users * 4);
    cb_pop_front(11, 1);
    noc_async_write_barrier();
}
