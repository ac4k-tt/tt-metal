// SPDX-License-Identifier: Apache-2.0
// One worker per (layer, head, half, four-row band, 12-row block).
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t blocks = (rows + 11) / 12;
    constexpr auto ia = TensorAccessorArgs<1>();
    constexpr auto oa = TensorAccessorArgs<ia.next_compile_time_args_offset()>();
    const auto input = TensorAccessor(ia, get_common_arg_val<uint32_t>(0), 2048);
    const auto output = TensorAccessor(oa, get_common_arg_val<uint32_t>(1), 2048 * blocks);
    const uint32_t worker = get_arg_val<uint32_t>(0);
    const uint32_t lane = worker % 4, page = (worker / 4) % 12, block = worker / 48;
    cb_reserve_back(0, 1);
    const uint32_t base = get_write_ptr(0);
    for (uint32_t band = 0; band < 3; ++band) {
        const uint32_t row = 12 * block + 4 * band + lane;
        if constexpr (rows == 6) {
            if (row >= rows) {
                auto* padding = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + band * 256);
                for (uint32_t i = 0; i < 64; ++i)
                    padding[i] = 0;
                continue;
            }
        }
        const uint32_t face = row * 6 + page / 2;
        noc_async_read_one_packet(
            input.get_noc_addr(face / 4) + 512 * (face % 4) + 256 * (page % 2), base + band * 256, 256);
    }
    noc_async_read_barrier();
    const auto* codes = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
    const uint64_t dst = output.get_noc_addr(page) + block * 2048 + lane * 64;
    for (uint32_t i = 0; i < 8; ++i) {
        auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 768 + 64 * i);
        for (uint32_t k = 0; k < 16; ++k) {
            const uint32_t q = 16 * i + k;
            words[k] =
                (1u << 30) | (codes[q] & 511u) | ((codes[128 + q] & 511u) << 9) | ((codes[256 + q] & 511u) << 18);
        }
        noc_async_write_one_packet(base + 768 + 64 * i, dst + 256 * i, 64);
    }
    noc_async_write_barrier();
}
