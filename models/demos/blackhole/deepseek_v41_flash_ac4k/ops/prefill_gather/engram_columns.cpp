// SPDX-License-Identifier: Apache-2.0
// Each chip owns six adjacent columns of tiles. Fetch at most two
// independently indexed rows, then place bytes in the native tile faces.
#include "api/dataflow/dataflow_api.h"

namespace {
using Word = volatile tt_l1_ptr uint32_t*;
using Byte = volatile tt_l1_ptr uint8_t*;
inline Word ptr(uint32_t address) { return reinterpret_cast<Word>(address); }
}  // namespace

void kernel_main() {
    constexpr uint32_t cores = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr uint32_t size = get_compile_time_arg_val(2);
    constexpr auto ix = TensorAccessorArgs<3>();
    constexpr auto w = TensorAccessorArgs<ix.next_compile_time_args_offset()>();
    constexpr auto q = TensorAccessorArgs<w.next_compile_time_args_offset()>();
    constexpr auto y = TensorAccessorArgs<q.next_compile_time_args_offset()>();
    const auto keys = TensorAccessor(ix, get_common_arg_val<uint32_t>(0), 128u);
    const auto table = TensorAccessor(w, get_common_arg_val<uint32_t>(1), 192u);
    const auto ranks = TensorAccessor(q, get_common_arg_val<uint32_t>(2), 64u);
    const auto dest = TensorAccessor(y, get_common_arg_val<uint32_t>(3), 1088u);
    const uint32_t first = get_arg_val<uint32_t>(0) + SIDE * cores;
    const uint32_t tags = get_write_ptr(SIDE);
    const uint32_t values = tags + 32 * 128;
    const uint32_t scales = values + 64 * 192;
    const uint32_t output = scales + 64 * 192;
    noc_async_read_page(0, ranks, tags);
    noc_async_read_barrier();
    const uint32_t col = *ptr(tags) * 6;
    const uint32_t head = col / 8;
    const uint32_t extra = (col % 8 + 5) / 8;
    for (uint32_t j = first; j < rows / 32; j += cores * 2) {
        for (uint32_t r = 0; r < 32; r++) {
            noc_async_read_page(j * 32 + r, keys, tags + 128 * r);
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k <= extra; k++) {
            for (uint32_t r = 0; r < 32; r++) {
                const uint32_t row = ptr(tags + r * 128)[head + k];
                const uint32_t offset = (32 * k + r) * 192;
                noc_async_read_page(row, table, values + offset);
                noc_async_read_page(size + row / 16, table, scales + offset);
            }
        }
        noc_async_read_barrier();
        for (uint32_t n = 0; n < 6; ++n) {
            const uint32_t k = (col % 8 + n) / 8;
            const uint32_t tile = output + n * 1088;
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t offset = (k * 32 + r) * 192;
                const uint32_t sub = ptr(tags + r * 128)[head + k] % 16;
                const auto* s = reinterpret_cast<Byte>(scales + offset + sub * 12 + n * 2);
                const auto* source = ptr(values + offset + n * 32);
                auto* te = reinterpret_cast<Byte>(tile + (r / 16) * 32 + r % 16);
                auto* tm = ptr(tile + 64 + (r / 16) * 512 + (r % 16) * 16);
                te[0] = s[0];
                te[16] = s[1];
#pragma GCC unroll 4
                for (uint32_t i = 0; i < 4; ++i) {
                    tm[i] = source[i];
                    tm[64 + i] = source[i + 4];
                }
            }
            noc_async_write_page(j * 6 + n, dest, tile);
        }
        noc_async_write_barrier();
    }
}
