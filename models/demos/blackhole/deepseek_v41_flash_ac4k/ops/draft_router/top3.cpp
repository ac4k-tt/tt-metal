// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

namespace {
union F32 {
    uint32_t bits;
    float value;
};
inline float value(uint32_t bits) { return F32{bits}.value; }
inline uint32_t order(uint32_t bits) { return bits ^ ((0u - (bits >> 31)) | 0x80000000u); }
inline uint16_t rounded(float x) {
    F32 f;
    f.value = x;
    return (f.bits + 0x7fffu + ((f.bits >> 16) & 1u)) >> 16;
}
}  // namespace
void kernel_main() {
    constexpr uint32_t users = get_compile_time_arg_val(2);
    const auto activity = TensorAccessor(TensorAccessorArgs<3>(), get_common_arg_val<uint32_t>(0), 128);
    const uint32_t scratch = get_write_ptr(21);
    noc_async_read(activity.get_noc_addr(0), scratch, 4);
    const float scale = value(get_compile_time_arg_val(0)), eps = value(get_compile_time_arg_val(1));
    const uint32_t row = get_arg_val<uint32_t>(0);
    const uint32_t off = (row / 16) * 512 + (row % 16) * 16;
    const auto* rank = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_write_ptr(7)) + off;
    const auto* score = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_write_ptr(6)) + off;
    uint32_t best[3] = {}, columns[3] = {};
    auto position = [](uint32_t j) { return (j / 32) * 1024 + ((j / 16) % 2) * 256 + j % 16; };
    for (uint32_t n = 0; n < 4; ++n) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1 + n)), 1);
        for (uint32_t j = n * 32; j < n * 32 + 32; ++j) {
            const uint32_t key = order(rank[position(j)]);
            if (key <= best[2]) {
                continue;
            }
            uint32_t dst = 2;
            if (key > best[1]) {
                best[2] = best[1];
                columns[2] = columns[1];
                dst = 1;
                if (key > best[0]) {
                    best[1] = best[0];
                    columns[1] = columns[0];
                    dst = 0;
                }
            }
            best[dst] = key;
            columns[dst] = j;
        }
    }
    float v[3], sum = 0;
    for (uint32_t j = 0; j < 3; ++j) {
        v[j] = value(score[position(columns[j])]);
        sum += v[j];
    }
    noc_async_read_barrier();
    const uint32_t mask = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch);
    const uint32_t payload = scratch + 64;
    auto* record = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(payload);
    for (uint32_t i = 0; i < 8; ++i) {
        record[i] = 0xffffu;
        record[i + 8] = 0;
    }
    if (mask & (1u << (row % users))) {
        for (uint32_t i = 0; i < 3; ++i) {
            // Preserve the original Top3 order within each 96-ID owner range.
            record[i] = columns[i] + 64 * (columns[i] / 32);
            record[i + 8] = rounded((v[i] / (sum + eps)) * scale);
        }
    }
    // Match the Verify dispatch contract. Every physical row, including
    // an idle slot, releases exactly one bit after both records are visible.
    const uint32_t local = get_write_ptr(15) + 32 * row;
    auto dest = [](uint32_t n, uint32_t addr) {
        const uint32_t xy = get_arg_val<uint32_t>(1 + n);
        return get_noc_addr(xy & 65535u, xy >> 16, addr);
    };
    noc_async_write(payload, dest(0, local), 32);
    noc_async_write(payload, dest(1, local), 32);
    noc_async_write_barrier();
    noc_semaphore_inc(dest(0, get_semaphore(2)), 1u << row);
    noc_semaphore_inc(dest(1, get_semaphore(2)), 1u << row);
    noc_async_atomic_barrier();
}
