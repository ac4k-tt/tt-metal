// SPDX-License-Identifier: Apache-2.0
// Compact local hits for the single-window Verify path without changing row order.
#include "api/dataflow/dataflow_api.h"
#include "route_plan.h"
#include "../moe_verify_rows.h"

namespace {
using namespace splitk;
constexpr uint32_t rows = 48, stride = 8, shard = 1280;
static_assert(L1_ALIGNMENT == 16 && routed_slots == 6 && local_experts == 96);
static_assert(rows * stride < 512 && (local_experts << 9) <= 65536);
static_assert(rows * (stride + routed_slots) * 2 <= 48 * 32);

inline void fence_x() {
    noc_async_read_barrier();
    for (uint32_t off = 10; off < 14; off += 2) {
        noc_semaphore_inc(
            get_noc_addr(get_arg_val<uint32_t>(off), get_arg_val<uint32_t>(off + 1), get_semaphore(2)), 1);
    }
    noc_async_atomic_barrier();
}
}  // namespace

void kernel_main() {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().any_source) {
        return;
    }
#endif
    using namespace splitk;
    const auto x = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(0), 10240);
    const uint32_t start = get_arg_val<uint32_t>(2), bank = get_arg_val<uint32_t>(6);
    const uint32_t hidden = get_arg_val<uint32_t>(4);
    const auto read = [&](uint32_t row) {
        noc_async_read_one_packet(x.get_noc_addr(row, bank * shard), hidden + row * shard, shard);
    };
    const uint32_t scratch = get_write_ptr(15);
    const auto* records = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scratch);
    const uint32_t addr = get_arg_val<uint32_t>(3), lane = get_arg_val<uint32_t>(7);
    auto* plan = reinterpret_cast<volatile tt_l1_ptr RoutePlan*>(addr);
    cb_reserve_back(15, 1);
    noc_async_read(
        get_noc_addr(get_arg_val<uint32_t>(8), get_arg_val<uint32_t>(9), get_arg_val<uint32_t>(1)),
        scratch,
        rows * stride * 2);
    // Clear the independent per-sequence counters while loading route IDs.
    for (uint32_t off = 0; off < sizeof(plan->ready); off += MEM_ZEROS_SIZE) {
        const uint32_t left = sizeof(plan->ready) - off;
        noc_async_write(MEM_ZEROS_BASE, get_noc_addr(addr + off), left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    uint32_t counts[local_experts] = {};
    noc_async_read_barrier();
    // Use the unused upper part of CB15 for compact 7-bit expert and 9-bit hit pairs.
    auto* pairs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + rows * stride * 2);
    uint32_t hits = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t begin = hits;
#pragma GCC unroll 6
        for (uint32_t slot = 0; slot < routed_slots; ++slot) {
            const uint32_t e = uint32_t(records[row * stride + slot]) - start;
            if (e < local_experts) {
                ++counts[e];
                pairs[hits++] = (e << 9) | (row << 3) | slot;
            }
        }
        if (lane == 0 && hits > begin) {
            read(row);
        }
    }
    uint32_t active = 0, cursor = 0;
    for (uint32_t e = 0; e < local_experts; ++e) {
        const uint32_t n = counts[e];
        plan->offsets[e] = counts[e] = cursor;
        cursor += n;
        if (n) {
            plan->active_ids[active++] = e;
        }
    }
    plan->active_count = active;
    plan->offsets[local_experts] = plan->hit_count = hits;
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan + 1);
    for (uint32_t i = 0; i < hits; ++i) {
        const uint32_t pair = pairs[i];
        out[counts[pair >> 9]++] = pair & 511;
    }
    if (lane == 8 && bank == 0) {
        const uint32_t source = addr + sizeof(plan->ready);
        noc_async_write(source, get_noc_addr(get_arg_val<uint32_t>(5)), (route_words + hits) * 4);
    }
    noc_async_write_barrier();
    if (!lane) {
        fence_x();
    }
    if (lane == 1 || lane == 2) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
    }
    cb_push_back(15, 1);
}
