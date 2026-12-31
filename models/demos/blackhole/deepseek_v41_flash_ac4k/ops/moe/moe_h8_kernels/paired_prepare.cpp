// SPDX-License-Identifier: Apache-2.0
// A B16 owner consumes the two EP4 dispatches as one source-major H8 plan.
#include "api/dataflow/dataflow_api.h"
#include "route_plan.h"
#include "../moe_verify_rows.h"

void kernel_main() {
    using namespace splitk;
    constexpr uint32_t sources = 4, per_half = 12, rows = 2 * sources * per_half;
    constexpr uint32_t stride = 8, bytes = 10240;
    constexpr uint32_t hit_bits = 10;
    static_assert(L1_ALIGNMENT == 16 && sizeof(uint16_t) * stride == L1_ALIGNMENT);
    static_assert(routed_slots <= stride && rows * stride <= (1u << hit_bits));
    static_assert(STREAM_EXPERTS >= (rows * routed_slots + 7 * local_experts) / 8);
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().any_source) {
        return;
    }
#ifndef SINGLE_DISPATCH
    const bool second = (&moe_verify::window())[1].any_source;
#endif
#else
    [[maybe_unused]] const bool second = true;
#endif
    const uint32_t x0 = get_arg_val<uint32_t>(0);
    [[maybe_unused]] const uint32_t x1 = get_common_arg_val<uint32_t>(0);
    const uint32_t ids[] = {get_arg_val<uint32_t>(1), get_common_arg_val<uint32_t>(1)};
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t addr = get_arg_val<uint32_t>(3);
    auto* plan = reinterpret_cast<volatile tt_l1_ptr RoutePlan*>(addr);
    const uint32_t bank = get_arg_val<uint32_t>(6), y = get_arg_val<uint32_t>(7);
    const uint32_t drain_x = get_arg_val<uint32_t>(8), drain_y = get_arg_val<uint32_t>(9);

    cb_reserve_back(15, 1);
    const uint32_t cb = get_write_ptr(15);
    constexpr uint32_t segment = per_half * stride * 2;
    for (uint32_t group = 0; group < sources; ++group) {
        for (uint32_t w = 0; w < 2; ++w) {
#ifdef SINGLE_DISPATCH
            const uint32_t dst = cb + (w * sources + group) * segment;
            if (!w) {
#else
            const uint32_t dst = cb + (2 * group + w) * segment;
            if (!w || second) {
#endif
                const auto src = get_noc_addr(drain_x, drain_y, ids[w] + group * segment);
                noc_async_read_one_packet(src, dst, segment);
            } else {
                // Skipped upper dispatch leaves its persistent storage untouched.
                auto* invalid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
                for (uint32_t i = 0; i < segment / 4; ++i) {
                    invalid[i] = 0xffffffffu;
                }
            }
        }
    }
    // Arm all H8 epochs while the two windows' ID records are in flight.
    for (uint32_t off = 0; off < sizeof(plan->ready); off += MEM_ZEROS_SIZE) {
        const uint32_t left = sizeof(plan->ready) - off;
        noc_async_write(MEM_ZEROS_BASE, get_noc_addr(addr + off), left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    uint32_t counts[local_experts] = {};
    noc_async_read_barrier();
    auto* records = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cb);
    // Use two complete rows on each of 48 cores. These shards stay live
    // until all Gate/Up consumers of this plan have read their 640 columns.
    const uint32_t worker = get_arg_val<uint32_t>(10);
    if (worker < 48) {
        const uint32_t hidden = get_arg_val<uint32_t>(4);
#ifdef SINGLE_DISPATCH
        const uint32_t group = worker / 6, start = 2 * (worker % 6);
        const auto x = TensorAccessor(TensorAccessorArgs<0>(), x0, bytes);
#else
        const uint32_t group = worker / 12, start = 2 * (worker % 6);
        const auto x = TensorAccessor(TensorAccessorArgs<0>(), worker / 6 % 2 ? x1 : x0, bytes);
#endif
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t r = worker * 2 + i;
            bool take = false;
#pragma GCC unroll 6
            for (uint32_t j = 0; j < routed_slots; ++j) {
                take |= uint32_t(records[r * stride + j]) - first < local_experts;
            }
            if (take) {
                noc_async_read(x.get_noc_addr(group * per_half + start + i), hidden + i * bytes, bytes);
            }
        }
    }

    // Scan the six slots once while X loads. The last (row, slot) is (95, 5),
    // so the hit needs ten bits and cannot share a uint16_t with the expert.
    auto* pairs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb + rows * stride * sizeof(uint16_t));
    uint32_t hits = 0;
    for (uint32_t row = 0; row < rows; ++row) {
#pragma GCC unroll 6
        for (uint32_t slot = 0; slot < routed_slots; ++slot) {
            const uint32_t e = uint32_t(records[row * stride + slot]) - first;
            if (e < local_experts) {
                ++counts[e];
                pairs[hits++] = (e << hit_bits) | (row << 3) | slot;
            }
        }
    }
    if (worker < 48) {
        noc_async_read_barrier();
        for (uint32_t i = 0; i < 24; ++i) {
            const uint32_t xy = get_common_arg_val<uint32_t>(2 + (worker + i) % 24);
            noc_semaphore_inc(get_noc_addr(xy & 65535, xy >> 16, get_semaphore(2)), 1);
        }
    }
    // Reuse counts as per-expert cursors, preserving source row and slot order.
    uint32_t active = 0, cursor = 0;
    for (uint32_t e = 0; e < local_experts; ++e) {
        const uint32_t n = counts[e];
        plan->offsets[e] = counts[e] = cursor;
        cursor += n;
        if (n) {
            plan->active_ids[active++] = e;
        }
    }
    plan->offsets[local_experts] = plan->hit_count = hits;
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan + 1);
    for (uint32_t i = 0; i < hits; ++i) {
        const uint32_t pair = pairs[i];
        out[counts[pair >> hit_bits]++] = pair & ((1u << hit_bits) - 1);
    }
    plan->active_count = active;
    if (y == 8 && bank == 0) {
        noc_async_write(addr + sizeof(plan->ready), get_noc_addr(get_arg_val<uint32_t>(5)), (route_words + hits) * 4);
    }
    noc_async_write_barrier();
    if (worker < 24) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 48);
    }
    noc_async_atomic_barrier();
    cb_push_back(15, 1);
}
