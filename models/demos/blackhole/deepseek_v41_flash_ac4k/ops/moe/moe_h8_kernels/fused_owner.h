// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "route_plan.h"
#include "../moe_verify_rows.h"

namespace splitk {
// This is a BRISC prologue on all A, panel and Down workers. No host-visible
// program boundary, persistent weight scratch, or additional compute kernel.
inline void prepare_owner() {
    constexpr uint32_t stride = 8, segment = 12 * stride * sizeof(uint16_t);
    constexpr uint32_t bytes = 10240, hit_bits = 10;
#ifdef H8_OWNER_PAIRED
    constexpr uint32_t waves = 2;
#else
    constexpr uint32_t waves = 1;
#endif
    constexpr uint32_t rows = waves * 48;
#ifdef H8_SINGLE_SLOT
    static_assert(waves == 1);
    constexpr uint32_t source_rows = 6;
#else
    constexpr uint32_t source_rows = 12;
#endif
    constexpr uint32_t arg = H8_OWNER_COMMON;
    static_assert(L1_ALIGNMENT == 16 && routed_slots == 6 && rows * stride <= (1u << hit_bits));
    static_assert(STREAM_EXPERTS >= (rows * routed_slots + 7 * local_experts) / 8);
    const uint32_t worker = get_arg_val<uint32_t>(H8_OWNER_WORKER);
    const uint32_t hidden = get_arg_val<uint32_t>(0);
    const uint32_t addr = get_arg_val<uint32_t>(24);
    auto* plan = reinterpret_cast<volatile tt_l1_ptr RoutePlan*>(addr);
    const uint32_t first = get_common_arg_val<uint32_t>(arg);
    const uint32_t ret = get_common_arg_val<uint32_t>(arg + 1);
    const uint32_t drain = get_common_arg_val<uint32_t>(arg + 2);
    const uint32_t x0 = get_common_arg_val<uint32_t>(arg + 3);
    [[maybe_unused]] const uint32_t x1 = get_common_arg_val<uint32_t>(arg + 4);
    const uint32_t ids[] = {get_common_arg_val<uint32_t>(arg + 5), get_common_arg_val<uint32_t>(arg + 6)};
#ifdef MOE_WINDOW_ARG
    const bool second = waves == 2 && (&moe_verify::window())[1].any_source;
#else
    const bool second = waves == 2;
#endif
    cb_reserve_back(15, 1);
    const uint32_t cb = get_write_ptr(15);
    for (uint32_t group = 0; group < 4; ++group) {
        for (uint32_t w = 0; w < waves; ++w) {
            const uint32_t dst = cb + (waves * group + w) * segment;
            if (!w || second) {
                const auto src = get_noc_addr(drain & 65535, drain >> 16, ids[w] + group * segment);
                noc_async_read_one_packet(src, dst, source_rows * stride * sizeof(uint16_t));
            } else {
                auto* invalid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
                for (uint32_t i = 0; i < segment / 4; ++i) invalid[i] = 0xffffffffu;
            }
        }
    }
    for (uint32_t off = 0; off < sizeof(plan->ready); off += MEM_ZEROS_SIZE) {
        const uint32_t left = sizeof(plan->ready) - off;
        noc_async_write(MEM_ZEROS_BASE, get_noc_addr(addr + off), left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    uint32_t counts[local_experts] = {};
    noc_async_read_barrier();
    auto* records = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cb);
#ifdef H8_OWNER_PAIRED
    if (worker < 48) {
        const uint32_t group = worker / 12, start = 2 * (worker % 6);
        const auto x = TensorAccessor(TensorAccessorArgs<H8_OWNER_CT>(), worker / 6 % 2 ? x1 : x0, bytes);
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t r = worker * 2 + i;
            bool take = false;
#pragma GCC unroll 6
            for (uint32_t j = 0; j < routed_slots; ++j) {
                take |= uint32_t(records[r * stride + j]) - first < local_experts;
            }
            if (take) noc_async_read(x.get_noc_addr(group * 12 + start + i), hidden + i * bytes, bytes);
        }
    }
#else
    const auto x = TensorAccessor(TensorAccessorArgs<H8_OWNER_CT>(), x0, bytes);
#endif
    auto* pairs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb + rows * stride * sizeof(uint16_t));
    uint32_t hits = 0;
    // Skip the unused second slot of each EP source. Hit indices keep
    // the full mailbox stride, so return and X addresses are unchanged.
    for (uint32_t i = 0; i < 4 * waves * source_rows; ++i) {
        const uint32_t row = i + (i / source_rows) * (12 - source_rows);
        [[maybe_unused]] const uint32_t begin = hits;
#pragma GCC unroll 6
        for (uint32_t slot = 0; slot < routed_slots; ++slot) {
            const uint32_t e = uint32_t(records[row * stride + slot]) - first;
            if (e < local_experts) {
                ++counts[e];
                pairs[hits++] = (e << hit_bits) | (row << 3) | slot;
            }
        }
#ifndef H8_OWNER_PAIRED
        if (worker < 8 && hits != begin) {
            noc_async_read_one_packet(x.get_noc_addr(row, worker * 1280), hidden + row * 1280, 1280);
        }
#endif
    }
    uint32_t active = 0, cursor = 0;
#ifdef H8_EARLY_GU
    uint32_t entry = local_experts;
#endif
    for (uint32_t e = 0; e < local_experts; ++e) {
        const uint32_t n = counts[e];
        plan->offsets[e] = counts[e] = cursor;
        cursor += n;
        if (n) {
#ifdef H8_EARLY_GU
            if (!active) entry = e;
#endif
            plan->active_ids[active++] = e;
        }
    }
#ifdef H8_EARLY_GU
    // Same-core one-shot. The first ID is in the signal itself, so NCRISC
    // need not access any plan fields until CB15 publication. 97 means idle.
    if (worker < 24) {
        auto* ticket = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
        noc_semaphore_set(ticket, (active >= H8_EARLY_GU ? entry : local_experts) + 1);
    }
#endif
    // A credits cannot reach any remote epoch word before its owning
    // BRISC has cleared it. Include all 49 workers, even the last Down
    // worker which does not own an X row, and all zero-hit workers.
    noc_async_read_barrier();
    noc_async_write_barrier();
    for (uint32_t i = 0; i < 24; ++i) {
        const uint32_t xy = get_common_arg_val<uint32_t>(arg + 7 + (i + worker) % 24);
        noc_semaphore_inc(get_noc_addr(xy & 65535, xy >> 16, get_semaphore(2)), 1);
    }
    plan->offsets[local_experts] = plan->hit_count = hits;
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan + 1);
    for (uint32_t i = 0; i < hits; ++i) {
        const uint32_t pair = pairs[i];
        out[counts[pair >> hit_bits]++] = pair & ((1u << hit_bits) - 1);
    }
    plan->active_count = active;
    if (worker == 33) {  // (2,8), also the writer publishing H8 progress to the Fabric senders.
        noc_async_write(addr + sizeof(plan->ready), get_noc_addr(ret), (route_words + hits) * 4);
        noc_async_write_barrier();
    }
    if (worker < 24) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 49);
    }
    noc_async_atomic_barrier();
    cb_push_back(15, 1);
}
}  // namespace splitk
