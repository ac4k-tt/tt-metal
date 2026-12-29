// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

// One private scratch page per reader. Each lane produces a contiguous
// subsequence of at most 128 *valid* addresses. Exchange sizes and data
// within the row to compact missing pages without moving the block cuts.
template <uint32_t Offset>
inline uint32_t build_index(uint32_t tok, uint32_t lane, volatile tt_l1_ptr uint32_t* idx) {
    constexpr uint32_t ratio = get_compile_time_arg_val(Offset);
    constexpr uint32_t src_off = get_compile_time_arg_val(Offset + 1);
    constexpr uint32_t max_pages = get_compile_time_arg_val(Offset + 2);
    constexpr uint32_t scratch = get_compile_time_arg_val(Offset + 3);
    constexpr uint32_t count = get_compile_time_arg_val(Offset + 4);
    constexpr auto ctrl_args = TensorAccessorArgs<Offset + 5, 6>();
    constexpr auto table_args = TensorAccessorArgs<ctrl_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    const auto control = TensorAccessor(ctrl_args, get_common_arg_val<uint32_t>(2));
    const uint32_t ring_base = get_common_arg_val<uint32_t>(5);
    const uint32_t slot = tok / 6;
    cb_reserve_back(scratch, 1);
    const uint32_t base = (get_write_ptr(scratch) + 63u) & ~63u;
    const uint32_t id_base = base + 128, table_base = base + 640;
    const uint32_t slices = table_base + ((max_pages * 4 + 63u) & ~63u);
    const auto* ctrl = reinterpret_cast<volatile tt_l1_ptr int32_t*>(base);
    {
        DeviceZoneScopedN("A33_R_CTRL");
        noc_async_read_one_packet(control.get_noc_addr(0), base, 128);
        noc_async_read_barrier();
    }
    const int32_t pos = ctrl[8 + tok];
    if (!ctrl[slot] || static_cast<int32_t>(tok % 6) >= ctrl[4 + slot] || pos < 0) {
        return 0;
    }
    const uint32_t p = pos;
    const uint32_t nw = p < 128 ? p + 1 : 128;
    const uint32_t n = ratio ? (p + 1) / (ratio ? ratio : 1u) : 0;
    auto wait_updates = [&]() {
        DeviceZoneScopedN("A33_WAIT_KV");
        uint32_t prior = 0;
        for (uint32_t i = slot * 6; i <= tok; ++i) {
            prior += ctrl[8 + i] >= 0;
        }
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7));
        noc_semaphore_wait(ready, prior);
        noc_semaphore_set(ready, 0);
    };
    constexpr uint32_t stride = 576;
    const uint32_t local = slices + stride * lane;
    auto* part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local);
    uint32_t size = 0;
    const uint32_t ring = ring_base + slot * 288;
    const uint32_t first_key = (p + 1 - nw) % 288;
    {
        DeviceZoneScopedN("A33_LOOKUP");
        if (lane == 0) {
            uint32_t head = first_key;
            while (size < nw) {
                part[size++] = ring + head;
                if (++head == 288) {
                    head = 0;
                }
            }
        } else if constexpr (ratio) {
            const uint32_t start = (lane - 1) * 128;
            if (start < n) {
                const auto table = TensorAccessor(table_args, get_common_arg_val<uint32_t>(3));
                const uint32_t lines = p / 2048 + 1;
                const uint32_t bytes = lines * 64 < max_pages * 4 ? lines * 64 : max_pages * 4;
                noc_async_read(table.get_noc_addr(slot), table_base, bytes);
                if (n > 512) {
                    const auto ids = TensorAccessor(ids_args, get_common_arg_val<uint32_t>(4));
                    noc_async_read_one_packet(ids.get_noc_addr(tok) + start * 4, id_base, 512);
                }
                noc_async_read_barrier();
                const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(id_base);
                const auto* pages = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_base);
                const uint32_t limit = n - start < 128 ? n - start : 128;
                for (uint32_t i = size; i < limit; ++i) {
                    const uint32_t e = n > 512 ? ids[i] : start + i;
                    if (e < n && e * ratio / 128 < max_pages) {
                        const uint32_t page = pages[e * ratio / 128];
                        if (page < count) {
                            const uint32_t row = page * 320 + src_off + (e * ratio % 128) / ratio;
                            part[size++] = row;
                        }
                    }
                }
            }
        }
        part[128] = size;
    }
    uint32_t valid = nw;
    if constexpr (ratio) {
        DeviceZoneScopedN("A33_COMPACT");
        auto peer = [](uint32_t g, uint32_t addr) {
            return get_noc_addr(get_arg_val<uint32_t>(2 + 2 * g), get_arg_val<uint32_t>(3 + 2 * g), addr);
        };
        for (uint32_t g = 0; g < 5; ++g) {
            if (g != lane) {
                noc_async_write_one_packet(local, peer(g, slices + stride * lane), stride);
            }
        }
        noc_async_write_barrier();
        for (uint32_t g = 0; g < 5; ++g) {
            if (g != lane) {
                noc_semaphore_inc(peer(g, get_semaphore(8)), 1);
            }
        }
        auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8));
        noc_semaphore_wait(arrived, 4);
        noc_semaphore_set(arrived, 0);
        noc_async_atomic_barrier();
        // Retain only this lane’s interval of the compacted list.
        valid = 0;
        for (uint32_t g = 0; g < 5; ++g) {
            const auto* data = g == lane ? part : reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slices + g * stride);
            const uint32_t end = valid + data[128];
            const uint32_t lo = valid > lane * 128 ? valid : lane * 128;
            const uint32_t hi = end < (lane + 1) * 128 ? end : (lane + 1) * 128;
            for (uint32_t i = lo; i < hi; ++i) {
                idx[i] = data[i - valid];
            }
            valid = end;
        }
    } else if (lane == 0) {
        for (uint32_t i = 0; i < nw; ++i) {
            idx[i] = part[i];
        }
    }
    wait_updates();
    return valid;
}
