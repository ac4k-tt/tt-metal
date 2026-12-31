// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "front.h"
#ifdef L0_CTRL_CT
#include "consumer_controls.h"
#endif
namespace {
// NoC1 traverses multicast rectangles from bottom right to top left.
inline uint64_t rectangle(uint32_t lane, uint32_t x, uint32_t y, uint32_t addr) {
    return get_noc_multicast_addr(x + (lane ? 3 : 6), y + (lane ? 6 : 3), x, y, addr);
}

inline uint32_t link(uint32_t i) { return get_common_arg_val<uint32_t>(L0_N_ARGS + 2 + i); }

inline uint64_t relay(uint32_t lane, uint32_t addr) {
    return get_noc_addr(link(6 + 2 * lane), link(7 + 2 * lane), addr);
}

inline void start_qkv(uint32_t live, uint32_t lane) {
    const uint32_t addr = get_semaphore(3);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr), live + 1);
    const auto rect = rectangle(lane, link(2 + 2 * lane), link(3 + 2 * lane), addr);
    noc_semaphore_set_multicast(addr, rect, 28);
    noc_async_write_barrier();
}

void lookup(const volatile tt_l1_ptr uint32_t* header, uint32_t first, uint32_t live) {
    constexpr uint32_t rows = get_compile_time_arg_val(L0_N_CT);
    const uint32_t rank = first / 10;
    const uint32_t table = get_common_arg_val<uint32_t>(L0_N_ARGS + 1);
    experimental::CB input(8);
    input.reserve_back(10);
    const uint32_t dst = input.get_write_ptr();
    {
        L0_ZONE("V0_LOOKUP");
        // Within one invocation only. Keep a full token tag so collisions
        // are resolved by probing. At most 24 of the 32 buckets are used.
        uint32_t tags[32], copy[rows];
        uint32_t duplicates = 0;
#pragma GCC unroll 32
        for (uint32_t i = 0; i < 32; ++i) tags[i] = 0;
        // Stagger the first requests to spread simultaneous lookups
        // over the eight GDDR banks. Restore dense order at the destination.
        const uint32_t offset = rank * live / 16;
        for (uint32_t t = 0; t < live; ++t) {
            const uint32_t i = t + offset >= live ? t + offset - live : t + offset;
            const uint32_t token = header[8 + i];
            const uint32_t id = token < 129280 ? token : 0;
            uint32_t hash = (id ^ (id >> 5)) & 31;
            uint32_t hit = tags[hash];
            while (hit && (hit >> 8) != id + 1) {
                hash = (hash + 1) & 31;
                hit = tags[hash];
            }
            if ((hit >> 8) == id + 1) {
                copy[duplicates++] = ((hit & 255) << 8) | i;
                continue;
            }
            tags[hash] = ((id + 1) << 8) | i;
            const uint32_t address = table + (id / 8) * 10240 + first * 64;
            noc_async_read_one_packet(get_noc_addr_from_bank_id<true>(id % 8, address), dst + i * 640, 640);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < duplicates; ++j) {
            const uint32_t src = dst + (copy[j] >> 8) * 640;
            const uint32_t target = dst + (copy[j] & 255) * 640;
            noc_async_write_one_packet(src, get_noc_addr(target, noc_index), 640);
        }
        noc_async_write_barrier();
        // Padding here protects both projections, including the last 4-row
        // group sent to the post workers. Never multiply stale rows by zero.
        Noc noc;
        noc.async_write_zeros(input, (32 - live) * 640, {.offset_bytes = live * 640});
        noc.write_zeros_l1_barrier();
    }
    input.push_back(10);
}

void deliver_h(uint32_t first, uint32_t live) {
    const uint32_t bytes = live <= 16 ? 1024 : 2048;
    const uint32_t dst = get_read_ptr(6) + first * bytes;
    if (!first) {
        if (live) {
            cb_wait_front(9, 4);
            for (uint32_t i = 0; i < 2; ++i) {
                if (live <= 16) {
                    for (uint32_t j = 0; j < 2; ++j) {
                        noc_async_write_one_packet(get_read_ptr(9) + j * 2048, relay(i, dst + j * 1024), 1024);
                    }
                } else {
                    noc_async_write_one_packet(get_read_ptr(9), relay(i, dst), 4096);
                }
            }
            noc_async_write_barrier();
        }
        const uint32_t flag = get_semaphore(6);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag), live + 1);
        for (uint32_t i = 0; i < 2; ++i) noc_async_write_one_packet(flag, relay(i, flag), 4);
        noc_async_write_barrier();
    }
    if (live) {
        uint32_t k = first ? 0 : 2;
        while (k < 10) {
            const uint32_t stop = k < 4 ? 4 : (k < 8 ? 8 : 10);
            cb_wait_front(9, stop);
            for (uint32_t i = 0; i < 2; ++i) {
                const uint32_t target = i ^ 1;
                if (live <= 16) {
                    for (uint32_t j = k; j < stop; ++j) {
                        noc_async_write_one_packet(get_read_ptr(9) + j * 2048, relay(target, dst + j * 1024), 1024);
                    }
                } else {
                    noc_async_write(get_read_ptr(9) + k * 2048, relay(target, dst + k * 2048), (stop - k) * 2048);
                }
            }
            k = stop;
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < 2; ++i) {
            noc_semaphore_inc(relay(i, get_semaphore(0)), 1u << (first / 10));
        }
    }
    noc_async_atomic_barrier();
}

void write_norm() {
    constexpr auto args = TensorAccessorArgs<L0_N_CT + 1>();
    const auto residual = TensorAccessor(args, get_common_arg_val<uint32_t>(L0_N_ARGS), 10240);
    const uint32_t first = get_arg_val<uint32_t>(0);
    cb_wait_front(3, 1);
    auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(3));
    const uint32_t live = header[3];
    // One N worker announces the row count per Q rectangle, including empty groups.
    // The QKV stream can now overlap all activation and mHC work.
    if (first == 60)
        start_qkv(live, 0);
    if (first == 150)
        start_qkv(live, 1);
    lookup(header, first, live);
    // Deliver the leading K stripes first. The other eight N workers
    // use this time to write residuals, keeping that traffic off the tail.
    if (first < 80)
        deliver_h(first, live);
    const uint32_t raw = get_read_ptr(8);
    constexpr uint32_t rows = get_compile_time_arg_val(L0_N_CT);
    uint32_t compact = 0;
    for (uint32_t slot = 0; slot < rows / 6; ++slot) {
        if (!(header[2] & (1u << slot)))
            continue;
        const uint32_t count = header[4 + slot] & 255;
        for (uint32_t j = 0; j < count; ++j) {
            noc_async_write_one_packet(raw + compact++ * 640, residual.get_noc_addr(6 * slot + j) + first * 64, 640);
        }
    }
    noc_async_write_barrier();
    if (first >= 80)
        deliver_h(first, live);
}

void multicast_h() {
    const uint32_t lane = get_arg_val<uint32_t>(0);
    const uint32_t x = get_arg_val<uint32_t>(1), y = get_arg_val<uint32_t>(2);
    auto* first = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    noc_semaphore_wait_min(first, 1);
    if (*first == 1)
        return;
    const uint32_t bytes = *first <= 17 ? 1024 : 2048;
    const uint32_t addr = get_semaphore(1);
    auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    constexpr uint32_t block = 40;
    uint32_t base = 0;
    while (base < 160) {
        // Two tiles start MM. Fill the first stripe, then amortize the
        // multicast over 40 tiles. Publish the final three stripes separately.
        const uint32_t count = !base ? 2 : base == 2 ? 8 : base >= 130 ? 10 : block;
        cb_wait_front(qc::ready, base + count);
        const uint32_t src = get_read_ptr(qc::ready) + base * bytes;
        noc_async_write_multicast(src, rectangle(lane, x, y, src), count * bytes, 28);
        base += count;
        // A single producer per rectangle sends data then its watermark
        // over the same ordered multicast VC.
        noc_semaphore_set(flag, base);
        noc_semaphore_set_multicast(addr, rectangle(lane, x, y, addr), 28);
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}

void write_qkv() {
    cb_wait_front(3, 1);
    const uint32_t live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(3));
    Noc noc;
    experimental::CB result(9);
    // PACK writes just the first two faces in the half-height case.
    if (live && live <= 16) {
        noc.async_write_zeros(result, 1024, {.offset_bytes = 1024});
        noc.write_zeros_l1_barrier();
    }
    if (!live) {
        result.reserve_back(1);
        noc.async_write_zeros(result, 2048);
        noc.write_zeros_l1_barrier();
        result.push_back(1);
    } else {
        cb_reserve_back(qc::ready, qc::tiles);
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        noc_semaphore_wait_min(ready, 2);
        cb_push_back(qc::ready, 2);
        for (uint32_t i = 10; i <= 160; i += 10) {
            noc_semaphore_wait_min(ready, i);
            cb_push_back(qc::ready, i == 10 ? 8 : 10);
        }
    }
#ifdef L0_OBSERVE_OUTPUT
    result.wait_front(1);
    {
        L0_ZONE("L0_QKV_DONE");
    }
#endif
}
}  // namespace

void kernel_main() {
    const auto role = static_cast<Role>(get_arg_val<uint32_t>(9));
    switch (role) {
        case Role::Qkv: return write_qkv();
        case Role::Norm: return write_norm();
        case Role::Relay: return multicast_h();
#ifdef L0_CTRL_CT
        case Role::Idle:
            if (get_arg_val<uint32_t>(0)) publish_controls<L0_CTRL_CT, L0_CTRL_ARGS>();
            return;
#endif
        default: return;
    }
}
