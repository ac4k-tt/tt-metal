// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Adapted from mhc_cn2_reader. Each worker receives five column tiles
// per projection group and reduces its partial RMS sums with 31 peers.
#include "readout_exchange.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

#define RW(r) ((((r) >> 4) << 9) + (((r) & 15) << 4))

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_pre = get_compile_time_arg_val(3);   // scratch: T * 64 B
    constexpr uint32_t cb_p = get_compile_time_arg_val(4);     // partial sums (from compute)
    constexpr uint32_t cb_slot = get_compile_time_arg_val(5);  // one FP32 tile [rank, token]
    constexpr uint32_t T = get_compile_time_arg_val(7);
    constexpr bool split = get_compile_time_arg_val(8);
    constexpr uint32_t G = get_compile_time_arg_val(9);  // token groups of 8
    constexpr uint32_t GPC = get_compile_time_arg_val(10);
    constexpr uint32_t NC = get_compile_time_arg_val(11);
    constexpr uint32_t MX0 = get_compile_time_arg_val(12);
    constexpr uint32_t MY0 = get_compile_time_arg_val(13);
    constexpr uint32_t MW = get_compile_time_arg_val(14);  // rectangle width
    [[maybe_unused]] constexpr uint32_t SEM2 =
        get_compile_time_arg_val(15);  // arrivals of forwarded x quads (one per (column tile, token quad))
    constexpr uint32_t QN = get_compile_time_arg_val(16);  // forwarded groups of four tokens
    constexpr uint32_t width = get_compile_time_arg_val(17);
    constexpr auto p_args = TensorAccessorArgs<18>();
    constexpr auto w_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t TILE = 4096;
    static_assert(NC == 32 && MW == (split ? 8 : 4) && (T == 12 || T == 24));

    const uint32_t k = get_arg_val<uint32_t>(0);
    const uint32_t j0 = k * GPC;
    const uint32_t p_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(1);

    Noc noc;
    const auto p_acc = TensorAccessor(p_args, p_addr, TILE);
    const auto w_acc = TensorAccessor(w_args, w_addr, split ? 768 : TILE);
    experimental::CB cba(cb_a), cbx(cb_x), cbw(cb_w), cbpre(cb_pre), cbp(cb_p), cbslot(cb_slot);

    DeviceZoneScopedN("CR_ALL");
    cbslot.reserve_back(1);
    const uint32_t slot_base = cbslot.get_write_ptr();
    volatile tt_l1_ptr uint32_t* slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_base);
    cbpre.reserve_back(1);
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(2), width);
    const bool leader = !split || k == 0;
    if constexpr (split) {
        cb_reserve_back(18, 1);
    }
    const uint32_t ctrl_base = split ? get_write_ptr(18) : cbpre.get_write_ptr();
    auto* cache = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_base);
    uint32_t valid = 0;
    if (leader) {
        valid = read_valid_rows<width, T>(ctrl, cbpre.get_write_ptr());
    }
    // Valid rows selected.
    bool short_slots = split && four_rows(valid);
    if constexpr (!split) {
        cbw.reserve_back(GPC);
    }
    cba.reserve_back(G);
    cbx.reserve_back(GPC * G);
#ifdef FFN_FULL_ROWS
    constexpr auto xa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto streams = TensorAccessor(xa, get_common_arg_val<uint32_t>(3), TILE);
    for (uint32_t g = 0; g < G; ++g) {
        for (uint32_t j = 0; j < GPC; ++j) {
            const uint32_t dst = cbx.get_write_ptr() + (j * G + g) * TILE;
            // B8's final quad uses only the first two faces.
            noc_async_read_one_packet(streams.get_noc_addr(160 * g + j0 + j), dst, g * 8 + 4 == T ? 2048 : TILE);
        }
    }
#endif
    if (leader) {
        const uint32_t scratch = cbpre.get_write_ptr();
#pragma GCC unroll 8
        for (uint32_t bank = 0; bank < 8; ++bank) {
            const auto page = p_acc.get_noc_addr(bank);
            noc_async_read_one_packet_set_state(page, 64);
#pragma GCC unroll 3
            for (uint32_t t = bank; t < T; t += 8) {
                if (valid & (1u << t)) {
                    noc_async_read_one_packet_with_state(
                        static_cast<uint32_t>(page) + (t / 8) * TILE, scratch + t * 64);
                }
            }
        }
    }
    if constexpr (!split) {
        for (uint32_t g = 0; g < GPC; ++g) {
            // Only the first row of each face is consumed by the row broadcast.
            for (uint32_t face = 0; face < 2; ++face) {
                noc.async_read(
                    w_acc,
                    cbw,
                    64,
                    {.page_id = j0 + g, .offset_bytes = face * 1024},
                    {.offset_bytes = g * TILE + face * 1024});
            }
        }
    }
    noc.async_write_zeros(cba, G * TILE, {.offset_bytes = 0});
    if constexpr (T <= 16) {
        // No sender writes the right two faces for the two-slot graph.
        // The left faces are live NoC destinations and must not be cleared.
        noc.async_write_zeros(cbslot, 1024, {.offset_bytes = 1024});
        noc.async_write_zeros(cbslot, 1024, {.offset_bytes = 3072});
    }
    // absent token quads (no valid token): zero their x faces (the forwarded quads are written by the projection cores)
    for (uint32_t gi = 0; gi < GPC; ++gi) {
        for (uint32_t qg = QN; qg < 2 * G; ++qg) {
            noc.async_write_zeros(cbx, 2048, {.offset_bytes = (gi * G + (qg >> 1)) * TILE + (qg & 1) * 2048});
        }
    }
    noc.write_zeros_l1_barrier();
    noc.async_read_barrier();
    if constexpr (split) {
        {
            DeviceZoneScopedN("CR_formed");
        }
        const uint32_t ready = get_semaphore(6);
        volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready);
        if (leader) {
            const uint32_t src = cbpre.get_write_ptr();
            each_readout_range(MX0, MY0, [&](uint32_t a, uint32_t b, uint32_t count) {
                noc_async_write_multicast(src, get_noc_multicast_addr(a, MY0, b, MY0 + 3, src), T * 64, count);
                noc_async_write_barrier();
            });
            noc_async_write_barrier();
            noc_semaphore_set(flag, 1 + valid);
            each_readout_range(MX0, MY0, [&](uint32_t a, uint32_t b, uint32_t count) {
                noc_semaphore_set_multicast(ready, get_noc_multicast_addr(a, MY0, b, MY0 + 3, ready), count);
                noc_async_write_barrier();
            });
            noc_async_write_barrier();
        } else {
            noc_semaphore_wait_min(flag, 1);
            valid = *flag - 1;
            short_slots = four_rows(valid);
        }
    }
    // Assemble pre_A only once, while the projection workers collect X_A.
    {
        auto* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbpre.get_write_ptr());
        volatile tt_l1_ptr uint32_t* A = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cba.get_write_ptr());
        auto store = [&](uint32_t t, uint32_t local) {
            volatile tt_l1_ptr uint32_t* At = A + (local >> 3) * (TILE / 4) + RW(t);
            const uint32_t c0 = 4 * (local & 7);
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t c = c0 + i;
                At[((c >> 4) << 8) + (c & 15)] = sc[t * 16 + i];
            }
        };
        if (short_slots) {
#pragma GCC unroll 4
            for (uint32_t u = 0; u < T / 6; ++u) {
                if (!(valid & (1u << (6 * u)))) {
                    continue;
                }
#pragma GCC unroll 4
                for (uint32_t j = 0; j < 4; ++j) {
                    store(6 * u + j, 4 * u + j);
                }
            }
        } else {
#pragma GCC unroll 24
            for (uint32_t t = 0; t < T; ++t) {
                if (valid & (1u << t)) {
                    store(t, t);
                }
            }
        }
    }
    if constexpr (split) {
        // Only the first G - short_slots tiles are live in the reader.
        cache[0] = G - short_slots;
        cb_push_back(18, 1);
        {
            DeviceZoneScopedN("CR_shared");
        }
    }
#ifndef FFN_FULL_ROWS
    {
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM2));
        noc_semaphore_wait(sem, GPC * (short_slots ? T / 6 : QN));
        noc_semaphore_set(sem, 0);
    }
#endif
    {
        DeviceZoneScopedN("CR_xdone");
    }
    cba.push_back(G);
    if constexpr (!split) {
        cbw.push_back(GPC);
    }
    cbx.push_back(GPC * G);

    // ---- exchange of the partial sums of squares ----
    cbp.wait_front(1);
    {
        DeviceZoneScopedN("CR_gotP");
    }
    volatile tt_l1_ptr uint32_t* pp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbp.get_read_ptr());
    // All readout workers share the same CB layout. Rank k is the only
    // writer of tile row k, including its padding, on every destination.
    const uint32_t row = RW(k);
#pragma GCC unroll 16
    for (uint32_t t = 0; t < 16; ++t) {
        slots[row + t] = t < T ? pp[RW(t)] : 0;
    }
    if constexpr (T > 16) {
#pragma GCC unroll 16
        for (uint32_t t = 16; t < 32; ++t) {
            slots[row + 256 + t - 16] = t < T ? pp[RW(t)] : 0;
        }
    }
    cbp.pop_front(1);
    const uint32_t src = slot_base + row * 4;
    if constexpr (split) {
        // The previous pre_A scratch in CB12 is dead. Publish the
        // immutable local row address to the other data movement core.
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbpre.get_write_ptr()) = src;
        cbpre.push_back(1);
    }
    if constexpr (split) {
        share_rows<T, false>(k, MX0, MY0, src);
        // Final stripes emitted.
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 3);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), 7);
    } else {
        send_partials<T, 1, NC, false>(k, MX0, MY0, src);
        noc_async_write_barrier();
        signal_partials<1, NC, false>(k, MX0, MY0, get_semaphore(2));
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), NC - 1);
    }
    // All stripes received.
    cbslot.push_back(1);
    {
        DeviceZoneScopedN("CR_exchdone");
    }
    noc_async_atomic_barrier();
}
