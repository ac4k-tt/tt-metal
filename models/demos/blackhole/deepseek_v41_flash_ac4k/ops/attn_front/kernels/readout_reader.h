// SPDX-License-Identifier: Apache-2.0
#include "residual.h"
#include "diagonal.h"
#include "readout_fanout.h"
#include "multicast.h"
#include "chunk.h"
#include "valid.h"
#include "api/debug/kernel_profiler.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

constexpr uint32_t row(uint32_t t) { return (t / 16) * 512 + (t % 16) * 16; }

// For a fixed mesh, the two relay coordinates are shared by all 32 readers.
inline uint32_t relay_x(uint32_t side) { return get_arg_val<uint32_t>(2 + 2 * side); }
inline uint32_t relay_y(uint32_t side) { return get_arg_val<uint32_t>(3 + 2 * side); }

inline void readout_reader(uint32_t k) {
    constexpr uint32_t T = get_compile_time_arg_val(AF_C_CT + 0);
    constexpr bool tap = get_compile_time_arg_val(AF_C_CT + 4);
    constexpr auto ga = TensorAccessorArgs<AF_C_CT + 5>();
    const auto gamma = TensorAccessor(ga, get_common_arg_val<uint32_t>(AF_C_ARGS + 0), 4096);
    Noc noc;
    auto save_tap = [&]() {
        if (tap) {
            // The local variant binds CB19 directly to the output shard.
            // Retain the wait so AF_TAP still denotes five committed tiles.
            cb_wait_front(19, 5);
            constexpr auto ta = TensorAccessorArgs<ga.next_compile_time_args_offset()>();
            const auto out = TensorAccessor(ta, get_common_arg_val<uint32_t>(AF_C_ARGS + 1), 4096);
            for (uint32_t i = 0; i < 5; ++i) {
                noc_async_write_one_packet(
                    get_read_ptr(19) + i * 4096, out.get_noc_addr((AF_LOCAL ? k * 5 + i : k + 32 * i)), 4096);
            }
            noc_async_write_barrier();
            {
                DeviceZoneScopedN("AF_TAP");
            }
        }
    };
#if AF_DIRECT_READY
    static_assert(AF_DIRECT_READY == 5 || AF_DIRECT_READY == 10);
    static_assert(AF_DIRECT_READY <= AF_DIRECT_TAIL && AF_DIRECT_READY < AF_TAIL_H && AF_DIRECT_READY < AF_LEFT_H);
    static_assert(AF_PUBLISH_H == 5 && AF_SKIP_IDLE && AF_GATHER_BITMAP && AF_MULTICAST_GATHER);
#endif
    [[maybe_unused]] constexpr bool cache_rectangle = false;
    experimental::CB gates(0), ones(2), partials(13);
    if constexpr (!AF_SPLIT_GATES) {
        gates.reserve_back(4);
    }
    if constexpr (!AF_FIXED_SETUP) {
        noc.async_write_zeros(gates, (AF_SPLIT_GATES ? 2 : 4) * 4096);
    }
    auto* status = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(9));
    auto fill_gates = [&]() {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
        if constexpr (!AF_LOCAL) {
            noc.write_zeros_l1_barrier();
            noc_semaphore_wait_min(status, 1);
        }
        auto* diag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gates.get_write_ptr());
        auto* values = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(28));
        scatter_diagonal<T, 0, AF_SPLIT_GATES ? 2 : 4, AF_FIXED_SETUP>(diag, values, *status - 1);
    };
    constexpr bool overlap_gates = false;
    // Only a local shard is safe to split between the two RISCs here.
    // Interleaved X is read on NoC1 in bounded batches by the writer.
    if constexpr (AF_LOCAL) {
        constexpr auto ta = TensorAccessorArgs<ga.next_compile_time_args_offset()>();
        constexpr auto ha = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
        constexpr auto xa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
        const auto x = TensorAccessor(xa, get_common_arg_val<uint32_t>(AF_C_ARGS + 3), 4096);
        uint32_t z;
        if constexpr (AF_FIXED_SETUP) {
            z = get_read_ptr(15);
        } else {
            experimental::CB zeros(12);
            zeros.reserve_back(1);
            noc.async_write_zeros(zeros, 4096);
            z = zeros.get_write_ptr();
        }
        noc_semaphore_wait_min(status, 1);
        const uint32_t live = *status - 1;
        if constexpr (!AF_FIXED_SETUP) {
            noc.write_zeros_l1_barrier();
        }
        if constexpr (AF_DEDICATED_WA) {
            // Keep both local halves on this RISC. Limit outstanding
            // requests to two groups and drain before reusing their IDs.
            cb_reserve_back(20, 20);
            read_residual<T, false, 0, 2>(x, k, get_write_ptr(20), z, live, 0);
            noc_async_write_barrier();
        }
        const uint32_t base = get_write_ptr(20) + x_reader_first_tile * 4096;
        if constexpr (overlap_gates) {
            read_residual<T, false, x_reader_first_tile, x_reader_groups, AF_PREFETCH_X>(
                x, k, base, z, live, 0, fill_gates);
        } else {
            read_residual<T, false, x_reader_first_tile, x_reader_groups, AF_PREFETCH_X>(x, k, base, z, live, 0);
        }
    }
    ones.reserve_back(1);
    partials.reserve_back(1);
    if constexpr (!overlap_gates) {
        fill_gates();
    }
    const uint32_t active = *status - 1;
    // Only publish after the gate scatter and both tagged X waits.
    if constexpr (AF_SPLIT_GATES) {
        // The writer alone publishes CB0 after the same acknowledgement
        // that protects the second half of CB20. Both buffers are single-use.
    } else {
        gates.push_back(4);
        DeviceZoneScopedN("AF_GATES");
    }
    // Finish the local zero writes before handing off either buffer.
    if constexpr (AF_LOCAL) {
        noc_async_write_barrier();
        if constexpr (AF_DEDICATED_WA) {
            cb_push_back(20, 20);
            DeviceZoneScopedN("AF_X");
        } else {
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(10)), 1);
        }
    }
    if constexpr (!AF_FIXED_SETUP) {
        auto* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ones.get_write_ptr());
#pragma GCC unroll 16
        for (uint32_t i = 0; i < 1024; ++i) {
            o[i] = 0x3f800000;
        }
    }
    ones.push_back(1);
    // Gamma is first consumed after the RMS exchange. Start the readout
    // immediately, then fetch gamma while Tensix produces the local sum.
    cb_reserve_back(7, 5);
    for (uint32_t i = 0; i < 5; ++i) {
        const uint64_t src = gamma.get_noc_addr(k + 32 * i);
        const uint32_t dst = get_write_ptr(7) + i * 4096;
        noc_async_read_one_packet(src, dst, 64);
        noc_async_read_one_packet(src + 1024, dst + 1024, 64);
    }
    noc_async_read_barrier();
    cb_push_back(7, 5);
    cb_wait_front(5, 1);
    {
        DeviceZoneScopedN("AF_LOCAL_SS");
    }
    auto* pp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(5));
    const uint32_t src = partials.get_write_ptr() + row(k) * 4;
    auto* slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
#pragma GCC unroll 32
    for (uint32_t t = 0; t < 32; ++t) {
        slots[(t / 16) * 256 + (t % 16)] = t < T ? pp[row(t)] : 0;
    }
    const uint32_t x = relay_x(0), y = relay_y(0);
    const uint32_t flag = get_semaphore(2);
    auto send = [&](uint32_t dx, uint32_t dy) {
        noc_async_write_one_packet(src, get_noc_addr(dx, dy, src), 64);
        if constexpr (T > 16) {
            noc_async_write_one_packet(src + 1024, get_noc_addr(dx, dy, src + 1024), 64);
        }
    };
    auto signal = [&](uint32_t dx, uint32_t dy) { noc_semaphore_inc(get_noc_addr(dx, dy, flag), 1); };
    auto* arrivals = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag);
    send(x, y);
    noc_async_write_barrier();
    signal(x, y);
    noc_semaphore_wait(arrivals, 32);
    partials.push_back(1);
    {
        DeviceZoneScopedN("AF_RMS_EXCHANGE");
    }
    noc_async_atomic_barrier();
    {
        constexpr auto tmp = TensorAccessorArgs<ga.next_compile_time_args_offset()>();
        constexpr auto ha = TensorAccessorArgs<tmp.next_compile_time_args_offset()>();
        const auto h = TensorAccessor(ha, get_common_arg_val<uint32_t>(AF_C_ARGS + 2), 2048);
        static_assert(!AF_DEFER_H || AF_STREAM_FIRST);
        const uint32_t wait = norm_wait(k, AF_DEFER_H);
        cb_wait_front(10, wait);
        {
            DeviceZoneScopedN("AF_NORM");
        }
        const uint32_t src = get_read_ptr(10);
        constexpr uint32_t bytes = T == 12 ? 1024 : 2048;
        const uint32_t dest = get_write_ptr(22) + k * bytes;
        auto acknowledge = [&](uint32_t j, uint32_t xh, uint32_t yh, [[maybe_unused]] uint32_t side) {
#if AF_GATHER_BITMAP
            const GatherBit bit = gather_bit(j * 32 + k, h_suffix(side == 0, AF_LEFT_H, AF_TAIL_H));
            noc_semaphore_inc(get_noc_addr(xh, yh, get_semaphore(bit.id)), bit.increment);
#else
            noc_semaphore_inc(get_noc_addr(xh, yh, get_semaphore(gather_id(j, k))), 1);
#endif
        };
        [[maybe_unused]] auto direct = [&](uint32_t j) { return direct_projection_tile(j * 32 + k, AF_DIRECT_TAIL); };
        auto gather = [&](uint32_t j,
                          [[maybe_unused]] uint32_t xh,
                          [[maybe_unused]] uint32_t yh,
                          [[maybe_unused]] uint32_t side) {
            const uint32_t local = src + j * 2048;
            const uint32_t remote = grouped_h && bytes == 2048 ? get_write_ptr(22) + relay_offset(k + j * 32, bytes)
                                                               : dest + j * 32 * bytes;
            auto piece = [&](uint32_t addr, uint32_t target, uint32_t size) {
                noc_async_write_one_packet(addr, get_noc_addr(xh, yh, target), size);
            };
            piece(local, remote, bytes);
        };
        auto await_group = [&](uint32_t j) {
            if (j) {
                if (j >= wait) {
                    cb_wait_front(10, j + 1);
                }
                if (AF_DIRECT_H && j == 4) {
                    DeviceZoneScopedN("AF_H");
                }
            }
        };
        for (uint32_t j = 0; j < 5; ++j) {
            await_group(j);
            if constexpr (AF_FIRST_ACK) {
                static_assert(!AF_FIRST_ACK || AF_STREAM_FIRST);
                if (j == 0) {
                    for (uint32_t i = 0; i < 2; ++i) {
                        const uint32_t side = first_relay(AF_FIRST_ACK, k, i);
                        const uint32_t xh = relay_x(side), yh = relay_y(side);
                        gather(0, xh, yh, side);
                        noc_async_write_barrier();
                        acknowledge(0, xh, yh, side);
                    }
                    DeviceZoneScopedN("AF_FIRST_H");
                    continue;
                }
            }
            for (uint32_t i = 0; i < 2; ++i) {
                const uint32_t side = relay_order(k, i, AF_BALANCE_H);
                const uint32_t xh = relay_x(side), yh = relay_y(side);
                gather(j, xh, yh, side);
            }
            noc_async_write_barrier();
            if (j == 0) {
                DeviceZoneScopedN("AF_FIRST_H");
            }
            // The first ten K tiles may advance independently. A sender
            // signals exactly one counter per relay after its writes drain.
            for (uint32_t i = 0; i < 2; ++i) {
                const uint32_t side = relay_order(k, i, AF_BALANCE_H);
                const uint32_t xh = relay_x(side), yh = relay_y(side);
                acknowledge(j, xh, yh, side);
            }
        }
        if constexpr (AF_STORE_H && !AF_DIRECT_H) {
            for (uint32_t i = 0; i < 5; ++i) {
                noc_async_write_one_packet(src + i * 2048, h.get_noc_addr((AF_LOCAL ? k * 5 + i : k + 32 * i)), 2048);
            }
            noc_async_write_barrier();
        }
        if constexpr (AF_STORE_H && !AF_DIRECT_H) {
            DeviceZoneScopedN("AF_H");
        }
        noc_async_atomic_barrier();
    }
    save_tap();
}
