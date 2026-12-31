// SPDX-License-Identifier: Apache-2.0
#pragma once
// Verify-only cache. Each worker owns 128 / Workers positions per user, striped
// by offset. Never publish a new base before all DRAM writes are acknowledged.
#include "api/dataflow/dataflow_api.h"
#include "stage_layout.h"
#include "rope_pairs.h"
#include "slot_control.h"

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t Workers = get_compile_time_arg_val(1);
constexpr uint32_t Limit = get_compile_time_arg_val(2);
constexpr uint32_t Width = get_compile_time_arg_val(3);
constexpr uint32_t Rows = 128 / Workers;
constexpr uint32_t Slots = T / 6;
// Stagger slots with the same starting position to spread refill work across workers.
// The permutation is its own inverse. Cache addressing stays [slot, offset].
inline uint32_t stripe(uint32_t worker, uint32_t slot) { return worker ^ (slot * (Workers / Slots)); }

constexpr auto ctrl_args = TensorAccessorArgs<6>();
constexpr auto dram = TensorAccessorArgs<ctrl_args.next_compile_time_args_offset()>();
constexpr auto l1_args = TensorAccessorArgs<dram.next_compile_time_args_offset()>();

inline auto out(uint32_t id, uint32_t page) { return TensorAccessor(l1_args, get_common_arg_val<uint32_t>(id), page); }

inline auto buf(uint32_t id, uint32_t page) { return TensorAccessor(dram, get_common_arg_val<uint32_t>(id), page); }

inline uint32_t fp32_bits(uint32_t n) {
    if (!n)
        return 0;
    uint32_t shift = __builtin_clz(n) - 8;
    return ((150u - shift) << 23) | ((n << shift) & 0x7fffff);
}

}  // namespace

template <uint32_t Scratch = 0, uint32_t Frequency = 1, uint32_t Plan = 2, uint32_t Pairs = 3>
inline void rope() {
    const uint32_t rank = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    const auto ctrl = TensorAccessor(ctrl_args, get_common_arg_val<uint32_t>(0), Width);
    const uint32_t mem = get_write_ptr(Scratch);
    // Align the bases to 64 B and follow with two 128 B control pages.
    // Scratch has the same offset on every member of a multicast row.
    const uint32_t control = mem + 1728;
    auto* base = reinterpret_cast<volatile tt_l1_ptr int32_t*>(control);
    auto* input = reinterpret_cast<volatile tt_l1_ptr int32_t*>(mem + 128);

    constexpr uint32_t stride = 128;
    const uint32_t scratch = mem + 4096;
    constexpr uint32_t MaxJobs = 2 * T + Slots;

    const bool broadcast = get_arg_val<uint32_t>(2);
    const uint32_t signal = get_semaphore(6);
    auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(signal);
    if (!broadcast || rank % 8 == 7) {
        noc_async_read(buf(1, Slots * 4).get_noc_addr(0), control, Slots * 4);
        noc_async_read(ctrl.get_noc_addr(1), mem + 1792, 128);
        noc_async_read(ctrl.get_noc_addr(2), mem + 1920, 128);
        noc_async_read_barrier();
        decode_slots<T, true, true>(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mem + 1792),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mem + 1920));
        if (broadcast) {
            const uint32_t x = get_arg_val<uint32_t>(3);
            const uint32_t y = get_arg_val<uint32_t>(4);
            noc_async_write_multicast(control, get_noc_multicast_addr(x, y, x + 6, y, control), 320, 7);
            noc_async_write_barrier();
            noc_semaphore_set(flag, 1);
            noc_semaphore_set_multicast(signal, get_noc_multicast_addr(x, y, x + 6, y, signal), 7);
            noc_async_write_barrier();
        }
    } else {
        noc_semaphore_wait(flag, 1);
    }
    auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mem + 1792);
    auto* positions = reinterpret_cast<volatile tt_l1_ptr int32_t*>(mem + 1920);
    // Rank 4 has no metadata scratch at 3840. The first 79 common args
    // hold the 15 buffers and the two sets of 32 frequencies.
    if (rank == 4) {
        publish_rows<T>(header, reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mem + 3840));
        noc_async_write(mem + 3840, out(79, T * 4).get_noc_addr(0), T * 4);
    }
    const uint32_t mask = header[2];
    const uint32_t live = header[3] <= rows ? header[3] : 0;
    constexpr uint32_t Chunks = Rows / 8;
    uint32_t dirty = 0, chunks = 0;
    cb_reserve_back(Plan, 1);
    auto* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(Plan));
    for (uint32_t u = 0; u < Slots; ++u) {
        if (!(mask & (1u << u)))
            continue;
        const uint32_t first = header[4 + u] >> 8;
        const uint32_t count = header[4 + u] & 255;
        if (!count || count > 6 || first + count > live)
            continue;
        int32_t lo = Limit, hi = -1;
        for (uint32_t k = 0; k < count; ++k) {
            const int32_t p = positions[8 + first + k];
            if (p < 0 || p >= static_cast<int32_t>(Limit))
                continue;
            const int32_t prev = p > 0 ? p - 1 : 0;
            lo = prev < lo ? prev : lo;
            hi = p > hi ? p : hi;
        }
        const bool refresh = hi >= 0 && (base[u] < 0 || lo < base[u] || hi >= base[u] + 128);
        if (refresh) {
            dirty |= 1u << u;
            base[u] = lo > static_cast<int32_t>(Limit - 128) ? Limit - 128 : lo;
            for (uint32_t i = 0; i < Chunks; ++i) {
                plan[1 + chunks++] = fp32_bits(base[u] + stripe(rank, u) + i * 8 * Workers);
            }
        }
    }
    plan[0] = chunks;
    cb_push_back(Plan, 1);
    if (dirty) {
        // Only two 32-lane vectors, interleaved as even/odd SFPU lanes.
        cb_reserve_back(Frequency, 1);
        auto* freq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(Frequency));
        for (uint32_t i = 0; i < 32; ++i) {
            freq[2 * i] = get_common_arg_val<uint32_t>(15 + i);
            freq[2 * i + 1] = get_common_arg_val<uint32_t>(47 + i);
        }
        cb_push_back(Frequency, 1);
    }
    for (uint32_t t = rank; t < rows; t += Workers) {
        input[t * 16] = t < live ? header[8 + t] : 0;
    }
    for (uint32_t t = rank; t < rows; t += Workers) {
        noc_async_write(mem + 128 + t * 64, out(14, 4).get_noc_addr(t), 4);
    }
    if (rank < 2) {
        const uint32_t meta = 8 + rank * 3;
        auto* entries = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mem + 2048);
        auto* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mem + 2176);
        uint32_t largest = 512;
        for (uint32_t t = 0; t < rows; ++t) {
            const int32_t p = t < live ? positions[8 + t] : -1;
            entries[t] = static_cast<uint32_t>(p >> rank);
            const uint32_t n = p < 0 ? 0 : (static_cast<uint32_t>(p) + 1) >> rank;
            largest = n > largest ? n : largest;
            valid[16 + 16 * t] = fp32_bits(n);
            noc_async_write(mem + 2240 + 64 * t, out(meta + 2, 4096).get_noc_addr(t), 4);
        }
        valid[0] = largest;
        noc_async_write(mem + 2048, out(meta, rows * 4).get_noc_addr(0), rows * 4);
        noc_async_write(mem + 2176, out(meta + 1, 4).get_noc_addr(0), 4);
    }
    uint32_t jobs = 0, ready = 0;
    struct Job {
        uint32_t src;
        uint32_t kind;
        uint32_t row;
        uint32_t physical;
    };
    Job pending[MaxJobs];
    // One writer publishes a packed-row selector, independent of which
    // worker read or regenerated each pair vector.
    auto* indices = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mem + 2048);
    if (rank == 2) {
        for (uint32_t t = 0; t < T; ++t) indices[t] = 0xffffffffu;
    }
    for (uint32_t u = 0; u < Slots; ++u) {
        if (!(mask & (1u << u)))
            continue;
        const uint32_t first = header[4 + u] >> 8;
        const uint32_t count = header[4 + u] & 255;
        if (!count || count > 6 || first + count > live)
            continue;
        const bool refresh = dirty & (1u << u);
        uint32_t tile = 0;
        if (refresh) {
            // Each packed page holds eight pairs of window/compressed rows.
            tile = get_read_ptr(Pairs) + ready * 2048;
            ready += Chunks;
            cb_wait_front(Pairs, ready);
            {
                L0_ZONE("V0_R_STORE");
                for (uint32_t j = 0; j < Rows; ++j) {
                    const uint32_t r = j * Workers + stripe(rank, u);
                    for (uint32_t a = 0; a < 2; ++a) {
                        noc_async_write(
                            tile + (2 * j + a) * stride, buf(2 + a, stride).get_noc_addr(u * 128 + r), stride);
                    }
                }
            }
        }
        if (rank == 2) {
            indices[first] = T + u;
            for (uint32_t t = first + 1; t < first + count; ++t) {
                const int32_t p = positions[8 + t];
                if (p == 0) {
                    indices[t] = t;
                } else if (p > 0 && positions[8 + t - 1] == p - 1) {
                    indices[t] = t - 1;
                } else if (p > base[u] && p < base[u] + 128) {
                    indices[t] = rope_pairs::cache_row<T>(u, p - 1 - base[u]);
                }
            }
        }
        for (uint32_t kind = 0; kind < 3; ++kind) {
            // Current window, current compressed, and just the predecessor
            // of the first packed token of this physical slot.
            const uint32_t shift = kind == 0 ? 0 : Workers / 2 + (kind == 2 ? count - 1 : 0);
            const uint32_t off = (rank - first - shift) % Workers;
            const uint32_t end = first + (kind == 2 ? 1 : count);
            for (uint32_t t = first + (refresh ? 0 : off); t < end; t += refresh ? 1 : Workers) {
                const int32_t p = positions[8 + t];
                const int32_t index = (kind == 2 && p > 0) ? p - 1 : p;
                const int32_t r = index - base[u];
                const bool valid = index >= 0 && index < static_cast<int32_t>(Limit);
                const bool cached = valid && r >= 0 && r < 128;
                if (refresh && stripe(static_cast<uint32_t>(r), u) % Workers != rank)
                    continue;
                const uint32_t a = kind != 0;
                uint32_t src = scratch + jobs * stride;
                if (!cached) {
                    auto* identity = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
                    for (uint32_t k = 0; k < 32; ++k) identity[k] = 0x00003f80u;
                } else if (refresh) {
                    src = tile + (2 * (r / Workers) + a) * stride;
                } else {
                    const auto table = buf(2 + a, stride);
                    noc_async_read(table.get_noc_addr(u * 128 + r), src, stride);
                }
                pending[jobs++] = {src, kind, kind == 2 ? u : t, 6 * u + t - first};
            }
        }
    }
    if (rank == 2) {
        noc_async_write(mem + 2048, out(7, T * 4).get_noc_addr(0), T * 4);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < jobs; ++i) {
        const auto job = pending[i];
        noc_async_write_one_packet(job.src, out(4 + job.kind, stride).get_noc_addr(job.row), stride);
        if (job.kind < 2) {
            // Both inverse rotations use physical rows. Keep disjoint sources
            // until the write barrier, including a simultaneous cache refill.
            const uint32_t addr = scratch + (MaxJobs + job.kind * T + job.physical) * stride;
            auto* rot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
            const auto* pairs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(job.src);
            for (uint32_t l = 0; l < 16; ++l) {
                const uint32_t a = pairs[2 * l], b = pairs[2 * l + 1];
                rot[l] = (a & 0xffffu) | (b << 16);
                rot[16 + l] = ((a >> 16) | (b & 0xffff0000u)) ^ 0x80008000u;
            }
            noc_async_write_one_packet(addr, out(80 + job.kind * 2, 64).get_noc_addr(job.physical), 64);
            noc_async_write_one_packet(addr + 64, out(81 + job.kind * 2, 64).get_noc_addr(job.physical), 64);
        }
    }
    noc_async_write_barrier();
    if (dirty) {
        const auto sem = get_semaphore(3);
        if (rank != 0) {
            noc_semaphore_inc(get_noc_addr(get_compile_time_arg_val(4), get_compile_time_arg_val(5), sem), 1);
        } else {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), Workers - 1);
            noc_async_write(control, buf(1, Slots * 4).get_noc_addr(0), Slots * 4);
            noc_async_write_barrier();
        }
    }
}
