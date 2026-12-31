// SPDX-License-Identifier: Apache-2.0
// Parallel stable partition of the route records. Source and top-k order
// determine each row. Only the small array of chunk histograms is scanned
// sequentially. The gathered row indices never spill as partial pages.
#include "api/dataflow/dataflow_api.h"
#include "../ep32_down_return/kernels/route.hpp"

#ifdef TEMPORARY_EXPERTS
constexpr uint32_t extra = TEMPORARY_EXPERTS;
#else
constexpr uint32_t extra = 0;
#endif
constexpr uint32_t local = ep32::experts;
static_assert(extra == 0 || local == 12);
constexpr uint32_t experts = local + extra;
constexpr uint32_t line = extra ? 128 : 64;
static_assert(experts < line / 4);
inline uint32_t ordinal(uint32_t rank) { return (rank % 4) * 8 + rank / 4; }
using Words = volatile tt_l1_ptr uint32_t*;
inline Words ptr(uint32_t addr) { return reinterpret_cast<Words>(addr); }
inline uint64_t worker(uint32_t lane, uint32_t dst) {
    const uint32_t xy = get_common_arg_val<uint32_t>((extra ? 6 : 5) + lane);
    return get_noc_addr(xy & 255, xy >> 8, dst);
}

void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    static_assert(rows % workers == 0);
    constexpr uint32_t chunk = rows / workers;
    constexpr auto m = TensorAccessorArgs<2>();
    constexpr auto p = TensorAccessorArgs<m.next_compile_time_args_offset()>();
    constexpr auto ns = TensorAccessorArgs<p.next_compile_time_args_offset()>();
    constexpr auto ts = TensorAccessorArgs<ns.next_compile_time_args_offset()>();
    constexpr auto rs = TensorAccessorArgs<ts.next_compile_time_args_offset()>();
    const auto meta = TensorAccessor(m, get_common_arg_val<uint32_t>(0), 64u);
    const auto ranks = TensorAccessor(p, get_common_arg_val<uint32_t>(1), 64u);
    const auto totals = TensorAccessor(ns, get_common_arg_val<uint32_t>(2), line);
    const auto ids = TensorAccessor(ts, get_common_arg_val<uint32_t>(3), 128u);
    const auto output = TensorAccessor(rs, get_common_arg_val<uint32_t>(4), 64u);
    const uint32_t lane = get_arg_val<uint32_t>(0);
    const uint32_t base = get_write_ptr(0), lut = base + 256;
    const uint32_t data = extra ? lut + 384 * 4 : base + 128;
    const uint32_t mapped = data + chunk * 64;
    const uint32_t counts = mapped + chunk * 64;
    const uint32_t slots = counts + workers * line;
    const uint32_t sent = get_semaphore(0), ordered = get_semaphore(1), done = get_semaphore(2);
    noc_async_read_page(0, ranks, base + line);
#ifdef TEMPORARY_EXPERTS
    constexpr auto hs = TensorAccessorArgs<rs.next_compile_time_args_offset()>();
    const auto hot = TensorAccessor(hs, get_common_arg_val<uint32_t>(5), 64u);
    noc_async_read_page(0, hot, base + 192);
    for (uint32_t i = 0; i < 384; i++) {
        ptr(lut)[i] = 0;
    }
#endif
    for (uint32_t j = 0; j < chunk; ++j) {
        noc_async_read_page(lane * chunk + j, meta, data + j * 64);
    }
    for (uint32_t e = 0; e < line / 4; ++e) {
        ptr(counts)[e] = 0;
    }
    noc_async_read_barrier();
    const uint32_t rank = ptr(base + line)[0];
    for (uint32_t i = 0; i < extra; i++) {
        ptr(lut)[ptr(base + 192)[i]] = local + i;
    }
    for (uint32_t j = 0; j < chunk; j++) {
        auto* row = ptr(data + j * 64);
        auto* out = ptr(mapped + j * 64);
        // All choices of an owner contributing to one row move together.
        // Otherwise the nested FP32 accumulation would change order.
        const uint32_t origin = (lane * chunk + j) / (rows / 32);
        uint32_t active = 0, cold = 0;
        if constexpr (extra > 0) {
            for (uint32_t t = 0; t < 6; t++) {
                const uint32_t expert = row[t] & 65535;
                if (expert < 384) {
                    const uint32_t bit = 1u << ordinal(expert / local);
                    active |= bit;
                    if (!ptr(lut)[expert]) {
                        cold |= bit;
                    }
                }
            }
        }
        const uint32_t on_origin = active & (~cold | (1u << ordinal(origin)));
        for (uint32_t t = 0; t < 6; t++) {
            const uint32_t expert = ep32::slot(row, t);
            // Retain the exact coefficient before reusing word 6+t for the
            // assignment. Native BF16 is extended to FP32 by the slot decoder.
            row[t] = row[6 + t];
            uint32_t assignment = 255;
            if (expert < 32 * local) {
                const uint32_t home = expert / local;
                const uint32_t group = ordinal(home);
                if constexpr (local != 12) {
                    active |= 1u << group;
                }
                if (((on_origin & (1u << group)) ? origin : home) == rank) {
                    const uint32_t slot = home == rank ? expert % local : ptr(lut)[expert];
                    ++ptr(counts)[slot];
                    assignment = slot | (group << 8);
                }
            }
            row[6 + t] = assignment;
        }
        out[14] = active;
        out[15] = extra ? on_origin : active & (1u << ordinal(origin));
    }
    if (lane) {
        noc_async_write<line>(counts, worker(0, counts + lane * line), line);
        noc_async_write_barrier();
        noc_semaphore_inc(worker(0, sent), 1);
        noc_semaphore_wait_min(ptr(ordered), 1);
    } else {
        noc_semaphore_wait_min(ptr(sent), workers - 1);
        uint32_t cursor = 0;
        for (uint32_t e = 0; e < experts; ++e) {
            for (uint32_t i = 0; i < workers; ++i) {
                auto* field = ptr(counts + line * i) + e;
                const uint32_t size = *field;
                *field = cursor;
                cursor += size;
            }
            while (cursor % 32) {
                ptr(slots)[cursor++] = 0;
            }
            ptr(base)[e + 1] = cursor / 32;
        }
        ptr(base)[0] = cursor / 32;
        for (uint32_t i = experts + 1; i < line / 4; ++i) {
            ptr(base)[i] = 0;
        }
        noc_async_write_page(0, totals, base);
        for (uint32_t i = 1; i < workers; ++i) {
            noc_async_write<line>(counts + i * line, worker(i, counts), line);
        }
        noc_async_write_barrier();
        for (uint32_t i = 1; i < workers; ++i) {
            noc_semaphore_inc(worker(i, ordered), 1);
        }
    }
    for (uint32_t j = 0; j < chunk; ++j) {
        const uint32_t token = lane * chunk + j;
        auto* row = ptr(data + 64 * j);
        auto* result = ptr(mapped + 64 * j);
        uint32_t hits = 0, groups = 0;
        for (uint32_t k = 0; k < 6; ++k) {
            const uint32_t value = row[k];
            const uint32_t field = row[6 + k];
            const uint32_t e = field & 255;
            if (e >= experts) {
                continue;
            }
            const uint32_t idx = ptr(counts)[e]++;
            if (lane) {
                noc_inline_dw_write(worker(0, slots + 4 * idx), token);
            } else {
                ptr(slots)[idx] = token;
            }
            groups |= (field >> 8) << (5 * hits);
            result[1 + hits] = idx;
            result[7 + hits] = value;
            ++hits;
        }
        result[0] = hits;
        result[13] = groups;
        noc_async_write_page(token, output, mapped + 64 * j);
    }
    noc_async_write_barrier();
    if (lane) {
        noc_semaphore_inc(worker(0, done), 1);
    } else {
        noc_semaphore_wait_min(ptr(done), workers - 1);
        for (uint32_t i = 0; i < ptr(base)[0]; ++i) {
            noc_async_write_page(i, ids, slots + 128 * i);
        }
    }
    noc_async_full_barrier();
}
