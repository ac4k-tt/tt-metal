// SPDX-License-Identifier: Apache-2.0
// A stable pre-Gate/Up row assignment. Only metadata and input indices are
// produced here. Both expert projections use the same activation addressing.
#include "api/dataflow/dataflow_api.h"
#include "route.hpp"
namespace {
constexpr uint32_t rows = get_compile_time_arg_val(0), units = get_compile_time_arg_val(1);
constexpr uint32_t workers = get_compile_time_arg_val(2), per = get_compile_time_arg_val(3);
constexpr uint32_t target = get_compile_time_arg_val(4), capacity = get_compile_time_arg_val(5);
using ep32::experts;
constexpr uint32_t max_tiles = get_compile_time_arg_val(6);
constexpr uint32_t unit = get_compile_time_arg_val(7), bucket = 32 * unit;
static_assert(max_tiles >= unit * 6 + 12);
using Words = volatile tt_l1_ptr uint32_t*;
inline Words ptr(uint32_t a) { return reinterpret_cast<Words>(a); }
inline uint64_t peer(uint32_t q, uint32_t a) {
    const uint32_t xy = get_common_arg_val<uint32_t>(6 + q);
    return get_noc_addr(xy & 255, xy >> 8, a);
}
inline uint32_t token(uint32_t u, uint32_t i) { return i / unit * rows + u * unit + i % unit; }
inline uint32_t seq(uint32_t r) { return (r % 4) * 8 + r / 4; }
}  // namespace

void kernel_main() {
    constexpr auto sx = TensorAccessorArgs<8>();
    constexpr auto sr = TensorAccessorArgs<sx.next_compile_time_args_offset()>();
    constexpr auto se = TensorAccessorArgs<sr.next_compile_time_args_offset()>();
    constexpr auto si = TensorAccessorArgs<se.next_compile_time_args_offset()>();
    constexpr auto sp = TensorAccessorArgs<si.next_compile_time_args_offset()>();
    constexpr auto sb = TensorAccessorArgs<sp.next_compile_time_args_offset()>();
    const auto info = TensorAccessor(sx, get_common_arg_val<uint32_t>(0), 64u);
    const auto rank_id = TensorAccessor(sr, get_common_arg_val<uint32_t>(1), 64u);
    const auto end_tab = TensorAccessor(se, get_common_arg_val<uint32_t>(2), 64u);
    const auto index = TensorAccessor(si, get_common_arg_val<uint32_t>(3), 128u);
    const auto steps = TensorAccessor(sp, get_common_arg_val<uint32_t>(4), 128u);
    const auto back = TensorAccessor(sb, get_common_arg_val<uint32_t>(5), 2048u);
    const uint32_t w = get_arg_val<uint32_t>(0);
    const uint32_t base = get_write_ptr(0), table = base + 128;
    const uint32_t records = table + bucket * per * 64, hist = records + bucket * per * 64;
    const uint32_t plan = hist + 128 * units, ids = plan + 128 * units;
    const uint32_t u0 = w * per, u1 = (u0 + per < units) ? u0 + per : units;
    const uint32_t got = get_semaphore(0), ready = get_semaphore(1), done = get_semaphore(2);
    noc_async_read_page(0, rank_id, base);
    for (uint32_t i = 0; i < (capacity + workers - 1) / workers * 32; i++) {
        ptr(ids)[i] = 0;
    }
    for (uint32_t u = u0; u < u1; u++) {
        for (uint32_t i = 0; i < bucket; i++) {
            noc_async_read_page(token(u, i), info, table + ((u - u0) * bucket + i) * 64);
        }
        for (uint32_t e = 0; e < 32; e++) {
            ptr(hist + u * 128)[e] = 0;
        }
        noc_async_read_barrier();
    }
    noc_async_read_barrier();
    const uint32_t rank = *ptr(base);
    for (uint32_t u = u0; u < u1; u++) {
        auto* h = ptr(hist + u * 128);
        for (uint32_t i = 0; i < bucket; i++) {
            auto* a = ptr(table + ((u - u0) * bucket + i) * 64);
            uint32_t mask = 0;
            for (uint32_t j = 0; j < 6; j++) {
                uint32_t id = ep32::slot(a, j);
                uint32_t r = id / experts;
                if (id < 32 * experts) {
                    mask |= 1u << seq(r);
                }
                a[j] = r == rank ? id % experts : 255;
                if (r == rank) {
                    ++h[id % experts];
                }
            }
            a[14] = mask;
        }
    }
    if (w) {
        if (u0 < u1) {
            noc_async_write(hist + u0 * 128, peer(0, hist + u0 * 128), (u1 - u0) * 128);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(peer(0, got), 1);
        noc_semaphore_wait_min(ptr(ready), 1);
    } else {
        noc_semaphore_wait_min(ptr(got), workers - 1);
        uint32_t totals[experts] = {};
        uint32_t epochs = 0;
        for (uint32_t begin = 0; begin < units;) {
            uint32_t counts[experts] = {};
            uint32_t end = begin;
            while (end < units && end - begin < target) {
                auto* h = ptr(hist + 128 * end);
                uint32_t tiles = 0;
                for (uint32_t e = 0; e < experts; e++) {
                    tiles += (counts[e] + h[e] + 31) / 32;
                }
                if (tiles > max_tiles) {
                    break;
                }
                for (uint32_t e = 0; e < experts; e++) {
                    counts[e] += h[e];
                }
                end++;
            }
            auto* desc = ptr(plan + epochs * 128);
            desc[1] = begin * unit;
            desc[2] = (end - begin) * unit;
            uint32_t pos = 0;
            for (uint32_t e = 0; e < experts; e++) {
                desc[e + 17] = totals[e];
                uint32_t k = (counts[e] + 31) / 32;
                totals[e] += k;
                for (uint32_t u = begin; u < end; u++) {
                    auto* h = ptr(hist + u * 128);
                    uint32_t next = h[e];
                    h[e] = pos;
                    pos += next;
                    h[13 + e] = desc[e + 17] * 32 + h[e] - (e ? desc[3 + e] * 32 : 0);
                }
                pos = (pos + 31) & ~31u;
                desc[e + 4] = pos / 32;
            }
            desc[3] = pos / 32;
            desc[30] = 0;
            desc[31] = 0;
            begin = end;
            epochs++;
        }
        auto* ends = ptr(base + 64);
        uint32_t cursor = 0;
        for (uint32_t e = 0; e < experts; e++) {
            uint32_t count = totals[e];
            totals[e] = cursor;
            cursor += count;
            ends[e + 1] = cursor;
        }
        ends[0] = cursor;
        // Word 0 and up to 13 expert ends use the same 64-byte control page.
        for (uint32_t j = experts + 1; j < 15; ++j) {
            ends[j] = 0;
        }
        ends[15] = cursor > capacity;
        for (uint32_t u = 0; u < units; u++) {
            auto* h = ptr(hist + 128 * u);
            for (uint32_t e = 0; e < experts; e++) {
                h[e + 13] = h[e] | ((h[e + 13] + 32 * totals[e]) << 11);
            }
        }
        for (uint32_t g = 0; g < epochs; g++) {
            auto* desc = ptr(plan + 128 * g);
            desc[0] = epochs;
            for (uint32_t e = 0; e < experts; e++) {
                desc[e + 17] += totals[e];
            }
            noc_async_write_page(g, steps, plan + 128 * g);
        }
        noc_async_write_page(0, end_tab, base + 64);
        for (uint32_t i = 1; i < workers; i++) {
            uint32_t k = i * per, n = k + per < units ? per : units - k;
            if (k < units) {
                noc_async_write(hist + k * 128, peer(i, hist + k * 128), n * 128);
            }
        }
        noc_async_write_barrier();
        for (uint32_t i = 1; i < workers; i++) {
            noc_semaphore_inc(peer(i, ready), 1);
        }
    }
    for (uint32_t u = u0; u < u1; u++) {
        auto* h = ptr(hist + 128 * u);
        for (uint32_t i = 0; i < bucket; i++) {
            uint32_t src = token(u, i), n = 0, ord = 0, off = ((u - u0) * bucket + i) * 64;
            auto* a = ptr(table + off);
            auto* b = ptr(records + off);
            for (uint32_t j = 1; j < 13; j++) {
                b[j] = 0;
            }
            for (uint32_t j = 0; j < 6; j++) {
                uint32_t e = a[j];
                if (e >= experts) {
                    continue;
                }
                uint32_t entry = h[13 + e], idx = entry >> 11;
                h[13 + e] = entry + 2049;
                uint32_t receiver = idx / 32 % workers, loc = (idx / 32 / workers) * 32 + idx % 32;
                if (idx < capacity * 32) {
                    if (receiver == w) {
                        ptr(ids)[loc] = src;
                    } else {
                        noc_inline_dw_write(peer(receiver, ids + loc * 4), src);
                    }
                }
                b[1 + n] = entry;
                b[7 + n] = a[6 + j];
                ord |= seq(rank) << (n * 5);
                n++;
            }
            b[0] = n;
            b[13] = ord;
            b[14] = a[14];
            b[15] = a[14] & (1u << seq(rank));
            if (i % unit == unit - 1) {
                const uint32_t base_id = src - (unit - 1);
                noc_async_write<unit * 64>(
                    records + off - (unit - 1) * 64, back.get_noc_addr(base_id / 32, (base_id % 32) * 64), unit * 64);
            }
        }
        noc_async_write_barrier();
    }
    noc_async_write_barrier();
    noc_semaphore_inc(peer(0, done), 1);
    if (w == 0) {
        noc_semaphore_wait_min(ptr(done), workers);
        for (uint32_t j = 1; j < workers; j++) {
            noc_semaphore_inc(peer(j, done), 1);
        }
    } else {
        noc_semaphore_wait_min(ptr(done), 1);
    }
    for (uint32_t j = w; j < capacity; j += workers) {
        noc_async_write_page(j, index, ids + (j / workers) * 128);
    }
    noc_async_full_barrier();
}
