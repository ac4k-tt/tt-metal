// SPDX-License-Identifier: Apache-2.0
// Compact each expert over the entire invocation. Epoch metadata and
// L1 placement can vary without changing Gate/Up row order or padding.
//
// Descriptor words:
//   0..3: epoch count, first position, length, fresh 32-row tiles
//   4..16: cumulative fresh tile counts in visit order
//   17..29: first Gate/Up tile (16 or 15 bits), prior row (11 or 12 bits),
//           and carried row count (5 bits), one word per visited expert
//   30..31: number of carried rows and tiles occupied by the packed prefix
#include "api/dataflow/dataflow_api.h"
#include "route.hpp"
namespace {
constexpr uint32_t rows = get_compile_time_arg_val(0), units = get_compile_time_arg_val(1);
constexpr uint32_t workers = get_compile_time_arg_val(2), per = get_compile_time_arg_val(3);
constexpr uint32_t target = get_compile_time_arg_val(4), capacity = get_compile_time_arg_val(5);
using ep32::experts;
constexpr uint32_t max_tiles = get_compile_time_arg_val(6);
constexpr uint32_t unit = get_compile_time_arg_val(7), bucket = 32 * unit;
constexpr uint32_t span = get_compile_time_arg_val(8);
constexpr uint32_t movers = get_compile_time_arg_val(9), cores = workers / movers;
constexpr uint32_t packet = get_compile_time_arg_val(10);
// A 96-block window uses 12 row bits. Even if every choice lands
// on one chip, its 6 * 4096 + 12 matrix tiles fit in 15 bits.
static_assert((max_tiles <= 64 || max_tiles == 96) && rows <= 4096);
constexpr uint32_t row_bits = max_tiles > 64 ? 12 : 11;
constexpr uint32_t tile_bits = 27 - row_bits;
constexpr uint32_t prefix_shift = 12 + row_bits - 5;
// One extra pair of origin positions adds at most 2*32*6 hits.
// Even after 13 unaligned starts and 13 tails, a stripe fits 48 slots.
constexpr uint32_t soft_limit = 352;
static_assert(unit == 2 && (soft_limit + 384 + 2 * experts * 31) / 32 <= max_tiles);
using Words = volatile tt_l1_ptr uint32_t*;
inline Words ptr(uint32_t a) { return reinterpret_cast<Words>(a); }
inline uint64_t peer(uint32_t q, uint32_t a) {
    const uint32_t xy = get_common_arg_val<uint32_t>(6 + q % cores);
    return get_noc_addr(xy & 255, xy >> 8, a);
}
inline uint64_t remote_buf(uint32_t q, uint32_t a) {
    if constexpr (movers == 1) {
        return peer(q, a);
    }
    const uint32_t local = get_write_ptr(PLACEMENT_DM);
    const uint32_t other = q < cores ? get_write_ptr(0) : get_write_ptr(1);
    return peer(q, other + (a - local));
}
inline uint32_t token(uint32_t u, uint32_t i) { return i / unit * rows + u * unit + i % unit; }
inline uint32_t seq(uint32_t r) { return (r % 4) * 8 + r / 4; }
// At most six FP32 participants (two 10 KiB packets each) and one
// BF16 result (a single packet). Accumulate four candidate distances
// in parallel in the four bytes of a word. Each byte is at most 104.
constexpr uint32_t distance(uint32_t a, uint32_t b, uint32_t size) {
    const uint32_t d = (a + size - b) % size;
    return d < size - d ? d : size - d;
}
constexpr uint32_t four(uint32_t a, uint32_t b, uint32_t n) {
    return distance(a, b, n) | (distance(a, b + 1, n) << 8) | (distance(a, b + 2, n) << 16) |
           (distance(a, b + 3, n) << 24);
}
constexpr uint32_t dy[8] = {
    four(0, 0, 8),
    four(1, 0, 8),
    four(2, 0, 8),
    four(3, 0, 8),
    four(4, 0, 8),
    four(5, 0, 8),
    four(6, 0, 8),
    four(7, 0, 8)};
constexpr uint32_t dx[4] = {four(0, 0, 4), four(1, 0, 4), four(2, 0, 4), four(3, 0, 4)};
// Each mover owns at most 32 positions per origin. It sees identical
// headers on every rank. Assign the same number of output slots to each
// of the 32 receivers, without a host route table or a cross-chip exchange.
inline void place_collectors(uint32_t table, uint32_t u0, uint32_t u1, uint32_t rank) {
    if (u0 >= u1) {
        return;
    }
    const uint32_t length = (u1 - u0) * unit;
    uint32_t used[32] = {};
    uint32_t available = 0xffffffffu;
    for (uint32_t i = 0; i < length * 32; ++i) {
        auto* a = ptr(table + i * 64);
        const uint32_t origin = i / unit % 32;
        uint32_t y0 = dy[origin >> 2], y1 = dy[(origin >> 2) ^ 4], x = dx[origin & 3];
        uint32_t seen = 0, local_slots = 0;
        uint32_t peers[6];
#pragma GCC unroll 6
        for (uint32_t j = 0; j < 6; j++) {
            const uint32_t id = ep32::slot(a, j), r = id / experts;
            peers[j] = r < 32 ? r : origin;
            // Preserve every local ordinal, including multiple hits on
            // this rank. A zero nibble represents a non-local choice.
            if (r == rank) {
                local_slots |= (1 + id % experts) << (4 * j);
            }
            const auto bit = 1u << seq(peers[j]);
            if (r < 32 && !(seen & bit)) {
                seen |= bit;
                y0 += dy[r / 4] * 2;
                y1 += dy[(r / 4) ^ 4] * 2;
                x += dx[r & 3] * 2;
            }
        }
        // These two words serve both the prefix scan and inverse map.
        a[12] = local_slots;
        a[14] = seen;
        // A hop on the longer 8-row axis costs twice a column hop.
        y0 *= 2;
        y1 *= 2;
        auto cost = [&](uint32_t r) {
            const uint32_t yr = (r & 16) ? y1 : y0;
            // Charge one additional X-hop unit for each pair of occupied
            // slots. This discourages filling a preferred site too early.
            const uint32_t load = BALANCE_REDUCTION_SLOTS ? used[r] / 2 : 0;
            return ((yr >> ((r & 12) * 2)) & 255) + ((x >> ((r & 3) * 8)) & 255) + load;
        };
        uint32_t best = origin;
        uint32_t current = (available & (1u << origin)) ? cost(origin) : 0xffffu;
#pragma GCC unroll 6
        for (uint32_t j = 0; j < 6; j++) {
            const auto r = peers[j], score = cost(r);
            if (score < current && (available & (1u << r))) {
                best = r;
                current = score;
            }
        }
        if (current == 0xffffu) {
            // All preferred ranks are full. At least one slot remains
            // because each earlier token reserved exactly one.
            best = 0;
            while (!(available & (1u << best))) {
                ++best;
            }
        }
        const uint32_t index = used[best]++;
        if (index + 1 == length) {
            available ^= 1u << best;
        }
        const uint32_t out = (index / unit) * bucket + unit * best + index % unit;
        ptr(table + out * 64)[15] = i;
    }
}
inline uint32_t physical_offset(uint32_t table, uint32_t offset) {
    return NEARBY_RETURN ? ptr(table + offset)[15] * 64 : offset;
}

}  // namespace

void kernel_main() {
    constexpr auto sx = TensorAccessorArgs<11>();
    constexpr auto sr = TensorAccessorArgs<sx.next_compile_time_args_offset()>();
    constexpr auto se = TensorAccessorArgs<sr.next_compile_time_args_offset()>();
    constexpr auto si = TensorAccessorArgs<se.next_compile_time_args_offset()>();
    constexpr auto sp = TensorAccessorArgs<si.next_compile_time_args_offset()>();
    constexpr auto sb = TensorAccessorArgs<sp.next_compile_time_args_offset()>();
    const auto info = TensorAccessor(sx, get_common_arg_val<uint32_t>(0), packet);
    const auto rank_id = TensorAccessor(sr, get_common_arg_val<uint32_t>(1), 64u);
    const auto end_tab = TensorAccessor(se, get_common_arg_val<uint32_t>(2), 64u);
    const auto index = TensorAccessor(si, get_common_arg_val<uint32_t>(3), 128u);
    const auto steps = TensorAccessor(sp, get_common_arg_val<uint32_t>(4), 128u);
    const auto back = TensorAccessor(sb, get_common_arg_val<uint32_t>(5), 2048u);
    const uint32_t w = get_arg_val<uint32_t>(0) + PLACEMENT_DM * cores;
    const uint32_t base = get_write_ptr(PLACEMENT_DM), table = base + 128;
    const uint32_t records = table + bucket * per * 64, hist = records + bucket * per * 64;
    const uint32_t plan = hist + 128 * units, ids = plan + 128 * units;
    const uint32_t u0 = w * per, u1 = (u0 + per < units) ? u0 + per : units;
    const uint32_t got = get_semaphore(0), ready = get_semaphore(1), done = get_semaphore(2);
    noc_async_read_page(0, rank_id, base);
    for (uint32_t i = 0; i < (capacity + workers - 1) / workers * 32; i++) {
        ptr(ids)[i] = 0;
    }
    for (uint32_t u = u0; u < u1; ++u) {
        for (uint32_t i = 0; i < bucket; i++) {
            const uint32_t id = token(u, i);
            noc_async_read<64>(info.get_noc_addr(id), table + ((u - u0) * bucket + i) * 64, 64);
        }
        if ((u - u0) % 8 == 7) {
            noc_async_read_barrier();
        }
    }
    noc_async_read_barrier();
    const uint32_t rank = *ptr(base);
    if constexpr (NEARBY_RETURN) {
        // Clear unused inverse fields in bulk. The rank-local mask and
        // gate weights are written below after their prefix offsets arrive.
        static_assert(bucket * per * 64 % MEM_ZEROS_SIZE == 0);
        for (uint32_t off = 0; off < bucket * per * 64; off += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), records + off, MEM_ZEROS_SIZE);
        }
        place_collectors(table, u0, u1, rank);
        noc_async_read_barrier();
    }
    // Group adjacent pairs for the shared prefix scan. Stop early for
    // skewed routes. Word 26 links to the next nonempty histogram record.
    uint32_t stripe = u0, load = 0;
    for (uint32_t u = u0; u < u1; u++) {
        auto* h = ptr(hist + stripe * 128);
        if (u == stripe) {
            for (uint32_t e = 0; e < experts; ++e) {
                h[e] = 0;
            }
            load = 0;
        }
        for (uint32_t i = 0; i < bucket; i++) {
            auto* a = ptr(table + physical_offset(table, ((u - u0) * bucket + i) * 64));
            if constexpr (NEARBY_RETURN) {
                uint32_t choices = a[12];
                while (choices) {
                    if (choices & 15) {
                        ++h[(choices & 15) - 1];
                        ++load;
                    }
                    choices >>= 4;
                }
                continue;
            }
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
                    ++load;
                }
            }
            a[14] = mask;
        }
        if (load > soft_limit || (u + 1 - u0) % span == 0 || u + 1 == u1) {
            stripe = u + 1;
            h[26] = stripe;
        }
    }
    if (w) {
        if (u0 < u1) {
            noc_async_write(hist + u0 * 128, remote_buf(0, hist + u0 * 128), (u1 - u0) * 128);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(peer(0, got), 1);
        noc_semaphore_wait_min(ptr(get_semaphore(1 + PLACEMENT_DM * 3)), 1);
    } else {
        noc_semaphore_wait_min(ptr(got), workers - 1);
        uint32_t totals[experts] = {}, previous_row[experts] = {};
        uint32_t epochs = 0;
        for (uint32_t begin = 0; begin < units;) {
            // The expert table cursor counts actual rows, never epoch padding.
            uint32_t counts[experts] = {};
            uint32_t end = begin;
            uint32_t prior = 0, fragments = 0;
            for (uint32_t e = 0; e < experts; ++e) {
                prior += (totals[e] & 31) != 0;
                fragments += (-totals[e]) & 31;
            }
            const uint32_t prefix = (fragments + 31) / 32;
            const uint32_t saved = prior - prefix;
            while (end < units) {
                auto* h = ptr(hist + end * 128);
                const uint32_t next = h[26];
                if (next - begin > target) {
                    break;
                }
                uint32_t blocks = 0;
                for (uint32_t e = 0; e < experts; ++e) {
                    blocks += ((totals[e] & 31) + counts[e] + h[e] + 31) / 32;
                }
                // The implicit, unaligned first tile of each expert has
                // already been counted. Their suffixes share prefix slots.
                if (blocks > max_tiles + saved) {
                    break;
                }
                for (uint32_t e = 0; e < experts; ++e) {
                    counts[e] += h[e];
                }
                end = next;
            }
            auto* desc = ptr(plan + epochs * 128);
            desc[1] = begin * unit;
            desc[2] = (end - begin) * unit;
            // The first prefix slots preserve pending pieces from the prior
            // bank. New native blocks follow, grouped by the visit order.
            uint32_t slot = prefix, part = 0;
            for (uint32_t s = 0; s < experts; ++s) {
                const uint32_t e = (epochs & 1) ? experts - 1 - s : s;
                const uint32_t off = totals[e] & 31;
                const bool old = off != 0;
                const uint32_t blocks = (off + counts[e] + 31) / 32 - old;
                const uint32_t first = totals[e] / 32 + old;
                const uint32_t remaining = (-off) & 31;
                desc[17 + s] = first | (old ? (previous_row[e] << tile_bits | remaining << 27) : 0);
                // The implicit first tile shares its row offset with the
                // previous batch. Remap that part to the packed prefix
                // while the first fresh tile remains aligned to 32.
                const uint32_t start = slot - old;
                const uint32_t bits = old ? ((slot << 12) | ((part + remaining) << prefix_shift)) : 0;
                uint32_t cumulative = 0;
                for (uint32_t u = begin; u < end;) {
                    auto* h = ptr(hist + u * 128);
                    const uint32_t n = h[e];
                    h[e] = bits | (32 * start + off + cumulative);
                    h[e + 13] = totals[e] + cumulative;
                    cumulative += n;
                    u = h[26];
                }
                totals[e] += counts[e];
                slot += blocks;
                desc[4 + s] = slot - prefix;
                // An infrequent expert can span multiple epochs without
                // a new projection. The unused suffix then moves again.
                previous_row[e] = blocks ? (slot - 1) * 32 + (totals[e] & 31) : part + counts[e];
                part += remaining;
            }
            desc[3] = slot - prefix;
            desc[30] = fragments;
            desc[31] = prefix;
            begin = end;
            ++epochs;
        }
        // Gate/Up sees one aligned range per physical expert, independent
        // of which L1 capacity or scheduling policy the Down program uses.
        auto* ends = ptr(base + 64);
        uint32_t cursor = 0;
        for (uint32_t e = 0; e < experts; ++e) {
            const uint32_t n = (totals[e] + 31) / 32;
            totals[e] = cursor;
            cursor += n;
            ends[1 + e] = cursor;
        }
        ends[0] = cursor;
        // Word 0 and up to 13 expert ends use the same 64-byte control page.
        for (uint32_t j = experts + 1; j < 15; ++j) {
            ends[j] = 0;
        }
        ends[15] = cursor > capacity;
        for (uint32_t u = 0; u < units;) {
            auto* h = ptr(hist + u * 128);
            for (uint32_t e = 0; e < experts; ++e) {
                h[e + 13] += 32 * totals[e];
            }
            u = h[26];
        }
        for (uint32_t g = 0; g < epochs; ++g) {
            auto* desc = ptr(plan + 128 * g);
            desc[0] = epochs;
            for (uint32_t s = 0; s < experts; ++s) {
                desc[17 + s] += totals[g & 1 ? experts - 1 - s : s];
            }
            noc_async_write_page(g, steps, plan + 128 * g);
        }
        noc_async_write_page(0, end_tab, base + 64);
        for (uint32_t i = 1; i < workers; i++) {
            uint32_t k = i * per, n = k + per < units ? per : units - k;
            if (k < units) {
                noc_async_write(hist + k * 128, remote_buf(i, hist + k * 128), n * 128);
            }
        }
        noc_async_write_barrier();
        for (uint32_t i = 1; i < workers; i++) {
            noc_semaphore_inc(peer(i, i < cores ? ready : get_semaphore(4)), 1);
        }
    }
    stripe = u0;
    for (uint32_t u = u0; u < u1; u++) {
        auto* h = ptr(hist + 128 * stripe);
        if (u + 1 == h[26]) {
            stripe = u + 1;
        }
        for (uint32_t i = 0; i < bucket; i++) {
            uint32_t n = 0, ord = 0, off = ((u - u0) * bucket + i) * 64;
            const auto original = physical_offset(table, off);
            const uint32_t j0 = original / 64;
            const uint32_t src = token(u0 + j0 / bucket, j0 % bucket);
            auto* a = ptr(table + original);
            auto* b = ptr(records + off);
            if constexpr (!NEARBY_RETURN) {
                for (uint32_t j = 1; j < 13; ++j) {
                    b[j] = 0;
                }
            }
            const auto choices = NEARBY_RETURN ? a[12] : 0;
            for (uint32_t j = 0; j < 6 && (!NEARBY_RETURN || choices); j++) {
                const uint32_t e = NEARBY_RETURN ? ((choices >> (4 * j)) & 15) - 1 : a[j];
                if (e >= experts) {
                    continue;
                }
                const uint32_t idx = h[13 + e]++;
                const uint32_t encoded = h[e]++;
                uint32_t row = encoded & 4095;
                const uint32_t first_fresh = (encoded >> 12) & ((1u << (prefix_shift - 12)) - 1);
                if (row / 32 < first_fresh) {
                    row = (encoded >> prefix_shift) + row - 32 * first_fresh;
                }
                const uint32_t entry = idx << row_bits | row;
                uint32_t receiver = idx / 32 % workers, loc = (idx / 32 / workers) * 32 + idx % 32;
                if (idx < capacity * 32) {
                    if (receiver == w) {
                        ptr(ids)[loc] = src;
                    } else {
                        noc_inline_dw_write(remote_buf(receiver, ids + loc * 4), src);
                    }
                }
                b[1 + n] = entry;
                b[7 + n] = a[6 + j];
                ord |= seq(rank) << (n * 5);
                n++;
            }
            b[0] = n;
            // The activation gather always uses the original packet. The
            // inverse table is addressed by the reduction slot and supplies
            // the original destination to the final writer.
            b[13] = NEARBY_RETURN ? src : ord;
            b[14] = a[14];
            b[15] = a[14] & (1u << seq(rank));
            if (i % unit == unit - 1) {
                const uint32_t base_id = token(u, i) - (unit - 1);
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
            noc_semaphore_inc(peer(j, j < cores ? done : get_semaphore(5)), 1);
        }
    } else {
        noc_semaphore_wait_min(ptr(get_semaphore(2 + PLACEMENT_DM * 3)), 1);
    }
    for (uint32_t j = w; j < capacity; j += workers) {
        noc_async_write_page(j, index, ids + (j / workers) * 128);
    }
    noc_async_full_barrier();
}
