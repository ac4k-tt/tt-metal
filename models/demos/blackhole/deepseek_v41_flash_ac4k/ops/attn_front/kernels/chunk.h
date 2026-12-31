// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "relay_layout.h"

// The 4 KiB pre_F page receives at most 24 * 64 bytes. Its second
// half holds a private mask for the three readout compute RISCs.
constexpr uint32_t readout_mask_offset = 2048;

#ifndef AF_DIRECT_READY
#define AF_DIRECT_READY 0
#endif

// These semaphore IDs are private to each QKV destination. 3 and 10
// track relay progress and 9 holds its active mask. All are initialized
// for each launch. A direct sender owns one unique flag on each core.
constexpr uint32_t direct_ready_id(uint32_t tile) {
    return tile >= 155 ? 4 + tile - 155 : tile >= 153 ? 11 + tile - 153 : tile - 150;
}

template <typename Wait>
inline void wait_direct_h(uint32_t first, uint32_t end, Wait wait) {
    for (uint32_t tile = first; tile < end; ++tile) {
        wait(direct_ready_id(tile));
    }
}

// Normalization uses two DST acquisitions. Each fits four FP32 tiles and
// the two publications cover exactly the five columns of one local shard.
constexpr uint32_t norm_batch(uint32_t pass, uint32_t lead) { return pass == 0 ? lead : 5 - lead; }

// The ten senders needed by the first multicast may leave CB10 as soon
// as one batch is published. Other senders can defer both unicast copies
// until the second batch. Neither batch depends on relay progress.
constexpr uint32_t norm_wait(uint32_t k, bool defer) { return defer && k >= 10 ? 5 : 1; }

// CB10 publishes [0, lead) and [lead, 5) in two pushes. Prepare 0
// immediately. For each subsequent push, a single local read barrier
// covers all unsent tiles in that push. A deferred worker that already
// waited for all five tiles can prepare 1..4 in one pass as well.
// Return j for a tile prepared by an earlier pass.
constexpr uint32_t compact_batch_end(uint32_t j, uint32_t lead, uint32_t wait) {
    if (j == 0) {
        return 1;
    }
    if (j == 1) {
        return lead == 1 || wait == 5 ? 5 : lead;
    }
    return wait != 5 && j == lead ? 5 : j;
}

// Each of the two targets still receives every tile. When enabled, half
// the senders address the right relay first, and half address the left.
constexpr uint32_t relay_order(uint32_t worker, uint32_t index, bool balance) {
    return balance ? ((worker & 1) ^ index) : index;
}

// Separate acknowledgements only for the first K group. Give the ten
// critical senders first access to one relay and send the other 22 in
// the reverse order. Mode 3 splits the initial requests by parity.
constexpr uint32_t first_relay(uint32_t mode, uint32_t worker, uint32_t index) {
    const uint32_t side = mode == 3 ? (worker & 1) : ((worker >= 10) ^ (mode == 2));
    return side ^ index;
}

// A readout core writes five disjoint tiles to each relay. IDs 6..15
// are local to that core and distinct from its earlier X/WA reads.
constexpr uint32_t gather_write_id(uint32_t group, uint32_t side) { return 6 + 2 * group + side; }

// Never delay the first publication to fill the window. The source CB
// remains resident, so later groups need no extra data buffers.
template <uint32_t depth, typename Send, typename Release>
inline void gather_window(Send send, Release release) {
    static_assert(depth >= 1 && depth <= 4);
    send(0);
    release(0);
    for (uint32_t j = 1; j < 5; ++j) {
        send(j);
        if (j >= depth) {
            release(j + 1 - depth);
        }
    }
    for (uint32_t j = 6 - depth; j < 5; ++j) {
        release(j);
    }
}

// Non-posted multicast tracks one request and multiple destination
// acknowledgements. Drain the batch with the global write barrier. A
// request-ID barrier cannot be used to count multicast acknowledgements.
template <uint32_t depth, typename Send, typename Barrier, typename Release>
inline void multicast_batches(Send send, Barrier barrier, Release release) {
    static_assert(depth >= 1 && depth <= 4);
    send(0);
    barrier();
    release(0);
    for (uint32_t first = 1; first < 5; first += depth) {
        const uint32_t end = first + depth < 5 ? first + depth : 5;
        for (uint32_t j = first; j < end; ++j) {
            send(j);
        }
        barrier();
        for (uint32_t j = first; j < end; ++j) {
            release(j);
        }
    }
}

constexpr uint32_t wa_arrival() { return 11 + AF_STREAM_FIRST; }

// Publish the first and last groups at the same K boundary at which
// the receiver consumes them. Keep long bursts in the steady state.
constexpr uint32_t multicast_tiles(uint32_t offset, uint32_t period = 0) {
    if (period) {
        // Never cross a gather group or change NoC while a packet is
        // in flight. Also release on ten- or twenty-tile K boundaries.
        const uint32_t next = period - offset % period;
        const uint32_t gathered = 32 - offset % 32;
        const uint32_t count = next < gathered ? next : gathered;
        // With five-tile publications every consumer boundary is
        // already aligned. With ten only 155 needs an extra split.
        if (period == 5) {
            return count;
        }
        if (period == 10) {
            return offset >= 150 && offset < 155 ? 155 - offset : count;
        }
        const uint32_t edge = offset < 10 ? 10 : offset < 140 ? 140 : offset < 150 ? 150 : offset < 155 ? 155 : 160;
        return count < edge - offset ? count : edge - offset;
    }
    if constexpr (AF_ROWS == 24) {
        if (offset == 0 || offset == 140 || offset == 150) {
            return 10;
        }
        if (offset == 10) {
            return 22;
        }
        if (offset == 128) {
            return 12;
        }
    }
    return 32;
}

// The relay never crosses a gather group or a publication boundary.
// When trim is set every full tile uses h_segment; only compact
// tiles reach the contiguous multicast. The bound is per send.
constexpr uint32_t relay_burst_bytes(uint32_t period, bool trim) {
    return (period ? period : 32) * (trim ? 1024 : 2048);
}

// A routed NoC0 group already owns every byte in [begin, end).
// Keep a single release for that group in the original schedule.
template <typename Emit>
inline void multicast_range(uint32_t begin, uint32_t end, uint32_t period, Emit emit) {
    if (!period) {
        emit(begin, end);
        return;
    }
    while (begin < end) {
        const uint32_t next = begin + multicast_tiles(begin, period);
        emit(begin, next);
        begin = next;
    }
}

// Bank permutations never cross the two projection rectangles. The
// compact column number sent to each QKV core has its bank in bits 0..2.
// Relay 0 serves banks 0..3 and relay 1 serves banks 4..7.
constexpr uint32_t h_suffix(bool left, uint32_t lhs, uint32_t rhs) { return left ? lhs : rhs; }
constexpr uint32_t qkv_suffix(uint32_t col, uint32_t lhs, uint32_t rhs) { return h_suffix(col % 8 < 4, lhs, rhs); }

// A direct suffix contains only whole NoC0 transfers, delivered to
// both projection rectangles by the original readout worker. All legal
// starting offsets are consumption boundaries. A single relay release
// can still cover both a forwarded prefix and a direct suffix.
constexpr bool direct_projection_tile(uint32_t tile, uint32_t length) { return tile >= 160 - length; }

constexpr uint32_t forwarded_tiles(uint32_t first, uint32_t last, uint32_t direct) {
    const uint32_t stop = 160 - direct;
    if (first >= stop) {
        return 0;
    }
    return (last < stop ? last : stop) - first;
}

// A B16 tile has four BF16 faces in TL, TR, BL, BR order. The last
// eight rows of both bottom faces are outside the 24-row capacity.
// Retain the original offsets, so each receiver can fill the holes
// independently of the multicast and without repacking valid values.
struct HSegment {
    uint32_t offset, size;
};

template <uint32_t trim>
constexpr HSegment h_segment(uint32_t part) {
    static_assert(trim == 1 || trim == 2);
    return trim == 1 ? HSegment{0, 1792} : part ? HSegment{1536, 256} : HSegment{0, 1280};
}

template <uint32_t trim, typename Send>
inline void h_segments(uint32_t base, Send send) {
    send(base, h_segment<trim>(0).size);
    if constexpr (trim == 2) {
        constexpr auto second = h_segment<trim>(1);
        send(base + second.offset, second.size);
    }
}

// Compact blocks are contiguous. Split only at the hardware packet
// limit. Full blocks still omit the unused rows of the bottom faces.
// All packets share a single issue site on the relay.
template <uint32_t trim, uint32_t period, uint32_t burst, bool grouped = false, bool dense = false, typename Send>
inline void relay_packets(uint32_t first, uint32_t tiles, uint32_t bytes, Send send) {
    static_assert(burst >= 2048 && burst % 1024 == 0);
    // Only the padded seven-strip layout has a guard after each group
    // of five. The dense layout can cross that boundary and split a
    // long range at the NoC burst limit before publishing the range.
    static_assert(!grouped || dense || period == 5);
    static_assert(!dense || (grouped && trim == 2));
    constexpr bool short_group = relay_burst_bytes(period, !grouped) <= burst;
    const bool contiguous = dense || (grouped && trim == 1) || bytes == 1024;
    const uint32_t total = tiles * (grouped && bytes == 2048 ? (dense ? 1536 : 1792) : 1024);
    const uint32_t n = contiguous ? (short_group ? 1 : (total + burst - 1) / burst)
                       : grouped  ? tiles + 1
                                  : tiles * trim;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t offset, length;
        if (contiguous) {
            offset = short_group ? 0 : i * burst;
            length = short_group || total - offset <= burst ? total - offset : burst;
        } else if constexpr (grouped) {
            // Only the 256 B gap after the left bottom face remains.
            // Join the right bottom rows with the next tile's prefix.
            // For n tiles issue 1280, (n-1) * 1536, then 256 bytes.
            offset = i ? 1792 * i - 256 : 0;
            length = !i ? 1280 : i == tiles ? 256 : 1536;
        } else {
            const auto part = h_segment<trim>(i % trim);
            offset = 2048 * (i / trim) + part.offset;
            length = part.size;
        }
        send(first + offset, length);
    }
}

// Bits 0..2 select the three complete middle groups. The first group
// keeps its ten-tile fast path. The last group contains one release
// from each relay RISC, also used by the serial control experiment.
constexpr bool middle_group(uint32_t group, uint32_t mask) {
    return group >= 1 && group <= 3 && (mask & (1u << (group - 1)));
}

constexpr bool via_noc0(uint32_t tile, uint32_t suffix, uint32_t mask) {
    return tile >= 160 - suffix || middle_group(tile / 32, mask);
}

// Each complete group has its own gather counter. An earlier group
// can be ready on one relay while a later group is still incomplete.
// The compression branch needs the last h group. Optional middle
// multicasts only depend on their own inputs and can run before that wait.
template <bool middle_first, typename Send, typename Release>
inline void noc0_groups(uint32_t tail, uint32_t mask, Send send, Release release) {
    if constexpr (!middle_first) {
        release();
    }
    for (uint32_t j = 1; j <= 3; ++j) {
        if (middle_group(j, mask)) {
            send(j * 32, (j + 1) * 32);
        }
    }
    if constexpr (middle_first) {
        release();
    }
    for (uint32_t begin = 160 - tail; begin < 160;) {
        const uint32_t end = (begin / 32 + 1) * 32;
        send(begin, end);
        begin = end;
    }
}

template <typename Send>
inline void noc0_groups(uint32_t tail, uint32_t mask, Send send) {
    noc0_groups<false>(tail, mask, send, []() {});
}

// Without symmetric trimming, NoC0 groups (including the suffix)
// require the full tile at the relay.
constexpr bool whole_gather(uint32_t worker, uint32_t group, uint32_t suffix, uint32_t mask = 0) {
    return via_noc0(group * 32 + worker, suffix, mask);
}

template <uint32_t trim, typename Clear>
inline void h_padding(uint32_t base, Clear clear, bool trailing = true) {
    static_assert(trim == 1 || trim == 2);
    if constexpr (trim == 2) {
        clear(base + 1280);
    }
    if (trailing) {
        clear(base + 1792);
    }
}

#ifndef AF_SPLIT_GATHER
#define AF_SPLIT_GATHER 0
#endif

#ifndef AF_SPLIT_PREFIX
#define AF_SPLIT_PREFIX 0
#endif
#if AF_SPLIT_PREFIX
static_assert(AF_STREAM_FIRST && AF_LOCAL && AF_PUBLISH_H == 5);
#endif

#ifndef AF_GATHER_BITMAP
#define AF_GATHER_BITMAP 0
#endif
#if AF_GATHER_BITMAP
static_assert(AF_STREAM_FIRST && AF_LOCAL && AF_PUBLISH_H && !AF_SPLIT_GATHER && !AF_SPLIT_PREFIX);
#endif

// Each tile contributes one distinct bit exactly once, from high to low.
// A later arrival cannot compensate for any missing earlier bit when
// comparing the unsigned sum against the required prefix of ones.
struct GatherBit {
    uint32_t id;
    uint32_t increment;
    uint32_t threshold;
};

constexpr GatherBit gather_bit(uint32_t tile, uint32_t suffix) {
    // Give a partial NoC0 suffix a separate word, so it has no
    // dependency on the preceding NoC1 tiles of the same group.
    const bool partial = suffix && suffix < 32 && tile >= 160 - suffix;
    const uint32_t index = partial ? tile - (160 - suffix) : tile % 32;
    const uint32_t shift = 31 - index;
    return {partial ? 11u : 4 + tile / 32, 1u << shift, ~0u << shift};
}

// Counters 4..8 normally collect 32 tiles each. Counter 11 handles
// the first ten. Leave 12 for WA or the source projection. The last
// group can use 8, 13, 14 and 15 for the four consumer boundaries.
#if AF_SPLIT_GATHER
static_assert(AF_STREAM_FIRST && AF_LOCAL);
#endif
constexpr uint32_t final_slice(uint32_t worker) { return (worker >= 12) + (worker >= 22) + (worker >= 27); }

constexpr uint32_t gather_id(
    uint32_t group, uint32_t worker, bool split = AF_SPLIT_GATHER, bool prefix = AF_SPLIT_PREFIX) {
    // Counter 0 is free on both relays. Coefficient arrivals at the
    // same local offset target disjoint postprocessing workers.
    if (prefix && group == 0 && worker >= 5 && worker < 10) {
        return 0;
    }
    if (split && group == 4 && worker >= 12) {
        return 12 + final_slice(worker);
    }
    return AF_STREAM_FIRST && group == 0 && worker < 10 ? 11 : group + 4;
}

constexpr uint32_t gather_count(uint32_t offset, bool split = AF_SPLIT_GATHER, bool prefix = AF_SPLIT_PREFIX) {
    if (prefix && (offset == 0 || offset == 5)) {
        return 5;
    }
    if (split && offset >= 128) {
        return offset == 128 ? 12 : offset == 140 ? 10 : (offset == 150 || offset == 155) ? 5 : 0;
    }
    if (AF_STREAM_FIRST && offset == 0) {
        return 10;
    }
    if (AF_STREAM_FIRST && offset == 10) {
        return 22;
    }
    return offset % 32 == 0 ? 32 : 0;
}

// NoC0 may start inside the last group. Without independent counters
// it must still wait for every sender in that group. All supported
// suffixes start on a slice boundary. NoC1 uses multicast_tiles directly.
template <typename Emit>
inline void gather_ranges(uint32_t begin, uint32_t end, bool split, Emit emit) {
    if (!split || begin < 128) {
        emit(begin, end, 32);
        return;
    }
    while (begin < end) {
        const uint32_t count = gather_count(begin, true);
        emit(begin, begin + count, count);
        begin += count;
    }
}

// A zero offset selects the sender's own semaphore. With multiple
// in-flight writes, split the relay's CB12 page between the two RISCs.
// The control read uses only the first 32 bytes of line zero.
template <bool noc0, uint32_t depth, typename Send, typename Flush>
inline void queue_release(uint32_t& queued, uint32_t end, Send send, Flush flush) {
    static_assert(depth > 0 && (depth + 1) * 64 <= 2048);
    if constexpr (depth == 1) {
        send(0);
    } else {
        send((noc0 ? 2048 : 0) + 64 * (++queued));
        if (queued < depth) {
            return;
        }
        queued = 0;
    }
    // The caller closes each sender with a full write barrier.
    if (!noc0 || end != 160) {
        flush();
    }
}
