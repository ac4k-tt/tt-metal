// SPDX-License-Identifier: Apache-2.0
#pragma once

constexpr uint32_t wa_first_page(uint32_t code) { return code & 1023; }
constexpr uint32_t wa_moved_page(uint32_t code) { return (code >> 10) & 1023; }
constexpr uint32_t wa_kept_tiles(uint32_t code) { return code >> 20; }

// 128 x 15 KiB exactly fills 120 x 16 KiB. A packet either lies on
// one worker or crosses one page boundary. Both fragments use the
// same completion ID, so the original five-tile unpack waits still apply.
template <typename Accessor>
inline void issue_resident_wa(uint32_t packed, uint32_t wpage, const Accessor& local) {
    constexpr uint32_t bytes = 15360, page = 16384;
    const uint32_t first = (wpage / 160) * 32 + wpage % 8;
#pragma GCC unroll 4
    for (uint32_t b = 0; b < 4; ++b) {
        const uint32_t start = (first + b * 8) * bytes;
        const uint32_t bank = start / page, offset = start % page;
        const uint32_t dst = packed + b * bytes;
        const uint32_t head = page - offset < bytes ? page - offset : bytes;
        noc_async_read_set_trid(b + 1);
        noc_async_read_one_packet(local.get_noc_addr(bank) + offset, dst, head);
        if (head < bytes) {
            noc_async_read_one_packet(local.get_noc_addr(bank + 1), dst + head, bytes - head);
        }
    }
    noc_async_read_set_trid(0);
}

// Contiguous layout. A group of four readers consumes exactly fifteen
// pages. Transfer each span with the ID of its earliest 15 KiB block.
// The ordered waits also cover any prefix of the next block.
template <typename Accessor>
inline void issue_near_wa(uint32_t packed, uint32_t reader, const Accessor& local, const uint8_t* order) {
    constexpr uint32_t unit = 1024;
    const uint32_t first = reader * 15 / 4;
    const uint32_t offset = (reader * 15 % 4) * 4;
    auto read = [&](uint32_t page, uint32_t from, uint32_t to, uint32_t length, uint32_t tag) {
        noc_async_read_set_trid(tag);
        noc_async_read_one_packet(
            local.get_noc_addr(order[first + page]) + from * unit, packed + to * unit, length * unit);
    };
    const uint32_t head = 16 - offset;
    read(0, offset, 0, head, 1);
    read(1, 0, head, 16, head == 16 ? 2 : 1);
    read(2, 0, head + 16, 16, head == 16 ? 3 : 2);
    if (head == 16) {
        read(3, 0, 48, 12, 4);
    } else if (head == 12) {
        // The first 44 KiB end 1 KiB short of the third block.
        read(3, 0, 44, 1, 3);
        read(3, 1, 45, 15, 4);
    } else {
        read(3, 0, head + 32, 16, 3);
        read(4, 0, head + 48, 12 - head, 4);
    }
    noc_async_read_set_trid(0);
}

// Read directly into the transposed 32x32 tiles. The first 2560 bytes
// contain two whole faces and the first half of face 2. The last 512
// bytes fill the first half of face 3. Padding is written separately.
// Every source tile starts on a KiB boundary, so only the first read
// can straddle a 16 KiB page. No temporary packed copy is required.
template <typename Accessor>
inline void issue_direct_wa(uint32_t dst, uint32_t reader, const Accessor& local, const uint8_t* order) {
    constexpr uint32_t page = 16384;
    uint32_t slot = reader * 15 / 4;
    uint32_t offset = reader * 15 % 4 * 4096;
    uint64_t src = local.get_noc_addr(order[slot]);
    for (uint32_t b = 0; b < 4; ++b) {
        noc_async_read_set_trid(1 + b);
        for (uint32_t i = 0; i < 5; ++i, dst += 4096) {
            if (offset == page) {
                src = local.get_noc_addr(order[++slot]);
                offset = 0;
            }
            const uint32_t left = page - offset;
            if (left >= 2560) {
                noc_async_read_one_packet(src + offset, dst, 2560);
                offset += 2560;
            } else {
                noc_async_read_one_packet(src + offset, dst, left);
                src = local.get_noc_addr(order[++slot]);
                offset = 2560 - left;
                noc_async_read_one_packet(src, dst + left, offset);
            }
            noc_async_read_one_packet(src + offset, dst + 3072, 512);
            offset += 512;
        }
    }
    noc_async_read_set_trid(0);
}

// Keep the original four block boundaries and completion IDs. The first
// eight packets are still interleaved over DRAM. The other 120 packets
// each occupy one L1 page, in stripe, block, bank order.
template <typename Accessor>
inline void issue_l1_wa(uint64_t w0, uint32_t packed, uint32_t vc, uint32_t wpage, const Accessor& local) {
    constexpr uint32_t bytes = 5 * 32 * 24 * 4;
    const uint32_t first = (wpage / 160) * 32 + (wpage % 8);
    for (uint32_t b = 0; b < 4; ++b) {
        const uint32_t packet = first + b * 8;
        noc_async_read_set_trid(b + 1);
        if (packet < 8) {
            noc_async_read_one_packet_set_state<true>(w0, bytes, vc);
            noc_async_read_one_packet_with_state(static_cast<uint32_t>(w0), packed);
        } else {
            noc_async_read_one_packet(local.get_noc_addr(packet - 8), packed + b * bytes, bytes);
        }
    }
    noc_async_read_set_trid(0);
}

// Each worker owns twenty compact [32,24] FP32 tiles. The experimental
// layout places one to five trailing tiles of selected strips on a second bank.
// Only the late blocks use tags, so a matching wait always has a nonzero ID.
template <uint32_t first, uint32_t end, bool tagged>
inline void issue_wa(uint64_t w0, uint32_t packed, uint32_t vc) {
    constexpr uint32_t packet = 5 * 32 * 24 * 4;
    static_assert(first <= end && end <= 4);
    noc_async_read_one_packet_set_state<true>(w0, packet, vc);
    for (uint32_t b = first; b < end; ++b) {
        if constexpr (tagged) {
            noc_async_read_set_trid(b + 1);
        }
        noc_async_read_one_packet_with_state(static_cast<uint32_t>(w0) + packet * b, packed + packet * b);
    }
    if constexpr (tagged) {
        noc_async_read_set_trid(0);
    }
}

// Refill a bounded read window immediately after its oldest packet
// completes. The packed addresses are distinct for all four packets.
// Only a read barrier and independent write commands intervene, so the
// original read command buffer still targets this bank and packet size.
template <uint32_t depth>
inline void refill_wa(uint32_t done, uint64_t start, uint32_t packed) {
    static_assert(depth > 0 && depth < 4);
    const uint32_t next = done + depth;
    if (next < 4) {
        const uint32_t offset = next * 5 * 32 * 24 * 4;
        noc_async_read_set_trid(next + 1);
        noc_async_read_one_packet_with_state(static_cast<uint32_t>(start) + offset, packed + offset);
        noc_async_read_set_trid(0);
    }
}

// The destination and transaction ID match the ordinary fourth packet.
// Reprogram the NoC source state before issuing it to a different bank.
template <uint32_t first, uint32_t source_packet = 3>
inline void issue_moved_wa(uint64_t start, uint64_t last, uint32_t packed, uint32_t vc, uint32_t keep) {
    constexpr uint32_t tile = 32 * 24 * 4, packet = 5 * tile;
    static_assert(first < 4 && (source_packet == 3 || (source_packet == 2 && first == 3)));
    if constexpr (first < 3) {
        issue_wa<first, 3, true>(start, packed, vc);
    }
    // Both parts of packet four share tag 4. The existing wait drains
    // both banks before the first of these five tiles is unpacked.
    const uint32_t prefix = keep * tile;
    if (prefix) {
        noc_async_read_one_packet_set_state<true>(start, prefix, vc);
        noc_async_read_set_trid(4);
        noc_async_read_one_packet_with_state(
            static_cast<uint32_t>(start) + source_packet * packet, packed + 3 * packet);
    }
    noc_async_read_one_packet_set_state<true>(last, packet - prefix, vc);
    noc_async_read_set_trid(4);
    noc_async_read_one_packet_with_state(static_cast<uint32_t>(last), packed + 3 * packet + prefix);
    noc_async_read_set_trid(0);
}

// Keep the original tag and destination for each of four packets. The
// remaining DRAM packets are contiguous. Issue them before switching
// the read command buffer to the interleaved L1 allocation.
template <uint32_t block, bool moved, uint32_t count, typename Accessor>
inline void issue_cached_block(
    uint64_t start, uint64_t last, uint32_t packed, uint32_t vc, uint32_t keep, uint32_t slot, const Accessor& local) {
    static_assert(block >= 1 && block <= 4 && (!moved || block < 4));
    static_assert(count == 1 || (count == 2 && block < 4 && !moved));
    constexpr uint32_t bytes = 15360, page = 4096 * count;
    noc_async_read_one_packet_set_state<true>(start, bytes, vc);
#pragma GCC unroll 4
    for (uint32_t b = 0; b < 4; ++b) {
        if (b >= block - 1 && b < block - 1 + count) {
            continue;
        }
        if constexpr (moved) {
            if (b == 3 && last) {
                issue_moved_wa<3, 2>(start, last, packed, vc, keep);
                continue;
            }
        }
        noc_async_read_set_trid(b + 1);
        const uint32_t src = b - (b >= block ? count : 0);
        noc_async_read_one_packet_with_state(static_cast<uint32_t>(start) + src * bytes, packed + b * bytes);
    }
    for (uint32_t n = 0; n < count; ++n) {
        noc_async_read_set_trid(block + n);
        const uint32_t pos = (slot * count + n) * bytes;
        uint32_t first = pos / page;
        uint32_t offset = pos % page;
        const uint32_t dst = packed + (block - 1 + n) * bytes;
        for (uint32_t done = 0; done < bytes;) {
            const uint32_t length = page - offset < bytes - done ? page - offset : bytes - done;
            noc_async_read_one_packet(local.get_noc_addr(first++) + offset, dst + done, length);
            done += length;
            offset = 0;
        }
    }
    noc_async_read_set_trid(0);
}

template <uint32_t lead>
inline void wait_wa(uint32_t b) {
    static_assert(lead <= 4);
    if (b >= lead) {
        noc_async_read_barrier_with_trid(b + 1);
    }
}

// X may have reused the read command buffer after the initial WA
// window. Re-select the ordinary source before refilling. A relocated
// fourth packet can span two banks but still consumes just one tag.
template <uint32_t depth>
inline void refill_routed_wa(
    uint32_t done, uint64_t start, uint64_t last, uint32_t packed, uint32_t vc, uint32_t keep) {
    static_assert(depth > 0 && depth < 4);
    const uint32_t next = done + depth;
    if (next >= 4) {
        return;
    }
    if (next == 3 && last) {
        issue_moved_wa<3>(start, last, packed, vc, keep);
        return;
    }
    noc_async_read_one_packet_set_state<true>(start, 5 * 32 * 24 * 4, vc);
    refill_wa<depth>(done, start, packed);
}
