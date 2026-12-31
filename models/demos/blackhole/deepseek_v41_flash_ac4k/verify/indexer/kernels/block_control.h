// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "block_owner.h"
#include "row_extent.h"
#include "api/dataflow/dataflow_api.h"

// All uses of this descriptor are restricted to L20 and its r=1 consumers.
using BlockMeta = volatile tt_l1_ptr uint32_t*;
#ifdef RANKED_PREFIX
// Keep the physical CB11 stride even for the smaller raw score payload.
constexpr uint32_t kScoreBytes = 1024, kPairBytes = 4096;
#else
constexpr uint32_t kScoreBytes = 1024, kPairBytes = 3072;
#endif
// With fewer than 512 columns on any rank, padded-score ties
// can return a position from the last page of *another slot's*
// extent. All sources of a row must select the same wire format.
constexpr bool compact_packet(uint32_t visible, uint32_t widest) {
    return visible <= 8 * 65536 && (visible >= 8 * 512 || widest <= 8 * 65536);
}

constexpr uint32_t kBlockItems = 2048;
constexpr uint32_t kChunkBytes = kBlockItems * 2;

// L20 replies keep their original offsets on either link. A link
// receives one ready flag iff its first chunk is inside the mask.
constexpr uint32_t kMaskStep = kChunkBytes;
constexpr uint32_t mask_start(uint32_t row, uint32_t link) { return (row & 1) == link ? 0 : 0xffffffffu; }
#ifdef BLOCK_PAD
constexpr uint32_t kBlockPrefix = BLOCK_PAD;
#else
constexpr uint32_t kBlockPrefix = 0;
#endif
constexpr uint32_t kStreamStride = kBlockPrefix + kChunkBytes + 32;
constexpr uint32_t kStreamDepth = 4;
static_assert(kStreamDepth == 4 || kStreamDepth == 8 || kStreamDepth == 16);
constexpr uint32_t kControlStride = 64;
constexpr uint32_t kSourceReady = 12;
constexpr uint32_t kCredit = 24;
constexpr uint32_t kEpoch = 32;
constexpr uint32_t kReplyReady = 33;
// The final four slots on each link are independent of the L20 mask
// replies. A lane carries at most 12 rows and owns at most two of them.
constexpr uint32_t kOwnerReady = 36;
constexpr uint32_t merge_owner(uint32_t row) { return ((row >> 1) + 4 * (row & 1)) & 7; }

template <uint32_t users, typename Accessor>
inline BlockMeta read_controls(const Accessor& ctrl, uint32_t dest) {
    for (uint32_t u = 0; u < users; ++u) {
        noc_async_read_one_packet(ctrl.get_noc_addr(u), dest + u * kControlStride, 32);
    }
    noc_async_read_barrier();
    return reinterpret_cast<BlockMeta>(dest);
}

template <uint32_t users>
inline uint32_t visible_blocks(BlockMeta ptr, uint32_t row) {
    if (row >= 6 * users)
        return 0;
    auto* slot = ptr + (row / 6) * (kControlStride / 4);
    const uint32_t j = row % 6;
    const uint32_t live = indexer::visible_rows(slot);
    return live && j < slot[1] ? (indexer::row_end(slot[2], j, live) + 7) / 8 : 0;
}

inline uint32_t bitmap_bytes(uint32_t blocks) { return ((blocks + 511) / 512) * 64; }

inline void clear_l1(uint32_t address, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        uint32_t n = bytes - off;
        noc_async_write(MEM_ZEROS_BASE, get_noc_addr(address + off), n < MEM_ZEROS_SIZE ? n : MEM_ZEROS_SIZE);
    }
}

// Called only by the owner of a mask page. Keep writes past the used
// prefix deterministic, including empty slots and shorter subsequent runs.
inline void write_prefix(uint32_t addr, uint32_t bytes, uint32_t blocks) {
    clear_l1(addr, bytes);
    noc_async_write_barrier();
    auto* words = reinterpret_cast<BlockMeta>(addr);
    for (uint32_t i = 0; i < blocks / 32; ++i) words[i] = 0xffffffff;
    if (blocks & 31)
        words[blocks >> 5] = (1u << (blocks & 31)) - 1;
}

// A sorted page contains two UINT32 tiles. The producer needs a credit
// before overwriting a page that the picker may still be unpacking.
constexpr uint32_t kBlockDepth = 4;
