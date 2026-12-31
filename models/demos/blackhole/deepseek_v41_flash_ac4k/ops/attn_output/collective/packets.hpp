// SPDX-License-Identifier: Apache-2.0
#pragma once

// Two independent sets of five blocks per owner. The transfer stride may
// be shorter than a slot. The singleton can be the first or last block.
namespace tp8 {
// On the validated 2x4 submesh, flipping the row bit and the high
// column bit identifies the sole three-hop peer. The initial vertical
// forwarding action is unchanged. Once Y stops at that row, choose the
// equally short west arm. Modify only this packet's private action map.
template <class Codec, class Map>
inline void west_after_row(Map& actions, uint32_t rows, uint32_t rank, uint32_t peer) {
    if ((rank ^ peer) == 6)
        actions[rows + (rank & 3)] = Codec::ACTION_WEST;
}

// The single-direction horizontal branches can choose either shortest
// path to the antipode. Keep the opposite row on the installed E/W tree.
struct ReturnSpan {
    uint32_t east, west, north, south;
};
constexpr ReturnSpan return_span(uint32_t direction) {
    return {direction == 1 ? 0u : 2u, direction == 0 ? 0u : 1u, direction == 2 ? 1u : 0u, direction == 3 ? 1u : 0u};
}

// Give each source a static inbox position in the order used by Linear.
// An interior owner starts both ends, finishes the right arm and then
// finishes the left arm. The default layout puts the local input last.
// Optional layouts preserve the operand order within each independent arm.
constexpr uint32_t source_at(uint32_t owner, uint32_t slot) {
    if (owner == 0)
        return 7 - slot;
    if (owner == 7 || slot == 0)
        return slot;
    return slot <= 7 - owner ? 8 - slot : slot + owner - 7;
}
constexpr uint32_t slot_of(uint32_t owner, uint32_t source) {
    if (owner == 0)
        return 7 - source;
    if (owner == 7 || source == 0)
        return source;
    return source > owner ? 8 - source : 7 - owner + source;
}
#ifndef TP8_EARLY
#define TP8_EARLY 0
#endif
constexpr bool pair_reduce = false;
constexpr bool pair_gather = false;
constexpr bool pair_middle = false;
constexpr bool pair_inputs = false;
// Preserve the two sets of five reducer addresses for partials. For
// returns only, give the 4/5 pair to the plane matching the owner's
// column parity. Slots 0..5 cover blocks 0..5 or 4..9 respectively.
constexpr uint32_t return_slot(uint32_t owner, uint32_t block) {
    if (!pair_middle)
        return block % 5;
    const uint32_t link = block < 4 ? 0 : block >= 6 ? 1 : (owner & 1);
    return block - 4 * link;
}
constexpr uint32_t payload(uint32_t page) { return 2 * page; }
struct Group {
    uint32_t link;
    constexpr bool early() const { return (TP8_EARLY >> link) & 1u; }
    constexpr uint32_t span(bool returning, uint32_t k) const {
        if (!(returning ? pair_gather : pair_reduce))
            return 1;
        return k == (early() ? 0u : 4u) ? 1 : 2;
    }
    // Keep the original five header indices. The middle pair uses
    // header 4 on link 0 or header 0 on link 1. No extra header is read.
    constexpr uint32_t return_start(uint32_t k) const { return k + (pair_middle && link == 1 && k != 0); }
    // Paired partials extend each five-block table with one extra
    // reducer. On plane 1 it precedes block 5. A single-block return
    // uses entry 1 for block 5, but its own ready bit and slot are 0.
    constexpr uint32_t route_position(bool returning, uint32_t k) const {
        if (!pair_inputs)
            return k;
        return k + (link == 1 && (k != 0 || (returning && !pair_middle)));
    }
    constexpr uint32_t return_mask(uint32_t k) const {
        return ((1u << (pair_middle ? 2 : span(true, k))) - 1) << return_start(k);
    }
    constexpr uint32_t return_all(uint32_t owner) const {
        if (!pair_middle)
            return 31;
        return (owner & 1) == link ? 63u : link == 0 ? 15u : 60u;
    }
    // Turn visible, unsent block bits into complete packet headers.
    // A paired 4/5 uses six physical bits and five logical header positions.
    constexpr uint32_t return_leaders(uint32_t pending) const {
        if (!pair_gather)
            return pending;
        const uint32_t both = pending & (pending >> 1);
        if (pair_middle) {
            const uint32_t even = both & 0x15;
            return link == 0 ? even : (even & 1) | ((even & 0x14) >> 1);
        }
        return early() ? (both & 0x0a) | (pending & 1) : (both & 5) | (pending & 16);
    }
    constexpr bool follower(uint32_t k) const { return early() ? (k == 2 || k == 4) : (k & 1u); }
    constexpr bool leader(uint32_t k) const { return early() ? (k & 1u) : (k == 0 || k == 2); }
    constexpr bool forwards_partial(uint32_t k) const { return pair_inputs ? ((5 * link + k) & 1) == 0 : leader(k); }
    constexpr bool receives_partial(uint32_t k) const { return pair_inputs ? ((5 * link + k) & 1) != 0 : follower(k); }
};

// One bit per (block, peer), nibble k for block k. The first block's
// bit represents an entire scatter packet. The singleton is either 0
// or 4. Crucially, no test for packet j consults packet j-1's bits.
struct ReadyPackets {
    uint32_t pending;
    uint32_t single;
    constexpr ReadyPackets(Group group, uint32_t peers, uint32_t middle_peers = 15) :
        pending(((1u << peers) - 1) * (group.early() ? 0x01011u : 0x10101u)), single(group.early() ? 0xfu : 0xf0000u) {
        if (pair_inputs)
            pending &= ~single | (middle_peers << (group.early() ? 0 : 16));
    }

    constexpr uint32_t available(uint32_t placed) const {
        if (pair_inputs) {
            // Slots 0/2/4 on plane 1 correspond to logical leaders
            // 0/1/3. Both halves must be visible to submit the scatter.
            const uint32_t both = placed & (placed >> 4);
            return pending & (single == 15 ? ((both & 15) | ((both >> 4) & ~15u)) : both);
        }
        return pending & placed & ((placed >> 4) | single);
    }

    // Return true once all peers in this packet group have been issued.
    constexpr bool retire(uint32_t k, uint32_t bits) {
        pending &= ~bits;
        return (pending & (15u << (4 * k))) == 0;
    }
};
}  // namespace tp8
