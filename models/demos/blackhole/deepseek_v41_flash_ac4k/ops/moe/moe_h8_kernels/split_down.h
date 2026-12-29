// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "splitk_link.h"

namespace splitk {

// Host runtime arguments [84,100) are the physical (x,y) pairs of the
// eight Down helpers. B and H in one logical column share a DRAM bank.
constexpr uint32_t helper_xy_arg = 84;
constexpr uint32_t helper_ready_sem = 2;
constexpr uint32_t down_group_tiles = 4;
constexpr uint32_t down_groups = output_tiles / down_group_tiles;
constexpr uint32_t down_read_panels[] = {2, 4, 3};
constexpr uint32_t down_prefixes = sizeof(down_read_panels) / sizeof(down_read_panels[0]);

inline uint64_t helper_address(uint32_t bank, uint32_t address) {
    const uint32_t arg = helper_xy_arg + 2 * bank;
    return get_noc_addr(get_arg_val<uint32_t>(arg), get_arg_val<uint32_t>(arg + 1), address);
}

// The two live BF16 faces start at byte offsets 0 and 512 in the 32x32 tile.
// Blackhole commits writes in address order within each of four independent
// 16-byte streams. A single packet has a trailing word in each stream.
constexpr uint32_t noc_streams = 4;
constexpr uint32_t stream_stride = 16;
constexpr uint32_t flit_bytes = noc_streams * stream_stride;
constexpr uint32_t panel_marker = 0x63544231;

inline uint32_t marker_offset(uint32_t rows) {
    const uint32_t payload_end = 512 + rows * 32;
    return (payload_end + flit_bytes - 1) & ~(flit_bytes - 1);
}

inline uint32_t mark_panel(uint32_t tile, uint32_t rows) {
    const uint32_t tail = marker_offset(rows);
    auto* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + tail);
    for (uint32_t stream = 0; stream < noc_streams; ++stream) {
        flags[stream * stream_stride / sizeof(uint32_t)] = panel_marker;
    }
    return tail + (noc_streams - 1) * stream_stride + sizeof(uint32_t);
}

inline void send_marked_panel(uint32_t src, uint32_t dst, uint32_t rows) {
    const uint32_t packet_bytes = mark_panel(src, rows);
    for (uint32_t bank = 0; bank < banks; ++bank) {
        noc_async_write_one_packet(src, get_noc_addr(bx(bank), by(bank), dst), packet_bytes);
        noc_async_write_one_packet(src, helper_address(bank, dst), packet_bytes);
    }
    noc_async_write_barrier();
}

inline void receive_split_activations(uint32_t rows) {
    // All nine pages were reserved and initialized before their first use.
    // Return each tile in K order and clear every marker for the next replay.
    const uint32_t first_tail = get_write_ptr(cb_activation) + marker_offset(rows);
    for (uint32_t panel = 0; panel < columns; ++panel) {
        auto* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(first_tail + panel * bf16_bytes);
        for (uint32_t stream = 0; stream < noc_streams; ++stream) {
            noc_semaphore_wait(flags + stream * stream_stride / sizeof(uint32_t), panel_marker);
        }
        for (uint32_t stream = 0; stream < noc_streams; ++stream) {
            noc_semaphore_set(flags + stream * stream_stride / sizeof(uint32_t), 0);
        }
        cb_push_back(cb_activation, 1);
    }
}

}  // namespace splitk
