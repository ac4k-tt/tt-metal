// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace qkv_post {
// One output row occupies two 32 B face segments in a token's head tile.
// Compute interleaved bank addresses while the projection is in flight.
template <uint32_t Rows>
struct Destinations {
    uint32_t lo[Rows], xy[Rows];

    template <class Tensor>
    inline void prepare(const Tensor& output, uint32_t tile, uint32_t head) {
#pragma GCC unroll 4
        for (uint32_t t = 0; t < Rows; ++t) {
#ifdef DRAFT_THREE_QUERIES
            // All positions of one user see the same history and block.
            // Keep slot order, placing three sets of eight heads in a tile.
            constexpr uint32_t users = Rows / 6;
            const uint32_t batch = (t / (3 * users)) * users + t % users;
            const uint32_t h = head + (t / users % 3) * 8;
            const uint64_t address = output.get_noc_addr(batch * 16 + tile) + (h / 16) * 1024 + (h % 16) * 32;
#else
            const uint64_t address = output.get_noc_addr(t * 16 + tile) + head * 32;
#endif
            lo[t] = uint32_t(address);
            xy[t] = (address >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
        }
    }
    inline void preset() const {
        static_assert(write_cmd_buf != write_reg_cmd_buf && noc_mode == DM_DEDICATED_NOC);
        // The two dedicated write command buffers target disjoint face
        // segments. All packets are non-posted. Both acks are mandatory.
        ncrisc_noc_write_set_state<false, true>(noc_index, write_cmd_buf, 0, 32, NOC_UNICAST_WRITE_VC);
        ncrisc_noc_write_set_state<false, true>(noc_index, write_reg_cmd_buf, 0, 32, NOC_UNICAST_WRITE_VC);
    }
    template <uint32_t first = 0, uint32_t n = Rows>
    inline __attribute__((always_inline)) void scatter(uint32_t src) const {
        noc_increment_nonposted_writes_issued(noc_index, 2 * n);
        noc_increment_nonposted_writes_acked(noc_index, 2 * n);
#pragma GCC unroll 24
        for (uint32_t t = first; t < first + n; ++t) {
            const uint32_t p = src + t / 16 * 1024 + t % 16 * 32;
            const uint32_t coord = xy[t];
            const uint32_t dst = lo[t];
            auto face = [&](uint32_t cmd, uint32_t off) {
                while (!noc_cmd_buf_ready(noc_index, cmd)) {
                }
                noc_cmd_buf_set_ret_addr_coordinate(noc_index, cmd, coord);
                ncrisc_noc_write_with_state<noc_mode, false, false, true, true>(noc_index, cmd, p + off, dst + off);
            };
            face(write_cmd_buf, 0);
            face(write_reg_cmd_buf, 512);
        }
    }
};
}  // namespace qkv_post
