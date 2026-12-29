// SPDX-License-Identifier: Apache-2.0
#include "router_r_input.h"
#include "router_r_weight.h"
#include "router_distributed_topk.h"

static inline void read_tail_chunks(uint32_t bank, uint32_t weight_offset) {
    constexpr uint32_t chunk = ROUTER_R_TAIL_CHUNK_TILES, tiles = route_weight::panel_tiles;
    constexpr uint32_t count = (tiles + chunk - 1) / chunk;
    cb_reserve_back(1, tiles);
    // The CB holds whole, aligned panels; its final reservation is contiguous.
    const uint32_t base = get_write_ptr(1);
    {
        reset_noc_trid_barrier_counter(((1u << count) - 1) << 1);
        for (uint32_t first = 0; first < tiles; first += chunk) {
            const uint32_t n = tiles - first < chunk ? tiles - first : chunk;
            const uint32_t offset = first * route_weight::tile_bytes;
            noc_async_read_set_trid(first / chunk + 1);
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, weight_offset + offset),
                base + offset,
                n * route_weight::tile_bytes);
        }
        noc_async_read_set_trid(0);
        for (uint32_t tag = 1; tag < count; ++tag) {
            noc_async_read_barrier_with_trid(tag);
            cb_push_back(1, chunk);
        }
        noc_async_read_barrier_with_trid(count);
    }
    cb_push_back(1, tiles - (count - 1) * chunk);
}

#include "../moe_verify_rows.h"

#if defined(ROUTER_WEIGHT_READY) && defined(MOE_WINDOW_ARG)
// The two R workers share one bank and one stripe of expert columns. Each owns
// two alternating panels. CB1 has space for all four at the same addresses on
// both workers. Neither a remote write nor a local read ever wraps this buffer.
static inline void read_paired_panels(uint32_t bank, uint32_t group, uint32_t weight) {
    constexpr uint32_t tiles = route_weight::panel_tiles, bytes = route_weight::panel_bytes;
    constexpr uint32_t peer_arg = route_projection::k_slice_arg + 1;
    constexpr uint32_t panels = route_projection::panels;
    static_assert(panels == 4 && tiles == 20 && bytes == 40960);
#ifdef MOE_WINDOW_INDEX
    constexpr uint32_t parity = MOE_WINDOW_INDEX;
#else
    constexpr uint32_t parity = 0;
#endif
    static_assert(parity < 2);
    const uint32_t x = get_arg_val<uint32_t>(peer_arg), y = get_arg_val<uint32_t>(peer_arg + 1);
    const uint32_t ready = get_semaphore(ROUTER_WEIGHT_READY);
    auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready);
    cb_reserve_back(1, panels * tiles);
    const uint32_t base = get_write_ptr(1);

    // Prefetch both owned panels before waiting for either. The final ID switch
    // orders command issue before the transaction-specific completion checks.
    reset_noc_trid_barrier_counter((1u << 1) | (1u << 2));
    for (uint32_t i = 0; i < panels / 2; ++i) {
        const uint32_t panel = i * 2 + parity;
        const uint32_t col = group + panel * route_projection::rows;
        noc_async_read_set_trid(i + 1);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, weight + col * bytes), base + panel * bytes, bytes);
    }
    noc_async_read_set_trid(0);
    for (uint32_t i = 0; i < panels / 2; ++i) {
        const uint32_t local = base + (i * 2 + parity) * bytes;
        noc_async_read_barrier_with_trid(i + 1);
        noc_async_write(local, get_noc_addr(x, y, local), bytes);
        if constexpr (parity == 0) {
            cb_push_back(1, tiles);
        }
        // Both sides publish a completed copy before waiting. The lower worker
        // can already compute panel 2*i. The upper worker needs its peer first.
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, ready), 1);
        noc_semaphore_wait_min(arrived, i + 1);
        if constexpr (parity == 1) {
            cb_push_back(1, tiles);
        }
        cb_push_back(1, tiles);
    }
    noc_async_atomic_barrier();
}
#endif

void kernel_main() {
#ifdef MOE_WINDOW_ARG
    if (!moe_verify::window().count) return;
#endif

    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t group = get_arg_val<uint32_t>(1);
    const uint32_t weight = get_arg_val<uint32_t>(3);
#if defined(ROUTER_WEIGHT_READY) && defined(MOE_WINDOW_ARG)
    // Use this chip's live rows, not global EP activity. If the second window
    // is empty locally its R workers have already returned and cannot signal.
    const auto* windows =
        reinterpret_cast<const volatile tt_l1_ptr moe_verify::Window*>(get_common_arg_val<uint32_t>(MOE_WINDOW_ARG));
    if (windows[0].count && windows[1].count) {
        read_paired_panels(bank, group, weight);
        if (route_projection::is_topk_helper(group)) {
            route_distributed::projection_helper(bank, group);
        }
        return;
    }
#endif
    const uint32_t read_tiles = route_weight::dual_read(bank) ? route_weight::half_tiles : route_weight::panel_tiles;
    const uint32_t read_bytes = read_tiles * route_weight::tile_bytes;
    // Reserve outside the timing scope so R_W_BURST is DRAM issue-to-barrier,
    // independent of upstream compute backpressure and the optional X copy.
    for (uint32_t col = group; col < 12; col += route_projection::rows) {
        if (col >= route_projection::first_tail) {
            read_tail_chunks(bank, weight + col * route_weight::panel_bytes);
            continue;
        }
        cb_reserve_back(1, read_tiles);
        {
            const auto src = get_noc_addr_from_bank_id<true>(bank, weight + col * route_weight::panel_bytes);
            noc_async_read(src, get_write_ptr(1), read_bytes);
            noc_async_read_barrier();
        }
        cb_push_back(1, read_tiles);
    }
    if (route_projection::is_topk_helper(group)) {
        route_distributed::projection_helper(bank, group);
    }
}
