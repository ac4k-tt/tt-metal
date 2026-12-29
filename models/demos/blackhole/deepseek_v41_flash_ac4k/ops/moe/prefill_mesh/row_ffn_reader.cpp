// SPDX-License-Identifier: Apache-2.0
#include "row_ffn.hpp"

using namespace ffn_row;

void kernel_main() {
    constexpr auto xs = TensorAccessorArgs<3>();
    constexpr auto cs = TensorAccessorArgs<xs.next_compile_time_args_offset()>();
    constexpr auto is = TensorAccessorArgs<cs.next_compile_time_args_offset()>();
    constexpr auto os = TensorAccessorArgs<is.next_compile_time_args_offset()>();
    constexpr auto gs = TensorAccessorArgs<os.next_compile_time_args_offset()>();
#ifdef PIPE_WEIGHTS
    constexpr auto ds = TensorAccessorArgs<gs.next_compile_time_args_offset()>();
#endif
    const auto x = TensorAccessor(xs, get_common_arg_val<uint32_t>(0), 2048u);
    const auto counts = TensorAccessor(cs, get_common_arg_val<uint32_t>(1), 1536u);
    const auto ids = TensorAccessor(is, get_common_arg_val<uint32_t>(2), 384u);
    const auto offsets = TensorAccessor(os, get_common_arg_val<uint32_t>(3), 1536u);
    const auto gate_up = TensorAccessor(gs, get_common_arg_val<uint32_t>(4), fp4);
#ifdef PIPE_WEIGHTS
    const auto down = TensorAccessor(ds, get_common_arg_val<uint32_t>(5), fp4);
#endif
    const uint32_t col = get_arg_val<uint32_t>(0), row = get_arg_val<uint32_t>(1);
    cb_reserve_back(info_cb, 1);
    const uint32_t info = get_write_ptr(info_cb);
    constexpr uint32_t schedule = ((16 + 3 * jobs + 15) / 16) * 64;
    const uint32_t cnt = info + schedule, idx = cnt + 1536, reg = idx + 384;
    noc_async_read(counts.get_noc_addr(0), cnt, 1536);
    noc_async_read(ids.get_noc_addr(0), idx, 384);
    noc_async_read(offsets.get_noc_addr(0), reg, 1536);
    noc_async_read_barrier();

    // Keep the 160 and 9 reduction tiles in their original order.
    const Words list = words(info);
    uint32_t issued = 0, tiles = 0;
    auto append = [&](uint32_t e, uint32_t gid, uint32_t rows, uint32_t start) {
        const uint32_t len = rows - start < max_rows ? rows - start : max_rows;
        const uint32_t p = 16 + 3 * issued;
        list[p] = len;
        list[p + 1] = words(reg)[gid] + start;
        list[p + 2] = e;
        ++issued;
        tiles += (len + 31) / 32;
    };
    // A chain uses up to REUSE consecutive windows with the same weights.
    // Limit chain length so a single hot expert can still run on many rows.
    uint32_t cost[groups] = {}, assigned[groups] = {};
#ifdef REUSE
    constexpr uint32_t chain = REUSE;
#else
    constexpr uint32_t chain = 1;
#endif
    // Stable buckets let every RISC build the same schedule from counts
    // alone. Place experts with 4+, 3 and 2 windows before the single
    // windows, then order the latter by the number of live tile rows.
    uint8_t head[7] = {96, 96, 96, 96, 96, 96, 96};
    uint8_t link[96];
    for (uint32_t e = 96; e-- > 0;) {
        const uint32_t n = words(cnt)[words(idx)[e]];
        if (n) {
            const uint32_t bin = n > 3 * max_rows ? 0 : (n > 2 * max_rows ? 1 : (n > max_rows ? 2 : 6 - (n - 1) / 32));
            link[e] = head[bin];
            head[bin] = e;
        }
    }
    uint32_t bin = 0;
    for (uint32_t e = head[0]; bin < 7;) {
        if (e == 96) {
            if (++bin < 7) {
                e = head[bin];
            }
            continue;
        }
        // Charge for one weight load per chain, two units per window
        // and one per active tile row. The least busy row gets the chain.
        constexpr uint32_t weight_cost = 2;
        const uint32_t gid = words(idx)[e];
        const uint32_t rows = words(cnt)[gid];
        const uint32_t windows = (rows + max_rows - 1) / max_rows;
        for (uint32_t b = 0; b < windows; b += chain) {
            const uint32_t n = windows - b < chain ? windows - b : chain;
            uint32_t best = 0, lowest = 0xffffffffu;
            // Each row holds ceil(total_windows / groups) + REUSE entries,
            // so at least one row always has capacity for the next chain.
            for (uint32_t g = 0; g < groups; ++g) {
                if (cost[g] < lowest && assigned[g] + n <= jobs) {
                    best = g;
                    lowest = cost[g];
                }
            }
            const uint32_t left = (rows + 31) / 32 - b * length;
            assigned[best] += n;
            cost[best] += weight_cost + 2 * n + (left < n * length ? left : n * length);
            if (best == row) {
                for (uint32_t j = 0; j < n; ++j) {
                    append(e, gid, rows, (b + j) * max_rows);
                }
            }
        }
        e = link[e];
    }
    list[0] = issued;
    if (col >= width) {
        uint32_t strips = 3 * tiles;
        for (uint32_t i = col - width; i < issued; i += helpers) {
            strips += task(list, i).tiles();
        }
        list[1] = strips;
    }
    cb_push_back(info_cb, 1);

    if (col >= width) {
        for (uint32_t i = 0; i < issued; ++i) {
            const Job j = task(list, i);
            const uint32_t rows = get_write_ptr(14);
            for (uint32_t r = 0; r < j.tiles(); ++r) {
                noc_async_read(x.get_noc_addr(j.offset / 32 + r), rows + 2048 * r, 2048);
            }
            noc_async_read_barrier();
            for (uint32_t b = first_block(i, col - width); b < blocks; b += helpers) {
                for (uint32_t m = 0; m < j.tiles(); ++m) {
                    cb_reserve_back(rm_cb, k_block);
                    const uint32_t buf = get_write_ptr(rm_cb);
                    const uint32_t left = j.count - m * 32;
                    for (uint32_t r = 0; r < 32 && r < left; ++r) {
                        const uint32_t rid = *words(rows + (m * 32 + r) * 64);
#ifdef SPREAD_LONG
                        const uint32_t slot = rid % 1024, plane = rid / 1024;
                        const uint32_t owner = (slot < 160 ? 100 : plane * 20) + b * 2;
                        const uint32_t pos = slot < 160 ? plane * 160 + slot : (slot >= 864 ? slot - 864 : slot);
                        const uint32_t addr = get_common_arg_val<uint32_t>(6) + pos * 512;
#else
#ifdef DISTRIBUTE_X
                        constexpr uint32_t shard = 256;
#else
                        constexpr uint32_t shard = 1024;
#endif
                        const uint32_t owner = (rid / shard) * 20 + b * 2;
                        const uint32_t addr = get_common_arg_val<uint32_t>(6) + (rid % shard) * 512;
#endif
                        for (uint32_t h = 0; h < 2; ++h) {
                            const uint32_t xy = get_common_arg_val<uint32_t>(7 + owner + h);
                            noc_async_read(get_noc_addr(xy & 255, xy >> 8, addr), buf + r * 1024 + h * 512, 512);
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(rm_cb, k_block);
                }
            }
        }
        return;
    }

    for (uint32_t i = 0; i < issued; ++i) {
        const uint32_t e = task(list, i).local_id;
#ifdef PIPE_WEIGHTS
        // The two halves occupy the original 160-tile ring. Each half
        // matches four full DRAM bursts and five compute K blocks. The
        // first half of the next expert may refill while K=80..159 of
        // this one is still in use. Repeated windows reuse both halves.
        const bool same = i && task(list, i - 1).local_id == e;
        for (uint32_t half = 0; half < 2; ++half) {
            cb_reserve_back(gate_cb, 80);
            cb_reserve_back(up_cb, 80);
            if (!same) {
                const uint32_t gu = (e * width + col) * 40 * 8 + 4 * half;
                const uint32_t g = get_write_ptr(gate_cb), u = get_write_ptr(up_cb);
                for (uint32_t t = 0; t < 4; ++t) {
                    const uint32_t lane = (t + col + row) & 3;
                    noc_async_read(gate_up.get_noc_addr(gu + lane), g + lane * 20 * fp4, 20 * fp4);
                    noc_async_read(gate_up.get_noc_addr(gu + 20 * 8 + lane), u + lane * 20 * fp4, 20 * fp4);
                }
            }
            if (!same) {
                noc_async_read_barrier();
            }
            cb_push_back(gate_cb, 80);
            cb_push_back(up_cb, 80);
        }
        if (same) {
            cb_reserve_back(down_cb, 200);
            cb_push_back(down_cb, 200);
            continue;
        }
        cb_reserve_back(down_cb, 200);
        if (col < 8) {
            const uint32_t buf = get_write_ptr(down_cb);
            for (uint32_t k = 0; k < width; ++k) {
                for (uint32_t part = 0; part < 5; ++part) {
                    const uint32_t page = ((e * 5 + part) * width + k) * 32 + col;
                    noc_async_read(down.get_noc_addr(page), buf + (k * columns + 4 * part) * fp4, 4 * fp4);
                }
            }
            noc_async_read_barrier();
        }
        cb_push_back(down_cb, 200);
#else
        cb_reserve_back(gate_cb, 160);
        cb_reserve_back(up_cb, 160);
        const uint32_t gu = (e * width + col) * 40 * 8;
        const uint32_t g = get_write_ptr(gate_cb), u = get_write_ptr(up_cb);
        constexpr uint32_t banks = 8;
        for (uint32_t t = 0; t < banks; ++t) {
            const uint32_t bank = (t + col + row) & 7;
            noc_async_read(gate_up.get_noc_addr(gu + bank), g + bank * 20 * fp4, 20 * fp4);
            noc_async_read(gate_up.get_noc_addr(gu + 20 * 8 + bank), u + bank * 20 * fp4, 20 * fp4);
        }
        noc_async_read_barrier();
        cb_push_back(gate_cb, 160);
        cb_push_back(up_cb, 160);
#endif
    }
}
