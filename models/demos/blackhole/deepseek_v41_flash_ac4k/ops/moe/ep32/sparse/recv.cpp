// SPDX-License-Identifier: Apache-2.0
// Assign one worker to the complete local Top-6 sum for a token. Metadata is
// in source order. A worker feeds its remote queue first and its local rows last.
#include "return.hpp"
void kernel_main() {
    using namespace route_back;
    constexpr auto ys = TensorAccessorArgs<2>();
    constexpr auto rs = TensorAccessorArgs<ys.next_compile_time_args_offset()>();
    constexpr auto ms = TensorAccessorArgs<rs.next_compile_time_args_offset()>();
    const auto y = TensorAccessor(ys, get_common_arg_val<uint32_t>(ports + workers), 20480u);
    const auto rec = TensorAccessor(rs, get_common_arg_val<uint32_t>(ports + workers + 1), 64u);
    const auto meta = TensorAccessor(ms, get_common_arg_val<uint32_t>(ports + workers + 2), 64u);
    const uint32_t w = get_arg_val<uint32_t>(0), rank = get_arg_val<uint32_t>(1);
    const uint32_t credit = get_arg_val<uint32_t>(2);
    const uint32_t side = get_arg_val<uint32_t>(3) & 1;
    const uint32_t first = get_arg_val<uint32_t>(4), stride = get_arg_val<uint32_t>(5);
    const uint32_t count = get_arg_val<uint32_t>(6);
    const uint32_t self = 1u << position(rank);
    cb_reserve_back(inbox, slots * choices * part);
    cb_reserve_back(lengths, 1);
    const uint32_t dst = get_write_ptr(inbox);
    const uint32_t tmp = get_write_ptr(scratch);
    auto* info = ptr(get_write_ptr(lengths));
    const bool active = w < reducers && w < rows;
    signal(0, armed);
    uint32_t n = 0;
    for (uint32_t i = first; i < count * (rows / 2); i += stride) {
        const uint32_t owner = get_arg_val<uint32_t>(7 + i / (rows / 2)) & 255;
        const uint32_t row = (2 * i) % rows + side;
        noc_async_read_page(owner * rows + row, rec, tmp + 64 * n++);
    }
    if (active) {
        for (uint32_t j = 0; j < slots; ++j) {
            const uint32_t t = rank * rows + j * reducers + w;
            noc_async_read_page(t, rec, tmp + 64 * (n + j));
            noc_async_read_page(t, meta, tmp + 64 * (n + slots + j));
        }
    }
    noc_async_read_barrier();
    uint32_t produced = 0;
    for (uint32_t j = 0; j < n; ++j) {
        produced += ptr(tmp + j * 64)[0] != 0;
    }
    info[0] = produced;
    uint32_t needed = 0;
    if (active) {
        for (uint32_t j = 0; j < slots; ++j) {
#ifdef LOCAL_PANELS
            const auto* row = ptr(tmp + (n + j) * 64);
            const uint32_t owners = row[14], local_mask = row[15];
#else
            const uint32_t owners = mask(ptr(tmp + (n + slots + j) * 64));
            const uint32_t local_mask = owners & self;
#endif
            info[2 + j] = pop(owners);
            needed += pop(owners) - pop(local_mask);
            produced += pop(local_mask);
            uint32_t bits = 0;
            for (uint32_t k = local_mask; k; k &= k - 1) {
                const uint32_t bit = k & (0u - k);
                bits |= 1u << pop(owners & (bit - 1));
            }
            info[10 + j] = bits;
            if (!owners) {
                for (uint32_t off = 0; off < part * tile; off += MEM_ZEROS_SIZE) {
                    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + j * part * choices * tile + off, MEM_ZEROS_SIZE);
                }
            }
        }
    }
    info[1] = produced;
    cb_push_back(lengths, 1);
    if (w < 32 && w != rank) {
        wait(credit);
        noc_semaphore_inc(get_noc_addr(credit), 0xffffffffu);
        noc_async_atomic_barrier();
        signal(0, peers);
    }
    for (uint32_t j = 0; j < n + (active ? slots : 0); ++j) {
        auto* item = ptr(tmp + j * 64);
        const uint32_t hits = item[0];
        if (!hits) {
            continue;
        }
#ifdef LOCAL_PANELS
        uint32_t groups = j < n ? self : item[15];
#else
        uint32_t groups = self;
#endif
        for (; groups; groups &= groups - 1) {
            const uint32_t bit = groups & (0u - groups);
            cb_reserve_back(scales, 1);
            cb_reserve_back(source, choices * part);
            auto* wt = ptr(get_write_ptr(scales));
            const uint32_t addr = get_write_ptr(source);
            uint32_t k = 0;
            for (uint32_t i = 0; i < hits; ++i) {
#ifdef LOCAL_PANELS
                if ((1u << ((item[13] >> (5 * i)) & 31u)) != bit) {
                    continue;
                }
#else
                (void)bit;
#endif
                wt[1 + k] = item[7 + i];
                noc_async_read(y.get_noc_addr(item[i + 1]), addr + k * part * tile, part * tile);
                ++k;
            }
            wt[0] = k;
            noc_async_read_barrier();
            cb_push_back(scales, 1);
            cb_push_back(source, choices * part);
        }
    }
    if (active) {
        noc_async_read_barrier();
        wait(get_semaphore(received), needed * halves);
        wait(get_semaphore(local_ready));
        cb_push_back(inbox, slots * choices * part);
    }
    noc_async_atomic_barrier();
}
