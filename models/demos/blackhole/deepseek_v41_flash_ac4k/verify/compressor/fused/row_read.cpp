// SPDX-License-Identifier: Apache-2.0
#include "flow.h"
#include "../../l0/kernels/rope_pairs.h"

void kernel_main() {
    constexpr auto ga = TensorAccessorArgs<0>();
    constexpr auto ia = TensorAccessorArgs<ga.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<ia.next_compile_time_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto ka = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr auto la = TensorAccessorArgs<ka.next_compile_time_args_offset()>();
    const auto gc = TensorAccessor(ga, get_common_arg_val<uint32_t>(0), 2048);
    const auto gi = TensorAccessor(ia, get_common_arg_val<uint32_t>(1), 2048);
    constexpr uint32_t rows = CP_U * 6;
    const auto current = TensorAccessor(ca, get_common_arg_val<uint32_t>(2), 128);
    const auto prefix_pairs = TensorAccessor(sa, get_common_arg_val<uint32_t>(3), 128);
    const auto selector = TensorAccessor(ka, get_common_arg_val<uint32_t>(4), rows * 4);
    const auto compressed = TensorAccessor(la, get_common_arg_val<uint32_t>(5), 128);
    const uint32_t row = get_arg_val<uint32_t>(0);
    // CB0's write pointer advances after publishing two FP32 pages.
    // Use the control address recorded before any page becomes visible.
    const uint32_t mailbox = get_write_ptr(0) + 15360;
    const uint32_t mask = cp::wait(7);
    if (!cp::publish((mask >> row) & 1u)) {
        // A live group still scatters full columns. Keep this mailbox
        // reserved until every sender has finished using the row.
        if (mask != cp::issued) {
            cp::wait(1);
            cp::wait(5);
        }
        return;
    }
    // CB0 bytes 0..4095 receive x and the WiK result. With at most 16 face pairs
    // per gamma, this staging range ends before control at byte 15360.
#if CP_FOLD
    constexpr auto za = TensorAccessorArgs<la.next_compile_time_args_offset()>();
    constexpr auto ba = TensorAccessorArgs<za.next_compile_time_args_offset()>();
    constexpr auto ha = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
    constexpr auto pa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    constexpr uint32_t extra = 1;
    const uint32_t base = get_write_ptr(6);
    cb_reserve_back(0, 2);
    if (row % 6 == 0) {
        const uint32_t slot = row / 6;
        const uint32_t prior = get_write_ptr(0) + 4096;
        cp::wait(6);
        invalidate_l1_cache();
        const bool present = reinterpret_cast<cp::Word*>(get_write_ptr(0) + 15360)[2];
        if (present) {
            const auto prev = TensorAccessor(pa, get_common_arg_val<uint32_t>(9), 4096);
            for (uint32_t i = 0; i < 32; ++i) {
                const auto src = prev.get_noc_addr(i) + 2 * cp::face(slot);
                noc_async_read_one_packet(src, prior + i * 128, 64);
                noc_async_read_one_packet(src + 1024, prior + i * 128 + 64, 64);
            }
        } else {
            auto* p = reinterpret_cast<cp::Word*>(prior);
            for (uint32_t i = 0; i < 512; ++i) {
                p[i] = 0;
                p[512 + i] = 0xce6e6b28u;
            }
        }
    }
#else
    constexpr uint32_t extra = 0;
    const uint32_t base = get_write_ptr(0) + 4096;
#endif
    const uint32_t offset = cp::face(row);
    constexpr uint32_t pages = 6;
    cb_reserve_back(3, pages);
    const uint32_t coeff = get_write_ptr(3);

    // The hub mask uses six physical rows per user. VerifyL0 stores active
    // pairs contiguously. Count preceding live rows, excluding the issued bit.
    const uint32_t compact = __builtin_popcount(mask & ((1u << row) - 1));
    constexpr uint32_t phase_offset = 2048;
    const uint32_t pairs = base + phase_offset;
    auto stage = [&](const auto& tensor, uint32_t first, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t src = tensor.get_noc_addr(i);
            const uint32_t dst = base + first * 2048 + i * 128;
            noc_async_read_one_packet(src, dst, 32);
            noc_async_read_one_packet(src + 512, dst + 64, 32);
        }
    };
    stage(gc, 0, 16);
    stage(gi, 3, 4);
    cp::wait(6);
    invalidate_l1_cache();
    const auto* ctrl = reinterpret_cast<cp::Word*>(mailbox);
    const uint32_t slot = row / 6, end = ctrl[2] + row % 6 + 1;
    const uint32_t e = end / CP_RATIO - 1, rank = ctrl[3], limit = ctrl[5];
    const bool live = !limit || row % 6 < limit;
    // The rotation is at floor(p / ratio) * ratio. At an odd start
    // the predecessor belongs to this same slot, beyond the current block.
    if (live) {
        uint64_t address = current.get_noc_addr(compact);
        if constexpr (CP_RATIO == 2) {
            if ((end & 1u) == 0) {
                noc_async_read_one_packet(selector.get_noc_addr(0), pairs + 128, rows * 4);
                noc_async_read_barrier();
                invalidate_l1_cache();
                const uint32_t selected = reinterpret_cast<cp::Word*>(pairs + 128)[compact];
                address = rope_pairs::group_addr<rows>(selected, current, prefix_pairs, compressed);
            }
        }
        noc_async_read_one_packet(address, pairs, 128);
    }
    noc_async_read_barrier();
    for (uint32_t t = 0; t <= 3; t += 3) {
        const uint32_t n = t == 0 ? 32 : 8;
        const uint32_t start = base + t * 2048;
        const uint64_t dst = get_noc_addr(my_x[noc_index], my_y[noc_index], coeff + t * 2048);
        for (uint32_t i = 0; i < n; ++i) noc_async_write_one_packet(start + i * 64, dst + i * 32, 32);
    }
    invalidate_l1_cache();
    const auto* src_pairs = reinterpret_cast<cp::Word*>(pairs);
    auto* dest = reinterpret_cast<cp::Word*>(coeff);
    // One (cos,sin) with positive sine convention serves both KV and index.
    // Broadcast each BF16 component to its two adjacent channels, bit for bit.
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t bits = live ? src_pairs[i] : 0x3f80u;
        const uint32_t c = (bits & 65535u) * 65537u;
        const uint32_t s = (bits >> 16) * 65537u;
        dest[512 + i] = c;
#if CP_FOLD
        dest[512 + 32 + i] = s;
#else
        dest[1024 + i] = s;
#endif
        dest[2048 + i] = c;
        dest[2560 + i] = s;
    }
    noc_async_write_barrier();
    cb_push_back(3, pages);

    cb_reserve_back(4, 1);
    cp::wait(1);
#if CP_FOLD
    // CB4 page 0 is a token only. The key still lands at +2048.
    cb_push_back(0, 2);
#endif
    cb_push_back(4, 1);

    // The writer shares the first CB2 page address after normalization.
    // Page two holds the key. Page one is never overwritten in this call.
#if !CP_FOLD
    constexpr auto za = TensorAccessorArgs<la.next_compile_time_args_offset()>();
#endif
    const auto z = TensorAccessor(za, get_common_arg_val<uint32_t>(6), 2048);
    const uint32_t src = cp::wait(0);
#pragma GCC unroll 4
    for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t i = (j + row) % 8;
        cp::pair(src + i * 64, z.get_noc_addr(i) + offset);
    }
    noc_async_write_barrier();
    cp::signal_async(get_common_arg_val<uint32_t>(9 + extra), get_common_arg_val<uint32_t>(10 + extra), 2);

    const uint32_t long_rows = get_common_arg_val<uint32_t>(11 + extra),
                   head_rows = get_common_arg_val<uint32_t>(12 + extra);
    const bool local = e % 8 == rank && e / 8 < long_rows;
    const bool prefix = e < head_rows;
#if !CP_FOLD
    constexpr auto ba = TensorAccessorArgs<za.next_compile_time_args_offset()>();
    constexpr auto ha = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
#endif
    const auto cache = TensorAccessor(ba, get_common_arg_val<uint32_t>(7), 1088);
    const auto head = TensorAccessor(ha, get_common_arg_val<uint32_t>(8), 1088);

    cb_reserve_back(4, 1);
    cp::wait(5);
    // The four WiK column owners have populated this row of CB4 directly.
    cb_push_back(4, 1);
    cb_wait_front(5, 1);
    {
        DeviceZoneScopedN("CP_ROPE_READY");
    }
    noc_async_atomic_barrier();
    // A trimmed row still participates in the fixed handshakes above.
    // It must not append a key to either of the model's persistent slabs.
    if ((limit && row % 6 >= limit) || end % CP_RATIO || rank >= 8 || (!local && !prefix))
        return;

    DeviceZoneScopedN("CP_APPEND");
    const uint32_t packed = get_read_ptr(5);
    invalidate_l1_cache();
    // PACK produces the eight exponents followed by the face rows at +64.
    // A key owns exactly two exponent bytes and two 16-byte mantissas per
    // tile. Byte writes preserve every neighbor, including other new rows
    // in the same exponent word. Never issue an inline write to GDDR.
    auto store = [&](const auto& slab, uint32_t rows, uint32_t index, uint32_t scratch) {
        const uint32_t tile = 4 * (slot * (rows / 32) + index / 32);
        const uint32_t face = (index % 32) / 16 * 32 + index % 16;
        const uint32_t shift = 8 * (face % 4);
#pragma GCC unroll 4
        for (uint32_t col = 0; col < 4; ++col) {
            const uint32_t pair = reinterpret_cast<cp::Word*>(packed)[col / 2] >> (16 * (col % 2));
            // Match the address low bits in the now unused coefficient
            // staging area. Each store keeps its sources until the barrier.
            const uint32_t addr = scratch + col * 64;
            auto* tbl = reinterpret_cast<cp::Word*>(addr);
            tbl[face / 4] = (pair & 255u) << shift;
            tbl[face / 4 + 4] = ((pair >> 8) & 255u) << shift;
            const uint64_t dst = slab.get_noc_addr(tile + col);
            const uint32_t data = packed + 64 + col * 32;
            noc_async_write_one_packet(data, dst + 64 + 16 * face, 16);
            noc_async_write_one_packet(data + 16, dst + 64 + 16 * (face + 16), 16);
            noc_async_write_one_packet(addr + face, dst + face, 1);
            noc_async_write_one_packet(addr + face + 16, dst + face + 16, 1);
        }
    };
    if (local)
        store(cache, long_rows, e / 8, base);
    if (prefix)
        store(head, head_rows, e, base + 256);
    noc_async_write_barrier();
}
