// SPDX-License-Identifier: Apache-2.0
#include "pipeline_projection.h"

using namespace qkv_post;

inline void write_norm(uint32_t kv) {
    constexpr auto input = TensorAccessorArgs<l1.next_compile_time_args_offset()>();
    constexpr bool in_dram = get_compile_time_arg_val(input.next_compile_time_args_offset());
    const auto x = TensorAccessor(input, arg(INPUT), 2048);
    const uint32_t t = qkv_post::job_arg<0>();
    const auto out = TensorAccessor(l1, arg(QR), 2048);
    constexpr bool early = !in_dram && !get_compile_time_arg_val(1);
    if constexpr (early) {
        qkv_norm::gather<false>(x, t, kv);
    }
    cb_wait_front(2, 1);
    const bool active = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(2));
    uint32_t src = MEM_ZEROS_BASE;
    if (active) {
        auto row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(2))[1];
        if constexpr (!early)
            qkv_norm::gather<in_dram>(x, row, kv);
        cb_wait_front(4, 2);
        src = get_read_ptr(4);
    }
    const uint32_t count = in_dram ? 40 : 20;
    auto write = [&](uint32_t start, uint32_t end) {
        if (!active && !clear_inactive)
            return;
#pragma GCC unroll 4
        for (uint32_t j = start; j < end; ++j) {
            const uint64_t dst = out.get_noc_addr(j) + qkv_norm::offset(t);
            const uint32_t p = src + (active ? j * 64 : 0);
            noc_async_write_one_packet(p, dst, 32);
            noc_async_write_one_packet(p + 32, dst + 512, 32);
        }
        noc_async_write_barrier();
    };
    // NoC0 already publishes the rotated KV head. Preserve both the
    // CB4 fence above and the two relay workers below, but do not
    // duplicate the unrotated K in an unused L1 buffer.
    if (!kv)
        write(0, 10);
    const bool run = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(2))[2];
    auto signal = [&](uint32_t signal) {
        constexpr uint32_t idx = RELAY_XY;
        for (uint32_t i = 0; i < 2; ++i) {
            const auto x = get_common_arg_val<uint32_t>(idx + 2 * i);
            const auto y = get_common_arg_val<uint32_t>(idx + 2 * i + 1);
            noc_semaphore_inc(get_noc_addr(x, y, signal), 1);
        }
    };
    // Relay the first 320 columns as soon as all slot rows have been
    // written or cleared. The second signal fences both data movers.
    if (run && !kv)
        signal(get_semaphore(4));
    if (!kv) {
        write(10, count);
        if (!in_dram)
            cb_wait_front(2, 2);
        {
            DeviceZoneScopedN("QKV_QR_READY");
        }
        if (run)
            signal(get_semaphore(5));
    }
    noc_async_atomic_barrier();
    if (!run || !kv || t >= 2)
        return;
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4)), rows);
    // No CB0 consumer remains on this producer. Use its storage as a
    // stripe buffer at the same CB offset as the projection workers.
    for (uint32_t stripe = 0; stripe < 4; ++stripe) {
        if (stripe == 1)
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), rows);
        const auto source = TensorAccessor(l1, arg(QR), 2048);
        const uint32_t page = rows <= 12 ? 1024 : 2048;
        const uint32_t offset = stripe * 10, start = get_read_ptr(0) + offset * page;
        for (uint32_t i = 0; i < 10; ++i) {
            noc_async_read_one_packet(source.get_noc_addr(offset + i), start + i * page, page);
        }
        noc_async_read_barrier();
        const uint32_t flag = get_semaphore(stripe);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag), 1);
        {
            const uint32_t r = t;
            const uint32_t x = arg(CORNERS + 2 * r), y = arg(CORNERS + 2 * r + 1);
            constexpr uint32_t width = 4;
            auto rect = [&](uint32_t addr) { return get_noc_multicast_addr(x + width - 1, y + 8, x, y, addr); };
            noc_async_write_multicast(start, rect(start), 10 * page, width * 9);
            noc_semaphore_set_multicast(flag, rect(flag), width * 9);
        }
    }
    noc_async_write_barrier();
}

void kernel_main() {
    const uint32_t role = qkv_post::job_arg<1>();
    if (!role) {
        consume_activations();
        return;
    }
    if (role >= 2)
        write_norm(role & 1);
}
