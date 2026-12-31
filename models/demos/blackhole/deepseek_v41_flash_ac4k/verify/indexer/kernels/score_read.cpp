// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "score_lanes.h"
#include "row_extent.h"

void kernel_main() {
    constexpr uint32_t gate_bytes = 512;
    constexpr uint32_t face_bytes = gate_bytes == 512 ? 256 : 512;
    constexpr uint32_t W = get_compile_time_arg_val(0), group = get_compile_time_arg_val(1);
    constexpr uint32_t per_user = get_compile_time_arg_val(2), ratio = get_compile_time_arg_val(3);
    constexpr auto q_arg = TensorAccessorArgs<4>();
    constexpr auto k_arg = TensorAccessorArgs<q_arg.next_compile_time_args_offset()>();
    constexpr auto g_arg = TensorAccessorArgs<k_arg.next_compile_time_args_offset()>();
    constexpr auto c_arg = TensorAccessorArgs<g_arg.next_compile_time_args_offset()>();
    const auto k = TensorAccessor(k_arg, get_common_arg_val<uint32_t>(1), 1088);
    const auto ctrl = TensorAccessor(c_arg, get_common_arg_val<uint32_t>(3), 32);
    const uint32_t slot = get_arg_val<uint32_t>(0), local_lane = get_arg_val<uint32_t>(1);
    const uint32_t mailbox = get_write_ptr(5);
    for (uint32_t j = 0; j < BALANCE_SLOTS; ++j) noc_async_read_one_packet(ctrl.get_noc_addr(j), mailbox + 64 * j, 32);
    const uint32_t raw = get_write_ptr(3), wt = get_write_ptr(2);
    for (uint32_t j = 0; j < 6 * gate_bytes; j += MEM_ZEROS_SIZE) {
        const uint32_t left = 6 * gate_bytes - j;
        noc_async_write(MEM_ZEROS_BASE, get_noc_addr(wt + j), left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    auto* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox);
    uint32_t groups[BALANCE_SLOTS];
    constexpr uint32_t units = 1;
    constexpr uint32_t grain = group * 32 / units;
    for (uint32_t j = 0; j < BALANCE_SLOTS; ++j) {
        auto* in = meta + 16 * j;
        const uint32_t length = (in[2] + indexer::visible_rows(in)) / ratio;
        const uint32_t entries = in[0] && in[1] && length > 512 ? (length + 7 - in[3]) / 8 : 0;
        groups[j] = ((entries < W ? entries : W) + grain - 1) / grain;
    }
    // The final physical partition can be short. Only the real workers
    // can deliver key columns, query copies and score credits.
    constexpr uint32_t total_workers = BALANCE_SLOTS * per_user;
    const uint32_t worker = slot * per_user + local_lane;
    const auto a = indexer::assign<BALANCE_SLOTS, total_workers>(groups, worker);
    const uint32_t u = a.user, lane = a.index, workers = a.workers;
    const uint32_t live = indexer::visible_rows(meta + 16 * u);
    for (uint32_t j = 0; j < 4; ++j) meta[j] = meta[16 * u + j];
    meta[5] = u;
    meta[6] = lane;
    meta[7] = workers;
    const uint32_t n = meta[0] ? meta[1] : 0, end = (meta[2] + live) / ratio;
    const uint32_t rank = meta[3];
    const uint32_t tiles = n && end > 512 ? ((end + 7 - rank) / 8 + 31) / 32 : 0;
    const uint32_t size = tiles < W / 32 ? tiles : W / 32;
    const uint32_t count = (size + group - 1) / group;
    const uint32_t iters = (count + workers - 1 - lane) / workers;
    meta[0] = iters;
    meta[1] = n;
    meta[2] = indexer::score_span(meta[2], live < n ? live : 0);
    meta[4] = size;
    // The BRISC now fills the diagonal of CB2. Its first read of this
    // mailbox must follow the zeroing of every off-diagonal element.
    noc_async_write_barrier();
    cb_push_back(5, 1);
    if (!iters) {
        noc_async_write_barrier();
        return;
    }
    // Interleave global columns across workers. Neighbouring workers finish a
    // whole TopK chunk before they move on to the following stripe.
    constexpr uint32_t live_limit = BULK_KEYS;
    constexpr uint32_t window = live_limit < 4 ? live_limit : 4;
    const uint32_t ring = get_write_ptr(1);
    [[maybe_unused]] constexpr auto first = [](uint32_t tx) { return tx; };
    [[maybe_unused]] constexpr auto span = [](uint32_t) { return 1u; };
    auto read_block = [&](uint32_t tx, uint32_t pending = 0) {
        const uint32_t i = first(tx);
        const uint32_t ct = (i * workers + lane) * group;
        cb_reserve_back(1, 4 * group * (pending + span(tx)));
        const uint32_t base = ring + (i % live_limit) * 4 * group * 1088;
        noc_async_read_set_trid(1 + tx % window);
        static_assert(group == 4);
        // Tiles j and j+2 are consecutive in the same GDDR bank. Read
        // 2,176 B at once. In each dimension the FPU now sees 0,2,1,3.
        // A ragged final group must never read past the supplied slab.
        const uint32_t begin = (u * (W / 32) + ct) * 4;
        const uint32_t columns = size - ct;
        constexpr uint32_t stride = 2;
        for (uint32_t v = 0; v < 8; ++v) {
            const uint32_t z = (v + lane) % 8;
            const uint32_t j = z / 4, d = z % 4;
            if (j < columns) {
                const uint32_t single = j + 2 < columns ? 2176 : 1088;
                const uint32_t bytes = single;
                const uint32_t dest = base + (d * 4 + stride * j) * 1088;
                noc_async_read_one_packet(k.get_noc_addr(begin + z), dest, bytes);
            }
        }
    };
    auto retire_at = [&](uint32_t i) {};
    auto supply = [&](uint32_t begin, uint32_t end) {
        // An uncommitted read owns the corresponding ring slot until it
        // has retired. Never block for space with an unpublished group.
        uint32_t send = begin;
        for (uint32_t retire = begin; retire < end; ++retire) {
            while (send < end && send - retire < window &&
                   (send == retire || cb_pages_reservable_at_back(1, 4 * group * (first(send + 1) - first(retire))))) {
                read_block(send, first(send) - first(retire));
                ++send;
            }
            noc_async_read_barrier_with_trid(1 + retire % window);
            retire_at(first(retire));
            cb_push_back(1, 4 * group * span(retire));
        }
        noc_async_read_set_trid(0);
        noc_async_read_barrier();
    };
    constexpr uint32_t key_signal = 1;
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), key_signal);
    // Issue new reads as old ones retire, regardless of query readiness.
    // Waiting on a full CB is safe only after all outstanding reads have
    // been published. The other data mover feeds Q and G independently.
    supply(0, iters);
}
