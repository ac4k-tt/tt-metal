// SPDX-License-Identifier: Apache-2.0
#include "marks.hpp"
#include "packets.hpp"
#include "payload.hpp"
#include "return_flags.hpp"

void kernel_main() {
    constexpr uint32_t bytes = get_compile_time_arg_val(0);
    constexpr bool notify = get_compile_time_arg_val(1) != 0;
    constexpr bool shard_y = get_compile_time_arg_val(2) != 0;
    constexpr bool notify_owner = get_compile_time_arg_val(3);
    constexpr auto spec = TensorAccessorArgs<4>();
    const auto dst = TensorAccessor(spec, get_arg_val<uint32_t>(0), 2048);
    const uint32_t rank = get_arg_val<uint32_t>(1), block = get_arg_val<uint32_t>(2);
    const uint32_t gathered = get_arg_val<uint32_t>(3);
    constexpr uint32_t payload = tp8::payload(bytes);
    constexpr uint32_t live = payload;
    auto* arrivals = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(4));
    const auto remote = [](uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 255, xy >> 8, addr); };
    // The 16 upper rows alone are transferred for B8. Zero the lower faces
    // in parallel with reduction to keep tile padding deterministic.
    const uint32_t zero = get_write_ptr(4);
    if constexpr (bytes == 1024 && !shard_y) {
        for (uint32_t pos = 0; pos < bytes; pos += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zero + pos, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        for (uint32_t owner = 0; owner < 8; ++owner) {
            for (uint32_t t = 0; t < 2; ++t) {
                noc_async_write(zero, dst.get_noc_addr(20 * owner + 2 * block + t) + bytes, bytes);
            }
        }
    }
    cb_wait_front(2, 2);
    const uint32_t sum = get_read_ptr(2);
    record_clock(4);
    const uint32_t k = tp8::return_slot(rank, block);
    const uint32_t stage = tp8::return_address(get_write_ptr(4), k, payload, live);
    for (uint32_t d = 0; d < 3; ++d) {
        noc_async_write(sum, remote(get_arg_val<uint32_t>(5 + d), stage), live);
    }
    if constexpr (shard_y) {
        // Keep the local sum beside the seven disjoint Fabric destinations.
        // The next generation's remote sum needs this rank's next partial.
        // That partial cannot be sent until this program's readers finish.
        noc_async_write(sum, get_noc_addr(gathered + rank * 2 * bytes), 2 * bytes);
    }
    noc_async_write_barrier();
    // Each occupied staging slot contributes its own bit exactly once.
    for (uint32_t d = 0; d < 3; ++d) {
        noc_semaphore_inc(remote(get_arg_val<uint32_t>(5 + d), get_semaphore(3)), 1u << k);
    }
    record_clock(5);
    if constexpr (tp8::pair_gather) {
        if (tp8::Group{block / 5}.follower(k)) {
            arrivals = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        }
    }
    const auto release_sibling = [&](uint32_t value) {
        if constexpr (tp8::pair_gather) {
            if (tp8::Group{block / 5}.leader(k)) {
                const uint32_t next = get_arg_val<uint32_t>(notify ? 16 : 8);
                noc_semaphore_inc(remote(next, get_semaphore(1)), value);
            }
        }
    };
    if constexpr (notify_owner) {
        // The local slot completed at the staging barrier. Remote slots
        // arrive in any order, each with one independent bit. Post waits
        // for both 64-column blocks of the same owner, never all owners.
        uint32_t sent = 0;
        while (sent != 0xffu) {
            invalidate_l1_cache();
            uint32_t ready = (*arrivals | (1u << rank)) & ~sent;
            for (uint32_t owner = 0; owner < 8 && ready; ++owner) {
                const uint32_t bit = 1u << owner;
                if (ready & bit) {
                    if (owner != rank)
                        release_sibling(bit);
                    record_clock(9 + owner);
                    if constexpr (notify) {
                        noc_semaphore_inc(remote(get_arg_val<uint32_t>(8 + owner), get_semaphore(3)), 1);
                    }
                    sent |= bit;
                    ready ^= bit;
                }
            }
        }
    }
    if constexpr (!notify_owner) {
        noc_semaphore_wait(arrivals, 7);
    }
    if constexpr (!notify_owner)
        release_sibling(*arrivals);
    noc_semaphore_set(arrivals, 0);
    record_clock(6);
    if constexpr (!shard_y) {
        for (uint32_t owner = 0; owner < 8; ++owner) {
            const uint32_t src = owner == rank ? sum : gathered + owner * 2 * bytes;
            for (uint32_t t = 0; t < 2; ++t) {
                noc_async_write(src + t * bytes, dst.get_noc_addr(20 * owner + 2 * block + t), bytes);
            }
        }
        noc_async_write_barrier();
    }
    record_clock(7);
    if constexpr (notify && !notify_owner) {
        for (uint32_t owner = 0; owner < 8; ++owner) {
            noc_semaphore_inc(remote(get_arg_val<uint32_t>(8 + owner), get_semaphore(3)), 1);
        }
    }
    noc_async_atomic_barrier();
    record_clock(8);
    cb_pop_front(2, 2);
}
