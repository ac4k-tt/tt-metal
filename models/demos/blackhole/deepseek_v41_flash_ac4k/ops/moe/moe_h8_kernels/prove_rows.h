// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "share_rows.h"

namespace splitk {
// IDs, 48 aligned prefixes, 2 complete BF16 vectors and an aligned result slot.
constexpr uint32_t ids_bytes = owner_rows * 32;
constexpr uint32_t aliases_bytes = owner_rows * 32;
constexpr uint32_t row_bytes = 10240;
constexpr uint32_t proof_space = ids_bytes + aliases_bytes + 2 * row_bytes + 32;
constexpr uint32_t coord_arg = 12;
constexpr uint32_t helper_coordinates = coord_arg + 2;

inline bool same_row(const volatile uint32_t* a, const volatile uint32_t* b) {
    for (uint32_t base = 0; base < row_bytes/4; base += 8) {
        uint32_t different = 0;
#pragma GCC unroll 8
        for (uint32_t k = 0; k < 8; ++k) different |= a[base+k] ^ b[base+k];
        if (different) return false;
    }
    return true;
}

template <typename Tensor>
inline uint32_t prove_rows(const Tensor& x, uint64_t live, uint32_t scratch) {
    const uint32_t helper = get_arg_val<uint32_t>(10), aliases = get_arg_val<uint32_t>(11);
    const uint32_t cx = get_arg_val<uint32_t>(coord_arg), cy = get_arg_val<uint32_t>(coord_arg+1);
    const uint32_t ready = get_semaphore(0), release = get_semaphore(1);
    const uint32_t prefix = scratch + ids_bytes, own = prefix + aliases_bytes, candidate = own + row_bytes;
    const uint32_t pub = candidate + row_bytes;
    if (helper < owner_rows) {
        uint32_t canonical = helper;
        if ((live >> helper) & 1) {
            for (uint32_t i = 0; i <= helper; ++i) {
                if ((live >> i) & 1) noc_async_read(x.get_noc_addr(i), prefix + i*32, 32);
            }
            noc_async_read_barrier();
            auto* probes = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(prefix);
            auto compatible = [&](uint32_t i) {
                return probes[i*8] == probes[helper*8] && probes[i*8+1] == probes[helper*8+1];
            };
            bool loaded = false;
            for (uint32_t i = 0; i < helper; ++i) {
                if (!((live >> i) & 1) || !compatible(i)) continue;
                if (!loaded) {
                    noc_async_read(x.get_noc_addr(helper), own, row_bytes);
                    loaded = true;
                }
                noc_async_read(x.get_noc_addr(i), candidate, row_bytes);
                noc_async_read_barrier();
                if (same_row(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(own),
                             reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(candidate))) {
                    canonical = i;
                    break;
                }
            }
        }
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pub) = canonical;
        noc_async_write(pub, get_noc_addr(cx, cy, aliases + helper*32), 32);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(cx, cy, ready), 1);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release), 1);
    } else {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), owner_rows);
        for (uint32_t i = 0; i < owner_rows; ++i) {
            const uint32_t pos = helper_coordinates+i*2;
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(pos), get_arg_val<uint32_t>(pos+1), release), 1);
        }
        noc_async_atomic_barrier();
    }
    noc_async_read(get_noc_addr(cx, cy, aliases), prefix, aliases_bytes);
    noc_async_read_barrier();
    return prefix;
}
}  // namespace splitk
