// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "score_layout.h"
#include "row_extent.h"
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "query_inputs.h"

#if defined(USE_BLOCKS)
// The upper half of a contiguous row starts just 32 bytes after the
// lower half. A tiled column has one full face between those starts.
template <uint32_t face_bytes>
inline void mask_column(uint32_t off, uint32_t keep) {
    if (keep != 0xffffffff) {
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(off);
        // Replace two BF16 scores per write. Avoid a 32-step
        // branch loop for the sparse mixed bitmap words.
#pragma GCC unroll 16
        for (uint32_t word = 0; word < 16; ++word) {
            const uint32_t lo = 0u - ((keep >> (word * 2)) & 1);
            const uint32_t hi = 0u - ((keep >> (word * 2 + 1)) & 1);
            const uint32_t valid = (lo & 0xffffu) | (hi << 16);
            const uint32_t idx = word < 8 ? word : word - 8 + face_bytes / 4;
            p[idx] = (p[idx] & valid) | (0xff80ff80 & ~valid);
        }
    }
}
#endif

// Projection reuse appends this writer's compile-time and common
// arguments to the existing WiQ reader. Dedicated writers start at 0.
template <uint32_t ct_base, uint32_t common>
inline void write_scores() {
    constexpr uint32_t gate_bytes = 512;
    constexpr uint32_t face_bytes = gate_bytes == 512 ? 256 : 512;
    constexpr uint32_t W = get_compile_time_arg_val(ct_base + 0), group = get_compile_time_arg_val(ct_base + 1);
    constexpr uint32_t ratio = get_compile_time_arg_val(ct_base + 3);
    cb_wait_front(5, 1);
    auto* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(5));
    uint32_t u;
    const uint32_t dest_base = get_write_ptr(8);
    const uint32_t flags = get_common_arg_val<uint32_t>(common + 2);
    auto target = [&](uint32_t r, uint32_t addr) {
        const uint32_t xy = get_common_arg_val<uint32_t>(common + 4 + 6 * u + r);
        return safe_get_noc_addr(xy >> 8, xy & 255, addr);
    };
    const uint32_t iters = meta[0];
#ifdef USE_BLOCKS
    const uint32_t bitmap = get_common_arg_val<uint32_t>(common + 3), row_bits = get_write_ptr(7);
#endif
    for (uint32_t step = 0; step < iters * GATE_SOURCES; ++step) {
        const uint32_t i = step / GATE_SOURCES, source = step % GATE_SOURCES;
        auto* entry = meta + 16 + source * 8;
        if (i >= entry[0])
            continue;
        const uint32_t n = entry[1], extent = entry[2], rank = entry[3], tiles = entry[4], lane = entry[6],
                       workers = entry[7];
        const uint32_t position = indexer::score_start(extent), live = indexer::score_rows(extent, n);
        u = entry[5];
        const uint32_t ct = (lane + i * workers) * group;
        constexpr uint32_t span = 1;
        const uint32_t cols = tiles - ct < group * span ? tiles - ct : group * span;
#if defined(USE_BLOCKS)
        for (uint32_t r = 0; r < n; ++r) {
            if (indexer::row_end(position, r, live) > 16384) {
                noc_async_read_one_packet(target(r, bitmap + (ct & ~7u) * 4), row_bits + r * 32, 32);
            }
        }
#endif
        cb_wait_front(16, group * span);
#if defined(USE_BLOCKS)
        noc_async_read_barrier();
#endif
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t length = (indexer::row_end(position, r, live) / ratio + 7 - rank) / 8;
            // A multiple of 256 bytes never straddles a selector
            // page. Only the final partial read may need a padding value.
            const uint32_t src = get_read_ptr(16) + r * span * 256;
#if defined(USE_BLOCKS)
            // A gate reducer emits a whole contiguous row. Apply L20's
            // bits before restoring the invalid-column sentinel below.
            if (indexer::row_end(position, r, live) > 16384) {
                const auto* bits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_bits + r * 32);
                for (uint32_t j = 0; j < cols; ++j) mask_column<32>(src + 64 * j, bits[(ct + j) & 7]);
            }
#endif
            if (length < (ct + cols) * 32) {
                auto* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
                for (uint32_t k = length > ct * 32 ? length - ct * 32 : 0; k < cols * 32; ++k) p[k] = 0xf149;
            }
            const uint32_t offset = indexer::score_offset(ct * 32);
            noc_async_write_one_packet(src, target(r, dest_base + offset), cols * 64);
        }
        noc_async_write_barrier();
        cb_pop_front(16, group * span);
        const uint32_t contribution = span;
        for (uint32_t r = 0; r < n; ++r) noc_semaphore_inc(target(r, flags + (ct / 16) * 16), contribution);
    }
    noc_async_write_barrier();
}
