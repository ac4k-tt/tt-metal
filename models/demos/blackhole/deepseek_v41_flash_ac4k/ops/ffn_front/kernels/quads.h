// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "valid.h"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

// One half of the hidden columns per processor. Two adjacent quads pack
// into each 32-row page. An incomplete quad must be cleared before reads.
template <uint32_t T, uint32_t Lane>
inline void clear_quads(uint32_t valid, uint32_t /*rank*/) {
    Noc noc;
    experimental::CB x(10);
    const bool short_slots = four_rows(valid);
    const uint32_t count = short_slots ? T / 6 : (T + 7) / 8 * 2;
    for (uint32_t b = 0; b < count; ++b) {
        if (((valid >> ((short_slots ? 6 : 4) * b)) & 15) == 15)
            continue;
#pragma GCC unroll 2
        for (uint32_t k = 0; k < 2; ++k) {
            const uint32_t j = Lane * 2 + k;
            const uint32_t off = (b / 2 * 4 + j) * 4096 + b % 2 * 2048;
            noc.async_write_zeros(x, 2048, {.offset_bytes = off});
        }
    }
    noc.write_zeros_l1_barrier();
}

inline uint32_t x_page(uint32_t col) {
    const uint32_t r = col / 4, lane = col / 2 % 2;
    constexpr uint32_t order[2][4] = {{0, 1, 2, 3}, {2, 3, 0, 1}};
    const uint32_t bank = order[lane][r / 10] + 4 * (((r / 5) & 1) ^ (lane & 1));
    const uint32_t c = r % 5;
    return bank + 8 * (2 * (5 * lane + c) + col % 2);
}

template <uint32_t Lane, typename Accessor>
inline void issue_standard(const Accessor& x, uint32_t base, uint32_t valid, uint32_t r, uint32_t b) {
    const uint32_t row = b * (four_rows(valid) ? 6 : 4);
    const uint32_t mask = (valid >> row) & 15;
    if (!mask)
        return;
    noc_async_read_set_trid(3 + b);
    const uint32_t block = base + (b / 2) * 16384 + (b % 2) * 2048;
#pragma GCC unroll 2
    for (uint32_t k = 0; k < 2; ++k) {
        const uint32_t j = (Lane * 2 + k) & 3;
#ifdef PACKED_X
        // The producer groups four streams of a token on consecutive rows.
        // A K=3 block may start at 6 and thus cross a tile boundary.
        const uint32_t dst = block + j * 4096;
        if ((row & 3u) == 0 && mask == 15) {
            const auto src = x.get_noc_addr((row / 8) * 160 + r * 4 + j) + (row % 8) * 512;
            noc_async_read_one_packet(src, dst, 1024);
            noc_async_read_one_packet(src + 1024, dst + 1024, 1024);
        } else {
            for (uint32_t a = 0; a < 4; a += 2) {
                if (!(mask & (1u << a))) {
                    continue;
                }
                const uint32_t t = row + a;
                const uint32_t offset = (t / 4 % 2) * 2048 + (t % 4) * 256;
                const auto src = x.get_noc_addr((t / 8) * 160 + r * 4 + j) + offset;
                noc_async_read_one_packet(src, dst + a * 256, 512);
                noc_async_read_one_packet(src + 1024, dst + 1024 + a * 256, 512);
            }
        }
#else
        const uint64_t page = x.get_noc_addr(r * 4 + j + row * 160);
        noc_async_read_one_packet_set_state(page, 256);
#pragma GCC unroll 4
        for (uint32_t s = 0; s < 4; ++s) {
            if (!(mask & (1u << s)))
                continue;
            const uint32_t src = static_cast<uint32_t>(page) + s * (160 / NUM_DRAM_BANKS) * 4096;
            const uint32_t dst = block + j * 4096 + s * 256;
            noc_async_read_one_packet_with_state(src, dst);
            noc_async_read_one_packet_with_state(src + 1024, dst + 1024);
        }
#endif
    }
}

template <uint32_t Lane, bool Paired = true, typename Accessor>
inline void issue_quad(const Accessor& x, uint32_t base, uint32_t valid, uint32_t r, uint32_t b) {
    if constexpr (!Paired)
        return issue_standard<Lane>(x, base, valid, r, b);
    const uint32_t row = b * (four_rows(valid) ? 6 : 4);
    const uint32_t mask = (valid >> row) & 15;
    if (!mask)
        return;
    noc_async_read_set_trid(3 + b);
    constexpr uint32_t lane = Lane;
    const uint32_t vc = (r + lane) & 3;
    const uint32_t block = base + (b / 2) * 16384 + (b % 2) * 2048 + lane * 8192;
    const uint64_t page = x.get_noc_addr(x_page(r * 4 + lane * 2));
    if (mask != 15) {
        // A six-row slot straddles a group boundary if its neighbour is empty.
        // The only partial masks are 0011 and 1100 at an aligned quad.
        const uint32_t start = mask == 3 ? 0 : 512;
        const uint32_t src = static_cast<uint32_t>(page) + row / 8 * 81920 + (row / 4 % 2) * 2048;
        noc_async_read_one_packet_set_state<true>(page, 512, vc);
#pragma GCC unroll 2
        for (uint32_t j = 0; j < 8192; j += 4096) {
            noc_async_read_one_packet_with_state(src + j + start, block + j + start);
            noc_async_read_one_packet_with_state(src + j + start + 1024, block + j + start + 1024);
        }
        return;
    }
    if (((valid >> (row & ~7u)) & 255) == 255) {
        if (b & 1)
            return;
        noc_async_read_one_packet_set_state<true>(page, 8192, vc);
        noc_async_read_one_packet_with_state(static_cast<uint32_t>(page) + row / 8 * 81920, block);
        return;
    }
    const uint32_t src = static_cast<uint32_t>(page) + row / 8 * 81920 + (row / 4 % 2) * 2048;
    if ((row & 3) == 0) {
        noc_async_read_one_packet_set_state<true>(page, 2048, vc);
        noc_async_read_one_packet_with_state(src, block);
        noc_async_read_one_packet_with_state(src + 4096, block + 4096);
    } else {
        const uint32_t next = static_cast<uint32_t>(page) + (row + 2) / 8 * 81920 + ((row + 2) / 4 % 2) * 2048;
        noc_async_read_one_packet_set_state<true>(page, 512, vc);
#pragma GCC unroll 2
        for (uint32_t j = 0; j < 8192; j += 4096) {
            noc_async_read_one_packet_with_state(src + j + 512, block + j);
            noc_async_read_one_packet_with_state(src + j + 1536, block + j + 1024);
            noc_async_read_one_packet_with_state(next + j, block + j + 512);
            noc_async_read_one_packet_with_state(next + j + 1024, block + j + 1536);
        }
    }
}

// Both NoCs read the model's tiled [20480,24] mHC matrix. Each owns
// two distinct K tiles per stream. The fourth stream shares the otherwise
// unused columns of the first three in CB11, in the compute kernel's order.
template <uint32_t Lane, typename Accessor, typename Issue>
inline void load_pair(const Accessor& wt, uint32_t rank, uint32_t base, Issue issue) {
    constexpr uint32_t page = 4096;
    const uint32_t extra = get_write_ptr(23);
    for (uint32_t stream = 0; stream < 4; ++stream) {
        for (uint32_t j = Lane * 2; j < Lane * 2 + 2; ++j) {
            const uint32_t tile = stream * 160 + rank * 4 + j;
            const uint32_t dst = stream == 3 ? extra : base + stream * 4 * page;
            noc_async_read(wt.get_noc_addr(tile), dst + j * page, page);
        }
    }
    noc_async_read_barrier();
    // Activation reads use a separate CB and can run during the register shuffle.
    issue();
    // Reuse bits verbatim. Lanes 17,19,21,23 already hold their final values.
    for (uint32_t j = Lane * 2; j < Lane * 2 + 2; ++j) {
        for (uint32_t row = 0; row < 32; ++row) {
            const uint32_t offset = (row / 16) * 512 + (row % 16) * 16;
            auto* fourth = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(extra + j * page) + offset;
            auto* first = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + j * page) + offset + 256;
#pragma GCC unroll 3
            for (uint32_t stream = 0; stream < 3; ++stream) {
                auto* right = first + stream * 4096;
                const uint32_t a = right[0], b = right[2], c = right[4], d = right[6];
                right[9] = a;
                right[11] = b;
                right[13] = c;
                right[15] = d;
            }
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t a = fourth[2 * i], b = fourth[2 * i + 1];
                const uint32_t c = fourth[256 + 2 * i], d = fourth[257 + 2 * i];
                first[2 * i] = a;
                first[4096 + 2 * i] = b;
                first[8192 + 2 * i] = d;
                first[8200 + 2 * i] = c;
            }
#pragma GCC unroll 4
            for (uint32_t i = 4; i < 8; ++i) {
                const uint32_t a = fourth[2 * i], b = fourth[2 * i + 1];
                first[2 * i] = a;
                first[4096 + 2 * i] = b;
            }
        }
    }
}

// One reader per NoC, two K tiles each. Keep all four projection streams
// in the model's original 32-column tiles, in the same K order.
template <uint32_t Lane, typename Accessor>
inline void load_full_columns(const Accessor& weights, uint32_t rank, uint32_t base) {
    for (uint32_t stream = 0; stream < 4; ++stream) {
        for (uint32_t j = 2 * Lane; j < 2 * Lane + 2; ++j) {
            const uint32_t tile = stream * 160 + 4 * rank + j;
            noc_async_read_one_packet(weights.get_noc_addr(tile), base + (4 * stream + j) * 4096, 4096);
        }
    }
    noc_async_read_barrier();
}
