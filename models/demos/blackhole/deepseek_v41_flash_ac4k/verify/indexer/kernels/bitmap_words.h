// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
using BitmapPtr = volatile tt_l1_ptr uint32_t*;
constexpr uint32_t planes = 5;

inline void put_block(BitmapPtr dst, uint32_t k, uint32_t blocks) {
    if (k < blocks) {
        // The five writers share this local L1 word. No traffic leaves
        // the tile and no old value has to be returned to the issuer.
        asm volatile("amoor.w zero, %1, (%0)" : : "r"(dst + (k >> 5)), "r"(1u << (k & 31)) : "memory");
    }
}

// A stripe starts with one independent ID per RISC. Issue the loads
// for eight stripes together. Invalid tags still issue an OR of zero
// on an in-range word. The picker only runs for blocks > 2048.
template <uint32_t count, typename Emit>
inline void scatter_stripes(BitmapPtr ids, uint32_t blocks, Emit emit) {
    uint32_t keys[count], words[count], bits[count];
    const uint32_t last = (blocks - 1) >> 5;
#pragma GCC unroll 8
    for (uint32_t j = 0; j < count; ++j) keys[j] = ids[j * planes];
#pragma GCC unroll 8
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t key = keys[j], word = key >> 5;
        words[j] = word < last ? word : last;
        bits[j] = uint32_t(key < blocks) << (key & 31);
    }
#pragma GCC unroll 8
    for (uint32_t j = 0; j < count; ++j) emit(words[j], bits[j]);
}

template <uint32_t lane, typename Emit>
inline void striped_bitmap(BitmapPtr ids, uint32_t blocks, Emit emit) {
    static_assert(lane < planes);
    constexpr uint32_t per_group = 8 * planes, end = (2048 / per_group) * per_group;
    for (uint32_t i = lane; i < end; i += per_group) scatter_stripes<8>(ids + i, blocks, emit);
    constexpr uint32_t tail = (2048 - end + planes - 1 - lane) / planes;
    if constexpr (tail)
        scatter_stripes<tail>(ids + end + lane, blocks, emit);
}

// Each selected ID names one byte. Laying out its low three bits as
// eight planes lets one OR across eight 32-bit loads pack 32 flags.
using FlagPtr = volatile tt_l1_ptr uint8_t*;
inline void mark_block(FlagPtr flags, uint32_t bytes, uint32_t k, uint32_t blocks) {
    if (k < blocks) {
        const uint32_t bit = k & 7;
        flags[bit * bytes + (k >> 3)] = 1u << bit;
    }
}

template <uint32_t lane>
inline void compress_flags(BitmapPtr out, BitmapPtr flags, uint32_t stride, uint32_t count) {
    for (uint32_t i = lane; i < count; i += planes) {
        const uint32_t a = flags[i], b = flags[stride + i], c = flags[2 * stride + i], d = flags[3 * stride + i];
        const uint32_t e = flags[4 * stride + i], f = flags[5 * stride + i], g = flags[6 * stride + i];
        const uint32_t h = flags[7 * stride + i];
        out[i] = ((a | b) | (c | d)) | ((e | f) | (g | h));
    }
}

// Both loads can be issued before using either value. On collision, the
// second store must include the first bit even if the word was still zero.
inline void put_block_pair(BitmapPtr dst, uint32_t a, uint32_t b, uint32_t blocks) {
    if (a >= blocks || b >= blocks) {
        put_block(dst, a, blocks);
        put_block(dst, b, blocks);
        return;
    }
    const uint32_t i = a >> 5, j = b >> 5;
    const uint32_t prev_a = dst[i], prev_b = dst[j];
    const uint32_t ma = 1u << (a & 31), mb = 1u << (b & 31);
    dst[i] = prev_a | ma;
    dst[j] = prev_b | mb | (i == j ? ma : 0u);
}

// The caller has cleared a multiple of 64 bytes in all five planes.
// A partially used pair can therefore safely include one zero word.
template <uint32_t lane>
inline void merge_word_pairs(BitmapPtr words, uint32_t stride, uint32_t count) {
    BitmapPtr a = words, b = a + stride, c = b + stride, d = c + stride, e = d + stride;
    for (uint32_t i = lane * 2; i < count; i += planes * 2) {
        const uint32_t a0 = a[i], a1 = a[i + 1], b0 = b[i], b1 = b[i + 1], c0 = c[i], c1 = c[i + 1];
        const uint32_t d0 = d[i], d1 = d[i + 1], e0 = e[i], e1 = e[i + 1];
        a[i] = (a0 | b0) | (c0 | d0) | e0;
        a[i + 1] = (a1 | b1) | (c1 | d1) | e1;
    }
}
