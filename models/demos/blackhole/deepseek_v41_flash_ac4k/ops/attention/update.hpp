// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/dataflow/dataflow_api.h"

namespace attention_update {

// Same signed finite saturation and round-to-nearest-even as paged_kv_step_split.
// The normal range is [2^-6, 448]. A BF16 subnormal always rounds to signed zero.
inline uint32_t e4m3(uint32_t bits) {
    const uint32_t sign = (bits >> 8) & 0x80u;
    const uint32_t mag = bits & 0x7fffu;
    if (mag > 0x43e0u) {
        return sign | (mag > 0x7f80u ? 0x7fu : 0x7eu);
    }
    if (mag >= 0x3c80u) {
        return sign | ((mag - 0x3c00u + 7u + ((mag >> 4) & 1u)) >> 4);
    }
    const uint32_t shift = 125u - (mag >> 7);
    if (shift > 8) {
        return sign;
    }
    const uint32_t mantissa = 128u | (mag & 127u);
    return sign | ((mantissa + (1u << (shift - 1)) - 1u + ((mantissa >> shift) & 1u)) >> shift);
}

// Convert two BF16 values per word. In the normal case the two additions
// test each halfword's range via bit 15, without carrying between lanes.
inline uint32_t pack_pair(uint32_t word) {
    const uint32_t mag = word & 0x7fff7fffu;
    constexpr uint32_t high_bits = 0x80008000u;
    const uint32_t normal = (mag + 0x43804380u) ^ (mag + 0x3c1f3c1fu);
    if ((normal & high_bits) != high_bits) {
        return e4m3(word) | (e4m3(word >> 16) << 8);
    }
    const uint32_t rounded = mag + 0x44074407u + ((mag >> 4) & 0x00010001u);
    const uint32_t lanes = ((word >> 8) & 0x00800080u) | ((rounded >> 4) & 0x007f007fu);
    return (lanes | (lanes >> 8)) & 0xffffu;
}

// Read four 32-column tiles. A 16-column face row is 32 B. Stride the
// landing pads by 64 B to preserve the low address bits for GDDR reads.
template <class Tensor>
inline void read_slice(const Tensor& tensor, uint32_t first_tile, uint32_t row, uint32_t dst, uint32_t tiles = 4) {
    const uint32_t offset = (row >> 4) * 1024 + (row & 15u) * 32;
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        const uint64_t src = tensor.get_noc_addr(first_tile + tile) + offset;
        noc_async_read_one_packet(src, dst + tile * 128, 32);
        noc_async_read_one_packet(src + 512, dst + tile * 128 + 64, 32);
    }
}

template <uint32_t FaceWords = 16>
inline void pack_slice(uint32_t src, uint32_t dst, uint32_t faces = 8) {
    static_assert(FaceWords == 16 || FaceWords == 128);
    auto* values = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    auto* packed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t face = 0; face < faces; ++face) {
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t pos = FaceWords * face + 2 * i;
            const uint32_t lo = pack_pair(values[pos]);
            const uint32_t hi = pack_pair(values[pos + 1]);
            packed[4 * face + i] = lo | (hi << 16);
        }
    }
}

}  // namespace attention_update

// Called once by each BRISC before the split attention writer starts.
// The caller provides a private scratch page of at least 1536 B per core.
template <uint32_t Offset>
inline bool update_kv() {
    constexpr uint32_t ratio = get_compile_time_arg_val(Offset);
    constexpr uint32_t src_off = get_compile_time_arg_val(Offset + 1);
    constexpr bool source = get_compile_time_arg_val(Offset + 2) != 0;
    constexpr uint32_t max_pages = get_compile_time_arg_val(Offset + 3);
    constexpr uint32_t scratch = get_compile_time_arg_val(Offset + 4);
    constexpr uint32_t group = get_compile_time_arg_val(Offset + 5);
    constexpr uint32_t rows = get_compile_time_arg_val(Offset + 6);
    static_assert(group == 5 && (rows == 6 || rows == 12 || rows == 24));
    static_assert(!source || ratio == 1 || ratio == 2);
    constexpr uint32_t physical_pages = get_compile_time_arg_val(Offset + 7);
    constexpr auto q_args = TensorAccessorArgs<Offset + 8, 9>();
    constexpr auto lat_args =
        TensorAccessorArgs<q_args.next_compile_time_args_offset(), q_args.next_common_runtime_args_offset()>();
    constexpr auto ctrl_args =
        TensorAccessorArgs<lat_args.next_compile_time_args_offset(), lat_args.next_common_runtime_args_offset()>();
    constexpr auto table_args =
        TensorAccessorArgs<ctrl_args.next_compile_time_args_offset(), ctrl_args.next_common_runtime_args_offset()>();
    constexpr auto pool_args =
        TensorAccessorArgs<table_args.next_compile_time_args_offset(), table_args.next_common_runtime_args_offset()>();

    const uint32_t tok = get_arg_val<uint32_t>(0);
    const uint32_t g = get_arg_val<uint32_t>(1);
    const uint32_t slot = tok / 6;
    const uint32_t j = tok % 6;
    cb_reserve_back(scratch, 1);
    const uint32_t base = (get_write_ptr(scratch) + 63u) & ~63u;
    const auto* ctrl = reinterpret_cast<volatile tt_l1_ptr int32_t*>(base);
    {
        DeviceZoneScopedN("A33_W_CTRL");
        const auto control = TensorAccessor(ctrl_args, get_common_arg_val<uint32_t>(5));
        noc_async_read_one_packet(control.get_noc_addr(0), base, 128);
        noc_async_read_barrier();
    }
    const int32_t n_valid = ctrl[4 + slot];
    const int32_t pos = ctrl[8 + tok];
    if (!ctrl[slot] || static_cast<int32_t>(j) >= n_valid || pos < 0) {
        return false;
    }
    if (g >= 4) {
        return true;
    }

    const uint32_t p = static_cast<uint32_t>(pos);
    const uint32_t ring_base = get_common_arg_val<uint32_t>(8);
    const auto q = TensorAccessor(q_args, get_common_arg_val<uint32_t>(3));
    const auto pool = TensorAccessor(pool_args, get_common_arg_val<uint32_t>(7));
    const uint32_t table_line = base + 128;
    const uint32_t kv = base + 192;
    const uint32_t latent = base + 704 + (tok & 1u) * 32;
    const uint32_t kv_out = base + 1216;
    const uint32_t latent_out = base + 1344;
    const uint32_t page_index = p / 128;
    const bool append = source && (ratio == 1 || (p & 1u)) && page_index < max_pages;
    {
        DeviceZoneScopedN("A33_W_READ");
        attention_update::read_slice(q, tok * 16 + 4 * g, 0, kv);
        noc_async_read_barrier();
        // The page lookup and latent read can progress during ring conversion.
        if (append) {
            const auto lat = TensorAccessor(lat_args, get_common_arg_val<uint32_t>(4));
            const auto table = TensorAccessor(table_args, get_common_arg_val<uint32_t>(6));
            const uint32_t first = page_index & ~15u;
            const uint32_t count = max_pages - first < 16 ? max_pages - first : 16;
            noc_async_read_one_packet(table.get_noc_addr(slot) + first * 4, table_line, count * 4);
            attention_update::read_slice(lat, 4 * g, tok, latent);
        }
    }
    const uint32_t ring = ring_base + slot * 288 + p % 288;
    {
        DeviceZoneScopedN("A33_W_STORE");
        attention_update::pack_slice(kv, kv_out);
        noc_async_write_one_packet(kv_out, pool.get_noc_addr(ring) + g * 128, 128);
        if (append) {
            noc_async_read_barrier();
            const auto* entries = reinterpret_cast<volatile tt_l1_ptr int32_t*>(table_line);
            const uint32_t page = static_cast<uint32_t>(entries[page_index & 15u]);
            if (page < physical_pages) {
                const uint32_t row = page * 320 + src_off + (p % 128) / (ratio == 2 ? 2u : 1u);
                attention_update::pack_slice(latent, latent_out);
                noc_async_write_one_packet(latent_out, pool.get_noc_addr(row) + g * 128, 128);
            }
        }
        noc_async_write_barrier();
    }

    // Wait for all four column slices, including our own, before publishing
    // this token to the five readers of each causal successor in this slot.
    auto peer = [slot](uint32_t index, uint32_t semaphore) {
        const uint32_t arg = 10 + 2 * index;
        return get_noc_addr(get_arg_val<uint32_t>(arg), get_arg_val<uint32_t>(arg + 1), get_semaphore(semaphore));
    };
    noc_semaphore_inc(peer(j * group, 6), 1);
    if (g == 0) {
        DeviceZoneScopedN("A33_W_READY");
        auto* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
        noc_semaphore_wait(done, 4);
        noc_semaphore_set(done, 0);
        for (uint32_t k = j; k < 6 && static_cast<int32_t>(k) < n_valid; ++k) {
            if (ctrl[8 + slot * 6 + k] < 0) {
                continue;
            }
            constexpr uint32_t consumers = group;
            // On a history hit or a pure-window call, only lane zero
            // reads keys that may still be written by this program.
            for (uint32_t i = 0; i < consumers; ++i) {
                noc_semaphore_inc(peer(k * group + i, 7), 1);
            }
        }
    }
    noc_async_atomic_barrier();
    return true;
}
