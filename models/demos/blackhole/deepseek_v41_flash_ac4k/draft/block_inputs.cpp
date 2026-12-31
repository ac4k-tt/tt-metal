// SPDX-License-Identifier: Apache-2.0
// The first 6U cores publish the compact rotation tables, mask and IDs.
// The other 80 workers each load two hidden tiles for U distinct bonus rows
// and one noise row. Their output is the packed FP32 input of AttnFront.
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

namespace {
inline uint32_t fp32(uint32_t v) { return (v & 0x7f800000u) ? v : 0; }
}  // namespace

void kernel_main() {
    constexpr uint32_t users = get_compile_time_arg_val(0);
    constexpr uint32_t noise = get_compile_time_arg_val(1);
    constexpr uint32_t heads = get_compile_time_arg_val(2);
    constexpr auto token_args = TensorAccessorArgs<3>();
    constexpr auto f_args = TensorAccessorArgs<token_args.next_compile_time_args_offset()>();
    constexpr auto embedding_args = TensorAccessorArgs<f_args.next_compile_time_args_offset()>();
    constexpr auto angles_args = TensorAccessorArgs<embedding_args.next_compile_time_args_offset()>();
    constexpr auto masks_args = TensorAccessorArgs<angles_args.next_compile_time_args_offset()>();
    constexpr auto id_args = TensorAccessorArgs<masks_args.next_compile_time_args_offset()>();
    constexpr auto stream_args = TensorAccessorArgs<id_args.next_compile_time_args_offset()>();
    constexpr auto l1_args = TensorAccessorArgs<stream_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<l1_args.next_compile_time_args_offset()>();

    const auto tokens = TensorAccessor(token_args, get_common_arg_val<uint32_t>(0), 4);
    const uint32_t rank = get_arg_val<uint32_t>(0);
    Noc noc;
    experimental::CB cb(0);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    auto* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    if (rank >= 6 * users) {
        const uint32_t tile = 2 * (rank - 6 * users);
        const auto embedding = TensorAccessor(embedding_args, get_common_arg_val<uint32_t>(2), 10240);
        const auto streams = TensorAccessor(stream_args, get_common_arg_val<uint32_t>(7), 4096);
        constexpr uint32_t block = 8192, table = block + users * 64;
        for (uint32_t u = 0; u < users; ++u) {
            noc_async_read(tokens.get_noc_addr(u), base + block + u * 64, 4);
        }
        noc.async_write_zeros(cb, block, {.offset_bytes = 0});
        noc_async_read_barrier();
        constexpr uint32_t reads = users + 1;
        for (uint32_t u = 0; u < reads; ++u) {
            const uint32_t id = u == users ? noise : w[block / 4 + u * 16];
            noc_async_read(embedding.get_noc_addr(id) + tile * 64, base + table + u * 128, 128);
        }
        noc.write_zeros_l1_barrier();
        noc_async_read_barrier();
        // Decode the one repeated row once. Use the same FP32 pair
        // for all four subsequent block positions and all slots.
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t addr = (i / 16) * 1024 + (i / 8 % 2) * 256 + (i % 8) * 2;
#pragma GCC unroll 4
            for (uint32_t r = 0; r < users; ++r) {
                const uint32_t pair = w[table / 4 + r * 32 + i];
                w[addr + r * 16] = fp32(pair << 16);
                w[addr + r * 16 + 1] = fp32(pair & 0xffff0000u);
            }
            const uint32_t pair = w[table / 4 + users * 32 + i];
            const uint32_t a = fp32(pair << 16), b = fp32(pair & 0xffff0000u);
#pragma GCC unroll 16
            for (uint32_t r = users; r < 5 * users; ++r) {
                const uint32_t dst = addr + r / 16 * 512 + r % 16 * 16;
                w[dst] = a;
                w[dst + 1] = b;
            }
        }
        for (uint32_t stream = 0; stream < 4; ++stream) {
            for (uint32_t h = 0; h < 2; ++h) {
                auto target = streams.get_noc_addr(stream * 160 + tile + h);
                noc_async_write(base + h * 4096, target, 4096);
            }
        }
        noc_async_write_barrier();
        return;
    }

    constexpr uint32_t scratch = 6 * 2048;
    constexpr uint32_t cos = scratch + 128, sin = cos + 128, mr = sin + 128;
    constexpr uint32_t pairs = mr + 384, phase = pairs + 128;
    const auto frontier = TensorAccessor(f_args, get_common_arg_val<uint32_t>(1), 4);
    const auto c = TensorAccessor(angles_args, get_common_arg_val<uint32_t>(3), 128);
    const auto s = TensorAccessor(angles_args, get_common_arg_val<uint32_t>(4), 128);
    const auto masks = TensorAccessor(masks_args, get_common_arg_val<uint32_t>(5), 384);
    const auto ids = TensorAccessor(id_args, get_common_arg_val<uint32_t>(6), 4);
    const auto packed = TensorAccessor(l1_args, get_common_arg_val<uint32_t>(8), 128);
    const auto cs = TensorAccessor(l1_args, get_common_arg_val<uint32_t>(9), 64);
    const auto ns = TensorAccessor(l1_args, get_common_arg_val<uint32_t>(10), 64);
    const auto mask = TensorAccessor(out_args, get_common_arg_val<uint32_t>(11), 2048);
    const uint32_t u = rank % users;
    noc_async_read(frontier.get_noc_addr(u), base + scratch, 4);
    if (rank < users) {
        noc_async_read(tokens.get_noc_addr(u), base + scratch + 64, 4);
    }
    noc.async_write_zeros(cb, scratch, {.offset_bytes = 0});
    noc_async_read_barrier();
    const uint32_t f = w[scratch / 4];
    // The sixth row per slot is only storage for Verify's fixed-capacity kernels.
    const uint32_t pos = rank < 5 * users ? f + 1 + rank / users : 0;
    noc_async_read(c.get_noc_addr(pos), base + cos, 128);
    noc_async_read(s.get_noc_addr(pos), base + sin, 128);
    noc_async_read(masks.get_noc_addr(f), base + mr, 384);
    if (rank >= users) {
        w[scratch / 4 + 16] = noise;
    }
    if (rank < 5 * users) {
        noc_async_write(base + scratch + 64, ids.get_noc_addr(rank), 4);
    }
    noc.write_zeros_l1_barrier();
    noc_async_read_barrier();
    for (uint32_t i = 0; i < 32; ++i) {
        w[pairs / 4 + i] = (w[cos / 4 + i] & 0xffffu) | (w[sin / 4 + i] << 16);
    }
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t a = w[pairs / 4 + 2 * i], b = w[pairs / 4 + 2 * i + 1];
        w[phase / 4 + i] = (a & 0xffffu) | (b << 16);
        w[phase / 4 + 16 + i] = ((a >> 16) | (b & 0xffff0000u)) ^ 0x80008000u;
    }
    noc_async_write(base + pairs, packed.get_noc_addr(rank), 128);
    noc_async_write(base + phase, cs.get_noc_addr(rank), 64);
    noc_async_write(base + phase + 64, ns.get_noc_addr(rank), 64);
    constexpr uint32_t queries = (heads - 1) / 8;
    const uint32_t page = rank / (queries * users) * users + u;
    // One visibility mask per packed page. The three position cores
    // each write two disjoint 32-key columns.
    const uint32_t start = rank / users % queries * (6 / queries);
    for (uint32_t k = start; k < start + 6 / queries; ++k) {
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t a = w[mr / 4 + k * 16 + i], b = w[mr / 4 + k * 16 + 8 + i];
#pragma GCC unroll 25
            for (uint32_t h = 0; h < heads; ++h) {
                const uint32_t index = k * 512 + (h / 16) * 256 + (h % 16) * 8 + i;
                w[index] = a;
                w[index + 128] = b;
            }
        }
        noc_async_write(base + 2048 * k, mask.get_noc_addr(page * 6 + k), 2048);
    }
    noc_async_write_barrier();
}
