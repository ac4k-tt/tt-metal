// SPDX-License-Identifier: Apache-2.0
// One DM processor per (physical token, Engram layer). Read only this TP
// column's three hash heads. One of the four DP shards owns each lookup.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t stage = get_compile_time_arg_val(0);
constexpr uint32_t slots = get_compile_time_arg_val(1);
static_assert(slots == 1 || slots == 2 || slots == 4);
constexpr auto ca = TensorAccessorArgs<2>();
constexpr auto pa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
constexpr auto ta = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
constexpr auto wa = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
constexpr auto sa = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
constexpr auto oa = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
constexpr auto da = TensorAccessorArgs<oa.next_compile_time_args_offset()>();

// The unscaled E4M3 value's exponent and fraction expressed in BF16
// units of 16 ULP. Normalizing a subnormal takes place before scaling.
constexpr uint32_t unscaled(uint32_t b) {
    const uint32_t e = b >> 3, m = b & 7;
    if (e) {
        return (e + 120) * 8 + m;
    }
    const uint32_t p = m >= 4 ? 2 : (m >= 2 ? 1 : 0);
    return (p + 118) * 8 + ((m - (1u << p)) << (3 - p));
}

struct Codes {
    uint16_t data[256];
    constexpr Codes() : data{} {
        for (unsigned b = 0; b < 256; ++b) {
            const uint32_t mag = b & 127;
            data[b] = (b >> 7) * 256 + (mag ? unscaled(mag) - 104 * 8 : 0);
        }
    }
};
static constexpr Codes codes{};

// Store the 9-bit code in a positive normal BF16 carrier. Adding the
// three non-owner zeros preserves it exactly, including the sign of zero.
inline uint32_t encode(uint32_t b, int scale) {
    const uint32_t mag = b & 127;
    const int code = static_cast<int>(codes.data[b]) + (mag ? scale : 0);
    return 0x3c00u | static_cast<uint32_t>(code);
}
}  // namespace

void kernel_main() {
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(0), 128);
    const auto params = TensorAccessor(pa, get_common_arg_val<uint32_t>(1), 128);
    const auto map = TensorAccessor(ta, get_common_arg_val<uint32_t>(2), 64);
    const auto table = TensorAccessor(wa, get_common_arg_val<uint32_t>(3), 256);
    const auto scales = TensorAccessor(sa, get_common_arg_val<uint32_t>(4), 64);
    const auto out = TensorAccessor(oa, get_common_arg_val<uint32_t>(5), 2048);
    const uint32_t token = get_arg_val<uint32_t>(0);
    const uint32_t slot = token / 6, j = token % 6;
    cb_reserve_back(stage, 1);
    const uint32_t buf = get_write_ptr(stage);
    auto* rec = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf);
    const auto* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + 64);
    noc_async_read_one_packet(ctrl.get_noc_addr(3 + slot / 2) + 64 * (slot % 2), buf, 64);
    noc_async_read_one_packet(params.get_noc_addr(stage), buf + 64, 128);
    noc_async_read_barrier();
    // [0:6] tokens, [6:9] oldest .. newest history, [9] count,
    // [10] slot start, [11] history already compressed.
    const bool active = j < static_cast<uint32_t>(rec[9]);
    // Nonzero word 12 is this chip's DP group plus one. Each lookup
    // needs the source group's packet, while L0 only needs the local one.
    if (rec[12]) {
        constexpr uint32_t bytes = 10 * slots * sizeof(uint32_t);
        const auto drafts = TensorAccessor(da, get_common_arg_val<uint32_t>(6), bytes);
        const uint32_t src = buf + 3072, header = buf + 3264, local = buf + 3392;
        if (active && j) {
            noc_async_read_one_packet(drafts.get_noc_addr(slot / slots), src, bytes);
        }
        if (stage == 0 && token == 0) {
            noc_async_read_one_packet(ctrl.get_noc_addr(1), header, 128);
            noc_async_read_one_packet(drafts.get_noc_addr(rec[12] - 1), local, bytes);
        }
        noc_async_read_barrier();
        if (active && j) {
            const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
            for (uint32_t i = 1; i <= j; ++i) {
                rec[i] = ids[(i - 1) * slots + slot % slots];
            }
        }
        if (stage == 0 && token == 0) {
            auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(header);
            const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local);
            for (uint32_t u = 0; u < slots; ++u) {
                const uint32_t n = ((page[2] >> u) & 1) ? page[4 + u] & 255 : 0;
                for (uint32_t i = 1; i < n; ++i) {
                    page[8 + 6 * u + i] = ids[(i - 1) * slots + u];
                }
            }
            noc_async_write_one_packet(header, ctrl.get_noc_addr(1), 128);
        }
    }
    uint32_t rows[3] = {};
    bool mine[3] = {};
    const uint32_t result = buf + 1536;
    if (active) {
        uint32_t ids[4];
        bool lookup[4];
        bool blocked = false;
        for (uint32_t s = 0; s < 4; ++s) {
            const int32_t x = rec[s <= j ? j - s : 9 + j - s];
            blocked = blocked || rec[10] + static_cast<int32_t>(j) < static_cast<int32_t>(s) || x < 0;
            ids[s] = blocked ? meta[0] : static_cast<uint32_t>(x);
            lookup[s] = !blocked && (s <= j || rec[11] == 0);
            if (lookup[s]) {
                noc_async_read_one_packet(map.get_noc_addr(ids[s] / 16), buf + 192 + 64 * s, 64);
            }
        }
        noc_async_read_barrier();
        uint64_t rolling[4] = {};
        for (uint32_t s = 0; s < 4; ++s) {
            const auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + 192 + 64 * s);
            const uint32_t compressed = lookup[s] ? page[ids[s] % 16] : ids[s];
            const uint64_t m = (static_cast<uint64_t>(meta[5 + 2 * s]) << 32) | meta[4 + 2 * s];
            rolling[s] = (s ? rolling[s - 1] : 0) ^ (m * compressed);
        }
        for (uint32_t i = 0; i < 3; ++i) {
            const uint32_t hash = rolling[1 + (meta[1] + i) / 8] % meta[12 + i];
            const uint32_t local = hash + meta[16 + i] - meta[2];
            rows[i] = local + meta[19];
            mine[i] = local < meta[3];
            if (mine[i]) {
                noc_async_read_one_packet(table.get_noc_addr(rows[i]), buf + 448 + 256 * i, 256);
                noc_async_read_one_packet(scales.get_noc_addr(rows[i] / 8), buf + 1216 + 64 * i, 64);
            }
        }
        noc_async_read_barrier();
    }

    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t face = token * 6 + stage * 3 + i;
        const uint32_t dst = result + i * 512;
        auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        if (!mine[i]) {
            for (uint32_t k = 0; k < 128; ++k) {
                words[k] = 0;
            }
        } else {
            const auto* values = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + 448 + 256 * i);
            const auto* exps = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(buf + 1216 + 64 * i + 8 * (rows[i] % 8));
            for (uint32_t g = 0; g < 8; ++g) {
                const int scale = (static_cast<int>(exps[g]) - 127) * 8;
                for (uint32_t p = 0; p < 8; ++p) {
                    const uint32_t word = values[g * 8 + p];
                    words[g * 16 + 2 * p] = encode(word & 255u, scale) | (encode((word >> 8) & 255u, scale) << 16);
                    words[g * 16 + 2 * p + 1] = encode((word >> 16) & 255u, scale) | (encode(word >> 24, scale) << 16);
                }
            }
        }
        noc_async_write_one_packet(dst, out.get_noc_addr(face / 4) + 512 * (face % 4), 512);
    }
    noc_async_write_barrier();
}
