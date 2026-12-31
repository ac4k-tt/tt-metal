// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

namespace {
using Words = volatile tt_l1_ptr uint32_t*;
using Halves = volatile tt_l1_ptr uint16_t*;
inline Words word(uint32_t addr) { return reinterpret_cast<Words>(addr); }
inline Halves halfwords(uint32_t addr) { return reinterpret_cast<Halves>(addr); }
constexpr uint32_t streams = get_compile_time_arg_val(0);
constexpr uint32_t rows = get_compile_time_arg_val(1);
constexpr uint32_t width = get_compile_time_arg_val(2);
constexpr uint32_t ratio = get_compile_time_arg_val(3);
constexpr uint32_t mode = get_compile_time_arg_val(4);
constexpr uint32_t start = get_compile_time_arg_val(5);
constexpr auto sa = TensorAccessorArgs<6>();
constexpr auto ca = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
constexpr auto oa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
constexpr uint32_t neg = 0xff80ff80u;
constexpr uint32_t burst = 8192;
constexpr uint32_t groups = width / 8;

inline int ordered(int value) { return value ^ ((value >> 31) & 0x7fff); }
inline uint16_t reduce8(Halves src) {
    int best = ordered(static_cast<int16_t>(src[0]));
#pragma GCC unroll 7
    for (uint32_t c = 1; c < 8; ++c) {
        const int next = ordered(static_cast<int16_t>(src[c]));
        best = best < next ? next : best;
    }
    return static_cast<uint16_t>(ordered(best));
}
}  // namespace

void kernel_main() {
    const auto scores = TensorAccessor(sa, get_common_arg_val<uint32_t>(0), width * 2);
    const auto maxima = TensorAccessor(ca, get_common_arg_val<uint32_t>(1), groups * 2);
    const auto ids = TensorAccessor(oa, get_common_arg_val<uint32_t>(2), 8192u);
    constexpr uint32_t scratch = PRIVATE_CB;
    const uint32_t buf = get_write_ptr(scratch);
#ifdef QUERY_OFFSETS
    constexpr auto offsets = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    const auto positions = TensorAccessor(offsets, get_common_arg_val<uint32_t>(3), 256u);
    noc_async_read_page(0, positions, buf);
    noc_async_read_barrier();
    const uint32_t origin = start + word(buf)[rows / 128];
#else
    constexpr uint32_t origin = start;
#endif
    const uint32_t mask = buf + width * 2;
    const uint32_t select = mask + groups * 2;
    if constexpr (mode == 0) {
        for (uint32_t i = 0; i < burst / 4; i++) {
            word(buf + 64)[i] = neg;
        }
    }
    for (uint32_t r = get_arg_val<uint32_t>(0) + scratch * streams; r < rows; r += 2 * streams) {
        const uint32_t live = (origin + r + 1) / ratio;
        const uint32_t boundary = live & ~31u;
        if constexpr (mode == 0) {
            // Already visible columns remain in DRAM. Only the first partial
            // line requires a read before writing the causal tail.
            uint32_t from = boundary;
            if (live != boundary) {
                noc_async_read<64>(scores.get_noc_addr(r, 2 * boundary), buf, 64);
                noc_async_read_barrier();
                for (uint32_t j = live - boundary; j < 32; ++j) {
                    halfwords(buf)[j] = 0xff80;
                }
                noc_async_write<64>(buf, scores.get_noc_addr(r, 2 * boundary), 64);
                from += 32;
            }
            for (uint32_t off = from * 2; off < width * 2; off += burst) {
                uint32_t left = width * 2 - off;
                noc_async_write(buf + 64, scores.get_noc_addr(r, off), left > burst ? burst : left);
            }
        } else {
            if constexpr (mode == 2) {
                noc_async_read_page(r, ids, select);
            }
            for (uint32_t off = 0; off < width * 2; off += burst) {
                uint32_t left = width * 2 - off;
                noc_async_read(scores.get_noc_addr(r, off), buf + off, left > burst ? burst : left);
            }
            if constexpr (mode == 2) {
                for (uint32_t w = 0; w < groups / 4; ++w) {
                    word(mask)[w] = 0;
                }
            }
            noc_async_read_barrier();
            const uint32_t valid_groups = (live + 7) / 8;
            for (uint32_t j = live; j < valid_groups * 8; ++j) {
                halfwords(buf)[j] = 0xff80;
            }
            for (uint32_t w = valid_groups * 4; w < width / 2; ++w) {
                word(buf)[w] = neg;
            }
            if constexpr (mode == 2) {
                auto* keep = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(mask);
                for (uint32_t j = 0; j < 2048; ++j) {
                    const uint32_t block = word(select)[j];
                    if (block < valid_groups) {
                        keep[block] = 1;
                    }
                }
                for (uint32_t b = 0; b < valid_groups; ++b) {
                    if (!keep[b]) {
                        auto* p = word(buf) + 4 * b;
                        p[0] = neg;
                        p[1] = neg;
                        p[2] = neg;
                        p[3] = neg;
                    }
                }
            } else {
                for (uint32_t b = 0; b < valid_groups; ++b) {
                    halfwords(mask)[b] = reduce8(halfwords(buf) + 8 * b);
                }
                for (uint32_t b = valid_groups; b < groups; ++b) {
                    halfwords(mask)[b] = 0xff80;
                }
                if (live) {
                    halfwords(mask)[(live - 1) / 8] = 0x7f80;
                }
                for (uint32_t off = 0; off < groups * 2; off += burst) {
                    uint32_t left = groups * 2 - off;
                    noc_async_write(mask + off, maxima.get_noc_addr(r, off), left > burst ? burst : left);
                }
            }
            for (uint32_t off = mode == 2 ? 0 : boundary * 2; off < width * 2; off += burst) {
                uint32_t left = width * 2 - off;
                noc_async_write(buf + off, scores.get_noc_addr(r, off), left > burst ? burst : left);
            }
        }
        noc_async_write_barrier();
    }
}
