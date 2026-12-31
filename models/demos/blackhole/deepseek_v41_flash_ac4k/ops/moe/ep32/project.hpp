// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace project {
constexpr bool down = get_compile_time_arg_val(0);
constexpr bool shared = get_compile_time_arg_val(1);
constexpr uint32_t ct = get_compile_time_arg_val(2);
constexpr uint32_t lanes = get_compile_time_arg_val(3);
constexpr uint32_t height = get_compile_time_arg_val(4);
constexpr bool contiguous = get_compile_time_arg_val(5);
constexpr uint32_t k = down ? 72 : 160;
constexpr uint32_t n = down ? 160 : 72;
constexpr uint32_t pitch = down ? n : n * 2;
constexpr uint32_t xa = shared ? 2048 : 1088;
constexpr uint32_t wb = shared ? 1088 : 576;
constexpr uint32_t yc = down ? 4096 : xa;
constexpr uint32_t panel = k * ct;
#ifdef TEMPORARY_EXPERTS
constexpr uint32_t experts = 12 + TEMPORARY_EXPERTS;
static_assert(contiguous && !shared);
#else
constexpr uint32_t experts = shared ? 1 : RESIDENT_EXPERTS;
#endif
constexpr bool rm = down && !shared;
constexpr uint32_t a = 0, b = 1, other = 2, tmp = 14, meta = 15, out = 16;
static_assert(n % ct == 0);
inline bool skip(uint32_t start, uint32_t end, uint32_t first) { return contiguous ? start == end : first >= end; }
inline uint32_t first_row(uint32_t start, uint32_t lane) { return start + (lane + lanes - start % lanes) % lanes; }
}  // namespace project
