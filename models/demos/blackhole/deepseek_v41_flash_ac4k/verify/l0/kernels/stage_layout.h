// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/debug/kernel_profiler.hpp"

// Remote mailboxes use the same CB index and offset at both ends.
namespace stage_cb {
constexpr uint32_t live = 3;
constexpr uint32_t inverse = 4;
constexpr uint32_t value = 6;
constexpr uint32_t half_value = 7;
}  // namespace stage_cb

// In trace-only mode TT-Metal records the firmware and kernel envelopes.
// Additional zone packets share the profiler buffers with those timestamps.
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL & PROFILER_OPT_DO_TRACE_ONLY)
#define L0_ZONE(name) ((void)0)
#else
#define L0_ZONE(name) DeviceZoneScopedN(name)
#endif
