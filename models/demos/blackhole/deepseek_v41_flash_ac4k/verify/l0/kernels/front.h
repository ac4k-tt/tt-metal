// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "stage_layout.h"

// front.py emits one rectangular kernel group. Only the role and the worker's
// coordinates change between cores. No dispatch between the stages is needed.
enum class Role : uint32_t { Qkv, Project, Norm, Rms, Post, Relay, Rope, Idle, WeightReader };

// Only an active profiler needs the writer to wait for PACK completion.
// Otherwise the next program consumes the sharded tensor after dispatch
// waits for all TRISCs. No output copy or writer-side wait is required.
#if (defined(PROFILE_KERNEL) && !(PROFILE_KERNEL & PROFILER_OPT_DO_TRACE_ONLY))
#define L0_OBSERVE_OUTPUT
#endif

namespace qc {
constexpr uint32_t live_cb = stage_cb::live;
constexpr uint32_t activation = stage_cb::value;
constexpr uint32_t half_activation = stage_cb::half_value;
// The one- and two-slot graphs fit the first 12 rows. Count readiness in
// half-height pages there. Both views refer to the same allocation.
#ifdef L0_HALF_ONLY
constexpr uint32_t ready = half_activation;
#else
constexpr uint32_t ready = activation;
#endif
constexpr uint32_t output = 9;
constexpr uint32_t weight = 10;
constexpr uint32_t tiles = 160;
constexpr uint32_t pages = L0_WEIGHT_PAGES;
constexpr uint32_t refill = 20;
constexpr uint32_t packet = 5;
constexpr uint32_t stripe = 10;
static_assert(pages <= tiles && pages % refill == 0 && tiles % refill == 0 && refill % stripe == 0);
static_assert(tiles % stripe == 0 && stripe == 2 * packet);
}  // namespace qc
