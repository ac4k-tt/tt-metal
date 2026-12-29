// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "router_r_geometry.h"

namespace route_weight {
constexpr uint32_t panel_tiles = 20;
constexpr uint32_t half_tiles = panel_tiles / 2;
constexpr uint32_t tile_bytes = 2048;
constexpr uint32_t panel_bytes = panel_tiles * tile_bytes;
constexpr uint32_t upper_cb = 9;

inline bool dual_read(uint32_t bank) { return false; }
}  // namespace route_weight
