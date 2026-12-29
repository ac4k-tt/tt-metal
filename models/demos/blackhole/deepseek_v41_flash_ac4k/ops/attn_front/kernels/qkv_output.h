// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/debug/kernel_profiler.hpp"

// Exactly one producer reports final visibility for each projection.
// The data mover owns restored and zero tiles, PACK owns direct tiles.
inline void qkv_ready() {
    {
        DeviceZoneScopedN("AF_PACK");
    }
    {
        DeviceZoneScopedN("AF_QKV");
    }
}
