// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "slots.h"
#include "relay_layout.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "qkv_output.h"
#include "qkv_packets.h"

#ifndef AF_QKV_WEIGHT_AT
#define AF_QKV_WEIGHT_AT 0
#endif

template <bool half, bool compact = false>
inline void project_tiles([[maybe_unused]] uint32_t rows = 0) {
    constexpr bool restore = compact;
    constexpr uint32_t h = half ? 26 : grouped_h ? 27 : 22;
    static_assert(!grouped_h || !restore);
    // B8 aliases CB27 to the output shard. Only the fallback B16
    // scatter uses a separate scratch tile and releases it to BRISC.
    constexpr uint32_t output = restore ? 27 : 10;
    // Only the historical isolated control uses every other half-page.
    // In the matched control CB22 has the same contents as the pipeline.
    constexpr uint32_t stride = 1;
    // Only compact B16 changes shape after startup. The weight in
    // SrcA retains the same tile geometry in both layouts.
    if constexpr (compact) {
        static_assert(half && AF_ROWS == 24);
        reconfig_full_operand_srcb(h);
    }
    matmul_init(h, 16);
    auto product = [](uint32_t k) {
        matmul_tiles(h, 16, grouped_h && !half ? relay_strip(k) : k * stride, k, 0);
    };
    if constexpr (restore) {
        pack_reconfig_data_format(27);
    }
    cb_wait_front(18, 1);
    if (!*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_tile_address(18, 0))) {
        return;
    }
    cb_reserve_back(output, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 160; i += 10) {
        constexpr uint32_t consumed = 0;
        cb_wait_front(22, i + 10);
        cb_wait_front(16, i + 5 - consumed);
#ifdef TRISC_UNPACK
        if (!i) {
            DeviceZoneScopedN("AF_MM_FIRST");
        }
        if (i == 80) {
            DeviceZoneScopedN("AF_MM_MID");
        }
        if (i == 150) {
            DeviceZoneScopedN("AF_MM_LAST");
        }
#endif
        for (uint32_t k = i; k < i + 5; ++k) {
            product(k);
        }
        if (i < 150) {
            cb_wait_front(16, i + 10 - consumed);
        }
        for (uint32_t k = i + 5; k < i + 10; ++k) {
            if (i == 150) {
                // cb_push_back publishes every tile of one packet together.
                // The wait through 155 above already covers any extension
                // of the leading packet. Keep the same multiply order.
                constexpr uint32_t waits = qkv_wait_mask<AF_TAIL_FIRST, AF_TAIL_PACKET>();
                if (waits == 31u || (waits >> (k - 155) & 1u)) {
                    cb_wait_front(16, k + 1 - consumed);
                }
#ifdef TRISC_UNPACK
                if (k == 155) {
                } else {
                }
#endif
            }
            product(k);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    {
        pack_tile<true>(0, half ? 27 : 10, 0);
    }
    tile_regs_release();
    cb_push_back(output, 1);
#if defined(TRISC_PACK) && defined(PROFILE_KERNEL)
    if constexpr (!restore) {
        // The profiler records the sharded tile after PACK drains. Without
        // profiling, firmware drains PACK at TRISC completion.
        ckernel::tensix_sync();
        qkv_ready();
    }
#endif
}

inline void qkv_compute() {
    // B8 always uses the 16-row views of CB22 and CB10.
    constexpr bool half = AF_ROWS == 12;
    compute_kernel_hw_startup<SrcOrder::Reverse>(half ? 26 : 22, 16, half ? 27 : 10);
    project_tiles<half>();
}
