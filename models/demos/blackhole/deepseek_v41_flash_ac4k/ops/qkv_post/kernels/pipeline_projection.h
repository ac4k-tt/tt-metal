// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "norm_row.h"
#include "output.h"
#include "pipeline_layout.h"
#include "wqb_plan.h"

namespace qkv_post {
// Common runtime arguments from pipeline.py, shared by both data movers.
enum Address : uint32_t {
    CONTROL,
    QR,
    ANGLES,
    HEADS,
    INPUT,
    RELAY_XY,
    CORNERS = RELAY_XY + 4,
    WQB = CORNERS + 4,
    GAMMA,
    KV_GAMMA,
    WIQ,
    INDEX_Q,
    DRAFT_CACHE = WIQ,
    CURRENT_WQB = WIQ,
    WIQ_DESTINATION,
    WIQ_FUTURE
};
inline uint32_t arg(uint32_t id) { return get_common_arg_val<uint32_t>(id); }
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr auto dram = TensorAccessorArgs<2>();
constexpr auto l1 = TensorAccessorArgs<dram.next_compile_time_args_offset()>();
#ifdef QKV_HEADS_DRAM
constexpr auto head_pages = dram;
#else
constexpr auto head_pages = l1;
#endif

// NoC0 streams the long packets. NoC1 can take the short packet before gathering activations.
// Every CB spans this worker's entire operand. No page is reused in a call.
inline void stream_weights() {
    const auto job = Strip(qkv_post::job_arg<0>());
    const auto output = TensorAccessor(head_pages, arg(HEADS), 2048);
    Destinations<rows> dst;
    {
        constexpr uint32_t length = 40 - QKV_PREFIX;
        constexpr uint32_t first = QKV_PREFIX / 5;
        constexpr uint32_t blocks = 9 - first;
        constexpr uint32_t page = 1088;
        static_assert(QKV_PREFIX == 0 || QKV_PREFIX == 10);
        // Prefill stores [1280,4096] in K-major order with 16 columns per head.
        static_assert(QKV_PREFIX == 0);
        const auto weight = TensorAccessor(dram, arg(WQB), page);
        const uint32_t col = (job.head - 1) * 16 + job.tile;
        cb_reserve_back(1, job.count * length);
        const auto target = get_write_ptr(1);
        auto issue = [&](uint32_t i) {
            const uint32_t start = block_start(i);
            for (uint32_t k = start; k < start + block_size(i); ++k) {
                for (uint32_t j = 0; j < job.count; ++j) {
                    noc_async_read_one_packet(
                        weight.get_noc_addr(k * 128 + col + j), target + (k * job.count + j) * page, page);
                }
            }
        };
        // Hide the control read behind one bounded Wqb request. The
        // address is valid for every mask, including an empty group.
        issue(0);
        cb_wait_front(2, 1);
        auto* ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(2));
        if (!ctrl[2]) {
            noc_async_read_barrier();
            return;
        }
        dst.prepare(output, job.tile, job.head);
        for (uint32_t i = 0; i < blocks; ++i) {
            noc_async_read_barrier();
            if (i + 1 < blocks)
                issue(i + 1);
            cb_push_back(1, job.count * block_size(first + i));
        }
    }
    dst.preset();
    cb_wait_front(4, job.count);
    if (job.count == 1)
        dst.template scatter<0, rows / 2>(get_read_ptr(4));
    else
        dst.scatter(get_read_ptr(4));
    noc_async_write_barrier();
    {
        DeviceZoneScopedN("POST_Q0");
    }
}

inline void consume_activations() {
    const auto pairs = TensorAccessor(l1, arg(ANGLES), 128);
    const auto output = TensorAccessor(head_pages, arg(HEADS), 2048);
    const auto job = Strip(qkv_post::job_arg<0>());
    cb_reserve_back(2, 1);
    const auto header = get_write_ptr(2);
    const auto control = TensorAccessor(dram, arg(CONTROL), 128);
    noc_async_read_one_packet(control.get_noc_addr(1), header, 128);
    noc_async_read_barrier();
    auto* ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(header);
    cb_push_back(2, 1);
    Noc noc;
    experimental::CB angle(2), result(4);
    Destinations<rows> dst;
    dst.prepare(output, job.tile + job.count - 1, job.head);
    if (ctrl[2]) {
        if (job.count == 1) {
            angle.reserve_back(1);
            noc.async_write_zeros(angle, 2048);
            noc.write_zeros_l1_barrier();
            for (uint32_t u = 0; u < rows / 6; ++u) {
                if (!(ctrl[2] & (1u << u)))
                    continue;
                const uint32_t desc = ctrl[4 + u];
                for (uint32_t j = 0; j < (desc & 255); ++j) {
                    const auto src = pairs.get_noc_addr((desc >> 8) + j) + (job.tile - 14) * 64;
                    const uint32_t to = angle.get_write_ptr() + qkv_norm::offset(6 * u + j);
                    noc_async_read_one_packet(src, to, 32);
                    noc_async_read_one_packet(src + 32, to + 512, 32);
                }
            }
            noc_async_read_barrier();
            angle.push_back(1);
        }
        cb_reserve_back(0, 40);
        for (uint32_t i = 0; i < 4; ++i) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(i)), 1);
            cb_push_back(0, 10);
        }
    } else {
        // Clear both halves without waiting for a compute worker on an
        // empty TP group. In lookahead mode the weight cycle still advances.
        result.reserve_back(job.count);
        noc.async_write_zeros(result, job.count * 2048);
        noc.write_zeros_l1_barrier();
        result.push_back(job.count);
    }
    dst.preset();
    result.wait_front(job.count);
    const uint32_t src = get_read_ptr(4);
    if (job.count == 1) {
        if (ctrl[2])
            dst.template scatter<rows / 2, rows / 2>(src);
        else
            dst.scatter(src);
    } else {
        dst.scatter(src + 2048);
        if (!ctrl[2]) {
            dst.prepare(output, job.tile, job.head);
            dst.scatter(src);
        }
    }
    noc_async_write_barrier();
    {
        DeviceZoneScopedN("POST_Q");
    }
}
}  // namespace qkv_post
