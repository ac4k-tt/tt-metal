// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/debug/waypoint.h"
#include "worker_id.h"
#include "gate_routes.h"
#include "gate_partials.h"
#include "gate_padding.h"

void kernel_main() {
    constexpr bool local = false;
    const uint32_t index = engram::root(get_absolute_logical_x(), get_absolute_logical_y(), local);
    static constexpr uint32_t coords[80] = {ENGRAM_GATE_XY};
    auto gate_at = [&](uint32_t lane) { return coords[40 * ((index % 4) / 2) + lane]; };
    const uint32_t h = index % 4;
#ifdef ENGRAM_TWIN
    const uint32_t stream_flag = 1 + (index < 4 ? h : h ^ 2);
    [[maybe_unused]] const uint32_t segment_offset = index < 4 ? 0 : 512;
#else
    const uint32_t stream_flag = 1 + h;
    [[maybe_unused]] constexpr uint32_t segment_offset = 0;
#endif
    constexpr uint32_t gate_bytes = ((ENGRAM_STAT_BANDS + 1) / 2) * 256;
    // A gate is produced after all 40 partials. Each contributor has
    // already completed its X reads and used that stream's active rows.
    static_assert(gate_bytes == 512);
    const uint32_t gate_dst = engram::gate_in_x(get_write_ptr(9), h, index / 4);
    constexpr uint32_t chunk = engram::RootLayout::pages;
    cb_reserve_back(9, engram::RootLayout::total);
    using Routes = engram::GateRoutes<true, true>;
    constexpr uint32_t height = Routes::height;
    const bool contiguous = Routes::contiguous(gate_at);
    const uint32_t width = Routes::width(gate_at);
    WAYPOINT("ROOT");
    // The sender writes to a permanent lane offset before incrementing.
    // Publish only the next contiguous prefix, irrespective of arrival order.
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t sem = i ? i + 4 : 0;
        constexpr uint32_t expected = 10;
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)), expected);
        cb_push_back(9, chunk);
    }
    WAYPOINT("POST");
    cb_wait_front(10, 1);
    const uint32_t src = get_read_ptr(10);
    if (contiguous) {
        // Each partial arrived from a distinct gate reader, so all consumers
        // have started. The root sits outside every destination strip.
        auto strip = [=](uint32_t col, uint32_t addr) {
            const uint32_t first = gate_at(Routes::lane(col));
            const uint32_t x = first & 255, y = first >> 8, end = x + width - 1;
            return get_noc_multicast_addr(
                noc_index == 1 ? end : x,
                noc_index == 1 ? y + height - 1 : y,
                noc_index == 1 ? x : end,
                noc_index == 1 ? y : y + height - 1,
                addr);
        };
        const uint32_t sem = get_semaphore(stream_flag);
        // Send a linked data/flag pair through the SAME write_cmd_buf.
        // Release the reserved multicast path after each rectangle. Neither
        // source is recycled until the final barrier. A register-write
        // semaphore command here would use a different command buffer.
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), 1);
        for (uint32_t col = 0; col < Routes::columns; col += width) {
            noc_async_write_multicast<gate_bytes>(src + 3072, strip(col, gate_dst), gate_bytes, height * width, true);
            noc_async_write_multicast<4>(sem, strip(col, sem), 4, height * width, false);
        }
    } else {
        for (uint32_t i = 0; i < 40; ++i) {
            const uint32_t xy = gate_at(i);
            noc_async_write(src + 3072, get_noc_addr(xy & 255, xy >> 8, gate_dst), gate_bytes);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < 40; ++i) {
            const uint32_t xy = gate_at(i);
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(stream_flag)), 1);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
