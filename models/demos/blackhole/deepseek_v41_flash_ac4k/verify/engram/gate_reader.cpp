// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/debug/waypoint.h"
#include "api/debug/kernel_profiler.hpp"
#include "worker_id.h"
#include "gate_packet.h"
#include "gate_partials.h"
#include "key_slots.h"
#include "phrase_tiles.h"
#include "weight_halves.h"
#include "residual_io.h"
#include "gate_order.h"

inline uint32_t gate_arg(uint32_t word) { return get_common_arg_val<uint32_t>(word); }
#include "live_packet.h"

namespace {
inline void wait_sem(uint32_t i, uint32_t n) {
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(i)), n);
}
inline uint64_t remote(uint32_t xy, uint32_t offset) { return get_noc_addr(xy & 255, xy >> 8, offset); }
constexpr uint32_t tile = 4096;
}  // namespace

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    using E = engram::ProjectionE;
    static_assert(E::height == 32 || T == 12);
    constexpr uint32_t kv_bytes = T <= 16 ? 1024 : 2048;
    constexpr auto cx = TensorAccessorArgs<1>();
    constexpr auto cw = TensorAccessorArgs<cx.next_compile_time_args_offset()>();
    constexpr auto cy = TensorAccessorArgs<cw.next_compile_time_args_offset()>();
    constexpr auto cc = TensorAccessorArgs<cy.next_compile_time_args_offset()>();
    constexpr auto ct_rows = TensorAccessorArgs<cc.next_compile_time_args_offset()>();
    const uint32_t worker = engram::column(get_absolute_logical_x(), get_absolute_logical_y());
    const uint32_t lane = worker % 40;
    constexpr uint32_t streams = 2;
    const uint32_t first = worker / 40 * 2;
    static constexpr uint32_t peers[40] = {ENGRAM_PEERS};
    const uint32_t peer = peers[lane];
    [[maybe_unused]] const auto x = TensorAccessor(cx, gate_arg(0), tile);
    [[maybe_unused]] const auto w = TensorAccessor(cw, gate_arg(1), tile);
    const auto y = TensorAccessor(cy, gate_arg(2), tile);
    const auto ctrl = TensorAccessor(cc, gate_arg(3), 128);
#if defined(ENGRAM_IDLE)
    cb_reserve_back(6, 1);
#endif
    [[maybe_unused]] const uint32_t role = engram::phrase_role(worker);
    const uint32_t scratch = get_write_ptr(6);
    noc_async_read_set_trid(2);
    noc_async_read(ctrl.get_noc_addr(1), scratch, 32);
    // Each of the first 48 roles owns four contiguous 32-column tiles.
    // The entire CB11 stays read-only after publication until program exit.
    static_assert(streams == 2 && (T == 12 || T == 24));
    constexpr uint32_t row_arg = 8;
    constexpr uint32_t groups = T / 12;
    auto fetch_codes = [&]() {
        constexpr uint32_t page_bytes = 2048 * groups;
        const auto rows = TensorAccessor(ct_rows, gate_arg(row_arg), page_bytes);
        cb_reserve_back(18, 1);
        const uint32_t page = gate_arg(row_arg + 1) * 48 + role;
        noc_async_read_set_trid(1);
        noc_async_read<page_bytes>(rows.get_noc_addr(page), get_write_ptr(18), page_bytes);
    };
    // Only masking depends on the header. All fixed-size pages are
    // allocated even when the entire DP group is idle.
    if (role < 48)
        fetch_codes();
    noc_async_read_barrier_with_trid(2);
    noc_async_read_set_trid(0);
    auto header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    const auto layout = LivePacket<T / 6>::from_header(header);
    // Publish the immutable DMA result before any wait on BRISC's CB8.
    // Each gate's two DMs must agree on whether to wait for remote KV.
    const bool idle = layout.empty();
    cb_push_back(6, 1);
    const bool small = layout.compact();
    const uint32_t column_bytes = layout.column_bytes();
    const uint32_t compact_bytes = 4 * column_bytes;
    const uint32_t first_token = layout.token;
#ifdef ENGRAM_K3TILE
    static_assert(T == 24 && ENGRAM_K3TILE >= 8);
    const uint32_t producer_token = first_token;
    if (role < 48)
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ENGRAM_K3TILE)), producer_token);
#endif
    // The last N roles never produce E. Send each projection worker
    // one early, immutable control token for both its DM paths. No
    // dependence on the scatter exchange, the X fetch, or the E decoder.
    static constexpr uint32_t control_targets[] = {ENGRAM_PROJ_XY};
    constexpr uint32_t first_sender = 80 - sizeof(control_targets) / sizeof(uint32_t);
    static_assert(first_sender >= 48);
    if (role >= first_sender) {
        noc_semaphore_inc(remote(control_targets[role - first_sender], get_semaphore(ENGRAM_CTRLW)), first_token);
    }
#if defined(ENGRAM_K3TILE)
    constexpr bool planar = true;
#else
    constexpr bool planar = false;
#endif
    auto restore_short = [&](uint32_t packed, uint32_t dst) {
        for (uint32_t k = 0; k < 4; ++k) {
            layout.pieces<planar>([&](uint32_t face, uint32_t encoded, uint32_t bytes) {
                if constexpr (engram::folded_kv) {
                    engram::DensePacket<kv_bytes>::place(
                        k,
                        face,
                        packed + k * column_bytes + encoded,
                        bytes,
                        [&](uint32_t offset, uint32_t src, uint32_t n) {
                            noc_async_read<1088>(get_noc_addr(src), dst + offset, n);
                        });
                } else {
                    noc_async_read<1088>(
                        get_noc_addr(packed + k * column_bytes + encoded), dst + k * kv_bytes + face, bytes);
                }
            });
        }
        noc_async_read_barrier();
    };
    const uint32_t compact_slot = get_write_ptr(7) + 40960;
    if (role < 48) {
        // One contiguous page per 128 columns. A word encodes three
        // separate physical rows. Mask each code independently so even
        // an adversarial idle row cannot alter a live row in the word.
        cb_reserve_back(20, 1);
        auto mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(20));
        for (uint32_t row = 0; row < groups * 4; ++row) {
            uint32_t code_mask = 1u << 30;
            for (uint32_t j = 0; j < 3; ++j) {
                const uint32_t t = row / 4 * 12 + row % 4 + 4 * j;
                if ((header[2] & (1u << (t / 6))) && t % 6 < (header[4 + t / 6] & 255)) {
                    code_mask |= 511u << (9 * j);
                }
            }
#pragma GCC unroll 16
            for (uint32_t i = 0; i < 16; ++i) mask[row * 16 + i] = code_mask;
        }
        cb_push_back(20, 1);
        noc_async_read_barrier_with_trid(1);
        noc_async_read_set_trid(0);
        cb_push_back(18, 1);
    }
    // A single contiguous read per X tile avoids a queue of 64-byte
    // requests interspersed with the same bank's weight stream. Each
    // physical row is allocated, but only valid rows may reach the SFPU.
    cb_reserve_back(1, 8);
    const uint32_t xb = get_write_ptr(1);
    constexpr uint32_t scale_pages = 1;
    cb_reserve_back(2, scale_pages);
    const uint32_t wb = get_write_ptr(2);
    [[maybe_unused]] constexpr uint32_t xbytes = T <= 16 ? 2048 : 4096;
    auto read_xw = [&] {
        {
            // The model keeps four FP32 gain vectors in one tiled row.
            // Each worker needs two streams of four adjacent column tiles.
            for (uint32_t stream = 0; stream < 2; ++stream) {
                const uint32_t row = (worker / 40) * 2 + stream;
                for (uint32_t j = 0; j < 4; ++j) {
                    const uint32_t col = (worker % 40) * 4 + j;
                    for (uint32_t side = 0; side < 2; ++side) {
                        const auto src = w.get_noc_addr(col, side * 1024 + row * 64);
                        const uint32_t dst = wb + stream * 2048 + side * 1024 + j * 256;
                        for (uint32_t copy = 0; copy < 4; ++copy) {
                            noc_async_read_one_packet(src, dst + copy * 64, 64);
                        }
                    }
                }
            }
        }
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t k = (i + worker / 2) % 4, h = i / 4;
            const uint32_t col = (first + h) * 160 + lane * 4 + k;
            const uint32_t base = (h * 4 + k) * tile;
            if (header[2]) {
                {
                    noc_async_read<xbytes>(x.get_noc_addr(col), xb + base, xbytes);
                }
            }
        }
    };
    read_xw();
    // Both counters belong to K2/K3/V readers. Those readers only SEND
    // a V notice to their lower numbered peer, leaving local slot 5 free.
    const bool publish_e = worker == 48;
    constexpr uint32_t e_root = ENGRAM_E_ROOT, e_count = 48, e_slot = 5;
    if (role < 48) {
#ifdef ENGRAM_K3TILE
        cb_wait_front(11, layout.short_operand() ? 2 : 4);
#else
        cb_wait_front(11, E::pages);
#endif
        // Transaction i on DM p of worker d needs E[(2*(d+i)+p)%48].
        // Direct notices use 0/1, 2/3 and optionally 6/7. On projection
        // cores, 4 is reserved for the launch delay or the odd E set.
        static constexpr uint32_t proj_xy[] = {ENGRAM_PROJ_XY};
        constexpr uint32_t notices = 2;
        for (uint32_t i = 0; i < notices; ++i) {
            const uint32_t token = i == 0 ? first_token : 1;
            const uint32_t slot = (i == 2 ? 6 : 2 * i) + (role & 1);
            engram::Halves::publish(
                role, i, [&](uint32_t id) { noc_semaphore_inc(remote(proj_xy[id], get_semaphore(slot)), token); });
        }
        noc_semaphore_inc(remote(e_root, get_semaphore(5)), 1);
    } else if (publish_e) {
        wait_sem(5, e_count);
        const uint32_t sem = get_semaphore(5);
        const uint32_t signal = get_semaphore(e_slot);
        constexpr uint32_t boxes[] = {ENGRAM_TREE_BOXES};
        for (uint32_t i = 0; i < sizeof(boxes) / sizeof(uint32_t); i += 4) {
            const uint32_t x0 = boxes[i], y0 = boxes[i + 1], x1 = boxes[i + 2], y1 = boxes[i + 3];
            const uint32_t n = (x1 - x0 + 1) * (y1 - y0 + 1);
            if (n == 1) {
                noc_async_write(sem, get_noc_addr(x0, y0, signal), sizeof(uint32_t));
            } else {
                const uint64_t addr = noc_index == 1 ? get_noc_multicast_addr(x1, y1, x0, y0, signal)
                                                     : get_noc_multicast_addr(x0, y0, x1, y1, signal);
                noc_semaphore_set_multicast(sem, addr, n);
            }
        }
        noc_async_write_barrier();
    }
    if (small) {
        // Zero once during the projection. Incoming payloads do not
        // touch CB0 in this mode, even when earlier ranks finish first.
        const uint32_t base = get_write_ptr(0);
        noc_async_read_one_packet_set_state(get_noc_addr(MEM_ZEROS_BASE), 512);
        constexpr uint32_t tiles = 3 * engram::inbox_tiles;
        for (uint32_t offset = 0; offset < tiles * kv_bytes; offset += 512)
            noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, base + offset);
        noc_async_read_barrier();
    }
    const uint32_t inbox = get_write_ptr(0);
    WAYPOINT("CB08");
    // With split X, CB8 also fences the peer loads before any zero fill,
    // CB1 publication or use by the SFPU. The local reads drain below.
    cb_wait_front(8, 1);
    // Each inbox slot is written once. Signal one immutable 128-column
    // block after both the projection and its X/w inputs are visible.
    constexpr uint32_t head = 0;
    auto partial = [&](uint32_t stream) {
        WAYPOINT("SUMS");
        cb_wait_front(3, 1);
        const uint32_t root = gate_arg(4 + stream);
        // Two interleaved 32-lane vectors occupy four whole face rows.
        constexpr uint32_t partial_bytes = ((3 * ENGRAM_STAT_BANDS + 1) / 2) * 256;
        static_assert(partial_bytes <= engram::RootLayout::vector_stride * 128);
        const uint32_t target = get_write_ptr(9) + engram::RootLayout::byte_offset(lane);
        noc_async_write(get_read_ptr(3), remote(root, target), partial_bytes);
#ifdef ENGRAM_TWIN
        static constexpr uint32_t extra[4] = {ENGRAM_EXTRA_ROOTS};
        noc_async_write(get_read_ptr(3) + partial_bytes, remote(extra[stream], target), partial_bytes);
#endif
        noc_async_write_barrier();
        // Four groups of ten. Root-local semaphores 0,5,6,7 are
        // independent of gate and projection semaphores on other cores.
        const uint32_t segment = lane / 10;
        noc_semaphore_inc(remote(root, get_semaphore(segment ? segment + 4 : 0)), 1);
#ifdef ENGRAM_TWIN
        noc_semaphore_inc(remote(extra[stream], get_semaphore(segment ? segment + 4 : 0)), 1);
#endif
        cb_pop_front(3, 1);
    };
    noc_async_read_barrier();
    noc_async_read_one_packet_set_state(get_noc_addr(MEM_ZEROS_BASE), 64);
    for (uint32_t t = 0; t < T; ++t) {
        if ((header[2] & (1u << (t / 6))) && t % 6 < (header[4 + t / 6] & 255))
            continue;
        const uint32_t addr = xb + (t / 16) * 2048 + t % 16 * 64;
        for (uint32_t k = 0; k < 8; ++k) {
            noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, addr + k * tile);
            noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, addr + k * tile + 1024);
        }
    }
    noc_async_read_barrier();
    cb_push_back(1, 8);
    cb_push_back(2, scale_pages);
    for (uint32_t local = 0; local <= streams; ++local) {
        const uint32_t h = local < streams ? first + (local ^ head) : 4;
        cb_reserve_back(0, engram::inbox_tiles);
        // Small packets cleared CB0 in full above. Keep those zeros in
        // place without waiting on V, stale flags or an unused CB7 slot.
        if (!idle) {
            if (h == 4 && first == 0) {
                // The paired worker owns V and forwards one local copy after
                // its Fabric arrival. Semaphore 5 is otherwise used only by roots.
                wait_sem(5, 1);
            } else {
                auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(7) + 32000 + 32 * h);
                WAYPOINT("FLAG");
                noc_semaphore_wait(flag, 1);
            }
            if (small)
                restore_short(compact_slot + local * compact_bytes, inbox + engram::inbox_tiles * local * kv_bytes);
        }
        cb_push_back(0, engram::inbox_tiles);
        if (local < streams) {
            partial(h);
        } else if (h == 4 && first == 2) {
            if (idle)
                continue;
            const uint32_t v = inbox + 2 * engram::inbox_tiles * kv_bytes;
            if (small) {
                const uint32_t src = compact_slot + 2 * compact_bytes;
                noc_async_write(src, remote(peer, src), compact_bytes);
            } else
                noc_async_write(v, remote(peer, v), 3 * kv_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(remote(peer, get_semaphore(5)), 1);
        }
    }
    constexpr uint32_t flip = 0;
    auto publish_gate = [&](uint32_t h) {
        WAYPOINT("GATE");
        wait_sem(1 + h, 1);
#ifdef ENGRAM_TWIN
        // The paired worker owns the other two stream IDs, so these
        // otherwise unused local flags can name the second token half.
        wait_sem(1 + (h ^ 2), 1);
#endif
        cb_reserve_back(4, 1);
        cb_push_back(4, 1);
    };
    for (uint32_t h = first; h < first + streams; ++h) publish_gate(h ^ flip);
    // CB5 holds the complete output. Each page stays immutable
    // through the final write barrier.
    for (uint32_t item = first; item < first + streams; ++item) {
        const uint32_t h = item ^ flip;
        WAYPOINT("WAIT");
        cb_wait_front(5, 4 * (item - first + 1));
        for (uint32_t j = 0; j < 4; ++j) {
            if (engram::peer_store(item, j, lane))
                continue;
            // Rotate the first tile across pairs of adjacent workers.
            const uint32_t k = engram::store_tile(lane, h, j);
            const uint32_t col = h * 160 + lane * 4 + k;
            const uint32_t src = get_read_ptr(5) + ((item - first) * 4 + k) * tile;
            engram::write_residual<(T <= 16 ? 2048 : 4096)>(src, y, col);
        }
    }
    // CB5 is immutable through both NoC write barriers. Semaphore 6
    // on a gate core is private to the two data movement processors.
    wait_sem(6, 1);
    noc_async_write_barrier();
    cb_pop_front(5, streams * 4);
    noc_async_atomic_barrier();
}
