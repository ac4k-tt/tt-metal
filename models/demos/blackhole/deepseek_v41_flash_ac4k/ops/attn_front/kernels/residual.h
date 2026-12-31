// SPDX-License-Identifier: Apache-2.0
#pragma once

constexpr uint32_t x_writer_groups = 2;
constexpr uint32_t x_reader_groups = 4 - x_writer_groups;
constexpr uint32_t x_reader_first_tile = 5 * x_writer_groups;

template <bool weights_pending>
constexpr uint32_t x_tag(uint32_t group) {
    // The writer can have four independent W_A blocks in flight on IDs 1..4.
    return (weights_pending ? 5 : 1) + group;
}

struct NoGateWork {
    void operator()() const {}
};

template <
    uint32_t T,
    bool dram,
    uint32_t first,
    uint32_t blocks,
    bool early = false,
    bool weights_pending = false,
    typename Accessor,
    typename GateWork = NoGateWork>
inline void read_residual(
    const Accessor& x, uint32_t k, uint32_t base, uint32_t z, uint32_t live, uint32_t vc, GateWork fill_gates = {}) {
    constexpr uint32_t step = 5;
    constexpr bool interleaved_l1 = !AF_LOCAL && !dram;
    static_assert((first == 0 || first == x_reader_first_tile) && first + blocks * step <= 20);
    static_assert(!interleaved_l1 || (first == 0 && blocks == 4));
    static_assert(!AF_LOCAL || (!dram && blocks == (first == 0 ? x_writer_groups : x_reader_groups)));
    static_assert(!early || AF_LOCAL);
    static_assert(!weights_pending || (AF_LOCAL && first == 0));
    if (live && !early) {
        const uint32_t length = live >> 16 ? 4096 : 2048;
        if constexpr (dram) {
            const uint64_t page = x.get_noc_addr(k);
            noc_async_read_one_packet_set_state<true>(page, length, vc);
            for (uint32_t g = 0; g < blocks; ++g) {
                noc_async_read_set_trid(g + 1);
#pragma GCC unroll 5
                for (uint32_t i = g * step; i < (g + 1) * step; ++i) {
                    noc_async_read_one_packet_with_state(static_cast<uint32_t>(page) + i * 4 * 4096, base + i * 4096);
                }
            }
        } else {
            // Throttle remote L1 requests. Drain each group before any
            // in-place clearing and before starting the DRAM weight reads.
            for (uint32_t g = 0; g < blocks; ++g) {
                for (uint32_t i = g * step; i < (g + 1) * step; ++i) {
                    noc_async_read_one_packet(x.get_noc_addr(k + 32 * i), base + i * 4096, length);
                }
                noc_async_read_barrier();
            }
        }
        if constexpr (!interleaved_l1) {
            noc_async_read_set_trid(0);
        }
    }
    constexpr uint32_t k3 = T == 12 ? 0x3cfu : 0x3cf3cfu;
    constexpr uint32_t k5 = (1u << T) - 1;
    constexpr bool pad_in_flight = false;
    // Gate values arrive on a different semaphore in CB28. Only CB0
    // is written here. CB20 still belongs to the pending X requests.
    fill_gates();
    for (uint32_t g = 0; g < blocks; ++g) {
        if constexpr (!interleaved_l1) {
            // An early read must finish before clearing even a fully
            // inactive group. Never wait on the default transaction ID.
            if (live || early) {
                noc_async_read_barrier_with_trid(x_tag<weights_pending>(g));
            }
        }
        if (g == blocks - 1) {
            if constexpr (first == 0) {
                DeviceZoneScopedN("AF_X_DMA");
            } else {
                DeviceZoneScopedN("AF_SECOND_DMA");
            }
        }
        auto clear = [&](uint32_t start, uint32_t rows) {
            const uint32_t dst = base + g * step * 4096 + (start / 16) * 2048 + start % 16 * 64;
            noc_async_write_one_packet_set_state(get_noc_addr(dst, noc_index), rows == 16 ? 2048 : rows * 64);
#pragma GCC unroll 5
            for (uint32_t i = 0; i < step; ++i) {
                noc_async_write_one_packet_with_state(z, dst + i * 4096);
                if (rows != 16)
                    noc_async_write_one_packet_with_state(z, dst + i * 4096 + 1024);
            }
        };
        if (live == k3) {
            clear(4, 2);
            if constexpr (T == 12) {
                clear(10, 6);
                clear(16, 16);
            } else {
                clear(10, 2);
                clear(16, 2);
                clear(22, 10);
            }
        } else if (live == k5) {
            if constexpr (pad_in_flight) {
                // The caller still waits for all zero writes before publishing.
                continue;
            } else if constexpr (T == 12) {
                clear(12, 4);
                clear(16, 16);
            } else {
                clear(24, 8);
            }
        } else {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t mask = (live >> (16 * f)) & 65535;
                for (uint32_t j = 0; j < 16;) {
                    if ((mask >> j) & 1) {
                        ++j;
                        continue;
                    }
                    const uint32_t start = j++;
                    while (j < 16 && !((mask >> j) & 1)) {
                        ++j;
                    }
                    clear(f * 16 + start, j - start);
                }
            }
        }
    }
    // The tagged waits above cover all local X requests. In the
    // overlapped path the writer drains W_A at its own consumption points.
    if constexpr (!weights_pending) {
        noc_async_read_barrier();
    }
}
