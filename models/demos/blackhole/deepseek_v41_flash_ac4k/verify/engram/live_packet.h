// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

// The same descriptor is reconstructed by each sender and each consumer.
// Its token fits in the existing phase-zero E handoff to projection NoC 0.
// A full K5 group retains the three-tile dense path. An empty group sends
// the first four (masked zero) rows so all TP8 credits still match.
template <uint32_t Slots>
struct LivePacket {
    static_assert(Slots == 2 || Slots == 4);
    static constexpr uint32_t all = (1u << Slots) - 1;
    uint32_t token;

    static constexpr bool dense_k3 = false;

    template <bool DenseK3 = dense_k3, typename Header>
    static LivePacket from_header(Header h) {
        const uint32_t active = h[2] & all;
        // Only the transport and projection layout change. The E decoder
        // still masks each slot from the original four-row control header.
        // Never widen a sparse group, even if its live count is the same.
        if constexpr (DenseK3) {
            if (active == all)
                return {1u};
        }
        bool six = false;
        for (uint32_t u = 0; u < Slots; ++u)
            if ((active & (1u << u)) && (h[4 + u] & 255) > 4)
                six = true;
        return {active == all && six ? 1u : 2u + active + (six ? 16u : 0u)};
    }

    bool full_k3() const { return token == 2 + all; }

    // Projection always consumes the original token. The local owner
    // alone may expand compact K3 into the dense folded destination,
    // which then supplies both the Fabric and the two V consumers.
    LivePacket delivered(bool expand) const { return {expand && full_k3() ? 1u : token}; }
    bool compact() const { return token != 1; }
    bool empty() const { return token == 2; }
    uint32_t mask() const { return compact() ? (empty() ? 1u : (token - 2) & all) : all; }
    uint32_t rows() const { return !compact() || token >= 18 ? 6 : 4; }

#ifdef ENGRAM_FIT16
    static constexpr bool pack_live = true;
#else
    static constexpr bool pack_live = false;
#endif
    // With a fixed four-row slot map only K3 fits. If the decoder packs
    // enabled slots, a K5 group of at most two slots also fits in 16 rows.
    template <bool Fit = pack_live>
    bool short_operand() const {
        static_assert(Slots == 4);
        if constexpr (!Fit)
            return rows() == 4;
        const auto m = mask();
        const auto rest = m & (m - 1);
        return rows() == 4 || !(rest & (rest - 1));
    }

    uint32_t column_bytes() const {
        // Each 32-column tile contains two 16-column faces per row.
        const uint32_t m = mask();
        const uint32_t pairs = (m & 5u) + ((m >> 1) & 5u);
        const uint32_t live = (pairs & 3u) + (pairs >> 2);
        return live * rows() * 64;
    }

    // In split gates V always follows the two keys, even if the keys
    // were swapped. The two workers use identical local CB addresses.
    struct ValueBlock {
        uint32_t addr;
        uint32_t size;
    };
    // Full K3 can occupy two out of three physical tiles per CB0
    // slot. The stride must still match the CB0 consumer and every
    // relay, even though the packet omits the unused third tile.
    struct Target {
        uint32_t base, stride, bytes;
    };
    Target folded_target(uint32_t dense, uint32_t packed, bool direct) const {
        constexpr uint32_t pitch = 3 * Slots * 512;
        const uint32_t size = compact() ? 4 * column_bytes() : pitch;
        const bool staged = compact() && !(direct && full_k3());
        return {staged ? packed : dense, staged ? size : pitch, size};
    }
    ValueBlock folded_value(uint32_t dense, uint32_t packed, bool direct = false) const {
        if (empty())
            return {0, 0};
        const auto dst = folded_target(dense, packed, direct);
        return {dst.base + 2 * dst.stride, dst.bytes};
    }

    // Enumerate disjoint pieces inside one BF16 tile. Rows 6u..6u+3
    // always share a face. Rows 16,17 of slot 2 start in the next face.
    template <bool Planar = false, bool Projected = false, bool Fit = pack_live, typename Copy>
    void pieces(Copy copy) const {
        static_assert(!Projected || (Planar && Slots == 4));
        if constexpr (Fit) {
            static_assert(Planar && Slots == 4);
            if (short_operand<true>()) {
                // One contiguous run per face, in ascending active slot
                // order. The receiver alone restores the fixed 6*u rows.
                const uint32_t plane_bytes = column_bytes() / 2;
                if constexpr (Projected) {
                    copy(0, 0, plane_bytes);
                    copy(512, plane_bytes, plane_bytes);
                } else {
                    uint32_t encoded = 0;
                    for (uint32_t u = 0; u < Slots; ++u) {
                        if (!(mask() & (1u << u)))
                            continue;
                        const uint32_t t = 6 * u;
                        const uint32_t first = (t / 16) * 1024 + (t % 16) * 32;
                        const uint32_t count = (u == 2 ? 4 : rows()) * 32;
                        copy(first, encoded, count);
                        copy(first + 512, encoded + plane_bytes, count);
                        encoded += count;
                        // The last pair of slot 2 begins at logical row 16.
                        if (u == 2 && rows() == 6) {
                            copy(1024, encoded, 64);
                            copy(1536, encoded + plane_bytes, 64);
                            encoded += 64;
                        }
                    }
                }
                return;
            }
            if (compact()) {
                // Only three six-row slots remain. Each number indexes
                // a 32-byte row of a face. Join live runs even across
                // adjacent faces and use the same map on the receiver.
                uint32_t encoded = 0;
                auto run = [&](uint32_t begin, uint32_t end) {
                    const auto bytes = (end - begin) * 32;
                    copy(begin * 32, encoded, bytes);
                    encoded += bytes;
                };
                switch (mask()) {
                    case 7:  // Logical rows [0,18).
                        run(0, 34);
                        run(48, 50);
                        break;
                    case 11:  // [0,12) and [18,24).
                        run(0, 12);
                        run(16, 28);
                        run(34, 40);
                        run(50, 56);
                        break;
                    case 13:  // [0,6) and [12,24).
                        run(0, 6);
                        run(12, 22);
                        run(28, 40);
                        run(48, 56);
                        break;
                    case 14:  // [6,24).
                        run(6, 16);
                        run(22, 40);
                        run(48, 56);
                        break;
                }
                return;
            }
        }
        // The full B16/K3 packet is already a contiguous 16x32 tile.
        // Keep its face order across the link. Partial group packets
        // retain the ordinary pair of per-slot face fragments.
        const bool plane = Planar && Slots == 4 && rows() == 4 && mask() == all;
        uint32_t dst = 0;
        for (uint32_t u = 0; u < Slots; ++u) {
            if (!(mask() & (1u << u)))
                continue;
            const uint32_t t = 6 * u;
            const uint32_t first = Projected && rows() == 4 ? 128 * u : (t / 16) * 1024 + (t % 16) * 32;
            copy(first, plane ? 128 * u : dst, 128);
            copy(first + 512, plane ? 128 * u + 512 : dst + 128, 128);
            dst += 256;
            if (rows() == 6) {
                const uint32_t last = ((t + 4) / 16) * 1024 + ((t + 4) % 16) * 32;
                copy(last, dst, 64);
                copy(last + 512, dst + 64, 64);
                dst += 128;
            }
        }
    }
};
