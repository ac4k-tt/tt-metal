// SPDX-License-Identifier: Apache-2.0
#include "blocks.hpp"
using namespace keys;

// A BFP8_B face row always contains one exponent and 16 mantissas.
// The change from column interleaving to a contiguous block is a
// permutation of complete face rows; no value is requantized.
inline void transpose(uint32_t round, uint32_t group, uint32_t column, uint32_t output) {
    const uint32_t base = payload(round * 8) + column * tile;
    for (uint32_t face = 0; face < 4; ++face) {
        for (uint32_t r = 0; r < 16; r += 4) {
            const uint32_t slot = group * 4 + (face / 2) * 2 + r / 8;
            const uint32_t s = (slot / 16) * 32 + (face % 2) * 16 + (slot % 16);
            const uint32_t d = face * 16 + r;
            uint32_t exponents = 0;
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t p = base + ((r + j) % 8) * bytes;
                const uint32_t exponent = (word(p)[s / 4] >> (8 * (s % 4))) & 255;
                exponents |= exponent << (8 * j);
                const auto in = word(p + 64 + s * 16);
                const auto out = word(output + 64 + (d + j) * 16);
                for (uint32_t k = 0; k < 4; ++k) {
                    out[k] = in[k];
                }
            }
            word(output)[d / 4] = exponents;
        }
    }
}

void kernel_main() {
    constexpr uint32_t chunk = get_compile_time_arg_val(1);
    const Plan plan;
    const uint32_t band = plan.w % 5, layer = band < 3 ? band : 3;
    const uint32_t per = layer == 3 ? chunk / 32 : chunk / 64;
    const uint32_t own = per / 4, target = plan.id / 8;
    const auto dst = TensorAccessor(TensorAccessorArgs<2>(), get_common_arg_val<uint32_t>(tables + layer), tile);
    for (uint32_t i = plan.w, round = 0; i < plan.length; i += workers, ++round) {
        const uint32_t b = plan.first + i / 5;
        const uint32_t begin = (layer == 3 ? 2 * b + band - 3 : b) * 8;
        wait(get_semaphore(2), round + 1);
        for (uint32_t t = 0; t < 8; ++t) {
            const uint32_t entry = begin + t;
            if ((entry % per) / own != target) {
                continue;
            }
            const uint32_t local = (entry / per) * own + entry % own;
            const uint32_t out = get_write_ptr(3);
            for (uint32_t c = 0; c < 4; ++c) {
                transpose(round, t, c, out + c * tile);
                noc_async_write<tile>(out + c * tile, dst.get_noc_addr(local * 4 + c), tile);
            }
            noc_async_writes_flushed();
        }
    }
    noc_async_write_barrier();
}
