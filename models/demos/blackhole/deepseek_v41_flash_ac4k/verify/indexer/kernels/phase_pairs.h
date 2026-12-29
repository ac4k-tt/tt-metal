// SPDX-License-Identifier: Apache-2.0
#pragma once

// VerifyL0 writes a packed BF16 (cos,sin) vector per live query. The register
// rotation reads [cos,cos,...,sin,sin,...] from four 32x32 face-major tiles.
// Work in 32-bit words to preserve the original BF16 payloads exactly.
template <class Ptr>
inline void indexer_expand_pairs(Ptr tiles, Ptr pairs, Ptr controls, uint32_t rows) {
    uint32_t packed = 0;
    for (uint32_t u = 0; u < 4; ++u) {
        const uint32_t n = (6 * u < rows && controls[16 * u]) ? controls[16 * u + 1] : 0;
        for (uint32_t j = 0; j < 6; ++j) {
            const uint32_t row = 6 * u + j;
            const uint32_t offset = (row / 16) * 256 + (row % 16) * 8;
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t cs = j < n ? pairs[(packed + j) * 32 + i] : 0x00003f80;
                const uint32_t dst = offset + (i / 16) * 512 + ((i / 8) % 2) * 128 + i % 8;
                tiles[dst] = (cs & 0xffff) | (cs << 16);
                tiles[dst + 1024] = (cs & 0xffff0000) | (cs >> 16);
            }
        }
        packed += n;
    }
    for (uint32_t t = 0; t < 4; ++t) {
        for (uint32_t f = 0; f < 2; ++f) {
            for (uint32_t i = 0; i < 64; ++i) {
                tiles[t * 512 + f * 128 + 320 + i] = t < 2 ? 0x3f803f80 : 0;
            }
        }
    }
}
