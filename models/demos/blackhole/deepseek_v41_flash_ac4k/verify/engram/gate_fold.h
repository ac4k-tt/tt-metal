// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ckernel::sfpu {
// Each group of eight lanes belongs to one token. Keep the original
// distances (4, 2, 1) within each sum. The other two dependency chains
// can issue between rotations without any change to the FP32 tree.
inline void fold_three_lanes(sfpi::vFloat& a, sfpi::vFloat& b, sfpi::vFloat& z) {
    using namespace sfpi;
    vFloat ra = subvec_shflror1(a);
    vFloat rb = subvec_shflror1(b);
    vFloat rz = subvec_shflror1(z);
#pragma GCC unroll 3
    for (unsigned step = 1; step < 4; ++step) {
        ra = subvec_shflror1(ra);
        rb = subvec_shflror1(rb);
        rz = subvec_shflror1(rz);
    }
    a = a + ra;
    b = b + rb;
    z = z + rz;
    ra = subvec_shflror1(a);
    rb = subvec_shflror1(b);
    rz = subvec_shflror1(z);
    a = a + subvec_shflror1(ra);
    b = b + subvec_shflror1(rb);
    z = z + subvec_shflror1(rz);
    a = a + subvec_shflror1(a);
    b = b + subvec_shflror1(b);
    z = z + subvec_shflror1(z);
}

struct FinalLanes {
    static inline void apply(sfpi::vFloat& a, sfpi::vFloat& b, sfpi::vFloat& z) { fold_three_lanes(a, b, z); }
};

// Once the 4,2,1 tree has folded a row, every finite lane has the same
// sum. Pack three four-row groups as A B C A A B C A in each subvector.
// Selection copies the FP32 bits. No value from another row is added.
template <typename Selector>
inline sfpi::vFloat pack_gate_bands(sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat c) {
    a = Selector::template take<6, 2>(a, b);
    return Selector::template take<6, 4>(a, c);
}

template <typename Selector>
inline void unpack_gate_bands(sfpi::vFloat packed, sfpi::vFloat& a, sfpi::vFloat& b, sfpi::vFloat& c) {
    using namespace sfpi;
    // Two rotations give C A A B repeated, in either rotation direction.
    // Combine half-periods to get A B and C A, then select even/odd lanes.
    vFloat half = subvec_shflror1(subvec_shflror1(packed));
    vFloat ab = Selector::template take<4, 4>(packed, half);
    vFloat ca = Selector::template take<4, 4>(half, packed);
    vFloat ba = subvec_shflror1(ab);
    a = Selector::template take<2, 2>(ab, ba);
    b = Selector::template take<2, 2>(ba, ab);
    c = Selector::template take<2, 2>(ca, subvec_shflror1(ca));
}
}  // namespace ckernel::sfpu
