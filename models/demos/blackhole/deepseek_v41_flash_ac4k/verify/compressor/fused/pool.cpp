// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/pack_untilize.h"

#ifdef TRISC_MATH
#include "ckernel_sfpu_sigmoid.h"

namespace ckernel::sfpu {
// FP32 in all four DST tiles. Keep the two differences, full-precision
// sigmoid and interpolation local. The packer rounds x once to BF16.
template <int Offset, int Vectors>
sfpi_inline void interpolate_face() {
    using namespace sfpi;
#pragma GCC unroll 2
    for (int i = 0; i < Vectors; ++i) {
        const vFloat prev_s = dst_reg[32 + Offset + i], s = dst_reg[96 + Offset + i];
        const vFloat gate = _sfpu_sigmoid_<true>(prev_s - s);
        const vFloat prev_v = dst_reg[Offset + i], v = dst_reg[64 + Offset + i];
        dst_reg[64 + Offset + i] = (prev_v - v) * gate + v;
    }
}

inline void interpolate() {
    // Two SFPU vectors cover a four-row band, one per column parity.
    // A six-row slot needs both vectors in the second band as well.
    constexpr int vectors = CP_U == 1 ? 4 : CP_U == 2 ? 6 : 8;
    interpolate_face<0, vectors>();
    interpolate_face<8, vectors>();
    if constexpr (CP_U == 4) {
        interpolate_face<16, 4>();
        interpolate_face<24, 4>();
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    compute_kernel_hw_startup(0, 0, 2);
    cb_wait_front(18, 1);
    if (!*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_tile_address(18, 0)))
        return;
    copy_init(0);
    sigmoid_tile_init();
    pack_untilize_dest_init<1>(2);
    cb_reserve_back(2, 1);
    tile_regs_acquire();
    cb_wait_front(0, 4);
    for (uint32_t i = 0; i < 4; ++i) copy_tile(0, i, i);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::interpolate, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    pack_untilize_dest<1, 1, false, false, 32, 2>(2);
    tile_regs_release();
    cb_push_back(2, 1);
}
