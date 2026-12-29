// SPDX-License-Identifier: Apache-2.0
#pragma once
// On misses one tile generates 8 positions x 2 RoPE variants x 32 (cos,sin) pairs.
#include "stage_layout.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/trigonometry.h"
#include "api/dataflow/circular_buffer.h"

#if defined(TRISC_MATH)
#include "sfpi.h"
#include "ckernel_sfpu_conversions.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {
inline void fill_positions(uint32_t first) {
    using namespace sfpi;
    const vFloat window = dst_reg[0];
    const vFloat compressed = dst_reg[1];
    vFloat p = Converter::as_float(first);
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        dst_reg[4 * i] = p * window;
        dst_reg[4 * i + 2] = p * compressed;
        p = p + static_cast<float>(get_compile_time_arg_val(0));
    }
    for (int i = 0; i < 16; ++i) {
        // Reduce the rounded FP32 phase, never an accumulated angle. Split
        // pi/2 into short significands so q * part is exact at 1M positions.
        vFloat x = dst_reg[0];
        vFloat bias = sFloat16b(0x1.8p23f);
        vFloat q = x * 0.6366197723675814f + bias;
        vInt quadrant = as<vInt>(q);
        q = q - bias;
        vFloat a = x - q * 1.625f;
        a = a + q * 0.0546875f;
        a = a - q * 0.00048828125f;
        a = a + q * 4.291534423828125e-6f;
        a = a + q * 1.6391277313232422e-7f;
        a = a - q * 9.920935796805405e-10f;
        vFloat z = a * a;
        vFloat s = (2.75573192e-6f * z - 1.98412698e-4f) * z + 8.33333333e-3f;
        s = s * z - 1.66666667e-1f;
        s = s * (z * a) + a;
        vFloat c = (-2.75573192e-7f * z + 2.48015873e-5f) * z - 1.38888889e-3f;
        c = (c * z + 4.16666667e-2f) * z - 0.5f;
        c = c * z + 1.0f;
        v_if((quadrant & 1) != 0) {
            vFloat old = s;
            s = c;
            c = -old;
        }
        v_endif;
        vInt sign = quadrant << 30;
        sign &= 0x80000000u;
        dst_reg[0] = float32_to_bf16_rne(as<vFloat>(as<vInt>(c) ^ sign));
        dst_reg[1] = float32_to_bf16_rne(as<vFloat>(as<vInt>(s) ^ sign));
        dst_reg++;
        dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

template <uint32_t Frequency = 1, uint32_t Plan = 2, uint32_t Pairs = 3>
inline void rope_compute() {
    compute_kernel_hw_startup(Frequency, Frequency, Pairs);
    cb_wait_front(Plan, 1);
    auto* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_tile_address(Plan, 0));
    const uint32_t chunks = plan[0];
    if (!chunks)
        return;
    cb_wait_front(Frequency, 1);
    copy_init(Frequency);
    sin_tile_init();
    for (uint32_t i = 0; i < chunks; ++i) {
        tile_regs_acquire();
        copy_tile(Frequency, 0, 0);
#ifdef TRISC_MATH
        L0_ZONE("V0_R_TRIG");
#endif
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::fill_positions, 0, VectorMode::None, plan[1 + i])));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(Pairs, 1);
        pack_tile(0, Pairs);
        cb_push_back(Pairs, 1);
        tile_regs_release();
    }
}
