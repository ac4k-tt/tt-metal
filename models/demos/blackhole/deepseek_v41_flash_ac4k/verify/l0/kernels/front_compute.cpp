// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "front.h"
#include "api/compute/bcast.h"
#include "slice.h"
#include "api/compute/eltwise_binary.h"
#include "rope_compute.h"

namespace {
template <bool Half>
inline void qkv_column() {
    constexpr uint32_t h = Half ? qc::half_activation : qc::activation;
    if constexpr (Half)
        reconfig_full_operand(qc::weight, h);
    matmul_init(h, qc::weight);
    if constexpr (Half)
        pack_reconfig_data_format(8);
    cb_reserve_back(qc::output, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < qc::tiles / qc::stripe - 1; ++i) {
        cb_wait_front(qc::ready, i ? (i + 1) * qc::stripe : 2);
        cb_wait_front(qc::weight, qc::packet);
#ifdef TRISC_UNPACK
        if (!i) {
            L0_ZONE("L0_QKV_MM");
        }
#endif
        for (uint32_t k = 0; k < qc::stripe; ++k) {
            if (k == qc::packet)
                cb_wait_front(qc::weight, qc::stripe);
            if (!i && k == 2)
                cb_wait_front(qc::ready, qc::stripe);
            matmul_tiles(h, qc::weight, i * qc::stripe + k, k, 0);
        }
        cb_pop_front(qc::weight, qc::stripe);
    }
    cb_wait_front(qc::ready, qc::tiles);
    cb_wait_front(qc::weight, qc::packet);
    for (uint32_t k = 0; k < qc::stripe; ++k) {
        if (k >= qc::packet)
            cb_wait_front(qc::weight, k + 1);
        matmul_tiles(h, qc::weight, qc::tiles - qc::stripe + k, k, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, Half ? 8 : qc::output, 0);
    tile_regs_release();
#ifdef L0_OBSERVE_OUTPUT
    cb_push_back(qc::output, 1);
#endif
}

void qkv() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(qc::activation, qc::weight, qc::output);
    cb_wait_front(qc::live_cb, 1);
    const uint32_t live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_tile_address(qc::live_cb, 0));
    if (!live)
        return;
    if (get_compile_time_arg_val(L0_Q_CT) <= 16 || live <= 16)
        qkv_column<true>();
    else
        qkv_column<false>();
}

// Keep V*r in FP32 DST for the row broadcast. Keep V as the left operand
// and gamma as the right operand.
void norm() {
    constexpr uint32_t raw = 8, v = 6, gamma = 0, out = 9, rms = 4;
    constexpr auto reuse = EltwiseBinaryReuseDestType::DEST_TO_SRCA;
    compute_kernel_hw_startup(raw, raw, v);
    fast_tilize_init(raw, 10, v);
    cb_wait_front(raw, 10);
    for (uint32_t j = 0; j < 10; j += 5) {
        cb_reserve_back(v, 5);
        tilize_stripe<v, raw>(j, 5);
        cb_push_back(v, 5);
    }
    fast_tilize_uninit(raw, v, 10);
    cb_wait_front(v, 10);
    cb_wait_front(rms, 1);
    cb_wait_front(gamma, 10);
    pack_reconfig_data_format(out);
    for (uint32_t base = 0; base < 10; base += 4) {
        const uint32_t count = base == 8 ? 2 : 4;
        cb_reserve_back(out, count);
        tile_regs_acquire();
        reconfig_data_format(v, rms);
        mul_bcast_cols_init(v, rms);
        for (uint32_t i = 0; i < count; ++i) mul_tiles_bcast_cols(v, rms, base + i, 0, i);
        reconfig_data_format(gamma, gamma);
        state_configure(gamma, __LINE__);
        UNPACK((llk_unpack_A_init<BroadcastType::ROW, true, reuse>(false, false, gamma)));
        MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::ROW, MATH_FIDELITY, reuse>(
            gamma, gamma, false)));
        for (uint32_t i = 0; i < count; ++i) {
            UNPACK((llk_unpack_A<BroadcastType::ROW, true, reuse>(gamma, base + i)));
            MATH((llk_math_eltwise_binary<
                  EltwiseBinaryType::ELWMUL,
                  BroadcastType::ROW,
                  DST_ACCUM_MODE,
                  MATH_FIDELITY,
                  reuse>(gamma, gamma, i, true)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < count; ++i) pack_tile(i, out);
        tile_regs_release();
        cb_push_back(out, count);
    }
}
}  // namespace

void kernel_main() {
    switch (static_cast<Role>(get_arg_val<uint32_t>(0))) {
        case Role::Qkv: return qkv();
        case Role::Norm: return norm();
        case Role::Rope: return rope_compute<5, 3, 9>();
        default: return;
    }
}
