// SPDX-License-Identifier: Apache-2.0
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "norm_math.h"
#include "rope.h"
#include "pipeline_layout.h"

inline void project_body() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t a = rows <= 12 ? 5 : 0;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 4);
    cb_wait_front(2, 1);
    auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_tile_address(2, 0));
    if (!header[2])
        return;

    const auto job = qkv_post::Strip(qkv_post::job_arg<0>());
    if constexpr (rows <= 12)
        reconfig_full_operand(1, a);
    matmul_init(a, 1);
    tile_regs_acquire();
    {
        // Retain the accumulator in DST through K=0..39. Publish the
        // last K separately so the penultimate block can retire early.
        for (uint32_t block = 0; block < 9; ++block) {
            const uint32_t first = qkv_post::block_start(block);
            const uint32_t n = qkv_post::block_size(block);
            const uint32_t weights = first < QKV_PREFIX ? 8 : 1;
            cb_wait_front(0, 10 * ((first + n - 1) / 10 + 1));
            cb_wait_front(weights, job.count * n);
            for (uint32_t k = 0; k < n; ++k) {
                matmul_tiles(a, weights, first + k, job.count * k, 0);
                if (job.count == 2)
                    matmul_tiles(a, weights, first + k, 2 * k + 1, 1);
            }
            cb_pop_front(weights, job.count * n);
        }
    }

    if (job.count == 1) {
        if constexpr (rows <= 12)
            reconfig_full_operand(0, 0);
        reconfig_data_format(0, 0);
        copy_init(0);
        cb_wait_front(2, 2);
        copy_tile(2, 1, 2);
        // Round Q0 to BF16 in DST before applying the current position.
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rotate_pairs<true, 1, rows>, 0, VectorMode::None)));
    }
    tile_regs_commit();
    cb_reserve_back(4, job.count);
    tile_regs_wait();
    pack_tile(0, 4);
    if (job.count == 2)
        pack_tile(1, 4);
    tile_regs_release();
    cb_push_back(4, job.count);
}

inline void norm_compute_body() {
    constexpr uint32_t act = 0;
    compute_kernel_hw_startup(act, act, 4);
    cb_wait_front(2, 1);
    if (!*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_tile_address(2, 0)))
        return;
    const uint32_t kv = qkv_post::job_arg<1>() & 1;
    constexpr uint32_t gamma = 3;
    const uint32_t pages = kv ? 1 : 2;
    copy_init(act);
    rsqrt_tile_init();
    tile_regs_acquire();
    // Gamma readiness also fences the second half of the Q row from NoC0.
    cb_wait_front(gamma, pages);
    cb_wait_front(act, pages);
    for (uint32_t i = 0; i < pages; ++i) copy_tile(act, i, i);
    for (uint32_t i = 0; i < pages; ++i) copy_tile(gamma, i, i + 2);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::normalize_row, 0, VectorMode::None, kv)));
    if (kv) {
        cb_wait_front(2, 2);
        copy_tile(2, 1, 3);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rotate_kv, 0, VectorMode::None)));
    }
    constexpr uint32_t nout = 2;

    tile_regs_commit();
    cb_reserve_back(4, nout);
    tile_regs_wait();
    for (uint32_t i = 0; i < nout; ++i) pack_tile(i, 4);
    tile_regs_release();
    cb_push_back(4, nout);
}

void kernel_main() {
    const uint32_t role = qkv_post::job_arg<1>();
    if (role == 0) {
        project_body();
        return;
    }
    if (role >= 2)
        norm_compute_body();
}
