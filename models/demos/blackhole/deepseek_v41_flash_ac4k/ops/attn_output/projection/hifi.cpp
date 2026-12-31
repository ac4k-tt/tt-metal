// SPDX-License-Identifier: Apache-2.0
// custom_mm only supports LoFi. Use standard HiFi4 matmul on the same 8x32
// tiles and retain the entire K reduction in FP32 until each BF16 pack.
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"

template <uint32_t M, uint32_t X, uint32_t Y, uint32_t K, uint32_t N>
inline void project() {
    constexpr uint32_t weights = 1;
    // Match exchange.cpp's per-wave ordering for 1, 2 and 3 row tiles.
    constexpr uint32_t columns = M == 3 ? 1 : 2;
    constexpr uint32_t strip = 32;
    static_assert(M * columns <= 4 && N % columns == 0 && K % strip == 0);
    cb_wait_front(X, M * K);
    for (uint32_t first = 0; first < N; first += columns) {
        cb_reserve_back(Y, M * columns);
        tile_regs_acquire();
        for (uint32_t j = 0; j < columns; ++j) {
            for (uint32_t k = 0; k < K; k += strip) {
                cb_wait_front(weights, strip);
#pragma GCC unroll 4
                for (uint32_t v = 0; v < strip; ++v) {
#pragma GCC unroll 3
                    for (uint32_t i = 0; i < M; ++i) {
                        matmul_tiles(X, weights, i * K + k + v, v, i * columns + j);
                    }
                }
                cb_pop_front(weights, strip);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t tile = 0; tile < M * columns; ++tile) {
            pack_tile(tile, Y);
        }
        tile_regs_release();
        cb_push_back(Y, M * columns);
    }
    cb_pop_front(X, M * K);
}

template <uint32_t rows>
inline void project_pair() {
    project<rows, 0, 2, 128, 2>();
    project<rows, 3, 4, 32, 10>();
}

void kernel_main() {
    constexpr uint32_t capacity = get_compile_time_arg_val(0);
    static_assert(capacity == 2 || capacity == 3);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 2);
    matmul_init(0, 1);
    cb_wait_front(5, 1);
    if (ckernel::read_tile_value(5, 0, 0)) {
        project_pair<1>();
    } else {
        project_pair<capacity>();
    }
}
