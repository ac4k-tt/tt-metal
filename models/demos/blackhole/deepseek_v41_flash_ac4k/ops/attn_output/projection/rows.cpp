// SPDX-License-Identifier: Apache-2.0
// The source and destination rows are compacted by the two data-movement
// kernels. Both paths run the same weight stream and FP32 K accumulation.
#include "models/demos/blackhole/deepseek_v41_flash/tt/skinny_kernels/sk_mm.hpp"

template <uint32_t Tiles, uint32_t Columns>
inline void project() {
    cb_wait_front(0, 128 * Tiles);
    sk_mm<0, 1, 2, 64, 2, Columns, 2, Tiles, true>(0, 128);
    cb_pop_front(0, 128 * Tiles);
    cb_wait_front(3, 32 * Tiles);
    sk_mm<3, 1, 4, 32, 10, Columns, 1, Tiles, true>(0, 32);
    cb_pop_front(3, 32 * Tiles);
}

void kernel_main() {
    constexpr uint32_t capacity = get_compile_time_arg_val(0);
    deepseek_compute_kernel_init();
    cb_wait_front(5, 1);
    if (ckernel::read_tile_value(5, 0, 0)) {
        project<1, 2>();
    } else {
        project<capacity, capacity == 2 ? 2 : 1>();
    }
}
