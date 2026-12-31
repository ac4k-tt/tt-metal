// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "readout/slots.h"

void kernel_main() {
    const uint32_t worker = get_arg_val<uint32_t>(0);
    const uint8_t net = (worker / 8) & 1;
#ifdef LM_DRAFT_ROWS
    // Draft rows are dense in block-major order, independent of Verify's K.
    constexpr auto wa = TensorAccessorArgs<0>();
    const auto weight = TensorAccessor(wa, get_common_arg_val<uint32_t>(0), 1088);
    cb_reserve_back(LM_GATE, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(LM_GATE)) = 1;
    cb_push_back(LM_GATE, 1);
#else
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr auto ca = TensorAccessorArgs<1>();
    constexpr auto wa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(0), 128);
    const auto weight = TensorAccessor(wa, get_common_arg_val<uint32_t>(1), 1088);
    cb_reserve_back(LM_GATE, 1);
    const uint32_t base = get_write_ptr(LM_GATE);
    noc_async_read_one_packet(ctrl.get_noc_addr(1, 0, net), base, 32, net);
    noc_async_read_barrier(net);
    auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    const uint32_t valid = lm_valid_rows<rows>(header);
    header[0] = valid;
    cb_push_back(LM_GATE, 1);
    if (!valid)
        return;
#endif

    // Each rank owns 505 interleaved columns. Workers 57..63 have only
    // three columns in their second group. Keep the eight-tile CB stride.
    for (uint32_t group = 0; group < 2; ++group) {
        const uint32_t width = group && worker > 56 ? 3 : 4;
        const uint32_t col = group * 256 + worker;
        for (uint32_t k = 0; k < 160; k += 4) {
            cb_reserve_back(0, 16);
            const uint32_t dst = get_write_ptr(0);
            for (uint32_t r = 0; r < 4; ++r) {
                for (uint32_t j = 0; j < width; ++j) {
                    const uint32_t tile = (k + r) * 505 + col + j * 64;
                    const uint32_t slot = (r / 2) * 8 + (r % 2) * width + j;
                    noc_async_read_one_packet(weight.get_noc_addr(tile, 0, net), dst + slot * 1088, 1088, net);
                }
            }
            noc_async_read_barrier(net);
            cb_push_back(0, 16);
        }
    }
}
