// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "make_plan.h"

void kernel_main() {
    using namespace splitk;
    const auto x = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(0), 10240);
    const uint32_t records_address = get_arg_val<uint32_t>(1);
    const uint32_t first_expert = get_arg_val<uint32_t>(2), first_row = get_arg_val<uint32_t>(3);
    constexpr uint32_t stripe_bytes = 1280;
    cb_reserve_back(15, 1);
    const uint32_t scratch = get_write_ptr(15);
    noc_async_read(get_noc_addr(get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5),
                                records_address + first_row * record_words * 2),
                   scratch, packet_rows * record_words * 2);
    const uint32_t bank = get_arg_val<uint32_t>(9);
    if (bank < 8 && get_arg_val<uint32_t>(10) == 0) {
        for (uint32_t i = 0; i < packet_rows; ++i) {
            noc_async_read(x.get_noc_addr(first_row + i, bank * stripe_bytes),
                           get_arg_val<uint32_t>(7) + i * stripe_bytes, stripe_bytes);
        }
    }
    // Slot consumers may read the full tensor after this invocation, including a rank
    // with zero hits. Clear the previous generation before writing live Down halves.
    if (bank < 8 && get_arg_val<uint32_t>(10) == 8) {
        const uint64_t dst = get_noc_addr(get_arg_val<uint32_t>(8));
        constexpr uint32_t bytes = packet_slots * stripe_bytes;
        for (uint32_t offset = 0; offset < bytes; offset += MEM_ZEROS_SIZE) {
            const uint32_t left = bytes - offset;
            noc_async_write(MEM_ZEROS_BASE, dst + offset, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
        }
        noc_async_write_barrier();
    }
    noc_async_read_barrier();
    auto* plan = reinterpret_cast<volatile tt_l1_ptr RoutePlan*>(get_arg_val<uint32_t>(6));
    make_packet_plan(plan, reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scratch), first_expert);
    cb_push_back(15, 1);
}
