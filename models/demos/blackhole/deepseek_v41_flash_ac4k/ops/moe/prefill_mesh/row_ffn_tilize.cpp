// SPDX-License-Identifier: Apache-2.0
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t input = 16, tiled = 20, jobs = 15;
    compute_kernel_hw_startup(input, tiled);
    CircularBuffer info(jobs);
    info.wait_front(1);
    uint32_t strips = 0;
    UNPACK(({
        const uint32_t p = get_local_cb_interface(jobs).fifo_rd_ptr << 4;
        strips = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p)[1];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, strips);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, strips);
    }));
    MATH(strips = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(strips = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    if (strips) {
        compute_kernel_lib::tilize<
            16,
            input,
            tiled,
            compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
            compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
            compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(strips);
    }
}
