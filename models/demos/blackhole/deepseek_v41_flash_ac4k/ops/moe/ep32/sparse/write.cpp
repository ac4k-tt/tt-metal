// SPDX-License-Identifier: Apache-2.0
#include "return.hpp"
void kernel_main() {
    using namespace route_back;
    constexpr auto ys = TensorAccessorArgs<2>();
    const auto out = TensorAccessor(ys, get_common_arg_val<uint32_t>(ports + workers), 10240u);
    const uint32_t w = get_arg_val<uint32_t>(0);
    const uint32_t port = get_arg_val<uint32_t>(3);
    wait(get_semaphore(writable));
    cb_wait_front(lengths, 1);
    const auto* info = ptr(get_read_ptr(lengths));
    const uint32_t count = info[0];
    const uint32_t credit = get_semaphore(returned);
    uint32_t retired = 0;
    auto retire = [&]() {
        wait(credit, ++retired);
        cb_pop_front(values, part);
    };
    for (uint32_t j = 0; j < count; j++) {
        if (j >= ring) {
            retire();
        }
        cb_wait_front(values, (j + 1 - retired) * part);
        noc_inline_dw_write(address(port, ready(w)), j + 1);
    }
    while (retired < count) {
        retire();
    }
    if (w < reducers && w < rows) {
        const uint32_t dst = get_write_ptr(inbox);
        for (uint32_t j = 0; j < slots; ++j) {
            const uint32_t pending = info[10 + j];
            for (uint32_t pos = 0; pos < choices; ++pos) {
                if (!(pending & (1u << pos))) {
                    continue;
                }
                cb_wait_front(values, part);
                noc_async_write(
                    get_read_ptr(values), get_noc_addr(dst + (j * choices + pos) * part * tile), part * tile);
                noc_async_write_barrier();
                cb_pop_front(values, part);
            }
        }
        *ptr(get_semaphore(local_ready)) = 1;
        for (uint32_t j = 0; j < slots; ++j) {
            cb_wait_front(final_out, part);
            noc_async_write(get_read_ptr(final_out), out.get_noc_addr(j * reducers + w), 10240);
            noc_async_write_barrier();
            cb_pop_front(final_out, part);
        }
    }
    noc_async_write_barrier();
}
