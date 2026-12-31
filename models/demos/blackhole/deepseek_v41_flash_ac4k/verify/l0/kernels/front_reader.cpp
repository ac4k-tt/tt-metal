// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "front.h"
#include "../../../ops/qkv_tiles.h"
#include "coefficients.h"
#include "rms_reader.h"
#include "rope.h"

namespace {
void read_qkv() {
    auto* start = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    noc_semaphore_wait_min(start, 1);
    const uint32_t live = *start - 1;
    cb_reserve_back(qc::live_cb, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(qc::live_cb)) = live;
    cb_push_back(qc::live_cb, 1);
    if (live) {
        const uint32_t col = get_arg_val<uint32_t>(0);
        const uint32_t base = get_common_arg_val<uint32_t>(L0_Q_ARGS);
        ac4k_verify::read_qkv_tiles<qc::weight, qc::pages>(base, col, (col / 8 + col % 8) % 4);
    }
}

void read_norm() {
    constexpr auto ca = TensorAccessorArgs<L0_N_CT>();
    constexpr auto ga = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto ctrl = TensorAccessor(ca, get_common_arg_val<uint32_t>(L0_N_ARGS), 128);
    const auto gamma = TensorAccessor(ga, get_common_arg_val<uint32_t>(L0_N_ARGS + 1), 4096);
    const uint32_t first = get_arg_val<uint32_t>(0);
    cb_reserve_back(3, 1);
    const uint32_t meta = get_write_ptr(3);
    auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta);
    noc_async_read_one_packet(ctrl.get_noc_addr(1), meta, 128);
    noc_async_read_barrier();
    decode_slots<T, true>(header);
    // BRISC can start the lookup while we fetch the two live rows of gamma.
    cb_push_back(3, 1);
    cb_reserve_back(0, 10);
    for (uint32_t j = 0; j < 10; ++j) {
        const uint64_t src = gamma.get_noc_addr(first + j);
        const uint32_t tile = get_write_ptr(0) + 4096 * j;
        noc_async_read_one_packet(src, tile, 64);
        noc_async_read_one_packet(src + 1024, tile + 1024, 64);
    }
    noc_async_read_barrier();
    cb_push_back(0, 10);
    cb_reserve_back(4, 1);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4)), 1);
    cb_push_back(4, 1);
    noc_async_atomic_barrier();
}

void collect_stripes() {
    auto* first = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    noc_semaphore_wait_min(first, 1);
    if (*first == 1)
        return;
    cb_reserve_back(qc::ready, qc::tiles);
    cb_push_back(qc::ready, 2);
    // Each N owns one bit. Publish only the longest consecutive prefix so
    // out-of-order completions cannot change the accumulation order.
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    for (uint32_t i = 0; i < 16; ++i) {
        while (!(*ready & (1u << i))) {
        }
        cb_push_back(qc::ready, i ? 10 : 8);
    }
}
}  // namespace

void kernel_main() {
    const auto role = static_cast<Role>(get_arg_val<uint32_t>(9));
    switch (role) {
        case Role::Qkv: return read_qkv();
        case Role::Project: return write_coefficients<L0_S_CT, L0_S_ARGS>();
        case Role::Norm: return read_norm();
        case Role::Rms: return rms_reader<L0_A_CT, L0_A_ARGS, 0>();
        case Role::Relay: return collect_stripes();
        case Role::Rope: return rope<8, 5, 3, 9>();
        default: return;
    }
}
