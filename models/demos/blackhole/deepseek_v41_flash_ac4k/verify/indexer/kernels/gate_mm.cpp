// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"

#include "clear_scratch.h"
#include "score_product.h"
#include "gate_stripes.h"

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    clear_accumulators<1>();
    ProductPhases phases;
    phases.init<true, 1, false>(0, 1, 160, true);
    tile_regs_acquire();
    using Stripe = indexer::GateStripe<STRIPE_GATE == 1>;
    for (uint32_t part = 0; part < Stripe::panels; ++part) {
        const Stripe stripe(part);
        cb_wait_front(1, stripe.begin() + 8 * stripe.count);
        // The input is bank-major only in CB1. Visit K in its original
        // order, including the transition to the next 40-tile panel.
        for (uint32_t lane = 0; lane < stripe.count; ++lane) {
            const uint32_t k = stripe.begin() + lane * 8;
            cb_wait_front(0, k + 8);
            for (uint32_t b = 0; b < 8; ++b) phases.product<true, 1, false>(0, 1, k + b, stripe.tile(b, lane), 160);
        }
    }
    tile_regs_commit();
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);
}
