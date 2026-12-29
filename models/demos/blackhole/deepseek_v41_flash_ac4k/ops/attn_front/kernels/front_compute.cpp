// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "worker_route.h"
#include "qkv_compute.h"
#include "readout_compute.h"
#include "fast_post_compute.h"

inline void run_front_compute() {
    switch (const uint32_t role = front_role()) {
        case 0: return qkv_compute();
        case 1: return readout_compute();
        case 2: return fast_post_compute();
    }
}

#include "compute_entry.h"
void kernel_main() { compute_entry<run_front_compute>(); }
