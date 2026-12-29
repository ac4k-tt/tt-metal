// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "worker_route.h"
#include "qkv_reader.h"
#include "readout_reader.h"
#include "fast_post_reader.h"
#include "gate_reader.h"

inline void run_front_reader() {
    const FrontRoute route = dataflow_route();
    switch (route.role) {
        case 0: return qkv_reader();
        case 1: return readout_reader(route.primary);
        case 2: return fast_post_reader(route.primary);
        case 3: gate_reader(); return;
    }
}

#include "reader_entry.h"
void kernel_main() { reader_entry<run_front_reader>(); }
