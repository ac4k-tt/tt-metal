// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "worker_route.h"
#include "qkv_writer.h"
#include "readout_writer.h"
#include "fast_post_writer.h"
#include "control_reader.h"
#include "relay.h"

inline void run_front_writer() {
    const auto [role, primary] = dataflow_route();
    switch (role) {
        case 0: return qkv_writer();
        case 1: return readout_writer(primary);
        case 2: return fast_post_writer(primary);
        case 3:
            if (primary == 1) {
                control_reader();
            }
            return relay(primary == 0);
    }
}

#include "writer_entry.h"
void kernel_main() { writer_entry<run_front_writer>(); }
