// SPDX-License-Identifier: Apache-2.0
#pragma once

template <auto Run>
inline void compute_entry() {
    Run();
}
