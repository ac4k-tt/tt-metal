// SPDX-License-Identifier: Apache-2.0
#pragma once

template <auto Run>
inline void writer_entry() {
    Run();
}
