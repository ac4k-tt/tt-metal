// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ckernel::sfpu {
// Each group is the LLK descending comparison order. Keep the tag
// lanes paired also during the two register transposes. The issue
// immediately after an explicit SFPSWAP can only be an SFPNOP.
constexpr unsigned column_slots = 26;
}  // namespace ckernel::sfpu
