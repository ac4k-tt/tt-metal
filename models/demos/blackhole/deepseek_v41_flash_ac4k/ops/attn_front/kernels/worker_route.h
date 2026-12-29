// SPDX-License-Identifier: Apache-2.0
#pragma once

// Decode the task and local index together. A relay can run a
// control or gate stage before its multicast, using this same index.
struct FrontRoute {
    uint32_t role;
    uint32_t primary;
};

// The low nibble of the common word selects index, source, mask reuse
// and tap. The other nibbles are the roles for the seven worker classes.
inline uint32_t front_role() { return get_arg_val<uint32_t>(AF_ROLE); }
inline FrontRoute dataflow_route() { return {front_role(), get_arg_val<uint32_t>(0)}; }
