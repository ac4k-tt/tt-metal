// SPDX-License-Identifier: Apache-2.0
#include "endpoint.h"

void kernel_main() {
    using namespace decode;
    constexpr auto rows = get_compile_time_arg_val(3);
    constexpr auto k = get_compile_time_arg_val(4);
    constexpr auto experts = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto i_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), row_bytes);
    const auto ids = TensorAccessor(i_args, get_common_arg_val<uint32_t>(1), k * 2);
    const auto scores = TensorAccessor(s_args, get_common_arg_val<uint32_t>(2), k * 2);
    const auto mapping = TensorAccessor(m_args, get_common_arg_val<uint32_t>(3), experts * 2);
    const auto sparse = TensorAccessor(o_args, get_common_arg_val<uint32_t>(4), row_bytes);
    Endpoint ep;
    const uint32_t hidden = get_write_ptr(0);
    const uint32_t table = hidden + row_bytes;
    const uint32_t fields = table + experts * 2;
    static_assert(L1_ALIGNMENT == 16);
    auto* map = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(table);
    auto* selected = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(fields);
    noc_async_read(mapping.get_noc_addr(ep.rank), table, experts * 2);
#ifdef DRAFT_SLOTS
    static_assert(rows == DRAFT_SLOTS * 5 && experts == 128 && k == 3);
    constexpr auto a_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto flags = TensorAccessor(a_args, get_common_arg_val<uint32_t>(7), 128);
    const auto combined = TensorAccessor(c_args, get_common_arg_val<uint32_t>(8), row_bytes);
    const uint32_t page = fields + 64, zeros = page + 128;
    const auto* active = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
    bool zero_ready = false;
    noc_async_read(flags.get_noc_addr(0), page, 128);
#endif
    ep.begin();
#ifdef DRAFT_SLOTS
    noc_async_read_barrier();
#endif
    for (uint32_t t = worker; t < rows; t += links) {
        auto* scratch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fields);
#ifdef DRAFT_SLOTS
        // Draft is position-major. Inactive sources still publish invalid
        // routes and participate in both endpoint rendezvous.
        if (!active[t % DRAFT_SLOTS]) {
            if (!zero_ready) {
                for (uint32_t i = 0; i < row_bytes; i += MEM_ZEROS_SIZE) {
                    const uint32_t left = row_bytes - i;
                    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zeros + i,
                                   left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
                }
                noc_async_read_barrier();
                zero_ready = true;
            }
            // No owner will write these entries. Avoid stale partials in
            // the fixed-size local reduction.
            for (uint32_t s = 0; s < k; ++s) {
                noc_async_write(zeros, combined.get_noc_addr(s * rows + t), row_bytes);
            }
            for (uint32_t i = 0; i < 4; ++i) {
                scratch[i] = 0xffffffffu;
                scratch[i + 4] = 0;
            }
        } else
#endif
        {
            noc_async_read(x.get_noc_addr(t), hidden, row_bytes);
            noc_async_read(ids.get_noc_addr(t), fields, k * 2);
            noc_async_read(scores.get_noc_addr(t), fields + 32, k * 2);
            noc_async_read_barrier();
            for (uint32_t i = 0; i < 4; ++i) scratch[i + 4] = scratch[i + 8];
        }
        uint32_t mask = 0;
        for (uint32_t slot = 0; slot < k; ++slot) {
            const auto expert = selected[slot];
            if (expert >= experts) continue;
            const auto dest = map[expert];
            if (dest < lanes * groups && dest % lanes == ep.rank % lanes) mask |= 1u << (dest / lanes);
        }
        const uint32_t row = ep.group * rows + t;
        const uint32_t id_page = get_common_arg_val<uint32_t>(5) + row * 16;
        const uint32_t score_page = get_common_arg_val<uint32_t>(6) + row * 16;
        for (uint32_t q = 0; q < groups; ++q) {
            const auto& p = ep.peers[q];
            if (q == ep.group) {
                noc_async_write(fields, get_noc_addr(p.drain_x, p.drain_y, id_page), 16);
                noc_async_write(fields + 16, get_noc_addr(p.drain_x, p.drain_y, score_page), 16);
            } else {
                const uint64_t pages[] = {get_noc_addr(p.drain_x, p.drain_y, id_page, edm_noc),
                                          get_noc_addr(p.drain_x, p.drain_y, score_page, edm_noc)};
                const uint16_t sizes[] = {16, 16};
                mesh_api::fabric_unicast_noc_scatter_write(
                    &ep.manager.get(p.connection).sender, ep.header, p.chip, p.mesh, fields, 32,
                    tt::tt_fabric::NocUnicastScatterCommandHeader{pages, sizes, 2});
                noc_async_writes_flushed();
            }
            if (mask & (1u << q)) ep.send(q, hidden, sparse, row);
        }
        noc_async_writes_flushed();
    }
    ep.finish();
}
