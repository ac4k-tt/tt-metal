// SPDX-License-Identifier: Apache-2.0
#include "score_layout.h"
#include "block_control.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"

// The other data-movement processor on this link owns the fabric connections.
// Pull each immutable L20 page once and immediately let it send the preceding
// packet. Header words never enter the fabric payload.
void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), U = rows / 3;
    const uint32_t link = get_arg_val<uint32_t>(0), flags = get_arg_val<uint32_t>(1), scores = get_write_ptr(8);
    cb_wait_front(9, 1);
    auto* meta = reinterpret_cast<BlockMeta>(get_read_ptr(9));
    uint32_t pending = 0;
    for (uint32_t j = 0; j < rows; ++j) {
        if (visible_blocks<U>(meta, 2 * j + link) > kBlockItems)
            pending |= 1u << j;
    }
    auto issue = [&](uint32_t j, uint32_t row, uint32_t off, uint32_t remain, uint32_t dst) {
        const uint32_t bytes = remain < kBlockItems ? ((remain * 2 + 31) & ~31u) : kChunkBytes;
        const uint32_t src = get_arg_val<uint32_t>(3 + j);
        // BRISC owns the prefix after cb_push_back. Source metadata
        // stays beyond the maximum payload and never enters the packet.
        dst += kBlockPrefix;

        indexer::read_score_page(off, bytes, [&](uint32_t source, uint32_t target, uint32_t n) {
            noc_async_read_one_packet(safe_get_noc_addr(src >> 8, src & 255, scores + source), dst + target, n);
        });
        auto* header = reinterpret_cast<BlockMeta>(dst + kChunkBytes);
        header[0] = row;
        header[1] = off;
        header[2] = bytes;
    };
    // The rankers publish immutable groups independently. Do not hold
    // back row j+1's next ready group while waiting for row j. Keep the
    // old per-row order and carry the actual row and offset in each header.
    // A slot is live until BRISC flushes it. Its read transaction
    // can be recycled sooner, when NCRISC publishes the completed page.
    constexpr uint32_t transactions = 4;
    static_assert(PAGE_WINDOW > 0 && PAGE_WINDOW <= transactions && transactions <= kStreamDepth);
    uint32_t page[rows] = {};
    uint32_t sent = 0, published = 0;
    const uint32_t ring = get_write_ptr(23);
    auto retire = [&]() {
        noc_async_read_barrier_with_trid(1 + published % transactions);
        cb_push_back(23, 1);
        ++published;
    };
    while (pending) {
        const uint32_t start = sent;
        invalidate_l1_cache();
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t bit = 1u << j;
            if (!(pending & bit))
                continue;
            auto* source = reinterpret_cast<BlockMeta>(flags + 16 * (kSourceReady + j));
            if (*source <= page[j])
                continue;
            const uint32_t row = 2 * j + link;
            const uint32_t off = page[j]++ * kBlockItems;
            const uint32_t remain = visible_blocks<U>(meta, row) - 1 - off;
            if (remain <= kBlockItems) {
                noc_semaphore_set(source, 0);
                pending &= ~bit;
            }
            // Never block for FIFO space while an unpublished slot can
            // still make progress. A full FIFO is drained by the BRISC.
            while (sent != published &&
                   (sent - published >= PAGE_WINDOW || !cb_pages_reservable_at_back(23, sent - published + 1)))
                retire();
            cb_reserve_back(23, sent - published + 1);
            noc_async_read_set_trid(1 + sent % transactions);
            issue(j, row, off, remain, ring + (sent % kStreamDepth) * kStreamStride);
            ++sent;
        }
        if (sent == start && sent != published)
            retire();
    }
    while (sent != published) retire();
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}
