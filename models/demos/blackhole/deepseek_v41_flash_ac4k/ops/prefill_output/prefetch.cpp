// SPDX-License-Identifier: Apache-2.0
#include "plan.hpp"
#include "models/demos/blackhole/deepseek_v41_flash_ac4k/ops/moe/prefill_mesh/packet_read.hpp"
using namespace output_pipe;

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0), port = get_arg_val<uint32_t>(1), d = port / 2;
    wait(get_semaphore(1));
    PacketReader<packet_in, 1, chunk> in;
    for (uint32_t s = 0; s < 3; ++s) {
        const uint32_t owner = x_origin(rank, d, s);
        for (uint32_t p = s < 2 ? port % 2 : port; p < xp; p += s < 2 ? 2 : ports) {
            if (s) {
                wait(x_start(s, p));
            }
            in.read(local(id(p % rows, owner), get_write_ptr(source_x) + p / rows * chunk));
        }
        in.drain();
    }
    for (uint32_t s = 0; s < 6; ++s) {
        const uint32_t slot = tiled_tp8::source(d, s);
        const auto source = slot < 8 ? slot : slot - 16;
        const auto base = slot < 8 ? get_write_ptr(source_w) : get_write_ptr(relay_w);
        for (uint32_t p = tiled_tp8::first(port, s); p < wp; p += tiled_tp8::stride(s)) {
            if (s >= 3) {
                wait(w_start(s, p));
            }
            in.read(local(id(source, p % cols), base + p / cols * chunk));
        }
        in.drain();
    }
    PacketReader<packet_out, 1, packet> output;
    for (uint32_t s = 0; s < 6; ++s) {
        const uint32_t slot = tiled_tp8::source(d, s);
        for (uint32_t p = tiled_tp8::first(port, s); p < yp; p += tiled_tp8::stride(s)) {
            wait(y_start(s, p));
            if (slot < 8) {
                const auto index = (rank ^ slot) * n + p / cols;
                output.read(local(id(index / m, p % cols), get_write_ptr(product) + (index % m) * packet));
            } else {
                output.read(local(id(slot - 16, p % cols), get_write_ptr(relay_y) + p / cols * packet));
            }
        }
        output.drain();
    }
    noc_async_read_barrier();
}
