#include "vortex/core/ring_buffer.hpp"
#include "vortex/core/arena.hpp"

#include <pthread.h>
#include <sched.h>
#include <cassert>
#include <cstdlib>
#include <cstdint>
#include <cstdio>

namespace {

struct JobPacket {
    std::uint64_t seq;
    float value;
};

constexpr std::size_t kArenaBytes = 64 * 1024;
constexpr std::uint64_t kTotalItems = 100000;

alignas(64) unsigned char g_arena_backing[kArenaBytes];
vortex::core::SpscRingBuffer<JobPacket, 1024> g_queue;

void pin_current_thread(int cpu_id) noexcept {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

void* consumer_entry(void*) {
    pin_current_thread(1);
    std::uint64_t expected = 0;
    JobPacket pkt{};

    while (expected < kTotalItems) {
        if (g_queue.try_pop(pkt)) {
            assert(pkt.seq == expected);
            ++expected;
        }
    }
    return nullptr;
}

} // namespace

int main() {
    vortex::core::StaticArena arena(g_arena_backing, sizeof(g_arena_backing));
    float* weights = arena.allocate_array<float>(256, 64);
    assert(weights != nullptr);
    assert((reinterpret_cast<std::uintptr_t>(weights) % 64) == 0);
    weights[0] = 1.25f;

    pthread_t consumer{};
    int rc_create = pthread_create(&consumer, nullptr, consumer_entry, nullptr);
    if (rc_create != 0) { std::abort(); }

    pin_current_thread(0);
    for (std::uint64_t i = 0; i < kTotalItems; ++i) {
        JobPacket pkt{i, weights[0]};
        while (!g_queue.try_push(pkt)) {
        }
    }

    int rc_join = pthread_join(consumer, nullptr);
    if (rc_join != 0) { std::abort(); }
    std::printf("Step 1 OK: Arena used=%zu B, pushed/popped=%llu items\n",
                arena.used_bytes(),
                static_cast<unsigned long long>(kTotalItems));
    return 0;
}
