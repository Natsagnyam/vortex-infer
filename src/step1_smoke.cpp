#include "vortex/core/arena.hpp"
#include "vortex/core/ring_buffer.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <pthread.h>
#include <sched.h>

namespace {

alignas(64) static std::uint8_t g_arena_backing[1024 * 1024];

struct JobPacket {
    std::uint64_t seq;
    float scale;
};

static vortex::core::SpscRingBuffer<JobPacket, 1024> g_queue;
constexpr std::uint64_t kTotalItems = 10'000'000ULL;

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
    assert(pthread_create(&consumer, nullptr, consumer_entry, nullptr) == 0);

    pin_current_thread(0);
    for (std::uint64_t i = 0; i < kTotalItems; ++i) {
        JobPacket pkt{i, weights[0]};
        while (!g_queue.try_push(pkt)) {
        }
    }

    assert(pthread_join(consumer, nullptr) == 0);
    std::printf("Step 1 OK: Arena used=%zu B, pushed/popped=%llu items\n",
                arena.used_bytes(),
                static_cast<unsigned long long>(kTotalItems));
    return 0;
}
