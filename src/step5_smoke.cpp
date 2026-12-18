#include "vortex/core/arena.hpp"
#include "vortex/core/ring_buffer.hpp"
#include "vortex/runtime/pipeline_scheduler.hpp"

#include <pthread.h>
#include <sched.h>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr std::size_t kArenaBytes = 256 * 1024;
constexpr std::size_t kElemsPerBatch = 256;
constexpr std::uint64_t kTotalBatches = 10000;

alignas(64) unsigned char g_arena_buf[kArenaBytes];
vortex::core::SpscRingBuffer<vortex::runtime::StageTask, 1024> g_ring;

void pin_thread(int cpu_id) noexcept {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

void* worker_entry(void* arg) {
    auto* out_metrics = static_cast<vortex::runtime::StageMetrics*>(arg);
    pin_thread(1);

    std::uint64_t done = 0;
    float checksum = 0.0f;
    vortex::runtime::StageTask task{};

    while (done < kTotalBatches) {
        if (g_ring.try_pop(task)) {
            for (std::size_t i = 0; i < task.elems; ++i) {
                float y = task.input_ptr[i] * task.weight_ptr[i];
                task.output_ptr[i] = (y > 0.0f) ? y : 0.0f;
            }
            checksum += vortex::runtime::reduce_sum_f32(task.output_ptr, task.elems);
            ++done;
        }
    }

    out_metrics->completed_batches = done;
    out_metrics->last_checksum = checksum;
    return nullptr;
}

} // namespace

int main() {
    vortex::core::StaticArena arena(g_arena_buf, sizeof(g_arena_buf));
    float* in_buf = arena.allocate_array<float>(kElemsPerBatch, 64);
    float* w_buf = arena.allocate_array<float>(kElemsPerBatch, 64);
    float* out_buf = arena.allocate_array<float>(kElemsPerBatch, 64);
    assert(in_buf != nullptr && w_buf != nullptr && out_buf != nullptr);

    for (std::size_t i = 0; i < kElemsPerBatch; ++i) {
        in_buf[i] = 0.5f;
        w_buf[i] = 2.0f;
        out_buf[i] = 0.0f;
    }

    vortex::runtime::StageMetrics metrics{0, 0.0f};
    pthread_t worker{};
    int rc_create = pthread_create(&worker, nullptr, worker_entry, &metrics);
    if (rc_create != 0) {
        std::abort();
    }

    pin_thread(0);
    for (std::uint64_t b = 0; b < kTotalBatches; ++b) {
        vortex::runtime::StageTask task{b, in_buf, w_buf, out_buf, kElemsPerBatch};
        while (!g_ring.try_push(task)) {
        }
    }

    int rc_join = pthread_join(worker, nullptr);
    if (rc_join != 0) {
        std::abort();
    }

    std::printf("Step 5 OK: batches=%llu, arena_used=%zu B, checksum=%.2f\n",
                static_cast<unsigned long long>(metrics.completed_batches),
                arena.used_bytes(),
                static_cast<double>(metrics.last_checksum));
    return 0;
}
