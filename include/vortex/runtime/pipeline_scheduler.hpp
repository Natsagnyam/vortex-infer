#pragma once

#include "vortex/core/arena.hpp"
#include "vortex/core/ring_buffer.hpp"
#include <cstddef>
#include <cstdint>

#if defined(VORTEX_HAS_CUDA)
#include <cuda_runtime.h>
#endif

namespace vortex::runtime {

struct alignas(64) StageTask {
    std::uint64_t batch_id;
    const float* input_ptr;
    const float* weight_ptr;
    float* output_ptr;
    std::size_t elems;
};

struct StageMetrics {
    std::uint64_t completed_batches;
    float last_checksum;
};

inline float reduce_sum_f32(const float* data, std::size_t n) noexcept {
    float acc = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        acc += data[i];
    }
    return acc;
}

#if defined(VORTEX_HAS_CUDA)
inline void submit_async_h2d_f32(
    float* dst_device,
    const float* src_host_pinned,
    std::size_t count,
    cudaStream_t stream) {
    (void)cudaMemcpyAsync(
        dst_device,
        src_host_pinned,
        count * sizeof(float),
        cudaMemcpyHostToDevice,
        stream);
}
#endif

} // namespace vortex::runtime
