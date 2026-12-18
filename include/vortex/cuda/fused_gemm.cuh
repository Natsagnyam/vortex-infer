#pragma once
#include <cuda_runtime.h>

namespace vortex::cuda_ops {

void launch_fused_gemm_relu_f32(
    const float* d_a,
    const float* d_b,
    const float* d_bias,
    float* d_c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr);

} // namespace vortex::cuda_ops
