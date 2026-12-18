#include "vortex/cuda/fused_gemm.cuh"
#include <cstdio>
#include <cstdlib>

namespace vortex::cuda_ops {
namespace {

constexpr int kTile = 16;

__global__ void fused_gemm_relu_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ bias,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
    __shared__ float tile_a[kTile][kTile];
    __shared__ float tile_b[kTile][kTile];

    const int row = static_cast<int>(blockIdx.y) * kTile + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);

    float acc = 0.0f;
    for (int t = 0; t < k; t += kTile) {
        const int a_col = t + static_cast<int>(threadIdx.x);
        const int b_row = t + static_cast<int>(threadIdx.y);

        tile_a[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int i = 0; i < kTile; ++i) {
            acc += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        float val = acc + (bias != nullptr ? bias[col] : 0.0f);
        if (val < 0.0f) {
            val = 0.0f;
        }
        c[row * n + col] = val;
    }
}

} // namespace

void launch_fused_gemm_relu_f32(
    const float* d_a,
    const float* d_b,
    const float* d_bias,
    float* d_c,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    dim3 block(kTile, kTile);
    dim3 grid(
        static_cast<unsigned int>((n + kTile - 1) / kTile),
        static_cast<unsigned int>((m + kTile - 1) / kTile));
    fused_gemm_relu_kernel<<<grid, block, 0, stream>>>(d_a, d_b, d_bias, d_c, m, n, k);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "fused_gemm_relu_kernel launch failed: %s\n", cudaGetErrorString(err));
        std::abort();
    }
}

} // namespace vortex::cuda_ops
