#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

constexpr int TILE = 16;

__global__ void gemm_tiled_f32(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float* __restrict__ C,
                               int M, int K, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int row = blockIdx.y * TILE + threadIdx.y;
    const int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;

    const int num_tiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * TILE + threadIdx.x;
        const int b_row = t * TILE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

int main() {
    const int M = 128, K = 128, N = 128;
    const size_t bytes_A = static_cast<size_t>(M) * K * sizeof(float);
    const size_t bytes_B = static_cast<size_t>(K) * N * sizeof(float);
    const size_t bytes_C = static_cast<size_t>(M) * N * sizeof(float);

    std::vector<float> h_A(M * K), h_B(K * N), h_C(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) h_A[i] = static_cast<float>((i % 31) - 15) * 0.05f;
    for (int i = 0; i < K * N; ++i) h_B[i] = static_cast<float>((i % 29) - 14) * 0.05f;

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    cudaMalloc(&d_A, bytes_A);
    cudaMalloc(&d_B, bytes_B);
    cudaMalloc(&d_C, bytes_C);

    cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice);

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    gemm_tiled_f32<<<grid, block>>>(d_A, d_B, d_C, M, K, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C.data(), d_C, bytes_C, cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < N; ++c) {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k) ref += h_A[r * K + k] * h_B[k * N + c];
            max_err = std::fmax(max_err, std::fabs(h_C[r * N + c] - ref));
        }
    }

    std::printf("CUDA sm_30 tiled GEMM (%dx%dx%d) max_err = %.3e\n", M, K, N, max_err);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return 0;
}
