#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace vortex::cuda_sm30 {

namespace {

constexpr int kTileDim = 16;

inline void check_cuda(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",
                     file, line, expr, cudaGetErrorString(err));
        std::abort();
    }
}

#define VORTEX_CUDA_CHECK(expr) check_cuda((expr), #expr, __FILE__, __LINE__)

__global__ void gemm_tiled_sm30_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ bias,
    float* __restrict__ c,
    int m,
    int n,
    int k,
    int fuse_relu) {
    __shared__ float tile_a[kTileDim][kTileDim + 1]; // +1 pad reduces bank conflicts
    __shared__ float tile_b[kTileDim][kTileDim + 1];

    const int row = static_cast<int>(blockIdx.y) * kTileDim + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kTileDim + static_cast<int>(threadIdx.x);

    float acc = 0.0f;

    for (int tile_k = 0; tile_k < k; tile_k += kTileDim) {
        const int a_col = tile_k + static_cast<int>(threadIdx.x);
        const int b_row = tile_k + static_cast<int>(threadIdx.y);

        tile_a[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int i = 0; i < kTileDim; ++i) {
            acc = fmaf(tile_a[threadIdx.y][i], tile_b[i][threadIdx.x], acc);
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        float out = acc;
        if (bias != nullptr) {
            out += bias[col];
        }
        if (fuse_relu != 0 && out < 0.0f) {
            out = 0.0f;
        }
        c[row * n + col] = out;
    }
}

} // namespace

// Pre-allocated device bump allocator: initialized ONCE outside hot/launch paths.
class DeviceArena {
public:
    DeviceArena() noexcept : base_(nullptr), capacity_(0), offset_(0) {}

    void init(std::size_t capacity_bytes) {
        if (base_ != nullptr) {
            return;
        }
        VORTEX_CUDA_CHECK(cudaMalloc(&base_, capacity_bytes));
        capacity_ = capacity_bytes;
        offset_ = 0;
    }

    void release() noexcept {
        if (base_ != nullptr) {
            (void)cudaFree(base_);
            base_ = nullptr;
            capacity_ = 0;
            offset_ = 0;
        }
    }

    [[nodiscard]] void* alloc(std::size_t bytes, std::size_t alignment = 256) noexcept {
        const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(base_) + offset_;
        const std::uintptr_t aligned = (raw + (alignment - 1)) & ~(alignment - 1);
        const std::size_t next_offset =
            static_cast<std::size_t>(aligned - reinterpret_cast<std::uintptr_t>(base_)) + bytes;
        if (base_ == nullptr || next_offset > capacity_) {
            return nullptr;
        }
        offset_ = next_offset;
        return reinterpret_cast<void*>(aligned);
    }

    void reset() noexcept { offset_ = 0; }
    [[nodiscard]] std::size_t used_bytes() const noexcept { return offset_; }

private:
    void* base_;
    std::size_t capacity_;
    std::size_t offset_;
};

// Pre-allocated pinned host slab: initialized ONCE outside hot/launch paths.
struct PinnedHostSlab {
    float* ptr = nullptr;
    std::size_t capacity_elems = 0;

    void init(std::size_t elems) {
        if (ptr != nullptr) {
            return;
        }
        capacity_elems = elems;
        VORTEX_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ptr),
                                        elems * sizeof(float),
                                        cudaHostAllocDefault));
    }

    void release() noexcept {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
            capacity_elems = 0;
        }
    }
};

// Zero-allocation launch: expects d_a, d_b, d_c (and optional d_bias) already carved from DeviceArena.
void launch_gemm_tiled_sm30(
    const float* d_a,
    const float* d_b,
    const float* d_bias,
    float* d_c,
    int m,
    int n,
    int k,
    bool fuse_relu,
    cudaStream_t stream) {
    const dim3 block(kTileDim, kTileDim, 1);
    const dim3 grid(
        static_cast<unsigned int>((n + kTileDim - 1) / kTileDim),
        static_cast<unsigned int>((m + kTileDim - 1) / kTileDim),
        1);

    gemm_tiled_sm30_kernel<<<grid, block, 0, stream>>>(
        d_a, d_b, d_bias, d_c, m, n, k, fuse_relu ? 1 : 0);
    VORTEX_CUDA_CHECK(cudaGetLastError());
}

// Zero-allocation async stage: H2D from pinned host buffers -> tiled sm_30 GEMM -> D2H to pinned host buffer.
void run_gemm_tiled_sm30_async(
    DeviceArena& arena,
    const float* h_a_pinned,
    const float* h_b_pinned,
    const float* h_bias_pinned,
    float* h_c_pinned,
    int m,
    int n,
    int k,
    bool fuse_relu,
    cudaStream_t stream) {
    const std::size_t elems_a = static_cast<std::size_t>(m) * static_cast<std::size_t>(k);
    const std::size_t elems_b = static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
    const std::size_t elems_c = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);

    arena.reset();
    auto* d_a = static_cast<float*>(arena.alloc(elems_a * sizeof(float), 256));
    auto* d_b = static_cast<float*>(arena.alloc(elems_b * sizeof(float), 256));
    auto* d_c = static_cast<float*>(arena.alloc(elems_c * sizeof(float), 256));
    const float* d_bias = nullptr;

    if (d_a == nullptr || d_b == nullptr || d_c == nullptr) {
        std::fprintf(stderr, "DeviceArena out of memory during tiled sm_30 dispatch\n");
        std::abort();
    }

    if (h_bias_pinned != nullptr) {
        auto* bias_slab = static_cast<float*>(
            arena.alloc(static_cast<std::size_t>(n) * sizeof(float), 256));
        if (bias_slab == nullptr) {
            std::fprintf(stderr, "DeviceArena out of memory for bias slab\n");
            std::abort();
        }
        VORTEX_CUDA_CHECK(cudaMemcpyAsync(bias_slab, h_bias_pinned,
                                          static_cast<std::size_t>(n) * sizeof(float),
                                          cudaMemcpyHostToDevice, stream));
        d_bias = bias_slab;
    }

    VORTEX_CUDA_CHECK(cudaMemcpyAsync(d_a, h_a_pinned, elems_a * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
    VORTEX_CUDA_CHECK(cudaMemcpyAsync(d_b, h_b_pinned, elems_b * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));

    launch_gemm_tiled_sm30(d_a, d_b, d_bias, d_c, m, n, k, fuse_relu, stream);

    VORTEX_CUDA_CHECK(cudaMemcpyAsync(h_c_pinned, d_c, elems_c * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream));
}

} // namespace vortex::cuda_sm30

#if defined(VORTEX_SM30_STANDALONE)
int main() {
    constexpr int M = 128;
    constexpr int N = 128;
    constexpr int K = 128;
    constexpr std::size_t kElemsA = static_cast<std::size_t>(M) * K;
    constexpr std::size_t kElemsB = static_cast<std::size_t>(K) * N;
    constexpr std::size_t kElemsC = static_cast<std::size_t>(M) * N;

    vortex::cuda_sm30::DeviceArena dev_arena;
    dev_arena.init(16 * 1024 * 1024); // Single init allocation outside hot path

    vortex::cuda_sm30::PinnedHostSlab h_a, h_b, h_bias, h_c;
    h_a.init(kElemsA);
    h_b.init(kElemsB);
    h_bias.init(N);
    h_c.init(kElemsC);

    for (std::size_t i = 0; i < kElemsA; ++i) {
        h_a.ptr[i] = static_cast<float>((static_cast<int>(i % 17) - 8)) * 0.05f;
    }
    for (std::size_t i = 0; i < kElemsB; ++i) {
        h_b.ptr[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.05f;
    }
    for (int j = 0; j < N; ++j) {
        h_bias.ptr[j] = 0.01f;
    }

    cudaStream_t stream = nullptr;
    VORTEX_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    cudaEvent_t start{}, stop{};
    VORTEX_CUDA_CHECK(cudaEventCreate(&start));
    VORTEX_CUDA_CHECK(cudaEventCreate(&stop));

    // Warmup
    vortex::cuda_sm30::run_gemm_tiled_sm30_async(
        dev_arena, h_a.ptr, h_b.ptr, h_bias.ptr, h_c.ptr, M, N, K, true, stream);
    VORTEX_CUDA_CHECK(cudaStreamSynchronize(stream));

    VORTEX_CUDA_CHECK(cudaEventRecord(start, stream));
    vortex::cuda_sm30::run_gemm_tiled_sm30_async(
        dev_arena, h_a.ptr, h_b.ptr, h_bias.ptr, h_c.ptr, M, N, K, true, stream);
    VORTEX_CUDA_CHECK(cudaEventRecord(stop, stream));
    VORTEX_CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    VORTEX_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    // CPU reference check
    float max_err = 0.0f;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int p = 0; p < K; ++p) {
                acc += h_a.ptr[i * K + p] * h_b.ptr[p * N + j];
            }
            float ref = acc + h_bias.ptr[j];
            if (ref < 0.0f) {
                ref = 0.0f;
            }
            const float diff = std::fabs(h_c.ptr[i * N + j] - ref);
            if (diff > max_err) {
                max_err = diff;
            }
        }
    }

    std::printf("sm_30 tiled GEMM+ReLU (%dx%dx%d): %.3f ms (incl async H2D/D2H), arena_used=%zu B, max_err=%.3e\n",
                M, N, K, static_cast<double>(elapsed_ms), dev_arena.used_bytes(), static_cast<double>(max_err));

    VORTEX_CUDA_CHECK(cudaEventDestroy(stop));
    VORTEX_CUDA_CHECK(cudaEventDestroy(start));
    VORTEX_CUDA_CHECK(cudaStreamDestroy(stream));

    h_c.release();
    h_bias.release();
    h_b.release();
    h_a.release();
    dev_arena.release();
    return 0;
}
#endif
