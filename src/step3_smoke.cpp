#include "vortex/core/tensor_view.hpp"
#include "vortex/memory/mmap_loader.hpp"
#include "vortex/ops/gemm_avx2.hpp"
#include "vortex/quant/int8_quant.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

int main() {
    constexpr std::size_t kM = 512;
    constexpr std::size_t kK = 512;
    constexpr std::size_t kN = 512;

    constexpr std::size_t kExpectedBytes = kK * kN * sizeof(float);
    const char* kWeightPath = "weights_f32.bin";

    vortex::memory::MappedWeightFile mapped;
    if (!mapped.open_read_only(kWeightPath)) {
        std::fprintf(stderr, "Failed to mmap %s (export 128x128 weights first)\n", kWeightPath);
        return 1;
    }
    (void)kExpectedBytes;
    assert(mapped.size_bytes() == kExpectedBytes);

    std::vector<float> A_buf(kM * kK, 0.0f);
    for (std::size_t r = 0; r < kM; ++r) {
        for (std::size_t c = 0; c < kK; ++c) {
            const long long idx = static_cast<long long>((r * kK + c) % 64) - 32;
            A_buf[r * kK + c] = static_cast<float>(idx) * 0.02f;
        }
    }

    std::vector<float> C_naive(kM * kN, 0.0f);
    std::vector<float> C_tiled(kM * kN, 0.0f);
    std::vector<float> C_avx2(kM * kN, 0.0f);

    const vortex::core::TensorView2D<const float> A(A_buf.data(), kM, kK, kK);
    const vortex::core::TensorView2D<const float> B(
        static_cast<const float*>(mapped.data()), kK, kN, kN);
    vortex::core::TensorView2D<float> view_naive(C_naive.data(), kM, kN, kN);
    vortex::core::TensorView2D<float> view_tiled(C_tiled.data(), kM, kN, kN);
    vortex::core::TensorView2D<float> view_avx2(C_avx2.data(), kM, kN, kN);

    const auto t0 = std::chrono::steady_clock::now();
    vortex::ops::gemm_naive_f32(A, B, view_naive);
    const auto t1 = std::chrono::steady_clock::now();
    vortex::ops::gemm_tiled_f32<32>(A, B, view_tiled);
    const auto t2 = std::chrono::steady_clock::now();
    vortex::ops::gemm_avx2_fma_f32<32>(A, B, view_avx2);
    const auto t3 = std::chrono::steady_clock::now();

    float max_diff = 0.0f;
    for (std::size_t i = 0; i < kM * kN; ++i) {
        const float d1 = std::fabs(C_naive[i] - C_tiled[i]);
        const float d2 = std::fabs(C_naive[i] - C_avx2[i]);
        max_diff = std::max(max_diff, std::max(d1, d2));
    }
    assert(max_diff < 1e-3f);

    const auto qm = vortex::quant::evaluate_int8_roundtrip(C_avx2.data(), C_avx2.size());

    const double ms_naive = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_tiled = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double ms_avx2 = std::chrono::duration<double, std::milli>(t3 - t2).count();

    std::printf("Step 3 OK (%zux%zux%zu): naive=%.3f ms, tiled=%.3f ms, avx2=%.3f ms, max_diff=%.3e\n",
                kM, kK, kN, ms_naive, ms_tiled, ms_avx2, static_cast<double>(max_diff));
    std::printf("INT8 roundtrip: scale=%.6f, max_abs_err=%.6f, mse=%.6e, rmse=%.6e\n",
                static_cast<double>(qm.scale),
                static_cast<double>(qm.max_abs_err),
                qm.mse,
                qm.rmse);
    return 0;
}
