#pragma once

#include "vortex/core/tensor_view.hpp"

#include <algorithm>
#include <cstddef>
#include <immintrin.h>

namespace vortex::ops {

inline void gemm_naive_f32(const core::TensorView2D<const float>& A,
                           const core::TensorView2D<const float>& B,
                           core::TensorView2D<float> C) noexcept {
    const std::size_t M = A.rows();
    const std::size_t K = A.cols();
    const std::size_t N = B.cols();

    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (std::size_t k = 0; k < K; ++k) {
                acc += A.at(i, k) * B.at(k, j);
            }
            C.at(i, j) = acc;
        }
    }
}

template <std::size_t Tile = 32>
inline void gemm_tiled_f32(const core::TensorView2D<const float>& A,
                           const core::TensorView2D<const float>& B,
                           core::TensorView2D<float> C) noexcept {
    const std::size_t M = A.rows();
    const std::size_t K = A.cols();
    const std::size_t N = B.cols();

    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            C.at(i, j) = 0.0f;
        }
    }

    for (std::size_t ii = 0; ii < M; ii += Tile) {
        const std::size_t i_end = std::min(ii + Tile, M);
        for (std::size_t kk = 0; kk < K; kk += Tile) {
            const std::size_t k_end = std::min(kk + Tile, K);
            for (std::size_t jj = 0; jj < N; jj += Tile) {
                const std::size_t j_end = std::min(jj + Tile, N);
                for (std::size_t i = ii; i < i_end; ++i) {
                    for (std::size_t k = kk; k < k_end; ++k) {
                        const float a_ik = A.at(i, k);
                        for (std::size_t j = jj; j < j_end; ++j) {
                            C.at(i, j) += a_ik * B.at(k, j);
                        }
                    }
                }
            }
        }
    }
}

template <std::size_t Tile = 32>
inline void gemm_avx2_fma_f32(const core::TensorView2D<const float>& A,
                              const core::TensorView2D<const float>& B,
                              core::TensorView2D<float> C) noexcept {
    constexpr std::size_t kVecWidth = 8;
    constexpr std::size_t kDualVecWidth = kVecWidth * 2;
    const std::size_t M = A.rows();
    const std::size_t K = A.cols();
    const std::size_t N = B.cols();

    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            C.at(i, j) = 0.0f;
        }
    }

    for (std::size_t ii = 0; ii < M; ii += Tile) {
        const std::size_t i_end = std::min(ii + Tile, M);
        for (std::size_t jj = 0; jj < N; jj += Tile) {
            const std::size_t j_end = std::min(jj + Tile, N);
            for (std::size_t kk = 0; kk < K; kk += Tile) {
                const std::size_t k_end = std::min(kk + Tile, K);

                for (std::size_t i = ii; i < i_end; ++i) {
                    std::size_t j = jj;

                    for (; j + kDualVecWidth <= j_end; j += kDualVecWidth) {
                        __m256 acc0 = _mm256_loadu_ps(C.row_ptr(i) + j);
                        __m256 acc1 = _mm256_loadu_ps(C.row_ptr(i) + j + kVecWidth);

                        for (std::size_t k = kk; k < k_end; ++k) {
                            const __m256 a_vec = _mm256_set1_ps(A.at(i, k));
                            const __m256 b_vec0 = _mm256_loadu_ps(B.row_ptr(k) + j);
                            const __m256 b_vec1 = _mm256_loadu_ps(B.row_ptr(k) + j + kVecWidth);
                            acc0 = _mm256_fmadd_ps(a_vec, b_vec0, acc0);
                            acc1 = _mm256_fmadd_ps(a_vec, b_vec1, acc1);
                        }

                        _mm256_storeu_ps(C.row_ptr(i) + j, acc0);
                        _mm256_storeu_ps(C.row_ptr(i) + j + kVecWidth, acc1);
                    }

                    for (; j + kVecWidth <= j_end; j += kVecWidth) {
                        __m256 acc = _mm256_loadu_ps(C.row_ptr(i) + j);

                        for (std::size_t k = kk; k < k_end; ++k) {
                            const __m256 a_vec = _mm256_set1_ps(A.at(i, k));
                            const __m256 b_vec = _mm256_loadu_ps(B.row_ptr(k) + j);
                            acc = _mm256_fmadd_ps(a_vec, b_vec, acc);
                        }

                        _mm256_storeu_ps(C.row_ptr(i) + j, acc);
                    }

                    for (; j < j_end; ++j) {
                        float scalar_acc = C.at(i, j);
                        for (std::size_t k = kk; k < k_end; ++k) {
                            scalar_acc += A.at(i, k) * B.at(k, j);
                        }
                        C.at(i, j) = scalar_acc;
                    }
                }
            }
        }
    }
}

} // namespace vortex::ops
