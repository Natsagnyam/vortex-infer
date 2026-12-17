#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vortex::quant {

struct QuantMetrics {
    float scale{1.0f};
    float max_abs_err{0.0f};
    double mse{0.0};
    double rmse{0.0};
};

struct SymmetricInt8Tensor {
    float scale{1.0f};
    std::vector<std::int8_t> qdata;
};

[[nodiscard]] inline SymmetricInt8Tensor quantize_symmetric_int8(const float* src,
                                                                 std::size_t count) {
    SymmetricInt8Tensor out;
    out.qdata.resize(count);
    if (src == nullptr || count == 0) {
        return out;
    }

    float max_abs = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        const float abs_val = std::fabs(src[i]);
        if (abs_val > max_abs) {
            max_abs = abs_val;
        }
    }

    if (max_abs == 0.0f) {
        out.scale = 1.0f;
        std::fill(out.qdata.begin(), out.qdata.end(), static_cast<std::int8_t>(0));
        return out;
    }

    out.scale = max_abs / 127.0f;
    const float inv_scale = 127.0f / max_abs;

    for (std::size_t i = 0; i < count; ++i) {
        const float scaled = std::nearbyint(src[i] * inv_scale);
        const float clamped = std::clamp(scaled, -127.0f, 127.0f);
        out.qdata[i] = static_cast<std::int8_t>(clamped);
    }
    return out;
}

[[nodiscard]] inline QuantMetrics evaluate_int8_roundtrip(const float* ref,
                                                          std::size_t count) {
    QuantMetrics metrics{};
    if (ref == nullptr || count == 0) {
        return metrics;
    }

    const SymmetricInt8Tensor q = quantize_symmetric_int8(ref, count);
    metrics.scale = q.scale;

    double sq_err_sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const float deq = static_cast<float>(q.qdata[i]) * q.scale;
        const float err = std::fabs(ref[i] - deq);
        if (err > metrics.max_abs_err) {
            metrics.max_abs_err = err;
        }
        sq_err_sum += static_cast<double>(err) * static_cast<double>(err);
    }

    metrics.mse = sq_err_sum / static_cast<double>(count);
    metrics.rmse = std::sqrt(metrics.mse);
    return metrics;
}

} // namespace vortex::quant
