#include "vortex/core/tensor_view.hpp"
#include "vortex/memory/mmap_loader.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>

namespace {

float expected_weight(std::size_t r, std::size_t c, std::size_t cols) noexcept {
    const long long idx = static_cast<long long>(r * cols + c);
    const long long mod = idx % 127;
    return static_cast<float>(mod - 63) * 0.01f;
}

} // namespace

int main() {
    constexpr std::size_t kRows = 64;
    constexpr std::size_t kCols = 64;
    constexpr std::size_t kExpectedBytes = kRows * kCols * sizeof(float);
    const char* kWeightPath = "weights_f32.bin";

    vortex::memory::MappedWeightFile mapped;
    if (!mapped.open_read_only(kWeightPath)) {
        std::fprintf(stderr, "Failed to mmap %s\n", kWeightPath);
        return 1;
    }
    mapped.advise_sequential();
    std::printf("Mapped bytes: %zu (expected %zu)\n", mapped.size_bytes(), kExpectedBytes);
    assert(mapped.size_bytes() == kExpectedBytes);

    const auto* raw_floats = static_cast<const float*>(mapped.data());
    vortex::core::TensorView2D<const float> view(raw_floats, kRows, kCols, kCols);
    assert(!view.empty());
    assert(view.is_contiguous());

    const auto sub = view.slice_rows(8, 16);
    assert(sub.rows() == 16 && sub.cols() == kCols);

    const float expected_0_0 = expected_weight(0, 0, kCols);
    const float expected_8_3 = expected_weight(8, 3, kCols);
    const float actual_0_0 = view.at(0, 0);
    const float actual_8_3 = sub.at(0, 3);

    std::printf("at(0,0): actual=%.8f expected=%.8f diff=%.3e\n",
                static_cast<double>(actual_0_0),
                static_cast<double>(expected_0_0),
                static_cast<double>(std::fabs(actual_0_0 - expected_0_0)));
    std::printf("at(8,3): actual=%.8f expected=%.8f diff=%.3e\n",
                static_cast<double>(actual_8_3),
                static_cast<double>(expected_8_3),
                static_cast<double>(std::fabs(actual_8_3 - expected_8_3)));

    assert(std::fabs(actual_0_0 - expected_0_0) < 1e-5f);
    assert(std::fabs(actual_8_3 - expected_8_3) < 1e-5f);

    std::printf("Step 2 OK: mmap bytes=%zu, view=%zux%zu, slice=%zux%zu\n",
                mapped.size_bytes(),
                view.rows(),
                view.cols(),
                sub.rows(),
                sub.cols());
    return 0;
}
