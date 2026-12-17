#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace vortex::core {

template <typename T>
class TensorView2D {
public:
    using value_type = T;
    using pointer = T*;
    using reference = T&;

    constexpr TensorView2D() noexcept = default;

    constexpr TensorView2D(pointer data,
                           std::size_t rows,
                           std::size_t cols,
                           std::size_t row_stride) noexcept
        : data_(data),
          rows_(rows),
          cols_(cols),
          row_stride_(row_stride) {}

    [[nodiscard]] constexpr bool empty() const noexcept {
        return data_ == nullptr || rows_ == 0 || cols_ == 0;
    }

    [[nodiscard]] constexpr pointer data() const noexcept { return data_; }
    [[nodiscard]] constexpr std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] constexpr std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] constexpr std::size_t row_stride() const noexcept { return row_stride_; }

    [[nodiscard]] constexpr bool is_contiguous() const noexcept {
        return row_stride_ == cols_;
    }

    [[nodiscard]] constexpr reference at(std::size_t r, std::size_t c) const noexcept {
        return data_[r * row_stride_ + c];
    }

    [[nodiscard]] constexpr pointer row_ptr(std::size_t r) const noexcept {
        return data_ + (r * row_stride_);
    }

    [[nodiscard]] constexpr TensorView2D slice_rows(std::size_t start_row,
                                                    std::size_t count) const noexcept {
        if (data_ == nullptr || start_row >= rows_ || count == 0) {
            return TensorView2D{};
        }
        const std::size_t clamped = (start_row + count <= rows_) ? count : (rows_ - start_row);
        return TensorView2D{data_ + (start_row * row_stride_), clamped, cols_, row_stride_};
    }

private:
    pointer data_{nullptr};
    std::size_t rows_{0};
    std::size_t cols_{0};
    std::size_t row_stride_{0};
};

} // namespace vortex::core
