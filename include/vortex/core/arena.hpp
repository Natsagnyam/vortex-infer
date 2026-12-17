#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>

namespace vortex::core {

inline constexpr std::size_t kCacheLineSize = 64;

class StaticArena {
public:
    StaticArena(void* backing_buffer, std::size_t capacity_bytes) noexcept
        : base_(static_cast<std::byte*>(backing_buffer)),
          capacity_(capacity_bytes),
          offset_(0) {}

    StaticArena(const StaticArena&) = delete;
    StaticArena& operator=(const StaticArena&) = delete;

    [[nodiscard]] void* allocate(std::size_t bytes, std::size_t alignment = kCacheLineSize) noexcept {
        if (base_ == nullptr || bytes == 0) {
            return nullptr;
        }
        if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
            return nullptr;
        }

        const std::uintptr_t current_addr = reinterpret_cast<std::uintptr_t>(base_) + offset_;
        const std::uintptr_t mask = static_cast<std::uintptr_t>(alignment) - 1;
        const std::uintptr_t aligned_addr = (current_addr + mask) & ~mask;
        const std::size_t next_offset =
            static_cast<std::size_t>(aligned_addr - reinterpret_cast<std::uintptr_t>(base_)) + bytes;

        if (next_offset > capacity_) {
            return nullptr;
        }

        offset_ = next_offset;
        return reinterpret_cast<void*>(aligned_addr);
    }

    template <typename T>
    [[nodiscard]] T* allocate_array(std::size_t count, std::size_t alignment = alignof(T)) noexcept {
        static_assert(std::is_trivially_destructible_v<T>,
                      "Arena array elements must be trivially destructible");
        if (count == 0) {
            return nullptr;
        }
        if (count > capacity_ / sizeof(T)) {
            return nullptr;
        }
        return static_cast<T*>(allocate(count * sizeof(T), alignment));
    }

    void reset() noexcept {
        offset_ = 0;
    }

    [[nodiscard]] std::size_t used_bytes() const noexcept { return offset_; }
    [[nodiscard]] std::size_t capacity_bytes() const noexcept { return capacity_; }

private:
    std::byte* base_;
    std::size_t capacity_;
    std::size_t offset_;
};

} // namespace vortex::core
