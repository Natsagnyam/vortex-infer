#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>

namespace vortex::core {

inline constexpr std::size_t kRingCacheLine = 64;

template <typename T, std::size_t CapacityPow2>
class SpscRingBuffer {
    static_assert((CapacityPow2 >= 2) && ((CapacityPow2 & (CapacityPow2 - 1)) == 0),
                  "CapacityPow2 must be a power of two >= 2");
    static_assert(std::is_trivially_copyable_v<T>,
                  "Ring buffer elements should be trivially copyable for lock-free transfers");

    static constexpr std::size_t kMask = CapacityPow2 - 1;

    struct alignas(kRingCacheLine) PaddedHead {
        std::uint8_t top_pad[kRingCacheLine * 2 - sizeof(std::atomic<std::size_t>)];
        std::atomic<std::size_t> value{0};
        std::uint8_t bot_pad[kRingCacheLine * 2 - sizeof(std::atomic<std::size_t>)];
    };

    struct alignas(kRingCacheLine) PaddedTail {
        std::uint8_t top_pad[kRingCacheLine * 2 - sizeof(std::atomic<std::size_t>)];
        std::atomic<std::size_t> value{0};
        std::uint8_t bot_pad[kRingCacheLine * 2 - sizeof(std::atomic<std::size_t>)];
    };

public:
    SpscRingBuffer() noexcept = default;
    SpscRingBuffer(const SpscRingBuffer&) = delete;
    SpscRingBuffer& operator=(const SpscRingBuffer&) = delete;

    [[nodiscard]] bool try_push(const T& item) noexcept {
        const std::size_t tail = tail_.value.load(std::memory_order_relaxed);
        const std::size_t head = cached_head_;

        if ((tail - head) >= CapacityPow2) {
            cached_head_ = head_.value.load(std::memory_order_acquire);
            if ((tail - cached_head_) >= CapacityPow2) {
                return false;
            }
        }

        slots_[tail & kMask] = item;
        tail_.value.store(tail + 1, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool try_pop(T& out) noexcept {
        const std::size_t head = head_.value.load(std::memory_order_relaxed);
        const std::size_t tail = cached_tail_;

        if (head == tail) {
            cached_tail_ = tail_.value.load(std::memory_order_acquire);
            if (head == cached_tail_) {
                return false;
            }
        }

        out = slots_[head & kMask];
        head_.value.store(head + 1, std::memory_order_release);
        return true;
    }

private:
    alignas(kRingCacheLine) T slots_[CapacityPow2]{};

    PaddedTail tail_{};
    alignas(kRingCacheLine) std::size_t cached_head_{0};

    PaddedHead head_{};
    alignas(kRingCacheLine) std::size_t cached_tail_{0};
};

} // namespace vortex::core
