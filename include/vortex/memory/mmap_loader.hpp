#pragma once

#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace vortex::memory {

class MappedWeightFile {
public:
    MappedWeightFile() noexcept = default;

    MappedWeightFile(const MappedWeightFile&) = delete;
    MappedWeightFile& operator=(const MappedWeightFile&) = delete;

    MappedWeightFile(MappedWeightFile&& other) noexcept
        : addr_(other.addr_), size_(other.size_), fd_(other.fd_) {
        other.addr_ = MAP_FAILED;
        other.size_ = 0;
        other.fd_ = -1;
    }

    MappedWeightFile& operator=(MappedWeightFile&& other) noexcept {
        if (this != &other) {
            close();
            addr_ = other.addr_;
            size_ = other.size_;
            fd_ = other.fd_;
            other.addr_ = MAP_FAILED;
            other.size_ = 0;
            other.fd_ = -1;
        }
        return *this;
    }

    ~MappedWeightFile() noexcept {
        close();
    }

    [[nodiscard]] bool open_read_only(const char* path) noexcept {
        close();
        if (path == nullptr) {
            return false;
        }

        const int fd = ::open(path, O_RDONLY);
        if (fd < 0) {
            return false;
        }

        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            return false;
        }

        const std::size_t bytes = static_cast<std::size_t>(st.st_size);
        void* mapped = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            ::close(fd);
            return false;
        }

        addr_ = mapped;
        size_ = bytes;
        fd_ = fd;
        return true;
    }

    void advise_sequential() const noexcept {
        if (is_open()) {
            (void)::madvise(addr_, size_, MADV_SEQUENTIAL);
        }
    }

    void close() noexcept {
        if (addr_ != MAP_FAILED && addr_ != nullptr && size_ > 0) {
            (void)::munmap(addr_, size_);
        }
        if (fd_ >= 0) {
            (void)::close(fd_);
        }
        addr_ = MAP_FAILED;
        size_ = 0;
        fd_ = -1;
    }

    [[nodiscard]] bool is_open() const noexcept {
        return addr_ != MAP_FAILED && addr_ != nullptr && size_ > 0;
    }

    [[nodiscard]] const void* data() const noexcept { return addr_; }
    [[nodiscard]] std::size_t size_bytes() const noexcept { return size_; }

private:
    void* addr_{MAP_FAILED};
    std::size_t size_{0};
    int fd_{-1};
};

} // namespace vortex::memory
