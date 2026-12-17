#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <fcntl.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace hybrid {
constexpr int dimension = 2880;
constexpr unsigned capacity = 128;
constexpr std::size_t y_bytes = std::size_t(dimension) * dimension;
#ifdef X5_PLANAR_RING
// FFmpeg requires 64-byte lines, including both 1440-wide chroma planes.
// Allow SIMD overreads past the last row without touching the next plane.
constexpr unsigned chroma_pitch = (dimension / 2 + 63) & ~63u;
constexpr std::size_t u_offset = y_bytes + 64;
constexpr std::size_t v_offset = u_offset + chroma_pitch * (dimension / 2) + 64;
constexpr std::size_t pixel_bytes = v_offset + chroma_pitch * (dimension / 2) + 64;
constexpr std::uint32_t magic = 0x58355031;
#else
constexpr std::size_t pixel_bytes = y_bytes * 3 / 2;
constexpr std::uint32_t magic = 0x58354e31;
#endif
static_assert(__atomic_always_lock_free(sizeof(std::uint32_t), nullptr));

// One producer and one consumer share each lens ring. Publishing a slot releases
// its pixels and metadata; retiring it lets the producer overwrite that slot.
enum : std::uint32_t { running, finished, failed };

struct alignas(64) Control {
    std::uint32_t version;
    std::uint32_t status;
    std::uint32_t produced;
    std::uint32_t consumed;
};

struct alignas(64) Slot {
    std::int64_t pts;
    int flags;
    int picture;
#ifdef X5_PLANAR_RING
    alignas(64)
#endif
    std::uint8_t pixels[pixel_bytes];
};

struct Ring {
    Control control;
    Slot slot[capacity];
};

inline std::uint32_t load(const std::uint32_t& value) {
    return __atomic_load_n(&value, __ATOMIC_ACQUIRE);
}

inline void set(std::uint32_t& word, std::uint32_t value) {
    __atomic_store_n(&word, value, __ATOMIC_RELEASE);
    syscall(SYS_futex, &word, FUTEX_WAKE, 1, nullptr, nullptr, 0);
}

inline void wait(std::uint32_t& word, std::uint32_t current) {
    const timespec limit{1, 0};
    if (syscall(SYS_futex, &word, FUTEX_WAIT, current, &limit, nullptr, 0) == -1 &&
        errno != EINTR && errno != EAGAIN && errno != ETIMEDOUT) {
        throw std::runtime_error("Could not wait on the hybrid decode ring");
    }
}

class Mapping {
public:
    Mapping(const char* path, bool producer) {
        const int fd = open(path, O_RDWR | (producer ? O_CREAT | O_EXCL : 0), 0600);
        if (fd < 0) throw std::runtime_error("Could not open hybrid decode ring");
        struct stat status {};
        const bool valid = producer ? ftruncate(fd, sizeof(Ring)) == 0 :
                                     fstat(fd, &status) == 0 && status.st_size == sizeof(Ring);
        void* address = valid ? mmap(nullptr, sizeof(Ring), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
        close(fd);
        if (address == MAP_FAILED) throw std::runtime_error("Could not map hybrid decode ring");
        ring_ = static_cast<Ring*>(address);
        if (producer) set(ring_->control.version, magic);
        else if (load(ring_->control.version) != magic) {
            munmap(ring_, sizeof(Ring));
            throw std::runtime_error("Invalid hybrid decode ring");
        }
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() { munmap(ring_, sizeof(Ring)); }

    Ring* address() const { return ring_; }
    Control& state() const { return ring_->control; }
    Slot& slot(std::uint32_t index) const { return ring_->slot[index % capacity]; }

private:
    Ring* ring_;
};
}  // namespace hybrid
