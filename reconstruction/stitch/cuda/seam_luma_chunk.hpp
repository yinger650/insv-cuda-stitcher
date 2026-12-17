#pragma once

#include "seam_luma_stream.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <linux/futex.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <system_error>
#include <unistd.h>

namespace x5 {
struct SeamFrameSlot {
    std::uint32_t ready;
    std::uint32_t reserved;
    std::int64_t pts[2];
    unsigned char strips[2][seam_strip_bytes];
};
static_assert(sizeof(SeamFrameSlot) == 24 + 2 * seam_strip_bytes);

// Each chunk has one producer per lens and one ordered consumer. A writer
// publishes its bit only after finishing the PTS and payload stores.
class SeamChunk {
    const unsigned count_;
    const size_t bytes_;
    SeamFrameSlot* slots_;

    [[noreturn]] static void fail(const char* operation) {
        throw std::system_error(errno, std::generic_category(), operation);
    }

    SeamFrameSlot& slot(unsigned ordinal, unsigned side) const {
        if (ordinal >= count_ || side > 1) throw std::runtime_error("Invalid seam chunk frame or lens");
        return slots_[ordinal];
    }

public:
    SeamChunk(const char* path, unsigned count) : count_(count), bytes_(size_t(count) * sizeof(SeamFrameSlot)) {
        const int fd = open(path, O_RDWR | O_CLOEXEC | O_NOFOLLOW);
        if (fd < 0) fail("open seam chunk");
        struct stat status{};
        if (fstat(fd, &status) < 0 || !S_ISREG(status.st_mode) || status.st_size != static_cast<off_t>(bytes_)) {
            close(fd);
            throw std::runtime_error("Invalid seam chunk allocation");
        }
        auto* address = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        const int error = errno;
        close(fd);
        if (address == MAP_FAILED) throw std::system_error(error, std::generic_category(), "map seam chunk");
        slots_ = static_cast<SeamFrameSlot*>(address);
    }

    ~SeamChunk() { munmap(slots_, bytes_); }
    SeamChunk(const SeamChunk&) = delete;
    SeamChunk& operator=(const SeamChunk&) = delete;

    void write(unsigned ordinal, unsigned side, std::int64_t pts, const unsigned char* data) const {
        auto& frame = slot(ordinal, side);
        const auto bit = 1u << side;
        if (__atomic_load_n(&frame.ready, __ATOMIC_RELAXED) & bit) throw std::runtime_error("Repeated seam strip");
        frame.pts[side] = pts;
        std::memcpy(frame.strips[side], data, seam_strip_bytes);
        __atomic_fetch_or(&frame.ready, bit, __ATOMIC_RELEASE);
        if (syscall(SYS_futex, &frame.ready, FUTEX_WAKE, 1, nullptr, nullptr, 0) < 0) fail("publish seam strip");
    }

    void read(unsigned ordinal, unsigned side, std::int64_t pts, unsigned char* data) const {
        auto& frame = slot(ordinal, side);
        const auto bit = 1u << side;
        auto ready = __atomic_load_n(&frame.ready, __ATOMIC_ACQUIRE);
        while (!(ready & bit)) {
            if (syscall(SYS_futex, &frame.ready, FUTEX_WAIT, ready, nullptr, nullptr, 0) < 0 &&
                errno != EAGAIN && errno != EINTR) fail("wait for seam strip");
            ready = __atomic_load_n(&frame.ready, __ATOMIC_ACQUIRE);
        }
        if (frame.pts[side] != pts || frame.reserved) throw std::runtime_error("Unexpected PTS in seam chunk");
        std::memcpy(data, frame.strips[side], seam_strip_bytes);
    }
};
}
