#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
constexpr size_t digest_bytes = 32;
constexpr size_t queue_depth = 8;
using Sha256 = unsigned char* (*)(const unsigned char*, size_t, unsigned char*);

[[noreturn]] void fail(const char* action, const char* name) {
    std::fprintf(stderr, "X5 FDS archive: %s (%s)\n", action, name);
    std::abort();
}

class ArchiveWriter {
    struct Task {
        size_t ordinal;
        std::string filename;
        std::unique_ptr<unsigned char[]> data;
        size_t size;
    };

public:
    ArchiveWriter(const char* directory, unsigned count, Sha256 digest)
        : directory_(directory), digest_(digest), digests_(count), worker_(&ArchiveWriter::write, this) {}

    void submit(const char* filename, unsigned char* data, size_t size) {
        std::unique_lock lock(mutex_);
        if (closed_ || submitted_ >= digests_.size() || !data || !size) fail("queue checkpoint", filename);
        space_.wait(lock, [this] { return submitted_ - completed_ < queue_depth; });
        tasks_.push({submitted_++, filename, std::unique_ptr<unsigned char[]>(data), size});
        peak_ = std::max(peak_, submitted_ - completed_);
        lock.unlock();
        ready_.notify_one();
    }

    unsigned finish(unsigned char* hashes) {
        {
            std::lock_guard lock(mutex_);
            if (submitted_ != digests_.size()) fail("finish incomplete checkpoint archive", directory_.c_str());
            closed_ = true;
        }
        ready_.notify_one();
        worker_.join();
        std::memcpy(hashes, digests_.data(), digest_bytes * digests_.size());
        return static_cast<unsigned>(peak_);
    }

private:
    void write() {
        for (;;) {
            Task task;
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [this] { return closed_ || !tasks_.empty(); });
                if (tasks_.empty()) return;
                task = std::move(tasks_.front());
                tasks_.pop();
            }
            const auto path = directory_ + '/' + task.filename;
            auto* stream = std::fopen(path.c_str(), "wb");
            if (!stream) fail("open checkpoint", path.c_str());
            const auto written = std::fwrite(task.data.get(), 1, task.size, stream);
            if (std::fclose(stream) || written != task.size) fail("write checkpoint", path.c_str());
            if (!digest_(task.data.get(), task.size, digests_[task.ordinal].data())) {
                fail("compute checkpoint digest", path.c_str());
            }
            {
                std::lock_guard lock(mutex_);
                ++completed_;
            }
            space_.notify_one();
        }
    }

    std::string directory_;
    Sha256 digest_;
    std::vector<std::array<unsigned char, digest_bytes>> digests_;
    std::mutex mutex_;
    std::condition_variable ready_, space_;
    std::queue<Task> tasks_;
    size_t submitted_ = 0, completed_ = 0, peak_ = 0;
    bool closed_ = false;
    std::thread worker_;
};
}

extern "C" ArchiveWriter* x5_fds_archive_open(const char* directory, unsigned count, Sha256 digest) {
    return new ArchiveWriter(directory, count, digest);
}

extern "C" unsigned char* x5_fds_archive_allocate(size_t bytes) {
    return new unsigned char[bytes]{};
}

extern "C" void x5_fds_archive_submit(ArchiveWriter* writer, const char* filename, unsigned char* data, size_t size) {
    writer->submit(filename, data, size);
}

extern "C" unsigned x5_fds_archive_finish(ArchiveWriter* writer, unsigned char* hashes) {
    std::unique_ptr<ArchiveWriter> finished(writer);
    return finished->finish(hashes);
}
