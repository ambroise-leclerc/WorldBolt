// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.lanes
// Role: how the bytes of a weights file reach memory (ADR-012). A read lane takes requests, each
//       naming a range of the file, a destination and a ticket, and gives exactly one completion
//       for each request it accepted. The memory mapping of the file is the reference lane.
//       Direct reads, made by several threads past the page cache, are another lane behind the
//       same interface. Which one to use is a measurement to make, not a reputation to trust.

module;

// POSIX, for the mapping and for reads that bypass the page cache. Included before the imports.
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

export module worldbolt.compute.lanes;

import std;
import worldbolt.core;

export namespace worldbolt::compute {

/// Bytes at an address that is a multiple of an alignment, as direct reads need them.
class AlignedBytes {
public:
    AlignedBytes() = default;

    /// `size` bytes at an address that is a multiple of `alignment`, a power of two. Their values
    /// are not set: they are there to be read into, and touching them all first would cost as much
    /// as a read. The padding after them is zeros.
    [[nodiscard]] static Result<AlignedBytes> create(std::size_t size, std::size_t alignment) {
        if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
            return fail(ErrorCode::InvalidArgument, "an alignment is a power of two");
        }
        AlignedBytes result;
        result.size_ = size;
        if (size == 0) {
            return result;
        }
        const std::size_t capacity = (size + alignment - 1) / alignment * alignment;
        void* raw = std::aligned_alloc(std::max(alignment, sizeof(void*)), capacity);
        if (raw == nullptr) {
            return fail(ErrorCode::Io, std::format("cannot allocate {} aligned bytes", capacity));
        }
        std::memset(static_cast<std::byte*>(raw) + size, 0, capacity - size);
        result.data_.reset(static_cast<std::byte*>(raw));
        result.capacity_ = capacity;
        return result;
    }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    /// The bytes that count.
    [[nodiscard]] std::span<std::byte> bytes() noexcept { return {data_.get(), size_}; }
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return {data_.get(), size_}; }
    /// The bytes that count and the padding after them, up to a multiple of the alignment.
    [[nodiscard]] std::span<std::byte> padded() noexcept { return {data_.get(), capacity_}; }
    /// Fewer bytes count from now on. A larger size is ignored.
    void truncate(std::size_t size) noexcept { size_ = std::min(size_, size); }

private:
    struct Free {
        void operator()(std::byte* pointer) const noexcept { std::free(pointer); }
    };
    std::unique_ptr<std::byte, Free> data_;
    std::size_t size_{0};
    std::size_t capacity_{0};
};

/// One read: `destination.size()` bytes of the file from `offset`. The destination must stay
/// valid until the completion that carries `ticket` has been handed out.
struct ReadRequest {
    std::uint64_t offset{0};
    std::span<std::byte> destination{};
    std::uint64_t ticket{0};
};

/// The end of one read: the bytes that arrived, fewer than asked only when the file ends in the
/// range, or the error.
struct ReadCompletion {
    std::uint64_t ticket{0};
    Result<std::size_t> bytes{std::size_t{0}};
};

class ReadLane {
public:
    ReadLane() = default;
    ReadLane(const ReadLane&) = delete;
    ReadLane& operator=(const ReadLane&) = delete;
    /// A lane that goes away finishes the reads it has started and starts no other: no
    /// destination is written afterwards. Completions that were not handed out are lost.
    virtual ~ReadLane() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual std::uint64_t fileBytes() const noexcept = 0;
    /// What the offset, the length and the address of the destination of a request must be
    /// multiples of. 1: anything.
    [[nodiscard]] virtual std::size_t alignment() const noexcept = 0;

    /// Accepts a request, or refuses it with InvalidArgument: an empty destination, an offset at
    /// or after the end of the file, or a range that is not aligned as the lane needs. A request
    /// that was accepted gets exactly one completion; one that was refused gets none.
    [[nodiscard]] virtual Result<void> submit(const ReadRequest& request) = 0;

    /// The completions that are ready. When none is and requests are pending, waits for one.
    /// Empty when nothing is pending.
    [[nodiscard]] virtual std::vector<ReadCompletion> wait() = 0;

    /// Requests accepted whose completion has not been handed out.
    [[nodiscard]] virtual std::size_t pending() const = 0;

protected:
    /// What every lane refuses.
    [[nodiscard]] Result<void> check(const ReadRequest& request) const {
        const std::size_t aligned = alignment();
        if (request.destination.empty()) {
            return fail(ErrorCode::InvalidArgument, "a read needs a destination");
        }
        if (request.offset >= fileBytes()) {
            return fail(ErrorCode::InvalidArgument,
                        std::format("a read at {} starts after the {} bytes of the file", request.offset, fileBytes()));
        }
        if (request.offset % aligned != 0 || request.destination.size() % aligned != 0 ||
            reinterpret_cast<std::uintptr_t>(request.destination.data()) % aligned != 0) {
            return fail(ErrorCode::InvalidArgument,
                        std::format("the {} lane reads ranges whose offset, length and destination are multiples of {}", name(), aligned));
        }
        return {};
    }
};

/// The reference lane: the file is mapped in memory and a read is a copy out of the mapping. A
/// request is completed when it is accepted. The bytes come through the page cache: a range read
/// before is read from memory.
class MappedLane final : public ReadLane {
public:
    [[nodiscard]] static Result<std::unique_ptr<MappedLane>> open(const std::filesystem::path& path) {
        const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (descriptor < 0) {
            return fail(ErrorCode::Io, std::format("cannot open '{}': {}", path.string(), std::strerror(errno)));
        }
        struct stat status {};
        if (::fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode)) {
            ::close(descriptor);
            return fail(ErrorCode::Io, std::format("'{}' is not a file that can be mapped", path.string()));
        }
        std::unique_ptr<MappedLane> lane{new MappedLane};
        lane->bytes_ = static_cast<std::uint64_t>(status.st_size);
        if (lane->bytes_ != 0) {
            void* mapping = ::mmap(nullptr, static_cast<std::size_t>(lane->bytes_), PROT_READ, MAP_PRIVATE, descriptor, 0);
            if (mapping == MAP_FAILED) {
                const int reason = errno;
                ::close(descriptor);
                return fail(ErrorCode::Io, std::format("cannot map '{}': {}", path.string(), std::strerror(reason)));
            }
            lane->mapping_ = static_cast<const std::byte*>(mapping);
        }
        ::close(descriptor); // the mapping keeps the file
        return lane;
    }

    ~MappedLane() override {
        if (mapping_ != nullptr) {
            ::munmap(const_cast<std::byte*>(mapping_), static_cast<std::size_t>(bytes_));
        }
    }

    [[nodiscard]] std::string_view name() const noexcept override { return "mapping"; }
    [[nodiscard]] std::uint64_t fileBytes() const noexcept override { return bytes_; }
    [[nodiscard]] std::size_t alignment() const noexcept override { return 1; }

    [[nodiscard]] Result<void> submit(const ReadRequest& request) override {
        if (auto checked = check(request); !checked) {
            return checked;
        }
        const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(request.destination.size(), bytes_ - request.offset));
        std::memcpy(request.destination.data(), mapping_ + request.offset, count);
        ready_.push_back({.ticket = request.ticket, .bytes = count});
        return {};
    }

    [[nodiscard]] std::vector<ReadCompletion> wait() override { return std::exchange(ready_, {}); }
    [[nodiscard]] std::size_t pending() const override { return ready_.size(); }

private:
    MappedLane() = default;

    const std::byte* mapping_{nullptr};
    std::uint64_t bytes_{0};
    std::vector<ReadCompletion> ready_;
};

/// Reads that bypass the page cache, several at a time: each of its threads takes a request and
/// reads its range directly into the destination. Ranges are whole blocks at block-aligned
/// addresses.
class DirectLane final : public ReadLane {
public:
    static constexpr std::size_t block = 4096;

    /// Fails with Unsupported when the file system refuses direct reads, and with InvalidArgument
    /// for no thread or more than 64.
    [[nodiscard]] static Result<std::unique_ptr<DirectLane>> open(const std::filesystem::path& path, std::uint32_t threads = 4) {
        if (threads == 0 || threads > 64) {
            return fail(ErrorCode::InvalidArgument, "a direct lane has 1 to 64 threads");
        }
        const int descriptor = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (descriptor < 0) {
            const int reason = errno;
            if (reason == EINVAL) {
                return fail(ErrorCode::Unsupported, std::format("the file system of '{}' refuses direct reads", path.string()));
            }
            return fail(ErrorCode::Io, std::format("cannot open '{}': {}", path.string(), std::strerror(reason)));
        }
        struct stat status {};
        if (::fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode)) {
            ::close(descriptor);
            return fail(ErrorCode::Io, std::format("'{}' is not a file that can be read directly", path.string()));
        }
        std::unique_ptr<DirectLane> lane{new DirectLane};
        lane->descriptor_ = descriptor;
        lane->bytes_ = static_cast<std::uint64_t>(status.st_size);
        lane->threads_ = threads;
        for (std::uint32_t t = 0; t < threads; ++t) {
            lane->workers_.emplace_back([self = lane.get()] { self->work(); });
        }
        return lane;
    }

    ~DirectLane() override {
        {
            const std::lock_guard lock{mutex_};
            stopping_ = true;
        }
        work_.notify_all();
        workers_.clear(); // joins: the reads that were started finish, the others never start
        ::close(descriptor_);
    }

    [[nodiscard]] std::string_view name() const noexcept override { return "direct"; }
    [[nodiscard]] std::uint64_t fileBytes() const noexcept override { return bytes_; }
    [[nodiscard]] std::size_t alignment() const noexcept override { return block; }
    [[nodiscard]] std::uint32_t threads() const noexcept { return threads_; }

    [[nodiscard]] Result<void> submit(const ReadRequest& request) override {
        if (auto checked = check(request); !checked) {
            return checked;
        }
        {
            const std::lock_guard lock{mutex_};
            queue_.push_back(request);
            ++pending_;
        }
        work_.notify_one();
        return {};
    }

    [[nodiscard]] std::vector<ReadCompletion> wait() override {
        std::unique_lock lock{mutex_};
        done_.wait(lock, [this] { return !ready_.empty() || pending_ == 0; });
        pending_ -= ready_.size();
        return std::exchange(ready_, {});
    }

    [[nodiscard]] std::size_t pending() const override {
        const std::lock_guard lock{mutex_};
        return pending_;
    }

private:
    DirectLane() = default;

    void work() {
        for (;;) {
            ReadRequest request;
            {
                std::unique_lock lock{mutex_};
                work_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
                if (stopping_) {
                    return;
                }
                request = queue_.front();
                queue_.pop_front();
            }
            ReadCompletion completion{.ticket = request.ticket, .bytes = std::size_t{0}};
            std::size_t done = 0;
            while (done < request.destination.size()) {
                const ssize_t got = ::pread(descriptor_, request.destination.data() + done, request.destination.size() - done,
                                            static_cast<off_t>(request.offset + done));
                if (got < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    completion.bytes = fail(ErrorCode::Io, std::format("a direct read at {} failed: {}", request.offset + done,
                                                                       std::strerror(errno)));
                    break;
                }
                if (got == 0) {
                    break; // the file ends in the range
                }
                done += static_cast<std::size_t>(got);
            }
            if (completion.bytes) {
                completion.bytes = done;
            }
            {
                const std::lock_guard lock{mutex_};
                ready_.push_back(std::move(completion));
            }
            done_.notify_all();
        }
    }

    int descriptor_{-1};
    std::uint64_t bytes_{0};
    std::uint32_t threads_{0};
    mutable std::mutex mutex_;
    std::condition_variable work_;
    std::condition_variable done_;
    std::deque<ReadRequest> queue_;
    std::vector<ReadCompletion> ready_;
    std::size_t pending_{0};
    bool stopping_{false};
    std::vector<std::jthread> workers_; // last: destroyed first
};

struct ReadThroughOptions {
    std::uint64_t chunkBytes{8ULL << 20}; ///< The size of one request, rounded up to the lane's alignment.
    std::size_t inFlight{4};              ///< Requests the reader keeps pending at most.
    /// Only this many bytes from the start of the file are read. Rounded up to the lane's alignment.
    std::uint64_t limitBytes{std::numeric_limits<std::uint64_t>::max()};
};

/// A range of a file as a lane brought it: the lane reads whole blocks, so what was asked for
/// starts somewhere in the first of them.
struct FileRange {
    AlignedBytes read;     ///< The blocks that hold the range.
    std::size_t skip{0};   ///< Bytes of them before it.
    std::size_t length{0}; ///< Bytes of the range.

    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return read.bytes().subspan(skip, length); }
};

/// `length` bytes of the file from `offset`, read through a lane into aligned memory, by requests
/// of one chunk each, several pending at a time; `limitBytes` is not used. The lane must have no
/// other user meanwhile. Fails with InvalidArgument when the file ends before the range does.
///
/// When a read fails, arrives short of what the file holds, or a request is refused, no further
/// request is made, the completions of those already accepted are waited for, and the first error
/// is returned: nothing is still being written when this function returns.
[[nodiscard]] Result<FileRange> readRange(ReadLane& lane, std::uint64_t offset, std::uint64_t length, const ReadThroughOptions& options = {}) {
    if (options.chunkBytes == 0 || options.inFlight == 0) {
        return fail(ErrorCode::InvalidArgument, "reading through a lane needs a chunk size and at least one request at a time");
    }
    const std::uint64_t aligned = lane.alignment();
    const std::uint64_t file = lane.fileBytes();
    if (offset > file || length > file - offset) {
        return fail(ErrorCode::InvalidArgument, std::format("{} bytes from {} are not in a file of {}", length, offset, file));
    }
    const auto roundUp = [aligned](std::uint64_t bytes) {
        return bytes > std::numeric_limits<std::uint64_t>::max() - aligned ? bytes : (bytes + aligned - 1) / aligned * aligned;
    };
    const std::uint64_t base = offset / aligned * aligned;
    const std::uint64_t total = std::min(file - base, roundUp(offset - base + length));
    const std::uint64_t chunk = roundUp(options.chunkBytes);
    if (total > std::numeric_limits<std::size_t>::max() - aligned) {
        return fail(ErrorCode::InvalidArgument, "the range does not fit in memory addresses");
    }
    auto buffer = AlignedBytes::create(static_cast<std::size_t>(total), static_cast<std::size_t>(std::max<std::uint64_t>(aligned, 64)));
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    const std::span<std::byte> destination = buffer->padded();
    std::map<std::uint64_t, std::uint64_t> expected; // ticket (the place in the range) -> bytes the file holds there
    std::optional<Error> failure;
    std::uint64_t next = 0;
    while (true) {
        while (!failure && next < total && expected.size() < options.inFlight) {
            const std::uint64_t asked = std::min<std::uint64_t>(chunk, destination.size() - next);
            const auto accepted = lane.submit({.offset = base + next,
                                               .destination = destination.subspan(static_cast<std::size_t>(next), static_cast<std::size_t>(asked)),
                                               .ticket = next});
            if (!accepted) {
                failure = accepted.error();
                break;
            }
            expected.emplace(next, std::min(asked, file - base - next));
            next += asked;
        }
        if (expected.empty()) {
            break;
        }
        const std::vector<ReadCompletion> completions = lane.wait();
        if (completions.empty() && lane.pending() == 0) {
            failure = failure.value_or(Error{ErrorCode::Io, std::format("the {} lane lost {} reads", lane.name(), expected.size())});
            break;
        }
        for (const ReadCompletion& completion : completions) {
            const auto found = expected.find(completion.ticket);
            if (found == expected.end()) {
                continue; // not one of ours
            }
            if (!completion.bytes) {
                failure = failure.value_or(completion.bytes.error());
            } else if (*completion.bytes != found->second) {
                failure = failure.value_or(Error{ErrorCode::Io, std::format("a read of {} bytes at {} gave {} through the {} lane",
                                                                            found->second, base + found->first, *completion.bytes, lane.name())});
            }
            expected.erase(found);
        }
    }
    if (failure) {
        return std::unexpected(*failure);
    }
    return FileRange{.read = std::move(*buffer), .skip = static_cast<std::size_t>(offset - base), .length = static_cast<std::size_t>(length)};
}

/// The start of the file, or all of it, read as `readRange` reads a range: one contiguous range in
/// aligned memory.
[[nodiscard]] Result<AlignedBytes> readThrough(ReadLane& lane, const ReadThroughOptions& options = {}) {
    const std::uint64_t aligned = lane.alignment();
    const std::uint64_t file = lane.fileBytes();
    const std::uint64_t limit = options.limitBytes > std::numeric_limits<std::uint64_t>::max() - aligned ? options.limitBytes : (options.limitBytes + aligned - 1) / aligned * aligned;
    auto range = readRange(lane, 0, std::min(file, limit), options);
    if (!range) {
        return std::unexpected(range.error());
    }
    return std::move(range->read);
}

} // namespace worldbolt::compute
