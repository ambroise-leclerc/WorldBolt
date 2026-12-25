// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.links
// Role: a link carries bytes from one memory domain to another, and what the engine knows of it is
//       what was measured on this machine (ADR-012). This file holds the description of a link,
//       the statistics kept of its measures, and the two probes that need nothing but the host:
//       copies within host memory and direct reads from storage.

module;

// POSIX, for reads that bypass the page cache. Included before the imports.
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

export module worldbolt.compute.links;

import std;
import worldbolt.core;

export namespace worldbolt::compute {

/// What else the machine was doing while a link was measured: nothing the workshop asked of it,
/// or computing, on other threads of the processor, with a load of the workshop's own (`Busy`). A
/// measure at rest says nothing of the same link under load, and a measure under one load says
/// nothing of another.
enum class Load : std::uint8_t { AtRest, WhileComputing };

/// The measures of one transfer size. Times are for one transfer of `transferBytes`.
struct LinkMeasure {
    std::uint64_t transferBytes{0};
    std::uint32_t passes{0};
    double medianSeconds{0.0};
    double percentile95Seconds{0.0};

    [[nodiscard]] double medianBytesPerSecond() const noexcept {
        return medianSeconds > 0.0 ? static_cast<double>(transferBytes) / medianSeconds : 0.0;
    }
    [[nodiscard]] double percentile95BytesPerSecond() const noexcept {
        return percentile95Seconds > 0.0 ? static_cast<double>(transferBytes) / percentile95Seconds : 0.0;
    }
};

/// A measured link. A size that could not be measured is absent from `measures`: it is unknown.
struct Link {
    std::string from{};
    std::string to{};
    Load load{Load::AtRest};
    std::uint32_t busyThreads{0};       ///< Under load: the threads that computed while it was measured.
    std::uint32_t parallelTransfers{1}; ///< Transfers made at the same time; a measure is of all of them together.
    bool verified{false};               ///< The bytes that arrived were compared with those that left.
    std::vector<LinkMeasure> measures{};
};

/// Median and 95th percentile (nearest rank) of the times of the passes of one transfer size.
/// Fails with InvalidArgument when there is no pass or when a time is not a positive number.
[[nodiscard]] Result<LinkMeasure> summarise(std::uint64_t transferBytes, std::span<const double> secondsPerPass) {
    if (secondsPerPass.empty()) {
        return fail(ErrorCode::InvalidArgument, "a measure needs at least one pass");
    }
    std::vector<double> sorted{secondsPerPass.begin(), secondsPerPass.end()};
    for (const double seconds : sorted) {
        if (!(seconds > 0.0) || !std::isfinite(seconds)) {
            return fail(ErrorCode::InvalidArgument, "the time of a pass must be a positive number");
        }
    }
    std::ranges::sort(sorted);
    const std::size_t count = sorted.size();
    const double median = count % 2 == 1 ? sorted[count / 2] : (sorted[count / 2 - 1] + sorted[count / 2]) / 2.0;
    const auto rank = static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(count)));
    return LinkMeasure{.transferBytes = transferBytes,
                       .passes = static_cast<std::uint32_t>(count),
                       .medianSeconds = median,
                       .percentile95Seconds = sorted[std::max<std::size_t>(rank, 1) - 1]};
}

/// A load of the workshop's own, for a measure made while the machine computes: threads that each
/// add up the products of two arrays of a million 32-bit floats of their own, 8 MiB a thread, over
/// and over, and write the sum back into one of them, until this object is destroyed. It is
/// memory and arithmetic both, as a kernel of the engine is; it is not the engine, and not what
/// any model does. `passes` counts the whole passes made so far: a load that made none loaded
/// nothing.
class Busy {
public:
    /// What the load is, for whoever keeps a measure made under it: another load is another measure.
    static constexpr std::string_view what = "each adding up the products of two arrays of 1048576 floats";

    /// Starts the load, or says why it cannot be: the arrays of every thread are taken before any
    /// thread starts, so that a machine without the memory for them is told so, and computes
    /// nothing.
    [[nodiscard]] static Result<std::unique_ptr<Busy>> start(std::uint32_t threads) {
        try {
            std::vector<std::array<std::vector<float>, 2>> arrays(threads);
            for (std::uint32_t thread = 0; thread < threads; ++thread) {
                for (std::vector<float>& array : arrays[thread]) {
                    array.resize(elements);
                }
                for (std::size_t i = 0; i < elements; ++i) {
                    arrays[thread][0][i] = static_cast<float>((i * 7 + thread) % 1013) / 1013.0F;
                    arrays[thread][1][i] = static_cast<float>((i * 13 + 5) % 997) / 997.0F;
                }
            }
            return std::unique_ptr<Busy>{new Busy{std::move(arrays)}};
        } catch (const std::bad_alloc&) {
            return fail(ErrorCode::Unsupported, std::format("the machine has not the memory for a load of {} threads, 8 MiB each", threads));
        } catch (const std::system_error& error) {
            return fail(ErrorCode::Unsupported, std::format("the threads of the load could not be started: {}", error.what()));
        }
    }

    [[nodiscard]] std::uint32_t threads() const noexcept { return static_cast<std::uint32_t>(workers_.size()); }
    [[nodiscard]] std::uint64_t passes() const noexcept { return passes_.load(); }

    /// Says of a link that it was measured under this load.
    void mark(Link& link) const noexcept {
        link.load = Load::WhileComputing;
        link.busyThreads = threads();
    }

private:
    explicit Busy(std::vector<std::array<std::vector<float>, 2>> arrays) : arrays_{std::move(arrays)} {
        workers_.reserve(arrays_.size());
        for (std::size_t thread = 0; thread < arrays_.size(); ++thread) {
            workers_.emplace_back([this, thread](const std::stop_token& stop) {
                std::vector<float>& first = arrays_[thread][0];
                const std::vector<float>& second = arrays_[thread][1];
                started_.fetch_add(1);
                while (!stop.stop_requested()) {
                    float sum = 0.0F;
                    for (std::size_t i = 0; i < elements; ++i) {
                        sum += first[i] * second[i];
                    }
                    first[passes_.fetch_add(1) % elements] = sum / static_cast<float>(elements);
                }
            });
        }
        // The load is there once every thread computes.
        while (started_.load() != workers_.size()) {
            std::this_thread::yield();
        }
    }

    static constexpr std::size_t elements = std::size_t{1} << 20;
    std::vector<std::array<std::vector<float>, 2>> arrays_; ///< Two arrays a thread, taken before any thread starts.
    std::atomic<std::uint64_t> passes_{0};
    std::atomic<std::uint32_t> started_{0};
    std::vector<std::jthread> workers_; ///< Last: they stop and join before what they use is gone.
};

struct HostCopyOptions {
    std::vector<std::uint64_t> sizes{4ULL << 10, 256ULL << 10, 16ULL << 20, 64ULL << 20};
    std::uint32_t passes{9};
    std::uint32_t threads{1};
    /// Bytes the probe may allocate. A size whose buffers would not fit is not measured.
    std::uint64_t memoryBudget{512ULL << 20};
};

/// Measures copies from host memory to host memory, `threads` of them at the same time, each
/// between its own two buffers. A small transfer is repeated within a pass so that the clock's
/// resolution does not decide the result; the time kept is that of one transfer.
[[nodiscard]] Result<Link> measureHostCopy(const HostCopyOptions& options) {
    if (options.passes == 0 || options.threads == 0) {
        return fail(ErrorCode::InvalidArgument, "a copy probe needs at least one pass and one thread");
    }
    Link link{.from = "host", .to = "host", .parallelTransfers = options.threads, .verified = true, .measures = {}};
    for (const std::uint64_t size : options.sizes) {
        if (size == 0 || size > options.memoryBudget / 2 / options.threads) {
            continue; // not measured: unknown
        }
        const auto bytes = static_cast<std::size_t>(size);
        const std::uint64_t repeats = std::max<std::uint64_t>(1, (8ULL << 20) / size);
        std::vector<std::vector<std::byte>> sources(options.threads);
        std::vector<std::vector<std::byte>> destinations(options.threads);
        for (std::uint32_t t = 0; t < options.threads; ++t) {
            sources[t].resize(bytes);
            destinations[t].assign(bytes, std::byte{0});
            for (std::size_t i = 0; i < bytes; ++i) {
                sources[t][i] = static_cast<std::byte>((i * 131 + t * 17 + 7) & 0xFF);
            }
        }
        std::vector<double> seconds;
        seconds.reserve(options.passes);
        // One more pass than asked: the first one pays for the pages of the destination.
        for (std::uint32_t pass = 0; pass <= options.passes; ++pass) {
            std::atomic<bool> start{false};
            std::atomic<std::uint32_t> ready{0};
            std::vector<std::jthread> workers;
            workers.reserve(options.threads);
            for (std::uint32_t t = 0; t < options.threads; ++t) {
                workers.emplace_back([&, t] {
                    ready.fetch_add(1);
                    while (!start.load(std::memory_order_acquire)) {
                    }
                    for (std::uint64_t r = 0; r < repeats; ++r) {
                        std::memcpy(destinations[t].data(), sources[t].data(), bytes);
                    }
                });
            }
            while (ready.load() != options.threads) {
            }
            const auto before = std::chrono::steady_clock::now();
            start.store(true, std::memory_order_release);
            workers.clear(); // joins
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - before;
            if (pass != 0) {
                seconds.push_back(elapsed.count() / static_cast<double>(repeats));
            }
        }
        for (std::uint32_t t = 0; t < options.threads; ++t) {
            link.verified = link.verified && sources[t] == destinations[t];
        }
        // The time of a pass is that of `threads` transfers made together.
        auto measure = summarise(size * options.threads, seconds);
        if (!measure) {
            return std::unexpected(measure.error());
        }
        link.measures.push_back(*measure);
    }
    return link;
}

struct StorageReadOptions {
    std::vector<std::uint64_t> sizes{4ULL << 10, 256ULL << 10, 4ULL << 20, 64ULL << 20};
    std::uint32_t passes{9};
};

/// Measures reads of an existing file that bypass the page cache, at positions spread over the
/// file. The file is only read. Fails with Unsupported when the file system refuses direct reads:
/// a read through the cache would measure memory, not storage. A size larger than the file is not
/// measured.
///
/// The caller must first know that a block device is behind the file (probeStorage): a file system
/// held in memory accepts direct reads as well, and reading it measures memory.
[[nodiscard]] Result<Link> measureStorageRead(const std::filesystem::path& path, const StorageReadOptions& options) {
    constexpr std::uint64_t block = 4096;
    if (options.passes == 0) {
        return fail(ErrorCode::InvalidArgument, "a read probe needs at least one pass");
    }
    const int direct = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (direct < 0) {
        const int reason = errno;
        if (reason == EINVAL) {
            return fail(ErrorCode::Unsupported,
                        std::format("the file system of '{}' refuses direct reads", path.string()));
        }
        return fail(ErrorCode::Io, std::format("cannot open '{}': {}", path.string(), std::strerror(reason)));
    }
    const int buffered = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct Closer {
        int first;
        int second;
        ~Closer() {
            ::close(first);
            if (second >= 0) {
                ::close(second);
            }
        }
    } closer{direct, buffered};
    struct stat status {};
    if (buffered < 0 || ::fstat(direct, &status) != 0) {
        return fail(ErrorCode::Io, std::format("cannot examine '{}'", path.string()));
    }
    const auto fileBytes = static_cast<std::uint64_t>(status.st_size);

    Link link{.from = "storage", .to = "host", .parallelTransfers = 1, .verified = true, .measures = {}};
    for (const std::uint64_t size : options.sizes) {
        if (size == 0 || size % block != 0 || size > fileBytes) {
            continue; // not measured: unknown
        }
        const auto bytes = static_cast<std::size_t>(size);
        void* raw = std::aligned_alloc(block, bytes);
        if (raw == nullptr) {
            return fail(ErrorCode::Io, "cannot allocate an aligned buffer for direct reads");
        }
        const std::unique_ptr<void, decltype(&std::free)> buffer{raw, &std::free};
        const std::uint64_t positions = (fileBytes - size) / block + 1;
        std::vector<double> seconds;
        seconds.reserve(options.passes);
        for (std::uint32_t pass = 0; pass < options.passes; ++pass) {
            const std::uint64_t position = (static_cast<std::uint64_t>(pass) * 2654435761ULL % positions) * block;
            const auto before = std::chrono::steady_clock::now();
            std::size_t done = 0;
            while (done < bytes) {
                const ssize_t got = ::pread(direct, static_cast<char*>(raw) + done, bytes - done,
                                            static_cast<off_t>(position + done));
                if (got <= 0) {
                    return fail(ErrorCode::Io, std::format("a direct read of '{}' failed", path.string()));
                }
                done += static_cast<std::size_t>(got);
            }
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - before;
            seconds.push_back(elapsed.count());
            if (pass == 0) {
                // The same range through the cache must give the same bytes.
                std::vector<char> reference(bytes);
                std::size_t read = 0;
                while (read < bytes) {
                    const ssize_t got = ::pread(buffered, reference.data() + read, bytes - read,
                                                static_cast<off_t>(position + read));
                    if (got <= 0) {
                        return fail(ErrorCode::Io, std::format("a read of '{}' failed", path.string()));
                    }
                    read += static_cast<std::size_t>(got);
                }
                link.verified = link.verified && std::memcmp(reference.data(), raw, bytes) == 0;
            }
        }
        auto measure = summarise(size, seconds);
        if (!measure) {
            return std::unexpected(measure.error());
        }
        link.measures.push_back(*measure);
    }
    return link;
}

} // namespace worldbolt::compute
