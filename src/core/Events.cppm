// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.events
// Role: what the engine does, told as it does it (ADR-017, point 7). A backend, a session, say
//       what they did by publishing events into a stream: bytes moved to an executor and back,
//       kernels computed, batches handed to an adapter, memory taken and given back, the parts of
//       a step. Whoever wants to show or count what happened reads the stream; the engine does not
//       know whether anyone does. A run is replayed by folding its events: the totals of a replay
//       are the counters of the engine.
//
// An event carries numbers only. A name, of an executor, of a kernel, of a part of a step, is
// given a number by the stream once and travels as that number.

export module worldbolt.events;

import std;
import worldbolt.core;

export namespace worldbolt {

enum class EventKind : std::uint8_t {
    Placed,     ///< Bytes went from host memory to the memory an executor computes in.
    Fetched,    ///< Bytes came back from it to host memory.
    Kernel,     ///< One operation: computed, in host memory; recorded for its batch, on an adapter.
    Drawn,      ///< One image or shape drawn for a window, recorded for its batch: it computes nothing of a model.
    Batch,      ///< Kernels and copies handed to an adapter together, and waited for.
    Reserved,   ///< Memory taken in a domain.
    Released,   ///< Memory given back.
    HandedOver, ///< An image given to a window where it is, with no byte moved.
    Part,       ///< A part of a step of a session, with the time it took.
    Read,       ///< Bytes of a file came into host memory through a read lane, with the time from the request to its completion.
};

[[nodiscard]] constexpr std::string_view toString(EventKind kind) noexcept {
    switch (kind) {
    case EventKind::Placed: return "placed";
    case EventKind::Fetched: return "fetched";
    case EventKind::Kernel: return "kernel";
    case EventKind::Drawn: return "drawn";
    case EventKind::Batch: return "batch";
    case EventKind::Reserved: return "reserved";
    case EventKind::Released: return "released";
    case EventKind::HandedOver: return "handed over";
    case EventKind::Part: return "part";
    case EventKind::Read: return "read";
    }
    return "unknown";
}

/// One thing the engine did. Whoever publishes fills what the kind calls for and leaves the rest
/// at zero; the stream sets `sequence` and `at`.
struct Event {
    std::uint64_t sequence{0};       ///< Its place in the stream, from 0, without a gap.
    std::chrono::nanoseconds at{0};  ///< When it was published, since the stream was opened.
    EventKind kind{EventKind::Kernel};
    std::uint32_t executor{0};       ///< The number of the name of who did it. 0: nobody in particular.
    std::uint32_t what{0};           ///< The number of the name of the kernel, or of the part of a step.
    std::uint32_t domain{0};         ///< The memory domain the bytes are in, went to or came from (its DomainId).
    std::uint64_t bytes{0};          ///< Moved, taken or given back.
    std::uint64_t count{0};          ///< Elements a kernel computes, pixels a drawing may touch; kernels and drawings of a batch.
    std::chrono::nanoseconds took{0}; ///< A kernel computed in host memory, a batch waited for, a part of a step, a read.

    bool operator==(const Event&) const = default;
};

/// What one executor did.
struct ExecutorTotals {
    std::uint64_t bytesPlaced{0};
    std::uint64_t bytesFetched{0};
    std::uint64_t kernels{0};
    std::uint64_t drawn{0}; ///< Images and shapes drawn for a window: not operations of a model.
    std::uint64_t batches{0};
    std::uint64_t imagesHandedOver{0};
    std::uint64_t bytesRead{0}; ///< Of files, for a read lane.
    /// The time of the kernels it computed in host memory and of the batches it waited for.
    std::chrono::nanoseconds computing{0};
    /// The longest of those times: one kernel, or the wait for one batch.
    std::chrono::nanoseconds longest{0};

    bool operator==(const ExecutorTotals&) const = default;
};

/// What one part of a step took, over the steps.
struct PartTotals {
    std::uint64_t times{0};
    std::chrono::nanoseconds total{0};
    std::chrono::nanoseconds longest{0};

    bool operator==(const PartTotals&) const = default;
};

/// The number of the memory domain of the host, as the compute engine has it.
constexpr std::uint32_t hostMemory = 0;

/// The end of a link that is no memory: a file, wherever its bytes were. A lane that maps a file has
/// them from the memory the system keeps files in when they are there, and from storage otherwise.
constexpr std::uint32_t fileEnd = std::numeric_limits<std::uint32_t>::max();

/// The two ends of a link (ADR-012, point 2), as the memory domains it goes between. A link has a
/// direction: to a card and back from it are two.
struct LinkEnds {
    std::uint32_t from{0};
    std::uint32_t to{0};

    auto operator<=>(const LinkEnds&) const = default;
};

/// The link an event says bytes went over, or nothing for one that moved none between two memories.
/// Host memory is one end of each: an operand is placed from it, and fetched back to it, so that what
/// goes from a card to another is two transfers over two links.
[[nodiscard]] constexpr std::optional<LinkEnds> linkOf(const Event& event) noexcept {
    if (event.kind == EventKind::Read) {
        return LinkEnds{.from = fileEnd, .to = event.domain};
    }
    if (event.domain == hostMemory) {
        return std::nullopt;
    }
    switch (event.kind) {
    case EventKind::Placed: return LinkEnds{.from = hostMemory, .to = event.domain};
    case EventKind::Fetched: return LinkEnds{.from = event.domain, .to = hostMemory};
    default: return std::nullopt;
    }
}

/// What went over one link. What a link gives depends on the size of a transfer, so that the
/// transfers are counted by their size too: by the power of two each is at or above.
struct LinkTotals {
    struct Size {
        std::uint64_t transfers{0};
        std::uint64_t bytes{0};

        bool operator==(const Size&) const = default;
    };
    std::uint64_t transfers{0};
    std::uint64_t bytes{0};
    std::uint64_t largest{0};              ///< The bytes of the largest one.
    std::map<std::uint32_t, Size> bySize{}; ///< By the exponent: 10 for 1024 bytes and more, under 2048.

    void add(std::uint64_t moved) {
        ++transfers;
        bytes += moved;
        largest = std::max(largest, moved);
        Size& size = bySize[moved == 0 ? 0U : static_cast<std::uint32_t>(std::bit_width(moved) - 1)];
        ++size.transfers;
        size.bytes += moved;
    }

    /// The size most of the bytes went by: the mean of the transfers of the power of two that moved
    /// the most. 0 when nothing moved.
    [[nodiscard]] std::uint64_t usualBytes() const {
        const Size* most = nullptr;
        for (const auto& [exponent, size] : bySize) {
            if (size.transfers != 0 && (most == nullptr || size.bytes > most->bytes)) {
                most = &size;
            }
        }
        return most != nullptr ? most->bytes / most->transfers : 0;
    }

    bool operator==(const LinkTotals&) const = default;
};

/// What a sequence of events amounts to. Keys are the numbers the events carry.
struct Totals {
    std::uint64_t events{0};
    std::map<std::uint32_t, ExecutorTotals> executors;
    /// Bytes held in each memory domain: taken less given back. Negative over a part of a stream
    /// that gives back what was taken before it.
    std::map<std::uint32_t, std::int64_t> held;
    /// The most that was held at once.
    std::map<std::uint32_t, std::int64_t> mostHeld;
    std::map<std::uint32_t, PartTotals> parts;
    std::map<LinkEnds, LinkTotals> links; ///< What went from one memory to another.

    void add(const Event& event) {
        ++events;
        if (const auto link = linkOf(event)) {
            links[*link].add(event.bytes);
        }
        switch (event.kind) {
        case EventKind::Placed: executors[event.executor].bytesPlaced += event.bytes; break;
        case EventKind::Fetched: executors[event.executor].bytesFetched += event.bytes; break;
        case EventKind::Kernel: {
            ExecutorTotals& did = executors[event.executor];
            ++did.kernels;
            did.computing += event.took;
            did.longest = std::max(did.longest, event.took);
            break;
        }
        case EventKind::Drawn: ++executors[event.executor].drawn; break;
        case EventKind::Batch: {
            ExecutorTotals& did = executors[event.executor];
            ++did.batches;
            did.computing += event.took;
            did.longest = std::max(did.longest, event.took);
            break;
        }
        case EventKind::Read: executors[event.executor].bytesRead += event.bytes; break;
        case EventKind::HandedOver: ++executors[event.executor].imagesHandedOver; break;
        case EventKind::Reserved: {
            std::int64_t& now = held[event.domain];
            now += static_cast<std::int64_t>(event.bytes);
            std::int64_t& most = mostHeld[event.domain];
            most = std::max(most, now);
            break;
        }
        case EventKind::Released: held[event.domain] -= static_cast<std::int64_t>(event.bytes); break;
        case EventKind::Part: {
            PartTotals& part = parts[event.what];
            ++part.times;
            part.total += event.took;
            part.longest = std::max(part.longest, event.took);
            break;
        }
        }
    }

    bool operator==(const Totals&) const = default;
};

/// What the events amount to, in their order.
[[nodiscard]] Totals replay(std::span<const Event> events) {
    Totals totals;
    for (const Event& event : events) {
        totals.add(event);
    }
    return totals;
}

/// What happened between two totals of the same stream, `earlier` taken before `later`: counts and
/// times are the differences, what is held is the change, and the most held, the longest time and the
/// largest transfer are `later`'s, since a peak cannot be taken apart.
[[nodiscard]] Totals since(const Totals& later, const Totals& earlier) {
    Totals result = later;
    result.events -= earlier.events;
    for (const auto& [executor, before] : earlier.executors) {
        ExecutorTotals& now = result.executors[executor];
        now.bytesPlaced -= before.bytesPlaced;
        now.bytesFetched -= before.bytesFetched;
        now.kernels -= before.kernels;
        now.drawn -= before.drawn;
        now.batches -= before.batches;
        now.imagesHandedOver -= before.imagesHandedOver;
        now.bytesRead -= before.bytesRead;
        now.computing -= before.computing;
    }
    for (const auto& [domain, before] : earlier.held) {
        result.held[domain] -= before;
    }
    for (const auto& [part, before] : earlier.parts) {
        PartTotals& now = result.parts[part];
        now.times -= before.times;
        now.total -= before.total;
    }
    for (const auto& [link, before] : earlier.links) {
        LinkTotals& now = result.links[link];
        now.transfers -= before.transfers;
        now.bytes -= before.bytes;
        for (const auto& [exponent, size] : before.bySize) {
            LinkTotals::Size& left = now.bySize[exponent];
            left.transfers -= size.transfers;
            left.bytes -= size.bytes;
            if (left.transfers == 0) {
                now.bySize.erase(exponent);
            }
        }
    }
    return result;
}

/// Where the engine publishes and where a view reads. Every function can be called from any
/// thread. The stream keeps the latest events, as many as it was told, and the totals of all of
/// them: a reader that comes late, or too rarely, loses events and no count.
class EventStream {
public:
    explicit EventStream(std::size_t kept = 65536) : kept_{std::max<std::size_t>(kept, 1)} { names_.emplace_back(); }
    EventStream(const EventStream&) = delete;
    EventStream& operator=(const EventStream&) = delete;

    /// The number of a name: the same text has the same number for as long as the stream lives.
    /// The empty name is 0.
    [[nodiscard]] std::uint32_t name(std::string_view text) {
        const std::lock_guard lock{mutex_};
        const auto found = std::ranges::find(names_, text);
        if (found != names_.end()) {
            return static_cast<std::uint32_t>(found - names_.begin());
        }
        names_.emplace_back(text);
        return static_cast<std::uint32_t>(names_.size() - 1);
    }

    /// The name of a number, empty for one the stream never gave.
    [[nodiscard]] std::string nameOf(std::uint32_t number) const {
        const std::lock_guard lock{mutex_};
        return number < names_.size() ? names_[number] : std::string{};
    }

    /// Says what a memory domain is, for whoever reads the stream: the name of the card whose memory
    /// it is. A domain nobody described is the host's when it is 0.
    void describeDomain(std::uint32_t domain, std::string_view text) {
        const std::lock_guard lock{mutex_};
        domains_[domain] = std::string{text};
    }

    [[nodiscard]] std::string domainName(std::uint32_t domain) const {
        const std::lock_guard lock{mutex_};
        if (const auto found = domains_.find(domain); found != domains_.end()) {
            return found->second;
        }
        return domain == hostMemory ? std::string{"host memory"} : domain == fileEnd ? std::string{"a file"} : std::format("memory domain {}", domain);
    }

    /// Says how an executor computes, for whoever reads the stream: what of the processor its operations ask for.
    void describeExecutor(std::uint32_t executor, std::string_view text) {
        const std::lock_guard lock{mutex_};
        executors_[executor] = std::string{text};
    }

    /// How an executor computes, or nothing when it was never said.
    [[nodiscard]] std::string executorDescription(std::uint32_t executor) const {
        const std::lock_guard lock{mutex_};
        const auto found = executors_.find(executor);
        return found != executors_.end() ? found->second : std::string{};
    }

    /// Adds an event, with its place in the stream and its time.
    void publish(Event event) {
        const auto now = std::chrono::steady_clock::now();
        const std::lock_guard lock{mutex_};
        event.sequence = published_++;
        event.at = std::chrono::duration_cast<std::chrono::nanoseconds>(now - opened_);
        totals_.add(event);
        if (events_.size() == kept_) {
            events_.pop_front();
        }
        events_.push_back(event);
    }

    /// How many events were published: the sequence the next one will have.
    [[nodiscard]] std::uint64_t published() const {
        const std::lock_guard lock{mutex_};
        return published_;
    }

    /// The totals of every event published since the stream was opened.
    [[nodiscard]] Totals totals() const {
        const std::lock_guard lock{mutex_};
        return totals_;
    }

    /// The events from `sequence` on that the stream still keeps, oldest first. When the first one
    /// has a later sequence than asked, the events between were dropped.
    [[nodiscard]] std::vector<Event> from(std::uint64_t sequence) const {
        const std::lock_guard lock{mutex_};
        std::vector<Event> result;
        if (events_.empty() || sequence >= published_) {
            return result;
        }
        const std::uint64_t oldest = events_.front().sequence;
        const std::size_t skip = sequence > oldest ? static_cast<std::size_t>(sequence - oldest) : 0;
        result.assign(events_.begin() + static_cast<std::ptrdiff_t>(skip), events_.end());
        return result;
    }

private:
    mutable std::mutex mutex_;
    std::chrono::steady_clock::time_point opened_{std::chrono::steady_clock::now()};
    std::size_t kept_;
    std::deque<Event> events_;
    std::vector<std::string> names_;
    std::map<std::uint32_t, std::string> domains_;
    std::map<std::uint32_t, std::string> executors_;
    std::uint64_t published_{0};
    Totals totals_;
};

} // namespace worldbolt
