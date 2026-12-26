// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.watched
// Role: a backend that computes in host memory, and a read lane, told of in a stream of events
//       (ADR-017, point 7).
//       It computes nothing itself: each operation is the watched backend's, and when that
//       succeeds it is published as a kernel, with the elements of its result and the time it
//       took. The host memory of what it was given and of what it computed is published too, as
//       it is taken and given back. The backend that is watched does not know it. A backend on an adapter publishes by
//       itself, since only it knows what moves and when a batch is handed over: it is not wrapped.

export module worldbolt.compute.watched;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.lanes;

export namespace worldbolt::compute {

/// Says in a stream what tensors take of a memory domain and give back.
class PublishedMemory final : public MemoryCounter {
public:
    PublishedMemory(std::shared_ptr<EventStream> events, DomainId domain) : events_{std::move(events)}, domain_{domain} {}

    void taken(std::uint64_t bytes) const noexcept override { events_->publish({.kind = EventKind::Reserved, .domain = domain_.value, .bytes = bytes}); }
    void givenBack(std::uint64_t bytes) const noexcept override { events_->publish({.kind = EventKind::Released, .domain = domain_.value, .bytes = bytes}); }

private:
    std::shared_ptr<EventStream> events_;
    DomainId domain_;
};

class WatchedBackend final : public Backend {
public:
    /// `watched` computes in host memory the program reads: what it places and fetches does not
    /// move, and no transfer is published for it. What it holds is: the elements of every tensor
    /// it was given to compute with, the weights of a model among them, and of every result it
    /// computed, from then until the program lets them go, a copy counted as another. An operand
    /// that was never placed is computed on all the same, since it is in host memory, and is not
    /// counted: operands are placed before they are computed on (`Backend::place`).
    WatchedBackend(std::shared_ptr<const Backend> watched, std::shared_ptr<EventStream> events)
        : watched_{std::move(watched)}, events_{std::move(events)}, memory_{std::make_shared<const PublishedMemory>(events_, watched_->domain())},
          executor_{events_->name(std::format("processor ({} backend)", watched_->name()))},
          names_{events_->name("linear"),       events_->name("gelu"),       events_->name("add"),  events_->name("concatenate_columns"),
                 events_->name("mean_of_rows"), events_->name("repeat_row"), events_->name("clamp"), events_->name("normalise_rows"),
                 events_->name("attention"),   events_->name("turn_pairs"), events_->name("biased_attention")} {
        events_->describeExecutor(executor_, watched_->vectorUse());
    }

    [[nodiscard]] std::string_view name() const noexcept override { return watched_->name(); }
    [[nodiscard]] ElementType precision() const noexcept override { return watched_->precision(); }
    [[nodiscard]] DomainId domain() const noexcept override { return watched_->domain(); }
    [[nodiscard]] std::string device() const override { return watched_->device(); }
    [[nodiscard]] std::string vectorUse() const override { return watched_->vectorUse(); }
    [[nodiscard]] bool computesAtOnce() const noexcept override { return watched_->computesAtOnce(); }
    [[nodiscard]] bool timesParts() const noexcept override { return watched_->timesParts(); }
    void startPart(std::string_view name) const override { watched_->startPart(name); }
    void endPart() const override { watched_->endPart(); }
    void dropPart() const override { watched_->dropPart(); }

    [[nodiscard]] Result<Tensor> place(Tensor tensor) const override {
        auto placed = watched_->place(std::move(tensor));
        if (placed) {
            placed->countWith(memory_);
        }
        return placed;
    }
    [[nodiscard]] Result<Tensor> fetch(Tensor tensor) const override { return watched_->fetch(std::move(tensor)); }
    [[nodiscard]] Result<Tensor> fetchTimed(Tensor tensor, FetchTook& took) const override { return watched_->fetchTimed(std::move(tensor), took); }

    [[nodiscard]] Result<Tensor> linear(const Tensor& input, const Tensor& weight, const Tensor& bias) const override {
        return told(0, [&] { return watched_->linear(input, weight, bias); });
    }
    [[nodiscard]] Result<Tensor> gelu(const Tensor& input) const override {
        return told(1, [&] { return watched_->gelu(input); });
    }
    [[nodiscard]] Result<Tensor> add(const Tensor& first, const Tensor& second) const override {
        return told(2, [&] { return watched_->add(first, second); });
    }
    [[nodiscard]] Result<Tensor> concatenateColumns(std::span<const Tensor* const> parts) const override {
        return told(3, [&] { return watched_->concatenateColumns(parts); });
    }
    [[nodiscard]] Result<Tensor> meanOfRows(const Tensor& input) const override {
        return told(4, [&] { return watched_->meanOfRows(input); });
    }
    [[nodiscard]] Result<Tensor> repeatRow(const Tensor& row, std::size_t rows) const override {
        return told(5, [&] { return watched_->repeatRow(row, rows); });
    }
    [[nodiscard]] Result<Tensor> clamp(const Tensor& input, float low, float high) const override {
        return told(6, [&] { return watched_->clamp(input, low, high); });
    }
    [[nodiscard]] Result<Tensor> normaliseRows(const Tensor& input, const Tensor& weight, const Tensor& bias, float epsilon) const override {
        return told(7, [&] { return watched_->normaliseRows(input, weight, bias, epsilon); });
    }
    [[nodiscard]] Result<Tensor> turnPairs(const Tensor& input, const Tensor& cosines, const Tensor& sines) const override {
        return told(9, [&] { return watched_->turnPairs(input, cosines, sines); });
    }
    [[nodiscard]] Result<Tensor> attention(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads) const override {
        return told(8, [&] { return watched_->attention(queries, keys, values, heads); });
    }
    [[nodiscard]] Result<Tensor> biasedAttention(const Tensor& queries, const Tensor& keys, const Tensor& values, const Tensor& bias) const override {
        return told(10, [&] { return watched_->biasedAttention(queries, keys, values, bias); });
    }

    /// The number of this backend's name in the stream.
    [[nodiscard]] std::uint32_t executor() const noexcept { return executor_; }

private:
    /// Computes, and says so when it succeeded: what is refused is not an operation.
    template <typename Operation>
    [[nodiscard]] Result<Tensor> told(std::size_t operation, Operation&& compute) const {
        const auto before = std::chrono::steady_clock::now();
        Result<Tensor> result = std::forward<Operation>(compute)();
        const auto after = std::chrono::steady_clock::now(); // the operation alone: what is said of it takes time too
        if (result) {
            result->countWith(memory_);
            events_->publish({.kind = EventKind::Kernel,
                              .executor = executor_,
                              .what = names_[operation],
                              .domain = watched_->domain().value,
                              .count = result->elementCount(),
                              .took = std::chrono::duration_cast<std::chrono::nanoseconds>(after - before)});
        }
        return result;
    }

    std::shared_ptr<const Backend> watched_;
    std::shared_ptr<EventStream> events_;
    std::shared_ptr<const MemoryCounter> memory_; ///< Counts what this backend was given and what it computed.
    std::uint32_t executor_;
    std::array<std::uint32_t, 11> names_;
};

/// A read lane that is told of: each read that brought bytes is published when its completion is
/// handed out, with the bytes and the time since it was asked. Reads asked together overlap, so that
/// their times do not add up to that of the whole. A read that failed brought nothing, and is not
/// published. It reads nothing itself: what it refuses, gives and waits for is the watched lane's.
class WatchedLane final : public ReadLane {
public:
    WatchedLane(std::unique_ptr<ReadLane> watched, std::shared_ptr<EventStream> events)
        : watched_{std::move(watched)}, events_{std::move(events)}, executor_{events_->name(std::format("reads ({} lane)", watched_->name()))} {}

    [[nodiscard]] std::string_view name() const noexcept override { return watched_->name(); }
    [[nodiscard]] std::uint64_t fileBytes() const noexcept override { return watched_->fileBytes(); }
    [[nodiscard]] std::size_t alignment() const noexcept override { return watched_->alignment(); }
    [[nodiscard]] std::size_t pending() const override { return watched_->pending(); }

    [[nodiscard]] Result<void> submit(const ReadRequest& request) override {
        const auto now = std::chrono::steady_clock::now();
        auto accepted = watched_->submit(request);
        if (accepted) {
            asked_.emplace(request.ticket, now);
        }
        return accepted;
    }

    [[nodiscard]] std::vector<ReadCompletion> wait() override {
        std::vector<ReadCompletion> completions = watched_->wait();
        const auto now = std::chrono::steady_clock::now();
        for (const ReadCompletion& completion : completions) {
            const auto asked = asked_.find(completion.ticket); // the oldest of that ticket
            const auto took = asked != asked_.end() ? now - asked->second : std::chrono::steady_clock::duration{0};
            if (asked != asked_.end()) {
                asked_.erase(asked);
            }
            if (completion.bytes) {
                events_->publish({.kind = EventKind::Read,
                                  .executor = executor_,
                                  .domain = hostDomain.value,
                                  .bytes = *completion.bytes,
                                  .took = std::chrono::duration_cast<std::chrono::nanoseconds>(took)});
            }
        }
        return completions;
    }

    /// The number of this lane's name in the stream.
    [[nodiscard]] std::uint32_t executor() const noexcept { return executor_; }

private:
    std::unique_ptr<ReadLane> watched_;
    std::shared_ptr<EventStream> events_;
    std::uint32_t executor_;
    std::multimap<std::uint64_t, std::chrono::steady_clock::time_point> asked_; ///< When each read that is pending was asked, by its ticket.
};

} // namespace worldbolt::compute
