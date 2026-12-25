// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.watched
// Role: a backend that computes in host memory, told of in a stream of events (ADR-017, point 7).
//       It computes nothing itself: each operation is the watched backend's, and when that
//       succeeds it is published as a kernel, with the elements of its result and the time it
//       took. The backend that is watched does not know it. A backend on an adapter publishes by
//       itself, since only it knows what moves and when a batch is handed over: it is not wrapped.

export module worldbolt.compute.watched;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;

export namespace worldbolt::compute {

class WatchedBackend final : public Backend {
public:
    /// `watched` computes in host memory the program reads: what it places and fetches does not
    /// move, and nothing is published for it.
    WatchedBackend(std::shared_ptr<const Backend> watched, std::shared_ptr<EventStream> events)
        : watched_{std::move(watched)}, events_{std::move(events)},
          executor_{events_->name(std::format("processor ({} backend)", watched_->name()))},
          names_{events_->name("linear"),       events_->name("gelu"),       events_->name("add"),  events_->name("concatenate_columns"),
                 events_->name("mean_of_rows"), events_->name("repeat_row"), events_->name("clamp"), events_->name("normalise_rows"),
                 events_->name("attention")} {}

    [[nodiscard]] std::string_view name() const noexcept override { return watched_->name(); }
    [[nodiscard]] ElementType precision() const noexcept override { return watched_->precision(); }
    [[nodiscard]] DomainId domain() const noexcept override { return watched_->domain(); }
    [[nodiscard]] std::string device() const override { return watched_->device(); }
    [[nodiscard]] bool computesAtOnce() const noexcept override { return watched_->computesAtOnce(); }

    [[nodiscard]] Result<Tensor> place(Tensor tensor) const override { return watched_->place(std::move(tensor)); }
    [[nodiscard]] Result<Tensor> fetch(Tensor tensor) const override { return watched_->fetch(std::move(tensor)); }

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
    [[nodiscard]] Result<Tensor> attention(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads) const override {
        return told(8, [&] { return watched_->attention(queries, keys, values, heads); });
    }

    /// The number of this backend's name in the stream.
    [[nodiscard]] std::uint32_t executor() const noexcept { return executor_; }

private:
    /// Computes, and says so when it succeeded: what is refused is not an operation.
    template <typename Operation>
    [[nodiscard]] Result<Tensor> told(std::size_t operation, Operation&& compute) const {
        const auto before = std::chrono::steady_clock::now();
        Result<Tensor> result = std::forward<Operation>(compute)();
        if (result) {
            events_->publish({.kind = EventKind::Kernel,
                              .executor = executor_,
                              .what = names_[operation],
                              .domain = watched_->domain().value,
                              .count = result->elementCount(),
                              .took = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - before)});
        }
        return result;
    }

    std::shared_ptr<const Backend> watched_;
    std::shared_ptr<EventStream> events_;
    std::uint32_t executor_;
    std::array<std::uint32_t, 9> names_;
};

} // namespace worldbolt::compute
