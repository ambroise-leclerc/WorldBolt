// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.session
// Role: one experiment. A session takes frames from a source, asks the model what it expected
//       before showing it each frame, and hands both to the sinks.

export module worldbolt.session;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.sinks;

export namespace worldbolt {

/// The source, the model and the sinks must outlive the session, which does not own them.
class Session {
public:
    Session(Source& source, WorldModel& model) noexcept : source_{&source}, model_{&model} {}

    void attach(Sink& sink) { sinks_.push_back(&sink); }

    /// From the next step on `sink` is told nothing more, and the session does not finish it: that
    /// is left to whoever takes it. Called between two steps. A sink that is not attached is no error.
    void detach(const Sink& sink) { std::erase(sinks_, &sink); }

    /// From now on the model is told, before each prediction, what was done to the scene since
    /// the frame before (ADR-007). `actions` must outlive the session.
    void setActions(ActionSource& actions) noexcept { actions_ = &actions; }

    /// Runs one step. Returns false, after calling `finish` on every sink, when the source has no
    /// more frame; a step asked after that returns false again and does nothing.
    ///
    /// Within a step the order is fixed: the model is told the action that led to the frame, when
    /// the session has actions; it predicts; then the sinks receive the observed frame with that
    /// prediction, and with the action when there is one; then the model observes the frame. A
    /// model therefore never sees a frame before it is scored on it. An action says what was done,
    /// not what was seen.
    [[nodiscard]] Result<bool> step() {
        if (finished_) {
            return false;
        }
        const auto beforeSource = std::chrono::steady_clock::now();
        auto observed = source_->next();
        const auto arrived = std::chrono::steady_clock::now();
        told(Part::Source, beforeSource);
        if (!observed) {
            if (observed.error().code != ErrorCode::EndOfStream) {
                return std::unexpected(observed.error());
            }
            finished_ = true;
            for (Sink* sink : sinks_) {
                if (auto finishedSink = sink->finish(); !finishedSink) {
                    return std::unexpected(finishedSink.error());
                }
            }
            return false;
        }
        std::optional<Action> action;
        if (actions_ != nullptr) {
            action = actions_->actionBefore(steps_);
            model_->act(*action);
        }
        const auto before = std::chrono::steady_clock::now();
        auto predicted = model_->predict(1);
        const auto ready = std::chrono::steady_clock::now();
        const auto took = ready - before;
        if (!predicted && predicted.error().code != ErrorCode::NotReady) {
            return std::unexpected(predicted.error());
        }
        if (predicted) {
            told(Part::Predict, before);
        }
        std::optional<Lateness> late;
        if (const auto taken = source_->taken(); taken) {
            late = Lateness{.taken = *taken, .received = arrived - taken->at};
            if (predicted) {
                late->predicted = ready - taken->at;
            }
        }
        const Step current{.observed = *observed,
                           .predicted = predicted ? &*predicted : nullptr,
                           .predictionTime = predicted ? std::chrono::duration_cast<std::chrono::nanoseconds>(took)
                                                       : std::chrono::nanoseconds{0},
                           .action = action ? &*action : nullptr,
                           .late = late};
        const auto beforeSinks = std::chrono::steady_clock::now();
        for (Sink* sink : sinks_) {
            if (auto consumed = sink->consume(current); !consumed) {
                return std::unexpected(consumed.error());
            }
        }
        told(Part::Sinks, beforeSinks);
        const auto beforeObserve = std::chrono::steady_clock::now();
        if (auto seen = model_->observe(*observed); !seen) {
            return std::unexpected(seen.error());
        }
        told(Part::Observe, beforeObserve);
        ++steps_;
        return true;
    }

    /// Runs steps until the source ends or `maxSteps` were run (0: no limit). Returns the number
    /// of steps run by this call. A session stopped by `maxSteps` is not finished: call `finish`.
    [[nodiscard]] Result<std::uint64_t> run(std::uint64_t maxSteps = 0) {
        std::uint64_t done = 0;
        while (maxSteps == 0 || done < maxSteps) {
            const auto more = step();
            if (!more) {
                return std::unexpected(more.error());
            }
            if (!*more) {
                break;
            }
            ++done;
        }
        return done;
    }

    /// Ends the session before the source does: calls `finish` on every sink, once.
    [[nodiscard]] Result<void> finish() {
        if (finished_) {
            return {};
        }
        finished_ = true;
        for (Sink* sink : sinks_) {
            if (auto finishedSink = sink->finish(); !finishedSink) {
                return std::unexpected(finishedSink.error());
            }
        }
        return {};
    }

    /// From now on the session says, in `events`, what each part of a step took: the source giving
    /// its frame ("source"), the model predicting ("predict", when it had a prediction to give),
    /// the sinks ("sinks") and the model observing ("observe"). The order of a step is unchanged.
    void publishTo(std::shared_ptr<EventStream> events) {
        events_ = std::move(events);
        if (events_) {
            parts_ = {events_->name("source"), events_->name("predict"), events_->name("sinks"), events_->name("observe")};
        }
    }

    [[nodiscard]] std::uint64_t steps() const noexcept { return steps_; }
    [[nodiscard]] bool finished() const noexcept { return finished_; }

private:
    enum class Part : std::uint8_t { Source, Predict, Sinks, Observe };

    void told(Part part, std::chrono::steady_clock::time_point since) const {
        if (events_) {
            events_->publish({.kind = EventKind::Part,
                              .what = parts_[static_cast<std::size_t>(part)],
                              .took = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - since)});
        }
    }

    std::shared_ptr<EventStream> events_;
    std::array<std::uint32_t, 4> parts_{};
    Source* source_;
    WorldModel* model_;
    std::vector<Sink*> sinks_;
    ActionSource* actions_{nullptr};
    std::uint64_t steps_{0};
    bool finished_{false};
};

} // namespace worldbolt
