// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.sinks
// Role: where the steps of a session go. `Sink` is the interface; this file holds the recording
//       sink and the sink that measures how far predictions were from what was observed. The
//       interface of the workshop and the simulated robot will be sinks too (ADR-005, ADR-007).

export module worldbolt.sinks;

import std;
import worldbolt.core;
import worldbolt.recording;

export namespace worldbolt {

/// How late a step is on what goes on by itself: how old its frame was, counted from when it was taken.
struct Lateness {
    Taken taken;
    std::chrono::nanoseconds received{0}; ///< When the source gave it to the session.
    std::optional<std::chrono::nanoseconds> predicted{}; ///< When the prediction it is scored against was ready. Nothing without one.
};

/// One step of a session: the frame that was observed and, when the model was ready, the frame it
/// had predicted for this step before seeing it. Both references are valid during `consume` only.
struct Step {
    const Frame& observed;
    const Frame* predicted{nullptr};
    /// How long the model took to give `predicted`. Zero when there is no prediction.
    std::chrono::nanoseconds predictionTime{0};
    /// What was done to the scene since the frame before, when the session is told: the action
    /// that led to `observed` (ADR-007). Null in a session without actions.
    const Action* action{nullptr};
    /// Nothing for a source whose frames wait to be asked for.
    std::optional<Lateness> late{};
};

class Sink {
public:
    Sink() = default;
    Sink(const Sink&) = delete;
    Sink& operator=(const Sink&) = delete;
    virtual ~Sink() = default;

    [[nodiscard]] virtual Result<void> consume(const Step& step) = 0;

    /// Called once, after the last step.
    [[nodiscard]] virtual Result<void> finish() { return {}; }
};

/// Writes the observed frames to a recording that a ReplaySource can read back.
class RecordingSink final : public Sink {
public:
    /// With `withActions`, the recording keeps the action of each step. A step without an action
    /// for a recording that keeps them, and a step with one for a recording that does not, are
    /// errors: a recording neither invents an action nor loses one without a word. With
    /// `onlyIfNew`, a file that exists is refused and left as it is.
    [[nodiscard]] static Result<std::unique_ptr<RecordingSink>> create(const std::filesystem::path& path,
                                                                       const StreamDescription& description, bool withActions = false, bool onlyIfNew = false) {
        auto writer = RecordingWriter::create(path, description, withActions, onlyIfNew);
        if (!writer) {
            return std::unexpected(writer.error());
        }
        return std::unique_ptr<RecordingSink>{new RecordingSink{std::move(*writer)}};
    }

    [[nodiscard]] Result<void> consume(const Step& step) override {
        const auto written = writer_.write(step.observed, step.action);
        if (written) {
            last_ = Written{.sequence = step.observed.sequence(), .action = step.action != nullptr ? std::optional{*step.action} : std::nullopt};
        }
        return written;
    }
    [[nodiscard]] Result<void> finish() override { return writer_.close(); }
    [[nodiscard]] std::uint64_t frameCount() const noexcept { return writer_.frameCount(); }
    [[nodiscard]] std::uint64_t byteCount() const noexcept { return writer_.byteCount(); }
    [[nodiscard]] std::uint64_t bytesOfTheLastFrame() const noexcept { return writer_.bytesOfTheLastFrame(); }
    [[nodiscard]] bool carriesActions() const noexcept { return writer_.carriesActions(); }

    /// A frame that was written: the number it carries, and the action written with it.
    struct Written {
        std::uint64_t sequence{0};
        std::optional<Action> action{};
    };
    /// The last one, or nothing before the first.
    [[nodiscard]] const std::optional<Written>& last() const noexcept { return last_; }

private:
    explicit RecordingSink(RecordingWriter writer) : writer_{std::move(writer)} {}

    RecordingWriter writer_;
    std::optional<Written> last_;
};

/// What a MetricsSink has measured so far.
struct PredictionStatistics {
    std::uint64_t frames{0};       ///< Steps consumed.
    std::uint64_t scoredFrames{0}; ///< Steps that came with a prediction.
    double meanSquaredError{0.0};  ///< Mean over the scored steps; 0 when there is none.
    double worstSquaredError{0.0}; ///< Largest mean squared error of one step.
    double lastSquaredError{0.0};  ///< Mean squared error of the last scored step.
    double meanPredictionSeconds{0.0};  ///< Mean time the model took to predict, over the scored steps.
    double worstPredictionSeconds{0.0}; ///< Longest time the model took to predict one step.

    /// PSNR of the mean error, in decibels. Meaningless (infinite) when no step was scored.
    [[nodiscard]] double peakSignalToNoiseRatio() const noexcept {
        return worldbolt::peakSignalToNoiseRatio(meanSquaredError);
    }
};

/// Compares each prediction with the frame that was observed.
class MetricsSink final : public Sink {
public:
    [[nodiscard]] Result<void> consume(const Step& step) override {
        ++statistics_.frames;
        if (step.predicted == nullptr) {
            return {};
        }
        const auto error = worldbolt::meanSquaredError(step.observed, *step.predicted);
        if (!error) {
            return std::unexpected(error.error());
        }
        sum_ += *error;
        ++statistics_.scoredFrames;
        statistics_.meanSquaredError = sum_ / static_cast<double>(statistics_.scoredFrames);
        statistics_.worstSquaredError = std::max(statistics_.worstSquaredError, *error);
        statistics_.lastSquaredError = *error;
        const double seconds = std::chrono::duration<double>{step.predictionTime}.count();
        timeSum_ += seconds;
        statistics_.meanPredictionSeconds = timeSum_ / static_cast<double>(statistics_.scoredFrames);
        statistics_.worstPredictionSeconds = std::max(statistics_.worstPredictionSeconds, seconds);
        return {};
    }

    [[nodiscard]] const PredictionStatistics& statistics() const noexcept { return statistics_; }

private:
    PredictionStatistics statistics_;
    double sum_{0.0};
    double timeSum_{0.0};
};

/// Ages in seconds, as they are added.
struct Ages {
    std::uint64_t count{0};
    double last{0.0};
    double worst{0.0};
    double sum{0.0};

    void add(std::chrono::nanoseconds age) noexcept {
        last = std::chrono::duration<double>{age}.count();
        worst = count == 0 ? last : std::max(worst, last);
        sum += last;
        ++count;
    }
    [[nodiscard]] double mean() const noexcept { return count == 0 ? 0.0 : sum / static_cast<double>(count); }
};

/// What a LatenessSink has kept so far.
struct LatenessStatistics {
    Ages received;             ///< Of the frames when they reached the session.
    Ages predicted;            ///< Of the frames when the prediction of them was ready.
    std::uint64_t missed{0};   ///< Images that were not taken, since the first frame.
    std::uint64_t untimed{0};  ///< Frames whose device did not say when they were taken: their age is from when they came.
    std::optional<std::chrono::steady_clock::time_point> lastTaken{};

    /// The images the device counted from the first frame given to the last.
    [[nodiscard]] std::uint64_t counted() const noexcept { return received.count + missed; }
};

/// Keeps how old the frames of a source that does not wait are, and how many it missed. Stays empty for the other sources.
class LatenessSink final : public Sink {
public:
    [[nodiscard]] Result<void> consume(const Step& step) override {
        if (!step.late) {
            return {};
        }
        statistics_.received.add(step.late->received);
        if (step.late->predicted) {
            statistics_.predicted.add(*step.late->predicted);
        }
        statistics_.missed = step.late->taken.missed;
        statistics_.untimed += step.late->taken.byTheDevice ? 0U : 1U;
        statistics_.lastTaken = step.late->taken.at;
        return {};
    }

    [[nodiscard]] const LatenessStatistics& statistics() const noexcept { return statistics_; }

private:
    LatenessStatistics statistics_;
};

} // namespace worldbolt
