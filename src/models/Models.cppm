// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.models
// Role: what predicts. `WorldModel` is the interface; this file holds the two reference
//       predictors every learned model has to beat before its figures mean anything:
//       persistence (the next frame is the last one) and linear extrapolation.

export module worldbolt.models;

import std;
import worldbolt.core;

export namespace worldbolt {

/// A model observes the frames of a stream in order and predicts the frames to come.
///
/// The interface is in image space on purpose: it is what a prediction can be compared with. A
/// model that predicts in a latent space (ADR-006) decodes before it answers.
class WorldModel {
public:
    WorldModel() = default;
    WorldModel(const WorldModel&) = delete;
    WorldModel& operator=(const WorldModel&) = delete;
    virtual ~WorldModel() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

    /// Gives the model the next frame of the stream.
    [[nodiscard]] virtual Result<void> observe(const Frame& frame) = 0;

    /// The frame expected `horizon` steps after the last observed one (horizon >= 1). Its sequence
    /// number and time are those the predicted frame should have. NotReady until the model has
    /// observed enough frames.
    [[nodiscard]] virtual Result<Frame> predict(std::uint32_t horizon) const = 0;

    /// Forgets every observation.
    virtual void reset() noexcept = 0;
};

/// Predicts that nothing changes. Needs one observation.
class PersistenceModel final : public WorldModel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "persistence"; }

    [[nodiscard]] Result<void> observe(const Frame& frame) override {
        if (last_ && last_->geometry() != frame.geometry()) {
            return fail(ErrorCode::ShapeMismatch, "the geometry changed during the stream");
        }
        previousTime_ = last_ ? std::optional{last_->time()} : std::nullopt;
        last_ = frame;
        return {};
    }

    [[nodiscard]] Result<Frame> predict(std::uint32_t horizon) const override {
        if (horizon == 0) {
            return fail(ErrorCode::InvalidArgument, "the horizon of a prediction is at least 1");
        }
        if (!last_) {
            return fail(ErrorCode::NotReady, "persistence needs one observed frame");
        }
        Frame prediction = *last_;
        prediction.setSequence(last_->sequence() + horizon);
        if (previousTime_) {
            prediction.setTime(last_->time() + (last_->time() - *previousTime_) * horizon);
        }
        return prediction;
    }

    void reset() noexcept override {
        last_.reset();
        previousTime_.reset();
    }

private:
    std::optional<Frame> last_;
    std::optional<Timestamp> previousTime_;
};

/// Predicts that every pixel keeps changing at the rate of the last two frames, and clamps the
/// result to [0, 1]. Needs two observations.
class LinearExtrapolationModel final : public WorldModel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "linear extrapolation"; }

    [[nodiscard]] Result<void> observe(const Frame& frame) override {
        if (last_ && last_->geometry() != frame.geometry()) {
            return fail(ErrorCode::ShapeMismatch, "the geometry changed during the stream");
        }
        previous_ = std::move(last_);
        last_ = frame;
        return {};
    }

    [[nodiscard]] Result<Frame> predict(std::uint32_t horizon) const override {
        if (horizon == 0) {
            return fail(ErrorCode::InvalidArgument, "the horizon of a prediction is at least 1");
        }
        if (!last_ || !previous_) {
            return fail(ErrorCode::NotReady, "linear extrapolation needs two observed frames");
        }
        Frame prediction = *last_;
        prediction.setSequence(last_->sequence() + horizon);
        prediction.setTime(last_->time() + (last_->time() - previous_->time()) * horizon);
        const auto out = prediction.pixels();
        const auto before = previous_->pixels();
        const auto steps = static_cast<float>(horizon);
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = std::clamp(out[i] + (out[i] - before[i]) * steps, 0.0F, 1.0F);
        }
        return prediction;
    }

    void reset() noexcept override {
        last_.reset();
        previous_.reset();
    }

private:
    std::optional<Frame> last_;
    std::optional<Frame> previous_;
};

} // namespace worldbolt
