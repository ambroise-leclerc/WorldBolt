// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.models
// Role: what predicts. `WorldModel` is the interface; this file holds the two reference
//       predictors every learned model has to beat before its figures mean anything:
//       persistence (the next frame is the last one) and linear extrapolation. It also holds
//       where the actions of a session come from (an action, what a model may be told of what is
//       done to the scene, is in the core: ADR-007), and the simplest model that uses one:
//       persistence that knows how far the probe moved.

export module worldbolt.models;

import std;
import worldbolt.core;

export namespace worldbolt {

/// Where the actions of a session come from: a script, or a simulated robot.
class ActionSource {
public:
    ActionSource() = default;
    ActionSource(const ActionSource&) = delete;
    ActionSource& operator=(const ActionSource&) = delete;
    virtual ~ActionSource() = default;

    /// What was done between frame `frame - 1` and frame `frame` of the stream. Nothing before the
    /// first frame.
    [[nodiscard]] virtual Action actionBefore(std::uint64_t frame) = 0;
};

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

    /// Tells the model what was done to the scene since the last frame it observed, before it is
    /// asked to predict the next one. A model that does not use actions ignores it, which is what
    /// this does. The action is forgotten once the next frame is observed.
    virtual void act(const Action& action) { static_cast<void>(action); }
    /// Whether what it is told of the scene is in what it predicts: a frame as seen from where the probe will be. A model
    /// that uses no action predicts a frame as seen from where the probe was.
    [[nodiscard]] virtual bool usesActions() const noexcept { return false; }

    /// The frame expected `horizon` steps after the last observed one (horizon >= 1). Its sequence
    /// number and time are those the predicted frame should have. NotReady until the model has
    /// observed enough frames.
    [[nodiscard]] virtual Result<Frame> predict(std::uint32_t horizon) const = 0;

    /// The same frame for a probe that does what the model was told up to the next frame, then
    /// stays where that left it: what is left to change is the scene. A model that uses no action
    /// has only one answer, which is what this gives.
    [[nodiscard]] virtual Result<Frame> predictHeld(std::uint32_t horizon) const { return predict(horizon); }

    /// Forgets every observation.
    virtual void reset() noexcept = 0;
};

/// A frame as a probe moved `columns` columns to the right would see the same scene: what is at
/// column x was at column x + columns. Between two columns the frame is joined by straight lines;
/// a column that comes into view from outside the frame is given the value of the column at its
/// edge. A displacement of zero, or one that is not a number, leaves the frame as it is.
[[nodiscard]] Frame shiftedAcross(const Frame& frame, double columns) {
    Frame moved = frame;
    if (columns == 0.0 || !std::isfinite(columns)) {
        return moved;
    }
    const std::uint32_t width = frame.geometry().width;
    const std::uint32_t height = frame.geometry().height;
    for (std::uint32_t x = 0; x < width; ++x) {
        const double from = std::clamp(static_cast<double>(x) + columns, 0.0, static_cast<double>(width - 1));
        const auto left = static_cast<std::uint32_t>(std::floor(from));
        const std::uint32_t right = std::min(left + 1, width - 1);
        const auto weight = static_cast<float>(from - std::floor(from));
        for (std::uint32_t y = 0; y < height; ++y) {
            moved.at(x, y) = (1.0F - weight) * frame.at(left, y) + weight * frame.at(right, y);
        }
    }
    return moved;
}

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

/// Predicts that nothing changes in the scene, and that the image moves as the probe did: the last
/// frame, displaced across by the action it was told. It is persistence for a probe that knows its
/// own motion, and the simplest model conditioned on an action (ADR-007). Needs one observation.
///
/// A probe moved to the right sees the scene further to the left: the frame is displaced as
/// `shiftedAcross` says. Without an action it is persistence.
class ProbeShiftModel final : public WorldModel {
public:
    /// `metresPerColumn` is what one column of the image covers across: what turns a displacement
    /// of the probe into a displacement of the image. Fails with InvalidArgument when it is not a
    /// positive number.
    [[nodiscard]] static Result<std::unique_ptr<ProbeShiftModel>> create(double metresPerColumn) {
        if (!(metresPerColumn > 0.0) || !std::isfinite(metresPerColumn)) {
            return fail(ErrorCode::InvalidArgument, "the width of a column must be a positive number of metres");
        }
        return std::unique_ptr<ProbeShiftModel>{new ProbeShiftModel{metresPerColumn}};
    }

    [[nodiscard]] std::string_view name() const noexcept override { return "shifted persistence"; }

    [[nodiscard]] Result<void> observe(const Frame& frame) override {
        if (last_ && last_->geometry() != frame.geometry()) {
            return fail(ErrorCode::ShapeMismatch, "the geometry changed during the stream");
        }
        previousTime_ = last_ ? std::optional{last_->time()} : std::nullopt;
        last_ = frame;
        action_ = {};
        return {};
    }

    void act(const Action& action) override { action_ = action; }
    [[nodiscard]] bool usesActions() const noexcept override { return true; }

    /// Beyond one step, the probe is taken to keep moving as it did.
    [[nodiscard]] Result<Frame> predict(std::uint32_t horizon) const override { return afterMoving(horizon, horizon); }
    /// The probe moves once: every frame ahead is the next one.
    [[nodiscard]] Result<Frame> predictHeld(std::uint32_t horizon) const override { return afterMoving(horizon, 1); }

    void reset() noexcept override {
        last_.reset();
        previousTime_.reset();
        action_ = {};
    }

private:
    explicit ProbeShiftModel(double metresPerColumn) : metresPerColumn_{metresPerColumn} {}

    [[nodiscard]] Result<Frame> afterMoving(std::uint32_t horizon, std::uint32_t times) const {
        if (horizon == 0) {
            return fail(ErrorCode::InvalidArgument, "the horizon of a prediction is at least 1");
        }
        if (!last_) {
            return fail(ErrorCode::NotReady, "shifted persistence needs one observed frame");
        }
        // What is at column x after the probe moved was at column x + columns before.
        Frame prediction = shiftedAcross(*last_, action_.probeLateralMetres / metresPerColumn_ * static_cast<double>(times));
        prediction.setSequence(last_->sequence() + horizon);
        if (previousTime_) {
            prediction.setTime(last_->time() + (last_->time() - *previousTime_) * horizon);
        }
        return prediction;
    }

    double metresPerColumn_;
    std::optional<Frame> last_;
    std::optional<Timestamp> previousTime_;
    Action action_{};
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
