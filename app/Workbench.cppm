// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.workbench
// Role: what the interface drives. A workbench owns one source, one model and their session, runs
//       it step by step and gives each step as 8-bit images and figures. It knows nothing of the
//       interface, so the tests drive it the way the page does.

export module worldbolt.app.workbench;

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.models.filter;
import worldbolt.models.learned;
import worldbolt.compute.backend;
import worldbolt.compute.plan;
import worldbolt.compute.safetensors;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.app.options;
import worldbolt.app.engine;

namespace worldbolt::app {

[[nodiscard]] std::uint8_t toByte(float intensity) noexcept {
    return static_cast<std::uint8_t>(std::lround(std::clamp(intensity, 0.0F, 1.0F) * 255.0F));
}

} // namespace worldbolt::app

export namespace worldbolt::app {

/// The absolute error is multiplied by this before it is shown: at its true scale the error image
/// of a good prediction is black.
constexpr float errorDisplayGain = 4.0F;

/// One step, ready to be shown. The images are row-major, one byte per pixel, 0 black to 255 white.
struct StepView {
    bool more{false};          ///< False when the source has ended: nothing else is set.
    std::uint64_t sequence{0};
    bool hasPrediction{false}; ///< False while the model is not ready: `predicted` and `error` are empty.
    double stepError{0.0};     ///< Mean squared error of this step.
    double meanError{0.0};     ///< Mean squared error since the last restart.
    std::uint64_t scored{0};   ///< Steps with a prediction since the last restart.
    double meanPredictionSeconds{0.0}; ///< Mean time the model took to predict a step since the last restart.
    std::vector<std::uint8_t> observed;
    std::vector<std::uint8_t> predicted;
    std::vector<std::uint8_t> error; ///< |observed - predicted| times errorDisplayGain.
};

class Workbench {
public:
    [[nodiscard]] static Result<std::unique_ptr<Workbench>> create(const Options& options) {
        std::unique_ptr<Workbench> workbench{new Workbench{options}};
        if (auto started = workbench->restart(options.model); !started) {
            return std::unexpected(started.error());
        }
        if (auto checked = workbench->checkLearned(); !checked) {
            return std::unexpected(checked.error());
        }
        return workbench;
    }

    /// Starts the stream again from its first frame with a new model of the given kind.
    [[nodiscard]] Result<void> restart(ModelKind kind) {
        Result<std::unique_ptr<Source>> source = makeSource(options_);
        if (!source) {
            return std::unexpected(source.error());
        }
        std::unique_ptr<WorldModel> model;
        if (kind == ModelKind::Learned) {
            if (options_.weights.empty()) {
                return fail(ErrorCode::InvalidArgument, "no weights were given for a learned model (start with --weights FILE)");
            }
            // The plan is made once, for the geometry of the stream; a restart reuses its backend.
            if (auto prepared = prepare((*source)->description().geometry); !prepared) {
                return std::unexpected(prepared.error());
            }
            if (spare_ != nullptr) {
                model = std::move(spare_);
            } else {
                auto learned = PatchPredictor::create(*weights_, backend_);
                if (!learned) {
                    return std::unexpected(learned.error());
                }
                model = std::move(*learned);
            }
        } else if (kind == ModelKind::Linear) {
            model = std::make_unique<LinearExtrapolationModel>();
        } else if (kind == ModelKind::Filter) {
            model = std::make_unique<FittedFilterModel>();
        } else if (kind == ModelKind::Recent) {
            model = std::make_unique<RecentFilterModel>();
        } else if (kind == ModelKind::Shift) {
            return fail(ErrorCode::Unsupported, "shifted persistence is not available in the page yet: use the command line");
        } else {
            model = std::make_unique<PersistenceModel>();
        }
        session_.reset();
        source_ = std::move(*source);
        model_ = std::move(model);
        kind_ = kind;
        metrics_ = std::make_unique<MetricsSink>();
        capture_ = std::make_unique<CaptureSink>();
        session_ = std::make_unique<Session>(*source_, *model_);
        session_->attach(*metrics_);
        session_->attach(*capture_);
        return {};
    }

    /// Runs one step of the session.
    [[nodiscard]] Result<StepView> advance() {
        const auto more = session_->step();
        if (!more) {
            return std::unexpected(more.error());
        }
        if (!*more) {
            return StepView{};
        }
        const PredictionStatistics& statistics = metrics_->statistics();
        StepView view = std::move(capture_->view);
        capture_->view = {};
        view.more = true;
        view.stepError = view.hasPrediction ? statistics.lastSquaredError : 0.0;
        view.meanError = statistics.meanSquaredError;
        view.scored = statistics.scoredFrames;
        view.meanPredictionSeconds = statistics.meanPredictionSeconds;
        return view;
    }

    [[nodiscard]] const StreamDescription& stream() const noexcept { return source_->description(); }
    [[nodiscard]] ModelKind modelKind() const noexcept { return kind_; }
    [[nodiscard]] std::string_view modelName() const noexcept { return model_->name(); }

    /// How the learned model is to be named to the user, with what identifies its weights. Empty
    /// when no weights were given, or before they were first loaded: see `checkLearned`.
    [[nodiscard]] const std::string& learnedLabel() const noexcept { return learnedLabel_; }

    /// Prepares the learned model of the weights given on the command line once, to know whether
    /// it can be offered and under which label. Does nothing when no weights were given.
    [[nodiscard]] Result<void> checkLearned() {
        if (options_.weights.empty()) {
            return {};
        }
        return prepare(source_->description().geometry);
    }

    /// The plan the learned model is computed with. Absent until it was prepared.
    [[nodiscard]] const std::optional<compute::ExecutionPlan>& plan() const noexcept { return plan_; }
    /// How that plan was chosen.
    [[nodiscard]] const std::string& planChoice() const noexcept { return choice_; }

private:
    /// Keeps the last step as 8-bit images.
    class CaptureSink final : public Sink {
    public:
        [[nodiscard]] Result<void> consume(const Step& step) override {
            view = {};
            view.sequence = step.observed.sequence();
            const auto observed = step.observed.pixels();
            view.observed.resize(observed.size());
            std::ranges::transform(observed, view.observed.begin(), toByte);
            if (step.predicted != nullptr) {
                const auto predicted = step.predicted->pixels();
                if (predicted.size() != observed.size()) {
                    return fail(ErrorCode::ShapeMismatch, "the prediction does not have the geometry of the frame");
                }
                view.hasPrediction = true;
                view.predicted.resize(predicted.size());
                view.error.resize(predicted.size());
                for (std::size_t i = 0; i < predicted.size(); ++i) {
                    view.predicted[i] = toByte(predicted[i]);
                    view.error[i] = toByte(std::abs(observed[i] - predicted[i]) * errorDisplayGain);
                }
            }
            return {};
        }

        StepView view;
    };

    explicit Workbench(const Options& options) : options_{options} {}

    /// Makes the plan of the learned model once. The model made on the way is kept for the first
    /// restart that asks for it.
    [[nodiscard]] Result<void> prepare(FrameGeometry geometry) {
        if (backend_ != nullptr) {
            return {};
        }
        auto prepared = prepareLearnedModel(options_, geometry);
        if (!prepared) {
            return std::unexpected(prepared.error());
        }
        learnedLabel_ = std::format("Patch predictor (weights {}, {} backend, float32, plan {})",
                                    prepared->model->weightsDigest().substr(0, 12), prepared->backend->name(),
                                    compute::identityOf(prepared->plan));
        const auto& terms = prepared->model->terms();
        learnedLabel_ += terms ? std::format("; licence {}, limits: {}", terms->licence, describeLimits(*terms)) : std::string{"; licence not stated by the file"};
        backend_ = std::move(prepared->backend);
        weights_ = std::move(prepared->weights);
        spare_ = std::move(prepared->model);
        plan_ = std::move(prepared->plan);
        choice_ = std::move(prepared->choice);
        return {};
    }

    Options options_;
    std::string learnedLabel_;
    std::shared_ptr<const compute::Backend> backend_; ///< Of the learned model, once prepared.
    std::shared_ptr<const compute::WeightsFile> weights_; ///< As they were read: a restart does not read them again.
    std::unique_ptr<PatchPredictor> spare_;           ///< The model the preparation made, until a restart takes it.
    std::optional<compute::ExecutionPlan> plan_;
    std::string choice_;
    ModelKind kind_{ModelKind::Persistence};
    std::unique_ptr<Source> source_;
    std::unique_ptr<WorldModel> model_;
    std::unique_ptr<MetricsSink> metrics_;
    std::unique_ptr<CaptureSink> capture_;
    std::unique_ptr<Session> session_; // after what it refers to: destroyed first
};

} // namespace worldbolt::app
