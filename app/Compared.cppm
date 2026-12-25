// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: a second predictor run beside the model of a session, on the same frames (roadmap, A9):
//       a figure means something only next to that of a predictor that learns nothing, and one
//       read after the other, over two starts, is not on the same frames. It is a sink: the
//       session does not know it, and measures what it would have measured alone. It keeps the
//       order of a session (ADR-005): told the action, asked to predict, scored, and only then
//       shown the frame.

export module worldbolt.app.compared;

import std;
import worldbolt.core;
import worldbolt.models;
import worldbolt.sinks;

export namespace worldbolt::app {

/// What the two predictors did on the frames both had predicted, and on no other: a model that
/// needs two frames to start is not compared on a frame it could not predict.
struct Compared {
    std::string name;            ///< The name the second predictor gives itself.
    std::uint64_t frames{0};     ///< Frames both had predicted.
    std::uint64_t closer{0};     ///< Among them, those where the model of the session was the closer of the two.
    double modelError{0.0};      ///< Mean squared error over those frames, of the model of the session.
    double otherError{0.0};      ///< And of the second predictor.
    double lastModelError{0.0};  ///< On the last of them.
    double lastOtherError{0.0};
    /// The errors of the last of those frames, oldest first, one of each for a frame.
    std::vector<float> modelErrors{};
    std::vector<float> otherErrors{};

    /// How far under the second predictor the model is, as a part of the second's error: 0.25 is a
    /// quarter under, a negative number is above. Nothing when it has no error to compare with.
    [[nodiscard]] std::optional<double> under() const noexcept {
        return frames > 0 && otherError > 0.0 ? std::optional{1.0 - modelError / otherError} : std::nullopt;
    }
};

/// The comparison in words: both errors, over how many frames, and which is under the other.
[[nodiscard]] std::string describe(const Compared& compared) {
    if (compared.frames == 0) {
        return std::format("{}: no frame both had predicted yet", compared.name);
    }
    const auto under = compared.under();
    const std::string apart = !under ? std::string{"nothing to compare with an error of zero"}
                              : compared.modelError == compared.otherError
                                  ? std::string{"the same error"}
                                  : std::format("the model is {:.1f} % {} it", 100.0 * std::abs(*under), *under > 0.0 ? "under" : "above");
    return std::format("{}: {:.6f} where the model has {:.6f}, over the {} frames both had predicted: {}, and the closer of the two on {} of them", compared.name, compared.otherError,
                       compared.modelError, compared.frames, apart, compared.closer);
}

/// Runs a second predictor on the frames of a session.
class ComparedModel final : public Sink {
public:
    /// `keep` is how many of the last errors are kept.
    explicit ComparedModel(std::unique_ptr<WorldModel> other, std::size_t keep = 300) : other_{std::move(other)}, keep_{keep} { compared_.name = std::string{other_->name()}; }

    [[nodiscard]] Result<void> consume(const Step& step) override {
        if (step.action != nullptr) {
            other_->act(*step.action);
        }
        const auto predicted = other_->predict(1);
        if (!predicted && predicted.error().code != ErrorCode::NotReady) {
            return std::unexpected(predicted.error());
        }
        if (predicted && step.predicted != nullptr) {
            const auto ofModel = meanSquaredError(step.observed, *step.predicted);
            const auto ofOther = meanSquaredError(step.observed, *predicted);
            if (!ofModel || !ofOther) {
                return std::unexpected(!ofModel ? ofModel.error() : ofOther.error());
            }
            ++compared_.frames;
            compared_.closer += *ofModel < *ofOther ? 1U : 0U;
            modelSum_ += *ofModel;
            otherSum_ += *ofOther;
            compared_.modelError = modelSum_ / static_cast<double>(compared_.frames);
            compared_.otherError = otherSum_ / static_cast<double>(compared_.frames);
            compared_.lastModelError = *ofModel;
            compared_.lastOtherError = *ofOther;
            if (keep_ > 0) {
                for (auto* errors : {&compared_.modelErrors, &compared_.otherErrors}) {
                    if (errors->size() == keep_) {
                        errors->erase(errors->begin());
                    }
                }
                compared_.modelErrors.push_back(static_cast<float>(*ofModel));
                compared_.otherErrors.push_back(static_cast<float>(*ofOther));
            }
        }
        return other_->observe(step.observed); // seen only once it was scored on it
    }

    [[nodiscard]] const Compared& compared() const noexcept { return compared_; }

private:
    std::unique_ptr<WorldModel> other_;
    std::size_t keep_;
    Compared compared_;
    double modelSum_{0.0};
    double otherSum_{0.0};
};

} // namespace worldbolt::app
