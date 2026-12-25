// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop's trainer
// Role: says what the latents of a model hold (roadmap, T5), by asking one question of them: can
//       the phase of the cavity's cycle be told from them? The cavity of the simulated source
//       pulsates at a known pace, so the phase of every frame is known. A straight line is fitted
//       from latents to that phase on some seeds, and tried on others. What it tells from the
//       latents of one frame, of two, and from the latent the model predicts, is given beside
//       what the same line tells from the pixels themselves: latents that tell no more than the
//       pixels they were made from hold nothing of their own.
//
// A straight line is all that is fitted, on purpose: what it cannot read is not said to be absent
// from the latents, only not to be there for the reading.

export module worldbolt.app.latents;

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.compute.tensor;

export namespace worldbolt::app {

/// A straight line from rows of numbers to an angle, fitted by least squares on the sine and the
/// cosine of the angle, each feature first brought to a mean of zero and a spread of one.
class AngleProbe {
public:
    /// Fits the line. `ridge` keeps it from following noise: it is what is added to the diagonal
    /// of the normal equations, for each row fitted. Fails with InvalidArgument when there is
    /// nothing to fit or when the rows do not all have the same length.
    [[nodiscard]] static Result<AngleProbe> fit(std::span<const std::vector<double>> rows, std::span<const double> radians, double ridge = 1e-3) {
        if (rows.empty() || rows.size() != radians.size() || rows.front().empty()) {
            return fail(ErrorCode::InvalidArgument, "a line is fitted on rows, with an angle for each");
        }
        const std::size_t features = rows.front().size();
        if (std::ranges::any_of(rows, [&](const std::vector<double>& row) { return row.size() != features; })) {
            return fail(ErrorCode::InvalidArgument, "the rows a line is fitted on have one length");
        }
        const auto count = static_cast<double>(rows.size());
        AngleProbe probe;
        probe.mean_.assign(features, 0.0);
        probe.spread_.assign(features, 0.0);
        for (const std::vector<double>& row : rows) {
            for (std::size_t i = 0; i < features; ++i) {
                probe.mean_[i] += row[i] / count;
            }
        }
        for (const std::vector<double>& row : rows) {
            for (std::size_t i = 0; i < features; ++i) {
                probe.spread_[i] += (row[i] - probe.mean_[i]) * (row[i] - probe.mean_[i]) / count;
            }
        }
        for (double& spread : probe.spread_) {
            spread = spread > 1e-24 ? std::sqrt(spread) : 1.0; // a feature that never changes tells nothing, and is left as it is
        }
        // The normal equations, with one more column for what the line is worth at the mean.
        const std::size_t size = features + 1;
        std::vector<double> matrix(size * size, 0.0);
        std::vector<double> sines(size, 0.0);
        std::vector<double> cosines(size, 0.0);
        std::vector<double> scaled(size, 1.0);
        for (std::size_t row = 0; row < rows.size(); ++row) {
            for (std::size_t i = 0; i < features; ++i) {
                scaled[i] = (rows[row][i] - probe.mean_[i]) / probe.spread_[i];
            }
            for (std::size_t i = 0; i < size; ++i) {
                for (std::size_t j = 0; j <= i; ++j) {
                    matrix[i * size + j] += scaled[i] * scaled[j];
                }
                sines[i] += scaled[i] * std::sin(radians[row]);
                cosines[i] += scaled[i] * std::cos(radians[row]);
            }
        }
        for (std::size_t i = 0; i < features; ++i) {
            matrix[i * size + i] += ridge * count;
        }
        // Cholesky: the matrix is symmetric and, with its ridge, positive.
        for (std::size_t i = 0; i < size; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = matrix[i * size + j];
                for (std::size_t k = 0; k < j; ++k) {
                    sum -= matrix[i * size + k] * matrix[j * size + k];
                }
                if (i == j) {
                    if (!(sum > 0.0)) {
                        return fail(ErrorCode::InvalidArgument, "the rows do not let a line be fitted");
                    }
                    matrix[i * size + i] = std::sqrt(sum);
                } else {
                    matrix[i * size + j] = sum / matrix[j * size + j];
                }
            }
        }
        const auto solved = [&](std::vector<double> right) {
            for (std::size_t i = 0; i < size; ++i) {
                for (std::size_t k = 0; k < i; ++k) {
                    right[i] -= matrix[i * size + k] * right[k];
                }
                right[i] /= matrix[i * size + i];
            }
            for (std::size_t i = size; i-- > 0;) {
                for (std::size_t k = i + 1; k < size; ++k) {
                    right[i] -= matrix[k * size + i] * right[k];
                }
                right[i] /= matrix[i * size + i];
            }
            return right;
        };
        probe.sine_ = solved(std::move(sines));
        probe.cosine_ = solved(std::move(cosines));
        return probe;
    }

    /// The angle the line tells for a row, in radians between minus pi and pi.
    [[nodiscard]] double told(std::span<const double> row) const {
        double sine = sine_.back();
        double cosine = cosine_.back();
        for (std::size_t i = 0; i < mean_.size() && i < row.size(); ++i) {
            const double scaled = (row[i] - mean_[i]) / spread_[i];
            sine += sine_[i] * scaled;
            cosine += cosine_[i] * scaled;
        }
        return std::atan2(sine, cosine);
    }

private:
    std::vector<double> mean_;
    std::vector<double> spread_;
    std::vector<double> sine_;   ///< One weight a feature, then what the line is worth at the mean.
    std::vector<double> cosine_;
};

/// How far apart two angles are, in degrees, between 0 and 180.
[[nodiscard]] double degreesApart(double first, double second) {
    const double apart = std::remainder(first - second, 2.0 * std::numbers::pi);
    return std::abs(apart) * 180.0 / std::numbers::pi;
}

/// On what the latents of a model are asked for the phase of the cavity.
struct LatentConditions {
    std::uint64_t fitSeed{1};    ///< The line is fitted on runs of this seed and of those that follow it.
    std::size_t fitRuns{6};
    std::uint64_t testSeed{101}; ///< And tried on runs of this one and of those that follow it.
    std::size_t testRuns{4};
    std::uint64_t frames{100};   ///< In a run: four cycles of the cavity at the pace of the simulated source.
    unsigned workers{1};
    /// The probe goes this far to each side, there and back in this many seconds. 0: it stays over the cavity. While it
    /// moves each run has its cavity start elsewhere in its cycle: were the place of the probe and the phase the same at
    /// each frame of every run, a line that reads the place would be said to tell the phase.
    double probeSweepMetres{0.0};
    double probeSweepSeconds{4.0};
    bool tellMotion{true}; ///< Whether a model that can be told how the probe moves is.
};

/// How well the phase of the cavity's cycle is told from one kind of rows, on runs the line was
/// not fitted on: the mean of how far what it tells is from the phase, in degrees. A line that
/// tells nothing is 90 degrees away on average.
struct PhaseTold {
    double degrees{0.0};
    std::size_t features{0}; ///< Numbers in a row.
};

/// What the latents of a model tell of the phase of the cavity, beside what its pixels tell.
struct LatentsMeasured {
    PhaseTold oneFrame;      ///< From the mean latent of one frame.
    PhaseTold twoFrames;     ///< From the mean latents of two frames that follow each other.
    PhaseTold predicted;     ///< From the mean of the latents predicted for the frame to come, for the phase of that frame.
    PhaseTold pixelsOne;     ///< From the mean patch of one frame: the pixels the latents of one frame are made from.
    PhaseTold pixelsTwo;     ///< From the mean patches of two frames.
    std::size_t fitted{0};   ///< Rows the lines were fitted on.
    std::size_t tested{0};   ///< Rows they were tried on.
};

/// Makes the model of one run.
using LearnedMaker = std::function<Result<std::unique_ptr<PatchPredictor>>()>;

/// Asks the latents of the models `make` gives for the phase of the cavity's cycle, on runs of the
/// simulated source, with its probe still or moving.
[[nodiscard]] Result<LatentsMeasured> measureLatents(const LearnedMaker& make, const LatentConditions& conditions) {
    if (conditions.fitRuns == 0 || conditions.testRuns == 0 || conditions.frames < 4) {
        return fail(ErrorCode::InvalidArgument, "latents are measured on one run to fit, one to try, and four frames a run at least");
    }
    // A line tried on a run it was fitted on would be said to tell what it only remembers.
    constexpr std::uint64_t largest = std::numeric_limits<std::uint64_t>::max();
    if (conditions.fitSeed > largest - conditions.fitRuns || conditions.testSeed > largest - conditions.testRuns) {
        return fail(ErrorCode::InvalidArgument, "the seeds of the runs pass the largest there is");
    }
    if (conditions.fitSeed < conditions.testSeed + conditions.testRuns && conditions.testSeed < conditions.fitSeed + conditions.fitRuns) {
        return fail(ErrorCode::InvalidArgument, "the runs a line is tried on are not among those it is fitted on: their seeds overlap");
    }
    if (!std::isfinite(conditions.probeSweepMetres) || conditions.probeSweepMetres < 0.0 || !std::isfinite(conditions.probeSweepSeconds) || !(conditions.probeSweepSeconds > 0.0)) {
        return fail(ErrorCode::InvalidArgument, "a probe that moves goes a positive distance in a positive time");
    }
    const bool moving = conditions.probeSweepMetres > 0.0;
    constexpr std::size_t kinds = 5;
    struct Run {
        std::optional<Error> error;
        std::array<std::vector<std::vector<double>>, kinds> rows;
        std::array<std::vector<double>, kinds> phases;
    };
    const std::size_t total = conditions.fitRuns + conditions.testRuns;
    std::vector<Run> runs(total);
    const auto one = [&](std::size_t index) {
        Run& run = runs[index];
        SimulatedUltrasoundConfig config;
        config.frameCount = conditions.frames;
        config.seed = index < conditions.fitRuns ? conditions.fitSeed + index : conditions.testSeed + (index - conditions.fitRuns);
        std::shared_ptr<const ProbeMotion> probe;
        if (moving) {
            // The golden ratio spreads the starts evenly, however many runs there are.
            config.cyclePhase = std::fmod(static_cast<double>(index) * std::numbers::phi, 1.0);
            probe.reset(new SweepingProbe{conditions.probeSweepMetres, conditions.probeSweepSeconds});
        }
        auto source = SimulatedUltrasoundSource::create(config, probe);
        auto model = make();
        if (!source || !model) {
            run.error = !source ? source.error() : model.error();
            return;
        }
        const std::size_t patch = (*model)->patch();
        // How far the probe goes from a frame to the next, in columns of the image.
        const auto movedFrom = [&](std::uint64_t frame) {
            return conditions.tellMotion ? ((*source)->poseAt(frame + 1).lateralMetres - (*source)->poseAt(frame).lateralMetres) / (*source)->description().metresPerColumn : 0.0;
        };
        const auto meanOfRows = [](const compute::Tensor& tensor) {
            const auto values = *tensor.floats();
            const std::size_t rows = tensor.shape()[0];
            const std::size_t columns = tensor.shape()[1];
            std::vector<double> mean(columns, 0.0);
            for (std::size_t row = 0; row < rows; ++row) {
                for (std::size_t column = 0; column < columns; ++column) {
                    mean[column] += static_cast<double>(values[row * columns + column]) / static_cast<double>(rows);
                }
            }
            return mean;
        };
        const auto meanPatch = [&](const Frame& frame) {
            std::vector<double> mean(patch * patch, 0.0);
            const std::size_t width = frame.geometry().width;
            const std::size_t height = frame.geometry().height;
            const auto patches = static_cast<double>((width / patch) * (height / patch));
            for (std::size_t y = 0; y < height - height % patch; ++y) {
                for (std::size_t x = 0; x < width - width % patch; ++x) {
                    mean[(y % patch) * patch + x % patch] += static_cast<double>(frame.pixels()[y * width + x]) / patches;
                }
            }
            return mean;
        };
        const auto joined = [](std::vector<double> first, const std::vector<double>& second) {
            first.insert(first.end(), second.begin(), second.end());
            return first;
        };
        const auto phaseOf = [&](std::uint64_t frame) {
            return 2.0 * std::numbers::pi * (config.cyclesPerSecond * static_cast<double>(frame) / config.framesPerSecond + config.cyclePhase);
        };
        std::optional<Frame> previous;
        for (std::uint64_t index_ = 0;; ++index_) {
            auto frame = (*source)->next();
            if (!frame) {
                if (frame.error().code != ErrorCode::EndOfStream) {
                    run.error = frame.error();
                }
                return;
            }
            if (previous) {
                const auto latents = (*model)->latents(*previous, *frame, {.toLast = movedFrom(index_ - 1), .toNext = movedFrom(index_)});
                if (!latents) {
                    run.error = latents.error();
                    return;
                }
                const std::vector<double> before = meanOfRows(latents->before);
                const std::vector<double> last = meanOfRows(latents->ofLast);
                const std::vector<double> pixelsBefore = meanPatch(*previous);
                const std::vector<double> pixelsLast = meanPatch(*frame);
                const std::array<std::pair<std::vector<double>, double>, kinds> made{
                    {{last, phaseOf(index_)},
                     {joined(before, last), phaseOf(index_)},
                     {meanOfRows(latents->predicted), phaseOf(index_ + 1)},
                     {pixelsLast, phaseOf(index_)},
                     {joined(pixelsBefore, pixelsLast), phaseOf(index_)}}};
                for (std::size_t kind = 0; kind < kinds; ++kind) {
                    run.rows[kind].push_back(made[kind].first);
                    run.phases[kind].push_back(made[kind].second);
                }
            }
            previous = std::move(*frame);
        }
    };
    {
        const unsigned threads = std::max(1U, std::min(conditions.workers, static_cast<unsigned>(total)));
        std::atomic<std::size_t> next{0};
        std::vector<std::jthread> running;
        for (unsigned thread = 0; thread < threads; ++thread) {
            running.emplace_back([&] {
                for (std::size_t index = next.fetch_add(1); index < total; index = next.fetch_add(1)) {
                    one(index);
                }
            });
        }
    }
    for (const Run& run : runs) {
        if (run.error) {
            return std::unexpected(*run.error);
        }
    }
    LatentsMeasured measured;
    std::array<PhaseTold*, kinds> told{&measured.oneFrame, &measured.twoFrames, &measured.predicted, &measured.pixelsOne, &measured.pixelsTwo};
    for (std::size_t kind = 0; kind < kinds; ++kind) {
        std::vector<std::vector<double>> rows;
        std::vector<double> phases;
        for (std::size_t run = 0; run < conditions.fitRuns; ++run) {
            rows.insert(rows.end(), runs[run].rows[kind].begin(), runs[run].rows[kind].end());
            phases.insert(phases.end(), runs[run].phases[kind].begin(), runs[run].phases[kind].end());
        }
        const auto probe = AngleProbe::fit(rows, phases);
        if (!probe) {
            return std::unexpected(probe.error());
        }
        double apart = 0.0;
        std::size_t tried = 0;
        for (std::size_t run = conditions.fitRuns; run < total; ++run) {
            for (std::size_t row = 0; row < runs[run].rows[kind].size(); ++row) {
                apart += degreesApart(probe->told(runs[run].rows[kind][row]), runs[run].phases[kind][row]);
                ++tried;
            }
        }
        *told[kind] = {.degrees = apart / static_cast<double>(tried), .features = rows.front().size()};
        measured.fitted = rows.size();
        measured.tested = tried;
    }
    return measured;
}

} // namespace worldbolt::app
