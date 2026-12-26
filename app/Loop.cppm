// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop's trainer
// Role: judges a model by what it is used for (roadmap, T4): it guides the simulated arm over
//       tissue that drifts, and what is measured is how far the cavity was from the centre of the
//       frames, which is the truth of the simulation and not an image error. One run is one seed
//       of the simulated source; a model is judged on several, and the runs of two models on the
//       same seeds are compared seed by seed, since the difference between two guides is smaller
//       than what a seed changes.
//
// The arm is simulated: nothing real is moved, and nothing measured here is evidence about a
// real robot or a patient (ADR-007).

export module worldbolt.app.loop;

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.models;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.robot;

export namespace worldbolt::app {

/// In what conditions a model guides the arm: those of ADR-007 unless told.
struct LoopConditions {
    std::uint64_t firstSeed{101}; ///< The runs are of this seed and of those that follow it.
    std::size_t runs{8};
    std::uint64_t frames{240};
    TissueDrift drift{}; ///< Its seed is that of each run: an uneven drift has other cycles in each.
    GuidanceFrame look{GuidanceFrame::Predicted}; ///< What guides the arm: the frame the model predicts, or the one just acquired.
    /// How many frames further than the one being acquired the guidance looks, with a frame the
    /// model predicts: 0, at that frame.
    std::uint32_t ahead{0};
    Anticipation by{Anticipation::GoesOn};     ///< And how it finds where the cavity will be then.
    bool goOnUnseen{false};                       ///< Whether a guide that learns goes on while it finds no cavity.
    std::optional<TissueDrift> outOfPlane{};      ///< How the tissue also drifts across the plane of the image.
    std::uint32_t commandDelay{0};                ///< The frames a command takes to reach the arm.
    unsigned workers{1};                          ///< Threads: a run is computed alone, and the result does not depend on them.
};

/// What a model did as a guide.
struct LoopMeasured {
    std::vector<double> offsets;  ///< For each run, how far the cavity was from the centre of the frames on average, in metres.
    double offset{0.0};           ///< Their mean.
    double spread{0.0};           ///< Their standard deviation from one run to the next. 0 for one run.
    double worst{0.0};            ///< The farthest the cavity was in any frame of any run.
    double estimateError{0.0};    ///< How far from where it was the cavity was seen, on average over the runs.
    double imageError{0.0};       ///< The mean squared error of the model's predictions, on average over the runs.
    std::uint64_t notFound{0};    ///< Frames in which the cavity was not found, over all runs.
};

/// Makes the model of one run. It is given what a column of the frames covers.
using ModelMaker = std::function<Result<std::unique_ptr<WorldModel>>(double metresPerColumn)>;

/// The mean of the differences, run by run, between two guides measured on the same seeds, and
/// the standard error of that mean: what tells a difference from what a seed changes.
struct LoopDifference {
    double mean{0.0};          ///< Of the first less the second, in metres: negative when the first guides better.
    double standardError{0.0}; ///< Of that mean. 0 for one run.
};

[[nodiscard]] LoopDifference difference(const LoopMeasured& first, const LoopMeasured& second) {
    const std::size_t runs = std::min(first.offsets.size(), second.offsets.size());
    if (runs == 0) {
        return {};
    }
    double sum = 0.0;
    for (std::size_t run = 0; run < runs; ++run) {
        sum += first.offsets[run] - second.offsets[run];
    }
    const double mean = sum / static_cast<double>(runs);
    double squares = 0.0;
    for (std::size_t run = 0; run < runs; ++run) {
        const double apart = first.offsets[run] - second.offsets[run] - mean;
        squares += apart * apart;
    }
    return {.mean = mean, .standardError = runs > 1 ? std::sqrt(squares / static_cast<double>(runs - 1) / static_cast<double>(runs)) : 0.0};
}

/// Has the models `make` gives guide the simulated arm, one run a seed, and measures each run on
/// the truth of the simulation. Fails with Unsupported in a build without the simulator of the
/// arm, and with the error of a run when one fails.
[[nodiscard]] Result<LoopMeasured> measureLoop(const ModelMaker& make, const LoopConditions& conditions) {
    if (conditions.runs == 0 || conditions.frames == 0) {
        return fail(ErrorCode::InvalidArgument, "a model is judged on one run and one frame at least");
    }
    struct Run {
        std::optional<Error> error;
        GuidanceStatistics guidance{};
        double imageError{0.0};
    };
    std::vector<Run> runs(conditions.runs);
    const auto one = [&](std::size_t index) {
        Run& run = runs[index];
        const auto failed = [&](const Error& error) { run.error = error; };
        auto arm = ProbeHolder::create();
        if (!arm) {
            return failed(arm.error());
        }
        SimulatedUltrasoundConfig config;
        config.frameCount = conditions.frames;
        config.seed = conditions.firstSeed + index;
        const double column = config.widthMetres / static_cast<double>(config.geometry.width);
        TissueDrift drift = conditions.drift;
        drift.seed = config.seed;
        const auto probe = std::make_shared<HeldProbe>(*arm, drift, config.framesPerSecond, outOfPlaneOf(conditions.outOfPlane, config.seed));
        auto source = SimulatedUltrasoundSource::create(config, probe);
        if (!source) {
            return failed(source.error());
        }
        auto model = make(column);
        if (!model) {
            return failed(model.error());
        }
        Session session{**source, **model};
        session.setActions(*probe);
        MetricsSink metrics;
        GuidanceSink guidance{probe, conditions.look, column};
        guidance.lookAhead(**model, conditions.ahead, conditions.by);
        guidance.goOnUnseen(conditions.goOnUnseen);
        guidance.delayCommands(conditions.commandDelay);
        guidance.knowCavity(config);
        session.attach(metrics);
        session.attach(guidance);
        if (const auto ran = session.run(); !ran) {
            return failed(ran.error());
        }
        run.guidance = guidance.statistics();
        run.imageError = metrics.statistics().meanSquaredError;
    };
    {
        const unsigned threads = std::max(1U, std::min(conditions.workers, static_cast<unsigned>(conditions.runs)));
        std::atomic<std::size_t> next{0};
        std::vector<std::jthread> running;
        for (unsigned thread = 0; thread < threads; ++thread) {
            running.emplace_back([&] {
                for (std::size_t index = next.fetch_add(1); index < conditions.runs; index = next.fetch_add(1)) {
                    one(index);
                }
            });
        }
    }
    LoopMeasured measured;
    for (const Run& run : runs) {
        if (run.error) {
            return std::unexpected(*run.error);
        }
        measured.offsets.push_back(run.guidance.meanAbsoluteOffsetMetres);
        measured.offset += run.guidance.meanAbsoluteOffsetMetres;
        measured.worst = std::max(measured.worst, run.guidance.worstAbsoluteOffsetMetres);
        measured.estimateError += run.guidance.meanAbsoluteEstimateErrorMetres;
        measured.imageError += run.imageError;
        measured.notFound += run.guidance.frames - run.guidance.guided;
    }
    const auto count = static_cast<double>(conditions.runs);
    measured.offset /= count;
    measured.estimateError /= count;
    measured.imageError /= count;
    if (conditions.runs > 1) {
        double squares = 0.0;
        for (const double offset : measured.offsets) {
            squares += (offset - measured.offset) * (offset - measured.offset);
        }
        measured.spread = std::sqrt(squares / (count - 1.0));
    }
    return measured;
}

} // namespace worldbolt::app
