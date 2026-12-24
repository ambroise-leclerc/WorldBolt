// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: builds a session from the command line and runs it, printing what was measured.

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.compute.backend;
import worldbolt.compute.tensor;
import worldbolt.compute.plan;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.probe;
import worldbolt.robot;

namespace worldbolt::app {
/// Defined in Interface.cpp when the build has an interface.
int runInterface(const Options& options);
} // namespace worldbolt::app

namespace {

using namespace worldbolt;

int report(const Error& error) {
    std::println(std::cerr, "worldbolt: {}: {}", toString(error.code), error.message);
    return 1;
}

/// The model, and for a learned one the lines that say what it was computed with.
struct ChosenModel {
    std::unique_ptr<WorldModel> model;
    std::string engine;
};

Result<ChosenModel> makeModel(const app::Options& options, FrameGeometry geometry, double metresPerColumn,
                              const std::shared_ptr<EventStream>& events) {
    if (options.model == app::ModelKind::Shift) {
        auto shifted = ProbeShiftModel::create(metresPerColumn);
        if (!shifted) {
            return std::unexpected(shifted.error());
        }
        return ChosenModel{std::move(*shifted), {}};
    }
    if (options.model == app::ModelKind::Learned) {
        auto prepared = app::prepareLearnedModel(options, geometry, events);
        if (!prepared) {
            return std::unexpected(prepared.error());
        }
        std::string engine = std::format("weights sha256 {}\nread        {}\nengine      {}\nplan        {}\nchosen      {}",
                                         prepared->model->weightsDigest(), prepared->weightsRead,
                                         app::describeEngine(*prepared->backend), compute::summarise(prepared->plan),
                                         prepared->choice);
        if (options.plan) {
            // The whole plan, and what its links say of the time of its transfers.
            std::string text = compute::describe(prepared->plan);
            if (!prepared->plan.transfersPerStep.empty()) {
                text += std::format("transfers of a step estimated at {} from the measures of the links\n",
                                    app::milliseconds(prepared->plan.estimatedTransferSeconds()));
            }
            for (const auto line : std::views::split(std::string_view{text}.substr(0, text.size() - 1), '\n')) {
                engine += std::format("\n            {}", std::string_view{line});
            }
        }
        return ChosenModel{std::move(prepared->model), std::move(engine)};
    }
    if (options.model == app::ModelKind::Linear) {
        return ChosenModel{std::make_unique<LinearExtrapolationModel>(), {}};
    }
    return ChosenModel{std::make_unique<PersistenceModel>(), {}};
}

int runHeadless(const app::Options& options) {
    auto scene = app::makeScene(options);
    if (!scene) {
        return report(scene.error());
    }
    const StreamDescription& stream = scene->source->description();
    // With --events the engine is given a stream to tell what it does in; without, it tells nobody.
    const std::shared_ptr<EventStream> events = options.events ? std::make_shared<EventStream>() : nullptr;
    auto chosen = makeModel(options, stream.geometry, scene->metresPerColumn, events);
    if (!chosen) {
        return report(chosen.error());
    }
    const std::unique_ptr<WorldModel> model = std::move(chosen->model);

    Session session{*scene->source, *model};
    session.publishTo(events);
    if (ActionSource* actions = scene->actions(); actions != nullptr) {
        session.setActions(*actions);
    }
    MetricsSink metrics;
    session.attach(metrics);
    // The arm is guided by a sink: with no guide, the same sink watches and commands nothing.
    std::unique_ptr<GuidanceSink> guidance;
    if (scene->held != nullptr) {
        guidance = std::make_unique<GuidanceSink>(scene->held,
                                                  options.guide == app::GuideKind::Observed ? GuidanceFrame::Observed : GuidanceFrame::Predicted,
                                                  scene->metresPerColumn, options.guide == app::GuideKind::None ? 0.0 : 1.0);
        session.attach(*guidance);
    }
    std::unique_ptr<RecordingSink> recording;
    if (!options.record.empty()) {
        auto created = RecordingSink::create(options.record, stream);
        if (!created) {
            return report(created.error());
        }
        recording = std::move(*created);
        session.attach(*recording);
    }

    const Totals beforeRun = events ? events->totals() : Totals{};
    const auto steps = session.run(options.frames);
    if (!steps) {
        return report(steps.error());
    }
    if (const auto finished = session.finish(); !finished) {
        return report(finished.error());
    }

    const PredictionStatistics& statistics = metrics.statistics();
    std::println("source      {} ({}x{}, {})", stream.name, stream.geometry.width, stream.geometry.height,
                 toString(stream.modality));
    std::println("data        {}", stream.provenance == stream.origin
                                       ? std::string{toString(stream.origin)}
                                       : std::format("{}, {}", toString(stream.origin), toString(stream.provenance)));
    std::println("model       {}", model->name());
    if (!chosen->engine.empty()) {
        std::println("{}", chosen->engine);
    }
    std::println("frames      {} observed, {} scored", statistics.frames, statistics.scoredFrames);
    if (statistics.scoredFrames > 0) {
        std::println("mean MSE    {:.6f}", statistics.meanSquaredError);
        std::println("worst MSE   {:.6f}", statistics.worstSquaredError);
        std::println("PSNR        {:.2f} dB", statistics.peakSignalToNoiseRatio());
        std::println("predict     mean {:.3f} ms, worst {:.3f} ms per step", statistics.meanPredictionSeconds * 1e3,
                     statistics.worstPredictionSeconds * 1e3);
    }
    if (guidance) {
        const GuidanceStatistics& tracked = guidance->statistics();
        std::println("robot       {} (simulated: nothing real is moved)", scene->held->holder().description());
        std::println("tissue      drifts {:.1f} mm to each side in {:.1f} s", options.drift.first * 1e3, options.drift.second);
        std::println("guidance    {}", options.guide == app::GuideKind::None       ? "none: the arm is left where it is"
                                       : options.guide == app::GuideKind::Observed ? "by the frame just acquired, with no delay"
                                                                                   : "by the frame the model predicts, as a system one frame late has it");
        std::println("tracking    cavity off centre by {:.2f} mm on average, {:.2f} mm at worst; found in {} of {} frames; tip {:.2f} mm out of the image plane at most",
                     tracked.meanAbsoluteOffsetMetres * 1e3, tracked.worstAbsoluteOffsetMetres * 1e3, tracked.guided, tracked.frames,
                     scene->held->farthestOutOfPlaneMetres() * 1e3);
    }
    if (recording) {
        std::println("recording   {} frames in {}", recording->frameCount(), options.record.string());
    }
    if (events) {
        std::print("{}", app::eventsReport(*events, beforeRun, events->totals()));
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string_view> arguments;
    for (int i = 1; i < argc; ++i) {
        arguments.emplace_back(argv[i]);
    }
    const auto options = worldbolt::app::parseOptions(arguments);
    if (!options) {
        std::println(std::cerr, "worldbolt: {}\n\n{}", options.error().message, worldbolt::app::usage);
        return 2;
    }
    if (options->help) {
        std::print("{}", worldbolt::app::usage);
        return 0;
    }
    if (!options->weightsInfo.empty()) {
        const auto report = worldbolt::app::weightsReport(options->weightsInfo);
        if (!report) {
            std::println(std::cerr, "worldbolt: {}: {}", worldbolt::toString(report.error().code), report.error().message);
            return 1;
        }
        std::print("{}", *report);
        return 0;
    }
    if (options->probe) {
        const auto report = worldbolt::app::probeReport(options->probeRead);
        if (!report) {
            std::println(std::cerr, "worldbolt: {}: {}", worldbolt::toString(report.error().code), report.error().message);
            return 1;
        }
        std::print("{}", *report);
        return 0;
    }
    if (options->ui) {
#ifdef WORLDBOLT_HAS_UI
        return worldbolt::app::runInterface(*options);
#else
        std::println(std::cerr, "worldbolt: this build has no interface (WORLDBOLT_BUILD_UI=OFF); run without --ui");
        return 2;
#endif
    }
    return runHeadless(*options);
}
