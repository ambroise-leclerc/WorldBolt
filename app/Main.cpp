// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: builds a session from the command line and runs it, printing what was measured.

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.compute.backend;
import worldbolt.compute.tensor;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.probe;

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

Result<std::unique_ptr<Source>> makeSource(const app::Options& options) {
    if (options.source == app::SourceKind::Replay) {
        return ReplaySource::open(options.input);
    }
    return SyntheticUltrasoundSource::create({.geometry = options.geometry, .seed = options.seed});
}

/// The model, and for a learned one the line that says what it was computed with.
struct ChosenModel {
    std::unique_ptr<WorldModel> model;
    std::string engine;
};

Result<ChosenModel> makeModel(const app::Options& options) {
    if (options.model == app::ModelKind::Learned) {
        auto learned = app::loadLearnedModel(options);
        if (!learned) {
            return std::unexpected(learned.error());
        }
        std::string engine = std::format("weights sha256 {}\nengine      {}", (*learned)->weightsDigest(),
                                         app::describeEngine((*learned)->backend()));
        return ChosenModel{std::move(*learned), std::move(engine)};
    }
    if (options.model == app::ModelKind::Linear) {
        return ChosenModel{std::make_unique<LinearExtrapolationModel>(), {}};
    }
    return ChosenModel{std::make_unique<PersistenceModel>(), {}};
}

int runHeadless(const app::Options& options) {
    auto source = makeSource(options);
    if (!source) {
        return report(source.error());
    }
    auto chosen = makeModel(options);
    if (!chosen) {
        return report(chosen.error());
    }
    const std::unique_ptr<WorldModel> model = std::move(chosen->model);
    const StreamDescription& stream = (*source)->description();

    Session session{**source, *model};
    MetricsSink metrics;
    session.attach(metrics);
    std::unique_ptr<RecordingSink> recording;
    if (!options.record.empty()) {
        auto created = RecordingSink::create(options.record, stream);
        if (!created) {
            return report(created.error());
        }
        recording = std::move(*created);
        session.attach(*recording);
    }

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
    if (recording) {
        std::println("recording   {} frames in {}", recording->frameCount(), options.record.string());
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
