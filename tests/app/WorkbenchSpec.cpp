// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the workbench the interface drives.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.app.options;
import worldbolt.app.workbench;
import worldbolt.compute.plan;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;

std::unique_ptr<Workbench> makeWorkbench(const Options& options) {
    auto workbench = Workbench::create(options);
    Assertions::require(workbench.has_value(), "the workbench must be creatable");
    return std::move(*workbench);
}

StepView advance(Workbench& workbench) {
    auto view = workbench.advance();
    Assertions::require(view.has_value(), "the step must succeed");
    return std::move(*view);
}

const speclab::Register firstSteps{"The first step has no prediction and the next ones do", "app,unit", [] {
    return speclab::Test("APP-BENCH-001")
        .Then("the images have one byte per pixel and the figures follow the session", [] {
            Options options;
            options.geometry = {16, 8};
            const auto workbench = makeWorkbench(options);
            Assertions::assertTrue(workbench->stream().origin == Provenance::Synthetic, "the stream is described");
            Assertions::assertEqual("persistence", workbench->modelName());

            const StepView first = advance(*workbench);
            Assertions::assertTrue(first.more && !first.hasPrediction, "persistence has nothing to predict from yet");
            Assertions::assertEqual(128, first.observed.size());
            Assertions::assertTrue(first.predicted.empty() && first.error.empty(), "no prediction, no error image");
            Assertions::assertEqual(0, first.scored);

            const StepView second = advance(*workbench);
            Assertions::assertTrue(second.more && second.hasPrediction, "the second step is scored");
            Assertions::assertEqual(1, second.sequence);
            Assertions::assertEqual(128, second.predicted.size());
            Assertions::assertEqual(128, second.error.size());
            Assertions::assertEqual(1, second.scored);
            Assertions::require(second.stepError > 0.0, "the phantom changes between two frames");
            Assertions::assertEqual(second.stepError, second.meanError);
            // Persistence: what was predicted for step 1 is what was observed at step 0.
            Assertions::assertTrue(second.predicted == first.observed, "the prediction is the previous frame");
        })
        .Execute();
}};

const speclab::Register imagesMatchTheSource{"The observed image is the frame of the source in 8 bits", "app,unit", [] {
    return speclab::Test("APP-BENCH-002")
        .Then("each byte is the rounded intensity, and the error image is the amplified difference", [] {
            Options options;
            options.geometry = {12, 12};
            options.seed = 4;
            const auto workbench = makeWorkbench(options);
            const StepView first = advance(*workbench);
            const StepView second = advance(*workbench);
            const SyntheticUltrasoundConfig config{.geometry = options.geometry, .seed = options.seed};
            const auto frame0 = SyntheticUltrasoundSource::render(config, 0);
            const auto frame1 = SyntheticUltrasoundSource::render(config, 1);
            Assertions::require(frame0.has_value() && frame1.has_value(), "the frames must be renderable");
            for (std::size_t i = 0; i < second.observed.size(); ++i) {
                const float before = frame0->pixels()[i];
                const float now = frame1->pixels()[i];
                Assertions::require(first.observed[i] == std::lround(before * 255.0F), "pixel {} of frame 0", i);
                Assertions::require(second.observed[i] == std::lround(now * 255.0F), "pixel {} of frame 1", i);
                const long expected = std::lround(std::min(std::abs(now - before) * errorDisplayGain, 1.0F) * 255.0F);
                Assertions::require(second.error[i] == expected, "error of pixel {}: {} instead of {}", i,
                                    second.error[i], expected);
            }
        })
        .Execute();
}};

const speclab::Register restartStartsAgain{"A restart goes back to the first frame with the chosen model", "app,unit", [] {
    return speclab::Test("APP-BENCH-003")
        .Then("the sequence, the figures and the model are those of a new session", [] {
            Options options;
            options.geometry = {8, 8};
            const auto workbench = makeWorkbench(options);
            const StepView original = advance(*workbench);
            (void)advance(*workbench);
            (void)advance(*workbench);

            Assertions::require(workbench->restart(ModelKind::Linear).has_value(), "the restart must succeed");
            Assertions::assertEqual("linear extrapolation", workbench->modelName());
            Assertions::assertTrue(workbench->modelKind() == ModelKind::Linear, "the kind is the one asked");
            const StepView first = advance(*workbench);
            Assertions::assertEqual(0, first.sequence);
            Assertions::assertTrue(first.observed == original.observed, "the stream starts again from its first frame");
            const StepView second = advance(*workbench);
            Assertions::assertTrue(!second.hasPrediction, "linear extrapolation needs two frames");
            const StepView third = advance(*workbench);
            Assertions::assertTrue(third.hasPrediction, "the third step is scored");
            Assertions::assertEqual(1, third.scored);
            Assertions::require(workbench->restart(ModelKind::Filter).has_value() && workbench->modelKind() == ModelKind::Filter, "the fitted filter can be chosen too");
            Assertions::assertEqual("fitted filter", workbench->modelName());
            (void)advance(*workbench);
            (void)advance(*workbench);
            Assertions::assertTrue(advance(*workbench).hasPrediction, "it predicts from the third step on, from two frames");
        })
        .Execute();
}};

const speclab::Register learnedModel{"A workbench offers the learned model only when it was given weights", "app,integration", [] {
    return speclab::Test("APP-BENCH-005")
        .Then("with weights it names them and runs the model; without, asking for it is refused and nothing changes", [] {
            Options plain;
            plain.geometry = {32, 32};
            const auto without = makeWorkbench(plain);
            Assertions::assertTrue(without->learnedLabel().empty(), "no weights, no learned model to offer");
            const auto refused = without->restart(ModelKind::Learned);
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument, "it cannot be asked for");
            Assertions::assertTrue(advance(*without).more, "and the session that was running still runs");

            Options withWeights = plain;
            withWeights.weights = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v1.safetensors";
            withWeights.backend = BackendKind::Reference;
            const auto workbench = makeWorkbench(withWeights);
            Assertions::require(workbench->plan().has_value(), "the plan of the learned model is made at once");
            Assertions::assertEqual("by the command line", workbench->planChoice());
            Assertions::require(workbench->learnedLabel().starts_with("Patch predictor (weights ") &&
                                    workbench->learnedLabel().ends_with(
                                        std::format(", reference backend, float32, plan {}); licence not stated by the file", compute::identityOf(*workbench->plan()))),
                                "the label names the weights, the engine, the plan and what the file says of its licence: {}", workbench->learnedLabel());
            Assertions::assertEqual("persistence", workbench->modelName());
            Assertions::require(workbench->restart(ModelKind::Learned).has_value(), "the learned model can be chosen");
            Assertions::assertEqual("patch predictor", workbench->modelName());
            (void)advance(*workbench);
            Assertions::assertTrue(!advance(*workbench).hasPrediction, "it needs two frames");
            const StepView third = advance(*workbench);
            Assertions::assertTrue(third.hasPrediction && third.stepError > 0.0, "then it is scored");
            Assertions::require(third.meanPredictionSeconds > 0.0, "and the time it took to predict is reported");
            // Starting again keeps the plan: nothing is measured or chosen a second time.
            const std::string label = workbench->learnedLabel();
            Assertions::require(workbench->restart(ModelKind::Learned).has_value(), "the learned model can be started again");
            Assertions::assertEqual(label, workbench->learnedLabel());
            (void)advance(*workbench);
            (void)advance(*workbench);
            Assertions::assertTrue(advance(*workbench).hasPrediction, "and it predicts again from its third frame");

            Options broken = plain;
            broken.weights = "/nonexistent/worldbolt/weights.safetensors";
            Assertions::assertTrue(!Workbench::create(broken).has_value(), "weights that cannot be read are refused at once");
        })
        .Execute();
}};

const speclab::Register missingRecording{"A workbench on a recording that does not exist is refused", "app,unit", [] {
    return speclab::Test("APP-BENCH-004")
        .Then("create gives the error of the source", [] {
            Options options;
            options.source = SourceKind::Replay;
            options.input = std::filesystem::temp_directory_path() / "worldbolt-no-such-recording.wbrec";
            const auto workbench = Workbench::create(options);
            Assertions::require(!workbench.has_value(), "a missing recording cannot be replayed");
            Assertions::assertTrue(workbench.error().code == ErrorCode::Io, "Io");
        })
        .Execute();
}};

} // namespace
