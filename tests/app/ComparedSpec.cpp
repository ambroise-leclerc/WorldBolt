// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for a second predictor run beside the model of a session: that the two are
//       compared on the frames both had predicted and on no other, against errors computed again
//       here, and that the session measures what it would have measured alone.

import std;
import speclab;
import worldbolt.core;
import worldbolt.models;
import worldbolt.sinks;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.compared;
import worldbolt.app.run;
import worldbolt.app.conductor;
import worldbolt.app.explained;
import worldbolt.events;
import worldbolt.app.experiment;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;

const speclab::Register comparesOnTheSameFrames{"Two predictors are compared on the frames both had predicted, and on no other", "app,integration", [] {
    return speclab::Test("APP-COMPARE-001")
        .Then("beside a learned model, which predicts from the third frame on, persistence is compared from the third frame on too, though it predicts from the second; both means are those of runs of each model alone over those frames; the session measures the same with it as without; the run and its experiment say what they are", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.scene = 3;
            options.geometry = {64, 64};
            options.frames = 20;
            options.probeSweep = std::pair{0.004, 3.0};
            options.model = ModelKind::Learned;
            options.weights = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";
            options.backend = BackendKind::Reference;
            const auto ran = [](const Options& of) {
                auto run = prepareRun(of, nullptr);
                Assertions::require(run.has_value(), "the run must be preparable: {}", run ? "" : run.error().message);
                Assertions::require(drive(**run, of.frames).has_value(), "and run");
                return std::move(*run);
            };
            const auto alone = ran(options);
            // Persistence alone, over all the frames it can predict: the 2nd to the 20th.
            Options persistence = options;
            persistence.model = ModelKind::Persistence;
            persistence.weights.clear();
            const auto other = ran(persistence);

            for (const ModelKind kind : {ModelKind::Persistence, ModelKind::Linear, ModelKind::Shift}) {
                Options with = options;
                with.compare = kind;
                const auto both = ran(with);
                const PredictionStatistics& measured = both->metrics.statistics();
                Assertions::require(measured.frames == 20 && measured.scoredFrames == 18 && measured.meanSquaredError == alone->metrics.statistics().meanSquaredError &&
                                        measured.worstSquaredError == alone->metrics.statistics().worstSquaredError,
                                    "the session measures with a second predictor what it measures alone");
                const Compared& compared = both->compared->compared();
                Assertions::require(compared.frames == 18 && compared.modelErrors.size() == 18 && compared.otherErrors.size() == 18, "the two are compared on the 18 frames both had predicted: {}",
                                    compared.frames);
                Assertions::assertNear(measured.meanSquaredError, compared.modelError, 1e-15, "the error of the model over them is the session's");
                Assertions::assertEqual(measured.lastSquaredError, compared.lastModelError);
                // Counted again from the errors that were kept.
                double sum = 0.0;
                std::uint64_t closer = 0;
                for (std::size_t i = 0; i < 18; ++i) {
                    sum += static_cast<double>(compared.otherErrors[i]);
                    closer += compared.modelErrors[i] < compared.otherErrors[i] ? 1U : 0U;
                }
                Assertions::assertNear(sum / 18.0, compared.otherError, 1e-8, "its mean is that of its errors");
                Assertions::assertEqual(closer, compared.closer);
                if (kind == ModelKind::Persistence) {
                    // Alone, persistence scored 19 frames: without the first of them it is what the comparison says.
                    const PredictionStatistics& all = other->metrics.statistics();
                    Assertions::assertTrue(all.scoredFrames == 19 && all.lastSquaredError == compared.lastOtherError && all.meanSquaredError != compared.otherError,
                                           "alone it scores a frame more, which the learned model did not predict");
                    const auto under = compared.under();
                    Assertions::require(under.has_value() && *under > 0.0, "on a swept probe version 6 is under persistence");
                    Assertions::assertNear(1.0 - compared.modelError / compared.otherError, *under, 1e-12, "by the part of its error that is missing");
                    const std::string said = summary(*both, with);
                    Assertions::assertTrue(said.contains(std::format("compared    persistence: {:.6f} where the model has {:.6f}, over the 18 frames both had predicted: the model is {:.1f} % under it",
                                                                     compared.otherError, compared.modelError, 100.0 * *under)),
                                           said);
                    std::println("{}", describe(compared));
                }
            }
            Assertions::assertTrue(!summary(*alone, options).contains("compared "), "a session that is not compared says nothing of it");
            // What a session is compared with is how it is run, and no part of its experiment.
            Options with = options;
            with.compare = ModelKind::Linear;
            Assertions::assertTrue(experimentArguments(with) == experimentArguments(options), "an experiment does not hold what it was compared with");
            // Two predictors of a stream that does not change have no error: it is said, and not taken for nothing predicted.
            {
                const auto still = Frame::create({4, 4}, 0, Timestamp{});
                Assertions::require(still.has_value(), "a frame must be creatable");
                for (const std::size_t keep : {std::size_t{0}, std::size_t{2}}) {
                    ComparedModel silent{std::make_unique<PersistenceModel>(), keep};
                    for (int frame = 0; frame < 5; ++frame) {
                        Assertions::require(silent.consume({.observed = *still, .predicted = &*still}).has_value(), "a step must be compared");
                    }
                    Assertions::assertTrue(silent.compared().frames == 4 && silent.compared().otherErrors.size() == keep && silent.compared().modelErrors.size() == keep,
                                           "no more errors are kept than was asked, none when none is");
                    Conducted state;
                    state.compared = silent.compared();
                    state.statistics.frames = 5;
                    state.statistics.scoredFrames = 4;
                    const auto rows = explainedFigures(state, ConductedWith{}, nullptr, Totals{}, "");
                    const auto row = std::ranges::find(rows, std::string_view{"Compared with"}, [](const Explained& line) { return std::string_view{line.label}; });
                    Assertions::require(row != rows.end() && row->value == "persistence: 0.000000, no error to compare with" && describe(silent.compared()).contains("nothing to compare with an error of zero"),
                                        "an error of zero is said as one: {}", row != rows.end() ? row->value : std::string{});
                }
            }
            // A predictor above another is said so, and nothing is compared before both predicted.
            Compared above{.name = "linear", .frames = 4, .closer = 0, .modelError = 0.003, .otherError = 0.002};
            Assertions::assertTrue(describe(above).contains("the model is 50.0 % above it") && describe(Compared{.name = "linear"}) == "linear: no frame both had predicted yet" &&
                                       !Compared{.name = "linear"}.under().has_value(),
                                   describe(above));
        })
        .Execute();
}};

const speclab::Register comparedInASession{"A conducted session is compared with a predictor from its first frame", "app,integration", [] {
    return speclab::Test("APP-COMPARE-002")
        .Then("asked for a comparison the session starts again, so that both see the same frames; it offers the predictors that learn nothing but the one that runs; a model changed to the one it was compared with ends the comparison; a comparison that is not offered is refused; the line of the panel gives it, with where it comes from", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Linear;
            auto made = Conductor::create(options, std::make_shared<EventStream>());
            if (!made) {
                Assertions::require(made.error().code == ErrorCode::Unsupported, "only a machine without a card refuses: {}", made.error().message);
                return;
            }
            Conductor& conductor = **made;
            const auto beats = [&](int steps) {
                for (int step = 0; step < steps; ++step) {
                    Assertions::require(conductor.tick().has_value(), "a step");
                }
            };
            beats(3);
            Assertions::assertTrue(!conductor.state().compared && !conductor.comparedWith() && !std::ranges::contains(conductor.comparable(), ModelKind::Linear) &&
                                       !std::ranges::contains(conductor.comparable(), ModelKind::Learned) && std::ranges::contains(conductor.comparable(), ModelKind::Persistence),
                                   "it is compared with nothing until it is asked, and can be with what learns nothing but itself");
            Assertions::require(conductor.compareWith(ModelKind::Persistence).has_value(), "the session is compared with persistence");
            Assertions::assertTrue(conductor.state().steps == 0 && conductor.state().starts == 2 && conductor.state().compared && conductor.state().compared->frames == 0 &&
                                       conductor.comparedWith() == ModelKind::Persistence,
                                   "it starts again from its first frame, with nothing compared yet");
            beats(6);
            const Conducted state = conductor.state();
            // Linear extrapolation predicts from the third frame on.
            Assertions::require(state.compared->frames == 4 && state.statistics.scoredFrames == 4 && state.compared->modelErrors.size() == 4, "four frames both had predicted: {}", state.compared->frames);
            const auto rows = explainedFigures(conductor, "");
            const auto row = std::ranges::find(rows, std::string_view{"Compared with"}, [](const Explained& line) { return std::string_view{line.label}; });
            Assertions::require(row != rows.end() && row->value.starts_with(std::format("persistence: {:.6f}, the model ", state.compared->otherError)) && row->from.contains("over the 4 frames both had predicted"),
                                "the panel gives it: {}", row != rows.end() ? row->value : std::string{});
            // A model changed keeps the comparison; changed to persistence, there is nothing to compare with.
            Assertions::require(conductor.compareWith(ModelKind::Persistence).has_value() && conductor.restart(ModelKind::Persistence).has_value(), "the model becomes persistence");
            beats(3);
            Assertions::assertTrue(!conductor.state().compared && !conductor.comparedWith(), "a predictor is not compared with itself");
            const auto learned = conductor.compareWith(ModelKind::Learned);
            Assertions::require(!learned.has_value() && learned.error().code == ErrorCode::InvalidArgument && conductor.state().steps == 3, "a model that learned is not one to compare with, and the session goes on");
            Assertions::assertTrue(conductor.compareWith(ModelKind::Linear).has_value() && conductor.compareWith(std::nullopt).has_value() && !conductor.comparedWith(), "a comparison is ended");
        })
        .Execute();
}};

} // namespace
