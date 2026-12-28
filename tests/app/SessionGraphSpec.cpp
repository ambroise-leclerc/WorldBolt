// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the graph of a session in the scene of a window: that what is pressed in it
//       is joined to the session, or placed, and that the session goes on when it cannot be.

#include "../../app/NativeWindow.hpp"

import std;
import speclab;
import worldbolt.core;
import worldbolt.card;
import worldbolt.compute.tensor;
import worldbolt.events;
import worldbolt.sinks;
import worldbolt.recording;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.app.run;
import worldbolt.compute.vulkan.backend;
import worldbolt.compute.measures;
import worldbolt.compute.safetensors;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.compared;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.arm;
import worldbolt.app.arm;
import worldbolt.app.armed;
import worldbolt.app.cardwatch;
import worldbolt.app.realarm;
import worldbolt.app.latentview;
import worldbolt.app.videoview;
import worldbolt.app.modelview;
import worldbolt.app.conductor;
import worldbolt.app.explained;
import worldbolt.app.guided;
import worldbolt.app.eventsread;
import worldbolt.app.eventsview;
import worldbolt.app.experiment;
import worldbolt.app.experimentview;
import worldbolt.app.graphview;
import worldbolt.app.places;
import worldbolt.app.machineview;
import worldbolt.app.linksview;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.vulkan;
import worldbolt.compute.machine;
import worldbolt.app.train;
import worldbolt.app.trainingwatch;

#include "../../app/SessionScene.hpp"
#include "../TempFile.hpp"
#include "SceneAsked.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using namespace worldbolt::test;
using speclab::core::Assertions;

const speclab::Register placesABrickInTheGraph{"A place pressed in the graph of a session takes the brick of its column", "app,integration", [] {
    return speclab::Test("APP-WINDOW-018")
        .Then("closed, the graph takes no press; open, a place that is pressed starts the session again with the brick of its column there, which the graph, the choices and the engine then say, and which a saved experiment holds; a place that is taken already changes nothing, nor does a point between two places; a session that cannot start again so goes on as it was, and the graph says why; with a model that is a rule, a press there brings the learned model back as it was", [] {
            const TempFile file{"graph.wbexp"};
            const TempFile weights{"graph.safetensors"};
            std::filesystem::copy_file(sixth, weights.path(), std::filesystem::copy_options::overwrite_existing);
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = weights.path();
            options.backend = BackendKind::Reference;
            options.saveExperiment = file.path();
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, file.path()};
            beats(*conductor, 4);
            constexpr float width = 1200.0F;
            constexpr float height = 800.0F;
            const auto drawn = [&] { Assertions::require(scene.drawToHost("", 1200, 800).has_value(), "the scene must be drawn"); };
            const Area where{0.1F * width, 0.3F * height, 0.7F * width, 0.6F * height};
            const auto press = [&](std::size_t brick, BackendKind on) {
                const auto row = graphRowOf(on);
                Assertions::require(row.has_value(), "the backend has a row");
                const Area box = GraphGrid{where}.box(*row, brick + 1);
                scene.point("", static_cast<double>((box.x + 0.5F * box.width) / width), static_cast<double>((box.y + 0.5F * box.height) / height));
            };
            const auto rowOf = [&](std::string_view label) {
                for (const window::Inset& inset : scene.insets()) {
                    if (inset.id == "graph") {
                        const auto found = std::ranges::find(inset.rows, label, [](const window::Row& row) -> std::string_view { return row.label; });
                        return found != inset.rows.end() ? found->value : std::string{};
                    }
                }
                return std::string{};
            };
            drawn();
            press(1, BackendKind::Half);
            Assertions::assertTrue(conductor->state().starts == 1 && !described(scene, "model:predictor"), "closed, the graph takes nothing");
            scene.placeInset("graph", true, 0.1, 0.3, 0.7, 0.6);
            drawn();
            press(1, BackendKind::Reference);
            scene.point("", 0.101, 0.301);
            Assertions::assertTrue(conductor->state().starts == 1 && conductor->state().steps == 4, "where the brick is already, and between two places, nothing starts again");
            press(1, BackendKind::Half);
            Assertions::assertTrue(conductor->state().starts == 2 && conductor->state().steps == 0 && controlOf(scene, "model:encoder").value == "reference" && controlOf(scene, "model:predictor").value == "half",
                                   "the predictor alone moved, and the session starts again");
            Assertions::assertTrue(rowOf("Placed") == "the encoder on reference, the predictor on half, the decoder on reference" && conductor->with().engine.contains("predictor on the half-precision backend"),
                                   "the graph and the engine say it");
            beats(*conductor, 3);
            Assertions::require(scene.act("experiment:save", "").has_value(), "the session can be saved");
            const auto read = readExperiment(file.path());
            Assertions::assertTrue(read.has_value() && std::ranges::contains(read->options, std::pair<std::string, std::string>{"--bricks", "reference:half:reference"}), "with where each brick is");

            // The file of the weights is gone: the session cannot start again, and goes on.
            std::filesystem::remove(weights.path());
            press(0, BackendKind::Half);
            Assertions::assertTrue(conductor->state().starts == 2 && conductor->state().steps == 3 && controlOf(scene, "model:encoder").value == "reference", "the session is left as it was");
            Assertions::require(rowOf("Refused").starts_with("the place that was pressed last was not joined: ") && rowOf("Placed").starts_with("the encoder on reference, the predictor on half"),
                                "the graph says why, and where the bricks still are: {}", rowOf("Refused"));
            beats(*conductor, 1);
            Assertions::assertEqual(4U, conductor->state().steps);
            std::filesystem::copy_file(sixth, weights.path());
            press(1, BackendKind::Reference);
            Assertions::assertTrue(!conductor->assembled().bricks && rowOf("Refused").empty(), "one backend computes the model again, and nothing was refused");
            drawn();
            Assertions::require(scene.act("model", "persistence").has_value(), "another model is taken");
            drawn();
            const std::uint64_t starts = conductor->state().starts;
            Assertions::assertTrue(rowOf("Placed").contains("no backend computes it") && !conductor->bricksPlaced(), "a rule has no brick to place");
            press(1, BackendKind::Half);
            Assertions::assertTrue(conductor->state().starts == starts + 1 && conductor->state().kind == ModelKind::Learned && conductor->bricksPlaced()->on[1] == BackendKind::Reference, "a press there brings the learned model back, each brick where it was");
        })
        .Execute();
}};

const speclab::Register joinsASourceInTheGraph{"A source pressed in the graph of a session is joined to it", "app,integration", [] {
    return speclab::Test("APP-WINDOW-019")
        .Then("a source that is pressed takes the place of the one in force, by the choice the panel offers under it: the session starts again on it with its model, and what was chosen for the other source only is left out; the source in force takes no press; a file is the first of the folder, and one that cannot be read leaves the session as it was, with the reason in the graph; what is saved then holds the source that was joined", [] {
            const TempFile file{"joined.wbexp"};
            const TempFile folder{"joined-folder"};
            std::filesystem::create_directories(folder.path());
            {
                Options swept;
                swept.source = SourceKind::Simulated;
                swept.geometry = {64, 64};
                swept.frames = 5;
                swept.record = folder.path() / "b-swept.wbrec";
                auto run = prepareRun(swept, nullptr);
                Assertions::require(run.has_value() && drive(**run, swept.frames).has_value(), "a recording is made");
            }
            Options options;
            options.source = SourceKind::Simulated;
            options.scene = 3;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = sixth;
            options.backend = BackendKind::Reference;
            options.recordings = folder.path();
            options.saveExperiment = file.path();
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, file.path()};
            beats(*conductor, 3);
            Assertions::require(scene.drawToHost("", 1200, 800).has_value(), "the scene must be drawn");
            const auto press = [&](std::string_view words) {
                const auto all = graphPlaces({120.0F, 240.0F, 840.0F, 480.0F}, graphOffers(conductor->assembled(), conductor->bricksPlaced()));
                const auto place = std::ranges::find(all, words, [](const GraphPlace& one) -> std::string_view { return one.offer.words; });
                Assertions::require(place != all.end(), "'{}' has a place", words);
                scene.point("", static_cast<double>(place->box.x + 0.5F * place->box.width) / 1200.0, static_cast<double>(place->box.y + 0.5F * place->box.height) / 800.0);
            };
            const auto rowOf = [&](std::string_view label) {
                for (const window::Inset& inset : scene.insets()) {
                    if (inset.id == "graph") {
                        const auto found = std::ranges::find(inset.rows, label, [](const window::Row& row) -> std::string_view { return row.label; });
                        return found != inset.rows.end() ? found->value : std::string{};
                    }
                }
                return std::string{};
            };
            Assertions::assertTrue(!described(scene, "experiment:source") && !scene.act("experiment:source", "synthetic").has_value(), "closed, the graph offers no source");
            scene.placeInset("graph", true, 0.1, 0.3, 0.7, 0.6);
            Assertions::assertTrue(described(scene, "experiment:source") && described(scene, "experiment:recording") && !described(scene, "experiment:scene") && !scene.act("experiment:scene", "1").has_value(),
                                   "open, the panel offers what its places stand for, and no other choice of the experiment");
            press("simulated");
            Assertions::assertTrue(conductor->state().starts == 1 && conductor->assembled().scene == 3, "the source in force stays, with its scene");
            press("synthetic");
            Assertions::assertTrue(conductor->state().starts == 2 && conductor->assembled().source == SourceKind::Synthetic && conductor->assembled().scene == 0 && conductor->state().kind == ModelKind::Learned &&
                                       controlOf(scene, "experiment:source").value == "synthetic" && scene.origin() == "synthetic",
                                   "the other is joined, with the model that ran, and the window says what its data is");
            press("a file");
            Assertions::assertTrue(conductor->state().starts == 3 && conductor->assembled().source == SourceKind::Replay && conductor->assembled().input.filename() == "b-swept.wbrec", "the first file of the folder is joined");
            beats(*conductor, 2);
            Assertions::require(scene.act("experiment:save", "").has_value(), "and saved");
            const auto read = readExperiment(file.path());
            Assertions::assertTrue(read.has_value() && std::ranges::contains(read->options, std::pair<std::string, std::string>{"--source", "replay"}), "the experiment holds the source that was joined");

            // The folder now starts with a file that is no recording.
            press("simulated");
            Assertions::assertTrue(conductor->state().starts == 4 && rowOf("Refused").empty(), "back on the simulation");
            std::ofstream{folder.path() / "a-broken.wbrec"} << "no recording";
            beats(*conductor, 2);
            press("a file");
            Assertions::assertTrue(conductor->state().starts == 4 && conductor->state().steps == 2 && conductor->assembled().source == SourceKind::Simulated && rowOf("Refused").starts_with("the place that was pressed last was not joined: "),
                                   "a file that is not read leaves the session as it was, and the graph says why");
        })
        .Execute();
}};

const speclab::Register joinsAnOutputInTheGraph{"What a session gives is joined and taken away in its graph", "app,integration", [] {
    return speclab::Test("APP-WINDOW-020")
        .Then("the recorder that is pressed records from there without starting the session again, and until it is pressed again nothing else is joined; the arm that is pressed holds the probe of the source, and the session starts again; pressed once more it is taken away, with the window it was in; where the machine has no simulator of the arm the graph says so and the session goes on", [] {
            const TempFile folder{"outputs-folder"};
            std::filesystem::create_directories(folder.path());
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {128, 128};
            options.frames = 0;
            options.recordAs = folder.path() / "loop.wbrec";
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false};
            beats(*conductor, 3);
            Assertions::require(scene.drawToHost("", 1200, 800).has_value(), "the scene must be drawn");
            scene.placeInset("graph", true, 0.1, 0.3, 0.7, 0.6);
            const auto press = [&](std::string_view words) {
                const auto all = graphPlaces({120.0F, 240.0F, 840.0F, 480.0F}, graphOffers(conductor->assembled(), conductor->bricksPlaced(), conductor->state().recorder, conductor->canRecord()));
                const auto place = std::ranges::find(all, words, [](const GraphPlace& one) -> std::string_view { return one.offer.words; });
                Assertions::require(place != all.end(), "'{}' has a place", words);
                scene.point("", static_cast<double>(place->box.x + 0.5F * place->box.width) / 1200.0, static_cast<double>(place->box.y + 0.5F * place->box.height) / 800.0);
            };
            const auto refused = [&] {
                for (const window::Inset& inset : scene.insets()) {
                    if (inset.id == "graph") {
                        const auto found = std::ranges::find(inset.rows, std::string{"Refused"}, &window::Row::label);
                        return found != inset.rows.end() ? found->value : std::string{};
                    }
                }
                return std::string{};
            };
            press("its error");
            press("the recorder");
            Assertions::assertTrue(conductor->state().starts == 1 && conductor->state().steps == 3 && conductor->state().recorder->is == RecorderIs::Writing, "a recording starts, and the session goes on");
            beats(*conductor, 4);
            press("synthetic");
            press("the arm");
            Assertions::assertTrue(conductor->state().starts == 1 && !conductor->assembled().robot && conductor->assembled().source == SourceKind::Simulated && refused().contains("end the recording first"), "nothing else is joined while it writes");
            press("the recorder");
            const auto ended = conductor->recordingsEnded();
            Assertions::assertTrue(conductor->state().steps == 7 && ended.size() == 1 && ended[0].frames == 4 && refused().empty(), "pressed again, it has its four frames");

            press("the arm");
            if (!conductor->assembled().robot) {
                Assertions::assertTrue(refused().starts_with("the place that was pressed last was not joined: ") && conductor->state().starts == 1 && conductor->state().steps == 7, "without a simulator, the session goes on and the graph says why");
                return;
            }
            Assertions::assertTrue(conductor->state().starts == 2 && conductor->state().arm && described(scene, "experiment:guide"), "the arm holds the probe, and what guides it is chosen in the panel");
            Assertions::require(scene.act("takeout:arm", "").has_value() && scene.detached().size() == 1, "it can be in a window of its own");
            beats(*conductor, 2);
            press("the arm");
            Assertions::assertTrue(conductor->state().starts == 3 && !conductor->state().arm && !conductor->assembled().robot && scene.detached().empty(), "pressed again it is taken away, and its window with it");
        })
        .Execute();
}};

const speclab::Register joinsAModelInTheGraph{"A model pressed in the graph of a session is the one that predicts", "app,integration", [] {
    return speclab::Test("APP-WINDOW-021")
        .Then("a predictor that is pressed takes the place of the model, and the learned model that is pressed comes back with each brick where it was; a predictor pressed in the row under is run beside the model, and pressed again is taken away; each starts the session again, as the choices of the panel do, and what is in force there is what the graph shows", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = sixth;
            options.bricks = std::array{BackendKind::Reference, BackendKind::Half, BackendKind::Reference};
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false};
            beats(*conductor, 2);
            Assertions::require(scene.drawToHost("", 1200, 800).has_value(), "the scene must be drawn");
            scene.placeInset("graph", true, 0.1, 0.3, 0.7, 0.6);
            const auto press = [&](std::string_view words) {
                const auto all = graphPlaces({120.0F, 240.0F, 840.0F, 480.0F}, graphOffers(conductor->assembled(), conductor->bricksPlaced(), {}, false, conductor->offered(), conductor->comparable()));
                const auto place = std::ranges::find(all, words, [](const GraphPlace& one) -> std::string_view { return one.offer.words; });
                Assertions::require(place != all.end(), "'{}' has a place", words);
                scene.point("", static_cast<double>(place->box.x + 0.5F * place->box.width) / 1200.0, static_cast<double>(place->box.y + 0.5F * place->box.height) / 800.0);
            };
            const auto insets = scene.insets();
            const auto graph = std::ranges::find(insets, std::string{"graph"}, &window::Inset::id);
            Assertions::require(graph != insets.end() && static_cast<float>(graph->width) >= graphLeastWidth + 20.0F && static_cast<float>(graph->height) >= graphLeastHeight + 100.0F,
                                "its panel opens large enough for it, with its heading and what is folded under it");
            press("linear");
            Assertions::assertTrue(conductor->state().starts == 2 && conductor->state().kind == ModelKind::Linear && controlOf(scene, "model").value == "linear" && !conductor->bricksPlaced(), "the rule predicts, and the session starts again");
            press("linear");
            Assertions::assertTrue(conductor->state().starts == 2, "the one that predicts takes no press");
            press("vs persistence");
            Assertions::assertTrue(conductor->state().starts == 3 && conductor->comparedWith() == ModelKind::Persistence && controlOf(scene, "compare").value == "persistence", "another is run beside it");
            beats(*conductor, 3);
            press("the learned model");
            const auto placed = conductor->bricksPlaced();
            Assertions::assertTrue(conductor->state().starts == 4 && placed && placed->on == *options.bricks && conductor->comparedWith() == ModelKind::Persistence, "the learned model comes back with its bricks where they were, and is compared");
            press("vs persistence");
            Assertions::assertTrue(conductor->state().starts == 5 && !conductor->comparedWith() && controlOf(scene, "compare").value.empty(), "pressed again, nothing is run beside it");
        })
        .Execute();
}};

const speclab::Register joinsWeightsInTheGraph{"Weights pressed in the graph of a session are those of its learned model", "app,integration", [] {
    return speclab::Test("APP-WINDOW-022")
        .Then("the files beside the weights of the session have a place, a file added while the window is open among them; one that is pressed is read and its model predicts, even when a rule did, with its bricks where they were; the terms the file states are said by the window; one that holds no weights leaves the session as it was, and the graph says why", [] {
            const TempFile folder{"weights-folder"};
            std::filesystem::create_directories(folder.path());
            std::filesystem::copy_file(sixth, folder.path() / "a-v6.safetensors");
            std::filesystem::copy_file(sixth.parent_path() / "restricted" / "patch-predictor-v8.safetensors", folder.path() / "a-v8.safetensors");
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = folder.path() / "a-v6.safetensors";
            options.backend = BackendKind::Reference;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false};
            beats(*conductor, 2);
            Assertions::require(scene.drawToHost("", 1200, 800).has_value(), "the scene must be drawn");
            Assertions::assertTrue(!described(scene, "experiment:weights"), "closed, the graph offers no weights");
            scene.placeInset("graph", true, 0.1, 0.3, 0.7, 0.6);
            const auto press = [&](std::string_view words) {
                const auto all = graphPlaces({120.0F, 240.0F, 840.0F, 480.0F}, graphOffers(conductor->assembled(), conductor->bricksPlaced(), {}, false, conductor->offered(), conductor->comparable(), weightsBeside(conductor->assembled().weights)));
                const auto place = std::ranges::find(all, words, [](const GraphPlace& one) -> std::string_view { return one.offer.words; });
                Assertions::require(place != all.end(), "'{}' has a place", words);
                scene.point("", static_cast<double>(place->box.x + 0.5F * place->box.width) / 1200.0, static_cast<double>(place->box.y + 0.5F * place->box.height) / 800.0);
            };
            const auto rowOf = [&](std::string_view label) {
                for (const window::Inset& inset : scene.insets()) {
                    if (inset.id == "graph") {
                        const auto found = std::ranges::find(inset.rows, label, [](const window::Row& row) -> std::string_view { return row.label; });
                        return found != inset.rows.end() ? found->value : std::string{};
                    }
                }
                return std::string{};
            };
            Assertions::assertTrue(described(scene, "experiment:weights") && scene.terms().empty(), "open, it does");
            press("v8");
            Assertions::assertTrue(conductor->state().starts == 2 && conductor->assembled().weights.filename() == "a-v8.safetensors" && !scene.terms().empty() && rowOf("Weights").starts_with("read from a-v8.safetensors"),
                                   "the other weights predict, and the window says their terms");
            Assertions::require(scene.act("model", "persistence").has_value(), "a rule predicts");
            press("v6");
            Assertions::assertTrue(conductor->state().starts == 4 && conductor->state().kind == ModelKind::Learned && conductor->bricksPlaced()->on[0] == BackendKind::Reference && scene.terms().empty(), "weights that are pressed predict again, computed where they were");
            beats(*conductor, 3);
            std::ofstream{folder.path() / "a-none.safetensors"} << "no weights";
            std::this_thread::sleep_for(std::chrono::milliseconds{1050}); // the folder is read once a second at most
            press("none");
            Assertions::assertTrue(conductor->state().starts == 4 && conductor->state().steps == 3 && conductor->assembled().weights.filename() == "a-v6.safetensors" && rowOf("Refused").starts_with("the place that was pressed last was not joined: "),
                                   "a file that holds none leaves the session as it was, and the graph says why");
        })
        .Execute();
}};

const speclab::Register trainsFromTheGraph{"A training is started from the graph of a session, and its weights are joined there", "app,integration", [] {
    return speclab::Test("APP-WINDOW-023")
        .Then("the trainer that is pressed trains beside the session, which goes on; pressed while it runs it is asked to stop and writes nothing; started again it writes its weights, which have a place, and pressed there they predict", [] {
            const TempFile folder{"graph-training"};
            std::filesystem::create_directories(folder.path());
            const auto record = [&](std::string_view name, std::uint64_t seed) {
                auto source = SyntheticUltrasoundSource::create({.geometry = {32, 32}, .frameCount = 16, .seed = seed});
                Assertions::require(source.has_value(), "the synthetic source must be creatable");
                auto writer = RecordingWriter::create(folder.path() / name, (*source)->description(), false);
                Assertions::require(writer.has_value(), "the recording must be creatable");
                for (auto frame = (*source)->next(); frame; frame = (*source)->next()) {
                    Assertions::require(writer->write(*frame, nullptr).has_value(), "a frame must be written");
                }
                Assertions::require(writer->close().has_value(), "the recording must close");
                return folder.path() / name;
            };
            TrainOptions asked;
            asked.recordings = {record("first.wbrec", 1)};
            asked.validation = record("apart.wbrec", 3);
            asked.output = folder.path() / "trained.safetensors";
            asked.steps = 200000; // far more than are run before it is stopped
            asked.batch = 4;
            asked.report = 10;
            asked.threads = 2;
            Options options;
            options.geometry = {32, 32};
            options.frames = 0;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            const auto pressing = [&](const SessionScene& scene, const GraphTrainer& trainer, std::string_view words) {
                const auto all = graphPlaces({120.0F, 240.0F, 840.0F, 480.0F}, graphOffers(conductor->assembled(), conductor->bricksPlaced(), {}, false, conductor->offered(), conductor->comparable(), weightsBeside(conductor->assembled().weights), trainer));
                const auto place = std::ranges::find(all, words, [](const GraphPlace& one) -> std::string_view { return one.offer.words; });
                Assertions::require(place != all.end(), "'{}' has a place", words);
                scene.point("", static_cast<double>(place->box.x + 0.5F * place->box.width) / 1200.0, static_cast<double>(place->box.y + 0.5F * place->box.height) / 800.0);
            };
            const auto until = [](const TrainingWatch& watch, auto&& reached) {
                for (int waited = 0; waited < 600 && !reached(watch.watched()); ++waited) {
                    std::this_thread::sleep_for(std::chrono::milliseconds{50});
                }
                return reached(watch.watched());
            };
            using State = TrainingWatched::State;
            {
                Places places{{}};
                TrainingWatch training{asked};
                const SessionScene scene{*conductor, places, nullptr, false, &training};
                Assertions::require(scene.drawToHost("", 1200, 800).has_value(), "the scene must be drawn");
                scene.placeInset("graph", true, 0.1, 0.3, 0.7, 0.6);
                pressing(scene, {}, "the trainer");
                Assertions::require(until(training, [](const TrainingWatched& now) { return now.step > 0; }), "it trains");
                const std::uint64_t before = conductor->state().steps;
                beats(*conductor, 3);
                Assertions::assertTrue(conductor->state().steps == before + 3 && conductor->state().starts == 1, "the session goes on beside it");
                Assertions::require(scene.drawToHost("", 1200, 800).has_value(), "the scene is drawn while it runs");
                pressing(scene, {.runs = true}, "the trainer");
                Assertions::assertTrue(until(training, [](const TrainingWatched& now) { return now.state == State::Stopped; }) && !std::filesystem::exists(asked.output), "stopped, it writes nothing");
            }
            asked.steps = 20;
            Places places{{}};
            TrainingWatch training{asked};
            const SessionScene scene{*conductor, places, nullptr, false, &training};
            Assertions::require(scene.drawToHost("", 1200, 800).has_value(), "the scene must be drawn");
            scene.placeInset("graph", true, 0.1, 0.3, 0.7, 0.6);
            pressing(scene, {}, "the trainer");
            Assertions::require(until(training, [](const TrainingWatched& now) { return now.outputWritten || now.state == State::Failed; }) && training.watched().outputWritten, "it writes its weights: {}", training.watched().said);
            pressing(scene, {.output = asked.output, .written = true}, "trained");
            Assertions::assertTrue(conductor->state().kind == ModelKind::Learned && conductor->assembled().weights == asked.output && conductor->state().starts == 2, "pressed, they predict");
            beats(*conductor, 3);
            Assertions::assertTrue(conductor->state().steps == 3, "and the session goes on with them");
        })
        .Execute();
}};

const speclab::Register undoesInTheGraph{"What was joined in the graph of a session is undone there", "app,integration", [] {
    return speclab::Test("APP-WINDOW-024")
        .Then("nothing is offered before a change, nor while the graph is closed; after one, a press undoes it and the graph says what it changes, and another makes it again; the window offers the same by its buttons", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false};
            beats(*conductor, 2);
            Assertions::require(scene.drawToHost("", 1200, 800).has_value(), "the scene must be drawn");
            scene.placeInset("graph", true, 0.1, 0.3, 0.7, 0.6);
            const auto press = [&](bool forward) {
                const Area box = GraphGrid{{120.0F, 240.0F, 840.0F, 480.0F}}.step(forward);
                scene.point("", static_cast<double>(box.x + 0.5F * box.width) / 1200.0, static_cast<double>(box.y + 0.5F * box.height) / 800.0);
            };
            const auto rowOf = [&](std::string_view label) {
                for (const window::Inset& inset : scene.insets()) {
                    if (inset.id == "graph") {
                        const auto found = std::ranges::find(inset.rows, label, [](const window::Row& row) -> std::string_view { return row.label; });
                        return found != inset.rows.end() ? found->value : std::string{};
                    }
                }
                return std::string{};
            };
            press(false);
            Assertions::assertTrue(!described(scene, "undo") && rowOf("Undo").empty() && conductor->state().starts == 1, "nothing was changed");
            Assertions::require(scene.act("model", "linear").has_value(), "a change made from the panel is one too");
            Assertions::assertTrue(controlOf(scene, "undo").enabled && !controlOf(scene, "redo").enabled && rowOf("Undo") == "1 change can be undone. The last: --model linear becomes --model persistence", rowOf("Undo"));
            press(true);
            Assertions::assertTrue(conductor->state().kind == ModelKind::Linear, "nothing was undone yet");
            press(false);
            Assertions::assertTrue(conductor->state().kind == ModelKind::Persistence && !controlOf(scene, "undo").enabled && rowOf("Redo").starts_with("1 change undone can be made again"), "undone in the graph");
            press(true);
            Assertions::assertTrue(conductor->state().kind == ModelKind::Linear && scene.act("undo", "").has_value() && conductor->state().kind == ModelKind::Persistence, "made again there, and undone by the button");
            scene.placeInset("graph", false, 0.0, 0.0, 0.0, 0.0);
            Assertions::assertTrue(!described(scene, "redo") && !scene.act("redo", "").has_value(), "closed, the graph offers neither");
        })
        .Execute();
}};

} // namespace
