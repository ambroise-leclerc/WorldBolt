// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the conductor of a session a window shows: its beats, its pause, its single
//       steps and its restarts, with what it keeps for whoever shows it. A conductor draws on a
//       card: on a machine or in a build without one it is refused, and the scenarios check that.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.events.file;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.shown;
import worldbolt.app.conductor;
import worldbolt.app.engine;
import worldbolt.app.run;
import worldbolt.app.experiment;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

const std::filesystem::path weights = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v3.safetensors";

/// The conductor of `options`, or nothing where no card can draw: the refusal was then checked.
std::unique_ptr<Conductor> conducting(const Options& options) {
    auto conductor = Conductor::create(options, std::make_shared<EventStream>());
    if (!conductor) {
        Assertions::require(conductor.error().code == ErrorCode::Unsupported && !conductor.error().message.empty(),
                            "only a machine without a card refuses, with its reason: {}", conductor.error().message);
        return nullptr;
    }
    return std::move(*conductor);
}

bool beat(Conductor& conductor) {
    const auto done = conductor.tick();
    Assertions::require(done.has_value(), "a beat must not fail: {}", done ? "" : done.error().message);
    return *done;
}

const speclab::Register writesEventsOfAWindow{"A conducted session writes the events of the engine to one file, whatever is started again", "app,integration", [] {
    return speclab::Test("APP-EVENTS-002")
        .Then("the file holds the whole stream, in its order: what prepared the first session, both sessions, what was drawn, and what was given back when everything was taken down; starting a session again empties nothing", [] {
            const TempFile file{"window.wbevents"};
            Options options;
            options.frames = 6;
            options.geometry = {32, 32};
            options.model = ModelKind::Learned;
            options.weights = weights;
            options.eventsFile = file.path();
            const auto stream = std::make_shared<EventStream>();
            auto created = Conductor::create(options, stream);
            if (!created) {
                Assertions::require(created.error().code == ErrorCode::Unsupported, "only a machine without a card refuses: {}", created.error().message);
                return;
            }
            std::unique_ptr<Conductor> conductor = std::move(*created);
            Assertions::assertTrue(beat(*conductor) && beat(*conductor) && beat(*conductor), "three steps of the first session");
            // What a window would draw is published too.
            Assertions::require(conductor->pixels(View::Session, 3 * 32 + 4 * ShownSession::gap, 32 + 2 * ShownSession::gap).has_value(), "the scene must be drawn");
            // The file is written as the session goes: after three beats it holds events, and can be read.
            const auto early = readEvents(file.path());
            Assertions::require(early.has_value() && !early->events.empty(), "the file is readable while the session runs: {}", early ? "" : early.error().message);
            const std::size_t beforeTheSecond = early->events.size();
            // A second session, with another model: the file goes on.
            Assertions::require(conductor->restart(ModelKind::Persistence).has_value(), "the session must start again");
            Assertions::assertTrue(beat(*conductor) && beat(*conductor), "two steps of the second session");
            conductor->pause(true);
            Assertions::assertTrue(!beat(*conductor), "a paused session still beats, and its beat still writes");
            const auto ended = conductor->end();
            Assertions::require(ended.has_value(), "the conductor must end, its file written whole: {}", ended ? "" : ended.error().message);
            Assertions::assertTrue(ended->file == file.path() && ended->sessions == 2 && ended->lost == 0, "two sessions, one file, nothing lost");
            Assertions::assertTrue(!beat(*conductor), "a conductor that ended does nothing");

            const auto read = readEvents(file.path());
            Assertions::require(read.has_value(), "the file must be read: {}", read ? "" : read.error().message);
            const std::vector<Event> published = stream->from(0);
            Assertions::assertEqual(published.size(), read->events.size());
            Assertions::assertEqual(ended->written, read->events.size());
            Assertions::assertTrue(read->events == published && read->lost == 0, "the file is the stream, whole and in its order");
            Assertions::assertTrue(read->events.size() > beforeTheSecond, "what followed the first session was added, and nothing emptied");
            // It holds the steps of both sessions, what was drawn, and memory given back at the end.
            const Totals totals = replay(read->events);
            const auto part = [&](std::string_view name) {
                const auto found = std::ranges::find_if(read->names, [&](const auto& entry) { return entry.second == name; });
                return found != read->names.end() && totals.parts.contains(found->first) ? totals.parts.at(found->first).times : 0U;
            };
            Assertions::assertEqual(5U, part("source"));
            std::uint64_t drawn = 0;
            for (const auto& [executor, did] : totals.executors) {
                drawn += did.drawn;
            }
            Assertions::assertTrue(drawn > 0, "what was drawn for a window is in the file");
            Assertions::assertTrue(read->events.back().kind == EventKind::Released, "the last event is memory given back when everything was taken down");
            for (const auto& [domain, held] : totals.held) {
                Assertions::assertEqual(0, held);
            }
            // The summary of a session of a window says nothing of a file of its own: the conductor has the file.
        })
        .Execute();
}};

const speclab::Register takesOtherWeights{"A conducted session is started again with the learned model of other weights", "app,integration", [] {
    return speclab::Test("APP-COND-003")
        .Then("the session starts again from its first frame with the model of the file, which becomes the weights of the session; with a file that gives no model the session that ran goes on, with the reason", [] {
            Options options;
            options.frames = 0;
            options.geometry = {64, 64};
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Assertions::assertTrue(!std::ranges::contains(conductor->offered(), ModelKind::Learned), "a session without weights offers no learned model");
            Assertions::assertTrue(beat(*conductor) && beat(*conductor) && beat(*conductor), "three steps with persistence");
            const std::filesystem::path sixth = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";
            Assertions::require(conductor->restartWith(sixth).has_value(), "the session must start again with the weights");
            Conducted state = conductor->state();
            Assertions::assertTrue(state.kind == ModelKind::Learned && state.steps == 0 && state.starts == 2 && state.hasLatents && state.model.contains("patch predictor"),
                                   std::format("the session is that of the learned model, from its first frame: {}", state.model));
            // The file is the one the session says it computes: by its digest.
            Assertions::assertTrue(conductor->with().engine.contains("c037b6995d08a90d4221724d1d82eb8abe8e292a875aa5f363fe38c637c75edf"),
                                   "the engine names the weights by their digest");
            Assertions::assertTrue(std::ranges::contains(conductor->offered(), ModelKind::Learned), "the learned model is now among those the session offers");
            Assertions::assertTrue(beat(*conductor) && beat(*conductor) && beat(*conductor) && beat(*conductor), "and it runs");
            Assertions::assertEqual(2U, conductor->state().statistics.scoredFrames);
            // Other weights again: those kept of the first are not used in their place.
            Assertions::require(conductor->restartWith(weights).has_value(), "the session must start again with version 3");
            Assertions::assertTrue(conductor->with().engine.contains("f52e18f148cc626f468d4651cd5576570cdc2209958603f8defafd7d290e70cc") && conductor->state().starts == 3,
                                   "other weights are read anew");
            // A plan is made for its weights: that of an experiment is let go with them, and does not refuse the others.
            Options planned = options;
            planned.weights = weights;
            planned.modelPlanText = "a plan made for version 3";
            const auto byPlan = conducting(planned);
            Assertions::require(byPlan != nullptr, "a second conductor must be made");
            Assertions::assertTrue(!byPlan->restart(ModelKind::Learned).has_value(), "the plan in force is read, and this one is none");
            const auto others = byPlan->restartWith(sixth);
            Assertions::require(others.has_value(), "with other weights the plan does not count: {}", others ? "" : others.error().message);
            // Chosen again from the models offered, the learned model is that of the last weights.
            Assertions::require(conductor->restart(ModelKind::Persistence).has_value() && conductor->restart(ModelKind::Learned).has_value(), "the models offered can be chosen");
            Assertions::assertTrue(conductor->with().engine.contains("f52e18f148cc626f468d4651cd5576570cdc2209958603f8defafd7d290e70cc"), "the weights of the session are the last it was given");

            // A file that gives no model: the session that ran goes on, and the reason is given.
            Assertions::assertTrue(beat(*conductor), "a step of the session that runs");
            const std::uint64_t starts = conductor->state().starts;
            const auto refused = conductor->restartWith("/nonexistent/weights.safetensors");
            Assertions::require(!refused.has_value() && !refused.error().message.empty(), "a file that cannot be read is refused with the reason");
            state = conductor->state();
            Assertions::assertTrue(state.starts == starts && state.steps == 1 && state.kind == ModelKind::Learned && beat(*conductor), "and the session that ran goes on");
            Assertions::assertTrue(conductor->with().engine.contains("f52e18f148cc626f468d4651cd5576570cdc2209958603f8defafd7d290e70cc") &&
                                       conductor->restart(ModelKind::Learned).has_value() &&
                                       conductor->with().engine.contains("f52e18f148cc626f468d4651cd5576570cdc2209958603f8defafd7d290e70cc"),
                                   "with the weights it had, which stay those a restart chooses");
            Assertions::assertTrue(!conductor->restartWith({}).has_value(), "no file is no weights");

            // A session that is recorded is not started again, with other weights either.
            const TempFile recording{"conducted.wbrec"};
            Options recorded = options;
            recorded.record = recording.path();
            const auto recorder = conducting(recorded);
            Assertions::require(recorder != nullptr, "a recorded session must be conducted");
            const auto kept = recorder->restartWith(sixth);
            Assertions::assertTrue(!kept.has_value() && kept.error().code == ErrorCode::Unsupported, "its recording would be replaced");
        })
        .Execute();
}};

const speclab::Register savesItsExperiment{"A conducted session is saved as an experiment that runs again the same without a window", "app,integration", [] {
    return speclab::Test("APP-EXPER-004")
        .Then("saved at its seventh frame, a session with a learned model is an experiment of seven frames with the backend that computed it; run again without a window it measures the same to the last digit; saved again after its model was changed, it is another file and another experiment; before its first frame nothing is saved", [] {
            const TempFile file{"window.wbexp"};
            const std::filesystem::path second = file.path().parent_path() / (file.path().stem().string() + "-2" + file.path().extension().string());
            std::filesystem::remove(second);
            Options options;
            options.source = SourceKind::Simulated;
            options.scene = 4;
            options.geometry = {64, 64};
            options.frames = 0; // a window runs until it is closed
            options.model = ModelKind::Learned;
            options.weights = weights;
            options.saveExperiment = file.path();
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            const auto early = conductor->experimentNow();
            Assertions::require(!early.has_value() && early.error().code == ErrorCode::NotReady, "before its first frame a session has nothing to save");
            for (int step = 0; step < 7; ++step) {
                Assertions::assertTrue(beat(*conductor), "a step of the session");
            }
            const auto experiment = conductor->experimentNow();
            Assertions::require(experiment.has_value(), "the session must give its experiment: {}", experiment ? "" : experiment.error().message);
            const auto valueOf = [](const Experiment& from, std::string_view option) {
                const auto found = std::ranges::find(from.options, option, [](const auto& entry) { return std::string_view{entry.first}; });
                return found != from.options.end() ? found->second : std::string{"(not said)"};
            };
            Assertions::assertTrue(valueOf(*experiment, "--frames") == "7" && valueOf(*experiment, "--scene") == "4" && valueOf(*experiment, "--model") == "learned",
                                   "the experiment is the session up to the frame it has reached");
            // The backend was left to choose: the experiment says the one that computed it.
            const std::string backend = valueOf(*experiment, "--backend");
            Assertions::assertTrue(backend == "reference" || backend == "avx2" || backend == "vulkan", std::format("the backend that computed it is said: {}", backend));
            Assertions::assertTrue(conductor->with().engine.contains(backend == "avx2" ? "AVX2 backend" : backend == "vulkan" ? "Vulkan backend" : "reference backend"),
                                   "and is the one the session says it is computed with");
            Assertions::require(experiment->measured.has_value() && experiment->measured->frames == 7 && experiment->measured->scored == 5 &&
                                    experiment->measured->meanSquaredError == conductor->state().statistics.meanSquaredError && experiment->digests.contains("weights"),
                                "with what it measured over those frames, and the digest of its weights");
            const auto saved = saveExperimentNumbered(file.path(), *experiment);
            Assertions::require(saved.has_value() && *saved == file.path(), "the first experiment goes to the file that was named");

            // Run again without a window, from its file.
            const std::string name = file.path().string();
            const std::vector<std::string_view> alone{"--experiment", name};
            const auto read = optionsFromExperiment(alone);
            Assertions::require(read.has_value() && read->has_value(), "the experiment must be read: {}", read ? "" : read.error().message);
            auto run = prepareRun((*read)->options, nullptr);
            Assertions::require(run.has_value(), "the experiment must be preparable without a window: {}", run ? "" : run.error().message);
            Assertions::require(drive(**run, (*read)->options.frames).has_value(), "and run");
            const ExperimentMeasured again = measuredOf((*run)->metrics.statistics(), (*run)->chosen.engine);
            Assertions::assertTrue(again.frames == 7 && again.scored == 5, "seven frames, as in the window");
            std::println("a session saved from a window at its seventh frame, on the {} backend: mean squared error {} in the window, {} run again without one", backend,
                         experiment->measured->meanSquaredError, again.meanSquaredError);
            Assertions::assertTrue(again == *experiment->measured, "the same figures, to the last digit, and the same plan");

            // The session goes on, its model is changed, and it is saved again: another file, another experiment.
            Assertions::require(conductor->restart(ModelKind::Linear).has_value(), "the model must be changed");
            for (int step = 0; step < 5; ++step) {
                Assertions::assertTrue(beat(*conductor), "a step of the second session");
            }
            const auto changed = conductor->experimentNow();
            Assertions::require(changed.has_value(), "the changed session must give its experiment: {}", changed ? "" : changed.error().message);
            Assertions::assertTrue(valueOf(*changed, "--model") == "linear" && valueOf(*changed, "--frames") == "5" && changed->measured->frames == 5, "it is that of the session as it now stands");
            const auto savedAgain = saveExperimentNumbered(file.path(), *changed);
            Assertions::require(savedAgain.has_value() && *savedAgain == second, "saved again, it goes to the next name: {}", savedAgain ? savedAgain->string() : savedAgain.error().message);
            Assertions::assertTrue(readExperiment(file.path())->measured == experiment->measured && readExperiment(second)->measured == changed->measured,
                                   "and the first is left as it was");
            std::filesystem::remove(second);

            // A session that was not told its experiment would be saved hashed nothing, and gives none.
            Options untold = options;
            untold.saveExperiment.clear();
            const auto other = conducting(untold);
            Assertions::require(other != nullptr && beat(*other), "a session that runs");
            Assertions::assertTrue(!other->experimentNow().has_value(), "a session that was not told gives no experiment");
        })
        .Execute();
}};

const speclab::Register beats{"A conducted session runs beat by beat, pauses, and steps once when asked", "app,integration", [] {
    return speclab::Test("APP-COND-001")
        .Then("a beat is a step while it runs, nothing while it is paused unless one step was asked, and nothing once its frames are run", [] {
            Options options;
            options.frames = 8;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Conducted state = conductor->state();
            Assertions::assertTrue(state.kind == ModelKind::Persistence && state.steps == 0 && !state.paused && !state.over && state.starts == 1 &&
                                       state.errors.empty(),
                                   "a session that was just made has run nothing");
            Assertions::assertTrue(beat(*conductor) && beat(*conductor) && beat(*conductor), "three beats are three steps");
            state = conductor->state();
            Assertions::assertEqual(3U, state.steps);
            // Persistence predicts from the second frame on.
            Assertions::assertEqual(2U, state.statistics.scoredFrames);
            Assertions::assertEqual(2U, state.errors.size());
            Assertions::assertTrue(static_cast<double>(state.errors.back()) == static_cast<double>(static_cast<float>(state.statistics.lastSquaredError)),
                                   "the last error kept is the error of the last step");

            conductor->pause(true);
            Assertions::assertTrue(!beat(*conductor) && !beat(*conductor), "a paused session does nothing at a beat");
            Assertions::assertEqual(3U, conductor->state().steps);
            conductor->stepOnce();
            Assertions::assertTrue(beat(*conductor), "one step was asked: the next beat runs it");
            Assertions::assertTrue(!beat(*conductor), "and only it");
            Assertions::assertEqual(4U, conductor->state().steps);
            conductor->stepOnce();
            conductor->pause(false);
            Assertions::assertTrue(beat(*conductor), "a session that runs again runs");
            Assertions::assertEqual(5U, conductor->state().steps);
            conductor->stepOnce(); // of a session that is not paused: nothing to ask
            int ran = 0;
            while (beat(*conductor)) {
                ++ran;
            }
            state = conductor->state();
            Assertions::assertEqual(3, ran);
            Assertions::assertTrue(state.over && state.stopped.empty() && state.steps == 8, "its eight frames are run, and nothing failed");
            Assertions::assertEqual(7U, state.errors.size());
            Assertions::assertTrue(!beat(*conductor), "a session that is over does nothing");

            // What it shows is drawn by the card it names.
            const auto pixels = conductor->pixels(View::Session, 3 * 128 + 4 * ShownSession::gap, 128 + 2 * ShownSession::gap);
            Assertions::require(pixels.has_value(), "the scene must be drawn: {}", pixels ? "" : pixels.error().message);
            Assertions::assertEqual(pixels->size(), conductor->bytesBroughtBackToDraw());
            Assertions::assertEqual(3U, conductor->captions(View::Session, 800, 300).size());
            if (const auto formats = conductor->card()->exportFormats(); formats) {
                const auto probe = conductor->probe(formats->front());
                Assertions::require(probe.has_value(), "the probe must be handed over: {}", probe ? "" : probe.error().message);
                Assertions::assertTrue(probe->by == conductor->card() && probe->image.width == 64, "the probe says who drew it");
                probe->by->releaseImage(probe->image.ticket);
            }
            const auto summary = conductor->finish();
            Assertions::require(summary.has_value() && summary->contains("frames      8 observed, 7 scored"), "the summary is the session's: {}",
                                summary ? *summary : summary.error().message);
        })
        .Execute();
}};

const speclab::Register restarts{"A conducted session is started again, with the same model or another", "app,integration", [] {
    return speclab::Test("APP-COND-002")
        .Then("it starts from its first frame with its figures at nothing, a learned model is made from what was prepared, and a restart that cannot be made leaves the session as it was", [] {
            Options options;
            options.weights = weights;
            options.backend = BackendKind::Vulkan;
            options.frames = 0;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Assertions::assertTrue(conductor->offered() == std::vector{ModelKind::Persistence, ModelKind::Linear, ModelKind::Filter, ModelKind::Recent, ModelKind::Learned},
                                   "with weights the learned model can be chosen; shifted persistence needs a source that says how far a pixel is");
            Assertions::assertTrue(beat(*conductor), "the first frame");
            const auto firstFrame = conductor->pixels(View::Source, 128 + 2 * ShownSession::gap, 128 + 2 * ShownSession::gap);
            Assertions::require(firstFrame.has_value(), "the first frame must be drawn");
            for (int i = 0; i < 4; ++i) {
                Assertions::assertTrue(beat(*conductor), "the session runs");
            }
            const std::string persistence = conductor->state().model;
            const auto later = conductor->pixels(View::Source, 128 + 2 * ShownSession::gap, 128 + 2 * ShownSession::gap);
            Assertions::assertTrue(later.has_value() && *later != *firstFrame, "the stream moved on");

            // Again, with the same model: a new session on the same stream.
            conductor->pause(true);
            Assertions::require(conductor->restart().has_value(), "the session must start again");
            Conducted state = conductor->state();
            Assertions::assertTrue(state.kind == ModelKind::Persistence && state.model == persistence && state.steps == 0 && state.errors.empty() &&
                                       state.statistics.frames == 0 && state.starts == 2 && !state.over,
                                   "its figures are at nothing");
            Assertions::assertTrue(state.paused, "and it stays paused, as it was");
            conductor->stepOnce();
            Assertions::assertTrue(beat(*conductor), "one step of the new session");
            const auto again = conductor->pixels(View::Source, 128 + 2 * ShownSession::gap, 128 + 2 * ShownSession::gap);
            Assertions::assertTrue(again.has_value() && *again == *firstFrame, "the stream starts again from its first frame");
            conductor->pause(false);

            // With another model.
            Assertions::require(conductor->restart(ModelKind::Linear).has_value(), "the linear model must be chosen");
            Assertions::assertTrue(conductor->state().kind == ModelKind::Linear && conductor->state().model != persistence && conductor->state().starts == 3,
                                   "the model is the one chosen");
            Assertions::assertTrue(conductor->with().engine.empty(), "a reference predictor has no engine to tell of");

            // The learned model, on the card that draws: its prediction is drawn from where it is computed.
            const auto learned = conductor->restart(ModelKind::Learned);
            Assertions::require(learned.has_value(), "the learned model must be chosen: {}", learned ? "" : learned.error().message);
            for (int i = 0; i < 4; ++i) {
                Assertions::assertTrue(beat(*conductor), "the learned session runs");
            }
            state = conductor->state();
            Assertions::assertTrue(state.kind == ModelKind::Learned && state.statistics.scoredFrames == 2, "it predicts from the third frame on");
            Assertions::assertTrue(state.predictionOnAdapter, "its prediction is drawn from the card");
            const std::string engine = conductor->with().engine;
            Assertions::assertTrue(engine.contains("weights sha256 ") && engine.contains("engine      Vulkan backend on "), "the engine is told of");
            const auto card = conductor->card();
            if (const auto formats = card->exportFormats(); formats) {
                const auto handed = conductor->handOver(View::Session, 400, 200, formats->front());
                Assertions::require(handed.has_value(), "the scene must be handed over: {}", handed ? "" : handed.error().message);
                Assertions::assertTrue(handed->by == card, "an image says which backend must be told when it is no longer read");
                handed->by->releaseImage(handed->image.ticket);
            }
            // Again: made from what was prepared, on the same backend, with nothing read again.
            const std::uint64_t placedBefore = card->activity().bytesPlaced;
            Assertions::require(conductor->restart().has_value(), "the learned session must start again");
            Assertions::assertTrue(conductor->card() == card && conductor->with().engine == engine, "the same backend computes and draws");
            // The weights are placed again for the new model, and nothing else: no other backend was tried.
            Assertions::assertTrue(card->activity().bytesPlaced > placedBefore, "the new model has its weights on the card");
            Assertions::assertEqual(0U, conductor->state().steps);

            // A restart that cannot be made leaves the session as it is.
            Assertions::assertTrue(beat(*conductor), "a step of the session that runs");
            const auto refused = conductor->restart(ModelKind::Shift);
            Assertions::assertTrue(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument, "a model that is not offered is refused");
            Assertions::assertTrue(conductor->state().kind == ModelKind::Learned && conductor->state().steps == 1, "and the session goes on");
        })
        .Then("the simulated source offers shifted persistence, a session without weights does not offer the learned model, and a recorded session is not started again", [] {
            Options simulated;
            simulated.source = SourceKind::Simulated;
            if (const auto conductor = conducting(simulated)) {
                Assertions::assertTrue(conductor->offered() == std::vector{ModelKind::Persistence, ModelKind::Linear, ModelKind::Filter, ModelKind::Recent, ModelKind::Shift},
                                       "the simulated source says how far a pixel is");
                Assertions::assertTrue(conductor->restart(ModelKind::Shift).has_value() && conductor->state().kind == ModelKind::Shift,
                                       "shifted persistence is chosen");
                const auto refused = conductor->restart(ModelKind::Learned);
                Assertions::assertTrue(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument, "no weights, no learned model");
            }
            const TempFile recording{"conducted.wbrec"};
            Options recorded;
            recorded.record = recording.path();
            if (const auto conductor = conducting(recorded)) {
                Assertions::assertTrue(beat(*conductor), "a recorded session runs");
                const auto refused = conductor->restart();
                Assertions::assertTrue(!refused.has_value() && refused.error().code == ErrorCode::Unsupported,
                                       "a recorded session is not started again");
                Assertions::assertEqual(1U, conductor->state().steps);
                Assertions::assertTrue(conductor->finish().has_value(), "and it ends with its recording");
            }
        })
        .Execute();
}};

const speclab::Register undoesWhatWasChanged{"What was changed in a conducted session is undone, and made again", "app,integration", [] {
    return speclab::Test("APP-COND-004")
        .Then("each change is undone from the last to the first, and gives the figures the session had; what was undone is made again; starting again is no change; another change forgets what was undone; a session that cannot be made any more leaves the one that runs and stays to be undone; a session that is recorded is not changed", [] {
            const TempFile folder{"undone"};
            std::filesystem::create_directories(folder.path());
            const std::filesystem::path sixthHere = folder.path() / "sixth.safetensors";
            std::filesystem::copy_file(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors", sixthHere);
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = sixthHere;
            options.backend = BackendKind::Reference;
            options.recordAs = folder.path() / "undone.wbrec";
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            const auto errorAfter = [&](int steps) {
                for (int i = 0; i < steps; ++i) {
                    Assertions::require(beat(*conductor), "the session runs");
                }
                return conductor->state().statistics.meanSquaredError;
            };
            const double learned = errorAfter(5);
            Assertions::assertTrue(conductor->changes().toUndo == 0 && conductor->changes().toRedo == 0 && !conductor->undo().has_value() && !conductor->redo().has_value(), "nothing was changed yet");
            Assertions::assertEqual(5U, conductor->state().steps);
            Assertions::assertTrue(conductor->restart().has_value() && conductor->changes().toUndo == 0, "to start again is no change");
            Assertions::require(conductor->restart(ModelKind::Persistence).has_value(), "a rule is chosen");
            const double persistence = errorAfter(5);
            Options other = conductor->assembled();
            other.scene = 3;
            Assertions::require(conductor->assemble(other).has_value(), "another scene");
            const double third = errorAfter(5);
            Assertions::require(conductor->compareWith(ModelKind::Linear).has_value(), "compared with another");
            auto changes = conductor->changes();
            Assertions::assertTrue(changes.toUndo == 3 && changes.undoes == "--compare linear becomes nothing" && changes.redoes.empty(), changes.undoes);

            Assertions::assertTrue(conductor->undo().has_value() && !conductor->comparedWith() && conductor->assembled().scene == 3 && errorAfter(5) == third, "no longer compared");
            Assertions::assertTrue(conductor->undo().has_value() && conductor->assembled().scene == 0 && errorAfter(5) == persistence, "the scene before");
            changes = conductor->changes();
            Assertions::assertTrue(changes.toUndo == 1 && changes.toRedo == 2 && changes.redoes == "nothing becomes --scene 3" && changes.undoes.contains("--model persistence becomes --model learned") && changes.undoes.contains("--weights sixth.safetensors"),
                                   changes.undoes);
            Assertions::assertTrue(conductor->redo().has_value() && conductor->assembled().scene == 3 && errorAfter(5) == third && conductor->undo().has_value(), "made again, and undone again");

            // Its weights are gone: the learned session cannot be made, and the one that runs goes on.
            const std::filesystem::path aside = folder.path() / "aside";
            std::filesystem::rename(sixthHere, aside);
            const double before = errorAfter(2);
            Assertions::assertTrue(!conductor->undo().has_value() && conductor->state().statistics.meanSquaredError == before && conductor->state().kind == ModelKind::Persistence && conductor->changes().toUndo == 1, "a session that cannot be made leaves the one that runs");
            std::filesystem::rename(aside, sixthHere);
            Assertions::assertTrue(conductor->undo().has_value() && conductor->state().kind == ModelKind::Learned && errorAfter(5) == learned, "and is made once it can be");
            Assertions::assertTrue(conductor->changes().toUndo == 0 && conductor->changes().toRedo == 3, "all is undone");

            Assertions::require(conductor->restart(ModelKind::Linear).has_value(), "another change");
            Assertions::assertTrue(conductor->changes().toUndo == 1 && conductor->changes().toRedo == 0, "forgets what was undone");
            Assertions::require(conductor->startRecording().has_value(), "a recording is started");
            const auto refused = conductor->undo();
            Assertions::assertTrue(!refused.has_value() && refused.error().code == ErrorCode::Unsupported && conductor->state().kind == ModelKind::Linear, "a session that is recorded is not changed");
            Assertions::assertTrue(beat(*conductor) && conductor->endRecording().has_value() && conductor->undo().has_value(), "and is once its recording ended");
        })
        .Then("the plan that says who computes the learned model is part of what a session is made of: another plan is a change, and is undone", [] {
            const TempFile folder{"undone-plans"};
            std::filesystem::create_directories(folder.path());
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = weights;
            // Two plans of one model, as two experiments would hold them.
            std::array<std::string, 2> plans;
            for (std::size_t at = 0; at < plans.size(); ++at) {
                Options kept = options;
                kept.bricks = at == 0 ? std::array{BackendKind::Reference, BackendKind::Half, BackendKind::Half} : std::array{BackendKind::Reference, BackendKind::Reference, BackendKind::Half};
                kept.savePlan = folder.path() / std::format("{}.wbplan", at);
                if (!prepareRun(kept, nullptr)) {
                    return; // a backend this processor does not have
                }
                std::ifstream file{kept.savePlan};
                plans[at].assign(std::istreambuf_iterator<char>{file}, {});
            }
            Assertions::require(!plans[0].empty() && plans[0] != plans[1], "two plans");
            options.modelPlanText = plans[0];
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            const auto placed = [&] { return conductor->bricksPlaced()->on; };
            const auto first = placed();
            Options other = conductor->assembled();
            other.modelPlanText = plans[1];
            Assertions::require(conductor->open(other).has_value(), "an experiment that differs by its plan alone is opened");
            Assertions::assertTrue(placed() != first && conductor->changes().toUndo == 1 && conductor->changes().undoes == "--model-plan of another experiment becomes --model-plan of another experiment", conductor->changes().undoes);
            Assertions::assertTrue(conductor->undo().has_value() && placed() == first && conductor->redo().has_value() && placed() != first, "undone, and made again");
        })
        .Execute();
}};

} // namespace
