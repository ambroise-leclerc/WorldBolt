// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: a session in the native window (`worldbolt --view`, ADR-017). A conductor runs the
//       session; this file gives it its beats, at the rate of its source, from a thread of its
//       own, and gives the window the scene of that session (SessionScene.hpp), which says what
//       there is to show and what the user can do. It knows the workshop's modules and the plain
//       types of NativeWindow.hpp; it does not know WebFront.

#include "NativeWindow.hpp"

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.sinks;
import worldbolt.compute.vulkan.backend;
import worldbolt.compute.measures;
import worldbolt.sources.camera;
import worldbolt.compute.tensor;
import worldbolt.card;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.compared;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.arm;
import worldbolt.app.arm;
import worldbolt.app.armed;
import worldbolt.app.cardwatch;
import worldbolt.app.cardguide;
import worldbolt.app.armguide;
import worldbolt.app.armdevices;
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
import worldbolt.app.train;
import worldbolt.app.trainingwatch;

#include "SessionScene.hpp"

namespace worldbolt::app {

int runWindow(const Options& options, const WindowDevices& devices) {
    // A run told again is read before anything is started: a file that is not one is said at once.
    std::optional<RunRead> run;
    if (!options.eventsRead.empty()) {
        auto read = readRun(options.eventsRead);
        if (read && options.eventsStep && *options.eventsStep > read->steps.size()) {
            read = fail(ErrorCode::InvalidArgument, std::format("'{}' has {} whole steps: there is no step {}", options.eventsRead.string(), read->steps.size(), *options.eventsStep));
        }
        if (!read) {
            std::println(std::cerr, "worldbolt: {}: {}", toString(read.error().code), read.error().message);
            return 1;
        }
        run = std::move(*read);
    }
    // A real arm beside the session (ADR-025). What cannot be read of its place asked for is said at once. The scene reads it when its view opens: a window that does not open leaves it alone.
    // The program that moves it is started only when a person arms it.
    struct Port {
        std::mutex mutex;
        std::filesystem::path path;
        [[nodiscard]] std::filesystem::path now() {
            const std::lock_guard lock{mutex};
            return path;
        }
    } port{.mutex = {}, .path = options.readArm}; // of the arm that was named, or chosen since
    std::optional<ArmedArm> armedArm;
    if (!options.armProgram.empty()) {
        armedArm.emplace(options.armRecord, [program = options.armProgram, &port] { return startArmProgram(program, port.now()); });
    }
    // Told of each image, it asks for a move while a person holds the control down (ADR-028). It outlives the cameras that tell it, that of `realArm` too.
    std::optional<ArmGuide> guide;
    if (armedArm) {
        guide.emplace(*armedArm);
    }
    std::optional<RealArm> realArm;
    if (!options.readArm.empty() || options.chooseArm) {
        std::optional<ArmPlace> toward;
        if (options.armWouldGo) {
            const auto place = armPlaceNamed(*options.armWouldGo);
            if (!place) {
                std::println(std::cerr, "worldbolt: {}: {}", toString(place.error().code), place.error().message);
                return 1;
            }
            toward = *place;
        }
        realArm.emplace(options.readArm.string(), toward, [&port]() -> Result<ArmReader> {
            auto link = openArm(port.now());
            if (!link) {
                return std::unexpected(link.error());
            }
            return ArmReader{std::move(*link)};
        }, armedArm ? &*armedArm : nullptr);
    }
    // It watches the arm and commands nothing (ADR-027).
    if (guide && realArm) {
        realArm->guidedBy(*guide);
    }
    const CardWatch::Sees sees = [&guide](const CardsSeen& cards, CardWatch::Clock::time_point at, double side) {
        if (guide) {
            guide->sees(cards, at, side);
        }
    };
    std::optional<CardWatch> cardWatch;
    if (!options.armCamera.empty()) {
        cardWatch.emplace(options.armCamera.string(), options.cardSide, [&devices, device = options.armCamera] { return devices.opensCamera(device); }, *armedArm, CardWatch::longestGap, sees);
        realArm->watchedBy(*cardWatch);
    }
    // The engine always tells what it does here: the window shows it.
    auto made = Conductor::create(options, std::make_shared<EventStream>());
    if (!made) {
        std::println(std::cerr, "worldbolt: {}: {}", toString(made.error().code), made.error().message);
        return 1;
    }
    Conductor& conductor = **made;
    const auto environment = [](const char* name) {
        const char* const value = std::getenv(name);
        return std::string{value != nullptr ? value : ""};
    };
    Places places{Places::defaultFile(environment("XDG_CONFIG_HOME"), environment("HOME"))};
    if (options.chooseArm) {
        realArm->chooses(devices.plugged,
                         [&](const ArmChoice& chosen) -> std::shared_ptr<const CardWatch> {
                             {
                                 const std::lock_guard lock{port.mutex};
                                 port.path = chosen.arm.path;
                             }
                             return chosen.camera.path.empty() ? nullptr
                                                               : std::make_shared<const CardWatch>(chosen.camera.path, *cardSideOf(chosen.side), [&devices, device = chosen.camera.path] { return devices.opensCamera(device); }, *armedArm, CardWatch::longestGap, sees);
                         },
                         choiceOf(places.of(SessionScene::chosenDevices)));
    }
    std::println("WorldBolt, a session in a native window (ADR-017). A research workshop: not a medical device.");

    // The machine is surveyed and its links measured now, before the session runs: at rest.
    std::optional<MachineView> machine;
    // A measure made on this machine in an earlier run, the same way, is used again: a link is measured once for a
    // machine, and again when the machine changed or when it is asked.
    compute::MeasureStore kept{compute::MeasureStore::defaultFile(environment("XDG_CACHE_HOME"), environment("HOME"))};
    if (!kept.note().empty()) {
        std::println("measures    {}", kept.note());
    }
    if (auto survey = surveyMachineForView(options.weights, &kept, options.measureAgain); survey) {
        std::println("machine     surveyed in {:.1f} s, {}: {} links measured at rest now, {} kept from earlier runs{}", survey->seconds, survey->when,
                     survey->measuredNow, survey->kept, survey->kept != 0 ? std::format(" ({})", kept.file().string()) : std::string{});
        if (options.underLoad) {
            surveyUnderLoad(*survey, 0, &kept, options.measureAgain);
            std::println("            {}", survey->loadThreads != 0
                                              ? std::format("and the links between memories while {} other threads compute: {} measured now, {} kept from earlier runs{}", survey->loadThreads,
                                                            survey->loadedNow, survey->loadedKept, survey->loadNote.empty() ? "" : "; not measured: " + survey->loadNote)
                                              : "under load: not measured: " + survey->loadNote);
        }
        if (survey->measuredNow != 0 || survey->loadedNow != 0) {
            if (const auto saved = kept.save(); !saved) {
                std::println("measures    not kept for the next run: {}", saved.error().message);
            }
        }
        machine.emplace(std::move(*survey), conductor.events());
    } else {
        std::println("machine     its view cannot be opened: {}", survey.error().message);
    }
    // A training the window can start and follow: the one worldbolt-train would run with the same recordings.
    std::optional<TrainingWatch> training;
    if (!options.trainOn.empty()) {
        TrainOptions asked;
        asked.recordings = options.trainOn;
        asked.validation = options.trainValidation;
        asked.output = options.trainOutput;
        asked.steps = options.trainSteps;
        asked.latentSteps = options.trainAhead;
        asked.actions = options.trainActions;
        asked.loop = options.trainLoop;
        asked.chooseOn = options.trainChooseOn;
        asked.keepCandidates = options.trainCandidates;
        asked.report = std::max<std::uint64_t>(1, options.trainSteps / 12);
        training.emplace(std::move(asked));
        std::println("training    {} recordings, {} steps, to be started from the window; its weights go to {}", options.trainOn.size(), options.trainSteps,
                     options.trainOutput.string());
    }
    SessionScene scene{conductor, places, machine ? &*machine : nullptr, options.detachSource, training ? &*training : nullptr, options.saveExperiment,
                       run ? &*run : nullptr, static_cast<std::size_t>(options.eventsStep.value_or(1) - 1), realArm ? &*realArm : nullptr};
    if (run) {
        std::println("run         {} whole steps read from {}, shown beside the session", run->steps.size(), run->file.string());
    }

    if (realArm) {
        std::println("real arm    {}: read once when its view opens, then when the window is asked. {}", options.chooseArm ? std::string{"to be chosen in the window"} : options.readArm.string(),
                     armedArm ? std::format("A PERSON CAN ARM IT in the window, which then starts {}; everything is kept in {}", options.armProgram.string(), options.armRecord.string())
                              : "It is not moved: this program has no command that moves it");
    }

    const StreamDescription stream = conductor.with().stream;
    std::println("source      {} ({}x{}, {}), data {}", stream.name, stream.geometry.width, stream.geometry.height, toString(stream.modality),
                 scene.origin());

    // The beats, at the rate of the source, until the window is closed.
    std::jthread beating{[&](const std::stop_token& stop) {
        const double rate = stream.framesPerSecond > 0.0 ? stream.framesPerSecond : 30.0;
        const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / rate));
        auto next = std::chrono::steady_clock::now();
        std::mutex sleeping;
        std::condition_variable_any woken;
        while (!stop.stop_requested()) {
            // A step that fails is told by the conductor to whoever asks where the session stands.
            static_cast<void>(conductor.tick());
            next += period;
            if (const auto now = std::chrono::steady_clock::now(); next < now) {
                next = now;
            }
            std::unique_lock lock{sleeping};
            woken.wait_until(lock, stop, next, [] { return false; });
        }
    }};

    const int status = window::run(scene, {.title = "WorldBolt",
                                           .heading = "a session, shown from the card",
                                           .seconds = static_cast<double>(options.closeAfter),
                                           .overlay = !options.beside,
                                           .report = options.events});
    if (armedArm) {
        armedArm->end("the window was closed"); // before anything else is taken down
        if (const ArmedShown arm = armedArm->shown(); arm.runs != 0) {
            std::println("real arm    armed {} times; the last run ended: {}{}", arm.runs, arm.stopped, arm.cutPower ? ". CUT ITS POWER: that it stopped is not known" : "");
        }
    }
    beating.request_stop();
    beating.join();
    if (training) {
        // A training still running when the window closes is stopped: nothing is written of it.
        const TrainingWatched::State left = training->watched().state;
        training->stop();
        const TrainingWatched ended = training->watched();
        if (left != TrainingWatched::State::Waiting) {
            std::print("{}", training->report());
            std::println("training    {}{}", toString(ended.state), ended.state == TrainingWatched::State::Failed ? std::format(": {}", ended.said) : std::string{});
        }
    }
    // The summary of the session that ran last, with what the engine published of it.
    const auto summary = conductor.finish();
    if (!summary) {
        std::println(std::cerr, "worldbolt: {}: {}", toString(summary.error().code), summary.error().message);
        return 1;
    }
    if (const std::uint64_t starts = conductor.state().starts; starts > 1) {
        std::println("started     {} times from the window: what follows is the last session", starts);
    }
    std::print("{}", *summary);
    if (const auto video = conductor.video(); video) {
        std::println("video       {}", !video->refused.empty() ? "not followed: " + video->refused
                                       : video->clips == 0     ? std::string{"no clip was followed: its view was closed, or not open for long enough"}
                                                               : std::format("{} clips followed by {} since the last start, by {}; {:.1f} s for the last", video->clips, video->file, video->computedBy, video->seconds));
        if (video->assembled) {
            std::println("{}", video->terms); // what limits the use of the weights that were used
        }
    }
    for (const Conductor::RecordingEnded& recording : conductor.recordingsEnded()) {
        std::println("recorded    {} frames from the window to {}", recording.frames, recording.file.string());
    }
    if (!options.saveExperiment.empty()) {
        const std::vector<std::filesystem::path> saved = scene.saved();
        if (saved.empty()) {
            std::println("experiment  not saved: the window was closed before its button was pressed");
        }
        for (const std::filesystem::path& file : saved) {
            std::println("experiment  saved from the window to {}", file.string());
        }
    }
    if (!options.experiment.empty()) {
        // A session of a window is paused, started again and given other models: what it measured is not what the
        // experiment was saved with, and is not compared with it.
        std::println("experiment  {}: shown in a window, where a session is started again and changed; its figures are compared with those it was saved with when "
                     "it is run without one",
                     options.experiment.string());
    }
    if (!options.eventsFile.empty()) {
        // Everything is taken down, which the engine publishes too, and the file is closed: a failure to write it is told.
        const auto ended = conductor.end();
        if (!ended) {
            std::println(std::cerr, "worldbolt: the events were not all written to {}: {}", options.eventsFile.string(), ended.error().message);
            return 1;
        }
        std::println("events      {} written to {}, those of {} and of what the window drew{}", ended->written, ended->file.string(),
                     ended->sessions == 1 ? std::string{"its session"} : std::format("the {} sessions started from it", ended->sessions),
                     ended->lost != 0 ? std::format("; {} were lost before they could be written", ended->lost) : std::string{});
    }
    return status;
}

} // namespace worldbolt::app
