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
import worldbolt.app.run;
import worldbolt.app.probe;
import worldbolt.app.arm;
import worldbolt.app.card;
import worldbolt.sources.camera;
import worldbolt.arm;
import worldbolt.app.experiment;
import worldbolt.app.encoder;
import worldbolt.app.videoahead;
import worldbolt.app.videophase;
import worldbolt.app.encoderphase;
import worldbolt.app.eventsread;
import worldbolt.app.graphtext;
import worldbolt.robot;
import worldbolt.app.armdevices;

namespace worldbolt::app {
/// Defined in Interface.cpp when the build has an interface.
int runInterface(const Options& options);
/// Defined in SessionWindow.cpp when the build has the native window. `devices` are those that a real arm's screen may reach.
int runWindow(const Options& options, const WindowDevices& devices);
} // namespace worldbolt::app

namespace {

using namespace worldbolt;

int report(const Error& error) {
    std::println(std::cerr, "worldbolt: {}: {}", toString(error.code), error.message);
    return 1;
}

/// Reads a real arm, or says the moves it would be given. Nothing here moves one (ADR-025).
int runArm(const app::Options& options) {
    std::optional<ArmPlace> toward;
    if (options.armWouldGo) {
        const auto place = app::armPlaceNamed(*options.armWouldGo);
        if (!place) {
            return report(place.error());
        }
        toward = *place;
    }
    app::ArmReport said;
    if (options.readArm.empty()) {
        said = app::movesReport(ArmLimits::origin, "its origin", *toward);
    } else {
        auto link = openArm(options.readArm);
        if (!link) {
            return report(link.error());
        }
        said = app::armReport(options.readArm.string(), ArmReader{std::move(*link)}, toward);
    }
    std::print("{}", said.text);
    return said.stopped ? report(*said.stopped) : 0;
}

int runHeadless(const app::Options& options, const app::Experiment* experiment) {
    // A session that is to be saved as an experiment says what it reads before it runs, and again after.
    std::optional<app::Experiment> before;
    if (!options.saveExperiment.empty()) {
        if (const auto writable = app::givenBack(options); !writable) {
            return report(writable.error());
        }
        auto found = app::experimentOf(options);
        if (!found) {
            return report(found.error());
        }
        before = std::move(*found);
    }
    // With --events the engine is given a stream to tell what it does in; without, it tells nobody.
    auto run = app::prepareRun(options, options.events ? std::make_shared<EventStream>() : nullptr);
    if (!run) {
        return report(run.error());
    }
    if (const auto steps = app::drive(**run, options.frames); !steps) {
        return report(steps.error());
    }
    std::print("{}", app::summary(**run, options));
    const app::ExperimentMeasured measured = app::measuredOf((*run)->metrics.statistics(), (*run)->chosen.engine);
    if (experiment != nullptr) {
        // Run again from its file: are the figures those it was saved with?
        std::print("{}", app::compareWithSaved(options.experiment, *experiment, measured));
    }
    if (!options.saveExperiment.empty()) {
        // Saved with the backend that computed it, where it was left to choose.
        const auto experimentNow = app::experimentAfter(app::asComputed(options, **run), *before, measured,
                                                        (*run)->chosen.learned != nullptr ? std::string_view{(*run)->chosen.learned->weightsDigest()} : std::string_view{});
        if (!experimentNow) {
            return report(experimentNow.error());
        }
        if (const auto saved = app::saveExperiment(options.saveExperiment, *experimentNow); !saved) {
            return report(saved.error());
        }
        std::println("experiment  saved to {}, with what this session measured", options.saveExperiment.string());
    }
    // What the run gives back when it goes is still to be written to the file of its events, when it has one.
    if (const auto down = app::takeDown(std::move(*run)); !down) {
        return report(down.error());
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string_view> arguments;
    for (int i = 1; i < argc; ++i) {
        arguments.emplace_back(argv[i]);
    }
    // An experiment read from a file gives its options; the command line then says only how it is run.
    const auto read = worldbolt::app::optionsFromExperiment(arguments);
    if (!read) {
        std::println(std::cerr, "worldbolt: {}", read.error().message);
        return 2;
    }
    const auto options = *read ? worldbolt::Result<worldbolt::app::Options>{(*read)->options} : worldbolt::app::parseOptions(arguments);
    if (!options) {
        std::println(std::cerr, "worldbolt: {}\n\n{}", options.error().message, worldbolt::app::usage);
        return 2;
    }
    if (options->help) {
        std::print("{}", worldbolt::app::usage);
        return 0;
    }
    if (!options->view && (!options->readArm.empty() || options->armWouldGo)) {
        return runArm(*options);
    }
    if (!options->measureCard.empty()) {
        const auto camera = worldbolt::openCamera(options->measureCard);
        if (!camera) {
            return report(camera.error());
        }
        const auto measured = worldbolt::app::runCards(**camera, options->cardSide, static_cast<double>(options->cardSeconds), std::cin, std::cout);
        return measured ? 0 : report(measured.error());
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
    if (options->graph) {
        const auto report = worldbolt::app::graphReport(*options);
        if (!report) {
            std::println(std::cerr, "worldbolt: {}: {}", worldbolt::toString(report.error().code), report.error().message);
            return 1;
        }
        std::print("{}", *report);
        return 0;
    }
    if (!options->eventsRead.empty() && !options->view) {
        const auto report = worldbolt::app::eventsReadReport(options->eventsRead, options->eventsStep);
        if (!report) {
            std::println(std::cerr, "worldbolt: {}: {}", worldbolt::toString(report.error().code), report.error().message);
            return 1;
        }
        std::print("{}", *report);
        return 0;
    }
    if (!options->encoderInfo.empty()) {
        const auto byParts = options->encoderByParts ? std::optional{options->lane} : std::nullopt;
        const auto report =
            options->encoderPhase ? worldbolt::app::encoderPhaseReport(*options)
            : options->encoderVideo ? worldbolt::app::videoEncoderReport(options->encoderInfo, options->encoderHeads,
                                                                       {.frames = options->encoderVideo->first, .width = options->encoderVideo->second, .height = options->encoderVideo->second}, options->backend, options->adapter, byParts, options->encoderSplit)
            : !options->encoderPlan.empty() ? worldbolt::app::planReport(options->encoderInfo, options->encoderPlan, byParts)
                                           : worldbolt::app::encoderReport(options->encoderInfo, options->encoderHeads, options->backend, options->adapter, options->encoderSplit, options->encoderWithin,
                                                                           options->savePlan, byParts);
        if (!report) {
            std::println(std::cerr, "worldbolt: {}: {}", worldbolt::toString(report.error().code), report.error().message);
            return 1;
        }
        std::print("{}", *report);
        return 0;
    }
    if (!options->videoAhead.empty()) {
        const auto report = options->videoPhase ? worldbolt::app::videoPhaseReport(*options) : worldbolt::app::videoAheadReport(*options);
        if (!report) {
            std::println(std::cerr, "worldbolt: {}: {}", worldbolt::toString(report.error().code), report.error().message);
            return 1;
        }
        std::print("{}", *report);
        return 0;
    }
    if (options->probe) {
        const auto report = worldbolt::app::probeReport(options->probeRead, options->underLoad);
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
    if (options->view) {
#ifdef WORLDBOLT_HAS_WINDOW
        return worldbolt::app::runWindow(*options, {.opensCamera = worldbolt::openCamera, .plugged = [] { return worldbolt::app::pluggedDevices("/sys"); }});
#else
        std::println(std::cerr, "worldbolt: this build has no native window (it is built on Linux, with WORLDBOLT_BUILD_UI=ON); run without --view");
        return 2;
#endif
    }
    return runHeadless(*options, *read ? &(*read)->experiment : nullptr);
}
