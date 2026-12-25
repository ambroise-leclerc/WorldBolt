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
import worldbolt.app.encoder;
import worldbolt.robot;

namespace worldbolt::app {
/// Defined in Interface.cpp when the build has an interface.
int runInterface(const Options& options);
/// Defined in SessionWindow.cpp when the build has the native window.
int runWindow(const Options& options);
} // namespace worldbolt::app

namespace {

using namespace worldbolt;

int report(const Error& error) {
    std::println(std::cerr, "worldbolt: {}: {}", toString(error.code), error.message);
    return 1;
}

int runHeadless(const app::Options& options) {
    // With --events the engine is given a stream to tell what it does in; without, it tells nobody.
    auto run = app::prepareRun(options, options.events ? std::make_shared<EventStream>() : nullptr);
    if (!run) {
        return report(run.error());
    }
    if (const auto steps = app::drive(**run, options.frames); !steps) {
        return report(steps.error());
    }
    std::print("{}", app::summary(**run, options));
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
    if (!options->encoderInfo.empty()) {
        const auto report = worldbolt::app::encoderReport(options->encoderInfo, options->encoderHeads, options->backend, options->adapter);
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
    if (options->view) {
#ifdef WORLDBOLT_HAS_WINDOW
        return worldbolt::app::runWindow(*options);
#else
        std::println(std::cerr, "worldbolt: this build has no native window (it is built on Linux, with WORLDBOLT_BUILD_UI=ON); run without --view");
        return 2;
#endif
    }
    return runHeadless(*options);
}
