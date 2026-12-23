// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the only file that includes WebFront. It registers the functions the page calls and
//       serves the page; everything it answers comes from the Backend it is given.
//
// Compiled without C++ modules: GCC 16.1 fails with an internal error on WebFront's dependencies
// when module support is on (ADR-004). Do not import anything here.

#include "InterfaceBridge.hpp"

#include <webfront/WebFront.hpp>

#include <iostream>
#include <mutex>
#include <string_view>
#include <tuple>

#include "WorkshopPage.hpp"

namespace worldbolt::app::bridge {

namespace {

// The order of the fields is the contract with app/ui/workshop.js.

/// name, modality, origin, provenance, width, height, frames per second, model, label of the learned model
using WireDescription = std::tuple<std::string, std::string, std::string, std::string, std::uint32_t, std::uint32_t, double,
                                   std::string, std::string>;

/// ok, error, more, sequence, has prediction, step error, mean error, scored, mean seconds to predict, observed,
/// predicted, error image
using WireStep = std::tuple<bool, std::string, bool, double, bool, double, double, double, double, std::vector<std::uint8_t>,
                            std::vector<std::uint8_t>, std::vector<std::uint8_t>>;

/// ok, error
using WireOutcome = std::tuple<bool, std::string>;

} // namespace

void serve(Backend& backend, bool openBrowser) {
    // The pages of every connected browser drive the same backend: one call at a time.
    std::mutex mutex;
    webfront::WebFront application;

    application.cppFunction("workshop.describe", [&]() -> WireDescription {
        const std::scoped_lock lock{mutex};
        Description d = backend.describe();
        return {std::move(d.name), std::move(d.modality), std::move(d.origin), std::move(d.provenance),
                d.width,           d.height,              d.framesPerSecond,   std::move(d.model),
                std::move(d.learned)};
    });

    application.cppFunction("workshop.step", [&]() -> WireStep {
        const std::scoped_lock lock{mutex};
        StepReply r = backend.step();
        return {r.ok,       std::move(r.error), r.more,                r.sequence,             r.hasPrediction,        r.stepError,
                r.meanError, r.scored,           r.meanPredictionSeconds, std::move(r.observed), std::move(r.predicted),
                std::move(r.errorImage)};
    });

    application.cppFunction("workshop.restart", [&](std::string model) -> WireOutcome {
        const std::scoped_lock lock{mutex};
        Outcome outcome = backend.restart(model);
        return {outcome.ok, std::move(outcome.error)};
    });

    application.onUIStarted([](webfront::WebFront::UI ui) {
        ui.addScript(workshopPage);
    });

    if (openBrowser) {
        application.show();
    } else {
        // 127.0.0.1 and not localhost: WebFront accepts the bridge of the page from the origin it
        // listens on, and refuses any other.
        std::cout << "worldbolt: interface served at http://127.0.0.1:" << application.port()
                  << "/index.html - stop with Ctrl-C" << std::endl;
        application.run();
    }
}

} // namespace worldbolt::app::bridge
