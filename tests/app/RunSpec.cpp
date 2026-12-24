// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for a whole run as the command line asks for it: a run that is told how its
//       probe moves records it, and the replay of that recording tells it again.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.run;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

/// The mean squared error of a run of the options, driven to its end.
double errorOf(const Options& options, bool* toldActions = nullptr, double* metresPerColumn = nullptr) {
    auto run = prepareRun(options, nullptr);
    Assertions::require(run.has_value(), "the run must be preparable: {}", run ? "" : run.error().message);
    if (toldActions != nullptr) {
        *toldActions = (*run)->scene.actions() != nullptr;
    }
    if (metresPerColumn != nullptr) {
        *metresPerColumn = (*run)->scene.metresPerColumn;
    }
    Session& session = *(*run)->session;
    Assertions::require(session.run(options.frames).has_value(), "the session must run");
    Assertions::require(session.finish().has_value(), "the session must finish");
    return (*run)->metrics.statistics().meanSquaredError;
}

const speclab::Register replayTellsItsActions{"A replayed recording tells again how the probe was moved", "app,integration", [] {
    return speclab::Test("APP-REPLAY-001")
        .Then("a model told the motion of the probe scores the same on a swept stream and on its recording, and a recording of a still probe tells nothing", [] {
            const TempFile file{"swept.wbrec"};
            Options live;
            live.source = SourceKind::Simulated;
            live.geometry = {64, 64};
            live.frames = 16;
            live.probeSweep = std::pair{0.005, 1.0};
            live.model = ModelKind::Shift;
            live.record = file.path();
            bool liveTold = false;
            const double liveError = errorOf(live, &liveTold);
            Assertions::assertTrue(liveTold, "a swept probe tells its motion");

            Options replay;
            replay.source = SourceKind::Replay;
            replay.input = file.path();
            replay.frames = 0;
            replay.model = ModelKind::Shift;
            bool replayTold = false;
            double column = 0.0;
            const double replayError = errorOf(replay, &replayTold, &column);
            Assertions::assertTrue(replayTold, "the recording tells the motion again");
            Assertions::assertNear(0.040 / 64.0, column, 1e-15, "and what a column covers, without which a motion in metres moves no image");
            Assertions::assertEqual(liveError, replayError);

            // The actions are what makes the figure: the same recording, with a model that is told nothing, scores worse.
            replay.model = ModelKind::Persistence;
            const double untold = errorOf(replay);
            Assertions::assertTrue(liveError < 0.9 * untold, std::format("told the motion, the error is lower: {} against {}", liveError, untold));

            // A probe that stays still tells nothing, and its recording says so.
            const TempFile still{"still.wbrec"};
            Options quiet;
            quiet.source = SourceKind::Simulated;
            quiet.geometry = {64, 64};
            quiet.frames = 4;
            quiet.record = still.path();
            bool quietTold = true;
            static_cast<void>(errorOf(quiet, &quietTold));
            Assertions::assertTrue(!quietTold, "a still probe tells no action");
            // Shifted persistence on it would be persistence under another name: the run is refused with the reason.
            Options misnamed;
            misnamed.source = SourceKind::Replay;
            misnamed.input = still.path();
            misnamed.model = ModelKind::Shift;
            const auto refused = prepareRun(misnamed, nullptr);
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Unsupported && refused.error().message.contains("does not tell how the probe moved"),
                                "a recording without actions refuses the model that needs them");
            auto reader = ReplaySource::open(still.path());
            Assertions::require(reader.has_value(), "the recording must open");
            Assertions::assertTrue(!(*reader)->carriesActions(), "its recording carries none");
            Assertions::assertNear(0.040 / 64.0, (*reader)->description().metresPerColumn, 1e-15, "but still says what a column covers");
        })
        .Execute();
}};

} // namespace
