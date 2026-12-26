// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for a whole run as the command line asks for it: a run that is told how its
//       probe moves records it, and the replay of that recording tells it again; and a run asked
//       for a file of its events writes what the engine published, as it was published.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.events.file;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.models;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.run;

#include "../TempFile.hpp"
#include "../sources/PngBytes.hpp"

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

const speclab::Register runsOnAMetaImage{"A session runs on a MetaImage file", "app,integration", [] {
    return speclab::Test("APP-MHA-001")
        .Then("the frames of the file are those of the session, a predictor is scored on them, and what the run prints names the format and what the data is", [] {
            const TempFile file{"loop.mha"};
            {
                // Six frames of 16 x 8, each a ramp that moves by one column: built here, byte by byte.
                std::ofstream written{file.path(), std::ios::binary};
                written << "ObjectType = Image\nNDims = 3\nDimSize = 16 8 6\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n";
                for (std::size_t frame = 0; frame < 6; ++frame) {
                    for (std::size_t y = 0; y < 8; ++y) {
                        for (std::size_t x = 0; x < 16; ++x) {
                            written.put(static_cast<char>(static_cast<unsigned char>(((x + frame) % 16) * 17)));
                        }
                    }
                }
                Assertions::require(written.good(), "the file must be written");
            }
            Options options;
            options.source = SourceKind::MetaImage;
            options.input = file.path();
            options.origin = Provenance::Synthetic;
            options.modality = Modality::Ultrasound;
            options.frames = 0;
            auto run = prepareRun(options, nullptr);
            Assertions::require(run.has_value(), "the run must be preparable: {}", run ? "" : run.error().message);
            const auto steps = drive(**run, 0);
            Assertions::require(steps.has_value() && *steps == 6, "the six frames of the file are run: {}", steps ? "" : steps.error().message);
            const auto statistics = (*run)->metrics.statistics();
            Assertions::assertTrue(statistics.frames == 6 && statistics.scoredFrames == 5, "persistence is scored from the second frame on");
            // A ramp of 16 levels of 1/15 moved by one column: 15 of 16 pixels change by 1/15, one by 1. Mean of the squares.
            Assertions::assertNear((15.0 * (1.0 / 15.0) * (1.0 / 15.0) + 1.0) / 16.0, statistics.meanSquaredError, 1e-6, "the error is that of a ramp moved by one column");
            const std::string text = summary(**run, options);
            Assertions::assertTrue(text.contains("MetaImage, frames as stored") && text.contains("16x8, ultrasound") && text.contains("synthetic"),
                                   std::format("the run names the format, the geometry and what the data is: {}", text));
        })
        .Execute();
}};

const speclab::Register pngSession{"A session runs on a folder of PNG images", "app,unit", [] {
    return speclab::Test("APP-PNG-001")
        .Then("the images are those of the session in the order of their names, a predictor is scored on them, and what the run prints names the format and what the data is", [] {
            const TempFile folder{"frames"};
            std::filesystem::create_directories(folder.path());
            // Twelve images of 16 x 8, each a ramp that moves by one column: "10" comes after "9".
            for (unsigned frame = 0; frame < 12; ++frame) {
                test::PngImageSpec image{.width = 16, .height = 8};
                for (unsigned i = 0; i < 16 * 8; ++i) {
                    image.samples.push_back((i % 16 + frame) % 16 * 17);
                }
                test::writePng(folder.path() / std::format("frame{}.png", frame), test::pngOf(image));
            }
            Options options;
            options.source = SourceKind::Png;
            options.input = folder.path();
            options.origin = Provenance::Synthetic;
            options.modality = Modality::Ultrasound;
            options.frames = 0;
            auto run = prepareRun(options, nullptr);
            Assertions::require(run.has_value(), "the run must be preparable: {}", run ? "" : run.error().message);
            const auto steps = drive(**run, 0);
            Assertions::require(steps.has_value() && *steps == 12, "the twelve images are run: {}", steps ? "" : steps.error().message);
            // As for the MetaImage file above. Out of order, two frames would differ by more than one column.
            Assertions::assertNear((15.0 * (1.0 / 15.0) * (1.0 / 15.0) + 1.0) / 16.0, (*run)->metrics.statistics().meanSquaredError, 1e-6, "the error is that of a ramp moved by one column");
            const std::string text = summary(**run, options);
            Assertions::assertTrue(text.contains("PNG images of a folder, in the order of their names") && text.contains("16x8, ultrasound") && text.contains("synthetic"),
                                   std::format("the run names the format, the geometry and what the data is: {}", text));
        })
        .Execute();
}};

const speclab::Register scenesStayWhole{"A scene is run with the pulsation it was drawn for, or one that keeps its cavity in the image", "app,unit", [] {
    return speclab::Test("APP-SCENE-001")
        .Then("a pulsation that takes the cavity of a scene out of the image is refused with the reason, and one that does not is taken", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 2;
            // Among the first scenes, one whose cavity is near an edge: whole as drawn, and not with half as much again.
            std::optional<std::uint64_t> near;
            for (std::uint64_t number = 1; number <= 200 && !near; ++number) {
                SimulatedUltrasoundConfig scene = sceneOf(number);
                scene.cavityPulsation = 0.5;
                if (!keepsItsCavityWhole(scene)) {
                    near = number;
                }
            }
            Assertions::require(near.has_value(), "one of the first two hundred scenes has its cavity near an edge");
            options.scene = *near;
            auto asDrawn = prepareRun(options, nullptr);
            Assertions::require(asDrawn.has_value(), "the scene as it was drawn must run: {}", asDrawn ? "" : asDrawn.error().message);
            Assertions::assertTrue(summary(**asDrawn, options).contains(std::format("scene       {}: a cavity of ", *near)), "and the run says which scene it is, in figures");
            options.pulsation = 0.5;
            const auto swollen = prepareRun(options, nullptr);
            Assertions::require(!swollen.has_value() && swollen.error().code == ErrorCode::InvalidArgument && swollen.error().message.contains("leaves the image"),
                                "a pulsation that takes the cavity out of the image is refused");
            options.pulsation = 0.0;
            Assertions::assertTrue(prepareRun(options, nullptr).has_value(), "tissue that stays in place keeps any cavity whole");
            options.scene = 0;
            options.pulsation = 0.5;
            Assertions::assertTrue(prepareRun(options, nullptr).has_value(), "and the scene of today holds its cavity at the largest pulsation there is");
        })
        .Execute();
}};

const speclab::Register scenesHaveASecondCavity{"A scene is run with a second cavity when it is asked for, or refused when it has no room for one", "app,unit", [] {
    return speclab::Test("APP-SCENE-002")
        .Then("the stream and the run say that the scene has a second cavity that does not pulsate, with its figures; the frames are other frames than without it; a scene with no room for one is refused with the reason; and with another pulsation the second is still clear of the first", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 3;
            options.scene = 3;
            auto without = prepareRun(options, nullptr);
            Assertions::require(without.has_value() && drive(**without, 3).has_value(), "the scene without a second cavity must run");
            options.cavities = 2;
            auto with = prepareRun(options, nullptr);
            Assertions::require(with.has_value(), "the scene with a second cavity must be preparable: {}", with ? "" : with.error().message);
            Assertions::assertTrue((*with)->scene.source->description().name == "simulated ultrasound, linear pulse-echo model of a pulsating cavity, scene 3, with a second cavity that does not pulsate" &&
                                       (*with)->scene.source->description().provenance == Provenance::Simulated,
                                   "the stream says that it has a second cavity, and that its data is simulated");
            const std::string said = summary(**with, options);
            Assertions::assertTrue(said.contains("a second cavity of 3.3 mm of radius, +14.8 mm across and 32.0 mm deep at rest, which does not pulsate and is carried by the tissue") &&
                                       !summary(**without, options).contains("a second cavity"),
                                   "the run gives its figures, and says nothing of one where there is none");
            Assertions::require(drive(**with, 3).has_value(), "and it runs");
            Assertions::assertTrue((*with)->metrics.statistics().meanSquaredError != (*without)->metrics.statistics().meanSquaredError, "its frames are other frames than those without it");

            // The same two, the second with a cycle of its own.
            options.secondPulsates = true;
            auto both = prepareRun(options, nullptr);
            Assertions::require(both.has_value() && drive(**both, 3).has_value(), "a scene whose two cavities pulsate must run");
            Assertions::assertTrue((*both)->scene.source->description().name.ends_with("scene 3, with a second cavity that pulsates too") &&
                                       summary(**both, options).contains("a second cavity of 3.3 mm of radius, +14.8 mm across and 32.0 mm deep at rest, whose radius changes by") &&
                                       (*both)->metrics.statistics().meanSquaredError != (*with)->metrics.statistics().meanSquaredError,
                                   summary(**both, options));
            options.secondPulsates = false;

            // Among the first scenes, one with no room for a second cavity: it is refused, and says to take another.
            std::optional<std::uint64_t> full;
            for (std::uint64_t number = 1; number <= 200 && !full; ++number) {
                if (withCavities(sceneOf(number), 2).others.empty()) {
                    full = number;
                }
            }
            Assertions::require(full.has_value(), "one of the first two hundred scenes has no room for a second cavity");
            options.scene = *full;
            const auto refused = prepareRun(options, nullptr);
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument &&
                                    refused.error().message == std::format("scene {} has no room for a second cavity clear of its first: take another scene", *full),
                                "a scene with no room is refused with the reason");
            // With a larger pulsation, the second is drawn clear of the first at that pulsation.
            options.scene = 3;
            options.pulsation = 0.4;
            const auto config = simulatedConfig(options);
            Assertions::require(config.has_value(), "scene 3 keeps its cavity whole at a pulsation of 0.4: {}", config ? "" : config.error().message);
            const CarriedCavity& other = config->others.at(0);
            const double apart = std::hypot(other.lateralMetres - config->cavityLateralMetres, other.depthMetres - config->cavityDepthMetres);
            Assertions::assertTrue(apart >= config->cavityRadiusMetres * 1.4 + 2.0 * config->wallThicknessMetres + other.radiusMetres + 0.001 - 1e-12,
                                   "the second is clear of the first at its largest, with the pulsation that was asked");
            // More of them: a scene with room for them all is run, and one with room for some says how many.
            options.pulsation.reset();
            options.cavities = 4;
            std::optional<std::uint64_t> roomy;
            std::optional<std::uint64_t> tight;
            for (std::uint64_t number = 1; number <= 200 && !(roomy && tight); ++number) {
                const std::size_t found = withCavities(sceneOf(number), 4).others.size() + 1;
                if (found == 4 && !roomy) {
                    roomy = number;
                } else if (found == 3 && !tight) {
                    tight = number;
                }
            }
            Assertions::require(roomy && tight, "among two hundred scenes some have room for four cavities, and some for three");
            options.scene = *roomy;
            auto four = prepareRun(options, nullptr);
            Assertions::require(four.has_value() && drive(**four, 3).has_value(), "a scene of four cavities must run");
            const std::string all = summary(**four, options);
            Assertions::assertTrue((*four)->scene.source->description().name.ends_with(", with 3 other cavities that do not pulsate") && all.contains("; a second cavity of") &&
                                       all.contains("; a third cavity of") && all.contains("; a fourth cavity of"),
                                   all);
            options.scene = *tight;
            const auto fewer = simulatedConfig(options);
            Assertions::require(!fewer.has_value() && fewer.error().message == std::format("scene {} has room for 3 cavities clear of each other, not 4: take another scene, or fewer", *tight),
                                "a scene with room for three says so: {}", fewer ? "" : fewer.error().message);
        })
        .Execute();
}};

const speclab::Register writesItsEvents{"A run writes the events of the engine to a file", "app,integration", [] {
    return speclab::Test("APP-EVENTS-001")
        .Then("every event the stream published up to the end of the session is in the file, in its order, and replays to the same totals; and what the run prints says how many", [] {
            const TempFile file{"run.wbevents"};
            Options options;
            options.frames = 12;
            options.geometry = {32, 32};
            options.model = ModelKind::Learned;
            options.weights = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v3.safetensors";
            options.backend = BackendKind::Reference;
            options.eventsFile = file.path();
            auto run = prepareRun(options, nullptr);
            Assertions::require(run.has_value(), "the run must be preparable: {}", run ? "" : run.error().message);
            Assertions::require((*run)->events != nullptr && (*run)->eventsFile != nullptr, "a file of events gives the run a stream, asked for otherwise or not");
            const auto steps = drive(**run, options.frames);
            Assertions::require(steps.has_value() && *steps == 12, "the run must be driven to its end: {}", steps ? "" : steps.error().message);

            const auto read = readEvents(file.path());
            Assertions::require(read.has_value(), "the file must be read: {}", read ? "" : read.error().message);
            const EventsWriter& writer = (*run)->eventsFile->writer();
            Assertions::assertTrue(read->lost == 0 && writer.lost() == 0 && read->events.size() == writer.written() && !read->events.empty(), "nothing was lost");
            // The file holds the stream up to the end of the session: the first events of the stream, in their order.
            std::vector<Event> published = (*run)->events->from(0);
            Assertions::require(published.size() >= read->events.size(), "the stream published at least what was written");
            published.resize(read->events.size());
            Assertions::assertTrue(read->events == published, "the events are those the stream published, as it published them");
            const Totals totals = replay(read->events);
            // Twelve steps: each has its source, its sinks and its observation; the model predicts from its third frame on.
            const auto part = [&](std::string_view name) {
                const auto found = std::ranges::find_if(read->names, [&](const auto& entry) { return entry.second == name; });
                Assertions::require(found != read->names.end(), "the part '{}' has its name in the file", name);
                return totals.parts.at(found->first).times;
            };
            Assertions::assertTrue(part("source") == 12 && part("predict") == 10 && part("observe") == 12, "the parts of the twelve steps are there");
            Assertions::assertEqual(12U, part("sinks"));
            // The file is written between the steps, outside what the session measures: the run measures the same without it.
            Options unwritten = options;
            unwritten.eventsFile.clear();
            auto plain = prepareRun(unwritten, std::make_shared<EventStream>());
            Assertions::require(plain.has_value() && drive(**plain, unwritten.frames).has_value(), "the same run must be driven without a file");
            Assertions::assertEqual((*plain)->metrics.statistics().meanSquaredError, (*run)->metrics.statistics().meanSquaredError);
            Assertions::assertTrue((*plain)->events->published() == (*run)->events->published() && (*plain)->eventsFile == nullptr,
                                   "and its engine publishes as many events: writing them down adds none");
            std::uint64_t kernels = 0;
            for (const auto& [executor, done] : totals.executors) {
                kernels += done.kernels;
                Assertions::assertTrue(executor == 0 || read->names.contains(executor), "every executor has its name in the file");
            }
            Assertions::assertTrue(kernels >= 10 * 15, std::format("the kernels of ten predictions are there: {}", kernels));
            const std::string text = summary(**run, options);
            Assertions::assertTrue(text.contains(std::format("events      {} written to {} by the end of the session\n", writer.written(), file.path().string())),
                                   "the summary says how many events were written, and where");
            Assertions::assertTrue(!text.contains("published"), "and does not print the report of the events, which was not asked for");

            // When the run is taken down, what the engine gives back is written too: the file is then the whole stream.
            const std::size_t bySessionEnd = read->events.size();
            const std::shared_ptr<EventStream> stream = (*run)->events;
            Assertions::require(takeDown(std::move(*run)).has_value(), "the run must be taken down, and its file closed");
            const auto whole = readEvents(file.path());
            Assertions::require(whole.has_value(), "the file must be read once the run is gone: {}", whole ? "" : whole.error().message);
            std::println("events of a run of twelve steps: {} by the end of the session, {} once the run is taken down", bySessionEnd, whole->events.size());
            Assertions::assertTrue(whole->events.size() >= bySessionEnd && whole->events.size() == stream->published(), "nothing the stream published is missing");
            Assertions::assertTrue(whole->events == stream->from(0) && whole->lost == 0, "the file is the whole stream, in its order");
            const Totals atTheEnd = replay(whole->events);
            Assertions::assertTrue(atTheEnd == stream->totals(), "and replays to its totals");
        })
        .Execute();
}};

} // namespace
