// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for judging a model by what it is used for: the measure of a guide of the
//       simulated arm over several seeds, the comparison of two guides seed by seed, how a
//       training chooses its weights on both measures, and what the command line prints.

import std;
import speclab;
import worldbolt.core;
import worldbolt.models;
import worldbolt.robot;
import worldbolt.training;
import worldbolt.app.loop;
import worldbolt.app.train;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

const ModelMaker persistence = [](double) -> Result<std::unique_ptr<WorldModel>> { return std::make_unique<PersistenceModel>(); };
const ModelMaker linear = [](double) -> Result<std::unique_ptr<WorldModel>> { return std::make_unique<LinearExtrapolationModel>(); };

/// Whether this build has the simulator of the arm: without it nothing guides anything, and the
/// refusal is all there is to check.
bool hasTheArm() {
    const auto arm = ProbeHolder::create();
    Assertions::require(arm.has_value() || arm.error().code == ErrorCode::Unsupported, "only a build without the simulator refuses the arm");
    return arm.has_value();
}

const speclab::Register comparesSeedBySeed{"Two guides are compared seed by seed", "app,unit", [] {
    return speclab::Test("APP-LOOP-001")
        .Then("the difference of two guides is the mean of their differences run by run, with the standard error of that mean", [] {
            LoopMeasured first;
            LoopMeasured second;
            first.offsets = {1.0, 2.0, 3.0};
            second.offsets = {0.5, 1.5, 2.0};
            const LoopDifference apart = difference(first, second);
            // The differences are 0.5, 0.5 and 1: their mean is 2/3, their deviation 0.2887, and its error over three runs 1/6.
            Assertions::assertNear(2.0 / 3.0, apart.mean, 1e-12, "the mean of the differences");
            Assertions::assertNear(1.0 / 6.0, apart.standardError, 1e-12, "the standard error of that mean");
            // The same guide twice differs by nothing, however much its runs differ from each other.
            const LoopDifference none = difference(first, first);
            Assertions::assertTrue(none.mean == 0.0 && none.standardError == 0.0, "a guide does not differ from itself");
            first.offsets = {1.0};
            second.offsets = {0.75};
            const LoopDifference one = difference(first, second);
            Assertions::assertTrue(one.mean == 0.25 && one.standardError == 0.0, "one run gives a difference and no error to put on it");
            Assertions::assertTrue(difference({}, {}).mean == 0.0, "no run gives nothing");
        })
        .Then("a training chooses on both measures: a candidate counts only if it predicts better than both persistences, and then the one that guides best is kept", [] {
            const training::Measured predicts{.frames = 10, .learned = 0.0020, .persistence = 0.0040, .shifted = 0.0030};
            const training::Measured between{.frames = 10, .learned = 0.0035, .persistence = 0.0040, .shifted = 0.0030};
            const training::Measured equal{.frames = 10, .learned = 0.0030, .persistence = 0.0040, .shifted = 0.0030};
            Assertions::assertTrue(predictsBetterThanBothPersistences(predicts), "below both");
            Assertions::assertTrue(!predictsBetterThanBothPersistences(between), "below persistence and above shifted persistence is not enough");
            Assertions::assertTrue(!predictsBetterThanBothPersistences(equal), "nor is being equal to one of them");
            const double best = 0.00020;
            Assertions::assertTrue(chosenOver(predicts, 0.00030, nullptr), "the first that predicts is chosen, however it guides");
            Assertions::assertTrue(chosenOver(predicts, 0.00019, &best), "one that guides better is chosen over it");
            Assertions::assertTrue(!chosenOver(predicts, 0.00020, &best) && !chosenOver(predicts, 0.00021, &best), "one that guides as well or worse is not");
            Assertions::assertTrue(!chosenOver(between, 0.00001, &best) && !chosenOver(between, 0.00001, nullptr),
                                   "and one that does not predict is not chosen, however well it guides");
            // The candidates are compared on seeds the chosen one is not judged on, however many runs there are.
            Assertions::assertEqual(201U, firstComparisonSeed(101, 8).value_or(0));
            Assertions::assertEqual(201U, firstComparisonSeed(101, 100).value_or(0));
            Assertions::assertEqual(251U, firstComparisonSeed(101, 150).value_or(0));
            const std::uint64_t last = std::numeric_limits<std::uint64_t>::max();
            Assertions::assertTrue(!firstComparisonSeed(last - 50, 8).has_value() && !firstComparisonSeed(last - 250, 150).has_value(),
                                   "seeds that would pass the largest there is are refused");
            Assertions::assertTrue(firstComparisonSeed(last - 300, 150).has_value(), "and those that fit are not");
        })
        .Execute();
}};

const speclab::Register judgesAGuide{"A model is judged as the guide of the simulated arm, over several seeds", "app,integration", [] {
    return speclab::Test("APP-LOOP-002")
        .Then("each run is a seed, measured on the truth of the simulation; the result is the same on any number of threads; and a better guide shows as one", [] {
            if (!hasTheArm()) {
                const auto refused = measureLoop(persistence, {.runs = 1, .frames = 4});
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Unsupported, "without the simulator a guide cannot be judged");
                return;
            }
            const LoopConditions conditions{.firstSeed = 300, .runs = 3, .frames = 90, .workers = 3};
            const auto measured = measureLoop(persistence, conditions);
            Assertions::require(measured.has_value(), "persistence must be judged: {}", measured ? "" : measured.error().message);
            Assertions::assertEqual(3U, measured->offsets.size());
            Assertions::assertNear((measured->offsets[0] + measured->offsets[1] + measured->offsets[2]) / 3.0, measured->offset, 1e-15, "the offset is the mean of the runs");
            Assertions::assertTrue(measured->spread > 0.0 && measured->spread < measured->offset, "the runs differ, by less than what they measure");
            Assertions::assertTrue(measured->worst >= measured->offset && measured->imageError > 0.0 && measured->estimateError > 0.0, "the other figures are there");
            // Guided, the cavity stays within a fraction of a millimetre; the tissue drifts 4 mm.
            Assertions::assertTrue(measured->offset > 0.00005 && measured->offset < 0.0006, std::format("guided by persistence the cavity is {} m off centre", measured->offset));

            // The same on one thread, and a run alone is the run of its seed.
            LoopConditions alone = conditions;
            alone.workers = 1;
            const auto again = measureLoop(persistence, alone);
            Assertions::require(again.has_value(), "the same must be judged on one thread");
            Assertions::assertTrue(again->offsets == measured->offsets && again->worst == measured->worst, "the result does not depend on the threads");
            const auto second = measureLoop(persistence, {.firstSeed = 301, .runs = 1, .frames = 90});
            Assertions::require(second.has_value(), "one run must be judged");
            Assertions::assertTrue(second->offsets[0] == measured->offsets[1] && second->spread == 0.0, "the second run is the run of the second seed");

            // A worse guide shows as one, seed by seed: linear extrapolation doubles what it sees change.
            const auto worse = measureLoop(linear, conditions);
            Assertions::require(worse.has_value(), "linear extrapolation must be judged");
            const LoopDifference apart = difference(*worse, *measured);
            std::println("three runs of 90 frames: persistence {:.3f} mm, linear extrapolation {:.3f} mm: {:+.3f} mm, give or take {:.3f}", measured->offset * 1e3,
                         worse->offset * 1e3, apart.mean * 1e3, apart.standardError * 1e3);
            Assertions::assertTrue(apart.mean > 5.0 * apart.standardError && apart.mean > 0.0001, "linear extrapolation guides worse than persistence, beyond what a seed changes");
            // With no delay, the frame just acquired guides the arm: another measure, whatever the model.
            LoopConditions noDelay = conditions;
            noDelay.look = GuidanceFrame::Observed;
            const auto acquired = measureLoop(linear, noDelay);
            const auto acquiredToo = measureLoop(persistence, noDelay);
            Assertions::require(acquired.has_value() && acquiredToo.has_value(), "the guide with no delay must be judged");
            Assertions::assertTrue(acquired->offsets == acquiredToo->offsets && acquired->offsets != measured->offsets, "guided by the frame acquired, the model changes nothing");

            Assertions::assertTrue(!measureLoop(persistence, {.runs = 0}).has_value() && !measureLoop(persistence, {.frames = 0}).has_value(), "no run and no frame are refused");
            const ModelMaker broken = [](double) -> Result<std::unique_ptr<WorldModel>> { return fail(ErrorCode::Format, "no model"); };
            const auto failed = measureLoop(broken, conditions);
            Assertions::require(!failed.has_value() && failed.error().code == ErrorCode::Format, "a model that cannot be made stops the judging with its error");
        })
        .Then("the command line judges weights files beside the reference predictors", [] {
            const auto parse = [](std::initializer_list<std::string_view> arguments) { return parseTrainOptions(std::vector<std::string_view>{arguments}); };
            const auto options = parse({"--judge", "a.safetensors", "b.safetensors", "--loop-runs", "2", "--loop-seed", "400", "--loop-frames", "30", "--threads", "2"});
            Assertions::require(options.has_value(), "the command line must be understood: {}", options ? "" : options.error().message);
            Assertions::assertTrue(options->judge.size() == 2 && options->recordings.empty() && options->loopRuns == 2 && options->loopSeed == 400 &&
                                       options->loopFrames == 30,
                                   "the files after --judge are weights, and the conditions are read");
            Assertions::assertTrue(!parse({"--judge"}).has_value(), "nothing to judge");
            Assertions::assertTrue(!parse({"a.wbrec", "--judge", "w.safetensors"}).has_value(), "recordings and weights to judge together");
            Assertions::assertTrue(!parse({"--judge", "w.safetensors", "--output", "x.safetensors"}).has_value(), "judging writes nothing");
            Assertions::assertTrue(!parse({"--judge", "w.safetensors", "--loop-runs", "0"}).has_value(), "no run");
            const auto training = parse({"a.wbrec", "--validation", "v.wbrec", "--output", "w.safetensors", "--loop"});
            Assertions::require(training.has_value() && training->loop && training->judge.empty(), "--loop is an option of a training");

            // A file that is not a model is refused before any run, in any build.
            TrainOptions foreign;
            foreign.judge = {std::filesystem::path{WORLDBOLT_MODELS_DIR} / "README.md"};
            std::ostringstream unsaid;
            const auto refused = runJudging(foreign, unsaid);
            Assertions::require(!refused.has_value() && refused.error().message.contains("README.md") && unsaid.str().empty(),
                                "a file that is not weights is refused, and nothing is judged");
            if (!hasTheArm()) {
                return;
            }
            TrainOptions judging;
            judging.judge = {std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v4.safetensors"};
            judging.loopRuns = 2;
            judging.loopSeed = 400;
            judging.loopFrames = 45;
            judging.threads = 2;
            std::ostringstream said;
            const auto judged = runJudging(judging, said);
            Assertions::require(judged.has_value(), "the weights must be judged: {}", judged ? "" : judged.error().message);
            const std::string text = said.str();
            Assertions::assertTrue(text.contains("nothing real is moved") && text.contains("2 runs of 45 frames, seeds 400 to 401") &&
                                       text.contains("the truth of the simulation"),
                                   std::format("the conditions are said: {}", text));
            std::size_t lines = 0;
            for (const std::string_view guide : {"the frame just acquired, with no delay", "persistence  ", "shifted persistence", "linear extrapolation",
                                                 "patch-predictor-v4.safetensors"}) {
                lines += text.contains(std::format("  {}", guide)) ? 1U : 0U;
            }
            Assertions::assertEqual(5U, lines);
            Assertions::assertTrue(text.starts_with("terms       not stated by 1 of the 1 weights files\n"), "the terms of the weights come first (APP-TERMS-001)");
            Assertions::assertTrue(std::ranges::count(text, '\n') == 8 && text.contains("against persistence, give or take"), "one line a guide, each compared with persistence");
        })
        .Execute();
}};

const speclab::Register guidesTheSameInHalf{"Kept in 16-bit floats, a model guides the arm as it does in 32-bit floats", "app,integration", [] {
    return speclab::Test("APP-LOOP-004")
        .Then("over four seeds, version 5 with every tensor kept in 16-bit floats leaves the cavity within a thousandth of a millimetre of where the same weights leave it in 32-bit floats, and its runs are not the same runs", [] {
            if (!hasTheArm()) {
                return; // nothing guides anything in this build: APP-LOOP-002 covers the refusal
            }
            const auto path = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v5.safetensors";
            const auto single = makerOf(path);
            const auto half = makerOf(path, true);
            Assertions::require(single.has_value() && half.has_value(), "the committed weights must give models at both precisions");
            const LoopConditions conditions{.firstSeed = 121, .runs = 4, .frames = 240, .workers = std::max(1U, std::thread::hardware_concurrency())};
            const auto inSingle = measureLoop(*single, conditions);
            const auto inHalf = measureLoop(*half, conditions);
            Assertions::require(inSingle.has_value() && inHalf.has_value(), "both must be judged");
            const LoopDifference apart = difference(*inHalf, *inSingle);
            std::println("four runs of 240 frames, seeds 121 to 124: version 5 leaves the cavity {:.4f} mm off centre in 32-bit floats and {:.4f} mm kept in 16-bit floats: "
                         "{:+.5f} mm, give or take {:.5f}; image error {:.7f} and {:.7f}",
                         inSingle->offset * 1e3, inHalf->offset * 1e3, apart.mean * 1e3, apart.standardError * 1e3, inSingle->imageError, inHalf->imageError);
            Assertions::assertTrue(std::abs(apart.mean) < 1e-6, "the two precisions guide within a thousandth of a millimetre of each other");
            Assertions::assertTrue(inHalf->offsets != inSingle->offsets || inHalf->imageError != inSingle->imageError, "and are not the same computation: the precision changed something");
        })
        .Execute();
}};

const speclab::Register anticipatingDoesNotHelp{"Looking further ahead does not make these models better guides", "app,integration", [] {
    return speclab::Test("APP-LOOP-005")
        .Then("over four seeds, version 5 looking one frame further than the frame being acquired leaves the cavity farther from the centre than itself looking at that frame, beyond what a seed changes; and persistence, which predicts the same frame however far, is unchanged", [] {
            if (!hasTheArm()) {
                return; // nothing guides anything in this build: APP-LOOP-002 covers the refusal
            }
            const auto fifth = makerOf(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v5.safetensors");
            Assertions::require(fifth.has_value(), "the committed weights must give a model");
            LoopConditions conditions{.firstSeed = 131, .runs = 4, .frames = 240, .workers = std::max(1U, std::thread::hardware_concurrency())};
            LoopConditions further = conditions;
            further.ahead = 1;
            const auto atTheFrame = measureLoop(*fifth, conditions);
            const auto oneFurther = measureLoop(*fifth, further);
            Assertions::require(atTheFrame.has_value() && oneFurther.has_value(), "both must be judged");
            const LoopDifference apart = difference(*oneFurther, *atTheFrame);
            std::println("four runs of 240 frames, seeds 131 to 134: version 5 leaves the cavity {:.3f} mm off centre, and {:.3f} mm looking one frame further: {:+.3f} mm, give "
                         "or take {:.3f}",
                         atTheFrame->offset * 1e3, oneFurther->offset * 1e3, apart.mean * 1e3, apart.standardError * 1e3);
            Assertions::assertTrue(apart.mean > 2.0 * apart.standardError && apart.mean > 2e-5, "looking one frame further is worse, beyond what a seed changes");
            const auto still = measureLoop(persistence, conditions);
            const auto stillFurther = measureLoop(persistence, further);
            Assertions::require(still.has_value() && stillFurther.has_value(), "persistence must be judged both ways");
            Assertions::assertTrue(still->offsets == stillFurther->offsets, "a model that repeats its last frame guides the same however far it is asked to look");
        })
        .Execute();
}};

const speclab::Register judgesOnDrifts{"Guides are judged on several drifts, one after the other", "app,integration", [] {
    return speclab::Test("APP-LOOP-007")
        .Then("each drift is said with what each guide did on it, the same as when it is asked alone; an uneven drift has other cycles in each run; and a drift is asked of a judgement only", [] {
            const std::string weights = (std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v5.safetensors").string();
            const auto asked = [&](std::initializer_list<std::string_view> drifts) {
                std::vector<std::string_view> arguments{"--judge", weights, "--loop-runs", "2", "--loop-frames", "60"};
                for (const std::string_view drift : drifts) {
                    arguments.insert(arguments.end(), {"--drift", drift});
                }
                return parseTrainOptions(arguments);
            };
            const auto both = asked({"4:4", "3:2:uneven"});
            Assertions::require(both.has_value() && both->drifts.size() == 2 && both->drifts[1].pace == DriftPace::Uneven, "two drifts are read: {}", both ? "" : both.error().message);
            Assertions::assertTrue(!asked({"4"}).has_value() && !parseTrainOptions(std::vector<std::string_view>{"x.wbrec", "--validation", "v.wbrec", "--output", "o.safetensors", "--drift", "4:4"}).has_value(),
                                   "a drift that is not one, or without --judge, is refused");
            if (!hasTheArm()) {
                return; // nothing guides anything in this build: APP-LOOP-002 covers the refusal
            }
            const auto judged = [](const TrainOptions& options) {
                std::ostringstream out;
                const auto ran = runJudging(options, out);
                Assertions::require(ran.has_value(), "the guides must be judged: {}", ran ? "" : ran.error().message);
                return out.str();
            };
            const std::string together = judged(*both);
            const std::string alone = judged(*asked({"3:2:uneven"}));
            const auto fromJudged = [](const std::string& text) { return text.substr(text.rfind("judged      ")); };
            Assertions::assertTrue(together.contains("the tissue drifts 4.0 mm to each side in 4.0 s\n") && together.contains("the tissue drifts 3.0 mm to each side in 2.0 s, resting on one side, each cycle"), together);
            Assertions::assertEqual(fromJudged(alone), fromJudged(together));

            // Left where it is, the arm sees the drift itself: two runs of an uneven one do not see the same.
            LoopConditions conditions{.firstSeed = 5, .runs = 2, .frames = 120, .drift = both->drifts[1], .look = GuidanceFrame::Observed};
            const auto uneven = measureLoop(persistence, conditions);
            conditions.drift.pace = DriftPace::Resting;
            const auto resting = measureLoop(persistence, conditions);
            Assertions::require(uneven.has_value() && resting.has_value(), "both must be judged");
            Assertions::assertTrue(std::abs(uneven->offsets[0] - uneven->offsets[1]) > 3.0 * std::abs(resting->offsets[0] - resting->offsets[1]), "what a seed changes is the drift too");
        })
        .Execute();
}};

const speclab::Register learnsAnUnevenDrift{"A guide that learns how the tissue moves does better than a line where the drift is uneven and fast", "app,integration", [] {
    return speclab::Test("APP-LOOP-008")
        .Then("over four seeds, with shifted persistence two frames further, the cavity is nearer the centre by how it moved so far than along a line, beyond what a seed changes", [] {
            if (!hasTheArm()) {
                return; // nothing guides anything in this build: APP-LOOP-002 covers the refusal
            }
            const ModelMaker shifted = [](double column) -> Result<std::unique_ptr<WorldModel>> {
                auto model = ProbeShiftModel::create(column);
                if (!model) {
                    return std::unexpected(model.error());
                }
                return std::unique_ptr<WorldModel>{std::move(*model)};
            };
            LoopConditions conditions{.firstSeed = 131, .runs = 4, .frames = 240, .drift = {.amplitudeMetres = 0.004, .periodSeconds = 2.5, .pace = DriftPace::Uneven}, .ahead = 2,
                                      .by = Anticipation::Tracks, .workers = std::max(1U, std::thread::hardware_concurrency())};
            const auto line = measureLoop(shifted, conditions);
            conditions.by = Anticipation::Learns;
            const auto learned = measureLoop(shifted, conditions);
            Assertions::require(line.has_value() && learned.has_value(), "both must be judged");
            const LoopDifference apart = difference(*learned, *line);
            std::println("four runs of 240 frames, an uneven drift of 2.5 s, seeds 131 to 134: {:.3f} mm along a line, {:.3f} mm by how it moved so far: {:+.3f} mm, give or take {:.3f}", line->offset * 1e3,
                         learned->offset * 1e3, apart.mean * 1e3, apart.standardError * 1e3);
            Assertions::assertTrue(apart.mean < -2.0 * apart.standardError && apart.mean < -2e-5, "it is nearer, beyond what a seed changes");
        })
        .Execute();
}};

const speclab::Register comparesAtTheSameDistance{"A guide that looks further is compared with persistence that looks as far", "app,integration", [] {
    return speclab::Test("APP-LOOP-009")
        .Then("for each distance asked, what is printed of a guide is its difference, seed by seed, with persistence looking as far in the same way; persistence is not compared with itself, and nothing is said where persistence does not look further", [] {
            if (!hasTheArm()) {
                return; // nothing guides anything in this build: APP-LOOP-002 covers the refusal
            }
            const std::string weights = (std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v7.safetensors").string();
            const auto judged = [&](std::string_view by) {
                const auto options = parseTrainOptions(std::vector<std::string_view>{"--judge", weights, "--loop-runs", "3", "--loop-frames", "60", "--loop-seed", "41", "--anticipate", "1", "--anticipate", "3",
                                                                                     "--anticipate-by", by});
                Assertions::require(options.has_value(), "the options are read: {}", options ? "" : options.error().message);
                std::ostringstream out;
                const auto ran = runJudging(*options, out);
                Assertions::require(ran.has_value(), "the guides must be judged: {}", ran ? "" : ran.error().message);
                return out.str();
            };
            const std::string said = judged("learning");
            const auto count = [](std::string_view text, std::string_view part) {
                std::size_t found = 0;
                for (std::size_t at = text.find(part); at != std::string_view::npos; at = text.find(part, at + 1)) {
                    ++found;
                }
                return found;
            };
            constexpr std::string_view asFar = "against persistence looking as far";
            Assertions::assertEqual(std::size_t{6}, count(said, asFar)); // shifted persistence, linear extrapolation and version 7, at two distances
            Assertions::assertEqual(std::size_t{8}, count(said, "against itself looking"));

            const auto seventh = makerOf(weights);
            Assertions::require(seventh.has_value(), "the committed weights must give a model");
            for (const std::uint32_t frames : {1U, 3U}) {
                const LoopConditions conditions{.firstSeed = 41, .runs = 3, .frames = 60, .ahead = frames, .by = Anticipation::Learns, .workers = 3};
                const auto model = measureLoop(*seventh, conditions);
                const auto reference = measureLoop(persistence, conditions);
                Assertions::require(model.has_value() && reference.has_value(), "both must be measured");
                const LoopDifference apart = difference(*model, *reference);
                Assertions::assertTrue(said.contains(std::format("; {:+.3f} mm {}, give or take {:.3f}\n", apart.mean * 1e3, asFar, apart.standardError * 1e3)), said);
            }
            Assertions::assertEqual(std::size_t{0}, count(judged("moving"), asFar));
        })
        .Execute();
}};

const speclab::Register goesUnderTheFloor{"A guide that anticipates from where the arm is does better than the frame just acquired", "app,integration", [] {
    return speclab::Test("APP-LOOP-006")
        .Then("over four seeds, version 7 looking one frame further for a probe that stays, and shifted persistence followed along a line two frames further, each leave the cavity nearer the centre than guidance by the frame just acquired with no delay, beyond what a seed changes", [] {
            if (!hasTheArm()) {
                return; // nothing guides anything in this build: APP-LOOP-002 covers the refusal
            }
            const auto seventh = makerOf(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v7.safetensors");
            Assertions::require(seventh.has_value(), "the committed weights must give a model");
            const ModelMaker shifted = [](double column) -> Result<std::unique_ptr<WorldModel>> {
                auto model = ProbeShiftModel::create(column);
                if (!model) {
                    return std::unexpected(model.error());
                }
                return std::unique_ptr<WorldModel>{std::move(*model)};
            };
            const LoopConditions conditions{.firstSeed = 131, .runs = 4, .frames = 240, .workers = std::max(1U, std::thread::hardware_concurrency())};
            LoopConditions acquired = conditions;
            acquired.look = GuidanceFrame::Observed;
            LoopConditions stays = conditions;
            stays.ahead = 1;
            stays.by = Anticipation::Stays;
            LoopConditions line = conditions;
            line.ahead = 2;
            line.by = Anticipation::Tracks;
            const auto floor = measureLoop(persistence, acquired);
            const auto byStaying = measureLoop(*seventh, stays);
            const auto byLine = measureLoop(shifted, line);
            Assertions::require(floor.has_value() && byStaying.has_value() && byLine.has_value(), "the three must be judged");
            for (const auto& [name, measured] : {std::pair{"version 7, for a probe that stays", &*byStaying}, std::pair{"shifted persistence, along a line", &*byLine}}) {
                const LoopDifference apart = difference(*measured, *floor);
                std::println("four runs of 240 frames, seeds 131 to 134: the frame just acquired {:.3f} mm; {} {:.3f} mm: {:+.3f} mm, give or take {:.3f}", floor->offset * 1e3, name,
                             measured->offset * 1e3, apart.mean * 1e3, apart.standardError * 1e3);
                Assertions::assertTrue(apart.mean < -2.0 * apart.standardError && apart.mean < -2e-5, std::format("{} is nearer, beyond what a seed changes", name));
            }
        })
        .Execute();
}};

const speclab::Register chosenInTheLoop{"The version chosen in the loop guides the arm better than the version chosen on images", "app,integration", [] {
    return speclab::Test("APP-LOOP-003")
        .Then("over eight seeds no training or choice used, version 5 leaves the cavity nearer the centre than version 4 and than shifted persistence, and no farther than persistence beyond what a seed changes", [] {
            if (!hasTheArm()) {
                return; // nothing guides anything in this build: APP-LOOP-002 covers the refusal
            }
            const auto fifth = makerOf(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v5.safetensors");
            const auto fourth = makerOf(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v4.safetensors");
            Assertions::require(fifth.has_value() && fourth.has_value(), "the committed weights must give models");
            const LoopConditions conditions{.firstSeed = 109, .runs = 8, .frames = 240, .workers = std::max(1U, std::thread::hardware_concurrency())};
            const auto byPersistence = measureLoop(persistence, conditions);
            const auto byTheFifth = measureLoop(*fifth, conditions);
            const auto byTheFourth = measureLoop(*fourth, conditions);
            Assertions::require(byPersistence.has_value() && byTheFifth.has_value() && byTheFourth.has_value(), "the three guides must be judged");
            const LoopDifference againstPersistence = difference(*byTheFifth, *byPersistence);
            const LoopDifference againstTheFourth = difference(*byTheFifth, *byTheFourth);
            std::println("eight runs of 240 frames, seeds 109 to 116: persistence {:.3f} mm, v4 {:.3f} mm, v5 {:.3f} mm; v5 against persistence {:+.3f} mm give or "
                         "take {:.3f}, against v4 {:+.3f} mm give or take {:.3f}",
                         byPersistence->offset * 1e3, byTheFourth->offset * 1e3, byTheFifth->offset * 1e3, againstPersistence.mean * 1e3,
                         againstPersistence.standardError * 1e3, againstTheFourth.mean * 1e3, againstTheFourth.standardError * 1e3);
            Assertions::assertTrue(againstTheFourth.mean < -2.0 * againstTheFourth.standardError,
                                   "version 5 guides better than version 4, beyond what a seed changes: choosing in the loop changed the guide");
            Assertions::assertTrue(againstPersistence.mean < againstPersistence.standardError,
                                   "and it is not a worse guide than persistence beyond what a seed changes");
            Assertions::assertTrue(byTheFifth->imageError < byPersistence->imageError, "while it predicts the frames better than persistence");
            Assertions::assertTrue(byTheFifth->offset < 0.00025 && byTheFifth->notFound <= 16, "the cavity stays within a quarter of a millimetre, and in view");
        })
        .Execute();
}};

} // namespace
