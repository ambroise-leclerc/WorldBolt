// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for what says what the latents of a model hold: the straight line fitted from
//       rows of numbers to an angle, on cases whose answer is known, and the question asked of the
//       committed weights: can the phase of the cavity's cycle be told from their latents?

import std;
import speclab;
import worldbolt.core;
import worldbolt.models.learned;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;
import worldbolt.training;
import worldbolt.app.latents;
import worldbolt.app.train;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;

const speclab::Register fitsALine{"A straight line is fitted from rows of numbers to an angle", "app,unit", [] {
    return speclab::Test("APP-LATENT-001")
        .Then("rows that hold the angle give it back, rows that hold half of it give half, and rows that hold nothing give nothing", [] {
            training::Random random{3};
            std::vector<double> angles;
            std::vector<std::vector<double>> whole;
            std::vector<std::vector<double>> half;
            std::vector<std::vector<double>> nothing;
            for (int row = 0; row < 400; ++row) {
                const double angle = (2.0 * random.unit() - 1.0) * std::numbers::pi;
                angles.push_back(angle);
                // The sine and the cosine, each scaled and moved, among numbers that say nothing.
                whole.push_back({random.unit(), 40.0 + 3.0 * std::sin(angle), -7.0, 0.001 * std::cos(angle) - 5.0, random.unit()});
                half.push_back({random.unit(), 40.0 + 3.0 * std::sin(angle)});
                nothing.push_back({random.unit(), random.unit(), random.unit()});
            }
            const std::span<const std::vector<double>> allWhole{whole};
            const std::span<const double> allAngles{angles};
            const auto mean = [&](const std::vector<std::vector<double>>& rows) {
                const auto probe = AngleProbe::fit(std::span{rows}.first(300), allAngles.first(300));
                Assertions::require(probe.has_value(), "the line must be fitted: {}", probe ? "" : probe.error().message);
                double apart = 0.0;
                for (std::size_t row = 300; row < 400; ++row) {
                    apart += degreesApart(probe->told(rows[row]), angles[row]) / 100.0;
                }
                return apart;
            };
            const double fromWhole = mean(whole);
            const double fromHalf = mean(half);
            const double fromNothing = mean(nothing);
            std::println("a line to an angle: from its sine and cosine {:.2f} degrees, from its sine alone {:.1f}, from nothing {:.1f}", fromWhole, fromHalf, fromNothing);
            Assertions::assertTrue(fromWhole < 1.0, "rows that hold the angle give it back to a degree");
            // The sine alone says how high the angle is and not on which side: it is off by a quarter of a turn half of the time.
            Assertions::assertTrue(fromHalf > 30.0 && fromHalf < 60.0, "the sine alone leaves the angle half told");
            Assertions::assertTrue(fromNothing > 75.0 && fromNothing < 105.0, "rows that hold nothing are a quarter of a turn away on average");

            Assertions::assertNear(2.0, degreesApart(359.0 * std::numbers::pi / 180.0, std::numbers::pi / 180.0), 1e-9, "angles are compared around the turn");
            Assertions::assertNear(0.0, degreesApart(std::numbers::pi, -std::numbers::pi), 1e-9, "half a turn one way is half a turn the other");
            Assertions::assertNear(180.0, degreesApart(0.0, std::numbers::pi), 1e-9, "and nothing is further than half a turn");

            const std::vector<std::vector<double>> none;
            Assertions::assertTrue(!AngleProbe::fit(none, allAngles.first(0)).has_value(), "nothing to fit");
            Assertions::assertTrue(!AngleProbe::fit(allWhole.first(10), allAngles.first(9)).has_value(), "an angle missing for a row");
            std::vector<std::vector<double>> uneven{{1.0, 2.0}, {1.0}};
            Assertions::assertTrue(!AngleProbe::fit(uneven, allAngles.first(2)).has_value(), "rows of two lengths");
        })
        .Execute();
}};

const speclab::Register asksTheLatents{"The latents of a model are asked for the phase of the cavity's cycle", "app,integration", [] {
    return speclab::Test("APP-LATENT-002")
        .Then("from the latents of two frames, and from the latent predicted alone, the phase is told; from those of one frame it is not; and the pixels tell nearly as much", [] {
            const auto path = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v4.safetensors";
            auto read = compute::readSafetensors(path);
            Assertions::require(read.has_value(), "the committed weights must be readable");
            const auto weights = std::make_shared<const compute::WeightsFile>(std::move(*read));
            const auto backend = std::make_shared<const compute::ReferenceBackend>();
            const LearnedMaker maker = [weights, backend] { return PatchPredictor::create(*weights, backend); };
            const LatentConditions conditions{.fitRuns = 3, .testRuns = 2, .frames = 60, .workers = std::max(1U, std::thread::hardware_concurrency())};
            const auto measured = measureLatents(maker, conditions);
            Assertions::require(measured.has_value(), "the latents must be measured: {}", measured ? "" : measured.error().message);
            std::println("version 4, a line fitted on 3 runs of 60 frames and tried on 2: one frame {:.1f} degrees, two frames {:.1f}, the latent predicted {:.1f}; "
                         "the pixels of one frame {:.1f}, of two {:.1f}",
                         measured->oneFrame.degrees, measured->twoFrames.degrees, measured->predicted.degrees, measured->pixelsOne.degrees,
                         measured->pixelsTwo.degrees);
            Assertions::assertTrue(measured->fitted == 3 * 59 && measured->tested == 2 * 59, "a row for each frame that has one before it");
            Assertions::assertTrue(measured->oneFrame.features == 64 && measured->twoFrames.features == 128 && measured->predicted.features == 64 &&
                                       measured->pixelsOne.features == 64 && measured->pixelsTwo.features == 128,
                                   "the rows are a latent, two latents, a patch and two patches");
            Assertions::assertTrue(measured->twoFrames.degrees < 15.0, "two frames tell the phase to 15 degrees at least");
            Assertions::assertTrue(measured->predicted.degrees < 15.0, "and so does the latent predicted for the next frame, alone");
            Assertions::assertTrue(measured->oneFrame.degrees > 30.0 && measured->oneFrame.degrees < 70.0,
                                   "one frame says how large the cavity is and not whether it grows: its phase is half told");
            Assertions::assertTrue(measured->pixelsTwo.degrees < 20.0 && measured->pixelsOne.degrees > 30.0, "the pixels the latents are made from tell nearly as much");

            LatentConditions alone = conditions;
            alone.workers = 1;
            const auto again = measureLatents(maker, alone);
            Assertions::require(again.has_value(), "the same must be measured on one thread");
            Assertions::assertTrue(again->twoFrames.degrees == measured->twoFrames.degrees && again->predicted.degrees == measured->predicted.degrees,
                                   "the result does not depend on the threads");
            Assertions::assertTrue(!measureLatents(maker, {.fitRuns = 0}).has_value() && !measureLatents(maker, {.testRuns = 0}).has_value() &&
                                       !measureLatents(maker, {.frames = 3}).has_value(),
                                   "nothing to fit on, nothing to try on and runs too short are refused");
            // A line tried on runs it was fitted on would remember, not tell: seeds that overlap are refused.
            for (const LatentConditions& overlapping : {LatentConditions{.fitSeed = 1, .fitRuns = 6, .testSeed = 6, .testRuns = 2},
                                                        LatentConditions{.fitSeed = 101, .fitRuns = 2, .testSeed = 100, .testRuns = 2},
                                                        LatentConditions{.fitSeed = 5, .fitRuns = 1, .testSeed = 5, .testRuns = 1}}) {
                const auto refused = measureLatents(maker, overlapping);
                Assertions::require(!refused.has_value() && refused.error().message.contains("overlap"), "seeds that serve both to fit and to try are refused");
            }
            Assertions::assertTrue(!measureLatents(maker, {.fitSeed = std::numeric_limits<std::uint64_t>::max(), .fitRuns = 2}).has_value(),
                                   "seeds past the largest there is are refused");
        })
        .Then("the command line asks weights files, and refuses what is not one", [] {
            const auto parse = [](std::initializer_list<std::string_view> arguments) { return parseTrainOptions(std::vector<std::string_view>{arguments}); };
            const auto options = parse({"--latents", "a.safetensors", "b.safetensors"});
            Assertions::require(options.has_value() && options->latents.size() == 2 && options->judge.empty() && options->recordings.empty(),
                                "the files after --latents are weights");
            Assertions::assertTrue(!parse({"--latents"}).has_value(), "nothing to ask");
            Assertions::assertTrue(!parse({"--latents", "a.safetensors", "--judge", "b.safetensors"}).has_value(), "asking and judging together");
            Assertions::assertTrue(!parse({"a.wbrec", "--latents", "w.safetensors"}).has_value(), "recordings and weights to ask together");

            TrainOptions foreign;
            foreign.latents = {std::filesystem::path{WORLDBOLT_MODELS_DIR} / "README.md"};
            std::ostringstream unsaid;
            const auto refused = runAskingLatents(foreign, unsaid);
            Assertions::require(!refused.has_value() && refused.error().message.contains("README.md") && unsaid.str().empty(), "a file that is not weights is refused");

            TrainOptions asking;
            asking.latents = {std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v3.safetensors"};
            std::ostringstream said;
            const auto asked = runAskingLatents(asking, said, {.fitRuns = 2, .testRuns = 1, .frames = 40});
            Assertions::require(asked.has_value(), "the weights must be asked: {}", asked ? "" : asked.error().message);
            const std::string text = said.str();
            Assertions::assertTrue(text.contains("fitted on 2 runs of 40 frames") && text.contains("tried on 1 others") && text.contains("78 rows fitted, 39 tried") &&
                                       text.contains("a line that tells nothing is 90 degrees away") && text.contains("from its pixels, the mean patch of one frame") &&
                                       text.contains("patch-predictor-v3.safetensors") && text.contains("the latent predicted for the next frame"),
                                   std::format("what was asked and what was told are said: {}", text));
        })
        .Execute();
}};

const speclab::Register asksWhileTheProbeMoves{"The phase of the cavity's cycle is told from the latents while the probe moves", "app,integration", [] {
    return speclab::Test("APP-LATENT-003")
        .Then("from two frames and from the latent predicted alone, whether the model is told the motion or not; what it is told changes its latents, and a motion that is none is refused", [] {
            auto read = compute::readSafetensors(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors");
            Assertions::require(read.has_value(), "the committed weights must be readable");
            const auto weights = std::make_shared<const compute::WeightsFile>(std::move(*read));
            const auto backend = std::make_shared<const compute::ReferenceBackend>();
            const LearnedMaker maker = [weights, backend] { return PatchPredictor::create(*weights, backend); };
            LatentConditions conditions{.fitRuns = 3, .testRuns = 2, .frames = 60, .workers = std::max(1U, std::thread::hardware_concurrency()), .probeSweepMetres = 0.005};
            const auto told = measureLatents(maker, conditions);
            conditions.tellMotion = false;
            const auto untold = measureLatents(maker, conditions);
            conditions.probeSweepMetres = 0.0;
            const auto still = measureLatents(maker, conditions);
            Assertions::require(told.has_value() && untold.has_value() && still.has_value(), "the latents must be measured");
            for (const auto& [name, measured] : {std::pair{"told", &*told}, std::pair{"untold", &*untold}}) {
                std::println("version 6 while the probe goes 5 mm to each side, {}: one frame {:.1f} degrees, two frames {:.1f}, the latent predicted {:.1f}; the pixels of one frame {:.1f}, of two {:.1f}",
                             name, measured->oneFrame.degrees, measured->twoFrames.degrees, measured->predicted.degrees, measured->pixelsOne.degrees, measured->pixelsTwo.degrees);
                Assertions::assertTrue(measured->twoFrames.degrees < 15.0 && measured->predicted.degrees < 15.0, "two frames, and the latent predicted alone, tell the phase to 15 degrees at least");
                // Each run starts elsewhere in its cycle: a line that read where the probe is would not find the phase in one frame.
                Assertions::assertTrue(measured->oneFrame.degrees > 30.0, "one frame does not, wherever the probe is");
            }
            Assertions::assertTrue(told->predicted.degrees != untold->predicted.degrees && told->pixelsTwo.degrees == untold->pixelsTwo.degrees,
                                   "what the model is told changes its latents, and not the pixels");
            Assertions::assertTrue(still->pixelsTwo.degrees != untold->pixelsTwo.degrees, "a probe that moves gives other images than one that stays");
            conditions.probeSweepMetres = -0.005;
            Assertions::assertTrue(!measureLatents(maker, conditions).has_value(), "a negative distance is refused");
            conditions.probeSweepMetres = 0.005;
            conditions.probeSweepSeconds = 0.0;
            Assertions::assertTrue(!measureLatents(maker, conditions).has_value(), "and so is a motion that takes no time");
        })
        .Then("the command line asks it, once of a model that cannot be told, and refuses it elsewhere", [] {
            const auto parse = [](std::initializer_list<std::string_view> arguments) { return parseTrainOptions(std::vector<std::string_view>{arguments}); };
            const auto options = parse({"--latents", "a.safetensors", "--probe-sweep", "5:4"});
            Assertions::require(options.has_value() && options->latents.size() == 1 && options->latentsSweep.has_value(), "the motion goes with the weights to ask");
            Assertions::assertTrue(std::abs(options->latentsSweep->first - 0.005) < 1e-12 && options->latentsSweep->second == 4.0, "in millimetres, then seconds");
            for (const std::string_view wrong : {"5", "5:", ":4", "0:4", "-5:4", "5:0", "5:4s", "nan:4"}) {
                Assertions::assertTrue(!parse({"--latents", "a.safetensors", "--probe-sweep", wrong}).has_value(), std::format("'{}' is not a motion", wrong));
            }
            Assertions::assertTrue(!parse({"a.wbrec", "--validation", "b.wbrec", "--output", "w.safetensors", "--probe-sweep", "5:4"}).has_value(), "a training is not asked under a motion");

            TrainOptions asking;
            asking.latents = {std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v3.safetensors", std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors"};
            asking.latentsSweep = std::pair{0.005, 4.0};
            std::ostringstream said;
            const auto asked = runAskingLatents(asking, said, {.fitRuns = 2, .testRuns = 1, .frames = 40});
            Assertions::require(asked.has_value(), "the weights must be asked: {}", asked ? "" : asked.error().message);
            std::vector<std::string> starts;
            for (const auto line : std::views::split(said.str(), '\n')) {
                const std::string_view text{line};
                if (text.contains("the probe moves")) {
                    starts.emplace_back(text.substr(0, text.find("  the mean latent")));
                }
            }
            Assertions::require(starts.size() == 3 && starts[0].contains("the probe moves") && !starts[0].contains("told") && starts[1].contains("it is told") && starts[2].contains("untold"),
                                "version 3 is asked once, version 6 told and untold: {}", said.str());
            Assertions::assertTrue(said.str().contains("while the probe goes 5 mm to each side and back in 4 s"), "the motion is said");
        })
        .Execute();
}};

} // namespace
