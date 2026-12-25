// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for a training that is watched: that watching changes nothing of what it
//       writes, what it tells as it goes, how it is stopped; and its view, from a training whose
//       every figure is chosen.

import std;
import speclab;
import worldbolt.core;
import worldbolt.recording;
import worldbolt.sources;
import worldbolt.training;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.train;
import worldbolt.app.trainingwatch;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;
using Shape = compute::VulkanBackend::Shape;

/// A recording of 16 frames of the synthetic source at 32 x 32, and its frames.
std::vector<Frame> record(const std::filesystem::path& path, std::uint64_t seed) {
    auto source = SyntheticUltrasoundSource::create({.geometry = {32, 32}, .frameCount = 16, .seed = seed});
    Assertions::require(source.has_value(), "the synthetic source must be creatable");
    auto writer = RecordingWriter::create(path, (*source)->description(), false);
    Assertions::require(writer.has_value(), "the recording must be creatable");
    std::vector<Frame> frames;
    for (auto frame = (*source)->next(); frame; frame = (*source)->next()) {
        Assertions::require(writer->write(*frame, nullptr).has_value(), "a frame must be written");
        frames.push_back(std::move(*frame));
    }
    Assertions::require(writer->close().has_value(), "the recording must close");
    return frames;
}

std::vector<char> bytesOf(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    return {std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
}

const speclab::Register watchingChangesNothing{"A training that is watched writes the file it would have written unwatched", "app,integration", [] {
    return speclab::Test("APP-TRAINWATCH-001")
        .Then("the two files are the same bytes; what was watched is its steps, the means of its loss, its candidates and a sample of what went in; stopped, it writes nothing; and it never writes over a file", [] {
            const TempFile first{"first.wbrec"};
            const TempFile second{"second.wbrec"};
            const TempFile apart{"apart.wbrec"};
            const TempFile unwatched{"unwatched.safetensors"};
            const TempFile watchedFile{"watched.safetensors"};
            std::vector<Frame> frames = record(first.path(), 1);
            const std::vector<Frame> more = record(second.path(), 2);
            frames.insert(frames.end(), more.begin(), more.end());
            static_cast<void>(record(apart.path(), 3));

            TrainOptions options;
            options.recordings = {first.path(), second.path()};
            options.validation = apart.path();
            options.steps = 40;
            options.batch = 4;
            options.report = 10;
            options.threads = 2;
            options.output = unwatched.path();
            std::ostringstream said;
            Assertions::require(runTraining(options, said).has_value(), "the training must run unwatched");

            options.output = watchedFile.path();
            TrainingWatch watch{options};
            const TrainingWatched before = watch.watched();
            Assertions::assertTrue(before.state == TrainingWatched::State::Waiting && before.steps == 40 && before.step == 0 && before.losses.empty() &&
                                       before.candidates.empty(),
                                   "before it is started a training has done nothing");
            watch.start();
            watch.wait();
            const TrainingWatched watched = watch.watched();
            Assertions::require(watched.state == TrainingWatched::State::Written, "the watched training must end and write: {} {}", toString(watched.state), watched.said);
            Assertions::assertTrue(bytesOf(unwatched.path()) == bytesOf(watchedFile.path()) && !bytesOf(watchedFile.path()).empty(),
                                   "watched or not, the file is the same bytes");
            // What the trainer said is what it says unwatched, up to the time it took and the name of its file.
            const std::string report = watch.report();
            const std::string unwatchedReport = said.str();
            Assertions::assertTrue(report.contains("step     40  image loss") && report.contains("trained     in ") &&
                                       unwatchedReport.substr(0, unwatchedReport.find("trained     ")) == report.substr(0, report.find("trained     ")) &&
                                       report.contains(watchedFile.path().string()),
                                   "the report of a watched training is that of the trainer");

            Assertions::assertEqual(40U, watched.step);
            Assertions::assertTrue(watched.recordings == 2 && watched.frames == 32 && watched.validationFrames == 16 && watched.threads == 2 && watched.latentSteps == 1,
                                   "what it learns from is told");
            // 40 steps and 240 means kept at most: a mean for each step.
            Assertions::assertTrue(watched.lossesOver == 1 && watched.losses.size() == 40, "a mean of the loss for each run of steps");
            Assertions::assertNear(static_cast<double>(watched.losses.back()), watched.last.total(), 1e-6, "the last mean is the loss of the last step, when a mean is one step");
            Assertions::assertTrue(watched.losses.back() < watched.losses.front(), "the loss came down");
            Assertions::require(watched.candidates.size() == 4, "a candidate each ten steps");
            for (std::size_t index = 0; index < 4; ++index) {
                const CandidateWatched& candidate = watched.candidates[index];
                Assertions::assertTrue(candidate.step == 10 * (index + 1) && candidate.error > 0.0 && candidate.persistence > 0.0 &&
                                           candidate.shifted == candidate.persistence && !candidate.offsetMetres.has_value(),
                                       "a candidate is its step and its error beside the last frame's, which is its own shifted persistence where no motion is told");
                Assertions::assertEqual(watched.candidates.front().persistence, candidate.persistence);
            }
            // The file says the error of its last candidate.
            Assertions::assertTrue(report.contains(std::format("validation MSE {:.6f}", watched.candidates.back().error)), "the last candidate is the one the trainer printed");
            // The sample is three frames that follow each other in a recording, each patch by its mean.
            Assertions::require(watched.across == 4 && watched.sample[0].size() == 16 && watched.sample[1].size() == 16 && watched.sample[2].size() == 16,
                                "a frame of 32 x 32 is 4 x 4 patches of 8 x 8");
            bool found = false;
            for (std::size_t index = 1; index + 1 < frames.size() && !found; ++index) {
                found = meanOfPatches(frames[index - 1], 8) == watched.sample[0] && meanOfPatches(frames[index], 8) == watched.sample[1] &&
                        meanOfPatches(frames[index + 1], 8) == watched.sample[2];
            }
            Assertions::assertTrue(found, "the sample is three frames that follow each other in a recording it learns from");

            // The mean of a patch, by hand: a frame of two patches, the first all 0.25, the second half 0 and half 1.
            auto drawn = Frame::create({16, 8}, 0, Timestamp{});
            Assertions::require(drawn.has_value(), "the frame must be creatable");
            for (std::size_t y = 0; y < 8; ++y) {
                for (std::size_t x = 0; x < 16; ++x) {
                    drawn->pixels()[y * 16 + x] = x < 8 ? 0.25F : y < 4 ? 0.0F : 1.0F;
                }
            }
            Assertions::assertTrue(meanOfPatches(*drawn, 8) == std::vector<float>{0.25F, 0.5F}, "the mean of each patch, in the order of the rows");

            // Started again, it does not write over its file: it fails, and says why.
            watch.start();
            watch.wait();
            const TrainingWatched again = watch.watched();
            Assertions::assertTrue(again.state == TrainingWatched::State::Failed && again.said.contains("never written over") && again.step == 0,
                                   std::format("a file that exists is never written over: {} {}", toString(again.state), again.said));

            // Stopped, a training writes nothing.
            const TempFile neverWritten{"never.safetensors"};
            options.output = neverWritten.path();
            options.steps = 2'000'000;
            options.report = 1'000'000;
            TrainingWatch longOne{options};
            longOne.start();
            for (int waited = 0; waited < 2000 && longOne.watched().step < 3; ++waited) {
                std::this_thread::sleep_for(std::chrono::milliseconds{5});
            }
            // Asked to stop without waiting, it says it was asked until it has stopped.
            Assertions::assertTrue(!longOne.watched().stopAsked, "nothing asked it to stop yet");
            longOne.askToStop();
            const TrainingWatched asked = longOne.watched();
            Assertions::assertTrue(asked.stopAsked || asked.state == TrainingWatched::State::Stopped, "asked to stop, it says so until it has");
            longOne.stop();
            const TrainingWatched stopped = longOne.watched();
            Assertions::assertTrue(!stopped.stopAsked, "once stopped, nothing is pending");
            Assertions::assertTrue(stopped.state == TrainingWatched::State::Stopped && stopped.step >= 3 && stopped.step < stopped.steps, "it stops after a step");
            Assertions::assertTrue(!std::filesystem::exists(neverWritten.path()), "and writes nothing");
            Assertions::assertTrue(longOne.report().contains("stopped     at step"), "which the trainer says");
            // 2,000,000 steps and 240 means kept: each covers 8,334 steps, and none is complete yet.
            Assertions::assertTrue(stopped.lossesOver == 8334 && stopped.losses.size() == stopped.step / 8334, "a long training has each mean cover more steps");

            // A stop that comes with the last step, or after it and before the file: the state says what happened, and
            // the file is there when, and only when, the state says it was written. Followed by hand, to stop at a chosen
            // moment.
            options.steps = 6;
            options.report = 3;
            for (const bool atTheLastStep : {true, false}) {
                const TempFile late{atTheLastStep ? "stopped-at-the-last-step.safetensors" : "stopped-before-the-file.safetensors"};
                options.output = late.path();
                TrainingFollowed followed;
                followed.stepped = [&](const TrainingFollowed::Stepped& stepped) { return !(atTheLastStep && stepped.step == 6); };
                followed.mayWrite = [&] { return atTheLastStep; };
                std::ostringstream told;
                Assertions::require(runTraining(options, told, &followed).has_value(), "a training that is stopped has not failed");
                Assertions::assertTrue(!std::filesystem::exists(late.path()), "stopped at its last step, or after it before its file, a training writes nothing");
                Assertions::assertTrue(told.str().contains(atTheLastStep ? "stopped     at step 6 of 6" : "stopped     after its last step, before its file was created"),
                                       std::format("and says where it stopped: {}", told.str()));
            }

            // Judged in the loop of the simulated arm: each candidate comes with how it guides, beside the last frame on
            // the same runs. A build without the simulator fails the training with the reason, and writes nothing.
            {
                const TempFile judged{"judged.safetensors"};
                TrainOptions inTheLoop = options;
                inTheLoop.recordings = {first.path(), second.path()};
                inTheLoop.output = judged.path();
                inTheLoop.steps = 6;
                inTheLoop.report = 3;
                inTheLoop.loop = true;
                inTheLoop.loopRuns = 1;
                inTheLoop.loopFrames = 6;
                TrainingWatch guided{inTheLoop};
                Assertions::assertTrue(guided.watched().inTheLoop && !watch.watched().inTheLoop, "a training says whether it judges in the loop");
                guided.start();
                guided.wait();
                const TrainingWatched ended = guided.watched();
                if (ended.candidates.empty()) {
                    Assertions::assertTrue(ended.state == TrainingWatched::State::Failed && !ended.said.empty() && !std::filesystem::exists(judged.path()),
                                           std::format("without the simulator of the arm the training fails with the reason: {}", ended.said));
                } else {
                    Assertions::require(ended.candidates.size() == 2, "a candidate each three steps");
                    for (const CandidateWatched& candidate : ended.candidates) {
                        Assertions::assertTrue(candidate.offsetMetres.has_value() && candidate.persistenceOffsetMetres.has_value() && *candidate.offsetMetres >= 0.0 &&
                                                   *candidate.persistenceOffsetMetres == *ended.candidates.front().persistenceOffsetMetres,
                                               "a candidate comes with how it guides and how the last frame does, on the same runs");
                        const bool below = candidate.error < candidate.persistence && candidate.error < candidate.shifted;
                        Assertions::assertTrue(below || !candidate.best, "a candidate that is not below both persistences is never the best");
                    }
                    // Six steps teach nothing: whether a candidate was below both decides whether a file was written.
                    const bool any = std::ranges::any_of(ended.candidates, [](const CandidateWatched& candidate) { return candidate.best; });
                    Assertions::assertTrue((ended.state == TrainingWatched::State::Written) == any && std::filesystem::exists(judged.path()) == any,
                                           std::format("weights are written when, and only when, a candidate counted: {} {}", toString(ended.state), ended.said));
                }
            }

            // A recording that does not exist: the training fails and says which.
            options.recordings = {"/nonexistent/recording.wbrec"};
            options.steps = 10;
            TrainingWatch lost{options};
            lost.start();
            lost.wait();
            Assertions::assertTrue(lost.watched().state == TrainingWatched::State::Failed && !lost.watched().said.empty(), "a training that cannot read fails with the reason");
        })
        .Execute();
}};

/// The shapes of one colour and one kind.
std::vector<Shape> ofColour(const std::vector<Shape>& shapes, std::uint32_t colour, Shape::Kind kind) {
    std::vector<Shape> found;
    for (const Shape& shape : shapes) {
        if (shape.colour == colour && shape.kind == kind) {
            found.push_back(shape);
        }
    }
    return found;
}

const speclab::Register drawsATraining{"The view of a training draws its loss, its candidates beside the two persistences, and a sample", "app,unit", [] {
    return speclab::Test("APP-TRAINWATCH-002")
        .Then("each point is where its step and its value put it against the scale the words state; a candidate not below both persistences is marked; the sample is a square for each patch, of its mean; a view too small or a training not started says so", [] {
            TrainingWatched watched;
            watched.state = TrainingWatched::State::Training;
            watched.steps = 100;
            watched.step = 50;
            watched.recordings = 3;
            watched.frames = 600;
            watched.validationFrames = 200;
            watched.threads = 8;
            watched.seconds = 2.0;
            watched.lossesOver = 10;
            watched.losses = {0.8F, 0.4F, 0.2F, 0.2F, 0.1F};
            watched.last.image = 0.06;
            watched.last.latent = 0.04;
            for (const auto& [step, error] : {std::pair{20U, 0.009}, std::pair{40U, 0.0045}, std::pair{50U, 0.0015}}) {
                CandidateWatched candidate;
                candidate.step = step;
                candidate.error = error;
                candidate.persistence = 0.006;
                candidate.shifted = 0.003;
                watched.candidates.push_back(candidate);
            }
            watched.across = 2;
            watched.sample = {std::vector<float>{0.0F, 1.0F, 0.5F, 0.25F}, std::vector<float>{1.0F, 1.0F, 0.0F, 0.0F}, std::vector<float>{0.2F, 0.4F, 0.6F, 0.8F}};
            watched.output = "new.safetensors";
            const Area where{100.0F, 50.0F, 660.0F, 380.0F};
            const DeviceDrawing drawing = drawTraining(where, watched);
            for (const Shape& shape : drawing.shapes) {
                Assertions::assertTrue(std::min(shape.x0, shape.x1) >= where.x - 1.0F && std::max(shape.x0, shape.x1) <= where.x + where.width + 1.0F &&
                                           std::min(shape.y0, shape.y1) >= where.y - 1.0F && std::max(shape.y0, shape.y1) <= where.y + where.height + 1.0F,
                                       "every shape is in the area of the view");
            }
            for (const Caption& caption : drawing.captions) {
                Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 && caption.y + caption.height <= 1.0,
                                       std::format("the words '{}' are in the view", caption.text));
            }
            const auto says = [&](std::string_view text) {
                return std::ranges::any_of(drawing.captions, [&](const Caption& caption) { return caption.text.contains(text); });
            };
            Assertions::assertTrue(says("the loss of a batch, its mean over each 10 steps; top 0.800000, bottom 0"), "the scale of the loss is said: the largest mean shown");
            Assertions::assertTrue(says("top 0.009000, bottom 0") && says("white, the last frame 0.006000; blue, displaced as the probe moved 0.003000"),
                                   "the scale of the candidates and the two persistences are said");
            Assertions::assertTrue(says("step 50 of 100: training") && says("the frame before") && says("the last frame") && says("the next frame"),
                                   "how far the training is, and the three frames of the sample");

            // The loss: five means joined by four lines; each end is where its value puts it against the largest.
            const std::vector<Shape> loss = ofColour(drawing.shapes, TrainingColours::loss, Shape::Kind::Line);
            Assertions::require(loss.size() == 4, "five means are joined by four lines");
            // The frames of the two plots: the outlined boxes that are wider than a sample.
            std::vector<Shape> plots;
            for (const Shape& shape : drawing.shapes) {
                if (shape.colour == TrainingColours::frame && shape.outline > 1.0F) {
                    plots.push_back(shape);
                }
            }
            Assertions::require(plots.size() == 2, "two plots are framed");
            const Shape& lossPlot = plots[0].y0 < plots[1].y0 ? plots[0] : plots[1];
            const Shape& candidatesPlot = plots[0].y0 < plots[1].y0 ? plots[1] : plots[0];
            const float inner = 5.0F;
            const auto upOf = [&](const Shape& plot, float y) { return (plot.y1 - inner - y) / (plot.y1 - plot.y0 - 2.0F * inner); };
            const auto alongOf = [&](const Shape& plot, float x) { return (x - plot.x0 - inner) / (plot.x1 - plot.x0 - 2.0F * inner); };
            // The first mean, the largest, is at the top; the second at half of it; a mean stands at the middle of its steps.
            Assertions::assertNear(1.0, static_cast<double>(upOf(lossPlot, loss[0].y0)), 1e-4, "the largest mean is at the top of the plot");
            Assertions::assertNear(0.5, static_cast<double>(upOf(lossPlot, loss[0].y1)), 1e-4, "a mean of half of it is half way up");
            Assertions::assertNear(0.125, static_cast<double>(upOf(lossPlot, loss[3].y1)), 1e-4, "and the last, an eighth of it, an eighth of the way");
            Assertions::assertNear(0.05, static_cast<double>(alongOf(lossPlot, loss[0].x0)), 1e-4, "the mean of steps 1 to 10 stands at step 5 of 100");
            Assertions::assertNear(0.45, static_cast<double>(alongOf(lossPlot, loss[3].x1)), 1e-4, "that of steps 41 to 50 at step 45");

            // The candidates: a dot for each, red when it is not below both persistences, green when it is; and the two levels.
            std::vector<Shape> dots;
            for (const Shape& shape : drawing.shapes) {
                if (shape.kind == Shape::Kind::Box && shape.radius == 3.0F && (shape.colour == TrainingColours::candidate || shape.colour == TrainingColours::above)) {
                    dots.push_back(shape);
                }
            }
            Assertions::require(dots.size() == 3, "a dot for each candidate");
            Assertions::assertTrue(dots[0].colour == TrainingColours::above && dots[1].colour == TrainingColours::above && dots[2].colour == TrainingColours::candidate,
                                   "above one persistence or both it is marked; below both it is not");
            const auto middle = [](const Shape& dot) { return std::pair{0.5F * (dot.x0 + dot.x1), 0.5F * (dot.y0 + dot.y1)}; };
            Assertions::assertNear(1.0, static_cast<double>(upOf(candidatesPlot, middle(dots[0]).second)), 1e-4, "the largest error is at the top");
            Assertions::assertNear(0.5, static_cast<double>(upOf(candidatesPlot, middle(dots[1]).second)), 1e-4, "half of it half way up");
            Assertions::assertNear(1.0 / 6.0, static_cast<double>(upOf(candidatesPlot, middle(dots[2]).second)), 1e-4, "a sixth of it a sixth of the way");
            Assertions::assertNear(0.2, static_cast<double>(alongOf(candidatesPlot, middle(dots[0]).first)), 1e-4, "a candidate stands at its step");
            Assertions::assertNear(0.5, static_cast<double>(alongOf(candidatesPlot, middle(dots[2]).first)), 1e-4, "the last at step 50 of 100");
            const std::vector<Shape> still = ofColour(drawing.shapes, TrainingColours::persistence, Shape::Kind::Line);
            const std::vector<Shape> displaced = ofColour(drawing.shapes, TrainingColours::shifted, Shape::Kind::Line);
            Assertions::require(still.size() == 1 && displaced.size() == 1, "a level for each persistence");
            Assertions::assertNear(2.0 / 3.0, static_cast<double>(upOf(candidatesPlot, still[0].y0)), 1e-4, "the last frame's error at its height");
            Assertions::assertNear(1.0 / 3.0, static_cast<double>(upOf(candidatesPlot, displaced[0].y0)), 1e-4, "and the displaced frame's at its own");
            Assertions::assertTrue(still[0].y0 == still[0].y1 && alongOf(candidatesPlot, still[0].x0) < 0.001F && alongOf(candidatesPlot, still[0].x1) > 0.999F,
                                   "a level goes across the plot");

            // The sample: 3 frames of 2 x 2 patches, a square for each, of the grey of its mean.
            const auto grey = [](float mean) {
                const auto level = static_cast<std::uint32_t>(mean * 255.0F + 0.5F);
                return 0xFF000000U | (level << 16) | (level << 8) | level;
            };
            std::size_t squares = 0;
            for (const Shape& shape : drawing.shapes) {
                const std::uint32_t c = shape.colour;
                squares += shape.kind == Shape::Kind::Box && shape.outline == 0.0F && shape.radius == 0.0F && (c >> 24) == 0xFFU &&
                                   ((c >> 16) & 0xFFU) == ((c >> 8) & 0xFFU) && ((c >> 8) & 0xFFU) == (c & 0xFFU)
                               ? 1U
                               : 0U;
            }
            Assertions::assertEqual(12U, squares);
            Assertions::assertEqual(1U, ofColour(drawing.shapes, grey(0.25F), Shape::Kind::Box).size());
            Assertions::assertEqual(3U, ofColour(drawing.shapes, grey(1.0F), Shape::Kind::Box).size());
            // How far the training is: half of the foot.
            const std::vector<Shape> done = ofColour(drawing.shapes, TrainingColours::done, Shape::Kind::Box);
            Assertions::require(done.size() == 1, "what is done of the steps is drawn");
            Assertions::assertNear(0.5, static_cast<double>((done[0].x1 - done[0].x0) / (where.width - 28.0F)), 1e-4, "50 steps of 100 are half of the foot");

            // The lines that say more.
            const auto row = [&](std::string_view label) {
                const auto found = std::ranges::find_if(drawing.rows, [&](const auto& line) { return line.first == label; });
                return found != drawing.rows.end() ? found->second : std::string{};
            };
            TrainingWatched pending = watched;
            pending.stopAsked = true;
            Assertions::assertTrue(drawTraining(where, pending).rows.front().second == "training; asked to stop, which it does after what it is doing",
                                   "a training asked to stop says so until it has");
            Assertions::assertTrue(row("Training") == "training" && row("Learns from").contains("3 recordings, 600 frames") && row("Steps").contains("50 of 100") &&
                                       row("Steps").contains("40.0 ms a step on 8 threads"),
                                   std::format("the state, the data and the pace are said: {}", row("Steps")));
            Assertions::assertTrue(row("Loss of the last batch").starts_with("0.100000: 0.060000 on the next frame, 0.040000 on its latent"), "the loss of the last batch, and its parts");
            Assertions::assertTrue(row("Candidate of step 20").contains("error 0.009000") && row("Candidate of step 20").contains("not below both") &&
                                       row("Candidate of step 50").contains(": below both"),
                                   "each candidate is said beside the two persistences");
            Assertions::assertTrue(row("Weights").contains("to be written to new.safetensors"), "where the weights will go");

            // Trained several frames ahead and judged in the loop, the words say it.
            watched.latentSteps = 3;
            watched.last.ahead = 0.02;
            watched.inTheLoop = true;
            watched.candidates[0].offsetMetres = 0.000190; // the nearest, and not counted: its error is not below both persistences
            watched.candidates[0].persistenceOffsetMetres = 0.000208;
            watched.candidates.back().offsetMetres = 0.000201;
            watched.candidates.back().persistenceOffsetMetres = 0.000208;
            watched.candidates.back().best = true;
            const DeviceDrawing ahead = drawTraining(where, watched);
            // The best guide so far is ringed, around its dot; without the loop nothing was.
            // A ring is an outline of its colour: a white square of the sample is filled.
            const auto ringsOf = [](const DeviceDrawing& drawn) {
                std::vector<Shape> found;
                for (const Shape& shape : drawn.shapes) {
                    if (shape.kind == Shape::Kind::Box && shape.colour == TrainingColours::best && shape.outline > 0.0F) {
                        found.push_back(shape);
                    }
                }
                return found;
            };
            const std::vector<Shape> rings = ringsOf(ahead);
            Assertions::require(rings.size() == 1 && ringsOf(drawing).empty(), "one candidate is ringed, when candidates are judged in the loop");
            Assertions::assertNear(static_cast<double>(middle(dots[2]).first), static_cast<double>(0.5F * (rings[0].x0 + rings[0].x1)), 1e-3, "the ring is around the best guide");
            Assertions::assertNear(static_cast<double>(middle(dots[2]).second), static_cast<double>(0.5F * (rings[0].y0 + rings[0].y1)), 1e-3, "at its height too");
            Assertions::assertTrue(std::ranges::any_of(ahead.captions, [](const Caption& caption) { return caption.text.contains("ringed, the best guide of the simulated arm so far"); }) &&
                                       !says("ringed"),
                                   "and the words say what the ring is");
            const auto rowOf = [](const DeviceDrawing& drawn, std::string_view label) {
                const auto found = std::ranges::find_if(drawn.rows, [&](const auto& line) { return line.first == label; });
                return found != drawn.rows.end() ? found->second : std::string{};
            };
            // Chosen on recordings kept for it: the same ring, and words that say what it is there.
            TrainingWatched choosing = watched;
            choosing.unseen = 4;
            for (CandidateWatched& candidate : choosing.candidates) {
                candidate.offsetMetres.reset();
                candidate.persistenceOffsetMetres.reset();
                candidate.onUnseen = OnUnseen{.part = 0.9, .below = 3};
                candidate.best = candidate.step == 50;
            }
            const DeviceDrawing chosenOn = drawTraining(where, choosing);
            Assertions::assertTrue(ringsOf(chosenOn).size() == 1 && std::ranges::any_of(chosenOn.captions, [](const Caption& caption) { return caption.text.contains("ringed, the best so far on 4 others (0.9000 of persistence for the newest)"); }) &&
                                       rowOf(chosenOn, "Chosen").contains("over 4 recordings it does not learn from") &&
                                       rowOf(chosenOn, "Candidate of step 50").contains("on the 4 recordings it is chosen on, 0.9000 of the best persistence, below both on 3: the best so far among those below both") &&
                                       rowOf(chosenOn, "Candidate of step 20").ends_with(": not counted") && rowOf(drawing, "Chosen").empty(),
                                   rowOf(chosenOn, "Candidate of step 50"));
            Assertions::assertTrue(rowOf(ahead, "Steps").contains("each 3 frames ahead where the probe stays in place") &&
                                       rowOf(ahead, "Loss of the last batch").contains("0.020000 on the frames after it") &&
                                       rowOf(ahead, "Candidate of step 50").contains("the cavity 0.201 mm off centre, against 0.208 mm with the last frame: the best so far among those below both") &&
                                       rowOf(ahead, "Candidate of step 20").contains("the cavity 0.190 mm off centre, against 0.208 mm with the last frame: not counted") &&
                                       rowOf(ahead, "Judged").contains("nothing real is moved") && rowOf(drawing, "Judged").empty(),
                                   "frames ahead and the loop of the arm are said, with what is not counted and why");

            // A training not started, one that failed before a step, and a view too small: words, and no plot.
            TrainingWatched waiting;
            waiting.steps = 100;
            const DeviceDrawing notYet = drawTraining(where, waiting);
            Assertions::assertTrue(notYet.shapes.size() == 1 && notYet.captions.size() == 1 && notYet.captions[0].text == "no training yet: start it",
                                   "a training not started is a backdrop and words");
            waiting.state = TrainingWatched::State::Failed;
            waiting.said = "no such recording";
            Assertions::assertTrue(drawTraining(where, waiting).captions[0].text == "the training failed: no such recording" &&
                                       rowOf(drawTraining(where, waiting), "Training") == "failed: no such recording",
                                   "a training that failed says why");
            const DeviceDrawing small = drawTraining({0.0F, 0.0F, 300.0F, 200.0F}, watched);
            Assertions::assertTrue(small.shapes.size() == 1 && small.captions[0].text.contains("too small") && !small.rows.empty(), "a view too small says so, and keeps its lines");
            Assertions::assertTrue(drawTraining({0.0F, 0.0F, 0.0F, 0.0F}, watched).shapes.empty(), "no area, nothing drawn");
            Assertions::assertEqual(std::string{"1,234,567"}, stepsSaid(1234567));
            Assertions::assertEqual(std::string{"999"}, stepsSaid(999));
        })
        .Execute();
}};

} // namespace
