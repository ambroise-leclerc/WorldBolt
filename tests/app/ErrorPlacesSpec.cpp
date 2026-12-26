// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for what says where the error of a model is.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sinks;
import worldbolt.sources;
import worldbolt.recording;
import worldbolt.app.errorplaces;
import worldbolt.app.train;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

const speclab::Register placesTheError{"The error of a model is told by how far a pixel is from the edge of its patch", "app,unit", [] {
    return speclab::Test("APP-PLACE-001")
        .Then("an error put at one distance from the edge is found there and nowhere else, at its size; a step without a prediction and those before the one asked for are not scored; frames of two sizes are refused", [] {
            constexpr FrameGeometry geometry{16, 24};
            auto observed = Frame::create(geometry, 0, Timestamp{});
            auto predicted = Frame::create(geometry, 0, Timestamp{});
            Assertions::require(observed.has_value() && predicted.has_value(), "the frames must be creatable");
            // Patches of 8: 28 pixels on the edge, then 20, 12 and 4.
            for (std::size_t y = 0; y < geometry.height; ++y) {
                for (std::size_t x = 0; x < geometry.width; ++x) {
                    const std::size_t inX = std::min(x % 8, 7 - x % 8);
                    const std::size_t inY = std::min(y % 8, 7 - y % 8);
                    predicted->pixels()[y * geometry.width + x] = std::min(inX, inY) == 1 ? 0.5F : 0.0F;
                }
            }
            PlacedErrorSink sink{8, 1};
            Assertions::require(sink.consume({.observed = *observed, .predicted = &*predicted}).has_value() && sink.frames() == 0, "the first step is before the one asked for");
            Assertions::require(sink.consume({.observed = *observed}).has_value() && sink.frames() == 0, "a step without a prediction is not scored");
            Assertions::require(sink.consume({.observed = *observed, .predicted = &*predicted}).has_value() && sink.frames() == 1 && sink.places() == 4, "the next is");
            Assertions::assertTrue(sink.errorAt(0) == 0.0 && sink.errorAt(1) == 0.25 && sink.errorAt(2) == 0.0 && sink.errorAt(3) == 0.0, "the error is where it was put");
            // One pixel at the middle of one patch of six: a mean over the 24 pixels that are as far from the edge.
            predicted = Frame::create(geometry, 0, Timestamp{});
            predicted->pixels()[3 * geometry.width + 4] = 1.0F;
            PlacedErrorSink one{8};
            Assertions::require(one.consume({.observed = *observed, .predicted = &*predicted}).has_value(), "it is scored");
            Assertions::assertNear(1.0 / 24.0, one.errorAt(3), 1e-12, "a mean over the pixels of that place");
            const auto other = Frame::create({8, 8}, 0, Timestamp{});
            Assertions::assertTrue(!one.consume({.observed = *observed, .predicted = &*other}).has_value(), "frames of two sizes are refused");
        })
        .Execute();
}};

const speclab::Register toldByTheChange{"The error of a model is told by how much the image changed around a pixel", "app,unit", [] {
    return speclab::Test("APP-PLACE-003")
        .Then("the change around a pixel is the mean of what its neighbours gained, at the border too; noise that alternates is little of it and a change of the scene is all of it; and persistence errs where the image changed", [] {
            constexpr FrameGeometry geometry{16, 16};
            auto before = Frame::create(geometry, 0, Timestamp{});
            auto now = Frame::create(geometry, 1, Timestamp{});
            Assertions::require(before.has_value() && now.has_value(), "the frames must be creatable");
            // The left half alternates by 0.1 from one pixel to the next; the right half rises by 0.1.
            for (std::uint32_t y = 0; y < 16; ++y) {
                for (std::uint32_t x = 0; x < 16; ++x) {
                    before->at(x, y) = 0.5F;
                    now->at(x, y) = x < 8 ? ((x + y) % 2 == 0 ? 0.6F : 0.4F) : 0.6F;
                }
            }
            const std::vector<float> change = changeAround(*now, *before);
            Assertions::assertNear(0.1 / 25.0, static_cast<double>(change[7 * 16 + 4]), 1e-6, "of 25 pixels that alternate, one is left");
            Assertions::assertNear(0.1 / 9.0, static_cast<double>(change[0]), 1e-6, "in a corner there are 9 of them");
            Assertions::assertNear(0.1, static_cast<double>(change[7 * 16 + 12]), 1e-6, "a change of all is a change");
            Assertions::assertNear(0.1, static_cast<double>(change[15 * 16 + 15]), 1e-6, "in a corner as well");
            // A prediction that is wrong only on the right half, where the image changed.
            auto predicted = *now;
            for (std::uint32_t y = 0; y < 16; ++y) {
                for (std::uint32_t x = 8; x < 16; ++x) {
                    predicted.at(x, y) = 0.1F;
                }
            }
            PlacedErrorSink sink{8};
            Assertions::require(sink.consume({.observed = *before}).has_value() && sink.consume({.observed = *now, .predicted = &predicted}).has_value(), "both steps are taken");
            Assertions::assertTrue(sink.errorWhereChanged(0) == 0.0 && sink.errorWhereChanged(1) == 0.0, "nothing is wrong where only the noise changed");
            Assertions::assertNear(0.25, sink.errorWhereChanged(2), 1e-6, "all of it is where the image did");
            Assertions::assertNear(0.25, sink.errorWhereChanged(3), 1e-6, "in both quarters of it");
        })
        .Execute();
}};

const speclab::Register asksWhere{"Weights are asked where their error is, on recordings", "app,integration", [] {
    return speclab::Test("APP-PLACE-002")
        .Then("persistence, the fitted filter and each weights file are scored on the same frames, the figures are the same on any number of threads, and what is said is what was measured; two questions at once are refused", [] {
            const TempFile file{"placed.wbrec"};
            const TempFile shorter{"placed-shorter.wbrec"};
            for (const auto& [path, count, seed] : {std::tuple{file.path(), 12U, 5U}, std::tuple{shorter.path(), 5U, 6U}}) {
                auto source = SyntheticUltrasoundSource::create({.geometry = {32, 32}, .frameCount = count, .seed = seed});
                Assertions::require(source.has_value(), "the source must be creatable");
                auto writer = RecordingWriter::create(path, (*source)->description(), false);
                Assertions::require(writer.has_value(), "the recording must be creatable");
                while (const auto frame = (*source)->next()) {
                    Assertions::require(writer->write(*frame, nullptr).has_value(), "a frame must be written");
                }
                Assertions::require(writer->close().has_value(), "the recording must close");
            }
            const std::vector<std::filesystem::path> weights{std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v3.safetensors"};
            const std::vector<std::filesystem::path> recordings{file.path(), shorter.path()};
            const auto placed = placeErrors(weights, recordings, 4);
            Assertions::require(placed.has_value(), "the error must be placed: {}", placed ? "" : placed.error().message);
            Assertions::assertTrue(placed->patch == 8 && placed->frames == 13 && placed->models.size() == 3, "ten frames of one recording and three of the other, from the third of each");
            const auto again = placeErrors(weights, recordings, 1);
            Assertions::require(again.has_value(), "the same on one thread");
            for (std::size_t model = 0; model < placed->models.size(); ++model) {
                Assertions::assertTrue(placed->models[model].fromEdge.size() == 4 && placed->models[model].fromEdge == again->models[model].fromEdge && std::ranges::all_of(placed->models[model].fromEdge, [](double error) { return error > 0.0; }),
                                       placed->models[model].name);
            }
            // The places put back together are the error of the whole frames, as the scoring measures it.
            const auto whole = score(weights, recordings, 1);
            const auto& persistence = placed->models[0].fromEdge;
            const auto together = [](const std::vector<double>& at) { return (28.0 * at[0] + 20.0 * at[1] + 12.0 * at[2] + 4.0 * at[3]) / 64.0; };
            Assertions::require(whole.has_value(), "the recording must be scored");
            Assertions::assertNear((10.0 * whole->recordings[0].learned[0] + 3.0 * whole->recordings[1].learned[0]) / 13.0, together(placed->models[2].fromEdge), 1e-9,
                                   "over every frame of both recordings, the longer counting for more; a learned model is scored from the third frame on in both");
            const auto changed = placed->models[2].whereChanged;
            Assertions::require(changed.size() == 4, "four quarters");
            Assertions::assertNear(together(placed->models[2].fromEdge), std::ranges::fold_left(changed, 0.0, std::plus{}) / 4.0, 1e-9, "and so are the quarters");
            TrainOptions options;
            options.score = weights;
            options.scoreOn = recordings;
            options.where = true;
            std::ostringstream said;
            Assertions::require(runPlacing(options, said).has_value(), "it must run from the options");
            Assertions::assertTrue(said.str().contains("patch of 8 x 8, over 13 frames") && said.str().contains(std::format("{:.6f} (1.00)", persistence[0])) &&
                                       said.str().contains(std::format("{:.6f} ({:.2f})", placed->models[2].fromEdge[3], placed->models[2].fromEdge[3] / persistence[3])),
                                   said.str());
            const auto parse = [](std::initializer_list<std::string_view> arguments) { return parseTrainOptions(std::vector<std::string_view>{arguments}); };
            const auto parsed = parse({"--where", "a.safetensors", "--on", "x.wbrec"});
            Assertions::assertTrue(parsed.has_value() && parsed->where && parsed->score.size() == 1 && !parse({"--score", "a.safetensors", "--on", "x.wbrec"})->where &&
                                       !parse({"--where", "a.safetensors"}).has_value() && !parse({"--where", "a.safetensors", "--score", "b.safetensors", "--on", "x.wbrec"}).has_value() &&
                                       !parse({"--where", "a.safetensors", "--on", "x.wbrec", "--half"}).has_value(),
                                   "weights, then recordings, and one question at a time");
        })
        .Execute();
}};

} // namespace
