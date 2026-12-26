// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the score of a video model in its latent space: the errors, computed again
//       here from the tokens; what is given to the model and when; the clips taken of a source; and what its tokens tell of the
//       phase of the simulated cavity.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.models.video;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;
import worldbolt.app.options;
import worldbolt.app.latents;
import worldbolt.app.videoahead;
import worldbolt.app.videophase;

#include "../TempFile.hpp"
#include "../models/SmallEncoder.hpp"
#include "../models/SmallVideoEncoder.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;

/// The weights of a small video encoder and of its predictor.
compute::WeightsFile smallModel() {
    test::Tensors tensors = test::smallVideoEncoder({});
    for (auto& [name, tensor] : test::smallPredictor(2)) {
        tensors.emplace(name, std::move(tensor));
    }
    return test::asFile(tensors);
}

/// A row with a mean of 0 and a spread of 1.
std::vector<double> scaled(std::span<const float> row) {
    double mean = 0.0;
    double squares = 0.0;
    for (const float value : row) {
        mean += static_cast<double>(value) / static_cast<double>(row.size());
        squares += static_cast<double>(value) * static_cast<double>(value) / static_cast<double>(row.size());
    }
    std::vector<double> result;
    for (const float value : row) {
        result.push_back((static_cast<double>(value) - mean) / std::sqrt(squares - mean * mean + 1e-5));
    }
    return result;
}

const speclab::Register scoredOnClips{"A video model is scored in its latent space on frames it was not given", "app,integration", [] {
    return speclab::Test("APP-VIDEO-001")
        .Then("on clips of a source the errors are those computed again here, of the prediction from the frames that were seen alone, of the last tokens seen and of the mean of those seen, by time ahead; clips of another length and a model that cannot be cut so are refused", [] {
            const compute::WeightsFile weights = smallModel();
            const ClipShape shape{.seen = 4, .ahead = 4, .every = 3, .side = 6};
            auto source = SyntheticUltrasoundSource::create({.geometry = {12, 12}, .frameCount = 48, .seed = 5});
            Assertions::require(source.has_value(), "the source must be creatable");
            const auto clips = clipsOf(**source, shape, 2);
            Assertions::require(clips.has_value() && clips->size() == 2 && (*clips)[0].size() == 8, "two clips of eight frames");
            for (std::size_t frame = 0; frame < 8; ++frame) {
                Assertions::assertTrue((*clips)[0][frame].sequence() == 3 * frame && (*clips)[1][frame].sequence() == 24 + 3 * frame, "one frame in three, the second clip after the first");
            }
            Assertions::assertTrue(clipsOf(**source, shape, 1).error().code == ErrorCode::EndOfStream, "the source has no frame left for another");

            const auto backend = std::make_shared<const compute::ReferenceBackend>();
            const VideoEncoderConfig encoding{.heads = 2};
            const VideoPredictorConfig predicting{.heads = 3};
            const auto measured = measureVideoAhead(weights, encoding, predicting, shape, *clips, backend);
            Assertions::require(measured.has_value(), "the model must be scored: {}", measured ? "" : measured.error().message);
            Assertions::assertTrue(measured->ahead.size() == 2 && measured->clips == 2 && measured->framesTogether == 2, "four frames are two times");

            // The same, from the tokens: 3 x 3 patches of 2 x 2 pixels at each time, tokens of 28 numbers.
            constexpr std::size_t each = 9;
            constexpr std::size_t width = 28;
            const auto seeing = VideoEncoder::create(weights, encoding, {.frames = 4, .width = 6, .height = 6}, backend);
            const auto looking = VideoEncoder::create(weights, encoding, {.frames = 8, .width = 6, .height = 6}, backend);
            const auto predictor = VideoPredictor::create(weights, predicting, placesOf(2, 3, 3), placesOf(2, 3, 3, 2), backend);
            Assertions::require(seeing && looking && predictor, "the parts of the model must be creatable");
            for (std::size_t time = 0; time < 2; ++time) {
                AheadError wanted;
                for (const std::vector<Frame>& clip : *clips) {
                    const auto seen = (*seeing)->encode(*videoOf(std::span{clip}.first(4), 6));
                    const auto came = (*looking)->encode(*videoOf(clip, 6));
                    const auto guessed = (*predictor)->predict(seen->tokens);
                    std::array<double, 3> sums{};
                    for (std::size_t place = 0; place < each; ++place) {
                        const auto target = scaled(came->at(2 + time, place % 3, place / 3));
                        const auto first = scaled(seen->at(0, place % 3, place / 3));
                        const auto last = scaled(seen->at(1, place % 3, place / 3));
                        const auto guess = guessed->floats()->subspan((time * each + place) * width, width);
                        for (std::size_t i = 0; i < width; ++i) {
                            sums[0] += std::abs(static_cast<double>(guess[i]) - target[i]) / (each * width);
                            sums[1] += std::abs(last[i] - target[i]) / (each * width);
                            sums[2] += std::abs((first[i] + last[i]) / 2.0 - target[i]) / (each * width);
                        }
                    }
                    wanted.predicted += sums[0] / 2.0;
                    wanted.persistence += sums[1] / 2.0;
                    wanted.mean += sums[2] / 2.0;
                    wanted.nearer += sums[0] < sums[1] && sums[0] < sums[2] ? 1U : 0U;
                }
                const AheadError& got = measured->ahead[time];
                Assertions::assertNear(wanted.predicted, got.predicted, 1e-6, "of the prediction");
                Assertions::assertNear(wanted.persistence, got.persistence, 1e-6, "of the last tokens seen");
                Assertions::assertNear(wanted.mean, got.mean, 1e-6, "of the mean of those seen");
                Assertions::assertEqual(wanted.nearer, got.nearer);
            }
            const std::string text = describeVideoAhead(*measured, shape, 30.0);
            Assertions::assertTrue(text.contains("2 of 8 frames, one frame in 3 of the source, brought to 6 x 6: 4 seen, 4 to predict") && text.contains("\n            0.20 s ") && text.contains("\n            0.40 s ") &&
                                       text.contains("not between images"),
                                   std::format("the clips, the times ahead and what an error is are said: {}", text));
            Assertions::assertTrue(describeVideoAhead(*measured, shape, 0.0).contains("\n            6 frames "), "a source that does not say its pace has frames, not seconds");

            Assertions::assertTrue(!measureVideoAhead(weights, encoding, predicting, shape, {}, backend).has_value(), "no clip");
            ClipShape longer = shape;
            longer.ahead = 6;
            Assertions::assertTrue(!measureVideoAhead(weights, encoding, predicting, longer, *clips, backend).has_value(), "clips of another number of frames");
            const ClipShape odd{.seen = 5, .ahead = 3, .every = 1, .side = 6};
            Assertions::assertTrue(!measureVideoAhead(weights, encoding, predicting, odd, *clips, backend).has_value(), "five frames are no whole number of times of two");
        })
        .Execute();
}};

const speclab::Register asksThePhase{"The tokens of a video model are asked for the phase of the cavity's cycle", "app,integration", [] {
    return speclab::Test("APP-VIDEO-002")
        .Then("from the pixels of two frames at once the phase is told, and from the tokens of a small model far better than by chance; it is the same twice; the errors by time ahead have the mean that is given; clips that serve both to fit and to try are refused", [] {
            const compute::WeightsFile weights = smallModel();
            const ClipShape shape{.seen = 4, .ahead = 4, .every = 4, .side = 16};
            const VideoPhaseConditions conditions{.fitClips = 24, .testClips = 8, .ridge = 1e-3};
            SimulatedUltrasoundConfig config;
            config.geometry = {32, 32};
            const auto backend = std::make_shared<const compute::ReferenceBackend>();
            const auto ask = [&](const VideoPhaseConditions& of) { return measureVideoPhase(weights, {.heads = 2}, {.heads = 3}, shape, config, of, backend); };
            const auto measured = ask(conditions);
            Assertions::require(measured.has_value(), "the tokens must be asked: {}", measured ? "" : measured.error().message);
            std::println("a small video model of made-up weights: seen {:.1f} degrees, predicted {:.1f}, pixels {:.1f}", measured->seen.degrees, measured->predicted.degrees, measured->pixels.degrees);
            Assertions::assertTrue(measured->fitted == 24 * 2 && measured->tested == 8 * 2 && measured->seen.features == 28 && measured->predicted.features == 28 && measured->pixels.features == 8,
                                   "a row for each time of two frames: a token, or the pixels of a patch of two frames");
            Assertions::assertTrue(measured->pixels.degrees < 45.0, "two frames say how large the cavity is and whether it grows");
            Assertions::assertTrue(measured->seen.degrees < 45.0, "and so do the tokens made from them, even of weights that learnt nothing");
            Assertions::require(measured->predictedByTime.size() == 2, "two times ahead");
            Assertions::assertNear(measured->predicted.degrees, (measured->predictedByTime[0] + measured->predictedByTime[1]) / 2.0, 1e-9, "the mean of the times ahead");
            const auto again = ask(conditions);
            Assertions::assertTrue(again.has_value() && again->seen.degrees == measured->seen.degrees && again->predicted.degrees == measured->predicted.degrees, "nothing in it is left to chance");
            const std::string text = describeVideoPhase(*measured, shape, conditions, 30.0);
            Assertions::assertTrue(text.contains("fitted on 24 clips and tried on 8 others, of other tissue: 48 rows and 16") && text.contains("0.27 s ahead") && text.contains("a line that tells nothing is 90 degrees away"),
                                   std::format("what was fitted, tried and told is said: {}", text));
            for (const VideoPhaseConditions& wrong : {VideoPhaseConditions{.fitClips = 1}, VideoPhaseConditions{.testClips = 0}, VideoPhaseConditions{.fitClips = 10, .fitSeed = 1, .testSeed = 10}}) {
                Assertions::assertTrue(!ask(wrong).has_value(), "too few clips, or clips that serve both to fit and to try");
            }
        })
        .Execute();
}};

} // namespace
