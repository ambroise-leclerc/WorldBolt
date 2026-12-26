// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/models
// Role: scenarios for the reference predictor that is fitted as the stream goes, on streams whose
//       best prediction is known.

import std;
import speclab;
import worldbolt.core;
import worldbolt.models;
import worldbolt.models.filter;

namespace {

using namespace worldbolt;
using speclab::core::Assertions;

/// A frame whose pixel at x, y is what `value` gives.
template <typename Value>
Frame frameOf(FrameGeometry geometry, std::uint64_t sequence, Value&& value) {
    auto frame = Frame::create(geometry, sequence, Timestamp{std::chrono::milliseconds{100} * sequence});
    Assertions::require(frame.has_value(), "the frame must be creatable");
    for (std::uint32_t y = 0; y < geometry.height; ++y) {
        for (std::uint32_t x = 0; x < geometry.width; ++x) {
            frame->at(x, y) = static_cast<float>(value(x, y));
        }
    }
    return *frame;
}

/// The error of the filter over that of persistence, on the frames of a stream after the first `skipped`.
template <typename Stream>
double againstPersistence(Stream&& stream, std::uint64_t frames, std::uint64_t skipped, std::uint32_t horizon = 1) {
    FittedFilterModel filter;
    PersistenceModel persistence;
    const auto errorOf = [&](const WorldModel& model, const Frame& truth) {
        const auto predicted = model.predict(horizon);
        Assertions::require(predicted.has_value() && predicted->sequence() == truth.sequence() && predicted->time() == truth.time(), "a prediction of the frame to come");
        double sum = 0.0;
        for (std::size_t i = 0; i < truth.pixels().size(); ++i) {
            const double apart = static_cast<double>(predicted->pixels()[i]) - static_cast<double>(truth.pixels()[i]);
            sum += apart * apart;
        }
        return sum;
    };
    double ofFilter = 0.0;
    double ofPersistence = 0.0;
    for (std::uint64_t at = 0; at < frames; ++at) {
        const Frame frame = stream(at);
        if (at >= skipped) {
            const Frame ahead = stream(at + horizon - 1);
            ofFilter += errorOf(filter, ahead);
            ofPersistence += errorOf(persistence, ahead);
        }
        Assertions::require(filter.observe(frame).has_value() && persistence.observe(frame).has_value(), "a frame is observed");
    }
    return ofFilter / ofPersistence;
}

const speclab::Register filterFindsTheBest{"A filter fitted as the stream goes finds the best weights of streams where they are known", "models,unit", [] {
    return speclab::Test("MOD-FILTER-001")
        .Then("what does not move is averaged as far as its texture lets it be, and what moves by whole pixels is followed, one frame ahead and two", [] {
            constexpr FrameGeometry geometry{96, 80};
            constexpr double noise = 0.02;
            // Each frame is drawn from its own number, so that a frame asked twice is the same.
            const auto noisy = [&](auto&& scene) {
                return [&geometry, scene](std::uint64_t at) {
                    std::mt19937_64 random{1000 + at};
                    std::normal_distribution<double> apart{0.0, noise};
                    return frameOf(geometry, at, [&](std::uint32_t x, std::uint32_t y) { return scene(x, y) + apart(random); });
                };
            };
            std::vector<double> texture(256 * 80);
            std::mt19937_64 random{7};
            std::uniform_real_distribution<double> anywhere{0.2, 0.8};
            std::ranges::generate(texture, [&] { return anywhere(random); });

            // A pixel that says nothing of the next one: only the same pixel, one frame before, helps. Of persistence, whose error is
            // twice the variance of the noise, the mean of the two leaves 1 + 1/2: three quarters.
            const double textured = againstPersistence(noisy([&](std::uint32_t x, std::uint32_t y) { return texture[y * 256 + x]; }), 60, 20);
            Assertions::assertNear(0.75, textured, 0.02, "a still texture");
            // One grey everywhere: all the 98 pixels help, and what is left is the noise of the frame to come: a half, and a hundredth of it.
            const double uniform = againstPersistence(noisy([](std::uint32_t, std::uint32_t) { return 0.5; }), 60, 20);
            Assertions::assertNear(0.505, uniform, 0.01, "one grey");
            // A texture that goes by two columns a frame is there already, two columns further.
            const auto moving = [&](std::uint64_t at) { return frameOf(geometry, at, [&](std::uint32_t x, std::uint32_t y) { return texture[y * 256 + (x + 2 * at) % 256]; }); };
            // The two columns that come into view at the edge are the only ones it cannot know: about 2 of 96.
            const double followed = againstPersistence(moving, 40, 10);
            Assertions::require(followed < 0.04, "a texture that moves by whole pixels is followed: {}", followed);
            const double further = againstPersistence(moving, 40, 10, 2);
            Assertions::require(further < 0.08, "and two frames ahead: {}", further);
        })
        .Execute();
}};

const speclab::Register filterStartsAsPersistence{"A filter fitted as the stream goes knows nothing of the frames to come", "models,unit", [] {
    return speclab::Test("MOD-FILTER-002")
        .Then("it needs two frames, is persistence until a third is observed, gives the same prediction for the same frames, stays in [0, 1], and forgets all when it is reset", [] {
            constexpr FrameGeometry geometry{24, 16};
            const auto stream = [&](std::uint64_t at) {
                std::mt19937_64 random{at};
                std::uniform_real_distribution<double> anywhere{0.0, 1.0};
                return frameOf(geometry, at, [&](std::uint32_t, std::uint32_t) { return anywhere(random); });
            };
            FittedFilterModel model;
            Assertions::assertEqual("fitted filter", model.name());
            Assertions::assertTrue(model.predict(1).error().code == ErrorCode::NotReady, "no frame");
            Assertions::require(model.observe(stream(0)).has_value(), "a frame");
            Assertions::assertTrue(model.predict(1).error().code == ErrorCode::NotReady, "one frame");
            Assertions::require(model.observe(stream(1)).has_value(), "a frame");
            Assertions::assertTrue(std::ranges::equal(model.predict(1)->pixels(), stream(1).pixels()) && model.weights().empty(), "nothing is fitted: the last frame");
            Assertions::assertTrue(model.predict(0).error().code == ErrorCode::InvalidArgument, "a horizon of 0");
            const auto run = [&] {
                std::vector<float> given;
                for (std::uint64_t at = 2; at < 8; ++at) {
                    Assertions::require(model.observe(stream(at)).has_value(), "a frame");
                    const auto predicted = model.predict(1);
                    Assertions::require(predicted.has_value() && std::ranges::all_of(predicted->pixels(), [](float pixel) { return pixel >= 0.0F && pixel <= 1.0F; }), "in range");
                    given.append_range(predicted->pixels());
                }
                return given;
            };
            const std::vector<float> first = run();
            Assertions::assertEqual(FittedFilterModel::numbers, model.weights().size());
            Assertions::assertTrue(!model.observe(frameOf({8, 8}, 9, [](std::uint32_t, std::uint32_t) { return 0.0; })).has_value(), "another geometry is refused");
            model.reset();
            Assertions::assertTrue(model.weights().empty() && !model.predict(1).has_value(), "nothing is left");
            Assertions::require(model.observe(stream(0)).has_value() && model.observe(stream(1)).has_value(), "the same frames");
            Assertions::assertTrue(run() == first, "give the same predictions");

            // The operations it is made of read no pixel that is not there: frames of two sizes are not filtered, nor learned from.
            const Frame small = frameOf({8, 8}, 1, [](std::uint32_t, std::uint32_t) { return 0.5; });
            const std::vector<double> weights(PixelFilter::numbers, 0.25);
            Assertions::assertTrue(std::ranges::equal(filtered<double>(stream(1), small, weights).pixels(), stream(1).pixels()) &&
                                       !std::ranges::equal(filtered<double>(stream(1), stream(0), weights).pixels(), stream(1).pixels()),
                                   "a frame before of another size leaves the last frame");
            FilterFit fit;
            fit.learnFrom(small, stream(1), stream(2));
            fit.learnFrom(stream(0), small, stream(2));
            fit.learnFrom(stream(0), stream(1), small);
            FilterFit same;
            fit.learnFrom(stream(0), stream(1), stream(2));
            same.learnFrom(stream(0), stream(1), stream(2));
            Assertions::assertTrue(fit.solved().has_value() && fit.solved() == same.solved(), "frames of two sizes teach nothing");
        })
        .Execute();
}};

} // namespace
