// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/training
// Role: scenarios for worldbolt.training, the workshop's own trainer of the patch predictor: its
//       gradient against what finite differences give, its optimiser on a case done by hand, a
//       training that is the same on any number of threads and that learns, and its model against
//       the engine's on the same weights.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.models.filter;
import worldbolt.models.learned;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;
import worldbolt.training;

namespace {

using namespace worldbolt;
using namespace worldbolt::training;
using speclab::core::Assertions;

/// The larger of a largest difference so far and one more, which has to be a number: a maximum
/// alone would let a result that is not a number through, since nothing compares with it.
template <std::floating_point Real>
Real widened(Real largest, Real difference) {
    Assertions::require(std::isfinite(difference), "a difference between what was computed and what was expected is not a number");
    return std::max(largest, difference);
}

/// A model small enough for every one of its weights to be moved by hand.
Shape smallShape(bool actions, std::size_t margin = 0, bool filter = false) {
    return {.patch = 2, .latent = 3, .encoderHidden = 4, .predictorHidden = 5, .decoderHidden = 4, .actions = actions, .margin = margin, .filter = filter};
}

/// A filter that changes every pixel, by something else at each place.
std::vector<float> drawnFilter(Random& random) {
    std::vector<float> filter(PixelFilter::numbers);
    for (float& weight : filter) {
        weight = static_cast<float>(0.02 * random.unit() - 0.01);
    }
    return filter;
}

/// A frame whose pixels are drawn from `random`.
Frame drawnFrame(FrameGeometry geometry, Random& random, std::uint64_t sequence = 0) {
    auto frame = Frame::create(geometry, sequence, Timestamp{std::chrono::milliseconds{33} * sequence});
    Assertions::require(frame.has_value(), "the frame must be creatable");
    for (float& pixel : frame->pixels()) {
        pixel = static_cast<float>(random.unit());
    }
    return *frame;
}

const speclab::Register gradientOfStepsAhead{"The gradient of a prediction carried over several steps is the one finite differences give", "training,unit", [] {
    return speclab::Test("TRN-GRAD-002")
        .Then("with three frames ahead, for every weight, told the motion or not, the derivative of the whole loss is what moving that weight a little shows; a sample that is not carried adds nothing ahead", [] {
            for (const auto& [actions, margin, filter] : {std::tuple{false, 0U, false}, std::tuple{true, 0U, false}, std::tuple{true, 1U, false}, std::tuple{true, 0U, true}}) {
                const Shape shape = smallShape(actions, margin, filter);
                Random random{actions ? 17U : 15U};
                Weights<double> weights = started<double>(shape, random);
                if (filter) {
                    weights.filter = drawnFilter(random);
                }
                const Perceptron<double> target = started<double>(shape, random).encoder;
                const FrameGeometry geometry{4, 4};
                const auto drawn = [&] { return drawnFrame(geometry, random); };
                // Three samples of four patches: one carried under a probe that had moved, one carried under a still
                // probe, one that is not carried.
                Batch<double> batch;
                const std::vector<Frame> first{drawn(), drawn()};
                const std::vector<Frame> second{drawn(), drawn()};
                const std::vector<Frame> third{drawn(), drawn()};
                addSample(batch, shape, weights.filter, drawn(), drawn(), drawn(), ImageMotion{.toLast = 0.4, .toNext = -1.3}, first, true);
                addSample(batch, shape, weights.filter, drawn(), drawn(), drawn(), ImageMotion{}, second, true);
                Batch<double> withoutTheThird = batch;
                addSample(batch, shape, weights.filter, drawn(), drawn(), drawn(), ImageMotion{.toLast = 0.2, .toNext = 0.7}, third, false);
                Assertions::require(batch.samples == 3 && batch.further == 2 && batch.carried.size() == 3 && batch.later.size() == 3 * 2 * 4 * shape.seen(),
                                    "the batch is three samples that each hold two more frames");
                Assertions::assertEqual(actions ? 3 * PatchPredictor::motionFeatures : 0, batch.toldLater.size());

                Weights<double> gradient;
                const Losses losses = lossOf(weights, target, batch, &gradient);
                Assertions::assertTrue(losses.image > 0.0 && losses.latent > 0.0 && losses.ahead > 0.0, "the three parts of the loss are there");
                Assertions::assertNear(losses.image + losses.latent + losses.ahead, losses.total(), 1e-15, "the loss is the sum of its parts");
                // What is ahead is the mean over the further steps: for the two carried samples, by hand from the frames
                // the weights predict two and three frames ahead, not clamped, it could be redone; here its size is
                // checked against the same batch without the sample that is not carried, whose share is 2 of 3.
                const Losses carriedOnly = lossOf(weights, target, withoutTheThird);
                Assertions::assertNear(carriedOnly.ahead * 2.0 / 3.0, losses.ahead, 1e-12, "a sample that is not carried adds nothing ahead");
                // The same batch with nothing carried is the loss of one step.
                Batch<double> oneStep = batch;
                std::ranges::fill(oneStep.carried, std::uint8_t{0});
                const Losses plain = lossOf(weights, target, oneStep);
                Assertions::assertTrue(plain.ahead == 0.0 && plain.image == losses.image && plain.latent == losses.latent,
                                       "what is ahead changes nothing of the two parts of the first step");

                const auto values = parametersOf(weights);
                const auto slopes = parametersOf(gradient);
                std::size_t checked = 0;
                double largest = 0.0;
                for (std::size_t array = 0; array < values.size(); ++array) {
                    for (std::size_t i = 0; i < values[array]->size(); ++i) {
                        const double kept = (*values[array])[i];
                        constexpr double little = 1e-6;
                        (*values[array])[i] = kept + little;
                        const double above = lossOf(weights, target, batch).total();
                        (*values[array])[i] = kept - little;
                        const double below = lossOf(weights, target, batch).total();
                        (*values[array])[i] = kept;
                        const double shown = (above - below) / (2.0 * little);
                        largest = widened(largest, std::abs(shown - (*slopes[array])[i]));
                        Assertions::require(std::abs(shown - (*slopes[array])[i]) < 1e-8, "weight {} of array {}: the trainer says {}, the loss shows {}", i,
                                            array, (*slopes[array])[i], shown);
                        ++checked;
                    }
                }
                Assertions::assertEqual((margin != 0 ? 83U : 35U) + (actions ? 103U : 83U) + 36U, checked);
                std::println("gradient over three frames ahead, a small model {}: {} weights, the largest difference with finite differences {:.2e}",
                             filter ? "that starts from a filter" : margin != 0 ? "that sees around its patches" : actions ? "told the motion" : "told nothing", checked, largest);
                // The steps ahead do reach the weights: the gradient is not that of the first step alone.
                Weights<double> ofOneStep;
                static_cast<void>(lossOf(weights, target, oneStep, &ofOneStep));
                Assertions::assertTrue(ofOneStep.encoder.first.weight != gradient.encoder.first.weight && ofOneStep.decoder.second.bias != gradient.decoder.second.bias,
                                       "what is ahead is derived down to the encoder and the decoder");
            }
        })
        .Execute();
}};

const speclab::Register gradientIsRight{"The gradient the trainer computes is the one finite differences give", "training,unit", [] {
    return speclab::Test("TRN-GRAD-001")
        .Then("for every weight of a small model, told the motion or not, the derivative of the loss is what moving that weight a little shows", [] {
            for (const auto& [actions, margin, filter] : {std::tuple{false, 0U, false}, std::tuple{true, 0U, false}, std::tuple{true, 1U, false}, std::tuple{true, 0U, true}}) {
                const Shape shape = smallShape(actions, margin, filter);
                Random random{actions ? 7U : 5U};
                Weights<double> weights = started<double>(shape, random);
                if (filter) {
                    weights.filter = drawnFilter(random);
                }
                const Perceptron<double> target = started<double>(shape, random).encoder;
                // Two samples of four patches each, the second with a probe that moved.
                Batch<double> batch;
                const FrameGeometry geometry{4, 4};
                for (const ImageMotion motion : {ImageMotion{}, ImageMotion{.toLast = 0.4, .toNext = -1.3}}) {
                    addSample(batch, shape, weights.filter, drawnFrame(geometry, random), drawnFrame(geometry, random), drawnFrame(geometry, random), motion);
                }
                Assertions::require(batch.samples == 2 && batch.patches == 4, "the batch is two samples of four patches");
                Assertions::assertEqual(actions ? 2 * PatchPredictor::motionFeatures : 0, batch.told.size());

                Weights<double> gradient;
                const Losses losses = lossOf(weights, target, batch, &gradient);
                Assertions::assertTrue(losses.image > 0.0 && losses.latent > 0.0, "both parts of the loss are there");
                const auto values = parametersOf(weights);
                const auto slopes = parametersOf(gradient);
                std::size_t checked = 0;
                double largest = 0.0;
                for (std::size_t array = 0; array < values.size(); ++array) {
                    Assertions::require(values[array]->size() == slopes[array]->size(), "the gradient has the shape of the weights");
                    for (std::size_t i = 0; i < values[array]->size(); ++i) {
                        const double kept = (*values[array])[i];
                        constexpr double little = 1e-6;
                        (*values[array])[i] = kept + little;
                        const double above = lossOf(weights, target, batch).total();
                        (*values[array])[i] = kept - little;
                        const double below = lossOf(weights, target, batch).total();
                        (*values[array])[i] = kept;
                        const double shown = (above - below) / (2.0 * little);
                        largest = widened(largest, std::abs(shown - (*slopes[array])[i]));
                        Assertions::require(std::abs(shown - (*slopes[array])[i]) < 1e-8, "weight {} of array {}: the trainer says {}, the loss shows {}", i,
                                            array, (*slopes[array])[i], shown);
                        ++checked;
                    }
                }
                // 4*4+4 + 3*4+3, or 16*4+4 + 3*4+3 when a pixel is seen on each side, (12 or 16)*5+5 + 3*5+3, 3*4+4 + 4*4+4
                Assertions::assertEqual((margin != 0 ? 83U : 35U) + (actions ? 103U : 83U) + 36U, checked);
                std::println("gradient of a small model {}: {} weights, the largest difference with finite differences {:.2e}",
                             filter ? "that starts from a filter" : margin != 0 ? "that sees around its patches" : actions ? "told the motion" : "told nothing", checked, largest);
                // The weights that only the motion reaches have a gradient: the row told to the predictor is used.
                if (actions) {
                    const std::vector<double>& first = gradient.predictor.first.weight;
                    bool reached = false;
                    for (std::size_t out = 0; out < shape.predictorHidden; ++out) {
                        reached = reached || first[out * shape.joined() + 4 * shape.latent] != 0.0;
                    }
                    Assertions::assertTrue(reached, "the weights of what the predictor is told of the motion are trained");
                }
            }
        })
        .Execute();
}};

const speclab::Register optimiserByHand{"The optimiser moves a weight as its definition says", "training,unit", [] {
    return speclab::Test("TRN-ADAM-001")
        .Then("on a gradient of one, the first step is the decay of the weight plus the rate, and the second the same again", [] {
            const Shape shape = smallShape(false);
            Weights<double> weights = Weights<double>::sized(shape);
            Weights<double> gradient = Weights<double>::sized(shape);
            for (const auto values : parametersOf(weights)) {
                std::ranges::fill(*values, 2.0);
            }
            for (const auto values : parametersOf(gradient)) {
                std::ranges::fill(*values, 1.0);
            }
            AdamW<double> optimiser{shape, 0.5};
            optimiser.step(weights, gradient, 0.1);
            // 2 less its decay, 0.1 * 0.5 * 2, less the rate times the mean of the gradient over the root of the mean
            // of its square, both 1 once corrected for their start.
            Assertions::assertNear(2.0 - 0.1 - 0.1, weights.decoder.second.bias[0], 1e-8, "after one step");
            optimiser.step(weights, gradient, 0.1);
            Assertions::assertNear(1.8 - 0.1 * 0.5 * 1.8 - 0.1, weights.encoder.first.weight[3], 1e-8, "after two steps");
            // A gradient of zero leaves only the decay.
            Weights<double> still = Weights<double>::sized(shape);
            for (const auto values : parametersOf(still)) {
                std::ranges::fill(*values, 2.0);
            }
            AdamW<double> decaying{shape, 0.5};
            decaying.step(still, Weights<double>::sized(shape), 0.1);
            Assertions::assertNear(1.9, still.predictor.first.bias[0], 1e-12, "with no gradient a weight only decays");
        })
        .Execute();
}};

/// Short streams of the synthetic source, with a probe said to have moved in the second.
std::vector<Stream> syntheticStreams() {
    std::vector<Stream> streams;
    for (const std::uint64_t seed : {std::uint64_t{1}, std::uint64_t{2}}) {
        auto source = SyntheticUltrasoundSource::create({.geometry = {32, 32}, .frameCount = 24, .seed = seed});
        Assertions::require(source.has_value(), "the synthetic source must be creatable");
        Stream stream;
        for (;;) {
            auto frame = (*source)->next();
            if (!frame) {
                break;
            }
            stream.frames.push_back(std::move(*frame));
        }
        if (seed == 2) {
            for (std::size_t frame = 0; frame < stream.frames.size(); ++frame) {
                stream.columns.push_back(0.25 * static_cast<double>(frame % 5) - 0.5);
            }
        }
        streams.push_back(std::move(stream));
    }
    return streams;
}

const speclab::Register sameOnAnyThreads{"A training is the same for a seed, on any number of threads", "training,integration", [] {
    return speclab::Test("TRN-SAME-001")
        .Then("two trainings with one seed give the same weights bit for bit on one thread and on four, and another seed gives others", [] {
            const std::vector<Stream> streams = syntheticStreams();
            const auto trained = [&](std::uint64_t seed, unsigned workers) {
                auto training = Training::create({.shape = {.actions = true}, .steps = 4, .batch = 6, .seed = seed, .workers = workers}, streams);
                Assertions::require(training.has_value(), "the training must be creatable: {}", training ? "" : training.error().message);
                std::vector<double> losses;
                for (int step = 0; step < 4; ++step) {
                    losses.push_back(training->step().total());
                }
                return std::pair{training->weights(), losses};
            };
            const auto [one, lossesOfOne] = trained(1, 1);
            const auto [four, lossesOfFour] = trained(1, 4);
            const auto [other, lossesOfOther] = trained(2, 1);
            Assertions::assertTrue(lossesOfOne == lossesOfFour, "the losses of every step are the same on one thread and on four");
            const auto a = parametersOf(one);
            const auto b = parametersOf(four);
            const auto c = parametersOf(other);
            bool same = true;
            bool differs = false;
            for (std::size_t array = 0; array < a.size(); ++array) {
                same = same && *a[array] == *b[array];
                differs = differs || *a[array] != *c[array];
            }
            Assertions::assertTrue(same, "the weights are the same bit for bit");
            Assertions::assertTrue(differs, "and another seed gives other weights");
            // The numbers a seed gives are the same on every machine: the first two of seed 1, which are those the
            // generator's authors' own code gives for a state filled by splitmix64 from 1.
            Random random{1};
            Assertions::assertEqual(0xB3F2AF6D0FC710C5ULL, random.next());
            Assertions::assertEqual(0x853B559647364CEAULL, random.next());

            // What a training refuses.
            const std::vector<Stream> none;
            Assertions::assertTrue(!Training::create({}, none).has_value(), "no stream");
            std::vector<Stream> shortOne{{.frames = {streams[0].frames[0], streams[0].frames[1]}, .columns = {}}};
            Assertions::assertTrue(!Training::create({}, shortOne).has_value(), "a stream of two frames");
            std::vector<Stream> untold{{.frames = streams[0].frames, .columns = {0.0, 1.0}}};
            Assertions::assertTrue(!Training::create({}, untold).has_value(), "a motion told for some frames only");
            Assertions::assertTrue(!Training::create({.shape = {.patch = 5}}, streams).has_value(), "sides that are not multiples of the patch");
            // Streams of two sizes cannot share a batch: they are refused, not mixed.
            std::vector<Stream> mixed{streams[0], Stream{}};
            Random drawing{4};
            for (std::uint64_t frame = 0; frame < 4; ++frame) {
                mixed[1].frames.push_back(drawnFrame({16, 24}, drawing, frame));
            }
            Assertions::require(fits({}, mixed[1]).has_value(), "alone, the smaller stream fits the model");
            const auto refused = Training::create({}, mixed);
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument && refused.error().message.contains("one geometry"),
                                "streams of two geometries are refused");
        })
        .Execute();
}};

const speclab::Register trainsAhead{"A training several frames ahead carries a prediction where the probe stays in place, and only there", "training,integration", [] {
    return speclab::Test("TRN-AHEAD-001")
        .Then("it is the same on any number of threads; a stream whose probe moves adds nothing ahead; and after its steps the model predicts three frames ahead, on a stream kept apart, better than before them", [] {
            const std::vector<Stream> streams = syntheticStreams(); // the first tells no motion; the probe of the second never stays in place two frames
            const auto trained = [&](unsigned workers) {
                auto training = Training::create({.shape = {.actions = true}, .steps = 6, .batch = 6, .seed = 1, .workers = workers, .latentSteps = 3}, streams);
                Assertions::require(training.has_value(), "the training must be creatable: {}", training ? "" : training.error().message);
                std::vector<Losses> losses;
                for (int step = 0; step < 6; ++step) {
                    losses.push_back(training->step());
                }
                return std::pair{training->weights(), losses};
            };
            const auto [one, lossesOfOne] = trained(1);
            const auto [four, lossesOfFour] = trained(4);
            bool same = true;
            const auto a = parametersOf(one);
            const auto b = parametersOf(four);
            for (std::size_t array = 0; array < a.size(); ++array) {
                same = same && *a[array] == *b[array];
            }
            Assertions::assertTrue(same, "the weights are the same bit for bit on one thread and on four");
            double ahead = 0.0;
            for (std::size_t step = 0; step < lossesOfOne.size(); ++step) {
                Assertions::assertTrue(lossesOfOne[step].ahead == lossesOfFour[step].ahead && lossesOfOne[step].total() == lossesOfFour[step].total(),
                                       "and so are the losses of every step");
                ahead += lossesOfOne[step].ahead;
            }
            Assertions::assertTrue(ahead > 0.0, "samples of the stream that tells no motion are carried ahead");
            // The stream whose probe moves, alone: nothing is carried.
            const std::vector<Stream> moving{streams[1]};
            auto unmoved = Training::create({.shape = {.actions = true}, .steps = 4, .batch = 6, .seed = 1, .latentSteps = 3}, moving);
            Assertions::require(unmoved.has_value(), "a stream whose probe moves can still be learned from");
            for (int step = 0; step < 4; ++step) {
                Assertions::assertEqual(0.0, unmoved->step().ahead);
            }
            // One frame ahead is the training of before: nothing is ahead.
            auto plain = Training::create({.shape = {.actions = true}, .steps = 2, .batch = 6, .seed = 1}, streams);
            Assertions::require(plain.has_value(), "the training of one frame ahead must be creatable");
            Assertions::assertEqual(0.0, plain->step().ahead);
            // What it refuses.
            Assertions::assertTrue(!Training::create({.latentSteps = 0}, streams).has_value() && !Training::create({.latentSteps = 17}, streams).has_value(),
                                   "no frame ahead, and more than sixteen");
            std::vector<Stream> shortOne{{.frames = {streams[0].frames.begin(), streams[0].frames.begin() + 4}, .columns = {}}};
            Assertions::assertTrue(Training::create({.latentSteps = 2}, shortOne).has_value() && !Training::create({.latentSteps = 3}, shortOne).has_value(),
                                   "four frames are enough for two frames ahead and not for three");

            // It learns: three frames ahead on a stream kept apart.
            auto apart = SyntheticUltrasoundSource::create({.geometry = {32, 32}, .frameCount = 14, .seed = 9});
            Assertions::require(apart.has_value(), "the synthetic source must be creatable");
            std::vector<Frame> kept;
            for (auto frame = (*apart)->next(); frame; frame = (*apart)->next()) {
                kept.push_back(std::move(*frame));
            }
            const auto between = [](const Frame& x, const Frame& y) {
                double sum = 0.0;
                for (std::size_t i = 0; i < x.pixels().size(); ++i) {
                    const double difference = static_cast<double>(x.pixels()[i]) - static_cast<double>(y.pixels()[i]);
                    sum += difference * difference;
                }
                return sum / static_cast<double>(x.pixels().size());
            };
            // The error three frames ahead: of the model, and of the last frame.
            const auto thirdAhead = [&](const Weights<float>& weights) {
                double learned = 0.0;
                double still = 0.0;
                std::size_t count = 0;
                for (std::size_t last = 1; last + 3 < kept.size(); ++last) {
                    const std::vector<Frame> frames = predictedAhead(weights, kept[last - 1], kept[last], 3);
                    learned += between(frames[2], kept[last + 3]);
                    still += between(kept[last], kept[last + 3]);
                    ++count;
                }
                return std::pair{learned / static_cast<double>(count), still / static_cast<double>(count)};
            };
            const std::vector<Stream> untold{streams[0], streams[0]};
            auto training = Training::create({.steps = 240, .batch = 8, .seed = 3, .workers = 4, .latentSteps = 3}, untold);
            Assertions::require(training.has_value(), "the training must be creatable");
            const auto [before, lastFrame] = thirdAhead(training->weights());
            for (std::uint64_t step = 0; step < 240; ++step) {
                static_cast<void>(training->step());
            }
            const auto [after, sameLastFrame] = thirdAhead(training->weights());
            // 240 steps on two short streams bring the model to about the last frame's error and no further: whether a
            // model does better than the last frame is measured on the committed weights, not here.
            std::println("three frames ahead on a stream kept apart: error {:.6f} before the training, {:.6f} after; the last frame {:.6f}", before, after, lastFrame);
            Assertions::assertTrue(after < 0.5 * before, "the error three frames ahead is halved at least");
            Assertions::assertEqual(lastFrame, sameLastFrame);
        })
        .Execute();
}};

const speclab::Register learns{"A training lowers the error of the model on frames it did not see", "training,integration", [] {
    return speclab::Test("TRN-LEARN-001")
        .Then("after its steps the model predicts a stream kept apart better than before them, and no worse than half way", [] {
            const std::vector<Stream> streams = syntheticStreams();
            auto apart = SyntheticUltrasoundSource::create({.geometry = {32, 32}, .frameCount = 12, .seed = 9});
            Assertions::require(apart.has_value(), "the synthetic source must be creatable");
            Stream kept;
            for (auto frame = (*apart)->next(); frame; frame = (*apart)->next()) {
                kept.frames.push_back(std::move(*frame));
            }
            auto training = Training::create({.steps = 240, .batch = 8, .seed = 3, .workers = 4}, streams);
            Assertions::require(training.has_value(), "the training must be creatable");
            const Measured before = measure(training->weights(), kept, 4);
            double first = 0.0;
            double last = 0.0;
            Measured half;
            for (std::uint64_t step = 0; step < 240; ++step) {
                const double loss = training->step().total();
                first = step == 0 ? loss : first;
                last = loss;
                if (step == 119) {
                    half = measure(training->weights(), kept, 4);
                }
            }
            const Measured after = measure(training->weights(), kept, 4);
            std::println("training on two short synthetic streams: loss {:.5f} at the first step, {:.5f} at the last; on a stream kept apart, "
                         "error {:.5f} before, {:.5f} half way, {:.5f} after (persistence {:.5f})",
                         first, last, before.learned, half.learned, after.learned, after.persistence);
            Assertions::assertEqual(10U, after.frames);
            Assertions::assertTrue(last < 0.5 * first, "the loss of a batch is halved at least");
            Assertions::assertTrue(after.learned < 0.5 * before.learned, "the error on the stream kept apart is halved at least");
            Assertions::assertTrue(after.learned <= half.learned * 1.05, "and is no worse at the end than half way");
            Assertions::assertNear(after.persistence, after.shifted, 1e-15, "a stream that tells no motion has persistence as its shifted persistence");
        })
        .Execute();
}};

const speclab::Register fitsTheFilter{"The filter a training starts from is fitted on its streams, displaced as the probe moved", "training,unit", [] {
    return speclab::Test("TRN-FILTER-001")
        .Then("on frames that are each a known sum of the pixels of the two before, seen from where the probe is, the weights found are those of the sum, the same on any number of threads; the training starts from them and leaves them as they are; and a filter is of a model told the motion", [] {
            // The next pixel: 0.6 of the pixel to the right in the last frame, 0.3 of that below in the one before, and 0.05.
            std::vector<float> truth(PixelFilter::numbers, 0.0F);
            const std::size_t centre = PixelFilter::reach * PixelFilter::side + PixelFilter::reach;
            truth[centre] = -1.0F; // what is added to the last frame takes it away first
            truth[centre + 1] = 0.6F;
            truth[PixelFilter::side * PixelFilter::side + centre + PixelFilter::side] = 0.3F;
            truth.back() = 0.05F;
            Random random{19};
            std::vector<Stream> streams;
            for (const double column : {0.0, 2.0}) {
                // Two frames drawn at random for each one that follows them: enough for the least squares to tell the pixels apart.
                for (std::size_t take = 0; take < 6; ++take) {
                    Stream stream{.frames = {drawnFrame({48, 40}, random), drawnFrame({48, 40}, random, 1)}, .columns = {0.0, column, column}};
                    stream.frames.push_back(filtered<float>(shiftedAcross(stream.frames[1], column), shiftedAcross(stream.frames[0], 2.0 * column), truth));
                    stream.frames.back().setSequence(2);
                    streams.push_back(std::move(stream));
                }
            }
            const auto found = fittedFilter(streams, 1);
            Assertions::require(found.has_value() && found->size() == truth.size(), "a filter is found: {}", found ? "" : found.error().message);
            float largest = 0.0F;
            for (std::size_t i = 0; i < truth.size(); ++i) {
                largest = widened(largest, std::abs((*found)[i] - truth[i]));
            }
            std::println("the weights of a known filter, fitted again: the largest difference is {:.2e}", largest);
            Assertions::require(largest < 2e-3F, "the weights are those of the sum: the largest difference is {}", largest);
            Assertions::assertTrue(*fittedFilter(streams, 5) == *found, "the same on five threads");

            std::vector<Stream> untold = streams;
            untold.back().columns.pop_back();
            std::vector<Stream> uneven = streams;
            uneven.back().frames.back() = drawnFrame({40, 40}, random, 2);
            Assertions::assertTrue(!fittedFilter(untold).has_value() && !fittedFilter(uneven).has_value() && !fittedFilter({}).has_value(),
                                   "a motion told for some frames only, frames of two sizes and no stream are refused");

            auto training = Training::create({.shape = {.actions = true, .filter = true}, .steps = 3, .batch = 2, .seed = 1, .workers = 3}, streams);
            Assertions::require(training.has_value() && training->weights().filter == *found, "a training starts from the filter of its streams");
            for (std::size_t step = 0; step < 3; ++step) {
                static_cast<void>(training->step());
            }
            Assertions::assertTrue(training->weights().filter == *found, "and does not move it");
            Assertions::assertTrue(!Training::create({.shape = {.filter = true}}, streams).has_value(), "a model told nothing starts from the last frame");
            const auto further = Training::create({.shape = {.actions = true, .filter = true}, .latentSteps = 2}, streams);
            Assertions::assertTrue(!further.has_value() && further.error().message.contains("next frame only"), "and is not trained further ahead than the next frame");
        })
        .Execute();
}};

const speclab::Register agreesWithTheEngine{"The trainer and the engine compute the same model", "training,integration", [] {
    return speclab::Test("TRN-ENGINE-001")
        .Then("the weights of the trainer, written as a file and read back, give in the engine the frame the trainer predicts, and the frames it predicts several frames ahead, told the motion or not", [] {
            for (const auto& [actions, margin, filter] : {std::tuple{false, 0U, false}, std::tuple{true, 0U, false}, std::tuple{true, 3U, false}, std::tuple{true, 8U, false}, std::tuple{true, 0U, true},
                                                          std::tuple{true, 3U, true}}) {
                Random random{actions ? 11U : 13U};
                const Shape shape{.actions = actions, .margin = margin, .filter = filter};
                // Weights larger than a training starts from, so that every part of the model matters in what it predicts.
                Weights<float> weights = started<float>(shape, random);
                for (const auto values : parametersOf(weights)) {
                    for (float& value : *values) {
                        value *= 3.0F;
                    }
                }
                if (filter) {
                    weights.filter = drawnFilter(random);
                }
                auto tensors = tensorsOf(weights);
                Assertions::require(tensors.has_value(), "the weights must be given as tensors");
                std::map<std::string, std::string, std::less<>> metadata{
                    {"format", std::string{filter ? PatchPredictor::formatWithFilter : margin != 0 ? PatchPredictor::formatWithMargin : actions ? PatchPredictor::formatWithActions : PatchPredictor::format}},
                    {"patch", "8"}};
                if (margin != 0) {
                    metadata["margin"] = std::to_string(margin);
                }
                const auto file = compute::encodeSafetensors(*tensors, metadata);
                Assertions::require(file.has_value(), "the file must be written");
                const auto read = compute::parseSafetensors(*file);
                Assertions::require(read.has_value(), "what the workshop writes it reads: {}", read ? "" : read.error().message);
                auto model = PatchPredictor::create(*read, std::make_shared<const compute::ReferenceBackend>());
                Assertions::require(model.has_value(), "the engine must take the weights: {}", model ? "" : model.error().message);
                Assertions::assertTrue((*model)->usesActions() == actions, "the format says whether the model is told the motion");

                const FrameGeometry geometry{32, 24};
                const Frame previous = drawnFrame(geometry, random);
                const Frame last = drawnFrame(geometry, random, 1);
                const ImageMotion motion{.toLast = -0.7, .toNext = 2.4};
                const auto engine = (*model)->step(previous, last, motion);
                Assertions::require(engine.has_value(), "the engine must compute a step: {}", engine ? "" : engine.error().message);
                // The trainer, in the precision the reference backend sums in.
                const Frame trainer = predictedFrame(converted<double>(weights), previous, last, motion);
                float largest = 0.0F;
                float moved = 0.0F;
                for (std::size_t i = 0; i < trainer.pixels().size(); ++i) {
                    largest = widened(largest, std::abs(trainer.pixels()[i] - engine->pixels()[i]));
                    moved = std::max(moved, std::abs(trainer.pixels()[i] - last.pixels()[i]));
                }
                std::println("the same weights in the trainer and in the engine, {}, a margin of {}{}: the largest difference of a pixel is {:.2e}",
                             actions ? "told the motion" : "told nothing", margin, filter ? ", from a filter" : "", largest);
                Assertions::assertTrue(moved > 0.05F, "the model changes the frame: the comparison is not of two copies of the last frame");
                Assertions::require(largest <= 1e-5F, "the largest difference is {}, above the tolerance of 1e-5", largest);
                // Several frames ahead, carried in the latent space: the engine and the trainer give the same frames,
                // the first of them the frame of a step.
                const auto engineAhead = (*model)->ahead(previous, last, 3, motion);
                Assertions::require(engineAhead.has_value() && engineAhead->size() == 3, "the engine must compute three frames ahead");
                const std::vector<Frame> trainerAhead = predictedAhead(converted<double>(weights), previous, last, 3, motion);
                Assertions::require(trainerAhead.size() == 3, "the trainer predicts three frames ahead");
                Assertions::assertTrue(std::ranges::equal(trainerAhead.front().pixels(), trainer.pixels()), "the first frame ahead is the frame of a step, in the trainer");
                float largestAhead = 0.0F;
                float movedAhead = 0.0F;
                for (std::size_t step = 0; step < 3; ++step) {
                    for (std::size_t i = 0; i < trainerAhead[step].pixels().size(); ++i) {
                        largestAhead = std::max(largestAhead, std::abs(trainerAhead[step].pixels()[i] - (*engineAhead)[step].pixels()[i]));
                    }
                }
                for (std::size_t i = 0; i < trainerAhead[2].pixels().size(); ++i) {
                    movedAhead = std::max(movedAhead, std::abs(trainerAhead[2].pixels()[i] - trainerAhead[0].pixels()[i]));
                }
                std::println("three frames ahead in the trainer and in the engine, {}: the largest difference of a pixel is {:.2e}",
                             actions ? "told the motion" : "told nothing", largestAhead);
                Assertions::assertTrue(movedAhead > 0.05F, "the third frame ahead is not the first");
                Assertions::require(largestAhead <= 1e-5F, "ahead, the largest difference is {}, above the tolerance of 1e-5", largestAhead);
                Assertions::assertTrue(predictedAhead(converted<double>(weights), previous, last, 0, motion).empty(), "no frame ahead is no frame");
                if (actions) {
                    // Told another motion, the engine predicts another frame: the motion is used.
                    const auto still = (*model)->step(previous, last, {});
                    Assertions::require(still.has_value(), "the engine must compute a step");
                    Assertions::assertTrue(!std::ranges::equal(still->pixels(), engine->pixels()), "a model told the motion uses it");
                } else {
                    const auto still = (*model)->step(previous, last, {});
                    Assertions::require(still.has_value(), "the engine must compute a step");
                    Assertions::assertTrue(std::ranges::equal(still->pixels(), engine->pixels()), "a model told nothing ignores a motion");
                }
            }
        })
        .Execute();
}};

} // namespace
