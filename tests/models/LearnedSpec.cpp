// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/models
// Role: scenarios for the patch predictor, with the weights committed under models/. The file
//       carries one example computed by the framework that trained it: the engine must give the
//       same output within a stated tolerance (ADR-006).

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.watched;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.models;
import worldbolt.models.filter;
import worldbolt.models.learned;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;
import worldbolt.compute.avx2;
import worldbolt.compute.half;
import worldbolt.compute.host;
import worldbolt.compute.inventory;
import worldbolt.compute.vulkan;
import worldbolt.compute.vulkan.backend;
import worldbolt.training;
import worldbolt.robot;

namespace {

using namespace worldbolt;
using speclab::core::Assertions;

/// The larger of a largest difference so far and one more, which has to be a number: a maximum
/// alone would let a result that is not a number through, since nothing compares with it.
template <std::floating_point Real>
Real widened(Real largest, Real difference) {
    Assertions::require(std::isfinite(difference), "a difference between what was computed and what was expected is not a number");
    return std::max(largest, difference);
}

const std::filesystem::path weightsPath = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v1.safetensors";

/// The largest difference accepted between the engine and the framework that trained the model,
/// on intensities in [0, 1]. The reference backend sums in 64-bit floats and the framework in
/// 32-bit floats in another order; the largest difference measured when the weights were committed
/// was 1.0e-6.
constexpr float goldenTolerance = 1e-5F;

compute::WeightsFile readWeights() {
    auto weights = compute::readSafetensors(weightsPath);
    Assertions::require(weights.has_value(), "the committed weights must be readable");
    return std::move(*weights);
}

std::unique_ptr<PatchPredictor> loadModel() {
    auto model = PatchPredictor::load(weightsPath, std::make_shared<compute::ReferenceBackend>());
    Assertions::require(model.has_value(), "the committed weights must give a model");
    return std::move(*model);
}

Frame frameOf(const compute::Tensor& tensor, std::uint64_t sequence) {
    Assertions::require(tensor.rank() == 2, "a golden frame is a matrix");
    auto frame = Frame::create({static_cast<std::uint32_t>(tensor.shape()[1]), static_cast<std::uint32_t>(tensor.shape()[0])},
                               sequence, Timestamp{std::chrono::milliseconds{100} * sequence});
    Assertions::require(frame.has_value(), "the golden frame must be creatable");
    std::ranges::copy(*tensor.floats(), frame->pixels().begin());
    return *frame;
}

Frame synthetic(std::uint64_t seed, std::uint64_t index, FrameGeometry geometry = {128, 128}) {
    auto frame = SyntheticUltrasoundSource::render({.geometry = geometry, .seed = seed}, index);
    Assertions::require(frame.has_value(), "the synthetic frame must be renderable");
    return *frame;
}

const speclab::Register reproducesTraining{"The engine gives the output of the framework that trained the model", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-001")
        .Then("on the example stored with the weights, no pixel differs by more than the stated tolerance", [] {
            const compute::WeightsFile weights = readWeights();
            const compute::Tensor* previous = weights.find("golden.previous");
            const compute::Tensor* last = weights.find("golden.last");
            const compute::Tensor* expected = weights.find("golden.output");
            Assertions::require(previous != nullptr && last != nullptr && expected != nullptr, "the weights carry a golden example");
            const auto model = loadModel();
            Assertions::assertEqual(weights.sha256, model->weightsDigest());
            Assertions::assertEqual(64, model->weightsDigest().size());

            const auto output = model->step(frameOf(*previous, 0), frameOf(*last, 1));
            Assertions::require(output.has_value(), "the model must compute the example");
            const auto computed = output->pixels();
            const auto reference = *expected->floats();
            Assertions::require(computed.size() == reference.size(), "the output has the size of the example");
            float largest = 0.0F;
            for (std::size_t i = 0; i < computed.size(); ++i) {
                largest = widened(largest, std::abs(computed[i] - reference[i]));
            }
            Assertions::require(largest <= goldenTolerance, "the largest difference is {}, above the tolerance of {}", largest,
                                goldenTolerance);
            // The example is not trivial: the output is neither the last frame nor a constant.
            Assertions::assertTrue(!std::ranges::equal(computed, frameOf(*last, 1).pixels()), "the model changes the last frame");
        })
        .Execute();
}};

const speclab::Register behavesAsAModel{"The patch predictor follows the contract of a world model", "models,unit", [] {
    return speclab::Test("MOD-LEARNED-002")
        .Then("it needs two frames, numbers and dates its predictions, rolls out, and refuses what it cannot take", [] {
            const auto model = loadModel();
            Assertions::assertEqual("patch predictor", model->name());
            Assertions::assertEqual(8, model->patch());
            Assertions::assertTrue(!model->predict(1).has_value() && model->predict(1).error().code == ErrorCode::NotReady,
                                   "not ready without a frame");
            const Frame first = synthetic(7, 0);
            const Frame second = synthetic(7, 1);
            Assertions::require(model->observe(first).has_value(), "the first frame is accepted");
            Assertions::assertTrue(model->predict(1).error().code == ErrorCode::NotReady, "not ready with one frame");
            Assertions::require(model->observe(second).has_value(), "the second frame is accepted");

            const auto next = model->predict(1);
            Assertions::require(next.has_value(), "two frames are enough");
            Assertions::assertEqual(2, next->sequence());
            Assertions::assertTrue(next->time() == second.time() + (second.time() - first.time()), "one period after the last frame");
            Assertions::assertTrue(std::ranges::all_of(next->pixels(), [](float p) { return p >= 0.0F && p <= 1.0F; }), "in [0, 1]");

            // Two steps ahead is the model applied to its own prediction.
            const auto direct = model->step(first, second);
            const auto again = model->step(second, *direct);
            const auto two = model->predict(2);
            Assertions::require(direct.has_value() && again.has_value() && two.has_value(), "the rollout must compute");
            Assertions::assertTrue(std::ranges::equal(two->pixels(), again->pixels()), "the same pixels as two steps");
            Assertions::assertEqual(3, two->sequence());

            Assertions::assertTrue(model->predict(0).error().code == ErrorCode::InvalidArgument, "a horizon of 0 is refused");
            const auto odd = model->observe(synthetic(7, 2, {100, 128}));
            Assertions::require(!odd.has_value() && odd.error().code == ErrorCode::ShapeMismatch, "another geometry is refused");
            Assertions::assertTrue(model->predict(1).has_value(), "and the model keeps its state");

            model->reset();
            Assertions::assertTrue(model->predict(1).error().code == ErrorCode::NotReady, "not ready after a reset");
            const auto notMultiple = model->observe(synthetic(7, 0, {100, 100}));
            Assertions::require(!notMultiple.has_value() && notMultiple.error().code == ErrorCode::ShapeMismatch,
                                "sides that are not multiples of the patch are refused");
        })
        .Execute();
}};

/// A patch predictor told the motion of the probe whose decoder gives no change: what it predicts
/// is its last frame, displaced as it was told. Its other weights are drawn, and do not matter.
compute::WeightsFile displacingWeights(bool withActions = true) {
    training::Random random{21};
    training::Weights<float> weights = training::started<float>({.actions = withActions}, random);
    std::ranges::fill(weights.decoder.second.weight, 0.0F);
    std::ranges::fill(weights.decoder.second.bias, 0.0F);
    auto tensors = training::tensorsOf(weights);
    Assertions::require(tensors.has_value(), "the weights must be given as tensors");
    const auto file = compute::encodeSafetensors(
        *tensors, {{"format", std::string{withActions ? PatchPredictor::formatWithActions : PatchPredictor::format}}, {"patch", "8"}});
    Assertions::require(file.has_value(), "the file must be written");
    auto read = compute::parseSafetensors(*file);
    Assertions::require(read.has_value(), "the file must be read");
    return std::move(*read);
}

const speclab::Register followsWhatItIsTold{"A patch predictor told the motion of the probe displaces its frames as it is told", "models,unit", [] {
    return speclab::Test("MOD-LEARNED-010")
        .Then("with a decoder that changes nothing it predicts as shifted persistence does, step after step; told nothing, or not what a column covers, it displaces nothing", [] {
            const compute::WeightsFile weights = displacingWeights();
            constexpr double column = 0.040 / 128.0;
            auto made = PatchPredictor::create(weights, std::make_shared<compute::ReferenceBackend>(), column);
            Assertions::require(made.has_value(), "the weights must give a model: {}", made ? "" : made.error().message);
            PatchPredictor& model = **made;
            Assertions::assertEqual("patch predictor told the probe's motion", model.name());
            Assertions::assertTrue(model.usesActions() && model.metresPerColumn() == column, "it says that it uses actions, and what a column covers");

            const Frame first = synthetic(7, 0);
            const Frame second = synthetic(7, 1);
            const Frame third = synthetic(7, 2);
            model.act({.probeLateralMetres = 9.0 * column}); // what led to the first frame: it leads to no prediction
            Assertions::require(model.observe(first).has_value() && model.observe(second).has_value(), "two frames are accepted");

            // Told nothing since the last frame, it displaces nothing: the action that led to the first frame is not kept.
            const auto untold = model.predict(1);
            Assertions::require(untold.has_value(), "two frames are enough");
            Assertions::assertTrue(std::ranges::equal(untold->pixels(), second.pixels()), "told nothing, the last frame is predicted as it is");

            // Told that the probe moved 2.5 columns to the right, it predicts the last frame as seen from there.
            model.act({.probeLateralMetres = 2.5 * column});
            const auto told = model.predict(1);
            Assertions::require(told.has_value(), "the prediction must compute");
            Assertions::assertTrue(std::ranges::equal(told->pixels(), shiftedAcross(second, 2.5).pixels()), "the last frame, displaced by what was told");
            Assertions::assertTrue(told->sequence() == 2 && told->at(0, 0) == 0.5F * (second.at(2, 0) + second.at(3, 0)),
                                   "its first column is half way between the third and the fourth of the last frame");
            // Two steps ahead, the probe is taken to keep moving.
            const auto two = model.predict(2);
            Assertions::require(two.has_value(), "the rollout must compute");
            Assertions::assertTrue(std::ranges::equal(two->pixels(), shiftedAcross(shiftedAcross(second, 2.5), 2.5).pixels()), "displaced twice");

            // The action is forgotten once the next frame is observed: it led to that frame.
            Assertions::require(model.observe(third).has_value(), "the third frame is accepted");
            const auto after = model.predict(1);
            Assertions::assertTrue(after.has_value() && std::ranges::equal(after->pixels(), third.pixels()), "told nothing new, it displaces nothing");
            // A reset forgets what was told with the frames.
            model.act({.probeLateralMetres = column});
            model.reset();
            Assertions::require(model.observe(first).has_value() && model.observe(second).has_value(), "two frames are accepted again");
            const auto fresh = model.predict(1);
            Assertions::assertTrue(fresh.has_value() && std::ranges::equal(fresh->pixels(), second.pixels()), "after a reset nothing is told");

            // Not knowing what a column covers, a motion in metres moves nothing.
            model.seesColumnsOf(0.0);
            model.act({.probeLateralMetres = 2.5 * column});
            const auto blind = model.predict(1);
            Assertions::assertTrue(blind.has_value() && std::ranges::equal(blind->pixels(), second.pixels()), "without the width of a column, nothing is displaced");
            Assertions::assertTrue(!PatchPredictor::create(weights, std::make_shared<compute::ReferenceBackend>(), -1.0).has_value(), "a negative width of a column is refused");

            // Weights of one format do not pass for the other: the predictor of a model told the motion is wider.
            compute::WeightsFile mislabelled = displacingWeights(false);
            mislabelled.metadata["format"] = std::string{PatchPredictor::formatWithActions};
            const auto refused = PatchPredictor::create(mislabelled, std::make_shared<compute::ReferenceBackend>());
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Format, "weights told nothing are refused under the format told the motion");
            // A model of the first format is told actions in vain.
            auto plain = PatchPredictor::create(displacingWeights(false), std::make_shared<compute::ReferenceBackend>(), column);
            Assertions::require(plain.has_value() && !(*plain)->usesActions(), "the first format is told nothing");
            Assertions::require((*plain)->observe(first).has_value() && (*plain)->observe(second).has_value(), "two frames are accepted");
            (*plain)->act({.probeLateralMetres = 2.5 * column});
            const auto ignored = (*plain)->predict(1);
            Assertions::assertTrue(ignored.has_value() && std::ranges::equal(ignored->pixels(), second.pixels()), "and ignores what it is told");
        })
        .Execute();
}};

/// Weights made by hand of a model that sees one pixel around each patch of 8 x 8, and adds to a whole patch the pixel of the
/// last frame that is just outside it, to the left of its first row. Far from 0 the function between two layers is the
/// identity: each layer adds 10 before it, and takes them away after.
compute::WeightsFile besideWeights() {
    constexpr std::size_t seen = 10 * 10;
    compute::WeightsFile file;
    file.metadata = {{"format", std::string{PatchPredictor::formatWithMargin}}, {"patch", "8"}, {"margin", "1"}};
    const auto brick = [&](std::string_view name, std::size_t inputs, std::size_t taken, std::size_t outputs) {
        std::vector<float> first(inputs, 0.0F);
        first[taken] = 1.0F;
        const auto put = [&](std::string_view what, std::vector<std::size_t> shape, const std::vector<float>& values) {
            auto tensor = compute::Tensor::fromFloats(shape, values);
            Assertions::require(tensor.has_value(), "the tensor must be creatable");
            file.tensors.emplace(std::format("{}.{}", name, what), std::move(*tensor));
        };
        put("0.weight", {1, inputs}, first);
        put("0.bias", {1}, {10.0F});
        put("2.weight", {outputs, 1}, std::vector<float>(outputs, 1.0F));
        put("2.bias", {outputs}, std::vector<float>(outputs, -10.0F));
    };
    brick("encoder", seen, 1 * 10 + 0, 1);                                // the second row of what is seen, its first column
    brick("predictor", 4 + PatchPredictor::motionFeatures, 1, 1);         // the latent of the last frame
    brick("decoder", 1, 0, 64);
    return file;
}

const speclab::Register seesAroundThePatch{"A patch predictor of the third format sees around each patch", "models,unit", [] {
    return speclab::Test("MOD-LEARNED-027")
        .Then("weights that add to a patch the pixel beside it give that, on every backend and with its bricks on two; at the edge of the frame the pixel is that of the edge; displaced as the probe moved, it is of the displaced frame; and weights that do not say their margin, or say one their encoder has not, are refused", [] {
            const compute::WeightsFile weights = besideWeights();
            const Frame previous = synthetic(7, 0, {32, 24});
            Frame last = synthetic(7, 1, {32, 24});
            std::ranges::transform(last.pixels(), last.pixels().begin(), [](float pixel) { return 0.45F * pixel; }); // two of them stay under 1
            const auto reference = std::make_shared<const compute::ReferenceBackend>();
            std::vector<PatchPredictor::Backends> shared{{reference, reference, reference}};
            const auto add = [&](const std::shared_ptr<const compute::Backend>& backend) {
                shared.push_back({backend, backend, backend});
                shared.push_back({reference, reference, backend});
            };
            if (const auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits); avx2) {
                add(*avx2);
            }
            if (const auto adapters = compute::enumerateVulkanAdapters(); adapters) {
                for (std::size_t adapter = 0; adapter < adapters->size(); ++adapter) {
                    if (const auto backend = compute::VulkanBackend::create(adapter, compute::hostDomain); backend) {
                        add(*backend);
                    }
                }
            }
            for (const PatchPredictor::Backends& backends : shared) {
                const auto model = PatchPredictor::create(weights, backends);
                Assertions::require(model.has_value(), "the weights must give a model: {}", model ? "" : model.error().message);
                for (const double toNext : {0.0, 3.0}) {
                    const auto predicted = (*model)->step(previous, last, {.toLast = 0.0, .toNext = toNext});
                    Assertions::require(predicted.has_value(), "a step must be computed: {}", predicted ? "" : predicted.error().message);
                    const Frame seen = shiftedAcross(last, toNext);
                    float largest = 0.0F;
                    for (std::uint32_t y = 0; y < 24; ++y) {
                        for (std::uint32_t x = 0; x < 32; ++x) {
                            const std::uint32_t left = x / 8 * 8;
                            largest = widened(largest, std::abs(predicted->at(x, y) - (seen.at(x, y) + seen.at(left == 0 ? 0 : left - 1, y / 8 * 8))));
                        }
                    }
                    Assertions::require(largest <= 1e-5F, "on {}, the decoder on {}: the largest difference is {}", backends[0]->name(), backends[2]->name(), largest);
                }
            }
            const auto model = PatchPredictor::create(weights, reference);
            const PatchPredictor::Bricks bricks = (*model)->bricks();
            Assertions::assertTrue(bricks.patch == 8 && bricks.pixels == 64 && bricks.margin == 1 && bricks.seen == 100 && (*model)->usesActions(), "it says what its encoder sees, and what its decoder gives");
            const auto refused = [&](auto&& change) {
                compute::WeightsFile other = besideWeights();
                change(other.metadata);
                const auto made = PatchPredictor::create(other, reference);
                return !made.has_value() && made.error().code == ErrorCode::Format;
            };
            Assertions::assertTrue(refused([](auto& metadata) { metadata.erase("margin"); }) && refused([](auto& metadata) { metadata["margin"] = "0"; }) && refused([](auto& metadata) { metadata["margin"] = "9"; }) &&
                                       refused([](auto& metadata) { metadata["margin"] = "one"; }),
                                   "a margin that is not said, or that no patch of 8 has, is refused");
            Assertions::assertTrue(refused([](auto& metadata) { metadata["margin"] = "2"; }), "so is one that is not that of the encoder");
            Assertions::assertTrue(refused([](auto& metadata) { metadata["format"] = std::string{PatchPredictor::formatWithActions}; }), "and a margin said by weights of a format that has none");
        })
        .Execute();
}};

const speclab::Register startsFromAFilter{"A patch predictor of the fourth format starts from what a filter predicts", "models,unit", [] {
    return speclab::Test("MOD-LEARNED-028")
        .Then("with bricks that decode one known change, what is predicted is the frame of the filter, of the two frames displaced as the probe moved, plus that change, on every backend and with the bricks on two; and weights without their filter, or with one that is not of its size or not finite, are refused", [] {
            // The bricks of weights made by hand, with a decoder that gives 0.1 whatever it is given.
            const auto made = [] {
                compute::WeightsFile file = besideWeights();
                file.metadata["format"] = std::string{PatchPredictor::formatWithFilter};
                file.tensors.at("decoder.2.weight") = *compute::Tensor::fromFloats({64, 1}, std::vector<float>(64, 0.0F));
                file.tensors.at("decoder.2.bias") = *compute::Tensor::fromFloats({64}, std::vector<float>(64, 0.1F));
                // Half of the pixel below in the last frame and a quarter of the one before, in place of the last frame.
                std::vector<float> filter(PixelFilter::numbers, 0.0F);
                const std::size_t centre = PixelFilter::reach * PixelFilter::side + PixelFilter::reach;
                filter[centre] = -1.0F;
                filter[centre + PixelFilter::side] = 0.5F;
                filter[PixelFilter::side * PixelFilter::side + centre] = 0.25F;
                file.tensors.emplace("filter", *compute::Tensor::fromFloats({filter.size()}, filter));
                return file;
            };
            const compute::WeightsFile weights = made();
            const Frame previous = synthetic(7, 0, {32, 24});
            const Frame last = synthetic(7, 1, {32, 24});
            const auto reference = std::make_shared<const compute::ReferenceBackend>();
            std::vector<PatchPredictor::Backends> shared{{reference, reference, reference}};
            const auto add = [&](const std::shared_ptr<const compute::Backend>& backend) {
                shared.push_back({backend, backend, backend});
                shared.push_back({backend, reference, reference});
            };
            if (const auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits); avx2) {
                add(*avx2);
            }
            if (const auto adapters = compute::enumerateVulkanAdapters(); adapters) {
                for (std::size_t adapter = 0; adapter < adapters->size(); ++adapter) {
                    if (const auto backend = compute::VulkanBackend::create(adapter, compute::hostDomain); backend) {
                        add(*backend);
                    }
                }
            }
            for (const PatchPredictor::Backends& backends : shared) {
                const auto model = PatchPredictor::create(weights, backends);
                Assertions::require(model.has_value(), "the weights must give a model: {}", model ? "" : model.error().message);
                for (const ImageMotion motion : {ImageMotion{}, ImageMotion{.toLast = 1.0, .toNext = 3.0}}) {
                    const auto predicted = (*model)->step(previous, last, motion);
                    Assertions::require(predicted.has_value(), "a step must be computed: {}", predicted ? "" : predicted.error().message);
                    const Frame now = shiftedAcross(last, motion.toNext);
                    const Frame before = shiftedAcross(previous, motion.toLast + motion.toNext);
                    float largest = 0.0F;
                    for (std::uint32_t y = 0; y < 24; ++y) {
                        for (std::uint32_t x = 0; x < 32; ++x) {
                            const float expected = 0.5F * now.at(x, std::min(y + 1, 23U)) + 0.25F * before.at(x, y) + 0.1F;
                            largest = widened(largest, std::abs(predicted->at(x, y) - std::clamp(expected, 0.0F, 1.0F)));
                        }
                    }
                    Assertions::require(largest <= 1e-5F, "on {}, the decoder on {}: the largest difference is {}", backends[0]->name(), backends[2]->name(), largest);
                }
            }
            const auto model = PatchPredictor::create(weights, reference);
            Assertions::assertTrue((*model)->bricks().fromFilter && (*model)->bricks().margin == 1 && (*model)->usesActions(), "it says what it starts from");
            // Kept in 16 bits, the weights of the filter are too: one that 16 bits do not hold gives the frame of the nearest they do, and one too large for them is refused.
            const auto inHalf = [&](float centre) {
                compute::WeightsFile other = made();
                std::vector<float> filter(PixelFilter::numbers, 0.0F);
                filter[PixelFilter::reach * PixelFilter::side + PixelFilter::reach] = centre;
                other.tensors.at("filter") = *compute::Tensor::fromFloats({filter.size()}, filter);
                return PatchPredictor::create(other, std::make_shared<const compute::HalfBackend>());
            };
            const auto fine = inHalf(-0.5F - 0x1.0p-13F);
            const auto nearest = inHalf(-0.5F);
            Assertions::require(fine.has_value() && nearest.has_value(), "the weights must give models in 16 bits");
            const auto fromFine = (*fine)->step(previous, last, {});
            const auto fromNearest = (*nearest)->step(previous, last, {});
            Assertions::require(fromFine.has_value() && fromNearest.has_value(), "both must compute a step");
            Assertions::assertTrue(std::ranges::equal(fromFine->pixels(), fromNearest->pixels()), "the filter is kept in 16 bits with the rest");
            Assertions::assertTrue(!inHalf(1e6F).has_value(), "a weight that 16 bits do not hold is refused");
            const auto refused = [&](auto&& change) {
                compute::WeightsFile other = made();
                change(other);
                const auto assembled = PatchPredictor::create(other, reference);
                return !assembled.has_value() && assembled.error().code == ErrorCode::Format;
            };
            Assertions::assertTrue(refused([](compute::WeightsFile& file) { file.tensors.erase("filter"); }) &&
                                       refused([](compute::WeightsFile& file) { file.tensors.at("filter") = *compute::Tensor::fromFloats({3}, std::vector<float>(3, 0.0F)); }) &&
                                       refused([](compute::WeightsFile& file) { file.tensors.at("filter") = *compute::Tensor::fromFloats({PixelFilter::numbers}, std::vector<float>(PixelFilter::numbers, std::numeric_limits<float>::infinity())); }),
                                   "a filter that is not there, not of its size or not finite is refused");
            // The margin is there or not: without one the encoder sees its patch alone, and is not that of these weights.
            Assertions::assertTrue(refused([](compute::WeightsFile& file) { file.metadata.erase("margin"); }) && refused([](compute::WeightsFile& file) { file.metadata["margin"] = "0"; }), "nor is a margin that is not the encoder's");
        })
        .Execute();
}};

const speclab::Register filtersEachFrameAhead{"A model that starts from a filter applies it again at each frame ahead", "models,unit", [] {
    return speclab::Test("MOD-LEARNED-029")
        .Then("with bricks that decode one known change, each frame carried ahead in the latent space is what the filter makes of the two before it, themselves predicted, plus that change, on every backend and with the bricks on two; one frame ahead it is the prediction of a step; and a probe that goes on moving sees those frames displaced", [] {
            compute::WeightsFile weights = besideWeights();
            weights.metadata["format"] = std::string{PatchPredictor::formatWithFilter};
            weights.tensors.at("decoder.2.weight") = *compute::Tensor::fromFloats({64, 1}, std::vector<float>(64, 0.0F));
            weights.tensors.at("decoder.2.bias") = *compute::Tensor::fromFloats({64}, std::vector<float>(64, 0.1F));
            // Half of the pixel below in the last frame and a quarter of the one before, in place of the last frame.
            std::vector<float> filter(PixelFilter::numbers, 0.0F);
            const std::size_t centre = PixelFilter::reach * PixelFilter::side + PixelFilter::reach;
            filter[centre] = -1.0F;
            filter[centre + PixelFilter::side] = 0.5F;
            filter[PixelFilter::side * PixelFilter::side + centre] = 0.25F;
            weights.tensors.emplace("filter", *compute::Tensor::fromFloats({filter.size()}, filter));

            const Frame previous = synthetic(7, 0, {32, 24});
            const Frame last = synthetic(7, 1, {32, 24});
            const ImageMotion motion{.toLast = 1.0, .toNext = 3.0};
            // By hand, as seen from where the first step leaves the probe.
            std::vector<Frame> expected{shiftedAcross(previous, motion.toLast + motion.toNext), shiftedAcross(last, motion.toNext)};
            for (int step = 0; step < 4; ++step) {
                const Frame& before = expected[expected.size() - 2];
                const Frame& now = expected.back();
                Frame next = now;
                for (std::uint32_t y = 0; y < 24; ++y) {
                    for (std::uint32_t x = 0; x < 32; ++x) {
                        next.pixels()[y * 32 + x] = std::clamp(0.5F * now.at(x, std::min(y + 1, 23U)) + 0.25F * before.at(x, y) + 0.1F, 0.0F, 1.0F);
                    }
                }
                expected.push_back(std::move(next));
            }
            const auto reference = std::make_shared<const compute::ReferenceBackend>();
            std::vector<PatchPredictor::Backends> shared{{reference, reference, reference}};
            const auto add = [&](const std::shared_ptr<const compute::Backend>& backend) {
                shared.push_back({backend, backend, backend});
                shared.push_back({backend, reference, reference});
                shared.push_back({reference, reference, backend});
            };
            if (const auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits); avx2) {
                add(*avx2);
            }
            if (const auto adapters = compute::enumerateVulkanAdapters(); adapters) {
                for (std::size_t adapter = 0; adapter < adapters->size(); ++adapter) {
                    if (const auto backend = compute::VulkanBackend::create(adapter, compute::hostDomain); backend) {
                        add(*backend);
                    }
                }
            }
            for (const PatchPredictor::Backends& backends : shared) {
                const auto model = PatchPredictor::create(weights, backends);
                Assertions::require(model.has_value(), "the weights must give a model: {}", model ? "" : model.error().message);
                const auto ahead = (*model)->ahead(previous, last, 4, motion);
                const auto step = (*model)->step(previous, last, motion);
                Assertions::require(ahead.has_value() && ahead->size() == 4 && step.has_value(), "four frames ahead must be computed: {}", ahead ? "" : ahead.error().message);
                Assertions::assertTrue(std::ranges::equal(ahead->front().pixels(), step->pixels()), "the first is the prediction of a step");
                for (std::size_t at = 0; at < 4; ++at) {
                    float largest = 0.0F;
                    for (std::size_t i = 0; i < last.pixels().size(); ++i) {
                        largest = widened(largest, std::abs((*ahead)[at].pixels()[i] - expected[at + 2].pixels()[i]));
                    }
                    Assertions::require(largest <= 1e-5F, "on {}, the decoder on {}, {} frames ahead: the largest difference is {}", backends[0]->name(), backends[2]->name(), at + 1, largest);
                }
                // Two columns, then none, then one more: what was at column x + 2 or x + 3 is at column x. Away from the edge no column is made up.
                const auto goesOn = (*model)->ahead(previous, last, 4, motion, std::array{2.0, 0.0, 1.0});
                Assertions::require(goesOn.has_value() && goesOn->size() == 4, "a probe that goes on moving must be computed");
                float apart = 0.0F;
                for (const auto& [at, columns] : {std::pair{1U, 2U}, std::pair{2U, 2U}, std::pair{3U, 3U}}) {
                    for (std::uint32_t y = 0; y < 24; ++y) {
                        for (std::uint32_t x = 4; x + 8 < 32; ++x) {
                            apart = widened(apart, std::abs((*goesOn)[at].at(x, y) - (*ahead)[at].at(x + columns, y)));
                        }
                    }
                }
                Assertions::require(apart <= 1e-6F, "the frames ahead are those of a probe that stays, displaced: {} apart", apart);
            }
        })
        .Execute();
}};

const speclab::Register givesItsLatents{"The patch predictor gives the latents of a step to whoever looks", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-013")
        .Then("they are those the trainer computes from the same weights, the same on every backend within a tolerance, and asking for them leaves the model as it was", [] {
            // Weights drawn, larger than a training starts from, of a model told the motion.
            training::Random random{31};
            training::Weights<float> weights = training::started<float>({.actions = true}, random);
            for (const auto values : training::parametersOf(weights)) {
                for (float& value : *values) {
                    value *= 3.0F;
                }
            }
            auto tensors = training::tensorsOf(weights);
            Assertions::require(tensors.has_value(), "the weights must be given as tensors");
            const auto file = compute::encodeSafetensors(*tensors, {{"format", std::string{PatchPredictor::formatWithActions}}, {"patch", "8"}});
            Assertions::require(file.has_value(), "the file must be written");
            const auto read = compute::parseSafetensors(*file);
            Assertions::require(read.has_value(), "the file must be read");
            auto model = PatchPredictor::create(*read, std::make_shared<compute::ReferenceBackend>());
            Assertions::require(model.has_value(), "the weights must give a model");
            const Frame previous = synthetic(7, 0, {64, 48});
            const Frame last = synthetic(7, 1, {64, 48});
            const PatchPredictor::Motion motion{.toLast = 0.6, .toNext = -1.7};

            const auto latents = (*model)->latents(previous, last, motion);
            Assertions::require(latents.has_value(), "the latents must be given: {}", latents ? "" : latents.error().message);
            Assertions::assertEqual(64U, (*model)->latentSize());
            for (const compute::Tensor* tensor : {&latents->before, &latents->ofLast, &latents->predicted}) {
                Assertions::assertTrue(tensor->rank() == 2 && tensor->shape()[0] == 8 * 6 && tensor->shape()[1] == 64, "one row of 64 numbers for each of the 48 patches");
            }
            // Against the trainer, in the precision the reference backend sums in.
            const training::StepLatents<double> expected = training::stepLatents(training::converted<double>(weights), previous, last, motion);
            const auto apart = [](const compute::Tensor& tensor, const std::vector<double>& values) {
                double largest = 0.0;
                const auto floats = *tensor.floats();
                Assertions::require(floats.size() == values.size(), "the latents have the size the trainer gives them");
                for (std::size_t i = 0; i < values.size(); ++i) {
                    largest = widened(largest, std::abs(static_cast<double>(floats[i]) - values[i]));
                }
                return largest;
            };
            const double largest = std::max({apart(latents->before, expected.before), apart(latents->ofLast, expected.ofLast), apart(latents->predicted, expected.predicted)});
            std::println("latents of the engine against the trainer's: the largest difference is {:.2e}", largest);
            Assertions::require(largest <= 1e-5, "the largest difference is {}, above the tolerance of 1e-5", largest);
            Assertions::assertTrue(apart(latents->ofLast, expected.before) > 0.01, "the latents of two frames differ: the comparison is not of two copies");

            // Told another motion, the frames are displaced otherwise and their latents differ.
            const auto still = (*model)->latents(previous, last);
            Assertions::require(still.has_value(), "the latents must be given");
            Assertions::assertTrue(!std::ranges::equal(*still->ofLast.floats(), *latents->ofLast.floats()), "the latents are of the frames as the model displaces them");

            // Asking leaves the model as it was: what it predicts, and what it holds for whoever shows it.
            Assertions::require((*model)->observe(previous).has_value() && (*model)->observe(last).has_value(), "two frames are accepted");
            const auto before = (*model)->predict(1);
            const auto asked = (*model)->latents(last, previous, motion);
            const auto after = (*model)->predict(1);
            Assertions::require(before.has_value() && asked.has_value() && after.has_value(), "the model must predict and give its latents");
            Assertions::assertTrue(std::ranges::equal(before->pixels(), after->pixels()), "asking for latents changes nothing of what the model predicts");
            Assertions::assertTrue(!(*model)->latents(previous, synthetic(7, 1, {32, 48})).has_value(), "frames of two geometries are refused");

            // The same on every other backend, within the tolerance of the golden example.
            std::vector<std::shared_ptr<const compute::Backend>> backends;
            if (const auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits); avx2) {
                backends.push_back(*avx2);
            }
            if (const auto adapters = compute::enumerateVulkanAdapters(); adapters) {
                for (std::size_t adapter = 0; adapter < adapters->size(); ++adapter) {
                    if (const auto backend = compute::VulkanBackend::create(adapter, compute::hostDomain); backend) {
                        backends.push_back(*backend);
                    }
                }
            }
            for (const auto& backend : backends) {
                auto other = PatchPredictor::create(*read, backend);
                Assertions::require(other.has_value(), "the model must be made on {}", backend->name());
                const auto theirs = (*other)->latents(previous, last, motion);
                Assertions::require(theirs.has_value(), "{} must give the latents: {}", backend->name(), theirs ? "" : theirs.error().message);
                const double worst = std::max({apart(theirs->before, expected.before), apart(theirs->ofLast, expected.ofLast), apart(theirs->predicted, expected.predicted)});
                std::println("latents on {}: the largest difference from the trainer's is {:.2e}", backend->name(), worst);
                Assertions::require(worst <= 1e-5, "{}: the largest difference is {}, above the tolerance of 1e-5", backend->name(), worst);
            }
        })
        .Execute();
}};

const speclab::Register passesMakeThePrediction{"What passes between the bricks is what the prediction is made of", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-021")
        .Then("the change the decoder gives, added to the last frame as the model displaces it and bounded, is the frame it predicts, on every backend; the latents are those of the prediction, and asking leaves the model as it was", [] {
            const auto weights = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";
            std::vector<std::shared_ptr<const compute::Backend>> backends{std::make_shared<const compute::ReferenceBackend>()};
            if (const auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits); avx2) {
                backends.push_back(*avx2);
            }
            if (const auto adapters = compute::enumerateVulkanAdapters(); adapters) {
                for (std::size_t adapter = 0; adapter < adapters->size(); ++adapter) {
                    if (const auto backend = compute::VulkanBackend::create(adapter, compute::hostDomain); backend) {
                        backends.push_back(*backend);
                    }
                }
            }
            for (const auto& backend : backends) {
                auto model = PatchPredictor::load(weights, backend, 0.0005);
                Assertions::require(model.has_value(), "version 6 must load on {}", backend->name());
                const auto early = (*model)->passesOfPrediction();
                Assertions::assertTrue(!early && early.error().code == ErrorCode::NotReady, "before two frames nothing passes");
                const Frame last = synthetic(7, 1);
                Assertions::require((*model)->observe(synthetic(7, 0)).has_value() && (*model)->observe(last).has_value(), "two frames are accepted");
                for (const double lateralMetres : {0.0, 0.0011}) {
                    (*model)->act(Action{.probeLateralMetres = lateralMetres});
                    const auto predicted = (*model)->predict(1);
                    const auto passes = (*model)->passesOfPrediction();
                    const auto latents = (*model)->latentsOfPrediction();
                    const auto again = (*model)->predict(1);
                    Assertions::require(predicted.has_value() && passes.has_value() && latents.has_value() && again.has_value(), "{} must predict and say what passed", backend->name());
                    Assertions::assertTrue(std::ranges::equal(predicted->pixels(), again->pixels()), "asking changes nothing of what the model predicts");
                    Assertions::assertTrue(std::ranges::equal(*passes->latents.before.floats(), *latents->before.floats()) &&
                                               std::ranges::equal(*passes->latents.ofLast.floats(), *latents->ofLast.floats()) &&
                                               std::ranges::equal(*passes->latents.predicted.floats(), *latents->predicted.floats()),
                                           "the latents are those of the prediction");
                    // A column is half a millimetre: the second time the last frame is seen 2.2 columns away.
                    const Frame from = shiftedAcross(last, lateralMetres / (*model)->metresPerColumn());
                    const auto change = *passes->change.floats();
                    const std::size_t patch = (*model)->patch();
                    const std::size_t across = from.geometry().width / patch;
                    Assertions::require(change.size() == from.pixels().size(), "one number for each pixel");
                    double worst = 0.0;
                    double largest = 0.0;
                    for (std::size_t y = 0; y < from.geometry().height; ++y) {
                        for (std::size_t x = 0; x < from.geometry().width; ++x) {
                            const std::size_t row = (y / patch) * across + x / patch;
                            const float given = change[row * patch * patch + (y % patch) * patch + x % patch];
                            const float made = std::clamp(from.pixels()[y * from.geometry().width + x] + given, 0.0F, 1.0F);
                            worst = std::max(worst, std::abs(static_cast<double>(made) - static_cast<double>(predicted->pixels()[y * from.geometry().width + x])));
                            largest = std::max(largest, std::abs(static_cast<double>(given)));
                        }
                    }
                    std::println("what passes on {}, displaced by {} m: the frame made of it is within {:.2e} of the prediction; the largest change is {:.3f}", backend->name(), lateralMetres,
                                 worst, largest);
                    Assertions::require(worst <= 1e-6, "{}: the last frame plus the change is {} from the prediction", backend->name(), worst);
                    Assertions::assertTrue(largest > 0.01, "the model changes something: the comparison is not with the last frame");
                }
            }
        })
        .Execute();
}};

const speclab::Register refusesForeignWeights{"Weights that are not those of a patch predictor are refused", "models,robustness", [] {
    return speclab::Test("MOD-LEARNED-003")
        .Then("another declared format, a missing layer, a layer of another size and no backend are refused", [] {
            const auto backend = std::make_shared<compute::ReferenceBackend>();
            compute::WeightsFile sound = readWeights();
            Assertions::require(PatchPredictor::create(sound, backend).has_value(), "the committed weights are accepted");

            compute::WeightsFile otherFormat = sound;
            otherFormat.metadata["format"] = "something else";
            compute::WeightsFile noFormat = sound;
            noFormat.metadata.erase("format");
            compute::WeightsFile noPatch = sound;
            noPatch.metadata["patch"] = "eight";
            compute::WeightsFile missingLayer = sound;
            missingLayer.tensors.erase("decoder.2.bias");
            compute::WeightsFile otherSize = sound;
            otherSize.metadata["patch"] = "4"; // the encoder takes 64 pixels, not 16
            for (const compute::WeightsFile* weights : {&otherFormat, &noFormat, &noPatch, &missingLayer, &otherSize}) {
                const auto model = PatchPredictor::create(*weights, backend);
                Assertions::require(!model.has_value(), "weights that do not fit must be refused");
                Assertions::assertTrue(model.error().code == ErrorCode::Format, "Format");
            }
            const auto noBackend = PatchPredictor::create(sound, nullptr);
            Assertions::require(!noBackend.has_value() && noBackend.error().code == ErrorCode::InvalidArgument, "a backend is required");
        })
        .Execute();
}};

const speclab::Register backendsAgree{"The patch predictor gives the same frames on the AVX2 backend as on the reference, within a tolerance", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-005")
        .Then("over five steps of a stream, no pixel differs by more than the tolerance stated for the golden example", [] {
            const auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits);
            if (!avx2) {
                return; // this machine cannot run the AVX2 backend
            }
            const auto reference = loadModel();
            auto fast = PatchPredictor::load(weightsPath, *avx2);
            Assertions::require(fast.has_value(), "the model must load on the AVX2 backend");
            Assertions::assertEqual("AVX2", (*fast)->backend().name());
            float largest = 0.0F;
            for (std::uint64_t index = 0; index < 5; ++index) {
                const Frame previous = synthetic(100, index);
                const Frame last = synthetic(100, index + 1);
                const auto expected = reference->step(previous, last);
                const auto computed = (*fast)->step(previous, last);
                Assertions::require(expected.has_value() && computed.has_value(), "both backends must compute step {}", index);
                for (std::size_t i = 0; i < expected->pixels().size(); ++i) {
                    largest = widened(largest, std::abs(expected->pixels()[i] - computed->pixels()[i]));
                }
            }
            Assertions::require(largest <= goldenTolerance, "the largest difference is {}, above the tolerance of {}", largest,
                                goldenTolerance);
        })
        .Execute();
}};

const speclab::Register cardAgrees{"The patch predictor gives the same frames on an adapter as on the reference, within a tolerance", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-006")
        .Then("on every adapter Vulkan shows, over five steps, no pixel differs by more than the tolerance stated for the golden example, and a step is one batch", [] {
            const auto adapters = compute::enumerateVulkanAdapters();
            if (!adapters) {
                return; // no Vulkan on this machine or in this build: CMP-VKB-001 covers the refusal
            }
            const auto reference = loadModel();
            for (std::size_t adapter = 0; adapter < adapters->size(); ++adapter) {
                const auto backend = compute::VulkanBackend::create(adapter, compute::hostDomain);
                if (!backend) {
                    continue; // an adapter that cannot compute: CMP-VKB-001 covers the refusal
                }
                auto onAdapter = PatchPredictor::load(weightsPath, *backend);
                Assertions::require(onAdapter.has_value(), "the model must load on {}", (*backend)->device());
                Assertions::assertEqual("Vulkan", (*onAdapter)->backend().name());
                float largest = 0.0F;
                for (std::uint64_t index = 0; index < 5; ++index) {
                    const Frame previous = synthetic(100, index);
                    const Frame last = synthetic(100, index + 1);
                    const auto expected = reference->step(previous, last);
                    const auto before = (*backend)->activity();
                    const auto computed = (*onAdapter)->step(previous, last);
                    const auto after = (*backend)->activity();
                    Assertions::require(expected.has_value() && computed.has_value(), "both backends must compute step {}", index);
                    Assertions::assertEqual(1, after.submissions - before.submissions);
                    Assertions::assertEqual(22, after.dispatches - before.dispatches);
                    Assertions::assertEqual(2 * 128 * 128 * 4, after.bytesPlaced - before.bytesPlaced);
                    Assertions::assertEqual(128 * 128 * 4, after.bytesFetched - before.bytesFetched);
                    for (std::size_t i = 0; i < expected->pixels().size(); ++i) {
                        largest = widened(largest, std::abs(expected->pixels()[i] - computed->pixels()[i]));
                    }
                }
                std::println("{}: largest pixel difference from the reference {:.3g}", (*backend)->device(), largest);
                Assertions::require(largest <= goldenTolerance, "{}: the largest difference is {}, above the tolerance of {}",
                                    (*backend)->device(), largest, goldenTolerance);
            }
        })
        .Execute();
}};

/// Where the weights of a version are: those of restricted terms, from version 8 on, are apart (ADR-022).
std::filesystem::path pathOf(std::string_view version) {
    const std::filesystem::path folder = std::filesystem::path{WORLDBOLT_MODELS_DIR};
    return (version == "v8" || version == "v9" ? folder / "restricted" : folder) / std::format("patch-predictor-{}.safetensors", version);
}

/// Whether the repository was taken with its weights under restricted terms, which nothing needs (ADR-022, point 2).
bool holdsRestrictedWeights() {
    return std::filesystem::exists(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "restricted");
}

/// The committed weights of a later version.
std::unique_ptr<PatchPredictor> loadVersion(std::string_view version) {
    const auto path = pathOf(version);
    auto model = PatchPredictor::load(path, std::make_shared<compute::ReferenceBackend>());
    Assertions::require(model.has_value(), "the committed weights of {} must give a model: {}", version, model ? "" : model.error().message);
    return std::move(*model);
}

/// The mean squared error of a model over 60 frames of seed 100, which no training used.
double errorOn(WorldModel& model, bool simulated) {
    std::unique_ptr<Source> source;
    if (simulated) {
        auto created = SimulatedUltrasoundSource::create({.geometry = {128, 128}, .frameCount = 60, .seed = 100});
        Assertions::require(created.has_value(), "the simulated source must be creatable");
        source = std::move(*created);
    } else {
        auto created = SyntheticUltrasoundSource::create({.geometry = {128, 128}, .frameCount = 60, .seed = 100});
        Assertions::require(created.has_value(), "the synthetic source must be creatable");
        source = std::move(*created);
    }
    MetricsSink metrics;
    Session session{*source, model};
    session.attach(metrics);
    Assertions::require(session.run().has_value(), "the session must run");
    return metrics.statistics().meanSquaredError;
}

const speclab::Register laterVersionsReproduceTraining{"Every committed version gives the output of what trained it", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-007")
        .Then("on the example each file carries, with the motion it carries when the model is told one, no pixel differs by more than the stated tolerance, and each model names its own file", [] {
            std::set<std::string> digests;
            std::vector<std::string_view> versions{"v1", "v2", "v3", "v4", "v5", "v6", "v7"};
            if (holdsRestrictedWeights()) {
                versions.insert(versions.end(), {"v8", "v9"});
            }
            for (const std::string_view version : versions) {
                const auto path = pathOf(version);
                const auto weights = compute::readSafetensors(path);
                Assertions::require(weights.has_value(), "the weights of {} must be readable", version);
                const compute::Tensor* previous = weights->find("golden.previous");
                const compute::Tensor* last = weights->find("golden.last");
                const compute::Tensor* expected = weights->find("golden.output");
                Assertions::require(previous != nullptr && last != nullptr && expected != nullptr, "{} carries a golden example", version);
                const auto model = loadVersion(version);
                Assertions::assertEqual(weights->sha256, model->weightsDigest());
                digests.insert(model->weightsDigest());
                // A model told the motion of the probe carries the motion of its example; the others carry none.
                const compute::Tensor* moved = weights->find("golden.motion");
                Assertions::require((moved != nullptr) == model->usesActions(), "{} carries a motion when, and only when, it is told one", version);
                PatchPredictor::Motion motion;
                if (moved != nullptr) {
                    Assertions::require(moved->floats()->size() == 2, "the motion of an example is two numbers");
                    motion = {.toLast = (*moved->floats())[0], .toNext = (*moved->floats())[1]};
                    Assertions::assertTrue(motion.toNext != 0.0, "the example of a model told the motion is one in which the probe moved");
                }
                const auto output = model->step(frameOf(*previous, 0), frameOf(*last, 1), motion);
                Assertions::require(output.has_value(), "{} must compute its example", version);
                float largest = 0.0F;
                for (std::size_t i = 0; i < output->pixels().size(); ++i) {
                    largest = widened(largest, std::abs(output->pixels()[i] - (*expected->floats())[i]));
                }
                std::println("{}: largest difference from what trained it {:.3g}", version, largest);
                Assertions::require(largest <= goldenTolerance, "{}: the largest difference is {}, above the tolerance of {}", version, largest,
                                    goldenTolerance);
            }
            Assertions::assertEqual(versions.size(), digests.size());
            const auto fourth = loadVersion("v4");
            const auto third = loadVersion("v3");
            Assertions::assertTrue(fourth->usesActions() && !third->usesActions(), "version 4 is the first that is told the motion of the probe");
        })
        .Execute();
}};

/// What a model scores over 120 frames of the simulated source under a swept probe, seed 100, which
/// no training used. `told` is whether the session tells the model how the probe moved.
double errorUnderSweep(WorldModel& model, double pulsation, double millimetres, double seconds, bool told = true) {
    model.reset();
    SimulatedUltrasoundConfig config;
    config.frameCount = 120;
    config.seed = 100;
    config.cavityPulsation = pulsation;
    const auto sweep = std::make_shared<SweepingProbe>(millimetres * 1e-3, seconds);
    auto source = SimulatedUltrasoundSource::create(config, sweep);
    Assertions::require(source.has_value(), "the source must be creatable");
    ScriptedActions actions{sweep, config.framesPerSecond};
    MetricsSink metrics;
    Session session{**source, model};
    session.attach(metrics);
    if (told) {
        session.setActions(actions);
    }
    Assertions::require(session.run().has_value(), "the session must run");
    return metrics.statistics().meanSquaredError;
}

const speclab::Register toldTheMotion{"Told how the probe moves, the patch predictor does better than shifted persistence", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-011")
        .Then("on tissue that stays in place under a swept probe, version 4 is below shifted persistence, the reference of its kind; on a fast sweep it is far below, where a model told nothing is above; and told nothing it loses what it gained", [] {
            constexpr double column = 0.040 / 128.0;
            PersistenceModel persistence;
            auto shifted = ProbeShiftModel::create(column);
            Assertions::require(shifted.has_value(), "the model must be creatable");
            const auto fourth = loadVersion("v4");
            fourth->seesColumnsOf(column);
            const auto second = loadVersion("v2");

            // Tissue that stays in place: what changes is where the probe is.
            const double still = errorUnderSweep(persistence, 0.0, 5.0, 4.0);
            const double stillShifted = errorUnderSweep(**shifted, 0.0, 5.0, 4.0);
            const double stillFourth = errorUnderSweep(*fourth, 0.0, 5.0, 4.0);
            const double stillSecond = errorUnderSweep(*second, 0.0, 5.0, 4.0);
            std::println("tissue in place, probe swept 5 mm in 4 s: persistence {:.6f}, shifted persistence {:.6f}, v2 {:.6f}, v4 {:.6f}", still, stillShifted,
                         stillSecond, stillFourth);
            Assertions::assertTrue(stillShifted < 0.5 * still, "knowing the motion more than halves the error of persistence");
            Assertions::assertTrue(stillFourth < stillShifted, "version 4 is below shifted persistence");
            Assertions::assertTrue(stillSecond > 1.5 * stillShifted, "a learned model told nothing is far above it");

            // A cavity that pulsates under a probe swept fast, 8 mm in 3 s: nearly two columns a frame at most.
            const double fast = errorUnderSweep(persistence, 0.2, 8.0, 3.0);
            const double fastShifted = errorUnderSweep(**shifted, 0.2, 8.0, 3.0);
            const double fastFourth = errorUnderSweep(*fourth, 0.2, 8.0, 3.0);
            const double fastSecond = errorUnderSweep(*second, 0.2, 8.0, 3.0);
            std::println("pulsating cavity, probe swept 8 mm in 3 s: persistence {:.6f}, shifted persistence {:.6f}, v2 {:.6f}, v4 {:.6f}", fast, fastShifted,
                         fastSecond, fastFourth);
            Assertions::assertTrue(fastFourth < 0.8 * fastShifted, "version 4 is below 0.8 times shifted persistence: it also predicts what the cavity does");
            Assertions::assertTrue(fastSecond > fastShifted, "version 2, told nothing, is above shifted persistence");

            // The same model on the same frames, told nothing: what it gained came from what it was told.
            const double untold = errorUnderSweep(*fourth, 0.2, 8.0, 3.0, false);
            std::println("the same, version 4 told nothing: {:.6f}", untold);
            Assertions::assertTrue(untold > 1.5 * fastFourth, "told nothing, version 4 loses what it gained");
            // And not knowing what a column covers is being told nothing.
            fourth->seesColumnsOf(0.0);
            Assertions::assertNear(untold, errorUnderSweep(*fourth, 0.2, 8.0, 3.0), 1e-12, "without the width of a column, a motion in metres tells nothing");
        })
        .Execute();
}};

/// What a model scores over 30 frames, a second, of a scene of the simulated source, with the seed
/// of its number: scenes from 301 on were used by no training, no validation and no choice.
double errorOnScene(WorldModel& model, std::uint64_t scene, bool swept) {
    model.reset();
    SimulatedUltrasoundConfig config = sceneOf(scene, {.frameCount = 30, .seed = scene});
    const auto sweep = swept ? std::make_shared<SweepingProbe>(0.005, 4.0) : nullptr;
    auto source = SimulatedUltrasoundSource::create(config, sweep);
    Assertions::require(source.has_value(), "scene {} must be a source", scene);
    MetricsSink metrics;
    Session session{**source, model};
    session.attach(metrics);
    std::optional<ScriptedActions> actions;
    if (sweep) {
        actions.emplace(sweep, config.framesPerSecond);
        session.setActions(*actions);
    }
    Assertions::require(session.run().has_value(), "the session must run");
    return metrics.statistics().meanSquaredError;
}

const speclab::Register holdsOnUnseenScenes{"Trained on many scenes, the patch predictor does better than both persistences on scenes it never saw", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-014")
        .Then("on six scenes no training used, with the probe still and with it swept, version 6 is below persistence and below shifted persistence on every one, and below version 4, trained on one scene, on their sum", [] {
            constexpr double column = 0.040 / 128.0;
            PersistenceModel persistence;
            auto shifted = ProbeShiftModel::create(column);
            Assertions::require(shifted.has_value(), "the model must be creatable");
            const auto sixth = loadVersion("v6");
            sixth->seesColumnsOf(column);
            const auto fourth = loadVersion("v4");
            fourth->seesColumnsOf(column);
            Assertions::assertTrue(sixth->usesActions(), "version 6 is told the motion of the probe, as version 4 is");
            std::size_t sixthBelow = 0;
            std::size_t fourthBelow = 0;
            double sumSixth = 0.0;
            double sumFourth = 0.0;
            double sumPersistence = 0.0;
            constexpr std::size_t runs = 12;
            for (const std::uint64_t scene : {301U, 302U, 303U, 304U, 305U, 306U}) {
                for (const bool swept : {false, true}) {
                    const double still = errorOnScene(persistence, scene, swept);
                    const double reference = swept ? std::min(still, errorOnScene(**shifted, scene, swept)) : still;
                    const double bySixth = errorOnScene(*sixth, scene, swept);
                    const double byFourth = errorOnScene(*fourth, scene, swept);
                    std::println("scene {}, probe {}: persistence {:.6f}, the better of the two persistences {:.6f}, v4 {:.6f}, v6 {:.6f}", scene,
                                 swept ? "swept" : "still", still, reference, byFourth, bySixth);
                    Assertions::assertTrue(bySixth < reference, std::format("version 6 is below both persistences on scene {}, probe {}", scene, swept ? "swept" : "still"));
                    sixthBelow += bySixth < reference ? 1U : 0U;
                    fourthBelow += byFourth < reference ? 1U : 0U;
                    sumSixth += bySixth;
                    sumFourth += byFourth;
                    sumPersistence += still;
                }
            }
            std::println("twelve runs on six unseen scenes: mean error of persistence {:.6f}, v4 {:.6f}, v6 {:.6f}; below both persistences: v4 {} of {}, v6 {} of {}",
                         sumPersistence / runs, sumFourth / runs, sumSixth / runs, fourthBelow, runs, sixthBelow, runs);
            Assertions::assertEqual(runs, sixthBelow);
            Assertions::assertTrue(sumSixth < sumFourth, "on scenes neither saw, the model trained on many scenes has the lower error");
            Assertions::assertTrue(sumSixth < 0.75 * sumPersistence, "and is a quarter below persistence at least, on average");
        })
        .Execute();
}};

const speclab::Register acquiredImagesCostLittleOnSimulatedOnes{"Trained on acquired images too, the patch predictor still holds on simulated scenes it never saw", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-024")
        .Then("on three scenes no training used, with the probe still and with it swept, versions 8 and 9 are below both persistences on every one, version 8 within a twentieth of version 6 on their sum and version 9 below it; each states the licence of the images it learned from, and that whoever made them is credited", [] {
            if (!holdsRestrictedWeights()) {
                std::println("the repository was taken without its weights under restricted terms: versions 8 and 9 are not looked at");
                return;
            }
            constexpr double column = 0.040 / 128.0;
            PersistenceModel persistence;
            auto shifted = ProbeShiftModel::create(column);
            Assertions::require(shifted.has_value(), "the model must be creatable");
            const auto sixth = loadVersion("v6");
            sixth->seesColumnsOf(column);
            const std::array<std::pair<std::string_view, double>, 2> versions{{{"v8", 1.05}, {"v9", 1.0}}}; // and the most of version 6 each may have
            for (const auto& [version, most] : versions) {
                const auto model = loadVersion(version);
                model->seesColumnsOf(column);
                const auto& terms = model->terms();
                Assertions::require(terms && terms->licence == "CC BY 4.0" && terms->limits == std::vector<std::string>{"attribution"} && terms->from == "Freehand US without trackers v2" && terms->read == "2026-12-26",
                                    "the terms of {} are those of the set, as they were read", version);
                double sum = 0.0;
                double sumSixth = 0.0;
                for (const std::uint64_t scene : {301U, 303U, 306U}) {
                    for (const bool swept : {false, true}) {
                        const double still = errorOnScene(persistence, scene, swept);
                        const double reference = swept ? std::min(still, errorOnScene(**shifted, scene, swept)) : still;
                        const double error = errorOnScene(*model, scene, swept);
                        const double bySixth = errorOnScene(*sixth, scene, swept);
                        std::println("scene {}, probe {}: the better of the two persistences {:.6f}, v6 {:.6f}, {} {:.6f}", scene, swept ? "swept" : "still", reference, bySixth, version, error);
                        Assertions::require(error < reference, "{} is below both persistences on scene {}, probe {}", version, scene, swept ? "swept" : "still");
                        sum += error;
                        sumSixth += bySixth;
                    }
                }
                Assertions::require(sum < most * sumSixth, "what {} learned of acquired images cost it little on simulated ones", version);
            }
        })
        .Execute();
}};

const speclab::Register toldTheMotionOnEveryBackend{"The patch predictor told the motion gives the same frames on every backend, within a tolerance", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-012")
        .Then("over five steps with a probe that moves, on the AVX2 backend and on every adapter, no pixel differs from the reference by more than the tolerance stated for the golden example", [] {
            const auto path = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v4.safetensors";
            const auto reference = loadVersion("v4");
            std::vector<std::shared_ptr<const compute::Backend>> backends;
            if (const auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits); avx2) {
                backends.push_back(*avx2);
            }
            if (const auto adapters = compute::enumerateVulkanAdapters(); adapters) {
                for (std::size_t adapter = 0; adapter < adapters->size(); ++adapter) {
                    if (const auto backend = compute::VulkanBackend::create(adapter, compute::hostDomain); backend) {
                        backends.push_back(*backend);
                    }
                }
            }
            for (const auto& backend : backends) {
                auto model = PatchPredictor::load(path, backend);
                Assertions::require(model.has_value(), "version 4 must load on {}", backend->name());
                float largest = 0.0F;
                for (std::uint64_t index = 0; index < 5; ++index) {
                    const Frame previous = synthetic(100, index);
                    const Frame last = synthetic(100, index + 1);
                    const PatchPredictor::Motion motion{.toLast = 0.4 * static_cast<double>(index) - 0.7, .toNext = 1.3 - 0.6 * static_cast<double>(index)};
                    const auto expected = reference->step(previous, last, motion);
                    const auto computed = (*model)->step(previous, last, motion);
                    Assertions::require(expected.has_value() && computed.has_value(), "both backends must compute step {}", index);
                    for (std::size_t i = 0; i < expected->pixels().size(); ++i) {
                        largest = widened(largest, std::abs(expected->pixels()[i] - computed->pixels()[i]));
                    }
                }
                std::println("version 4 on {}: largest pixel difference from the reference {:.3g}", backend->name(), largest);
                Assertions::require(largest <= goldenTolerance, "{}: the largest difference is {}, above the tolerance of {}", backend->name(), largest,
                                    goldenTolerance);
            }
        })
        .Execute();
}};

const speclab::Register looksSeveralFramesAhead{"The patch predictor predicts several frames ahead, carried in the latent space", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-015")
        .Then("the first frame is the frame of a step, bit for bit; the others are predicted without a frame being encoded, and are not those of a model given its own images; on every backend they are those of the reference within the tolerance", [] {
            const auto path = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";
            const auto reference = loadVersion("v6");
            const Frame previous = synthetic(100, 3);
            const Frame last = synthetic(100, 4);
            const PatchPredictor::Motion motion{.toLast = 0.4, .toNext = -1.3};
            const auto none = reference->ahead(previous, last, 0, motion);
            Assertions::require(none.has_value() && none->empty(), "no frame ahead is no frame");
            const auto one = reference->step(previous, last, motion);
            const auto four = reference->ahead(previous, last, 4, motion);
            Assertions::require(one.has_value() && four.has_value(), "the model must compute: {}", four ? "" : four.error().message);
            Assertions::assertEqual(4U, four->size());
            Assertions::assertTrue(std::ranges::equal(one->pixels(), four->front().pixels()), "the first frame ahead is the frame of a step");
            for (const Frame& frame : *four) {
                Assertions::assertTrue(frame.geometry() == last.geometry() && frame.sequence() == last.sequence() &&
                                           std::ranges::all_of(frame.pixels(), [](float pixel) { return pixel >= 0.0F && pixel <= 1.0F; }),
                                       "a frame ahead has the geometry and the number of the last frame, and intensities between 0 and 1");
            }
            Assertions::assertTrue(!std::ranges::equal((*four)[0].pixels(), (*four)[1].pixels()) && !std::ranges::equal((*four)[1].pixels(), (*four)[3].pixels()),
                                   "the frames ahead are not one frame repeated");
            // Asked for fewer, the model gives the first of the same frames: a frame does not depend on those after it.
            const auto two = reference->ahead(previous, last, 2, motion);
            Assertions::require(two.has_value() && two->size() == 2, "two frames ahead");
            Assertions::assertTrue(std::ranges::equal((*two)[1].pixels(), (*four)[1].pixels()), "the second frame is the same whether two or four are asked");
            // Carried through its own images, the model gives other frames: there the predicted frame is encoded again.
            const auto throughImages = reference->step(last, *one, {.toLast = motion.toNext, .toNext = 0.0});
            Assertions::require(throughImages.has_value(), "the model must compute a step from its own image");
            float apart = 0.0F;
            for (std::size_t i = 0; i < throughImages->pixels().size(); ++i) {
                apart = std::max(apart, std::abs(throughImages->pixels()[i] - (*four)[1].pixels()[i]));
            }
            Assertions::assertTrue(apart > 1e-3F, "carried in the latent space is not carried through images");
            // A model told nothing ignores the motion ahead as it does in a step.
            const auto third = loadVersion("v3");
            const auto told = third->ahead(previous, last, 3, motion);
            const auto untold = third->ahead(previous, last, 3);
            Assertions::require(told.has_value() && untold.has_value(), "version 3 must compute ahead");
            Assertions::assertTrue(std::ranges::equal(told->back().pixels(), untold->back().pixels()), "a model told nothing ignores a motion, ahead too");
            const auto mismatched = reference->ahead(previous, synthetic(100, 4, {64, 64}), 2);
            Assertions::assertTrue(!mismatched.has_value(), "two frames of two geometries are refused");

            std::vector<std::shared_ptr<const compute::Backend>> backends;
            if (const auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits); avx2) {
                backends.push_back(*avx2);
            }
            if (const auto adapters = compute::enumerateVulkanAdapters(); adapters) {
                for (std::size_t adapter = 0; adapter < adapters->size(); ++adapter) {
                    if (const auto backend = compute::VulkanBackend::create(adapter, compute::hostDomain); backend) {
                        backends.push_back(*backend);
                    }
                }
            }
            for (const auto& backend : backends) {
                auto model = PatchPredictor::load(path, backend);
                Assertions::require(model.has_value(), "version 6 must load on {}", backend->name());
                const auto computed = (*model)->ahead(previous, last, 4, motion);
                Assertions::require(computed.has_value() && computed->size() == 4, "{} must compute four frames ahead", backend->name());
                float largest = 0.0F;
                for (std::size_t step = 0; step < 4; ++step) {
                    for (std::size_t i = 0; i < (*four)[step].pixels().size(); ++i) {
                        largest = widened(largest, std::abs((*four)[step].pixels()[i] - (*computed)[step].pixels()[i]));
                    }
                }
                std::println("version 6, four frames ahead on {}: largest pixel difference from the reference {:.3g}", backend->name(), largest);
                Assertions::require(largest <= goldenTolerance, "{}: the largest difference is {}, above the tolerance of {}", backend->name(), largest,
                                    goldenTolerance);
            }
        })
        .Execute();
}};

const speclab::Register carriedUnderAMovingProbe{"A prediction carried in the latent space follows a probe that goes on moving", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-025")
        .Then("a motion of whole columns after the first frame ahead gives the frames of a probe that stays, displaced; no motion gives them bit for bit; a model told nothing ignores it; on three swept scenes no training used, three frames ahead, version 7 is below the last frame displaced as the probe moved, and nearer than when the motion after the first frame is not told", [] {
            const auto seventh = loadVersion("v7");
            const Frame previous = synthetic(100, 3);
            const Frame last = synthetic(100, 4);
            const PatchPredictor::Motion motion{.toLast = 0.4, .toNext = -1.3};
            const auto stays = seventh->ahead(previous, last, 3, motion);
            const auto saidToStay = seventh->ahead(previous, last, 3, motion, std::array{0.0, 0.0});
            const auto goesOn = seventh->ahead(previous, last, 3, motion, std::array{2.0, 3.0});
            Assertions::require(stays.has_value() && saidToStay.has_value() && goesOn.has_value(), "the model must compute ahead");
            Assertions::assertTrue(std::ranges::equal((*stays)[2].pixels(), (*saidToStay)[2].pixels()) && std::ranges::equal((*stays)[0].pixels(), (*goesOn)[0].pixels()),
                                   "no motion after the first frame changes nothing, and none changes the first");
            // Two columns, then three more: what was at column x + 5 is at column x. Away from the edge no column is made up.
            float apart = 0.0F;
            for (const auto& [step, columns] : {std::pair{1U, 2U}, std::pair{2U, 5U}}) {
                for (std::uint32_t y = 0; y < last.geometry().height; ++y) {
                    for (std::uint32_t x = 8; x + 16 < last.geometry().width; ++x) {
                        apart = std::max(apart, std::abs((*goesOn)[step].at(x, y) - (*stays)[step].at(x + columns, y)));
                    }
                }
            }
            Assertions::assertTrue(apart <= 1e-6F, std::format("the frames ahead are those of a probe that stays, displaced: {} apart", apart));
            const auto third = loadVersion("v3");
            const auto untold = third->ahead(previous, last, 3);
            const auto told = third->ahead(previous, last, 3, motion, std::array{2.0, 3.0});
            Assertions::require(untold.has_value() && told.has_value() && std::ranges::equal(untold->back().pixels(), told->back().pixels()), "a model told nothing ignores a motion");

            double displacedInAll = 0.0;
            double leftInAll = 0.0;
            double carriedInAll = 0.0;
            for (const std::uint64_t scene : {304U, 305U, 306U}) {
                const auto config = sceneOf(scene, {.frameCount = 40, .seed = scene});
                const auto sweep = std::make_shared<SweepingProbe>(5e-3, 4.0);
                auto source = SimulatedUltrasoundSource::create(config, sweep);
                Assertions::require(source.has_value(), "scene {} must be a source", scene);
                ScriptedActions actions{sweep, config.framesPerSecond};
                std::vector<Frame> frames;
                std::vector<double> columns;
                for (auto frame = (*source)->next(); frame; frame = (*source)->next()) {
                    columns.push_back(actions.actionBefore(frames.size()).probeLateralMetres / (*source)->description().metresPerColumn);
                    frames.push_back(std::move(*frame));
                }
                double displaced = 0.0;
                double left = 0.0;
                double carried = 0.0;
                double starts = 0.0;
                for (std::size_t from = 1; from + 3 < frames.size(); ++from, ++starts) {
                    const PatchPredictor::Motion moved{.toLast = columns[from], .toNext = columns[from + 1]};
                    const auto whereItGoes = seventh->ahead(frames[from - 1], frames[from], 3, moved, std::span{columns}.subspan(from + 2, 2));
                    const auto whereItWas = seventh->ahead(frames[from - 1], frames[from], 3, moved);
                    Assertions::require(whereItGoes.has_value() && whereItWas.has_value(), "three frames ahead must be computed");
                    const Frame shifted = shiftedAcross(frames[from], columns[from + 1] + columns[from + 2] + columns[from + 3]);
                    displaced += meanSquaredError(shifted, frames[from + 3]).value();
                    left += meanSquaredError(whereItWas->back(), frames[from + 3]).value();
                    carried += meanSquaredError(whereItGoes->back(), frames[from + 3]).value();
                }
                std::println("scene {}, swept, three frames ahead: the last frame displaced {:.6f}, v7 left where the first step was {:.6f}, v7 carried {:.6f}", scene,
                             displaced / starts, left / starts, carried / starts);
                Assertions::assertTrue(carried < displaced && carried < left, std::format("on scene {} version 7 follows the probe", scene));
                displacedInAll += displaced / starts;
                leftInAll += left / starts;
                carriedInAll += carried / starts;
            }
            std::println("over the three: {:.6f}, {:.6f} and {:.6f}", displacedInAll / 3, leftInAll / 3, carriedInAll / 3);
        })
        .Execute();
}};

const speclab::Register heldProbe{"A model gives the frames ahead of a probe that does what it was told once, then stays", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-026")
        .Then("shifted persistence displaces its frame once, however far; the patch predictor gives the frame it carries in the latent space; one frame ahead is the prediction of a step; a model that uses no action gives what it predicts", [] {
            const Frame previous = synthetic(100, 3);
            const Frame last = synthetic(100, 4);
            const double column = 1e-3;
            auto shift = ProbeShiftModel::create(column);
            Assertions::require(shift.has_value(), "shifted persistence must be creatable");
            Assertions::assertTrue(!(*shift)->predictHeld(2).has_value() && !(*shift)->predictHeld(0).has_value(), "nothing observed, or no frame asked, gives nothing");
            Assertions::require((*shift)->observe(last).has_value(), "a frame must be observed");
            (*shift)->act({.probeLateralMetres = 2.0 * column});
            const auto once = (*shift)->predict(1);
            const auto held = (*shift)->predictHeld(4);
            const auto goesOn = (*shift)->predict(4);
            Assertions::require(once.has_value() && held.has_value() && goesOn.has_value(), "shifted persistence must predict");
            Assertions::assertTrue(std::ranges::equal(once->pixels(), held->pixels()) && !std::ranges::equal(once->pixels(), goesOn->pixels()) && held->sequence() == last.sequence() + 4,
                                   "displaced once, with the number of the fourth frame");

            auto seventh = PatchPredictor::load(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v7.safetensors", std::make_shared<compute::ReferenceBackend>(), column);
            Assertions::require(seventh.has_value(), "version 7 must load");
            Assertions::assertTrue(!(*seventh)->predictHeld(3).has_value(), "nothing observed gives nothing");
            Assertions::require((*seventh)->observe(previous).has_value(), "a frame must be observed");
            (*seventh)->act({.probeLateralMetres = 0.5 * column});
            Assertions::require((*seventh)->observe(last).has_value(), "and another");
            (*seventh)->act({.probeLateralMetres = -1.25 * column});
            const auto carried = (*seventh)->ahead(previous, last, 3, {.toLast = 0.5, .toNext = -1.25});
            const auto asked = (*seventh)->predictHeld(3);
            const auto step = (*seventh)->predict(1);
            const auto heldStep = (*seventh)->predictHeld(1);
            Assertions::require(carried.has_value() && asked.has_value() && step.has_value() && heldStep.has_value(), "version 7 must predict");
            Assertions::assertTrue(std::ranges::equal(carried->back().pixels(), asked->pixels()) && asked->sequence() == last.sequence() + 3, "the third frame carried in the latent space");
            Assertions::assertTrue(std::ranges::equal(step->pixels(), heldStep->pixels()), "one frame ahead nothing differs");

            LinearExtrapolationModel linear;
            Assertions::require(linear.observe(previous).has_value() && linear.observe(last).has_value(), "two frames must be observed");
            Assertions::assertTrue(std::ranges::equal(linear.predict(3)->pixels(), linear.predictHeld(3)->pixels()), "a model that uses no action has one answer");
        })
        .Execute();
}};

const speclab::Register ninthLooksAhead{"Version 9 looks three frames ahead in its latent space on scenes it never saw", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-030")
        .Then("on three scenes no training used, with the probe still, version 9 carried in the latent space is, three frames ahead, below the last frame on each, and over the three below version 6 carried the same way", [] {
            const auto sixth = loadVersion("v6");
            const auto ninth = loadVersion("v9");
            const auto between = [](const Frame& x, const Frame& y) {
                double sum = 0.0;
                for (std::size_t i = 0; i < x.pixels().size(); ++i) {
                    const double difference = static_cast<double>(x.pixels()[i]) - static_cast<double>(y.pixels()[i]);
                    sum += difference * difference;
                }
                return sum / static_cast<double>(x.pixels().size());
            };
            double sixthInAll = 0.0;
            double ninthInAll = 0.0;
            for (const std::uint64_t scene : {301U, 302U, 303U}) {
                auto source = SimulatedUltrasoundSource::create(sceneOf(scene, {.frameCount = 24, .seed = scene}));
                Assertions::require(source.has_value(), "scene {} must be a source", scene);
                std::vector<Frame> frames;
                for (auto frame = (*source)->next(); frame; frame = (*source)->next()) {
                    frames.push_back(std::move(*frame));
                }
                double still = 0.0;
                double bySixth = 0.0;
                double byNinth = 0.0;
                for (std::size_t last = 1; last + 3 < frames.size(); ++last) {
                    const auto six = sixth->ahead(frames[last - 1], frames[last], 3);
                    const auto nine = ninth->ahead(frames[last - 1], frames[last], 3);
                    Assertions::require(six.has_value() && nine.has_value(), "both versions must compute three frames ahead");
                    still += between(frames[last], frames[last + 3]);
                    bySixth += between(six->back(), frames[last + 3]);
                    byNinth += between(nine->back(), frames[last + 3]);
                }
                std::println("scene {}, three frames ahead in the latent space, as a part of the last frame: v6 {:.4f}, v9 {:.4f}", scene, bySixth / still, byNinth / still);
                Assertions::assertTrue(byNinth < still, std::format("version 9 is below the last frame on scene {}", scene));
                sixthInAll += bySixth;
                ninthInAll += byNinth;
            }
            Assertions::assertTrue(ninthInAll < sixthInAll, "and below version 6 over the three");
        })
        .Execute();
}};

const speclab::Register trainedAheadSeesFurther{"Trained three frames ahead, the patch predictor is nearer to the frame that comes three frames later", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-016")
        .Then("on three scenes no training used, with the probe still, version 7 carried in the latent space is, three frames ahead, below the last frame on each scene, below version 6 carried the same way, and below itself carried through its own images", [] {
            const auto sixth = loadVersion("v6");
            const auto seventh = loadVersion("v7");
            const auto between = [](const Frame& x, const Frame& y) {
                double sum = 0.0;
                for (std::size_t i = 0; i < x.pixels().size(); ++i) {
                    const double difference = static_cast<double>(x.pixels()[i]) - static_cast<double>(y.pixels()[i]);
                    sum += difference * difference;
                }
                return sum / static_cast<double>(x.pixels().size());
            };
            // Sums over the scenes of the mean error of each scene: [frames ahead - 1].
            std::array<double, 3> lastFrame{};
            std::array<double, 3> sixthInLatents{};
            std::array<double, 3> seventhInLatents{};
            double seventhThroughImages = 0.0;
            for (const std::uint64_t scene : {301U, 302U, 303U}) {
                auto source = SimulatedUltrasoundSource::create(sceneOf(scene, {.frameCount = 24, .seed = scene}));
                Assertions::require(source.has_value(), "scene {} must be a source", scene);
                std::vector<Frame> frames;
                for (auto frame = (*source)->next(); frame; frame = (*source)->next()) {
                    frames.push_back(std::move(*frame));
                }
                Assertions::require(frames.size() == 24, "a scene of 24 frames");
                std::array<double, 3> still{};
                std::array<double, 3> bySixth{};
                std::array<double, 3> bySeventh{};
                double throughImages = 0.0;
                std::size_t starts = 0;
                for (std::size_t last = 1; last + 3 < frames.size(); ++last, ++starts) {
                    const auto six = sixth->ahead(frames[last - 1], frames[last], 3);
                    const auto seven = seventh->ahead(frames[last - 1], frames[last], 3);
                    Assertions::require(six.has_value() && seven.has_value(), "both versions must compute three frames ahead");
                    for (std::size_t step = 0; step < 3; ++step) {
                        still[step] += between(frames[last], frames[last + 1 + step]);
                        bySixth[step] += between((*six)[step], frames[last + 1 + step]);
                        bySeventh[step] += between((*seven)[step], frames[last + 1 + step]);
                    }
                    // Version 7 given its own images as if they were frames, three times.
                    const auto second = seventh->step(frames[last], seven->front());
                    Assertions::require(second.has_value(), "a step from a predicted image");
                    const auto third = seventh->step(seven->front(), *second);
                    Assertions::require(third.has_value(), "a step from two predicted images");
                    throughImages += between(*third, frames[last + 3]);
                }
                const auto count = static_cast<double>(starts);
                std::println("scene {}, {} starts, three frames ahead: the last frame {:.6f}, v6 in the latent space {:.6f}, v7 in the latent space {:.6f}, v7 through its "
                             "images {:.6f}; one frame ahead: v6 {:.6f}, v7 {:.6f}",
                             scene, starts, still[2] / count, bySixth[2] / count, bySeventh[2] / count, throughImages / count, bySixth[0] / count,
                             bySeventh[0] / count);
                Assertions::assertTrue(bySeventh[2] < still[2], std::format("three frames ahead, version 7 is below the last frame on scene {}", scene));
                for (std::size_t step = 0; step < 3; ++step) {
                    lastFrame[step] += still[step] / count;
                    sixthInLatents[step] += bySixth[step] / count;
                    seventhInLatents[step] += bySeventh[step] / count;
                }
                seventhThroughImages += throughImages / count;
            }
            std::println("over the three scenes, 1, 2 and 3 frames ahead: the last frame {:.6f} {:.6f} {:.6f}; v6 {:.6f} {:.6f} {:.6f}; v7 {:.6f} {:.6f} {:.6f}",
                         lastFrame[0] / 3, lastFrame[1] / 3, lastFrame[2] / 3, sixthInLatents[0] / 3, sixthInLatents[1] / 3, sixthInLatents[2] / 3,
                         seventhInLatents[0] / 3, seventhInLatents[1] / 3, seventhInLatents[2] / 3);
            Assertions::assertTrue(seventhInLatents[2] < sixthInLatents[2], "three frames ahead, the version trained ahead is below the one that was not");
            Assertions::assertTrue(seventhInLatents[2] < seventhThroughImages, "and is nearer carried in the latent space than through its own images");
            Assertions::assertTrue(seventhInLatents[2] < 0.75 * lastFrame[2], "and a quarter below the last frame at least");
            // One frame ahead neither is the lower everywhere: version 7 is on these three scenes, version 6 on the
            // sixteen recordings of the record of the weights. Nothing is asserted of it here.
        })
        .Execute();
}};

const speclab::Register predictsTheSameInHalf{"Kept in 16-bit floats, the patch predictor predicts nearly what it predicts in 32-bit floats", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-017")
        .Then("on two scenes no training used, with the probe still and swept, version 6 with every tensor kept in 16-bit floats has a mean squared error within a thousandth of that of the same weights in 32-bit floats; its frames are not the same frames, and differ by a few thousandths of an intensity at most", [] {
            const auto path = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";
            const auto single = loadVersion("v6");
            auto loaded = PatchPredictor::load(path, std::make_shared<compute::HalfBackend>());
            Assertions::require(loaded.has_value(), "version 6 must load on the half-precision backend: {}", loaded ? "" : loaded.error().message);
            const std::unique_ptr<PatchPredictor> half = std::move(*loaded);
            constexpr double column = 0.040 / 128.0;
            single->seesColumnsOf(column);
            half->seesColumnsOf(column);
            for (const std::uint64_t scene : {301U, 302U}) {
                for (const bool swept : {false, true}) {
                    const double inSingle = errorOnScene(*single, scene, swept);
                    const double inHalf = errorOnScene(*half, scene, swept);
                    std::println("scene {}, probe {}: error {:.8f} in 32-bit floats, {:.8f} kept in 16-bit floats: {:+.2e}, {:+.4f} % of it", scene, swept ? "swept" : "still",
                                 inSingle, inHalf, inHalf - inSingle, 100.0 * (inHalf - inSingle) / inSingle);
                    Assertions::assertTrue(std::abs(inHalf - inSingle) < 1e-3 * inSingle, "the error at 16 bits is within a thousandth of the error at 32");
                }
            }
            // One step, pixel by pixel: the two precisions do not give the same frame, and are near.
            const Frame previous = synthetic(100, 3);
            const Frame last = synthetic(100, 4);
            const auto wide = single->step(previous, last, {.toLast = 0.4, .toNext = -1.3});
            const auto narrow = half->step(previous, last, {.toLast = 0.4, .toNext = -1.3});
            Assertions::require(wide.has_value() && narrow.has_value(), "both must compute a step");
            float largest = 0.0F;
            for (std::size_t i = 0; i < wide->pixels().size(); ++i) {
                largest = widened(largest, std::abs(wide->pixels()[i] - narrow->pixels()[i]));
            }
            std::println("one step of version 6: the largest difference of a pixel between the two precisions is {:.2e}", largest);
            Assertions::assertTrue(largest > 0.0F && largest < 5e-3F, std::format("the frames differ, by a few thousandths of an intensity at most: {}", largest));
            // The frame it gives is itself held in 16-bit floats.
            Assertions::assertTrue(std::ranges::all_of(narrow->pixels(), [](float pixel) { return compute::keptInHalf(pixel) == pixel; }), "what the backend gives is in 16-bit floats");
        })
        .Execute();
}};

const speclab::Register runsInHalvesOnACard{"A model computed in 16-bit floats on a card keeps its figures", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-022")
        .Then("on every adapter that sums in 16-bit floats, over a scene no training used, the mean squared error of version 6 is within a thousandth of that of the same weights in 32-bit floats, and its frames are in 16-bit floats", [] {
            const auto adapters = compute::enumerateVulkanAdapters();
            const auto single = loadVersion("v6");
            constexpr double column = 0.040 / 128.0;
            single->seesColumnsOf(column);
            const double inSingle = errorOnScene(*single, 301, true);
            for (std::size_t adapter = 0; adapters && adapter < adapters->size(); ++adapter) {
                const auto backend = compute::VulkanBackend::create(adapter, compute::hostDomain, nullptr, compute::ElementType::Float16);
                if (!backend) {
                    std::println("adapter {} does not compute in 16-bit floats: {}", adapter, backend.error().message);
                    continue;
                }
                auto loaded = PatchPredictor::load(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors", *backend);
                Assertions::require(loaded.has_value(), "version 6 must load on {}: {}", (*backend)->device(), loaded ? "" : loaded.error().message);
                (*loaded)->seesColumnsOf(column);
                const double inHalf = errorOnScene(**loaded, 301, true);
                std::println("{}: error {:.8f} in 32-bit floats on the reference, {:.8f} summed in 16-bit floats: {:+.4f} % of it", (*backend)->device(), inSingle, inHalf, 100.0 * (inHalf - inSingle) / inSingle);
                Assertions::assertTrue(std::abs(inHalf - inSingle) < 1e-3 * inSingle, "the error is within a thousandth");
                const auto step = (*loaded)->step(synthetic(100, 3), synthetic(100, 4), {.toLast = 0.4, .toNext = -1.3});
                Assertions::require(step.has_value(), "a step must be computable");
                Assertions::assertTrue(std::ranges::all_of(step->pixels(), [](float pixel) { return compute::keptInHalf(pixel) == pixel; }), "what it gives is in 16-bit floats");
            }
        })
        .Execute();
}};

const speclab::Register keepsItsNextFrame{"A prediction asked further ahead does not take the place of the next frame the model holds", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-018")
        .Then("on a card, after the next frame is predicted and then the third ahead, what the model holds where it computed is still the next frame; and the third frame ahead is not the next", [] {
            const auto adapters = compute::enumerateVulkanAdapters();
            if (!adapters || adapters->empty()) {
                return; // no executor holds a prediction on this machine: there is nothing to keep
            }
            const auto backend = compute::VulkanBackend::create(0, compute::hostDomain);
            if (!backend) {
                return;
            }
            auto loaded = PatchPredictor::load(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors", *backend);
            Assertions::require(loaded.has_value(), "version 6 must load on the card");
            PatchPredictor& model = **loaded;
            Assertions::require(model.observe(synthetic(100, 3)).has_value() && model.observe(synthetic(100, 4)).has_value(), "the model must observe two frames");
            const auto next = model.predict(1);
            Assertions::require(next.has_value() && model.heldPrediction().has_value(), "the next frame is predicted, and held where it was computed");
            const auto held = model.heldPrediction()->rowsOfPatches.heldElements();
            const auto third = model.predict(3);
            Assertions::require(third.has_value(), "the third frame ahead must be predicted");
            Assertions::assertTrue(model.heldPrediction().has_value() && model.heldPrediction()->rowsOfPatches.heldElements() == held,
                                   "what is held is still the next frame, not the one asked further ahead");
            Assertions::assertTrue(!std::ranges::equal(third->pixels(), next->pixels()) && third->sequence() == next->sequence() + 2, "and the third frame ahead is another frame");
            // Asked again, the next frame takes its place as before.
            Assertions::require(model.predict(1).has_value() && model.heldPrediction().has_value(), "the next frame is held again when it is asked again");
        })
        .Execute();
}};

const speclab::Register saysWhatItsBricksTook{"The patch predictor says what each of its bricks took, where that can be read", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-019")
        .Then("on a backend that computes at once, each prediction publishes three parts, the encoder, the predictor and the decoder, whose times add up to no more than the prediction took and to no less than the kernels they ran; the frame predicted is the same with and without a stream; on a card the three parts are said by its backend, from its own clock, when it keeps one", [] {
            const std::filesystem::path sixth = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";
            const auto events = std::make_shared<EventStream>();
            const auto watched = std::make_shared<const compute::WatchedBackend>(std::make_shared<const compute::ReferenceBackend>(), events);
            Assertions::assertTrue(watched->computesAtOnce() && compute::ReferenceBackend{}.computesAtOnce(), "a backend of the processor computes an operation when it is asked for");
            auto loaded = PatchPredictor::load(sixth, watched);
            auto silent = PatchPredictor::load(sixth, std::make_shared<const compute::ReferenceBackend>());
            Assertions::require(loaded.has_value() && silent.has_value(), "version 6 must load");
            PatchPredictor& model = **loaded;
            model.tellBricks(events);
            for (PatchPredictor* each : {&model, &**silent}) {
                Assertions::require(each->observe(synthetic(100, 3)).has_value() && each->observe(synthetic(100, 4)).has_value(), "the model must observe two frames");
            }
            const Totals before = events->totals();
            const auto began = std::chrono::steady_clock::now();
            const auto predicted = model.predict(1);
            const auto whole = std::chrono::steady_clock::now() - began;
            Assertions::require(predicted.has_value(), "the next frame must be predicted");
            const Totals during = since(events->totals(), before);
            std::chrono::nanoseconds bricks{0};
            for (const std::string_view name : PatchPredictor::brickNames) {
                const auto part = during.parts.find(events->name(name));
                Assertions::require(part != during.parts.end() && part->second.times == 1 && part->second.total > std::chrono::nanoseconds{0}, "'{}' is said once, with a time", name);
                bricks += part->second.total;
            }
            // Where its time goes: the stages follow each other, and are the whole prediction but the call around it. Nothing is brought back here.
            const auto stagesOf = [](const Totals& of, EventStream& in) {
                std::array<std::chrono::nanoseconds, PatchPredictor::stageNames.size()> stages{};
                for (std::size_t stage = 0; stage < stages.size(); ++stage) {
                    const auto part = of.parts.find(in.name(PatchPredictor::stageNames[stage]));
                    Assertions::require(part != of.parts.end() && part->second.times == 1 && part->second.total >= std::chrono::nanoseconds{0}, "'{}' is said once",
                                        PatchPredictor::stageNames[stage]);
                    stages[stage] = part->second.total;
                }
                return stages;
            };
            const auto stages = stagesOf(during, *events);
            const auto all = std::accumulate(stages.begin(), stages.end(), std::chrono::nanoseconds{0});
            Assertions::assertTrue(all <= whole && bricks <= stages[2] && stages[3].count() == 0 && stages[4].count() == 0,
                                   std::format("the operations are computed when they are asked, and nothing is waited for: {} ns in stages of {} ns", all.count(),
                                               std::chrono::duration_cast<std::chrono::nanoseconds>(whole).count()));
            // Every kernel of the prediction but the sum and the bounds at its end is inside a brick.
            std::chrono::nanoseconds kernels{0};
            std::uint64_t count = 0;
            for (const auto& [executor, did] : during.executors) {
                kernels += did.computing;
                count += did.kernels;
            }
            Assertions::assertTrue(bricks <= whole && count > 0, "the bricks took no more than the prediction they are parts of");
            Assertions::assertTrue(bricks.count() >= kernels.count() * 9 / 10, std::format("and hold nearly all the time of its {} kernels: {} ns of bricks, {} ns of kernels", count, bricks.count(), kernels.count()));
            std::println("one prediction of version 6 on the reference backend: {} kernels, {:.3f} ms in its bricks of {:.3f} ms for the whole", count,
                         std::chrono::duration<double, std::milli>(bricks).count(), std::chrono::duration<double, std::milli>(whole).count());
            // Saying it changes nothing of what is computed.
            const auto plain = (*silent)->predict(1);
            Assertions::require(plain.has_value() && std::ranges::equal(plain->pixels(), predicted->pixels()), "the frame is the same with and without a stream");
            // Three frames ahead: the encoder once, the predictor and the decoder at each step of the way.
            const Totals beforeAhead = events->totals();
            Assertions::require(model.predict(3).has_value(), "the third frame ahead must be predicted");
            const Totals ahead = since(events->totals(), beforeAhead);
            Assertions::assertTrue(ahead.parts.at(events->name("brick encoder")).times == 3 && ahead.parts.at(events->name("brick decoder")).times == 3,
                                   "a prediction further ahead is the model fed its own predictions: each step of the way has its bricks");

            // Frames carried ahead in the latent space run the encoder once and the decoder for each: they are not said as the bricks of a prediction.
            const Totals beforeRollout = events->totals();
            Assertions::require(model.ahead(synthetic(100, 3), synthetic(100, 4), 3).has_value(), "three frames must be carried ahead");
            const Totals rollout = since(events->totals(), beforeRollout);
            for (const std::string_view name : PatchPredictor::brickNames) {
                Assertions::assertTrue(rollout.parts.at(events->name(name)).times == 0, std::format("'{}' is not said for frames carried ahead in the latent space", name));
            }
            const Totals sofar = events->totals();
            Assertions::assertTrue(sofar.parts.at(events->name("brick encoder")).times == sofar.parts.at(events->name("brick decoder")).times &&
                                       sofar.parts.at(events->name("brick encoder")).times == sofar.parts.at(events->name("brick predictor")).times,
                                   "so that the three bricks have run as many times as each other");
            // The latents computed again for a view are not a prediction: nothing is said of their bricks.
            const Totals beforeLatents = events->totals();
            Assertions::require(model.latentsOfPrediction().has_value(), "the latents of the step must be given");
            const Totals forAView = since(events->totals(), beforeLatents);
            Assertions::assertTrue(forAView.parts.at(events->name("brick encoder")).times == 0 && forAView.parts.at(events->name("brick predictor")).times == 0 &&
                                       std::ranges::any_of(forAView.executors, [](const auto& did) { return did.second.kernels > 0; }),
                                   "kernels ran, and no brick of a prediction was said");

            // On a card, kernels are recorded and computed together: the model says nothing of its bricks there.
            const auto adapters = compute::enumerateVulkanAdapters();
            if (!adapters || adapters->empty()) {
                return;
            }
            const auto cardEvents = std::make_shared<EventStream>();
            const auto card = compute::VulkanBackend::create(0, compute::hostDomain, cardEvents);
            if (!card) {
                return;
            }
            Assertions::assertTrue(!(*card)->computesAtOnce(), "a backend on an adapter does not compute an operation when it is asked for");
            auto onCard = PatchPredictor::load(sixth, *card);
            Assertions::require(onCard.has_value(), "version 6 must load on the card");
            (*onCard)->tellBricks(cardEvents);
            Assertions::require((*onCard)->observe(synthetic(100, 3)).has_value() && (*onCard)->observe(synthetic(100, 4)).has_value(), "the model must observe two frames");
            const Totals idle = cardEvents->totals();
            const auto start = std::chrono::steady_clock::now();
            const auto once = (*onCard)->predict(1);
            const auto took = std::chrono::steady_clock::now() - start;
            Assertions::require(once.has_value() && (*onCard)->latentsOfPrediction().has_value() && (*onCard)->passesOfPrediction().has_value(), "the model must predict on the card, and be looked at");
            const Totals of = since(cardEvents->totals(), idle);
            std::chrono::nanoseconds onItsClock{0};
            for (const std::string_view name : PatchPredictor::brickNames) {
                const auto part = of.parts.find(cardEvents->name(name));
                const bool said = part != of.parts.end() && part->second.times > 0;
                Assertions::assertTrue(said == (*card)->timesParts(), std::format("'{}' is said if the card keeps time, and not if it does not", name));
                if (said) {
                    Assertions::assertTrue(part->second.times == 1 && part->second.total > std::chrono::nanoseconds{0}, std::format("'{}' is said once, for the prediction and not for who looks", name));
                    onItsClock += part->second.total;
                    std::println("{} on {}: {:.4f} ms", name, (*card)->device(), std::chrono::duration<double, std::milli>(part->second.total).count());
                }
            }
            Assertions::assertTrue(onItsClock <= took, "the bricks took no more than the prediction they are parts of");
            // Where the time of a prediction goes when it is computed on a card: the bricks are between the submission and the end of the wait.
            const auto onTheCard = stagesOf(of, *cardEvents);
            const auto inAll = std::accumulate(onTheCard.begin(), onTheCard.end(), std::chrono::nanoseconds{0});
            Assertions::assertTrue(inAll <= took && onTheCard[4] > std::chrono::nanoseconds{0} && onItsClock <= onTheCard[3] + onTheCard[4],
                                   std::format("the card computes while it is waited for: {} ns of bricks, {} ns waited", onItsClock.count(), onTheCard[4].count()));
            std::string where;
            for (std::size_t stage = 0; stage < onTheCard.size(); ++stage) {
                where += std::format("{}{} {:.3f} ms", where.empty() ? "" : ", ", PatchPredictor::stageNames[stage], std::chrono::duration<double, std::milli>(onTheCard[stage]).count());
            }
            std::println("one prediction on {}, {:.3f} ms: {}", (*card)->device(), std::chrono::duration<double, std::milli>(took).count(), where);
            // A prediction that fails says no stage: a frame of another size cannot follow the last one.
            const Totals beforeFailure = cardEvents->totals();
            Assertions::assertTrue(!(*onCard)->step(synthetic(100, 3), synthetic(100, 4, {64, 64})).has_value(), "two frames of two sizes predict nothing");
            const Totals ofFailure = since(cardEvents->totals(), beforeFailure);
            Assertions::assertTrue(ofFailure.parts.at(cardEvents->name(PatchPredictor::stageNames[0])).times == 0, "and nothing is said of its time");
        })
        .Execute();
}};

const speclab::Register holdsItsWeightsAndNoMore{"A model on a watched backend holds its weights between two steps, and nothing once it is gone", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-020")
        .Then("what the stream says is held after the model is loaded is the bytes of its weights, as its bricks count them; a prediction takes more while it is made, and gives all of it back", [] {
            const auto events = std::make_shared<EventStream>();
            const auto watched = std::make_shared<const compute::WatchedBackend>(std::make_shared<const compute::ReferenceBackend>(), events);
            const auto held = [&] {
                const Totals totals = events->totals();
                const auto found = totals.held.find(compute::hostDomain.value);
                return found != totals.held.end() ? found->second : std::int64_t{0};
            };
            {
                auto loaded = PatchPredictor::load(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors", watched);
                Assertions::require(loaded.has_value(), "version 6 must load");
                PatchPredictor& model = **loaded;
                const PatchPredictor::Bricks bricks = model.bricks();
                const auto numbers = [](std::size_t inputs, std::size_t hidden, std::size_t outputs) { return inputs * hidden + hidden + hidden * outputs + outputs; };
                const auto weights = static_cast<std::int64_t>(4 * (numbers(bricks.pixels, bricks.encoderHidden, bricks.latent) +
                                                                    numbers(bricks.predictorInputs, bricks.predictorHidden, bricks.latent) +
                                                                    numbers(bricks.latent, bricks.decoderHidden, bricks.pixels)));
                Assertions::assertEqual(weights, held());
                Assertions::require(model.observe(synthetic(100, 3)).has_value() && model.observe(synthetic(100, 4)).has_value(), "the model must observe two frames");
                for (int step = 0; step < 3; ++step) {
                    Assertions::require(model.predict(1).has_value(), "the next frame must be predicted");
                    Assertions::assertEqual(weights, held());
                }
                const std::int64_t most = events->totals().mostHeld.at(compute::hostDomain.value);
                std::println("version 6 on a watched reference backend: {} bytes of weights held, {} at most while it predicts", weights, most);
                Assertions::assertTrue(most > weights, "a prediction takes memory while it is made");
            }
            Assertions::assertEqual(std::int64_t{0}, held());
        })
        .Execute();
}};

const speclab::Register computedBySeveral{"The bricks of the patch predictor are each computed by the backend they are given to", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-023")
        .Then("in every way of sharing them between two backends, the predictions, the frames carried ahead and what passes between the bricks are those of the reference within the tolerance of the other; a card says it was given and gave back what crosses, and no more; a model whose bricks have no backend is refused", [] {
            const std::filesystem::path sixth = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";
            const auto weights = compute::readSafetensors(sixth);
            Assertions::require(weights.has_value(), "version 6 must be readable");
            const std::shared_ptr<const compute::Backend> reference = std::make_shared<const compute::ReferenceBackend>();
            const Frame first = synthetic(7, 0);
            const Frame second = synthetic(7, 1);
            const PatchPredictor::Motion motion{.toLast = 0.75, .toNext = 1.25};
            struct Given {
                std::vector<float> numbers;
            };
            // Everything a model gives of two frames: the prediction, three frames ahead, and what passed.
            const auto givenBy = [&](PatchPredictor& model) {
                Given given;
                const auto add = [&](std::span<const float> more) { given.numbers.insert(given.numbers.end(), more.begin(), more.end()); };
                const auto next = model.step(first, second, motion);
                Assertions::require(next.has_value(), "a step must be computed: {}", next ? "" : next.error().message);
                add(next->pixels());
                const auto ahead = model.ahead(first, second, 3, motion);
                Assertions::require(ahead.has_value() && ahead->size() == 3, "three frames ahead must be computed: {}", ahead ? "" : ahead.error().message);
                for (const Frame& frame : *ahead) {
                    add(frame.pixels());
                }
                model.reset();
                Assertions::require(model.observe(first).has_value() && model.observe(second).has_value(), "two frames are observed");
                const auto passes = model.passesOfPrediction();
                const auto latents = model.latentsOfPrediction();
                Assertions::require(passes.has_value() && latents.has_value(), "what passes must be known");
                for (const compute::Tensor* tensor : {&passes->latents.before, &passes->latents.ofLast, &passes->latents.predicted, &passes->change, &latents->predicted}) {
                    add(*tensor->floats());
                }
                return given;
            };
            auto whole = PatchPredictor::create(*weights, reference);
            Assertions::require(whole.has_value() && (*whole)->computedByOne(), "one backend computes every brick");
            const Given expected = givenBy(**whole);
            const auto farthest = [&](PatchPredictor& model) {
                const Given given = givenBy(model);
                Assertions::require(given.numbers.size() == expected.numbers.size(), "as many numbers");
                double largest = 0.0;
                for (std::size_t i = 0; i < given.numbers.size(); ++i) {
                    largest = std::max(largest, static_cast<double>(std::abs(given.numbers[i] - expected.numbers[i])));
                }
                return largest;
            };
            const auto shared = [&](const std::shared_ptr<const compute::Backend>& other, unsigned ways) {
                return PatchPredictor::Backends{(ways & 1U) != 0 ? other : reference, (ways & 2U) != 0 ? other : reference, (ways & 4U) != 0 ? other : reference};
            };
            // Two of the reference: nothing is lost in what crosses, to the last bit.
            const std::shared_ptr<const compute::Backend> second_ = std::make_shared<const compute::ReferenceBackend>();
            for (unsigned ways = 1; ways < 7; ++ways) {
                auto model = PatchPredictor::create(*weights, shared(second_, ways));
                Assertions::require(model.has_value() && !(*model)->computedByOne(), "the bricks must be shared out");
                Assertions::assertEqual(0.0, farthest(**model));
            }
            constexpr double tolerance = 1e-5;
            if (auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits)) {
                const std::shared_ptr<const compute::Backend> other = std::move(*avx2);
                double largest = 0.0;
                for (unsigned ways = 1; ways < 7; ++ways) {
                    auto model = PatchPredictor::create(*weights, shared(other, ways));
                    Assertions::require(model.has_value(), "the bricks must be shared out");
                    largest = std::max(largest, farthest(**model));
                }
                std::println("bricks shared between the reference and AVX2, six ways: {:.2e} from the reference at most", largest);
                Assertions::require(largest <= tolerance, "the largest difference is {}, above {}", largest, tolerance);
            }
            if (const auto adapters = compute::enumerateVulkanAdapters(); adapters && !adapters->empty()) {
                const auto events = std::make_shared<EventStream>();
                if (const auto card = compute::VulkanBackend::create(0, compute::hostDomain, events)) {
                    double largest = 0.0;
                    for (unsigned ways = 1; ways < 7; ++ways) {
                        auto model = PatchPredictor::create(*weights, shared(*card, ways));
                        Assertions::require(model.has_value(), "the bricks must be shared out with the card");
                        largest = std::max(largest, farthest(**model));
                        // What the card is given and gives back at a step: what goes into its bricks from another, and what comes out.
                        const Totals before = events->totals();
                        Assertions::require((*model)->step(first, second, motion).has_value(), "a step must be computed");
                        const Totals during = since(events->totals(), before);
                        std::uint64_t placed = 0;
                        std::uint64_t fetched = 0;
                        for (const auto& [executor, did] : during.executors) {
                            placed += did.bytesPlaced;
                            fetched += did.bytesFetched;
                        }
                        const bool encodes = (ways & 1U) != 0;
                        const bool predicts = (ways & 2U) != 0;
                        const bool decodes = (ways & 4U) != 0;
                        const std::uint64_t frame = 4ULL * 128 * 128;
                        const std::uint64_t latent = 4ULL * (*model)->bricks().latent * 256;
                        const std::uint64_t in = (encodes ? 2 * frame : decodes ? frame : 0) + (predicts ? 4 * PatchPredictor::motionFeatures : 0) + (predicts && !encodes ? 2 * latent : 0) +
                                                 (decodes && !predicts ? latent : 0);
                        const std::uint64_t out = (encodes && !predicts ? 2 * latent : 0) + (predicts && !decodes ? latent : 0) + (decodes ? frame : 0);
                        Assertions::require(placed == in && fetched == out, "sharing {}: the card is given {} bytes and gives back {}, not {} and {}", ways, in, out, placed, fetched);
                    }
                    std::println("bricks shared between the reference and a card, six ways: {:.2e} from the reference at most", largest);
                    Assertions::require(largest <= tolerance, "the largest difference is {}, above {}", largest, tolerance);
                }
            }
            Assertions::assertTrue(!PatchPredictor::create(*weights, PatchPredictor::Backends{reference, nullptr, reference}).has_value(), "a brick needs a backend");
        })
        .Execute();
}};

const speclab::Register trainedOnTheSimulatedSource{"Trained on the simulated source, the patch predictor does better than both references on it", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-008")
        .Then("on a simulated stream kept out of training, versions 2 and 3 are below 0.8 times persistence, itself below linear extrapolation; version 1 is not", [] {
            PersistenceModel persistence;
            LinearExtrapolationModel linear;
            const double still = errorOn(persistence, true);
            const double extrapolated = errorOn(linear, true);
            const double first = errorOn(*loadVersion("v1"), true);
            const double second = errorOn(*loadVersion("v2"), true);
            const double third = errorOn(*loadVersion("v3"), true);
            std::println("simulated source: persistence {:.6f}, linear {:.6f}, v1 {:.6f}, v2 {:.6f}, v3 {:.6f}", still, extrapolated, first, second, third);
            Assertions::require(still < extrapolated, "persistence {} against linear extrapolation {}", still, extrapolated);
            Assertions::require(second < 0.8 * still, "version 2 {} against persistence {}", second, still);
            Assertions::require(third < 0.8 * still, "version 3 {} against persistence {}", third, still);
            // What version 1 never saw: it does worse than repeating the last frame.
            Assertions::require(first > still, "version 1 {} against persistence {}", first, still);
        })
        .Execute();
}};

const speclab::Register oneSourceIsNotTheOther{"A model trained on one source alone fails on the other, and one trained on both does not", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-009")
        .Then("on the synthetic stream, version 3 is below 0.8 times persistence, and version 2, trained on simulated frames only, is more than five times above it", [] {
            PersistenceModel persistence;
            const double still = errorOn(persistence, false);
            const double second = errorOn(*loadVersion("v2"), false);
            const double third = errorOn(*loadVersion("v3"), false);
            std::println("synthetic source: persistence {:.6f}, v2 {:.6f}, v3 {:.6f}", still, second, third);
            Assertions::require(third < 0.8 * still, "version 3 {} against persistence {}", third, still);
            // A limit recorded as it was measured: if it changes, the documents that state it must too.
            Assertions::require(second > 5.0 * still, "version 2 {} against persistence {}", second, still);
        })
        .Execute();
}};

const speclab::Register beatsTheReferences{"On a stream it was not trained on, the patch predictor does better than both reference predictors", "models,integration", [] {
    return speclab::Test("MOD-LEARNED-004")
        .Then("its mean squared error over 60 frames of seed 100 is below 0.8 times that of persistence, itself below linear extrapolation", [] {
            const auto run = [](WorldModel& model) {
                auto source = SyntheticUltrasoundSource::create({.geometry = {128, 128}, .frameCount = 60, .seed = 100});
                Assertions::require(source.has_value(), "the source must be creatable");
                MetricsSink metrics;
                Session session{**source, model};
                session.attach(metrics);
                Assertions::require(session.run().has_value(), "the session must run");
                return metrics.statistics();
            };
            const auto learned = loadModel();
            PersistenceModel persistence;
            LinearExtrapolationModel linear;
            const PredictionStatistics learnedFigures = run(*learned);
            const PredictionStatistics persistenceFigures = run(persistence);
            const PredictionStatistics linearFigures = run(linear);
            Assertions::assertEqual(58, learnedFigures.scoredFrames);
            Assertions::require(learnedFigures.meanSquaredError < 0.8 * persistenceFigures.meanSquaredError,
                                "learned {} against persistence {}", learnedFigures.meanSquaredError,
                                persistenceFigures.meanSquaredError);
            Assertions::require(persistenceFigures.meanSquaredError < linearFigures.meanSquaredError,
                                "persistence {} against linear extrapolation {}", persistenceFigures.meanSquaredError,
                                linearFigures.meanSquaredError);
        })
        .Execute();
}};

} // namespace
