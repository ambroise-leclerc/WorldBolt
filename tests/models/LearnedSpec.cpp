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
import worldbolt.sources;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;
import worldbolt.compute.avx2;
import worldbolt.compute.host;
import worldbolt.compute.inventory;
import worldbolt.compute.vulkan;
import worldbolt.compute.vulkan.backend;

namespace {

using namespace worldbolt;
using speclab::core::Assertions;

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
                largest = std::max(largest, std::abs(computed[i] - reference[i]));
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
                    largest = std::max(largest, std::abs(expected->pixels()[i] - computed->pixels()[i]));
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
                        largest = std::max(largest, std::abs(expected->pixels()[i] - computed->pixels()[i]));
                    }
                }
                std::println("{}: largest pixel difference from the reference {:.3g}", (*backend)->device(), largest);
                Assertions::require(largest <= goldenTolerance, "{}: the largest difference is {}, above the tolerance of {}",
                                    (*backend)->device(), largest, goldenTolerance);
            }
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
