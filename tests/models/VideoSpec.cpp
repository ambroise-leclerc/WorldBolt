// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/models
// Role: scenarios for the video encoder and its predictor: what the engine computes of it, against the same model
//       written out here, straight from its definition and without the engine; on every backend;
//       what the code of its publisher gave of published weights, where they were fetched; and
//       what it refuses.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.bricks;
import worldbolt.compute.avx2;
import worldbolt.compute.host;
import worldbolt.compute.vulkan;
import worldbolt.compute.vulkan.backend;
import worldbolt.compute.safetensors;
import worldbolt.compute.sha256;
import worldbolt.compute.lanes;
import worldbolt.models.video;

#include "SmallEncoder.hpp"
#include "SmallVideoEncoder.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::asFile;
using worldbolt::test::patterned;
using worldbolt::test::put;
using worldbolt::test::smallPredictor;
using worldbolt::test::smallVideoEncoder;
using worldbolt::test::Tensors;
using worldbolt::test::VideoSizes;

std::vector<float> smallVideo(const VideoShape& shape) {
    std::vector<float> pixels(shape.frames * 3 * shape.width * shape.height);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<float>(1.5 * patterned(i, 99));
    }
    return pixels;
}

using Rows = std::vector<std::vector<double>>;

/// The parts of the two models written straight from their definitions, in 64-bit floats and without
/// the engine.
struct ByDefinition {
    const Tensors& tensors;
    double epsilon;

    [[nodiscard]] std::vector<double> of(const std::string& name) const {
        const auto values = *tensors.at(name).floats();
        return std::vector<double>(values.begin(), values.end());
    }
    [[nodiscard]] Rows layer(const Rows& rows, const std::string& name) const {
        const std::vector<double> weight = of(name + ".weight");
        const std::vector<double> bias = of(name + ".bias");
        const std::size_t inputs = rows.front().size();
        Rows result(rows.size(), bias);
        for (std::size_t r = 0; r < rows.size(); ++r) {
            for (std::size_t out = 0; out < bias.size(); ++out) {
                for (std::size_t in = 0; in < inputs; ++in) {
                    result[r][out] += weight[out * inputs + in] * rows[r][in];
                }
            }
        }
        return result;
    }
    [[nodiscard]] Rows normalised(Rows rows, const std::string& name) const {
        const std::vector<double> weight = of(name + ".weight");
        const std::vector<double> bias = of(name + ".bias");
        for (std::vector<double>& row : rows) {
            const auto count = static_cast<double>(row.size());
            const double mean = std::accumulate(row.begin(), row.end(), 0.0) / count;
            double variance = 0.0;
            for (const double value : row) {
                variance += (value - mean) * (value - mean) / count;
            }
            for (std::size_t i = 0; i < row.size(); ++i) {
                row[i] = (row[i] - mean) / std::sqrt(variance + epsilon) * weight[i] + bias[i];
            }
        }
        return rows;
    }
    /// Queries or keys turned, for heads of 14 columns: columns 0 to 3 by the time, 4 to 7 by the row, 8 to 11 by the
    /// column. The angles of the four columns of a part are p, p / 100, p, p / 100: 10000 to the power of 0 and of 1/2.
    [[nodiscard]] static Rows turned(const Rows& rows, std::span<const compute::TokenPlace> places) {
        Rows result = rows;
        for (std::size_t token = 0; token < rows.size(); ++token) {
            const std::array<std::size_t, 3> place{places[token].time, places[token].row, places[token].column};
            for (std::size_t at = 0; at < rows[token].size(); ++at) {
                const std::size_t j = at % 14;
                if (j < 12) {
                    const double angle = static_cast<double>(place[j / 4]) / (j % 2 == 0 ? 1.0 : 100.0);
                    const double other = j % 2 == 0 ? -rows[token][at + 1] : rows[token][at - 1];
                    result[token][at] = rows[token][at] * std::cos(angle) + other * std::sin(angle);
                }
            }
        }
        return result;
    }
    /// Tokens through the blocks named `root`.0, `root`.1 and so on, with heads of 14 columns.
    [[nodiscard]] Rows throughBlocks(Rows tokens, std::span<const compute::TokenPlace> places, const std::string& root, std::size_t blocks) const {
        const std::size_t width = tokens.front().size();
        const auto added = [&](const Rows& more) {
            for (std::size_t t = 0; t < tokens.size(); ++t) {
                for (std::size_t i = 0; i < width; ++i) {
                    tokens[t][i] += more[t][i];
                }
            }
        };
        for (std::size_t block = 0; block < blocks; ++block) {
            const std::string prefix = std::format("{}.{}", root, block);
            const Rows before = normalised(tokens, prefix + ".norm1");
            const Rows queries = turned(layer(before, prefix + ".attention.query"), places);
            const Rows keys = turned(layer(before, prefix + ".attention.key"), places);
            const Rows values = layer(before, prefix + ".attention.value");
            Rows attended(tokens.size(), std::vector<double>(width));
            for (std::size_t first = 0; first < width; first += 14) {
                for (std::size_t t = 0; t < tokens.size(); ++t) {
                    std::vector<double> weights(tokens.size());
                    double total = 0.0;
                    for (std::size_t s = 0; s < tokens.size(); ++s) {
                        double product = 0.0;
                        for (std::size_t c = first; c < first + 14; ++c) {
                            product += queries[t][c] * keys[s][c];
                        }
                        weights[s] = std::exp(product / std::sqrt(14.0));
                        total += weights[s];
                    }
                    for (std::size_t s = 0; s < tokens.size(); ++s) {
                        for (std::size_t c = first; c < first + 14; ++c) {
                            attended[t][c] += weights[s] / total * values[s][c];
                        }
                    }
                }
            }
            added(layer(attended, prefix + ".attention.proj"));
            Rows hidden = layer(normalised(tokens, prefix + ".norm2"), prefix + ".mlp.fc1");
            for (std::vector<double>& row : hidden) {
                for (double& value : row) {
                    value = 0.5 * value * (1.0 + std::erf(value / std::numbers::sqrt2));
                }
            }
            added(layer(hidden, prefix + ".mlp.fc2"));
        }
        return tokens;
    }
};

std::vector<double> flattened(const Rows& rows) {
    std::vector<double> flat;
    for (const std::vector<double>& row : rows) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
}

/// The small encoder written straight from its definition.
std::vector<double> byDefinition(const Tensors& tensors, const VideoSizes& sizes, std::span<const float> pixels, double epsilon) {
    const ByDefinition definition{.tensors = tensors, .epsilon = epsilon};
    // The tokens: a convolution in time, rows and columns, whose step is its size.
    const std::size_t width = sizes.width();
    const VideoShape& shape = sizes.shape;
    const std::vector<double> kernel = definition.of("encoder.embeddings.patch_embeddings.proj.weight");
    const std::vector<double> kernelBias = definition.of("encoder.embeddings.patch_embeddings.proj.bias");
    Rows tokens;
    std::vector<compute::TokenPlace> places;
    for (std::size_t pt = 0; pt < shape.frames / sizes.together; ++pt) {
        for (std::size_t py = 0; py < shape.height / sizes.patch; ++py) {
            for (std::size_t px = 0; px < shape.width / sizes.patch; ++px) {
                std::vector<double> token = kernelBias;
                for (std::size_t out = 0; out < width; ++out) {
                    for (std::size_t c = 0; c < 3; ++c) {
                        for (std::size_t t = 0; t < sizes.together; ++t) {
                            for (std::size_t y = 0; y < sizes.patch; ++y) {
                                for (std::size_t x = 0; x < sizes.patch; ++x) {
                                    const std::size_t frame = pt * sizes.together + t;
                                    const std::size_t line = py * sizes.patch + y;
                                    const std::size_t column = px * sizes.patch + x;
                                    token[out] += kernel[(((out * 3 + c) * sizes.together + t) * sizes.patch + y) * sizes.patch + x] *
                                                  static_cast<double>(pixels[((frame * 3 + c) * shape.height + line) * shape.width + column]);
                                }
                            }
                        }
                    }
                }
                tokens.push_back(std::move(token));
                places.push_back({.time = pt, .row = py, .column = px});
            }
        }
    }
    return flattened(definition.normalised(definition.throughBlocks(std::move(tokens), places, "encoder.layer", sizes.blocks), "encoder.layernorm"));
}

/// The largest difference between two lists of as many numbers, each of which has to be a number.
template <typename Expected>
double largestDifference(std::span<const Expected> expected, std::span<const float> computed) {
    Assertions::require(expected.size() == computed.size(), "{} numbers were expected, {} were computed", expected.size(), computed.size());
    double largest = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double difference = std::abs(static_cast<double>(expected[i]) - static_cast<double>(computed[i]));
        Assertions::require(std::isfinite(difference), "number {} is not a number", i);
        largest = std::max(largest, difference);
    }
    return largest;
}

/// The tolerance on a backend other than the reference: that of the image encoder, which is made of
/// the same blocks.
constexpr double encoderTolerance = 5e-5;

/// Every backend this machine can use but the reference.
std::vector<std::shared_ptr<const compute::Backend>> otherBackends() {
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
    return backends;
}

const speclab::Register encodesAsDefined{"The video encoder gives what its definition gives", "models,integration", [] {
    return speclab::Test("MOD-VIDEO-001")
        .Then("on a small encoder of two blocks, every number of every token is the one the definition gives, written out without the engine; the tokens are named by their time, column and row; and the order of the frames counts", [] {
            const VideoSizes sizes;
            const Tensors tensors = smallVideoEncoder(sizes);
            const VideoEncoderConfig config{.heads = sizes.heads, .epsilon = 1e-6F};
            const auto reference = std::make_shared<const compute::ReferenceBackend>();
            const auto encoder = VideoEncoder::create(asFile(tensors), config, sizes.shape, reference);
            Assertions::require(encoder.has_value(), "the encoder must be assembled: {}", encoder ? "" : encoder.error().message);
            Assertions::assertTrue((*encoder)->patch() == 2 && (*encoder)->framesTogether() == 2 && (*encoder)->width() == 28 && (*encoder)->blocks() == 2 && (*encoder)->tokens() == 18,
                                   "the weights say the patch, the frames of a token, its width and the blocks; the shape, how many tokens");
            const std::vector<float> pixels = smallVideo(sizes.shape);
            const auto encoded = (*encoder)->encode(pixels);
            Assertions::require(encoded.has_value(), "the video must be encoded: {}", encoded ? "" : encoded.error().message);
            Assertions::assertTrue(encoded->times == 3 && encoded->across == 2 && encoded->down == 3, "three times, of three rows of two patches");
            const auto computed = *std::as_const(encoded->tokens).floats();
            const std::vector<double> expected = byDefinition(tensors, sizes, pixels, static_cast<double>(config.epsilon));
            const double largest = largestDifference(std::span<const double>{expected}, computed);
            const double spread = std::abs(std::ranges::max(expected, {}, [](double value) { return std::abs(value); }));
            std::println("a small video encoder of two blocks: the largest difference from its definition is {:.2e}, among numbers up to {:.2f}", largest, spread);
            Assertions::assertTrue(spread > 0.5, "the tokens are not all near zero: the comparison is of something");
            Assertions::require(largest <= 1e-5, "the largest difference is {}, above 1e-5", largest);
            Assertions::assertTrue(std::ranges::equal(encoded->at(2, 1, 0), computed.subspan((2 * 6 + 1) * 28, 28)) && encoded->at(3, 0, 0).empty() && encoded->at(0, 2, 0).empty(),
                                   "a token is found by its time, its column and its row, and there is none beyond");

            // The first two frames and the last two exchanged: the tokens are not the same ones in another order, since each is told its time.
            const std::size_t both = 2 * 3 * sizes.shape.width * sizes.shape.height;
            std::vector<float> exchanged = pixels;
            std::swap_ranges(exchanged.begin(), exchanged.begin() + static_cast<std::ptrdiff_t>(both), exchanged.end() - static_cast<std::ptrdiff_t>(both));
            const auto other = (*encoder)->encode(exchanged);
            Assertions::require(other.has_value(), "the other video must be encoded");
            Assertions::assertTrue(largestDifference(encoded->at(0, 0, 0), other->at(2, 0, 0)) > 1e-3, "a token depends on when its frames are, not only on what they show");
        })
        .Execute();
}};

const speclab::Register encodesOnEveryBackend{"The video encoder gives the same tokens on every backend, within a tolerance", "models,integration", [] {
    return speclab::Test("MOD-VIDEO-002")
        .Then("on the AVX2 backend and on every adapter the tokens are those of the reference backend within the tolerance", [] {
            const VideoSizes sizes{.heads = 4, .each = 16, .hidden = 96, .blocks = 3, .shape = {.frames = 8, .width = 10, .height = 6}};
            const compute::WeightsFile weights = asFile(smallVideoEncoder(sizes));
            const VideoEncoderConfig config{.heads = sizes.heads};
            const std::vector<float> pixels = smallVideo(sizes.shape);
            const auto encodedOn = [&](std::shared_ptr<const compute::Backend> backend) {
                const auto encoder = VideoEncoder::create(weights, config, sizes.shape, std::move(backend));
                Assertions::require(encoder.has_value(), "the encoder must be assembled: {}", encoder ? "" : encoder.error().message);
                const auto encoded = (*encoder)->encode(pixels);
                Assertions::require(encoded.has_value(), "the video must be encoded: {}", encoded ? "" : encoded.error().message);
                const auto values = *std::as_const(encoded->tokens).floats();
                return std::vector<float>(values.begin(), values.end());
            };
            const std::vector<float> expected = encodedOn(std::make_shared<const compute::ReferenceBackend>());
            for (const auto& backend : otherBackends()) {
                const double largest = largestDifference(std::span<const float>{expected}, encodedOn(backend));
                std::println("three blocks of a video encoder on {} {}: {:.2e} from the reference", backend->name(), backend->device(), largest);
                Assertions::require(largest <= encoderTolerance, "{}: the largest difference is {}, above the tolerance of {}", backend->name(), largest, encoderTolerance);
            }
        })
        .Execute();
}};

const speclab::Register refusesWhatDoesNotFit{"The video encoder refuses what it cannot encode", "models,unit", [] {
    return speclab::Test("MOD-VIDEO-003")
        .Then("a video that cannot be cut into blocks, one of another shape, weights with a tensor missing or misshapen, and heads that do not divide a token or leave no pair to turn are each refused", [] {
            const VideoSizes sizes;
            const Tensors tensors = smallVideoEncoder(sizes);
            const VideoEncoderConfig config{.heads = sizes.heads};
            const auto reference = std::make_shared<const compute::ReferenceBackend>();
            const auto refusal = [&](const Tensors& from, VideoEncoderConfig with, VideoShape shape) {
                const auto encoder = VideoEncoder::create(asFile(from), with, shape, reference);
                return encoder ? std::optional<ErrorCode>{} : std::optional{encoder.error().code};
            };
            for (const VideoShape& shape : {VideoShape{.frames = 5, .width = 4, .height = 6}, VideoShape{.frames = 6, .width = 5, .height = 6}, VideoShape{.frames = 6, .width = 4, .height = 7},
                                            VideoShape{.frames = 0, .width = 4, .height = 6}, VideoShape{}}) {
                Assertions::require(refusal(tensors, config, shape) == ErrorCode::InvalidArgument, "{} frames of {}x{} are refused", shape.frames, shape.width, shape.height);
            }
            // 28 numbers: not for 3 heads, nor none; for 14 heads, 2 columns each leave no pair for each of the three.
            for (const std::size_t heads : {0U, 3U, 14U}) {
                Assertions::require(refusal(tensors, {.heads = heads}, sizes.shape) == ErrorCode::InvalidArgument, "{} heads are refused", heads);
            }
            for (const std::string_view missing : {"encoder.embeddings.patch_embeddings.proj.bias", "encoder.layer.0.norm1.weight", "encoder.layer.1.attention.proj.weight", "encoder.layernorm.bias"}) {
                Tensors without = tensors;
                without.erase(std::string{missing});
                Assertions::require(refusal(without, config, sizes.shape) == ErrorCode::Format, "weights without '{}' are refused", missing);
            }
            Tensors noBlock = tensors;
            std::erase_if(noBlock, [](const auto& named) { return named.first.starts_with("encoder.layer."); });
            Assertions::assertTrue(refusal(noBlock, config, sizes.shape) == ErrorCode::Format, "weights with no block are refused");
            Tensors ofAnImage = tensors;
            ofAnImage.erase("encoder.embeddings.patch_embeddings.proj.weight");
            put(ofAnImage, "encoder.embeddings.patch_embeddings.proj.weight", {28, 3, 2, 2}, 7, 1.0);
            Assertions::assertTrue(refusal(ofAnImage, config, sizes.shape) == ErrorCode::Format, "a layer that cuts images and not videos is refused");
            Assertions::assertTrue(!VideoEncoder::create(asFile(tensors), config, sizes.shape, nullptr).has_value(), "no backend");

            const auto encoder = VideoEncoder::create(asFile(tensors), config, sizes.shape, reference);
            Assertions::require(encoder.has_value(), "the encoder must be assembled");
            const auto shorter = (*encoder)->encode(smallVideo({.frames = 4, .width = 4, .height = 6}));
            Assertions::assertTrue(!shorter.has_value() && shorter.error().code == ErrorCode::ShapeMismatch, "a video of another shape than the encoder was made for is refused");
        })
        .Execute();
}};

compute::Tensor someTokens(std::size_t rows, std::size_t width) {
    std::vector<float> values(rows * width);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(1.5 * patterned(i, 55));
    }
    auto tensor = compute::Tensor::fromFloats({rows, width}, values);
    Assertions::require(tensor.has_value(), "the tokens must be creatable");
    return *tensor;
}

const speclab::Register predictsAsDefined{"The video predictor gives what its definition gives", "models,integration", [] {
    return speclab::Test("MOD-VIDEO-005")
        .Then("from the tokens of what was seen it gives, for each place that is wanted, the numbers its definition gives, written out without the engine, on every backend; the place that is asked for and the row that stands for it count", [] {
            const Tensors tensors = smallPredictor(2);
            const VideoPredictorConfig config{.heads = 3, .epsilon = 1e-6F, .maskToken = 2};
            const std::vector<compute::TokenPlace> seen = placesOf(2, 3, 2);         // the times 0 and 1
            const std::vector<compute::TokenPlace> wanted = placesOf(1, 3, 2, 2);    // the time 2
            Assertions::assertTrue(seen.size() == 12 && wanted.size() == 6 && wanted.front() == compute::TokenPlace{.time = 2, .row = 0, .column = 0} &&
                                       wanted.back() == compute::TokenPlace{.time = 2, .row = 2, .column = 1},
                                   "the places of a time follow each other, row after row");
            const compute::Tensor tokens = someTokens(seen.size(), 28);
            const auto given = *tokens.floats();

            const ByDefinition definition{.tensors = tensors, .epsilon = static_cast<double>(config.epsilon)};
            Rows rows;
            for (std::size_t token = 0; token < seen.size(); ++token) {
                rows.emplace_back(given.begin() + static_cast<std::ptrdiff_t>(token * 28), given.begin() + static_cast<std::ptrdiff_t>((token + 1) * 28));
            }
            Rows hidden = definition.layer(rows, "predictor.embeddings.predictor_embeddings");
            const std::vector<double> masks = definition.of("predictor.embeddings.mask_tokens");
            hidden.resize(seen.size() + wanted.size(), std::vector<double>(masks.begin() + 2 * 42, masks.begin() + 3 * 42));
            std::vector<compute::TokenPlace> places = seen;
            places.insert(places.end(), wanted.begin(), wanted.end());
            const Rows all = definition.layer(definition.normalised(definition.throughBlocks(std::move(hidden), places, "predictor.layer", 2), "predictor.layernorm"), "predictor.proj");
            const std::vector<double> expected = flattened(Rows(all.begin() + static_cast<std::ptrdiff_t>(seen.size()), all.end()));

            const auto predictedOn = [&](std::shared_ptr<const compute::Backend> backend, VideoPredictorConfig with, std::span<const compute::TokenPlace> asked) {
                const auto predictor = VideoPredictor::create(asFile(tensors), with, seen, asked, std::move(backend));
                Assertions::require(predictor.has_value(), "the predictor must be assembled: {}", predictor ? "" : predictor.error().message);
                Assertions::assertTrue((*predictor)->width() == 28 && (*predictor)->blocks() == 2 && (*predictor)->seen() == 12 && (*predictor)->wanted() == asked.size(), "what it is, it says");
                const auto predicted = (*predictor)->predict(tokens);
                Assertions::require(predicted.has_value(), "the tokens must be predicted: {}", predicted ? "" : predicted.error().message);
                Assertions::require(predicted->shape()[0] == asked.size() && predicted->shape()[1] == 28, "a row for each place that is wanted");
                const auto values = *predicted->floats();
                return std::vector<float>(values.begin(), values.end());
            };
            const auto reference = std::make_shared<const compute::ReferenceBackend>();
            const std::vector<float> predicted = predictedOn(reference, config, wanted);
            const double largest = largestDifference(std::span<const double>{expected}, predicted);
            std::println("a small video predictor of two blocks: the largest difference from its definition is {:.2e}", largest);
            Assertions::require(largest <= 1e-5 && std::ranges::any_of(expected, [](double value) { return std::abs(value) > 0.5; }), "the largest difference is {}, above 1e-5", largest);
            for (const auto& backend : otherBackends()) {
                const double apart = largestDifference(std::span<const float>{predicted}, predictedOn(backend, config, wanted));
                std::println("a small video predictor on {} {}: {:.2e} from the reference", backend->name(), backend->device(), apart);
                Assertions::require(apart <= encoderTolerance, "{}: the largest difference is {}, above the tolerance of {}", backend->name(), apart, encoderTolerance);
            }
            Assertions::assertTrue(largestDifference(std::span<const float>{predicted}, predictedOn(reference, {.heads = 3, .maskToken = 0}, wanted)) > 1e-3, "another row for what is wanted, another prediction");
            Assertions::assertTrue(largestDifference(std::span<const float>{predicted}, predictedOn(reference, config, placesOf(1, 3, 2, 5))) > 1e-3, "what is predicted for a later time is something else");
        })
        .Execute();
}};

const speclab::Register refusesToPredict{"The video predictor refuses what it cannot predict", "models,unit", [] {
    return speclab::Test("MOD-VIDEO-006")
        .Then("no place seen or wanted, a place that is wanted and was seen, a row that the weights do not hold, heads that do not divide a token, a tensor missing or misshapen, and tokens that are not as many as was said are each refused", [] {
            const Tensors tensors = smallPredictor(1);
            const VideoPredictorConfig config{.heads = 3};
            const auto reference = std::make_shared<const compute::ReferenceBackend>();
            const std::vector<compute::TokenPlace> seen = placesOf(1, 2, 2);
            const std::vector<compute::TokenPlace> wanted = placesOf(1, 2, 2, 1);
            const auto refusal = [&](const Tensors& from, VideoPredictorConfig with, std::span<const compute::TokenPlace> known, std::span<const compute::TokenPlace> asked) {
                const auto predictor = VideoPredictor::create(asFile(from), with, known, asked, reference);
                return predictor ? std::optional<ErrorCode>{} : std::optional{predictor.error().code};
            };
            Assertions::assertTrue(refusal(tensors, config, {}, wanted) == ErrorCode::InvalidArgument && refusal(tensors, config, seen, {}) == ErrorCode::InvalidArgument, "nothing seen, nothing wanted");
            Assertions::assertTrue(refusal(tensors, config, seen, std::span{seen}.last(1)) == ErrorCode::InvalidArgument, "what was seen is not predicted");
            Assertions::assertTrue(refusal(tensors, {.heads = 3, .maskToken = 3}, seen, wanted) == ErrorCode::InvalidArgument, "the weights hold three rows, from 0");
            Assertions::assertTrue(refusal(tensors, {.heads = 5}, seen, wanted) == ErrorCode::InvalidArgument && refusal(tensors, {.heads = 0}, seen, wanted) == ErrorCode::InvalidArgument,
                                   "42 numbers for 5 heads, or for none");
            for (const std::string_view missing : {"predictor.embeddings.mask_tokens", "predictor.embeddings.predictor_embeddings.weight", "predictor.layer.0.mlp.fc1.bias", "predictor.layernorm.weight",
                                                   "predictor.proj.bias"}) {
                Tensors without = tensors;
                without.erase(std::string{missing});
                Assertions::require(refusal(without, config, seen, wanted) == ErrorCode::Format, "weights without '{}' are refused", missing);
            }
            Tensors misshapen = tensors;
            misshapen.erase("predictor.embeddings.mask_tokens");
            put(misshapen, "predictor.embeddings.mask_tokens", {3, 42}, 3, 1.0);
            Assertions::assertTrue(refusal(misshapen, config, seen, wanted) == ErrorCode::Format, "rows laid out otherwise");
            Assertions::assertTrue(!VideoPredictor::create(asFile(tensors), config, seen, wanted, nullptr).has_value(), "no backend");
            const auto predictor = VideoPredictor::create(asFile(tensors), config, seen, wanted, reference);
            Assertions::require(predictor.has_value(), "the predictor must be assembled");
            for (const auto& [rows, width] : {std::pair{3U, 28U}, std::pair{4U, 27U}}) {
                const auto refused = (*predictor)->predict(someTokens(rows, width));
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::ShapeMismatch, "{} tokens of {} numbers are refused", rows, width);
            }
        })
        .Execute();
}};

/// The video of the examples: frames of 256 x 256 numbers between -2 and 2 in three channels, each a
/// formula of whole numbers, so that the code of the publisher and the workshop are given the same
/// numbers.
std::vector<float> videoOfTheExample(std::size_t frames) {
    constexpr std::size_t side = 256;
    std::vector<float> pixels;
    pixels.reserve(frames * 3 * side * side);
    for (std::size_t f = 0; f < frames; ++f) {
        for (std::size_t c = 0; c < 3; ++c) {
            for (std::size_t y = 0; y < side; ++y) {
                for (std::size_t x = 0; x < side; ++x) {
                    const std::size_t level = (7 * x + 13 * y + 101 * c + 37 * f + 3 * ((x * y) % 97)) % 256;
                    pixels.push_back(static_cast<float>(static_cast<double>(level) / 255.0 * 4.0 - 2.0));
                }
            }
        }
    }
    return pixels;
}

/// The tolerance of a published model against the example its publisher's code computed, for tokens
/// whose numbers go up to about 30. That code sums in 32-bit floats, in an order of its own, through
/// twenty-four blocks and, for the predictor, twelve more.
constexpr double publishedTolerance = 5e-4;

/// What may compute a published model of 1.2 GiB in a scenario, in the order it is tried: the cards of
/// the machine, then the fastest of what its processor has. A software rasteriser is left out: it
/// takes minutes.
std::vector<std::shared_ptr<const compute::Backend>> backendsToTry() {
    std::vector<std::shared_ptr<const compute::Backend>> backends;
    if (const auto adapters = compute::enumerateVulkanAdapters(); adapters) {
        for (std::size_t adapter = 0; adapter < adapters->size(); ++adapter) {
            const std::uint32_t type = (*adapters)[adapter].deviceType;
            if (type == 1 || type == 2) {
                if (auto card = compute::VulkanBackend::create(adapter, compute::hostDomain); card) {
                    backends.push_back(std::move(*card));
                }
            }
        }
    }
    if (auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits); avx2) {
        backends.push_back(std::move(*avx2));
    } else {
        backends.push_back(std::make_shared<const compute::ReferenceBackend>());
    }
    return backends;
}

/// What `compute` gives on the first backend that can: a card may have too little memory left for the
/// weights. One that cannot is said, with its reason; when none can, the scenario fails.
template <typename Compute>
auto onTheFirstThatCan(Compute&& compute) {
    std::string reasons;
    for (const auto& backend : backendsToTry()) {
        const std::string name = std::format("{}{}", backend->name(), backend->device().empty() ? std::string{} : std::format(" ({})", backend->device()));
        auto computed = compute(backend);
        if (computed) {
            return std::pair{name, std::move(*computed)};
        }
        std::println("not computed on {}: {}", name, computed.error().message);
        reasons += std::format("{}: {}; ", name, computed.error().message);
    }
    Assertions::require(false, "no backend computed it: {}", reasons);
    std::unreachable();
}

/// What the code of the publisher of V-JEPA 2 ViT-L gave once, kept with the workshop.
struct PublishedExample {
    compute::WeightsFile file;
    std::vector<compute::TokenPlace> places; ///< Of the tokens it kept.

    [[nodiscard]] std::string said(std::string_view key) const {
        const auto found = file.metadata.find(key);
        Assertions::require(found != file.metadata.end(), "the example says its '{}'", key);
        return found->second;
    }
    [[nodiscard]] std::span<const float> numbers(std::string_view name, std::size_t count) const {
        const compute::Tensor* tensor = file.find(name);
        Assertions::require(tensor != nullptr && tensor->elementCount() == count, "the example holds {} numbers named '{}'", count, name);
        return *tensor->floats();
    }

    [[nodiscard]] static PublishedExample read(std::string_view name, std::string_view heads, std::span<const float> pixels) {
        auto file = compute::readSafetensors(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "published" / name);
        Assertions::require(file.has_value(), "the example must be readable: {}", file ? "" : file.error().message);
        PublishedExample example{.file = std::move(*file), .places = {}};
        Assertions::assertEqual(std::string{"worldbolt.published-example.v1"}, example.said("format"));
        Assertions::assertTrue(example.said("model").contains("facebook/vjepa2-vitl-fpc64-256") && example.said("licence_stated_by_the_repository") == "mit" &&
                                   example.said("computed_with").contains("transformers") && example.said("computed_with").contains("PyTorch") && !example.said("computed_on").empty() &&
                                   example.said("heads") == heads && example.said("epsilon") == "1e-6",
                               "the example says what it is of, under what licence its repository states, and what computed it");
        // The places the example kept, as "time,column,row;time,column,row".
        for (const auto part : std::views::split(example.said("places"), ';')) {
            std::array<std::size_t, 3> place{};
            std::size_t which = 0;
            for (const auto number : std::views::split(part, ',')) {
                const std::string_view text{number.begin(), number.end()};
                Assertions::require(which < 3 && std::from_chars(text.data(), text.data() + text.size(), place[which]).ec == std::errc{}, "a place is a time, a column and a row: '{}'", text);
                ++which;
            }
            Assertions::require(which == 3, "a place is three numbers");
            example.places.push_back({.time = place[0], .row = place[2], .column = place[1]});
        }
        Assertions::assertEqual(example.said("video_sha256"), compute::sha256(std::span{reinterpret_cast<const std::uint8_t*>(pixels.data()), pixels.size() * sizeof(float)}));
        return example;
    }

    /// The weights it was computed from, part by part, where they were fetched. They are never
    /// committed: where they were not, nothing more is checked, and that is said.
    [[nodiscard]] std::optional<compute::WeightsByParts> fetchedWeights() const {
        const auto fetched = std::filesystem::path{WORLDBOLT_FETCHED_WEIGHTS_DIR} / "huggingface" / "facebook" / "vjepa2-vitl-fpc64-256" / said("revision") / "model.safetensors";
        std::error_code ignored;
        if (!std::filesystem::exists(fetched, ignored)) {
            std::println("the weights of {} were not fetched ({}): the engine is not compared with the example here", said("model"), fetched.string());
            return std::nullopt;
        }
        auto lane = compute::MappedLane::open(fetched);
        Assertions::require(lane.has_value(), "the fetched weights must be mappable");
        auto parts = compute::WeightsByParts::open(std::move(*lane));
        Assertions::require(parts.has_value(), "the fetched weights must be readable by parts: {}", parts ? "" : parts.error().message);
        Assertions::assertEqual(said("weights_sha256"), parts->sha256());
        return std::move(*parts);
    }
};

/// The mean of rows of `width` numbers.
std::vector<float> meanOf(std::span<const float> rows, std::size_t width) {
    std::vector<float> mean(width);
    const std::size_t count = rows.size() / width;
    for (std::size_t i = 0; i < width; ++i) {
        double sum = 0.0;
        for (std::size_t row = 0; row < count; ++row) {
            sum += static_cast<double>(rows[row * width + i]);
        }
        mean[i] = static_cast<float>(sum / static_cast<double>(count));
    }
    return mean;
}

const speclab::Register reproducesAPublishedModel{"The engine gives what the code of its publisher gives of a published video encoder", "models,integration", [] {
    return speclab::Test("MOD-VIDEO-004")
        .Then("the example kept with the workshop is of the video its formula gives; and where the published weights were fetched, read part by part, the tokens of six places and the mean of all the tokens are those of the example within the tolerance", [] {
            const std::vector<float> pixels = videoOfTheExample(8);
            const PublishedExample example = PublishedExample::read("vjepa2-vitl.example.safetensors", "16", pixels);
            Assertions::require(example.places.size() == 6, "six places were kept");
            const auto wanted = example.numbers("example.of_places", 6UL * 1024);
            const auto wantedMean = example.numbers("example.mean_of_tokens", 1024);
            const auto parts = example.fetchedWeights();
            if (!parts) {
                return;
            }
            struct Encoding {
                VideoEncoder::Encoded tokens;
                double seconds{0.0};
            };
            const auto [backend, encoding] = onTheFirstThatCan([&](const std::shared_ptr<const compute::Backend>& on) -> Result<Encoding> {
                const auto encoder = VideoEncoder::create(*parts, {.heads = 16, .epsilon = 1e-6F}, {.frames = 8, .width = 256, .height = 256}, on);
                if (!encoder) {
                    return std::unexpected(encoder.error());
                }
                Assertions::assertTrue((*encoder)->blocks() == 24 && (*encoder)->width() == 1024 && (*encoder)->patch() == 16 && (*encoder)->framesTogether() == 2 && (*encoder)->tokens() == 1024,
                                       "twenty-four blocks, tokens of 1024 numbers, blocks of 2 frames of 16 x 16 pixels, 4 x 16 x 16 of them");
                const auto began = std::chrono::steady_clock::now();
                auto encoded = (*encoder)->encode(pixels);
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                if (!encoded) {
                    return std::unexpected(encoded.error());
                }
                return Encoding{.tokens = std::move(*encoded), .seconds = seconds};
            });
            double largest = 0.0;
            for (std::size_t index = 0; index < example.places.size(); ++index) {
                const auto& place = example.places[index];
                largest = std::max(largest, largestDifference(wanted.subspan(index * 1024, 1024), encoding.tokens.at(place.time, place.column, place.row)));
            }
            const double ofTheMean = largestDifference(wantedMean, std::span<const float>{meanOf(*encoding.tokens.tokens.floats(), 1024)});
            std::println("{} on {}: the largest difference from what its publisher's code gives is {:.2e}, of the mean {:.2e}; 8 frames encoded in {:.2f} s; at most {} MiB of the weights held in host memory",
                         example.said("model"), backend, largest, ofTheMean, encoding.seconds,
                         parts->mostHeldBytes() >> 20U);
            Assertions::require(largest <= publishedTolerance && ofTheMean <= publishedTolerance, "{}: the largest differences are {} and {}, above the tolerance of {}", backend, largest,
                                ofTheMean, publishedTolerance);
        })
        .Execute();
}};

const speclab::Register reproducesAPublishedPredictor{"The engine gives what the code of its publisher gives of a published video predictor", "models,integration", [] {
    return speclab::Test("MOD-VIDEO-007")
        .Then("from 4 frames that are encoded alone, the tokens predicted for the two times that follow are, where the published weights were fetched, those of the example within the tolerance: the tokens of four places and the mean of all", [] {
            const std::vector<float> pixels = videoOfTheExample(4);
            const PublishedExample example = PublishedExample::read("vjepa2-vitl-predictor.example.safetensors", "12", pixels);
            Assertions::require(example.places.size() == 4 && example.said("mask_token") == "1", "four places were kept, and the row that stands for what is wanted is said");
            const auto wantedOfPlaces = example.numbers("example.of_places", 4UL * 1024);
            const auto wantedMean = example.numbers("example.mean_of_tokens", 1024);
            const auto parts = example.fetchedWeights();
            if (!parts) {
                return;
            }
            const std::vector<compute::TokenPlace> seen = placesOf(2, 16, 16);
            const std::vector<compute::TokenPlace> wanted = placesOf(2, 16, 16, 2);
            struct Prediction {
                compute::Tensor tokens;
                double seconds{0.0};
            };
            const auto [backend, prediction] = onTheFirstThatCan([&](const std::shared_ptr<const compute::Backend>& on) -> Result<Prediction> {
                const auto encoder = VideoEncoder::create(*parts, {.heads = 16, .epsilon = 1e-6F}, {.frames = 4, .width = 256, .height = 256}, on);
                if (!encoder) {
                    return std::unexpected(encoder.error());
                }
                const auto encoded = (*encoder)->encode(pixels);
                const auto predictor = VideoPredictor::create(*parts, {.heads = 12, .epsilon = 1e-6F, .maskToken = 1}, seen, wanted, on);
                if (!encoded || !predictor) {
                    return std::unexpected(!encoded ? encoded.error() : predictor.error());
                }
                Assertions::assertTrue((*predictor)->blocks() == 12 && (*predictor)->width() == 1024, "twelve blocks, and tokens of 1024 numbers");
                const auto began = std::chrono::steady_clock::now();
                auto predicted = (*predictor)->predict(encoded->tokens);
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                if (!predicted) {
                    return std::unexpected(predicted.error());
                }
                return Prediction{.tokens = std::move(*predicted), .seconds = seconds};
            });
            const auto values = *prediction.tokens.floats();
            double largest = 0.0;
            for (std::size_t index = 0; index < example.places.size(); ++index) {
                const auto row = static_cast<std::size_t>(std::ranges::find(wanted, example.places[index]) - wanted.begin());
                Assertions::require(row < wanted.size(), "a place of the example is one that was asked for");
                largest = std::max(largest, largestDifference(wantedOfPlaces.subspan(index * 1024, 1024), values.subspan(row * 1024, 1024)));
            }
            const double ofTheMean = largestDifference(wantedMean, std::span<const float>{meanOf(values, 1024)});
            std::println("{} on {}: the largest difference from what its publisher's code gives is {:.2e}, of the mean {:.2e}; 512 tokens predicted from 512 in {:.2f} s", example.said("model"),
                         backend, largest, ofTheMean, prediction.seconds);
            Assertions::require(largest <= publishedTolerance && ofTheMean <= publishedTolerance, "{}: the largest differences are {} and {}, above the tolerance of {}", backend, largest,
                                ofTheMean, publishedTolerance);
        })
        .Execute();
}};

const speclab::Register preparesFrames{"The frames of a stream are brought to what a video encoder is given", "models,unit", [] {
    return speclab::Test("MOD-VIDEO-008")
        .Then("a frame is stretched linearly to the side that is asked, its edges where they were, its grey in three channels each brought to the scale of the publisher; frames of two sizes and an empty video are refused", [] {
            const auto frameOf = [](std::uint32_t width, std::uint32_t height, const auto& value) {
                auto frame = Frame::create({width, height}, 0, {});
                Assertions::require(frame.has_value(), "a frame must be creatable");
                for (std::uint32_t y = 0; y < height; ++y) {
                    for (std::uint32_t x = 0; x < width; ++x) {
                        frame->at(x, y) = static_cast<float>(value(x, y));
                    }
                }
                return *frame;
            };
            // A frame that is a plane stays the same plane, but where it is asked beyond the centre of its last pixels.
            const std::vector<Frame> ramps{frameOf(8, 4, [](double x, double y) { return 0.1 * x + 0.05 * y; }), frameOf(8, 4, [](double, double) { return 0.485; })};
            const auto video = videoOf(ramps, 16);
            Assertions::require(video.has_value() && video->size() == 2 * 3 * 16 * 16, "two frames of three channels of 16 x 16");
            constexpr std::array<double, 3> mean{0.485, 0.456, 0.406};
            constexpr std::array<double, 3> spread{0.229, 0.224, 0.225};
            for (std::size_t channel = 0; channel < 3; ++channel) {
                for (std::size_t y = 0; y < 16; ++y) {
                    for (std::size_t x = 0; x < 16; ++x) {
                        const double column = std::clamp((static_cast<double>(x) + 0.5) / 2.0 - 0.5, 0.0, 7.0);
                        const double row = std::clamp((static_cast<double>(y) + 0.5) / 4.0 - 0.5, 0.0, 3.0);
                        const std::size_t at = (channel * 16 + y) * 16 + x;
                        Assertions::assertNear((0.1 * column + 0.05 * row - mean[channel]) / spread[channel], static_cast<double>((*video)[at]), 1e-5, "the plane, in the scale of its channel");
                        Assertions::assertNear((0.485 - mean[channel]) / spread[channel], static_cast<double>((*video)[3 * 256 + at]), 1e-5, "one grey stays one grey");
                    }
                }
            }
            // At its own size a frame is not changed.
            const std::vector<Frame> square{frameOf(4, 4, [](double x, double y) { return patterned(static_cast<std::size_t>(4 * y + x), 7); })};
            const auto same = videoOf(square, 4);
            for (std::size_t i = 0; i < 16; ++i) {
                Assertions::assertNear((static_cast<double>(square[0].pixels()[i]) - 0.485) / 0.229, static_cast<double>((*same)[i]), 1e-5, "its own pixels");
            }
            Assertions::assertTrue(!videoOf({}, 4) && !videoOf(square, 0), "no frame, or no side");
            const std::vector<Frame> mixed{square[0], ramps[0]};
            Assertions::assertTrue(!videoOf(mixed, 4) && videoOf(mixed, 4).error().code == ErrorCode::ShapeMismatch, "frames of two sizes are no video");
        })
        .Execute();
}};

} // namespace
