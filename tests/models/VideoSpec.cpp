// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/models
// Role: scenarios for the video encoder: what the engine computes of it, against the same model
//       written out here, straight from its definition and without the engine; on every backend;
//       and what it refuses.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.avx2;
import worldbolt.compute.host;
import worldbolt.compute.vulkan;
import worldbolt.compute.vulkan.backend;
import worldbolt.compute.safetensors;
import worldbolt.models.video;

#include "SmallEncoder.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::asFile;
using worldbolt::test::patterned;
using worldbolt::test::put;
using worldbolt::test::Tensors;

/// A small video encoder: heads of 14 columns, 4 that turn for each of the time, the row and the
/// column, 2 that do not; blocks of 2 frames of 2 x 2 pixels.
struct VideoSizes {
    std::size_t heads{2};
    std::size_t each{14};
    std::size_t together{2};
    std::size_t patch{2};
    std::size_t hidden{20};
    std::size_t blocks{2};
    VideoShape shape{.frames = 6, .width = 4, .height = 6};
    [[nodiscard]] std::size_t width() const { return heads * each; }
};

Tensors smallVideoEncoder(const VideoSizes& sizes) {
    Tensors tensors;
    std::size_t salt = 201;
    const std::size_t width = sizes.width();
    const auto layer = [&](const std::string& name, std::size_t outputs, std::size_t inputs, double scale) {
        put(tensors, name + ".weight", {outputs, inputs}, salt++, scale);
        put(tensors, name + ".bias", {outputs}, salt++, 0.1);
    };
    const auto normalisation = [&](const std::string& name) {
        put(tensors, name + ".weight", {width}, salt++, 0.2, 1.0);
        put(tensors, name + ".bias", {width}, salt++, 0.1);
    };
    put(tensors, "encoder.embeddings.patch_embeddings.proj.weight", {width, 3, sizes.together, sizes.patch, sizes.patch}, salt++, 0.4);
    put(tensors, "encoder.embeddings.patch_embeddings.proj.bias", {width}, salt++, 0.2);
    for (std::size_t block = 0; block < sizes.blocks; ++block) {
        const std::string prefix = std::format("encoder.layer.{}", block);
        normalisation(prefix + ".norm1");
        for (const std::string_view part : {"query", "key", "value", "proj"}) {
            layer(std::format("{}.attention.{}", prefix, part), width, width, 0.4);
        }
        normalisation(prefix + ".norm2");
        layer(prefix + ".mlp.fc1", sizes.hidden, width, 0.3);
        layer(prefix + ".mlp.fc2", width, sizes.hidden, 0.3);
    }
    normalisation("encoder.layernorm");
    return tensors;
}

std::vector<float> smallVideo(const VideoShape& shape) {
    std::vector<float> pixels(shape.frames * 3 * shape.width * shape.height);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<float>(1.5 * patterned(i, 99));
    }
    return pixels;
}

/// The same encoder written straight from its definition, in 64-bit floats and without the engine.
std::vector<double> byDefinition(const Tensors& tensors, const VideoSizes& sizes, std::span<const float> pixels, double epsilon) {
    using Rows = std::vector<std::vector<double>>;
    const auto of = [&](const std::string& name) {
        const auto values = *tensors.at(name).floats();
        return std::vector<double>(values.begin(), values.end());
    };
    const auto layer = [&](const Rows& rows, const std::string& name) {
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
    };
    const auto normalised = [&](Rows rows, const std::string& name) {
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
    };
    // The tokens: a convolution in time, rows and columns, whose step is its size.
    const std::size_t width = sizes.width();
    const VideoShape& shape = sizes.shape;
    const std::vector<double> kernel = of("encoder.embeddings.patch_embeddings.proj.weight");
    const std::vector<double> kernelBias = of("encoder.embeddings.patch_embeddings.proj.bias");
    Rows tokens;
    std::vector<std::array<double, 3>> places;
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
                places.push_back({static_cast<double>(pt), static_cast<double>(py), static_cast<double>(px)});
            }
        }
    }
    // Queries and keys turned: in each head, columns 0 to 3 by the time, 4 to 7 by the row, 8 to 11 by the column. The
    // angles of the four columns of a part are p, p / 100, p, p / 100: 10000 to the power of 0 and of 1/2.
    const auto turned = [&](const Rows& rows) {
        Rows result = rows;
        for (std::size_t token = 0; token < rows.size(); ++token) {
            for (std::size_t head = 0; head < sizes.heads; ++head) {
                for (std::size_t j = 0; j < 12; ++j) {
                    const double angle = places[token][j / 4] / (j % 2 == 0 ? 1.0 : 100.0);
                    const std::size_t at = head * sizes.each + j;
                    const double other = j % 2 == 0 ? -rows[token][at + 1] : rows[token][at - 1];
                    result[token][at] = rows[token][at] * std::cos(angle) + other * std::sin(angle);
                }
            }
        }
        return result;
    };
    for (std::size_t block = 0; block < sizes.blocks; ++block) {
        const std::string prefix = std::format("encoder.layer.{}", block);
        const Rows before = normalised(tokens, prefix + ".norm1");
        const Rows queries = turned(layer(before, prefix + ".attention.query"));
        const Rows keys = turned(layer(before, prefix + ".attention.key"));
        const Rows values = layer(before, prefix + ".attention.value");
        Rows attended(tokens.size(), std::vector<double>(width));
        for (std::size_t head = 0; head < sizes.heads; ++head) {
            for (std::size_t t = 0; t < tokens.size(); ++t) {
                std::vector<double> weights(tokens.size());
                double total = 0.0;
                for (std::size_t s = 0; s < tokens.size(); ++s) {
                    double product = 0.0;
                    for (std::size_t c = head * sizes.each; c < (head + 1) * sizes.each; ++c) {
                        product += queries[t][c] * keys[s][c];
                    }
                    weights[s] = std::exp(product / std::sqrt(static_cast<double>(sizes.each)));
                    total += weights[s];
                }
                for (std::size_t s = 0; s < tokens.size(); ++s) {
                    for (std::size_t c = head * sizes.each; c < (head + 1) * sizes.each; ++c) {
                        attended[t][c] += weights[s] / total * values[s][c];
                    }
                }
            }
        }
        const Rows looked = layer(attended, prefix + ".attention.proj");
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            for (std::size_t i = 0; i < width; ++i) {
                tokens[t][i] += looked[t][i];
            }
        }
        Rows hidden = layer(normalised(tokens, prefix + ".norm2"), prefix + ".mlp.fc1");
        for (std::vector<double>& row : hidden) {
            for (double& value : row) {
                value = 0.5 * value * (1.0 + std::erf(value / std::numbers::sqrt2));
            }
        }
        const Rows thought = layer(hidden, prefix + ".mlp.fc2");
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            for (std::size_t i = 0; i < width; ++i) {
                tokens[t][i] += thought[t][i];
            }
        }
    }
    std::vector<double> flat;
    for (const std::vector<double>& row : normalised(tokens, "encoder.layernorm")) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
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
            constexpr double tolerance = 5e-5; // that of the image encoder, which is made of the same blocks
            for (const auto& backend : backends) {
                const double largest = largestDifference(std::span<const float>{expected}, encodedOn(backend));
                std::println("three blocks of a video encoder on {} {}: {:.2e} from the reference", backend->name(), backend->device(), largest);
                Assertions::require(largest <= tolerance, "{}: the largest difference is {}, above the tolerance of {}", backend->name(), largest, tolerance);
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

} // namespace
