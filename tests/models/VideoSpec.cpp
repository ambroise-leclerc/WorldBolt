// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/models
// Role: scenarios for the video encoder: what the engine computes of it, against the same model
//       written out here, straight from its definition and without the engine; on every backend;
//       what the code of its publisher gave of published weights, where they were fetched; and
//       what it refuses.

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
import worldbolt.compute.sha256;
import worldbolt.compute.lanes;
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

/// The video of the example of a published encoder: 8 frames of 256 x 256 numbers between -2 and 2
/// in three channels, each a formula of whole numbers, so that the code of the publisher and the
/// workshop are given the same numbers.
std::vector<float> videoOfTheExample() {
    constexpr std::size_t side = 256;
    std::vector<float> pixels;
    pixels.reserve(8 * 3 * side * side);
    for (std::size_t f = 0; f < 8; ++f) {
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

/// The tolerance of a published video encoder against the example its publisher's code computed,
/// for tokens whose numbers go up to about 30. That code sums in 32-bit floats, in an order of its
/// own, through twenty-four blocks.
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

const speclab::Register reproducesAPublishedModel{"The engine gives what the code of its publisher gives of a published video encoder", "models,integration", [] {
    return speclab::Test("MOD-VIDEO-004")
        .Then("the example kept with the workshop is of the video its formula gives; and where the published weights were fetched, read part by part, the tokens of six places and the mean of all the tokens are those of the example within the tolerance", [] {
            const auto example = compute::readSafetensors(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "published" / "vjepa2-vitl.example.safetensors");
            Assertions::require(example.has_value(), "the example must be readable: {}", example ? "" : example.error().message);
            const auto said = [&](std::string_view key) {
                const auto found = example->metadata.find(key);
                Assertions::require(found != example->metadata.end(), "the example says its '{}'", key);
                return found->second;
            };
            Assertions::assertEqual(std::string{"worldbolt.published-example.v1"}, said("format"));
            Assertions::assertTrue(said("model").contains("facebook/vjepa2-vitl-fpc64-256") && said("licence_stated_by_the_repository") == "mit" && said("computed_with").contains("transformers") &&
                                       said("computed_with").contains("PyTorch") && !said("computed_on").empty() && said("heads") == "16" && said("epsilon") == "1e-6",
                                   "the example says what it is of, under what licence its repository states, and what computed it");
            const compute::Tensor* ofPlaces = example->find("example.of_places");
            const compute::Tensor* mean = example->find("example.mean_of_tokens");
            Assertions::require(ofPlaces != nullptr && mean != nullptr && ofPlaces->rank() == 2 && ofPlaces->shape()[0] == 6 && ofPlaces->shape()[1] == 1024 && mean->elementCount() == 1024,
                                "the example holds the tokens of six places and the mean of all");
            // The places the example kept, as "time,column,row;time,column,row".
            std::vector<std::array<std::size_t, 3>> kept;
            for (const auto part : std::views::split(said("places"), ';')) {
                std::array<std::size_t, 3> place{};
                std::size_t which = 0;
                for (const auto number : std::views::split(part, ',')) {
                    const std::string_view text{number.begin(), number.end()};
                    Assertions::require(which < 3 && std::from_chars(text.data(), text.data() + text.size(), place[which]).ec == std::errc{}, "a place is a time, a column and a row: '{}'", text);
                    ++which;
                }
                Assertions::require(which == 3, "a place is three numbers");
                kept.push_back(place);
            }
            Assertions::require(kept.size() == 6, "six places were kept");
            const std::vector<float> pixels = videoOfTheExample();
            Assertions::assertEqual(said("video_sha256"), compute::sha256(std::span{reinterpret_cast<const std::uint8_t*>(pixels.data()), pixels.size() * sizeof(float)}));

            // The weights are never committed: where they were not fetched, nothing more is checked, and that is said.
            const auto fetched = std::filesystem::path{WORLDBOLT_FETCHED_WEIGHTS_DIR} / "huggingface" / "facebook" / "vjepa2-vitl-fpc64-256" / said("revision") / "model.safetensors";
            std::error_code ignored;
            if (!std::filesystem::exists(fetched, ignored)) {
                std::println("the weights of {} were not fetched ({}): the engine is not compared with the example here", said("model"), fetched.string());
                return;
            }
            auto lane = compute::MappedLane::open(fetched);
            Assertions::require(lane.has_value(), "the fetched weights must be mappable");
            const auto parts = compute::WeightsByParts::open(std::move(*lane));
            Assertions::require(parts.has_value(), "the fetched weights must be readable by parts: {}", parts ? "" : parts.error().message);
            Assertions::assertEqual(said("weights_sha256"), parts->sha256());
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
            for (std::size_t index = 0; index < kept.size(); ++index) {
                const auto [time, column, row] = kept[index];
                largest = std::max(largest, largestDifference(ofPlaces->floats()->subspan(index * 1024, 1024), encoding.tokens.at(time, column, row)));
            }
            const auto tokens = *encoding.tokens.tokens.floats();
            std::vector<float> averaged(1024);
            for (std::size_t i = 0; i < 1024; ++i) {
                double sum = 0.0;
                for (std::size_t token = 0; token < 1024; ++token) {
                    sum += static_cast<double>(tokens[token * 1024 + i]);
                }
                averaged[i] = static_cast<float>(sum / 1024.0);
            }
            const double ofTheMean = largestDifference(*mean->floats(), std::span<const float>{averaged});
            std::println("{} on {}: the largest difference from what its publisher's code gives is {:.2e}, of the mean {:.2e}; 8 frames encoded in {:.2f} s; at most {} MiB of the weights held in host memory",
                         said("model"), backend, largest, ofTheMean, encoding.seconds, parts->mostHeldBytes() >> 20U);
            Assertions::require(largest <= publishedTolerance && ofTheMean <= publishedTolerance, "{}: the largest differences are {} and {}, above the tolerance of {}", backend, largest,
                                ofTheMean, publishedTolerance);
        })
        .Execute();
}};

} // namespace
