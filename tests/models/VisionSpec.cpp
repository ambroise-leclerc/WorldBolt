// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/models
// Role: scenarios for the image encoder made of the blocks of a transformer: what the engine
//       computes of it, against the same model written out here, straight from its definition
//       and without the engine; and what it refuses.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.avx2;
import worldbolt.compute.host;
import worldbolt.compute.vulkan;
import worldbolt.compute.vulkan.backend;
import worldbolt.sources.simulated;
import worldbolt.sources;
import worldbolt.compute.plan;
import worldbolt.compute.safetensors;
import worldbolt.compute.sha256;
import worldbolt.compute.lanes;
import worldbolt.models.vision;

#include "SmallEncoder.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::asFile;
using worldbolt::test::patterned;
using worldbolt::test::put;
using worldbolt::test::Sizes;
using worldbolt::test::smallEncoder;
using worldbolt::test::smallEncoderOfPlacesApart;
using worldbolt::test::underBeitNames;
using worldbolt::test::Tensors;

/// The larger of a largest difference so far and one more, which has to be a number: a maximum
/// alone would let a result that is not a number through, since nothing compares with it.
template <std::floating_point Real>
Real widened(Real largest, Real difference) {
    Assertions::require(std::isfinite(difference), "a difference between what was computed and what was expected is not a number");
    return std::max(largest, difference);
}

/// The same encoder written straight from its definition, in 64-bit floats and without the
/// engine: rows of numbers as vectors, every sum a loop.
std::vector<double> byDefinition(const Tensors& tensors, const Sizes& sizes, std::span<const float> pixels, float epsilon) {
    using Rows = std::vector<std::vector<double>>;
    const auto of = [&](const std::string& name) {
        const auto values = *tensors.at(name).floats();
        return std::vector<double>(values.begin(), values.end());
    };
    const std::size_t width = sizes.width;
    const std::size_t imageWidth = sizes.across * sizes.patch;
    const std::size_t imageHeight = sizes.down * sizes.patch;
    // A layer: for each row, each output is its bias plus the sum of its weights times the inputs.
    const auto layer = [&](const Rows& rows, const std::string& name) {
        const std::vector<double> weight = of(name + ".weight");
        const std::size_t inputs = rows.front().size();
        const std::vector<double> bias = tensors.contains(name + ".bias") ? of(name + ".bias") : std::vector<double>(weight.size() / inputs, 0.0);
        Rows result(rows.size(), std::vector<double>(bias.size()));
        for (std::size_t r = 0; r < rows.size(); ++r) {
            for (std::size_t out = 0; out < bias.size(); ++out) {
                double sum = bias[out];
                for (std::size_t in = 0; in < inputs; ++in) {
                    sum += weight[out * inputs + in] * rows[r][in];
                }
                result[r][out] = sum;
            }
        }
        return result;
    };
    const auto normalised = [&](const Rows& rows, const std::string& name) {
        const std::vector<double> weight = of(name + ".weight");
        const std::vector<double> bias = of(name + ".bias");
        Rows result = rows;
        for (std::vector<double>& row : result) {
            const double mean = std::accumulate(row.begin(), row.end(), 0.0) / static_cast<double>(row.size());
            double variance = 0.0;
            for (const double value : row) {
                variance += (value - mean) * (value - mean);
            }
            variance /= static_cast<double>(row.size());
            for (std::size_t i = 0; i < row.size(); ++i) {
                row[i] = (row[i] - mean) / std::sqrt(variance + static_cast<double>(epsilon)) * weight[i] + bias[i];
            }
        }
        return result;
    };
    // The tokens: the token of the image, then one for each patch, a convolution whose step is its size; each with its position.
    const std::vector<double> kernel = of("embeddings.patch_embeddings.projection.weight");
    const std::vector<double> kernelBias = of("embeddings.patch_embeddings.projection.bias");
    const std::vector<double> ofTheImage = of("embeddings.cls_token");
    const std::vector<double> positions =
        tensors.contains("embeddings.position_embeddings") ? of("embeddings.position_embeddings") : std::vector<double>((1 + sizes.across * sizes.down) * width, 0.0);
    Rows tokens;
    tokens.push_back(ofTheImage);
    for (std::size_t py = 0; py < sizes.down; ++py) {
        for (std::size_t px = 0; px < sizes.across; ++px) {
            std::vector<double> token(width);
            for (std::size_t out = 0; out < width; ++out) {
                double sum = kernelBias[out];
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    for (std::size_t y = 0; y < sizes.patch; ++y) {
                        for (std::size_t x = 0; x < sizes.patch; ++x) {
                            sum += kernel[((out * 3 + channel) * sizes.patch + y) * sizes.patch + x] *
                                   static_cast<double>(pixels[channel * imageWidth * imageHeight + (py * sizes.patch + y) * imageWidth + px * sizes.patch + x]);
                        }
                    }
                }
                token[out] = sum;
            }
            tokens.push_back(std::move(token));
        }
    }
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        for (std::size_t i = 0; i < width; ++i) {
            tokens[t][i] += positions[t * width + i];
        }
    }
    const std::size_t each = width / sizes.heads;
    for (std::size_t block = 0; block < sizes.blocks; ++block) {
        const std::string prefix = std::format("encoder.layer.{}", block);
        const Rows before = normalised(tokens, prefix + ".norm1");
        const Rows queries = layer(before, prefix + ".attention.attention.query");
        const Rows keys = layer(before, prefix + ".attention.attention.key");
        const Rows values = layer(before, prefix + ".attention.attention.value");
        const std::vector<double> table = tensors.contains(prefix + ".places_apart") ? of(prefix + ".places_apart") : std::vector<double>{};
        // What is added for a token t looking at a token s: the row of the table their distance says, or one of its last three.
        const auto added = [&](std::size_t t, std::size_t s, std::size_t head) {
            if (table.empty()) {
                return 0.0;
            }
            const std::size_t ways = (2 * sizes.down - 1) * (2 * sizes.across - 1);
            std::size_t row = t == 0 && s == 0 ? ways + 2 : t == 0 ? ways : ways + 1;
            if (t != 0 && s != 0) {
                const std::size_t below = (t - 1) / sizes.across + sizes.down - 1 - (s - 1) / sizes.across;
                const std::size_t right = (t - 1) % sizes.across + sizes.across - 1 - (s - 1) % sizes.across;
                row = below * (2 * sizes.across - 1) + right;
            }
            return table[row * sizes.heads + head];
        };
        Rows attended(tokens.size(), std::vector<double>(width));
        for (std::size_t head = 0; head < sizes.heads; ++head) {
            for (std::size_t t = 0; t < tokens.size(); ++t) {
                // The products of this token's query with every key of the head, then their softmax.
                std::vector<double> weights(tokens.size());
                double total = 0.0;
                for (std::size_t s = 0; s < tokens.size(); ++s) {
                    double product = 0.0;
                    for (std::size_t c = 0; c < each; ++c) {
                        product += queries[t][head * each + c] * keys[s][head * each + c];
                    }
                    weights[s] = std::exp(product / std::sqrt(static_cast<double>(each)) + added(t, s, head));
                    total += weights[s];
                }
                for (std::size_t s = 0; s < tokens.size(); ++s) {
                    for (std::size_t c = 0; c < each; ++c) {
                        attended[t][head * each + c] += weights[s] / total * values[s][head * each + c];
                    }
                }
            }
        }
        Rows looked = layer(attended, prefix + ".attention.output.dense");
        const bool scaled = tensors.contains(prefix + ".layer_scale1.lambda1");
        const std::vector<double> firstScale = scaled ? of(prefix + ".layer_scale1.lambda1") : std::vector<double>(width, 1.0);
        const std::vector<double> secondScale = scaled ? of(prefix + ".layer_scale2.lambda1") : std::vector<double>(width, 1.0);
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            for (std::size_t i = 0; i < width; ++i) {
                tokens[t][i] += firstScale[i] * looked[t][i];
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
                tokens[t][i] += secondScale[i] * thought[t][i];
            }
        }
    }
    const Rows last = normalised(tokens, "layernorm");
    std::vector<double> flat;
    for (const std::vector<double>& row : last) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
}

/// A backend that computes what the engine had before the operations of a transformer, as the
/// reference does, and none of them.
class WithoutTransformers final : public compute::Backend {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "the plain backend"; }
    [[nodiscard]] compute::ElementType precision() const noexcept override { return compute::ElementType::Float32; }
    [[nodiscard]] compute::DomainId domain() const noexcept override { return compute::hostDomain; }
    [[nodiscard]] Result<compute::Tensor> linear(const compute::Tensor& input, const compute::Tensor& weight, const compute::Tensor& bias) const override {
        return reference_.linear(input, weight, bias);
    }
    [[nodiscard]] Result<compute::Tensor> gelu(const compute::Tensor& input) const override { return reference_.gelu(input); }
    [[nodiscard]] Result<compute::Tensor> add(const compute::Tensor& first, const compute::Tensor& second) const override { return reference_.add(first, second); }
    [[nodiscard]] Result<compute::Tensor> concatenateColumns(std::span<const compute::Tensor* const> parts) const override {
        return reference_.concatenateColumns(parts);
    }
    [[nodiscard]] Result<compute::Tensor> meanOfRows(const compute::Tensor& input) const override { return reference_.meanOfRows(input); }
    [[nodiscard]] Result<compute::Tensor> repeatRow(const compute::Tensor& row, std::size_t rows) const override { return reference_.repeatRow(row, rows); }
    [[nodiscard]] Result<compute::Tensor> clamp(const compute::Tensor& input, float low, float high) const override { return reference_.clamp(input, low, high); }

private:
    compute::ReferenceBackend reference_;
};

/// The tolerance of the image encoder on a backend other than the reference: a number of a token
/// may differ from the reference's by this much, for tokens whose numbers are of the order of 1.
/// The differences of each operation add up through the blocks.
constexpr double encoderTolerance = 5e-5;

const speclab::Register encodesOnEveryBackend{"The image encoder gives the same tokens on every backend, within a tolerance", "models,integration", [] {
    return speclab::Test("MOD-VISION-003")
        .Then("on the AVX2 backend and on every adapter, an encoder of four blocks whose heads have 16 columns gives, for an image of 70 patches, the tokens of the reference within the tolerance", [] {
            const Sizes sizes{.width = 48, .heads = 3, .patch = 4, .across = 10, .down = 7, .hidden = 96, .blocks = 4};
            const Tensors tensors = smallEncoder(sizes);
            const VisionEncoderConfig config{.heads = sizes.heads, .epsilon = 1e-6F};
            const std::size_t width = sizes.across * sizes.patch;
            const std::size_t height = sizes.down * sizes.patch;
            std::vector<float> pixels(3 * width * height);
            for (std::size_t i = 0; i < pixels.size(); ++i) {
                pixels[i] = static_cast<float>(1.5 * patterned(i, 77));
            }
            auto reference = VisionEncoder::create(asFile(tensors), config, std::make_shared<const compute::ReferenceBackend>());
            Assertions::require(reference.has_value(), "the encoder must be assembled on the reference");
            const auto expected = (*reference)->encode(pixels, width, height);
            Assertions::require(expected.has_value(), "the reference must encode: {}", expected ? "" : expected.error().message);
            const auto wanted = *expected->tokens.floats();
            double spread = 0.0;
            for (const float value : wanted) {
                spread = std::max(spread, std::abs(static_cast<double>(value)));
            }
            Assertions::assertTrue(spread > 0.5 && spread < 50.0, std::format("the tokens are of the order of 1: up to {}", spread));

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
                auto encoder = VisionEncoder::create(asFile(tensors), config, backend);
                Assertions::require(encoder.has_value(), "the encoder must be assembled on {}: {}", backend->name(), encoder ? "" : encoder.error().message);
                const auto encoded = (*encoder)->encode(pixels, width, height);
                Assertions::require(encoded.has_value(), "{} must encode: {}", backend->name(), encoded ? "" : encoded.error().message);
                const auto computed = *encoded->tokens.floats();
                Assertions::require(computed.size() == wanted.size(), "{} gives as many numbers as the reference", backend->name());
                double largest = 0.0;
                for (std::size_t i = 0; i < wanted.size(); ++i) {
                    largest = widened(largest, std::abs(static_cast<double>(computed[i]) - static_cast<double>(wanted[i])));
                }
                std::println("an encoder of four blocks on {}: the largest difference of a number of a token from the reference is {:.2e}, among numbers up to {:.2f}",
                             backend->name(), largest, spread);
                Assertions::require(largest <= encoderTolerance, "{}: the largest difference is {}, above the tolerance of {}", backend->name(), largest, encoderTolerance);
            }
        })
        .Execute();
}};

const speclab::Register splitAcrossTwoBackends{"An image encoder computed by two backends gives the tokens of one, and its tokens cross once", "models,integration", [] {
    return speclab::Test("MOD-VISION-005")
        .Then("split before any of its blocks but the first, between the reference and another backend in either order, an encoder gives the tokens of the reference within the tolerance; with a card as one of the two, the bytes it says it moved for the tokens are those of the tokens, once each way they go; a split that leaves a backend no block is refused", [] {
            const Sizes sizes{.width = 48, .heads = 3, .patch = 4, .across = 10, .down = 7, .hidden = 96, .blocks = 4};
            const Tensors tensors = smallEncoder(sizes);
            const VisionEncoderConfig config{.heads = sizes.heads, .epsilon = 1e-6F};
            const std::size_t width = sizes.across * sizes.patch;
            const std::size_t height = sizes.down * sizes.patch;
            std::vector<float> pixels(3 * width * height);
            for (std::size_t i = 0; i < pixels.size(); ++i) {
                pixels[i] = static_cast<float>(1.5 * patterned(i, 77));
            }
            const auto reference = std::make_shared<const compute::ReferenceBackend>();
            auto whole = VisionEncoder::create(asFile(tensors), config, reference);
            Assertions::require(whole.has_value() && !(*whole)->splitFrom().has_value() && (*whole)->secondBackend() == nullptr, "the encoder must be assembled on the reference, unsplit");
            const auto expected = (*whole)->encode(pixels, width, height);
            Assertions::require(expected.has_value(), "the reference must encode");
            const auto wanted = *expected->tokens.floats();
            // 71 tokens of 48 numbers of 4 bytes: what crosses from one backend to the other.
            Assertions::assertEqual(std::uint64_t{71 * 48 * 4}, (*whole)->tokenBytes());

            const auto farthest = [&](const VisionEncoder& encoder) {
                const auto encoded = encoder.encode(pixels, width, height);
                Assertions::require(encoded.has_value(), "a split encoder must encode: {}", encoded ? "" : encoded.error().message);
                const auto computed = *encoded->tokens.floats();
                Assertions::require(computed.size() == wanted.size(), "it gives as many numbers as the reference");
                double largest = 0.0;
                for (std::size_t i = 0; i < wanted.size(); ++i) {
                    largest = widened(largest, std::abs(static_cast<double>(computed[i]) - static_cast<double>(wanted[i])));
                }
                return largest;
            };
            // Between the reference and itself, at every place: the same numbers, since nothing is computed otherwise.
            for (std::size_t from = 1; from < sizes.blocks; ++from) {
                auto split = VisionEncoder::create(asFile(tensors), config, reference, VisionEncoder::Split{.from = from, .backend = std::make_shared<const compute::ReferenceBackend>()});
                Assertions::require(split.has_value() && (*split)->splitFrom() == from && (*split)->secondBackend() != nullptr, "the encoder must be split before block {}", from + 1);
                Assertions::require(farthest(**split) == 0.0, "split before block {}, two reference backends give the numbers of one", from + 1);
            }
            // With the AVX2 backend, first or second.
            if (const auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits); avx2) {
                for (const bool first : {true, false}) {
                    auto split = VisionEncoder::create(asFile(tensors), config, first ? std::shared_ptr<const compute::Backend>{*avx2} : reference,
                                                       VisionEncoder::Split{.from = 2, .backend = first ? reference : std::shared_ptr<const compute::Backend>{*avx2}});
                    Assertions::require(split.has_value(), "the encoder must be split with the AVX2 backend");
                    const double largest = farthest(**split);
                    std::println("an encoder of four blocks, two on {} then two on {}: the largest difference from the reference is {:.2e}", first ? "AVX2" : "the reference",
                                 first ? "the reference" : "AVX2", largest);
                    Assertions::require(largest <= encoderTolerance, "the largest difference is {}, above the tolerance of {}", largest, encoderTolerance);
                }
            }
            // With a card, first or second: the tokens cross once, and the card says the bytes it moved for them.
            if (const auto adapters = compute::enumerateVulkanAdapters(); adapters && !adapters->empty()) {
                for (const bool first : {true, false}) {
                    const auto events = std::make_shared<EventStream>();
                    const auto card = compute::VulkanBackend::create(0, compute::hostDomain, events);
                    if (!card) {
                        break;
                    }
                    auto split = VisionEncoder::create(asFile(tensors), config, first ? std::shared_ptr<const compute::Backend>{*card} : reference,
                                                       VisionEncoder::Split{.from = 2, .backend = first ? reference : std::shared_ptr<const compute::Backend>{*card}});
                    Assertions::require(split.has_value(), "the encoder must be split with the card: {}", split ? "" : split.error().message);
                    const Totals before = events->totals();
                    const double largest = farthest(**split);
                    const Totals during = since(events->totals(), before);
                    std::uint64_t placed = 0;
                    std::uint64_t fetched = 0;
                    for (const auto& [executor, did] : during.executors) {
                        placed += did.bytesPlaced;
                        fetched += did.bytesFetched;
                    }
                    const std::uint64_t image = static_cast<std::uint64_t>(71) * 3 * sizes.patch * sizes.patch * 4; // the rows of the patches, placed where the first backend computes
                    const std::uint64_t tokens = (*split)->tokenBytes();
                    std::println("two blocks on {} then two on {}: {:.2e} from the reference; the card placed {} bytes and brought back {}", first ? "the card" : "the reference",
                                 first ? "the reference" : "the card", largest, placed, fetched);
                    Assertions::require(largest <= encoderTolerance, "the largest difference is {}, above the tolerance of {}", largest, encoderTolerance);
                    if (first) {
                        // The image goes to the card; the tokens come back from it once, and the result is the reference's.
                        Assertions::require(placed == image && fetched == tokens, "the card placed the image, {} bytes, and brought the tokens back once, {} bytes: not {} and {}",
                                            image, tokens, placed, fetched);
                    } else {
                        // The tokens go to the card once; the result comes back from it, as large.
                        Assertions::require(placed == tokens && fetched == tokens, "the card was given the tokens once, {} bytes, and gave the result back, as many: not {} and {}",
                                            tokens, placed, fetched);
                    }
                }
            }
            // A split that leaves one of the two no block, or that names no second backend, is refused.
            for (const std::size_t from : {std::size_t{0}, sizes.blocks, sizes.blocks + 3}) {
                const auto refused = VisionEncoder::create(asFile(tensors), config, reference, VisionEncoder::Split{.from = from, .backend = reference});
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument && refused.error().message.contains("would compute none"),
                                    "a split before block {} is refused", from + 1);
            }
            Assertions::assertTrue(!VisionEncoder::create(asFile(tensors), config, reference, VisionEncoder::Split{.from = 2, .backend = nullptr}).has_value(),
                                   "a split with no second backend is refused");
        })
        .Execute();
}};

const speclab::Register encodesAsDefined{"The image encoder gives what its definition gives", "models,integration", [] {
    return speclab::Test("MOD-VISION-001")
        .Then("on a small encoder of two blocks, the first with its scales and the second without, every number of every token is the one the definition gives, written out without the engine", [] {
            const Sizes sizes;
            const Tensors tensors = smallEncoder(sizes);
            const compute::WeightsFile weights = asFile(tensors);
            const VisionEncoderConfig config{.heads = sizes.heads, .epsilon = 1e-6F};
            auto encoder = VisionEncoder::create(weights, config, std::make_shared<const compute::ReferenceBackend>());
            Assertions::require(encoder.has_value(), "the encoder must be assembled: {}", encoder ? "" : encoder.error().message);
            Assertions::assertTrue((*encoder)->patch() == 2 && (*encoder)->width() == 8 && (*encoder)->blocks() == 2 && (*encoder)->patches() == 6,
                                   "the weights say the patch, the width of a token, the blocks and the patches of an image");

            const std::size_t width = sizes.across * sizes.patch;
            const std::size_t height = sizes.down * sizes.patch;
            std::vector<float> pixels(3 * width * height);
            for (std::size_t i = 0; i < pixels.size(); ++i) {
                pixels[i] = static_cast<float>(1.5 * patterned(i, 99));
            }
            const auto encoded = (*encoder)->encode(pixels, width, height);
            Assertions::require(encoded.has_value(), "the image must be encoded: {}", encoded ? "" : encoded.error().message);
            Assertions::assertTrue(encoded->across == 2 && encoded->down == 3 && encoded->tokens.shape()[0] == 7 && encoded->tokens.shape()[1] == 8,
                                   "a row for the image and one for each of its six patches");
            const std::vector<double> expected = byDefinition(tensors, sizes, pixels, config.epsilon);
            const auto computed = *encoded->tokens.floats();
            Assertions::require(expected.size() == computed.size(), "as many numbers as the definition gives");
            double largest = 0.0;
            double spread = 0.0;
            for (std::size_t i = 0; i < expected.size(); ++i) {
                largest = widened(largest, std::abs(expected[i] - static_cast<double>(computed[i])));
                spread = std::max(spread, std::abs(expected[i]));
            }
            std::println("a small encoder of two blocks: the largest difference from its definition is {:.2e}, among numbers up to {:.2f}", largest, spread);
            Assertions::assertTrue(spread > 0.5, "the tokens are not all near zero: the comparison is of something");
            Assertions::require(largest <= 1e-5, "the largest difference is {}, above 1e-5", largest);
            // The rows are named: the first is the token of the image, the others those of the patches in the order of the rows.
            Assertions::assertTrue(std::ranges::equal(encoded->ofTheImage(), computed.first(8)) && std::ranges::equal(encoded->ofPatch(1, 2), computed.subspan(6 * 8, 8)) &&
                                       encoded->ofPatch(2, 0).empty(),
                                   "the token of the image and the token of a patch are rows of the result");
            // Every token depends on every patch: another pixel in the last patch changes the token of the image.
            std::vector<float> changed = pixels;
            changed[(height - 1) * width + width - 1] += 1.0F;
            const auto other = (*encoder)->encode(changed, width, height);
            Assertions::require(other.has_value(), "the other image must be encoded");
            Assertions::assertTrue(!std::ranges::equal(other->ofTheImage(), encoded->ofTheImage()), "a pixel of the last patch reaches the token of the image");

            // An encoding told to stop is given up when its first block ends, with how far it went; not told, it ends.
            std::atomic<bool> stop{true};
            const auto givenUp = (*encoder)->encode(pixels, width, height, &stop);
            Assertions::require(!givenUp.has_value() && givenUp.error().code == ErrorCode::NotReady && givenUp.error().message.contains("given up after 1 of 2 blocks"),
                                "an encoding told to stop is given up between two blocks: {}", givenUp ? "" : givenUp.error().message);
            stop.store(false);
            const auto inTime = (*encoder)->encode(pixels, width, height, &stop);
            Assertions::require(inTime.has_value() && std::ranges::equal(*inTime->tokens.floats(), computed), "not told to stop, it gives the same tokens");
            Assertions::assertEqual(sizes.heads, (*encoder)->heads());

            // The scales of a block are folded into its layers: without them the result is another.
            Tensors unscaled = tensors;
            unscaled.erase("encoder.layer.0.layer_scale1.lambda1");
            unscaled.erase("encoder.layer.0.layer_scale2.lambda1");
            auto plain = VisionEncoder::create(asFile(unscaled), config, std::make_shared<const compute::ReferenceBackend>());
            Assertions::require(plain.has_value(), "an encoder without scales must be assembled");
            const auto plainly = (*plain)->encode(pixels, width, height);
            Assertions::require(plainly.has_value(), "and must encode");
            const std::vector<double> plainExpected = byDefinition(unscaled, sizes, pixels, config.epsilon);
            double plainLargest = 0.0;
            for (std::size_t i = 0; i < plainExpected.size(); ++i) {
                plainLargest = widened(plainLargest, std::abs(plainExpected[i] - static_cast<double>((*plainly->tokens.floats())[i])));
            }
            Assertions::assertTrue(plainLargest <= 1e-5 && !std::ranges::equal(*plainly->tokens.floats(), computed), "the scales count, and a block without them is its definition too");
        })
        .Execute();
}};

const speclab::Register encodesWithPlacesApart{"An image encoder told its places by what its attentions add gives what its definition gives", "models,integration", [] {
    return speclab::Test("MOD-VISION-007")
        .Then("on a small encoder of two blocks for a square of nine patches, read under the names of its publisher, whole or by parts, every number is the one of the definition on the reference, and within the tolerance on every other backend, whole or split; a table missing, of another grid or of other heads, keys with a bias and an image that is not that square are refused", [] {
            const Sizes sizes{.width = 48, .heads = 3, .patch = 2, .across = 3, .down = 3, .hidden = 64, .blocks = 2};
            const Tensors defined = smallEncoderOfPlacesApart(sizes);
            const Tensors tensors = underBeitNames(defined);
            const VisionEncoderConfig config{.heads = sizes.heads, .epsilon = 1e-6F};
            const auto reference = std::make_shared<const compute::ReferenceBackend>();
            std::vector<float> pixels(3 * 6 * 6);
            for (std::size_t i = 0; i < pixels.size(); ++i) {
                pixels[i] = static_cast<float>(1.5 * patterned(i, 99));
            }
            const std::vector<double> expected = byDefinition(defined, sizes, pixels, config.epsilon);
            Tensors silent = defined;
            silent.erase("encoder.layer.1.places_apart");
            const auto apartFrom = [&](const VisionEncoder& encoder, std::span<const double> wanted) {
                const auto encoded = encoder.encode(pixels, 6, 6);
                Assertions::require(encoded.has_value() && encoded->tokens.elementCount() == wanted.size(), "the image must be encoded: {}", encoded ? "" : encoded.error().message);
                double largest = 0.0;
                for (std::size_t i = 0; i < wanted.size(); ++i) {
                    largest = widened(largest, std::abs(wanted[i] - static_cast<double>((*encoded->tokens.floats())[i])));
                }
                return largest;
            };
            auto encoder = VisionEncoder::create(asFile(tensors), config, reference);
            Assertions::require(encoder.has_value(), "the encoder must be assembled: {}", encoder ? "" : encoder.error().message);
            Assertions::assertTrue((*encoder)->patches() == 9 && (*encoder)->blocks() == 2 && (*encoder)->patch() == 2, "the table says how many patches an image has");
            const double onReference = apartFrom(**encoder, expected);
            Assertions::require(onReference <= 1e-5, "the largest difference from the definition is {}", onReference);
            Assertions::assertTrue(apartFrom(**encoder, byDefinition(silent, sizes, pixels, config.epsilon)) > 1e-3, "what an attention adds counts: the comparison is of something");

            std::vector<std::shared_ptr<const compute::Backend>> others;
            if (const auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits); avx2) {
                others.push_back(*avx2);
            }
            if (const auto adapters = compute::enumerateVulkanAdapters(); adapters) {
                for (std::size_t adapter = 0; adapter < adapters->size(); ++adapter) {
                    if (const auto backend = compute::VulkanBackend::create(adapter, compute::hostDomain); backend) {
                        others.push_back(*backend);
                    }
                }
            }
            for (const auto& backend : others) {
                auto whole = VisionEncoder::create(asFile(tensors), config, backend);
                auto split = VisionEncoder::create(asFile(tensors), config, reference, VisionEncoder::Split{.from = 1, .backend = backend});
                Assertions::require(whole.has_value() && split.has_value(), "{} takes the encoder, and its second block", backend->name());
                Assertions::assertTrue(apartFrom(**whole, expected) <= encoderTolerance && apartFrom(**split, expected) <= encoderTolerance, "the same tokens, whole or split");
            }
            // The bytes it says its weights take are those of the tensors it places, what its attentions add among them.
            const auto tracing = std::make_shared<const compute::TracingBackend>();
            auto traced = VisionEncoder::create(asFile(tensors), config, tracing);
            Assertions::require(traced.has_value(), "the encoder is assembled on a tracing backend");
            tracing->beginStep();
            Assertions::require((*traced)->encode(pixels, 6, 6).has_value(), "and asked for an image");
            Assertions::assertEqual(tracing->program().weightBytes, (*traced)->weightBytes(1).first + (*traced)->weightBytes(1).second);

            const auto refused = [&](const Tensors& changed, ErrorCode code) {
                const auto made = VisionEncoder::create(asFile(changed), config, reference);
                return !made.has_value() && made.error().code == code;
            };
            const std::string table = "encoder.layer.1.attention.attention.relative_position_bias.relative_position_bias_table";
            Tensors missing = tensors;
            missing.erase(table);
            Tensors other = missing;
            put(other, table, {15 + 3, 3}, 5, 1.0);
            Tensors unsquare = tensors;
            unsquare.erase("encoder.layer.0.attention.attention.relative_position_bias.relative_position_bias_table");
            put(unsquare, "encoder.layer.0.attention.attention.relative_position_bias.relative_position_bias_table", {15 + 3, 3}, 5, 1.0);
            Tensors biasedKeys = tensors;
            put(biasedKeys, "encoder.layer.1.attention.attention.key.bias", {48}, 6, 0.1);
            Assertions::assertTrue(refused(missing, ErrorCode::Format) && refused(other, ErrorCode::Format) && refused(unsquare, ErrorCode::Format) && refused(biasedKeys, ErrorCode::Format),
                                   "a table missing in a block, one of another grid, one of no square, and keys that have a bias");
            const auto wide = (*encoder)->encode(std::vector<float>(3 * 2 * 18, 0.0F), 18, 2);
            Assertions::assertTrue(!wide.has_value() && wide.error().code == ErrorCode::ShapeMismatch, "nine patches in a row are not the square of nine");
            const auto heads = VisionEncoder::create(asFile(tensors), {.heads = 4, .epsilon = 1e-6F}, reference);
            Assertions::require(heads.has_value(), "48 numbers are shared out to 4 heads");
            const auto asked = (*heads)->encode(pixels, 6, 6);
            Assertions::assertTrue(!asked.has_value() && asked.error().message.contains("for 3 heads, not 4"), "but its table is for 3");
        })
        .Execute();
}};

const speclab::Register refusesWhatDoesNotFit{"The image encoder refuses what it cannot encode", "models,unit", [] {
    return speclab::Test("MOD-VISION-002")
        .Then("an image with other patches than the weights hold positions for, weights with a tensor missing or misshapen, heads that do not divide a token, and a backend that computes none of the operations of a transformer are each refused with the reason", [] {
            const Sizes sizes;
            const Tensors tensors = smallEncoder(sizes);
            const VisionEncoderConfig config{.heads = sizes.heads};
            const auto reference = std::make_shared<const compute::ReferenceBackend>();
            auto encoder = VisionEncoder::create(asFile(tensors), config, reference);
            Assertions::require(encoder.has_value(), "the encoder must be assembled");
            // 4 x 6 is what the positions are for. 6 x 4 has as many patches and is taken: positions are rows, not places.
            const std::vector<float> image(3 * 4 * 6, 0.25F);
            Assertions::assertTrue((*encoder)->encode(image, 4, 6).has_value() && (*encoder)->encode(image, 6, 4).has_value(), "an image with as many patches is encoded");
            const auto larger = (*encoder)->encode(std::vector<float>(3 * 4 * 8, 0.25F), 4, 8);
            Assertions::require(!larger.has_value() && larger.error().code == ErrorCode::ShapeMismatch && larger.error().message.contains("positions are not stretched"),
                                "an image with more patches is refused: positions are not stretched");
            Assertions::assertTrue(!(*encoder)->encode(std::vector<float>(3 * 5 * 6, 0.0F), 5, 6).has_value(), "a side that is not a multiple of the patch");
            Assertions::assertTrue(!(*encoder)->encode(std::vector<float>(4 * 6, 0.0F), 4, 6).has_value(), "one channel where three are asked");

            // A tensor missing anywhere, in the last block too, and the one a block could be counted by: the file is
            // refused, never read as a shorter encoder.
            for (const std::string_view missing : {"embeddings.cls_token", "encoder.layer.1.mlp.fc2.bias", "layernorm.weight", "encoder.layer.0.attention.attention.key.weight",
                                                   "encoder.layer.1.norm1.weight", "encoder.layer.0.norm1.weight"}) {
                Tensors without = tensors;
                without.erase(std::string{missing});
                const auto refused = VisionEncoder::create(asFile(without), config, reference);
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Format, "weights without '{}' are refused", missing);
            }
            Tensors noBlock = tensors;
            std::erase_if(noBlock, [](const auto& named) { return named.first.starts_with("encoder.layer."); });
            const auto empty = VisionEncoder::create(asFile(noBlock), config, reference);
            Assertions::require(!empty.has_value() && empty.error().message.contains("no block"), "weights with no block are refused");
            // A whole block missing in the middle, and a tensor that is of no block.
            Tensors gap = tensors;
            for (const auto& [name, tensor] : tensors) {
                if (name.starts_with("encoder.layer.1.")) {
                    gap.emplace("encoder.layer.2." + name.substr(16), tensor);
                    gap.erase(name);
                }
            }
            const auto withGap = VisionEncoder::create(asFile(gap), config, reference);
            Assertions::require(!withGap.has_value() && withGap.error().code == ErrorCode::Format, "blocks 0 and 2 without block 1 are refused");
            Tensors stray = tensors;
            put(stray, "encoder.layer.last.norm1.weight", {8}, 5, 1.0);
            Assertions::assertTrue(!VisionEncoder::create(asFile(stray), config, reference).has_value(), "a tensor of no block is refused");
            Tensors misshapen = tensors;
            misshapen.erase("encoder.layer.0.layer_scale1.lambda1");
            put(misshapen, "encoder.layer.0.layer_scale1.lambda1", {3}, 7, 1.0);
            Assertions::assertTrue(!VisionEncoder::create(asFile(misshapen), config, reference).has_value(), "a scale of another width than its layer");
            Assertions::assertTrue(!VisionEncoder::create(asFile(tensors), {.heads = 3}, reference).has_value() && !VisionEncoder::create(asFile(tensors), {.heads = 0}, reference).has_value(),
                                   "tokens of 8 numbers are not shared out to 3 heads, nor to none");
            Assertions::assertTrue(!VisionEncoder::create(asFile(tensors), config, nullptr).has_value(), "no backend");

            // A backend that does not compute the operations of a transformer says so, by its name.
            auto onPlain = VisionEncoder::create(asFile(tensors), config, std::make_shared<const WithoutTransformers>());
            Assertions::require(onPlain.has_value(), "the weights are placed on any backend");
            const auto refused = (*onPlain)->encode(image, 4, 6);
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Unsupported && refused.error().message.contains("the plain backend"),
                                "a backend that does not normalise rows says so: {}", refused ? "" : refused.error().message);
            const WithoutTransformers plainBackend;
            const auto some = compute::Tensor::fromFloats({1, 2}, std::vector<float>{1.0F, 2.0F});
            Assertions::require(some.has_value(), "a matrix must be creatable");
            const auto unattended = plainBackend.attention(*some, *some, *some, 1);
            Assertions::assertTrue(!unattended.has_value() && unattended.error().code == ErrorCode::Unsupported && unattended.error().message.contains("the plain backend"),
                                   "nor attention");
        })
        .Execute();
}};

/// The image of the example of a published encoder: three channels of 518 x 518 numbers between
/// -2 and 2, each a formula of whole numbers, so that the code of the publisher and the workshop
/// are given the same numbers.
std::vector<float> imageOfTheExample(std::size_t side) {
    std::vector<float> pixels(3 * side * side);
    for (std::size_t c = 0; c < 3; ++c) {
        for (std::size_t y = 0; y < side; ++y) {
            for (std::size_t x = 0; x < side; ++x) {
                const std::size_t level = (7 * x + 13 * y + 101 * c + 3 * ((x * y) % 97)) % 256;
                pixels[(c * side + y) * side + x] = static_cast<float>(static_cast<double>(level) / 255.0 * 4.0 - 2.0);
            }
        }
    }
    return pixels;
}

/// The other images DINOv2 is compared on, by the greys their formulas give, 0 to 255, brought between -2 and 2: a dark
/// disc in a texture, squares of the two extremes, one grey, and a frame of the simulated source.
std::vector<float> otherImage(std::string_view name) {
    constexpr std::size_t side = 518;
    constexpr std::size_t small = 74; // each pixel of the simulated frame is repeated 7 x 7
    std::vector<std::size_t> frame;
    if (name == "simulated") {
        auto source = SimulatedUltrasoundSource::create({.geometry = {small, small}, .frameCount = 6, .seed = 100});
        Assertions::require(source.has_value(), "the simulated source must be creatable");
        for (std::size_t index = 0; index < 6; ++index) {
            const auto next = (*source)->next();
            Assertions::require(next.has_value(), "the simulated source must give frame {}", index);
            frame.clear();
            for (const float value : next->pixels()) {
                frame.push_back(static_cast<std::size_t>(std::floor(static_cast<double>(value) * 255.0 + 0.5)));
            }
        }
    }
    const auto level = [&](std::size_t c, std::size_t y, std::size_t x) -> std::size_t {
        if (name == "disc") {
            const std::size_t across = x > 259 ? x - 259 : 259 - x;
            const std::size_t down = y > 200 ? y - 200 : 200 - y;
            const std::size_t texture = 37 * x + 91 * y + 5 * ((x * y) % 61);
            return across * across + down * down < 8100 ? 20 + texture % 40 : 90 + texture % 120;
        }
        if (name == "edges") {
            return (x / 37 + y / 53 + c) % 2 * 255;
        }
        return name == "simulated" ? frame[(y / 7) * small + x / 7] : 128;
    };
    std::vector<float> pixels(3 * side * side);
    for (std::size_t c = 0; c < 3; ++c) {
        for (std::size_t y = 0; y < side; ++y) {
            for (std::size_t x = 0; x < side; ++x) {
                pixels[(c * side + y) * side + x] = static_cast<float>(static_cast<double>(level(c, y, x)) / 255.0 * 4.0 - 2.0);
            }
        }
    }
    return pixels;
}

/// The tolerance of a published encoder against the example its publisher's code computed: a
/// number of a token may differ from the example's by this much, for tokens whose numbers go up to
/// about 8. The publisher's code sums in 32-bit floats, in an order of its own, through twelve
/// blocks.
constexpr double publishedTolerance = 5e-4;

/// An encoder others published, and the example kept of what its publisher's code gives.
struct PublishedEncoder {
    std::string_view example;
    std::string_view repository;
    std::string_view licence; ///< As its repository states it.
    std::size_t width;
    std::size_t heads;
    std::size_t patch;
    std::size_t side; ///< Of its image, in pixels.
};

/// Compares what the engine gives with the example; where the weights were not fetched, the example alone is checked.
void compareWithItsPublisher(const PublishedEncoder& published) {
    const auto example = compute::readSafetensors(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "published" / published.example);
    Assertions::require(example.has_value(), "the example must be readable: {}", example ? "" : example.error().message);
    const auto said = [&](std::string_view key) {
        const auto found = example->metadata.find(key);
        Assertions::require(found != example->metadata.end(), "the example says its '{}'", key);
        return found->second;
    };
    Assertions::assertEqual(std::string{"worldbolt.published-example.v1"}, said("format"));
    Assertions::assertTrue(said("model").contains(published.repository) && said("licence_stated_by_the_repository") == published.licence &&
                               said("computed_with").contains("transformers") && said("computed_with").contains("PyTorch") && !said("computed_on").empty(),
                           "the example says what it is of, under what licence its repository states, and what computed it");
    const compute::Tensor* ofTheImage = example->find("example.of_the_image");
    const compute::Tensor* ofPatches = example->find("example.of_patches");
    const compute::Tensor* meanOfPatches = example->find("example.mean_of_patches");
    Assertions::require(ofTheImage != nullptr && ofPatches != nullptr && meanOfPatches != nullptr && ofTheImage->elementCount() == published.width &&
                            ofPatches->rank() == 2 && ofPatches->shape()[1] == published.width && meanOfPatches->elementCount() == published.width,
                        "the example holds the token of the image, the tokens of some patches and the mean of all");
    // The patches the example kept, as "column,row;column,row".
    std::vector<std::pair<std::size_t, std::size_t>> kept;
    for (const auto part : std::views::split(said("patches"), ';')) {
        const std::string_view text{part.begin(), part.end()};
        const std::size_t comma = text.find(',');
        std::size_t column = 0;
        std::size_t row = 0;
        Assertions::require(comma != std::string_view::npos && std::from_chars(text.data(), text.data() + comma, column).ec == std::errc{} &&
                                std::from_chars(text.data() + comma + 1, text.data() + text.size(), row).ec == std::errc{},
                            "a patch of the example is a column and a row: '{}'", text);
        kept.emplace_back(column, row);
    }
    Assertions::require(kept.size() == ofPatches->shape()[0] && kept.size() == 5, "five patches were kept");
    // The image the workshop makes is the image the publisher's code was given: the same bytes.
    const std::vector<float> pixels = imageOfTheExample(published.side);
    const std::string digest = compute::sha256(std::span{reinterpret_cast<const std::uint8_t*>(pixels.data()), pixels.size() * sizeof(float)});
    Assertions::assertEqual(said("image_sha256"), digest);

    // The weights are never committed: where they were not fetched, nothing more is checked, and that is said.
    const auto fetched = std::filesystem::path{WORLDBOLT_FETCHED_WEIGHTS_DIR} / "huggingface" / published.repository / said("revision") / "model.safetensors";
    std::error_code ignored;
    if (!std::filesystem::exists(fetched, ignored)) {
        std::println("the weights of {} were not fetched ({}): the engine is not compared with the example here", said("model"), fetched.string());
        return;
    }
    const auto weights = compute::readSafetensors(fetched);
    Assertions::require(weights.has_value(), "the fetched weights must be readable: {}", weights ? "" : weights.error().message);
    Assertions::assertEqual(said("weights_sha256"), weights->sha256);
    const std::size_t across = published.side / published.patch;
    const VisionEncoderConfig config{.heads = published.heads, .epsilon = 1e-6F};
    Assertions::assertTrue(said("heads") == std::to_string(published.heads) && said("epsilon") == "1e-6", "the example says the heads and what is added to a variance");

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
    // The reference backend computes it too, in about a minute: it is used here only where nothing faster is.
    if (backends.empty()) {
        backends.push_back(std::make_shared<const compute::ReferenceBackend>());
    }
    const auto wantedOfTheImage = *ofTheImage->floats();
    const auto wantedOfPatches = *ofPatches->floats();
    const auto wantedMean = *meanOfPatches->floats();
    for (const auto& backend : backends) {
        auto encoder = VisionEncoder::create(*weights, config, backend);
        Assertions::require(encoder.has_value(), "the published weights must give an encoder on {}: {}", backend->name(), encoder ? "" : encoder.error().message);
        Assertions::assertTrue((*encoder)->blocks() == 12 && (*encoder)->width() == published.width && (*encoder)->patch() == published.patch && (*encoder)->patches() == across * across,
                               "twelve blocks, and the tokens and the patches its publisher states");
        const auto began = std::chrono::steady_clock::now();
        const auto encoded = (*encoder)->encode(pixels, published.side, published.side);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        Assertions::require(encoded.has_value(), "{} must encode the image: {}", backend->name(), encoded ? "" : encoded.error().message);
        double largest = 0.0;
        double spread = 0.0;
        const auto apart = [&](std::span<const float> computed, std::span<const float> wanted) {
            for (std::size_t i = 0; i < wanted.size(); ++i) {
                largest = widened(largest, std::abs(static_cast<double>(computed[i]) - static_cast<double>(wanted[i])));
                spread = std::max(spread, std::abs(static_cast<double>(wanted[i])));
            }
        };
        apart(encoded->ofTheImage(), wantedOfTheImage);
        for (std::size_t index = 0; index < kept.size(); ++index) {
            apart(encoded->ofPatch(kept[index].first, kept[index].second), wantedOfPatches.subspan(index * published.width, published.width));
        }
        std::vector<float> mean(published.width);
        for (std::size_t i = 0; i < published.width; ++i) {
            double sum = 0.0;
            for (std::size_t row = 0; row < across; ++row) {
                for (std::size_t column = 0; column < across; ++column) {
                    sum += static_cast<double>(encoded->ofPatch(column, row)[i]);
                }
            }
            mean[i] = static_cast<float>(sum / static_cast<double>(across * across));
        }
        apart(mean, wantedMean);
        std::println("{} on {}{}: the largest difference from what its publisher's code gives is {:.2e}, among numbers up to {:.2f}; encoded in {:.2f} s", said("model"),
                     backend->name(), backend->device().empty() ? std::string{} : std::format(" ({})", backend->device()), largest, spread, seconds);
        Assertions::require(largest <= publishedTolerance, "{}: the largest difference is {}, above the tolerance of {}", backend->name(), largest, publishedTolerance);
    }
}

const speclab::Register reproducesAPublishedModel{"The engine gives what the code of its publisher gives of a published image encoder", "models,integration", [] {
    return speclab::Test("MOD-VISION-004")
        .Then("the example kept with the workshop is of the image its formula gives; and where the published weights were fetched, on every backend the engine can use, the token of the image, the tokens of five patches and the mean of the tokens of all the patches are those of the example within the tolerance", [] {
            compareWithItsPublisher({.example = "dinov2-small.example.safetensors", .repository = "facebook/dinov2-small", .licence = "apache-2.0", .width = 384, .heads = 6, .patch = 14, .side = 518});
        })
        .Execute();
}};

const speclab::Register reproducesItOnOtherImages{"The engine gives what the code of its publisher gives of a published image encoder on images of other kinds", "models,integration", [] {
    return speclab::Test("MOD-VISION-009")
        .Then("a dark disc in a texture, squares of the two extremes, one grey and a frame of the simulated source are the images the example states; where the published weights were fetched, on the fastest backend at hand, the token of each image, the tokens of three patches and the mean of all are those of the example within the tolerance", [] {
            const auto example = compute::readSafetensors(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "published" / "dinov2-small-images.example.safetensors");
            Assertions::require(example.has_value(), "the example must be readable: {}", example ? "" : example.error().message);
            const auto said = [&](const std::string& key) {
                const auto found = example->metadata.find(key);
                Assertions::require(found != example->metadata.end(), "the example says its '{}'", key);
                return found->second;
            };
            Assertions::assertTrue(said("format") == "worldbolt.published-examples.v1" && said("images") == "disc;edges;flat;simulated" && said("patches") == "0,0;18,14;36,36" &&
                                       said("licence_stated_by_the_repository") == "apache-2.0" && said("computed_with").contains("transformers") && !said("computed_on").empty(),
                                   "the example says its images, its patches, the licence its repository states and what computed it");
            constexpr std::array<std::pair<std::size_t, std::size_t>, 3> kept{{{0, 0}, {18, 14}, {36, 36}}};
            const std::array<std::string, 4> names{"disc", "edges", "flat", "simulated"};
            std::map<std::string, std::vector<float>> images;
            for (const std::string& name : names) {
                images[name] = otherImage(name);
                const auto& pixels = images[name];
                Assertions::assertEqual(said(name + ".image_sha256"), compute::sha256(std::span{reinterpret_cast<const std::uint8_t*>(pixels.data()), pixels.size() * sizeof(float)}));
            }
            const auto fetched = std::filesystem::path{WORLDBOLT_FETCHED_WEIGHTS_DIR} / "huggingface" / "facebook/dinov2-small" / said("revision") / "model.safetensors";
            std::error_code ignored;
            if (!std::filesystem::exists(fetched, ignored)) {
                std::println("the weights of {} were not fetched ({}): the engine is not compared with the example here", said("model"), fetched.string());
                return;
            }
            const auto weights = compute::readSafetensors(fetched);
            Assertions::require(weights.has_value(), "the fetched weights must be readable: {}", weights ? "" : weights.error().message);
            Assertions::assertEqual(said("weights_sha256"), weights->sha256);
            // A card where there is one: the other backends are compared on the image of MOD-VISION-004, which takes them seconds.
            std::shared_ptr<const compute::Backend> backend;
            if (auto card = compute::VulkanBackend::create(0, compute::hostDomain); card) {
                backend = std::move(*card);
            } else if (auto avx2 = compute::Avx2Backend::create(compute::probeProcessor().vectorUnits); avx2) {
                backend = std::move(*avx2);
            } else {
                backend = std::make_shared<const compute::ReferenceBackend>();
            }
            const auto encoder = VisionEncoder::create(*weights, {.heads = 6, .epsilon = 1e-6F}, backend);
            Assertions::require(encoder.has_value(), "the published weights must give an encoder: {}", encoder ? "" : encoder.error().message);
            for (const std::string& name : names) {
                const auto encoded = (*encoder)->encode(images[name], 518, 518);
                Assertions::require(encoded.has_value(), "the image '{}' must be encoded: {}", name, encoded ? "" : encoded.error().message);
                const auto wanted = [&](const std::string& what, std::size_t count) {
                    const compute::Tensor* tensor = example->find(name + what);
                    Assertions::require(tensor != nullptr && tensor->elementCount() == count * 384, "the example holds '{}{}'", name, what);
                    return *tensor->floats();
                };
                double largest = 0.0;
                double highest = 0.0;
                const auto apart = [&](std::span<const float> computed, std::span<const float> expected) {
                    for (std::size_t i = 0; i < expected.size(); ++i) {
                        largest = widened(largest, std::abs(static_cast<double>(computed[i]) - static_cast<double>(expected[i])));
                        highest = std::max(highest, std::abs(static_cast<double>(expected[i])));
                    }
                };
                apart(encoded->ofTheImage(), wanted(".of_the_image", 1));
                for (std::size_t index = 0; index < kept.size(); ++index) {
                    apart(encoded->ofPatch(kept[index].first, kept[index].second), wanted(".of_patches", 3).subspan(index * 384, 384));
                }
                std::vector<double> sums(384, 0.0);
                for (std::size_t patch = 0; patch < 37 * 37; ++patch) {
                    const auto token = encoded->ofPatch(patch % 37, patch / 37);
                    for (std::size_t i = 0; i < sums.size(); ++i) {
                        sums[i] += static_cast<double>(token[i]) / (37.0 * 37.0);
                    }
                }
                std::vector<float> mean(sums.size());
                std::ranges::transform(sums, mean.begin(), [](double sum) { return static_cast<float>(sum); });
                apart(mean, wanted(".mean_of_patches", 1));
                std::println("DINOv2 small on {}, the image '{}': the largest difference from its publisher's code is {:.2e}, among numbers up to {:.2f}", backend->name(), name, largest, highest);
                Assertions::require(largest <= publishedTolerance, "the image '{}': the largest difference is {}, above the tolerance of {}", name, largest, publishedTolerance);
            }
        })
        .Execute();
}};

const speclab::Register reproducesAnEncoderOfUltrasound{"The engine gives what the code of its publisher gives of a published encoder of ultrasound images", "models,integration", [] {
    return speclab::Test("MOD-VISION-008")
        .Then("the same for USFM, whose attentions add for the places of two patches, and whose repository states a licence that forbids commercial use", [] {
            compareWithItsPublisher({.example = "usfm.example.safetensors", .repository = "Larxel/USFM", .licence = "cc-by-nc-4.0", .width = 768, .heads = 12, .patch = 16, .side = 224});
        })
        .Execute();
}};

const speclab::Register takesItsWeightsByParts{"An image encoder whose weights are read part by part gives the tokens of one read whole", "models,integration", [] {
    return speclab::Test("MOD-VISION-006")
        .Then("on the reference and on a card, whole or split between the two, the tokens are the same numbers; the weights are held one block at a time, and none once the encoder is made; a file with a tensor missing is refused as it is when it is read whole", [] {
            const Sizes sizes{.width = 48, .heads = 3, .patch = 4, .across = 10, .down = 7, .hidden = 96, .blocks = 12};
            Tensors tensors = smallEncoder(sizes);
            const VisionEncoderConfig config{.heads = sizes.heads, .epsilon = 1e-6F};
            const std::size_t width = sizes.across * sizes.patch;
            const std::size_t height = sizes.down * sizes.patch;
            std::vector<float> pixels(3 * width * height);
            for (std::size_t i = 0; i < pixels.size(); ++i) {
                pixels[i] = static_cast<float>(1.5 * patterned(i, 77));
            }
            const std::filesystem::path path = std::filesystem::temp_directory_path() / std::format("worldbolt-parts-{}.safetensors", std::random_device{}());
            struct Clean {
                std::filesystem::path path;
                ~Clean() {
                    std::error_code ignored;
                    std::filesystem::remove(path, ignored);
                }
            } const clean{path};
            const auto open = [&] {
                const auto bytes = compute::encodeSafetensors(tensors, {});
                Assertions::require(bytes.has_value(), "the weights must be written");
                std::ofstream{path, std::ios::binary}.write(reinterpret_cast<const char*>(bytes->data()), static_cast<std::streamsize>(bytes->size()));
                auto lane = compute::MappedLane::open(path);
                Assertions::require(lane.has_value(), "the file must be mappable");
                auto parts = compute::WeightsByParts::open(std::move(*lane), {.chunkBytes = 4096, .inFlight = 2});
                Assertions::require(parts.has_value(), "the file must be opened by parts: {}", parts ? "" : parts.error().message);
                return std::move(*parts);
            };
            const compute::WeightsFile whole = asFile(tensors);
            const compute::WeightsByParts parts = open();
            const auto same = [&](const std::shared_ptr<const compute::Backend>& backend, const std::optional<VisionEncoder::Split>& split, std::string_view where) {
                const auto one = VisionEncoder::create(whole, config, backend, split);
                const auto other = VisionEncoder::create(parts, config, backend, split);
                Assertions::require(one.has_value() && other.has_value() && (*other)->blocks() == sizes.blocks, "both must be made on {}: {}", where, other ? "" : other.error().message);
                Assertions::require(parts.heldBytes() == 0, "nothing of the file is held once the encoder is made on {}", where);
                const auto expected = (*one)->encode(pixels, width, height);
                const auto encoded = (*other)->encode(pixels, width, height);
                Assertions::require(expected.has_value() && encoded.has_value() && std::ranges::equal(*encoded->tokens.floats(), *expected->tokens.floats()), "the same tokens on {}", where);
            };
            const auto reference = std::make_shared<const compute::ReferenceBackend>();
            same(reference, std::nullopt, "the reference");
            if (auto card = compute::VulkanBackend::create(0, compute::hostDomain); card) {
                const std::shared_ptr<const compute::Backend> vulkan = std::move(*card);
                same(vulkan, std::nullopt, "a card");
                same(vulkan, VisionEncoder::Split{.from = 5, .backend = reference}, "a card and the reference");
            }
            // A block of the twelve is about a thirteenth of the file; its largest tensor is read beside it.
            Assertions::assertTrue(parts.mostHeldBytes() < parts.fileBytes() / 6, std::format("{} of {} bytes are held at most", parts.mostHeldBytes(), parts.fileBytes()));

            tensors.erase("encoder.layer.7.mlp.fc1.bias");
            const auto missing = VisionEncoder::create(open(), config, reference);
            const auto missingWhole = VisionEncoder::create(asFile(tensors), config, reference);
            Assertions::assertTrue(!missing.has_value() && !missingWhole.has_value() && missing.error().message == missingWhole.error().message, "a missing tensor is refused in the same words");
        })
        .Execute();
}};

} // namespace
