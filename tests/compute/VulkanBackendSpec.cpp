// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for the Vulkan backend. It is compared with the reference backend, operation by
//       operation, within the tolerances it states, on every adapter the drivers of the machine
//       show. A machine or a build without Vulkan must give a reason, not a failure: there the
//       scenarios check the refusal and nothing else.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.vulkan;
import worldbolt.compute.vulkan.backend;

namespace {

using namespace worldbolt;
using namespace worldbolt::compute;
using speclab::core::Assertions;

/// A value in [-1, 1) that depends only on its arguments.
float patterned(std::size_t i, std::size_t salt) {
    const std::uint64_t mixed = (i * 0x9E3779B97F4A7C15ULL + salt * 0xBF58476D1CE4E5B9ULL) ^ ((i + salt) << 21);
    return static_cast<float>(static_cast<double>((mixed >> 11) % 2'000'001) / 1'000'000.0 - 1.0);
}

Tensor patternedTensor(std::vector<std::size_t> shape, std::size_t salt, float scale = 1.0F) {
    auto tensor = Tensor::create(std::move(shape));
    Assertions::require(tensor.has_value(), "the tensor must be creatable");
    const auto values = *tensor->floats();
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = patterned(i, salt) * scale;
    }
    return *tensor;
}

Tensor placed(const Backend& backend, const Tensor& tensor) {
    auto result = backend.place(tensor);
    Assertions::require(result.has_value(), "a tensor must be placeable: {}", result ? "" : result.error().message);
    return *result;
}

std::vector<float> fetched(const Backend& backend, const Result<Tensor>& tensor) {
    Assertions::require(tensor.has_value(), "the operation must succeed: {}", tensor ? "" : tensor.error().message);
    const auto readable = backend.fetch(*tensor);
    Assertions::require(readable.has_value(), "the result must be fetchable: {}", readable ? "" : readable.error().message);
    const auto values = readable->floats();
    Assertions::require(values.has_value(), "what was fetched must be readable");
    return {values->begin(), values->end()};
}

std::vector<float> elements(const Result<Tensor>& tensor) {
    Assertions::require(tensor.has_value(), "the reference must compute");
    return {tensor->floats()->begin(), tensor->floats()->end()};
}

void requireError(const Result<Tensor>& result, ErrorCode expected, std::string_view what) {
    Assertions::require(!result.has_value(), "{} must fail", what);
    Assertions::require(result.error().code == expected, "{} must give '{}', not '{}': {}", what, toString(expected),
                        toString(result.error().code), result.error().message);
}

/// The backends of every adapter Vulkan shows on this machine. Empty when there is none: the
/// refusal has then been checked.
std::vector<std::shared_ptr<const VulkanBackend>> everyAdapter() {
    std::vector<std::shared_ptr<const VulkanBackend>> backends;
    const auto adapters = enumerateVulkanAdapters();
    if (!adapters) {
        const auto refused = VulkanBackend::create(0, hostDomain);
        Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Unsupported && !refused.error().message.empty(),
                            "without Vulkan the backend is refused with a reason");
        return backends;
    }
    for (std::size_t i = 0; i < adapters->size(); ++i) {
        auto backend = VulkanBackend::create(i, hostDomain);
        if (!backend) {
            Assertions::require(backend.error().code == ErrorCode::Unsupported && !backend.error().message.empty(),
                                "an adapter that cannot compute is refused with a reason: {}", backend.error().message);
            continue;
        }
        backends.push_back(std::move(*backend));
    }
    return backends;
}

const speclab::Register agreesWithReference{"The Vulkan backend agrees with the reference within its stated tolerances", "compute,integration", [] {
    return speclab::Test("CMP-VKB-001")
        .Then("on every adapter, each operation is within its tolerance of the reference, for sizes around the edges of its kernels", [] {
            const ReferenceBackend reference;
            for (const auto& created : everyAdapter()) {
                const VulkanBackend& vulkan = *created;
                Assertions::assertEqual("Vulkan", vulkan.name());
                Assertions::require(!vulkan.device().empty(), "the backend names its adapter");
                Assertions::assertTrue(vulkan.precision() == ElementType::Float32, "float32");
                Assertions::require(vulkan.largestTensorBytes() >= (1ULL << 27), "an adapter holds tensors of 128 MiB at least");

                double largestLinear = 0.0;
                for (const std::size_t in : {1U, 3U, 4U, 5U, 63U, 64U, 65U, 257U}) {
                    for (const std::size_t rows : {1U, 3U, 70U}) {
                        const std::size_t out = 5;
                        const Tensor input = patternedTensor({rows, in}, 1);
                        const Tensor weight = patternedTensor({out, in}, 2);
                        const Tensor bias = patternedTensor({out}, 3);
                        const auto expected = elements(reference.linear(input, weight, bias));
                        const auto computed =
                            fetched(vulkan, vulkan.linear(placed(vulkan, input), placed(vulkan, weight), placed(vulkan, bias)));
                        Assertions::require(computed.size() == expected.size(), "the linear layer gives {} outputs", expected.size());
                        const auto x = *input.floats();
                        const auto w = *weight.floats();
                        const auto b = *bias.floats();
                        for (std::size_t r = 0; r < rows; ++r) {
                            for (std::size_t o = 0; o < out; ++o) {
                                double magnitude = std::abs(static_cast<double>(b[o]));
                                for (std::size_t k = 0; k < in; ++k) {
                                    magnitude += std::abs(static_cast<double>(x[r * in + k]) * static_cast<double>(w[o * in + k]));
                                }
                                const double difference =
                                    std::abs(static_cast<double>(computed[r * out + o]) - static_cast<double>(expected[r * out + o]));
                                Assertions::require(difference <= VulkanBackend::linearTolerance * magnitude,
                                                    "{}: width {}, {} rows: an output differs by {} for a magnitude of {}",
                                                    vulkan.device(), in, rows, difference, magnitude);
                                largestLinear = std::max(largestLinear, difference / magnitude);
                            }
                        }
                    }
                }

                double largestMean = 0.0;
                for (const std::size_t rows : {1U, 3U, 4U, 5U, 256U, 1001U}) {
                    const std::size_t columns = 70;
                    const Tensor input = patternedTensor({rows, columns}, 4);
                    const auto expected = elements(reference.meanOfRows(input));
                    const auto computed = fetched(vulkan, vulkan.meanOfRows(placed(vulkan, input)));
                    Assertions::require(computed.size() == columns, "one mean per column");
                    const auto x = *input.floats();
                    for (std::size_t c = 0; c < columns; ++c) {
                        double magnitude = 0.0;
                        for (std::size_t r = 0; r < rows; ++r) {
                            magnitude += std::abs(static_cast<double>(x[r * columns + c]));
                        }
                        magnitude /= static_cast<double>(rows);
                        const double difference = std::abs(static_cast<double>(computed[c]) - static_cast<double>(expected[c]));
                        Assertions::require(difference <= VulkanBackend::meanTolerance * magnitude,
                                            "{}: {} rows: a mean differs by {} for a magnitude of {}", vulkan.device(), rows,
                                            difference, magnitude);
                        largestMean = std::max(largestMean, difference / magnitude);
                    }
                }

                // The activation over the whole range where it is neither 0 nor its operand, and beyond.
                double largestGelu = 0.0;
                const Tensor wide = patternedTensor({64, 129}, 5, 12.0F);
                const auto expectedGelu = elements(reference.gelu(wide));
                const auto computedGelu = fetched(vulkan, vulkan.gelu(placed(vulkan, wide)));
                Assertions::require(computedGelu.size() == expectedGelu.size(), "one activation per element");
                for (std::size_t i = 0; i < expectedGelu.size(); ++i) {
                    const double scale = std::max(1.0, std::abs(static_cast<double>((*wide.floats())[i])));
                    const double difference = std::abs(static_cast<double>(computedGelu[i]) - static_cast<double>(expectedGelu[i]));
                    Assertions::require(difference <= VulkanBackend::geluTolerance * scale, "{}: gelu({}) differs by {}",
                                        vulkan.device(), (*wide.floats())[i], difference);
                    largestGelu = std::max(largestGelu, difference / scale);
                }

                // What only moves or compares values is the reference's, bit for bit.
                const Tensor a = patternedTensor({7, 33}, 6);
                const Tensor b = patternedTensor({7, 33}, 7);
                const Tensor narrow = patternedTensor({7, 2}, 8);
                const Tensor pa = placed(vulkan, a);
                const Tensor pb = placed(vulkan, b);
                const Tensor pn = placed(vulkan, narrow);
                Assertions::assertTrue(fetched(vulkan, vulkan.add(pa, pb)) == elements(reference.add(a, b)), "the same sum");
                Assertions::assertTrue(fetched(vulkan, vulkan.clamp(pa, -0.25F, 0.5F)) == elements(reference.clamp(a, -0.25F, 0.5F)),
                                       "the same clamp");
                const std::array<const Tensor*, 3> hostParts{&a, &narrow, &b};
                const std::array<const Tensor*, 3> cardParts{&pa, &pn, &pb};
                const auto joined = vulkan.concatenateColumns(cardParts);
                Assertions::require(joined.has_value() && std::ranges::equal(joined->shape(), std::array<std::size_t, 2>{7, 68}),
                                    "seven rows of 68 columns");
                Assertions::assertTrue(fetched(vulkan, joined) == elements(reference.concatenateColumns(hostParts)),
                                       "the same concatenation");
                const Tensor row = patternedTensor({1, 33}, 9);
                Assertions::assertTrue(fetched(vulkan, vulkan.repeatRow(placed(vulkan, row), 130)) == elements(reference.repeatRow(row, 130)),
                                       "the same repetition");
                std::println("{}: largest differences from the reference: linear {:.3g}, mean {:.3g}, gelu {:.3g}", vulkan.device(),
                             largestLinear, largestMean, largestGelu);
            }
        })
        .Execute();
}};

/// Elements no backend of these scenarios holds.
class ForeignElements final : public HeldElements {
public:
    [[nodiscard]] const void* holder() const noexcept override { return this; }
};

const speclab::Register refusesWhatItDoesNotHold{"A backend computes only on what it holds, and refuses what does not fit", "compute,unit", [] {
    return speclab::Test("CMP-VKB-002")
        .Then("a tensor that was not placed, a tensor of another executor and operands that do not fit are refused with the reference's errors", [] {
            const auto foreign = Tensor::held({2, 2}, ElementType::Float32, hostDomain, std::make_shared<ForeignElements>());
            Assertions::require(foreign.has_value(), "a tensor held elsewhere must be creatable");
            // A backend that computes in host memory gives back what the program can read, and nothing else.
            const ReferenceBackend reference;
            const Tensor readable = patternedTensor({2, 2}, 1);
            Assertions::assertTrue(elements(reference.place(readable)) == elements(Result<Tensor>{readable}), "placed as it is");
            Assertions::assertTrue(elements(reference.fetch(readable)) == elements(Result<Tensor>{readable}), "fetched as it is");
            requireError(reference.place(*foreign), ErrorCode::InvalidArgument, "placing a tensor another executor holds");
            requireError(reference.fetch(*foreign), ErrorCode::InvalidArgument, "fetching a tensor another executor holds");
            requireError(reference.gelu(*foreign), ErrorCode::Unsupported, "computing in host memory on a held tensor");

            const auto backends = everyAdapter();
            if (const auto adapters = enumerateVulkanAdapters(); adapters && !backends.empty()) {
                const auto beyond = VulkanBackend::create(adapters->size(), hostDomain);
                Assertions::require(!beyond.has_value() && beyond.error().code == ErrorCode::InvalidArgument,
                                    "there is no adapter after the last one");
            }
            for (const auto& created : backends) {
                const VulkanBackend& vulkan = *created;
                const Tensor matrix = placed(vulkan, patternedTensor({2, 3}, 2));
                const Tensor weight = placed(vulkan, patternedTensor({4, 3}, 3));
                const Tensor bias = placed(vulkan, patternedTensor({4}, 4));
                Assertions::assertTrue(matrix.heldElements() != nullptr && !matrix.floats().has_value(),
                                       "a placed tensor is held by the adapter and cannot be read directly");
                requireError(vulkan.gelu(readable), ErrorCode::InvalidArgument, "an operand that was not placed");
                requireError(vulkan.gelu(*foreign), ErrorCode::InvalidArgument, "an operand another executor holds");
                requireError(vulkan.place(*foreign), ErrorCode::InvalidArgument, "placing a tensor another executor holds");
                requireError(vulkan.fetch(*foreign), ErrorCode::InvalidArgument, "fetching a tensor another executor holds");
                Assertions::assertTrue(vulkan.place(matrix).has_value(), "what is already placed stays where it is");

                requireError(vulkan.linear(matrix, weight, placed(vulkan, patternedTensor({3}, 5))), ErrorCode::ShapeMismatch,
                             "a bias that does not fit");
                requireError(vulkan.linear(bias, weight, bias), ErrorCode::ShapeMismatch, "an input that is not a matrix");
                requireError(vulkan.add(matrix, weight), ErrorCode::ShapeMismatch, "adding tensors of different shapes");
                const std::array<const Tensor*, 2> uneven{&matrix, &weight};
                requireError(vulkan.concatenateColumns(uneven), ErrorCode::ShapeMismatch, "matrices of two rows and of four");
                requireError(vulkan.concatenateColumns({}), ErrorCode::InvalidArgument, "nothing to concatenate");
                requireError(vulkan.meanOfRows(bias), ErrorCode::ShapeMismatch, "the mean of the rows of a vector");
                requireError(vulkan.repeatRow(matrix, 2), ErrorCode::ShapeMismatch, "repeating a matrix of two rows");
                requireError(vulkan.repeatRow(placed(vulkan, patternedTensor({1, 3}, 6)), 0), ErrorCode::InvalidArgument,
                             "repeating a row zero times");
                requireError(vulkan.clamp(matrix, 1.0F, 0.0F), ErrorCode::InvalidArgument, "bounds in the wrong order");

                // Two backends on the same adapter are two executors: one does not compute on the other's tensors.
                const auto second = VulkanBackend::create(0, hostDomain);
                if (second) {
                    const Tensor elsewhere = placed(**second, patternedTensor({2, 3}, 7));
                    requireError(vulkan.add(matrix, elsewhere), ErrorCode::InvalidArgument, "an operand of another backend");
                }
            }
        })
        .Execute();
}};

const speclab::Register handsOverTogether{"The operations between two fetches reach the adapter together", "compute,integration", [] {
    return speclab::Test("CMP-VKB-003")
        .Then("a chain of operations is one batch, a longer chain than a batch holds is still computed, and tensors outlive their backend", [] {
            const ReferenceBackend reference;
            for (auto& created : everyAdapter()) {
                const VulkanBackend& vulkan = *created;
                const VulkanBackend::Activity before = vulkan.activity();
                Assertions::assertTrue(before.submissions == 0 && before.dispatches == 0, "nothing was asked of the adapter yet");
                const Tensor input = patternedTensor({16, 8}, 1);
                const Tensor weight = patternedTensor({4, 8}, 2);
                const Tensor bias = patternedTensor({4}, 3);
                const auto hidden = vulkan.linear(placed(vulkan, input), placed(vulkan, weight), placed(vulkan, bias));
                Assertions::require(hidden.has_value(), "the layer must be accepted");
                const auto activated = vulkan.gelu(*hidden);
                Assertions::assertEqual(0, vulkan.activity().submissions);
                const auto values = fetched(vulkan, activated);
                const VulkanBackend::Activity after = vulkan.activity();
                Assertions::assertEqual(1, after.submissions);
                Assertions::assertEqual(2, after.dispatches);
                Assertions::assertEqual((16 * 8 + 4 * 8 + 4) * 4, after.bytesPlaced);
                Assertions::assertEqual(16 * 4 * 4, after.bytesFetched);
                Assertions::assertEqual(16 * 4, values.size());

                // 300 sums in a row: more kernels than one batch holds. Each adds 0.25, which is exact.
                const Tensor quarter = placed(vulkan, *Tensor::fromFloats({2, 2}, std::array{0.25F, 0.25F, 0.25F, 0.25F}));
                Result<Tensor> total = placed(vulkan, *Tensor::fromFloats({2, 2}, std::array{1.0F, 2.0F, 3.0F, 4.0F}));
                for (int i = 0; i < 300; ++i) {
                    total = vulkan.add(*total, quarter);
                    Assertions::require(total.has_value(), "sum {} must be accepted", i);
                }
                Assertions::assertTrue(fetched(vulkan, total) == std::vector<float>{76.0F, 77.0F, 78.0F, 79.0F}, "300 quarters were added");
                Assertions::assertEqual(3, vulkan.activity().submissions);
                Assertions::assertEqual(302, vulkan.activity().dispatches);

                // A tensor keeps its adapter open: it can be released after the backend that made it.
                Result<Tensor> pending = vulkan.gelu(quarter); // never fetched
                Assertions::require(pending.has_value(), "the activation must be accepted");
                const Tensor survivor = quarter;
                created.reset();
                Assertions::assertTrue(survivor.heldElements() != nullptr, "the tensor still exists");
            }
        })
        .Execute();
}};

} // namespace
