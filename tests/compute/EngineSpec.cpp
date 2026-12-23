// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for the parts of the engine that compute: the digest that identifies a weights
//       file, the safetensors reader, the operations of the reference backend and the bricks.
//       Expected values were computed by hand or are published test vectors.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.sha256;
import worldbolt.compute.safetensors;
import worldbolt.compute.backend;
import worldbolt.compute.bricks;
import worldbolt.compute.avx2;
import worldbolt.compute.host;

#include "SafetensorsBytes.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::compute;
using speclab::core::Assertions;
using worldbolt::test::safetensorsBytes;

std::string digestOf(std::string_view text) {
    return sha256(std::span<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

Tensor matrix(std::size_t rows, std::size_t columns, std::initializer_list<float> values) {
    auto tensor = Tensor::fromFloats({rows, columns}, std::vector<float>{values});
    Assertions::require(tensor.has_value(), "a {}x{} matrix must be creatable", rows, columns);
    return *tensor;
}

Tensor vector(std::initializer_list<float> values) {
    auto tensor = Tensor::fromFloats({values.size()}, std::vector<float>{values});
    Assertions::require(tensor.has_value(), "a vector must be creatable");
    return *tensor;
}

std::vector<float> elements(const Result<Tensor>& tensor) {
    Assertions::require(tensor.has_value(), "the operation must succeed");
    const auto values = tensor->floats();
    Assertions::require(values.has_value(), "the result must be readable");
    return {values->begin(), values->end()};
}

void requireError(const Result<Tensor>& result, ErrorCode expected, std::string_view what) {
    Assertions::require(!result.has_value(), "{} must fail", what);
    Assertions::require(result.error().code == expected, "{} must give '{}', not '{}'", what, toString(expected),
                        toString(result.error().code));
}

const speclab::Register digests{"A digest is the published SHA-256 of the bytes", "compute,unit", [] {
    return speclab::Test("CMP-SHA-001")
        .Then("the empty message, 'abc', a message that fills a block's padding and a million 'a' give their known digests", [] {
            Assertions::assertEqual("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", digestOf(""));
            Assertions::assertEqual("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", digestOf("abc"));
            Assertions::assertEqual("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
                                    digestOf("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"));
            Assertions::assertEqual("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
                                    digestOf(std::string(1'000'000, 'a')));
        })
        .Execute();
}};

const speclab::Register readsWeights{"A weights file gives its tensors, its metadata and its digest", "compute,unit", [] {
    return speclab::Test("CMP-ST-001")
        .Then("tensors are found by name with their shapes and values, in whatever order the file lists them", [] {
            const std::string header =
                R"({"__metadata__":{"format":"spec","note":"caf\u00e9"},)"
                R"("b":{"dtype":"F32","shape":[2],"data_offsets":[16,24]},)"
                R"("a.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},)"
                R"("scalar":{"dtype":"F32","shape":[],"data_offsets":[24,28]}}  )";
            const std::array<float, 7> data{1.0F, 2.0F, 3.0F, 4.0F, -0.5F, 0.25F, 7.0F};
            const auto bytes = safetensorsBytes(header, data);
            const auto weights = parseSafetensors(bytes);
            Assertions::require(weights.has_value(), "a sound file must be read");
            Assertions::assertEqual(3, weights->tensors.size());
            const Tensor* a = weights->find("a.weight");
            const Tensor* b = weights->find("b");
            const Tensor* scalar = weights->find("scalar");
            Assertions::require(a != nullptr && b != nullptr && scalar != nullptr, "the three tensors are found by name");
            Assertions::assertTrue(std::ranges::equal(a->shape(), std::array<std::size_t, 2>{2, 2}), "shape of a.weight");
            Assertions::assertTrue(std::ranges::equal(*a->floats(), std::array<float, 4>{1.0F, 2.0F, 3.0F, 4.0F}), "values of a.weight");
            Assertions::assertTrue(std::ranges::equal(*b->floats(), std::array<float, 2>{-0.5F, 0.25F}), "values of b");
            Assertions::assertTrue(scalar->rank() == 0 && (*scalar->floats())[0] == 7.0F, "a scalar has no dimension");
            Assertions::assertTrue(weights->find("absent") == nullptr, "an absent name is not found");
            Assertions::assertEqual("spec", weights->metadata.at("format"));
            Assertions::assertEqual("caf\xC3\xA9", weights->metadata.at("note"));
            Assertions::assertEqual(bytes.size(), weights->bytes);
            Assertions::assertEqual(sha256(bytes), weights->sha256);
        })
        .Execute();
}};

const speclab::Register refusesBadWeights{"A weights file that does not respect its layout is refused", "compute,robustness", [] {
    return speclab::Test("CMP-ST-002")
        .Then("lengths, offsets, sizes, names and values the reader cannot honour are Format errors, and another element type is Unsupported", [] {
            const std::array<float, 2> data{1.0F, 2.0F};
            const auto check = [&](std::string_view header, ErrorCode expected, std::string_view what) {
                const auto weights = parseSafetensors(safetensorsBytes(header, data));
                Assertions::require(!weights.has_value(), "{} must be refused", what);
                Assertions::require(weights.error().code == expected, "{} must give '{}', not '{}': {}", what, toString(expected),
                                    toString(weights.error().code), weights.error().message);
            };
            // The sound file the cases below each break in one place.
            Assertions::require(parseSafetensors(safetensorsBytes(R"({"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", data)).has_value(),
                                "the unbroken file must be read");
            check(R"({"t":{"dtype":"F32","shape":[2],"data_offsets":[0,12]}})", ErrorCode::Format, "an end beyond the data");
            check(R"({"t":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}})", ErrorCode::Format, "offsets in the wrong order");
            check(R"({"t":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})", ErrorCode::Format, "a shape of 12 bytes for 8 bytes of data");
            check(R"({"t":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}})", ErrorCode::Format, "a dimension of 0");
            check(R"({"t":{"dtype":"F32","shape":[2.0],"data_offsets":[0,8]}})", ErrorCode::Format, "a shape that is not whole numbers");
            check(R"({"t":{"dtype":"F32","shape":[2],"data_offsets":[0]}})", ErrorCode::Format, "one offset");
            check(R"({"t":{"dtype":"F32","data_offsets":[0,8]}})", ErrorCode::Format, "no shape");
            check(R"({"t":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}})", ErrorCode::Unsupported, "16-bit floats");
            check(R"({"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})",
                  ErrorCode::Format, "a name given twice");
            check(R"({"__metadata__":{"steps":6000}})", ErrorCode::Format, "metadata that is not text");
            check(R"({"t":[1,2]})", ErrorCode::Format, "a tensor described by a list");
            check(R"([1,2])", ErrorCode::Format, "a header that is not an object");
            check(R"({"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}} x)", ErrorCode::Format, "text after the header");
            check(R"({"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8]})", ErrorCode::Format, "an object that is not closed");
            check(R"({"t":{"dtype":"F32","shape":[[[[[[[[[[2]]]]]]]]]],"data_offsets":[0,8]}})", ErrorCode::Format, "deep nesting");
            check("{\"t\":\"\x01\"}", ErrorCode::Format, "a control character in a string");

            const std::array<std::uint8_t, 4> tooShort{1, 2, 3, 4};
            Assertions::assertTrue(!parseSafetensors(tooShort).has_value(), "four bytes are not a file");
            auto lying = safetensorsBytes(R"({})", data);
            lying[3] = 0x7F; // a header of two gigabytes
            const auto refused = parseSafetensors(lying);
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Format,
                                "a header longer than the file is refused before it is read");
            Assertions::assertTrue(!readSafetensors("/nonexistent/worldbolt/weights.safetensors").has_value(), "a missing file is an error");
        })
        .Execute();
}};

const speclab::Register linearLayer{"A linear layer is the input times the transposed weight, plus the bias", "compute,unit", [] {
    return speclab::Test("CMP-OP-001")
        .Then("two rows of three features through a 2x3 weight give the values computed by hand, and shapes that do not fit are refused", [] {
            const ReferenceBackend backend;
            const Tensor input = matrix(2, 3, {1.0F, 2.0F, 3.0F, -1.0F, 0.5F, 0.0F});
            const Tensor weight = matrix(2, 3, {1.0F, 0.0F, -1.0F, 0.5F, 0.5F, 0.5F});
            const Tensor bias = vector({10.0F, -1.0F});
            // Row 0: 1 - 3 + 10 = 8 and 0.5 + 1 + 1.5 - 1 = 2. Row 1: -1 + 10 = 9 and -0.5 + 0.25 - 1 = -1.25.
            Assertions::assertTrue(elements(backend.linear(input, weight, bias)) == std::vector<float>{8.0F, 2.0F, 9.0F, -1.25F},
                                   "the four outputs");
            requireError(backend.linear(matrix(1, 2, {1.0F, 2.0F}), weight, bias), ErrorCode::ShapeMismatch, "an input of two features");
            requireError(backend.linear(input, weight, vector({1.0F})), ErrorCode::ShapeMismatch, "a bias of one output");
            requireError(backend.linear(vector({1.0F, 2.0F, 3.0F}), weight, bias), ErrorCode::ShapeMismatch, "an input that is not a matrix");
        })
        .Execute();
}};

const speclab::Register activation{"The Gaussian error linear unit follows its definition", "compute,unit", [] {
    return speclab::Test("CMP-OP-002")
        .Then("0 gives 0, 1 gives 0.8413447, -1 gives -0.1586553, and large values tend to x and to 0", [] {
            const ReferenceBackend backend;
            const auto values = elements(backend.gelu(vector({0.0F, 1.0F, -1.0F, 10.0F, -10.0F})));
            Assertions::assertEqual(0.0F, values[0]);
            Assertions::assertNear(0.8413447, static_cast<double>(values[1]), 1e-7, "gelu(1)");
            Assertions::assertNear(-0.1586553, static_cast<double>(values[2]), 1e-7, "gelu(-1)");
            Assertions::assertEqual(10.0F, values[3]);
            Assertions::assertNear(0.0, static_cast<double>(values[4]), 1e-20, "gelu(-10)");
        })
        .Execute();
}};

const speclab::Register layoutOperations{"Sums, concatenations, means, repetitions and clamps do what their names say", "compute,unit", [] {
    return speclab::Test("CMP-OP-003")
        .Then("each gives the values computed by hand and refuses operands that do not fit", [] {
            const ReferenceBackend backend;
            const Tensor a = matrix(2, 2, {1.0F, 2.0F, 3.0F, 4.0F});
            const Tensor b = matrix(2, 1, {-1.0F, -2.0F});
            Assertions::assertTrue(elements(backend.add(a, a)) == std::vector<float>{2.0F, 4.0F, 6.0F, 8.0F}, "a + a");
            requireError(backend.add(a, b), ErrorCode::ShapeMismatch, "adding a 2x2 and a 2x1 matrix");

            const std::array<const Tensor*, 3> parts{&a, &b, &a};
            const auto joined = backend.concatenateColumns(parts);
            Assertions::assertTrue(elements(joined) == std::vector<float>{1.0F, 2.0F, -1.0F, 1.0F, 2.0F, 3.0F, 4.0F, -2.0F, 3.0F, 4.0F},
                                   "a, b and a side by side");
            Assertions::assertTrue(std::ranges::equal(joined->shape(), std::array<std::size_t, 2>{2, 5}), "two rows of five");
            const Tensor other = matrix(1, 2, {0.0F, 0.0F});
            const std::array<const Tensor*, 2> uneven{&a, &other};
            requireError(backend.concatenateColumns(uneven), ErrorCode::ShapeMismatch, "matrices of two rows and of one");
            requireError(backend.concatenateColumns({}), ErrorCode::InvalidArgument, "nothing to concatenate");

            const auto mean = backend.meanOfRows(a);
            Assertions::assertTrue(elements(mean) == std::vector<float>{2.0F, 3.0F}, "the mean of the rows of a");
            const auto repeated = backend.repeatRow(*mean, 3);
            Assertions::assertTrue(elements(repeated) == std::vector<float>{2.0F, 3.0F, 2.0F, 3.0F, 2.0F, 3.0F}, "the row three times");
            requireError(backend.repeatRow(a, 2), ErrorCode::ShapeMismatch, "repeating a matrix of two rows");

            Assertions::assertTrue(elements(backend.clamp(vector({-0.5F, 0.25F, 1.5F}), 0.0F, 1.0F)) == std::vector<float>{0.0F, 0.25F, 1.0F},
                                   "values brought into [0, 1]");
            requireError(backend.clamp(a, 1.0F, 0.0F), ErrorCode::InvalidArgument, "bounds in the wrong order");
            Assertions::assertEqual("reference", backend.name());
            Assertions::assertTrue(backend.precision() == ElementType::Float32 && backend.domain() == hostDomain, "float32 in host memory");
        })
        .Execute();
}};

const speclab::Register referenceIsAccurate{"The reference backend sums without losing what a 32-bit sum loses", "compute,unit", [] {
    return speclab::Test("CMP-OP-004")
        .Then("one large term, a small one and the opposite large term give the small one, not 0", [] {
            const ReferenceBackend backend;
            // In 32-bit floats, 16777216 + 1 is 16777216: the 1 would be lost before the large terms cancel.
            const Tensor input = matrix(1, 3, {16777216.0F, 1.0F, -16777216.0F});
            const Tensor ones = matrix(1, 3, {1.0F, 1.0F, 1.0F});
            Assertions::assertTrue(elements(backend.linear(input, ones, vector({0.0F}))) == std::vector<float>{1.0F}, "the sum is 1");
            const Tensor column = matrix(3, 1, {16777216.0F, 1.0F, -16777216.0F});
            Assertions::assertNear(1.0 / 3.0, static_cast<double>(elements(backend.meanOfRows(column))[0]), 1e-7, "the mean is 1/3");
        })
        .Execute();
}};

/// A value in [-1, 1) that depends only on its arguments.
float patterned(std::size_t i, std::size_t salt) {
    const std::uint64_t mixed = (i * 0x9E3779B97F4A7C15ULL + salt * 0xBF58476D1CE4E5B9ULL) ^ ((i + salt) << 21);
    return static_cast<float>(static_cast<double>((mixed >> 11) % 2'000'001) / 1'000'000.0 - 1.0);
}

Tensor patternedTensor(std::vector<std::size_t> shape, std::size_t salt) {
    auto tensor = Tensor::create(std::move(shape));
    Assertions::require(tensor.has_value(), "the tensor must be creatable");
    const auto values = *tensor->floats();
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = patterned(i, salt);
    }
    return *tensor;
}

const speclab::Register avx2NeedsItsUnit{"The AVX2 backend exists only where the machine can run it", "compute,unit", [] {
    return speclab::Test("CMP-AVX-001")
        .Then("without an AVX2 unit with fused multiply-add it is refused with the reason", [] {
            const std::vector<VectorUnit> none;
            const std::vector<VectorUnit> narrow{{.name = "SSE2", .bits = 128}};
            const std::vector<VectorUnit> withoutFma{{.name = "SSE2", .bits = 128}, {.name = "AVX2", .bits = 256}};
            for (const std::vector<VectorUnit>* units : {&none, &narrow, &withoutFma}) {
                const auto backend = Avx2Backend::create(*units);
                Assertions::require(!backend.has_value() && backend.error().code == ErrorCode::Unsupported,
                                    "a processor without the unit must be refused");
            }
        })
        .Execute();
}};

const speclab::Register avx2AgreesWithReference{"The AVX2 linear layer agrees with the reference within its stated tolerance", "compute,integration", [] {
    return speclab::Test("CMP-AVX-002")
        .Then("for widths around every lane boundary, each output is within the tolerance times the sum of the magnitudes it adds up", [] {
            const auto created = Avx2Backend::create(probeProcessor().vectorUnits);
            if (!created) {
                return; // this machine cannot run it: CMP-AVX-001 covers the refusal
            }
            const Avx2Backend& fast = **created;
            const ReferenceBackend reference;
            Assertions::assertEqual("AVX2", fast.name());
            double largestRatio = 0.0;
            for (const std::size_t in : {1U, 7U, 8U, 9U, 31U, 32U, 33U, 64U, 100U, 257U}) {
                const std::size_t rows = 3;
                const std::size_t out = 5;
                const Tensor input = patternedTensor({rows, in}, 1);
                const Tensor weight = patternedTensor({out, in}, 2);
                const Tensor bias = patternedTensor({out}, 3);
                const auto expected = elements(reference.linear(input, weight, bias));
                const auto computed = elements(fast.linear(input, weight, bias));
                const auto x = *input.floats();
                const auto w = *weight.floats();
                const auto b = *bias.floats();
                for (std::size_t r = 0; r < rows; ++r) {
                    for (std::size_t o = 0; o < out; ++o) {
                        double magnitude = std::abs(static_cast<double>(b[o]));
                        for (std::size_t k = 0; k < in; ++k) {
                            magnitude += std::abs(static_cast<double>(x[r * in + k]) * static_cast<double>(w[o * in + k]));
                        }
                        const double difference = std::abs(static_cast<double>(computed[r * out + o]) - static_cast<double>(expected[r * out + o]));
                        Assertions::require(difference <= Avx2Backend::linearTolerance * magnitude,
                                            "width {}: output differs by {} for a magnitude of {}", in, difference, magnitude);
                        largestRatio = std::max(largestRatio, difference / magnitude);
                    }
                }
            }
            Assertions::require(largestRatio < Avx2Backend::linearTolerance, "the largest relative difference is {}", largestRatio);

            // What it does not accelerate is the reference, bit for bit, and it refuses the same operands.
            const Tensor values = patternedTensor({4, 6}, 4);
            Assertions::assertTrue(elements(fast.gelu(values)) == elements(reference.gelu(values)), "the same activation");
            Assertions::assertTrue(elements(fast.meanOfRows(values)) == elements(reference.meanOfRows(values)), "the same mean");
            requireError(fast.linear(values, patternedTensor({2, 5}, 5), patternedTensor({2}, 6)), ErrorCode::ShapeMismatch,
                         "a weight that does not fit the input");
        })
        .Execute();
}};

const speclab::Register bricks{"Bricks read their weights by name and check that they fit", "compute,unit", [] {
    return speclab::Test("CMP-BRICK-001")
        .Then("a two-layer perceptron computes linear, activation, linear; missing or ill-fitting layers are Format errors", [] {
            const std::string header = R"({"m.0.weight":{"dtype":"F32","shape":[2,1],"data_offsets":[0,8]},)"
                                       R"("m.0.bias":{"dtype":"F32","shape":[2],"data_offsets":[8,16]},)"
                                       R"("m.2.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[16,24]},)"
                                       R"("m.2.bias":{"dtype":"F32","shape":[1],"data_offsets":[24,28]},)"
                                       R"("bad.0.weight":{"dtype":"F32","shape":[2,1],"data_offsets":[0,8]},)"
                                       R"("bad.0.bias":{"dtype":"F32","shape":[1],"data_offsets":[24,28]}})";
            const std::array<float, 7> data{1.0F, -1.0F, 0.0F, 0.0F, 2.0F, 3.0F, 0.5F};
            const auto weights = parseSafetensors(safetensorsBytes(header, data));
            Assertions::require(weights.has_value(), "the weights must be read");
            const auto mlp = Mlp::load(*weights, "m");
            Assertions::require(mlp.has_value(), "the perceptron must load");
            Assertions::assertTrue(mlp->inputs() == 1 && mlp->outputs() == 1, "one input, one output");
            // x = 1: hidden (1, -1); gelu gives (0.8413447, -0.1586553); 2 * 0.8413447 - 3 * 0.1586553 + 0.5.
            const ReferenceBackend backend;
            const auto output = elements(mlp->apply(backend, matrix(1, 1, {1.0F})));
            Assertions::assertNear(2.0 * 0.8413447 - 3.0 * 0.1586553 + 0.5, static_cast<double>(output[0]), 1e-6, "the output for 1");

            const auto missing = Mlp::load(*weights, "absent");
            Assertions::require(!missing.has_value() && missing.error().code == ErrorCode::Format, "an absent layer is a Format error");
            const auto misfit = Linear::load(*weights, "bad.0");
            Assertions::require(!misfit.has_value() && misfit.error().code == ErrorCode::Format, "a bias that does not fit its weight is refused");
        })
        .Execute();
}};

} // namespace
