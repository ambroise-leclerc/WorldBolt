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
import worldbolt.compute.half;
import worldbolt.compute.host;
import worldbolt.compute.lanes;

#include "../TempFile.hpp"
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

Tensor shaped(std::vector<std::size_t> shape, const std::vector<float>& values) {
    auto tensor = Tensor::fromFloats(std::move(shape), values);
    Assertions::require(tensor.has_value(), "the tensor must be creatable");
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

const speclab::Register digestsPieceByPiece{"A SHA-256 digest computed piece by piece is that of the whole", "compute,unit", [] {
    return speclab::Test("CMP-SHA-002")
        .Then("bytes given in pieces of every size, the empty piece among them, have the digest of the same bytes given at once, which is the published one; and more can be added after a digest was asked", [] {
            // A published test vector of the standard: a million letters 'a'.
            const std::string million(1'000'000, 'a');
            const std::string published = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";
            Assertions::assertEqual(published, digestOf(million));
            const auto bytesOf = [](std::string_view text) { return std::span{reinterpret_cast<const std::uint8_t*>(text.data()), text.size()}; };
            for (const std::size_t piece : {std::size_t{1}, std::size_t{63}, std::size_t{64}, std::size_t{65}, std::size_t{1000}, std::size_t{65536}}) {
                Sha256 hashed;
                for (std::size_t at = 0; at < million.size(); at += piece) {
                    hashed.add(bytesOf(std::string_view{million}.substr(at, piece)));
                    hashed.add({});
                }
                Assertions::require(hashed.digest() == published, "in pieces of {} bytes the digest is that of the whole", piece);
            }
            // Pieces of sizes that change, around the size of a block.
            const std::string text = "The quick brown fox jumps over the lazy dog, and then over another, and another, until a block and more are filled with it.";
            Sha256 uneven;
            for (std::size_t at = 0, piece = 1; at < text.size(); at += piece, piece = piece * 3 % 71 + 1) {
                uneven.add(bytesOf(std::string_view{text}.substr(at, piece)));
            }
            Assertions::assertEqual(digestOf(text), uneven.digest());
            // Nothing added is the digest of nothing; a digest asked does not end the hashing.
            Sha256 growing;
            Assertions::assertEqual(std::string{"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}, growing.digest());
            growing.add(bytesOf("ab"));
            Assertions::assertEqual(digestOf("ab"), growing.digest());
            growing.add(bytesOf("c"));
            Assertions::assertEqual(std::string{"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}, growing.digest());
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

const speclab::Register writesWeights{"What the workshop writes as a weights file it reads back", "compute,unit", [] {
    return speclab::Test("CMP-ST-005")
        .Then("the tensors and the metadata are read back as they were written, the same content gives the same bytes, and the layout is the documented one", [] {
            std::map<std::string, Tensor, std::less<>> tensors;
            const std::array<float, 6> matrix{1.0F, -2.5F, 0.07F, 3e-12F, -0.0F, 1e30F};
            const std::array<float, 2> vector{0.5F, 0.25F};
            tensors.emplace("layer.weight", *Tensor::fromFloats({2, 3}, matrix));
            tensors.emplace("a \"quoted\" name", *Tensor::fromFloats({2}, vector));
            const std::map<std::string, std::string, std::less<>> metadata{
                {"format", "a test"}, {"told", "two lines\nand a \\ and a \"quote\" and a tab\t"}};
            const auto file = encodeSafetensors(tensors, metadata);
            Assertions::require(file.has_value(), "the file must be written");
            // Eight bytes of length, a header of JSON padded to a multiple of eight bytes, then the 32 bytes of the two tensors.
            std::uint64_t headerLength = 0;
            for (int byte = 7; byte >= 0; --byte) {
                headerLength = (headerLength << 8) | (*file)[static_cast<std::size_t>(byte)];
            }
            Assertions::assertTrue(headerLength % 8 == 0 && file->size() == 8 + headerLength + 32, "the header is padded, and the data follows it");
            Assertions::assertTrue((*file)[8] == '{', "the header starts as JSON does");

            const auto read = parseSafetensors(*file);
            Assertions::require(read.has_value(), "what was written must be read: {}", read ? "" : read.error().message);
            Assertions::assertTrue(read->metadata == metadata, "the metadata are read back, with what JSON has to escape");
            Assertions::assertEqual(2U, read->tensors.size());
            const Tensor* weight = read->find("layer.weight");
            const Tensor* named = read->find("a \"quoted\" name");
            Assertions::require(weight != nullptr && named != nullptr, "both tensors are found by their names");
            Assertions::assertTrue(std::ranges::equal(weight->shape(), std::vector<std::size_t>{2, 3}) && std::ranges::equal(named->shape(), std::vector<std::size_t>{2}), "their shapes are kept");
            for (std::size_t i = 0; i < matrix.size(); ++i) {
                Assertions::assertEqual(std::bit_cast<std::uint32_t>(matrix[i]), std::bit_cast<std::uint32_t>((*weight->floats())[i]));
            }
            Assertions::assertTrue(std::ranges::equal(*named->floats(), vector), "the values are read back bit for bit");

            const auto again = encodeSafetensors(tensors, metadata);
            Assertions::assertTrue(again.has_value() && *again == *file, "the same content gives the same bytes");
            std::map<std::string, Tensor, std::less<>> misnamed;
            misnamed.emplace("__metadata__", *Tensor::fromFloats({2}, vector));
            const auto refused = encodeSafetensors(misnamed, {});
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument, "a tensor named as the metadata are is refused");
        })
        .Execute();
}};

const speclab::Register refusesBadWeights{"A weights file that does not respect its layout is refused", "compute,robustness", [] {
    return speclab::Test("CMP-ST-002")
        .Then("lengths, offsets, sizes, names and values the reader cannot honour are Format errors, and an element type it does not read is Unsupported", [] {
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
            check(R"({"t":{"dtype":"I32","shape":[2],"data_offsets":[0,8]}})", ErrorCode::Unsupported, "32-bit integers");
            check(R"({"t":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}})", ErrorCode::Unsupported, "64-bit floats, which would lose digits");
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

/// The bytes of a safetensors file whose data is given byte by byte.
std::vector<std::uint8_t> rawSafetensors(std::string_view header, std::span<const std::uint8_t> data) {
    std::vector<std::uint8_t> bytes;
    for (std::size_t i = 0; i < 8; ++i) {
        bytes.push_back(static_cast<std::uint8_t>((static_cast<std::uint64_t>(header.size()) >> (8 * i)) & 0xFF));
    }
    bytes.insert(bytes.end(), header.begin(), header.end());
    bytes.insert(bytes.end(), data.begin(), data.end());
    return bytes;
}

const speclab::Register widensHalves{"Weights stored as 16-bit floats are read as the same values", "compute,unit", [] {
    return speclab::Test("CMP-ST-003")
        .Then("halves and truncated floats are widened exactly, and a tensor of another type refuses the file unless the reader is told to leave it out", [] {
            // IEEE halves, little endian: 1, -2.5, the largest (65504), the smallest normal (2^-14), the
            // smallest subnormal (2^-24), minus zero and infinity. Then two truncated 32-bit floats: 1 and -0.15625.
            const std::array<std::uint8_t, 14> halves{0x00, 0x3C, 0x00, 0xC1, 0xFF, 0x7B, 0x00, 0x04, 0x01, 0x00, 0x00, 0x80, 0x00, 0x7C};
            const std::array<std::uint8_t, 4> truncated{0x80, 0x3F, 0x20, 0xBE};
            const std::array<std::uint8_t, 8> integers{7, 0, 0, 0, 0, 0, 0, 0};
            std::vector<std::uint8_t> data{halves.begin(), halves.end()};
            data.insert(data.end(), truncated.begin(), truncated.end());
            const std::string floats = R"({"h":{"dtype":"F16","shape":[7],"data_offsets":[0,14]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[14,18]}})";
            const auto weights = parseSafetensors(rawSafetensors(floats, data));
            Assertions::require(weights.has_value(), "16-bit floats must be read: {}", weights ? "" : weights.error().message);
            const auto h = *weights->find("h")->floats();
            Assertions::assertTrue(weights->find("h")->elementType() == ElementType::Float32, "in the engine they are 32-bit floats");
            Assertions::assertEqual(1.0F, h[0]);
            Assertions::assertEqual(-2.5F, h[1]);
            Assertions::assertEqual(65504.0F, h[2]);
            Assertions::assertEqual(6.103515625e-05F, h[3]);
            Assertions::assertEqual(5.9604644775390625e-08F, h[4]);
            Assertions::assertTrue(h[5] == 0.0F && std::signbit(h[5]), "minus zero keeps its sign");
            Assertions::assertTrue(std::isinf(h[6]) && h[6] > 0.0F, "infinity stays infinity");
            const auto b = *weights->find("b")->floats();
            Assertions::assertEqual(1.0F, b[0]);
            Assertions::assertEqual(-0.15625F, b[1]);
            // Every half is a 32-bit float: widening the 65536 of them never gives another value than its definition.
            for (std::uint32_t bits = 0; bits < 65536; ++bits) {
                const std::uint32_t exponent = (bits >> 10) & 0x1F;
                const double magnitude = exponent == 0 ? std::ldexp(static_cast<double>(bits & 0x3FF), -24)
                                                       : std::ldexp(1.0 + static_cast<double>(bits & 0x3FF) / 1024.0, static_cast<int>(exponent) - 15);
                const float widened = widenHalf(static_cast<std::uint16_t>(bits));
                if (exponent == 0x1F) {
                    Assertions::require((bits & 0x3FF) == 0 ? std::isinf(widened) : std::isnan(widened), "half {:#06x} is not finite", bits);
                } else {
                    Assertions::require(static_cast<double>(widened) == ((bits >> 15) != 0 ? -magnitude : magnitude), "half {:#06x} widened to {}", bits, widened);
                }
            }

            // A file published by others often carries a tensor of integers beside its weights.
            data.insert(data.end(), integers.begin(), integers.end());
            const std::string mixed = R"({"h":{"dtype":"F16","shape":[7],"data_offsets":[0,14]},"ids":{"dtype":"I64","shape":[1],"data_offsets":[18,26]}})";
            const auto strict = parseSafetensors(rawSafetensors(mixed, data));
            Assertions::require(!strict.has_value() && strict.error().code == ErrorCode::Unsupported, "a tensor of integers refuses the file");
            const auto lenient = parseSafetensors(rawSafetensors(mixed, data), {.skipUnreadable = true});
            Assertions::require(lenient.has_value(), "unless the reader is told to leave it out");
            Assertions::assertTrue(lenient->tensors.size() == 1 && lenient->find("ids") == nullptr, "the tensor of integers is not read");
            Assertions::assertEqual("I64", lenient->skipped.at("ids"));
            Assertions::assertTrue(weights->skipped.empty(), "and a file read whole leaves nothing out");
            const std::string wrongSize = R"({"h":{"dtype":"F16","shape":[7],"data_offsets":[0,28]}})";
            std::vector<std::uint8_t> twice{data.begin(), data.end()};
            twice.resize(28);
            Assertions::assertTrue(parseSafetensors(rawSafetensors(wrongSize, twice)).error().code == ErrorCode::Format,
                                   "seven halves are 14 bytes, not 28");
        })
        .Execute();
}};

const speclab::Register describesWithoutReading{"A weights file is described from its header alone", "compute,integration", [] {
    return speclab::Test("CMP-ST-004")
        .Then("every tensor is listed with its type, its shape and its size, readable or not, and a header that does not fit the file is refused", [] {
            const std::string header = R"({"__metadata__":{"format":"pt"},"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},)"
                                       R"("ids":{"dtype":"I64","shape":[2],"data_offsets":[12,28]},"b":{"dtype":"F32","shape":[3],"data_offsets":[28,40]},)"
                                       R"("odd":{"dtype":"C64","shape":[1],"data_offsets":[40,48]}})";
            const std::vector<std::uint8_t> data(48, 0);
            const auto describe = [](std::span<const std::uint8_t> bytes) {
                const worldbolt::test::TempFile file{"described.safetensors"};
                {
                    std::ofstream out{file.path(), std::ios::binary};
                    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
                }
                auto lane = MappedLane::open(file.path());
                Assertions::require(lane.has_value(), "the file must be mappable");
                return describeSafetensors(**lane);
            };
            const auto bytes = rawSafetensors(header, data);
            const auto description = describe(bytes);
            Assertions::require(description.has_value(), "the file must be describable: {}", description ? "" : description.error().message);
            Assertions::assertEqual(bytes.size(), description->fileBytes);
            Assertions::assertEqual(header.size(), description->headerBytes);
            Assertions::assertEqual("pt", description->metadata.at("format"));
            Assertions::require(description->tensors.size() == 4, "four tensors, by name");
            const TensorDescription& b = description->tensors[0];
            const TensorDescription& ids = description->tensors[1];
            const TensorDescription& odd = description->tensors[2];
            const TensorDescription& w = description->tensors[3];
            Assertions::assertTrue(b.name == "b" && b.elementType == "F32" && b.elements == 3 && b.bytes == 12 && b.readable, "three floats, readable");
            Assertions::assertTrue(ids.name == "ids" && ids.elementType == "I64" && ids.elements == 2 && ids.bytes == 16 && !ids.readable,
                                   "two integers, listed and not readable");
            Assertions::assertTrue(odd.elementType == "C64" && odd.bytes == 8 && !odd.readable, "a type the reader does not know is listed too");
            Assertions::assertTrue(w.name == "w" && w.shape == std::vector<std::uint64_t>{2, 3} && w.elements == 6 && w.bytes == 12 && w.readable,
                                   "six truncated floats, readable");

            const auto refused = [&](std::string_view broken, std::size_t dataBytes, std::string_view what) {
                const auto result = describe(rawSafetensors(broken, std::vector<std::uint8_t>(dataBytes, 0)));
                Assertions::require(!result.has_value() && result.error().code == ErrorCode::Format, "{} must be refused", what);
            };
            refused(R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,16]}})", 8, "an end beyond the data");
            refused(R"({"w":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})", 8, "a shape of 12 bytes for 8 bytes of data");
            refused(R"({"w":{"dtype":"F32","shape":[2]}})", 8, "no offsets");
            refused(R"([1,2])", 8, "a header that is not an object");
            auto lying = rawSafetensors(R"({})", data);
            lying[3] = 0x7F;
            Assertions::assertTrue(describe(lying).error().code == ErrorCode::Format, "a header longer than the file");
            const std::array<std::uint8_t, 4> tooShort{1, 2, 3, 4};
            Assertions::assertTrue(describe(tooShort).error().code == ErrorCode::Format, "four bytes are not a file");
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

const speclab::Register normalisesRows{"Rows are normalised, scaled and moved as the definition says", "compute,unit", [] {
    return speclab::Test("CMP-OP-005")
        .Then("on rows done by hand the result is the one the definition gives, what is added to the variance counts, and what does not fit is refused", [] {
            const ReferenceBackend backend;
            // 1, 2, 3, 4: mean 2.5, variance 1.25. Divided by its root: -1.3416408, -0.4472136, 0.4472136, 1.3416408.
            // A row of one value has no variance: with 0.25 added to it, what is left of the row is 0, and the bias.
            const Tensor rows = matrix(2, 4, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 5.0F, 5.0F, 5.0F});
            const std::vector<float> plain = elements(backend.normaliseRows(rows, vector({1.0F, 1.0F, 1.0F, 1.0F}), vector({0.0F, 0.0F, 0.0F, 0.0F}), 0.0F));
            const std::array<double, 4> byHand{-1.3416407864998738, -0.4472135954999579, 0.4472135954999579, 1.3416407864998738};
            for (std::size_t i = 0; i < 4; ++i) {
                Assertions::assertNear(byHand[i], static_cast<double>(plain[i]), 1e-7, "the first row is normalised");
                Assertions::assertTrue(std::isnan(plain[4 + i]), "a row with no variance and nothing added to it is not a number: nothing hides it");
            }
            // Scaled by 1, 2, 1, 2 and moved by 0, 1, 0, -1; 0.31 added to the variance: the root of 1.56 is 1.2489996.
            const std::vector<float> scaled = elements(backend.normaliseRows(rows, vector({1.0F, 2.0F, 1.0F, 2.0F}), vector({0.0F, 1.0F, 0.0F, -1.0F}), 0.31F));
            const double root = std::sqrt(1.25 + static_cast<double>(0.31F));
            const std::array<double, 4> scaledByHand{-1.5 / root, 2.0 * -0.5 / root + 1.0, 0.5 / root, 2.0 * 1.5 / root - 1.0};
            for (std::size_t i = 0; i < 4; ++i) {
                Assertions::assertNear(scaledByHand[i], static_cast<double>(scaled[i]), 1e-7, "the first row, scaled and moved");
            }
            Assertions::assertTrue(std::vector<float>(scaled.begin() + 4, scaled.end()) == std::vector<float>{0.0F, 1.0F, 0.0F, -1.0F},
                                   "a row of one value, with something added to its variance, is its bias");
            Assertions::assertNear(-1.2009612, static_cast<double>(scaled[0]), 1e-6, "which is the figure done by hand");
            // A row is normalised alone: another row beside it changes nothing of it.
            const std::vector<float> alone = elements(backend.normaliseRows(matrix(1, 4, {1.0F, 2.0F, 3.0F, 4.0F}), vector({1.0F, 2.0F, 1.0F, 2.0F}),
                                                                           vector({0.0F, 1.0F, 0.0F, -1.0F}), 0.31F));
            Assertions::assertTrue(std::ranges::equal(alone, std::span{scaled}.first(4)), "each row is normalised alone");

            requireError(backend.normaliseRows(rows, vector({1.0F, 1.0F, 1.0F}), vector({0.0F, 0.0F, 0.0F, 0.0F}), 0.0F), ErrorCode::ShapeMismatch, "a weight of another size");
            requireError(backend.normaliseRows(rows, vector({1.0F, 1.0F, 1.0F, 1.0F}), vector({0.0F}), 0.0F), ErrorCode::ShapeMismatch, "a bias of another size");
            requireError(backend.normaliseRows(vector({1.0F, 2.0F}), vector({1.0F, 1.0F}), vector({0.0F, 0.0F}), 0.0F), ErrorCode::ShapeMismatch, "an operand that is not a matrix");
            requireError(backend.normaliseRows(rows, vector({1.0F, 1.0F, 1.0F, 1.0F}), vector({0.0F, 0.0F, 0.0F, 0.0F}), -1.0F), ErrorCode::InvalidArgument,
                         "something negative added to the variance");
        })
        .Execute();
}};

const speclab::Register attends{"Attention with several heads gives what the definition says", "compute,unit", [] {
    return speclab::Test("CMP-OP-006")
        .Then("on queries, keys and values done by hand each head weighs the values by the softmax of its own products, divided by the root of its columns; what does not fit is refused", [] {
            const ReferenceBackend backend;
            const auto ln3 = static_cast<float>(std::numbers::ln2 * std::log2(3.0));
            const auto ln2 = static_cast<float>(std::numbers::ln2);
            // Two heads of one column each. Head 0: a query of 2 against keys 0 and ln(3)/2 gives products 0 and ln 3, weights
            // 1/4 and 3/4, so 4 and 8 give 7; a query of 0 weighs both the same: 6. Head 1: a query of 0 gives the mean of 10
            // and 20, 15; a query of 1 against keys 0 and ln 2 gives weights 1/3 and 2/3: 50/3.
            const Tensor queries = matrix(2, 2, {2.0F, 0.0F, 0.0F, 1.0F});
            const Tensor keys = matrix(2, 2, {0.0F, 0.0F, ln3 / 2.0F, ln2});
            const Tensor values = matrix(2, 2, {4.0F, 10.0F, 8.0F, 20.0F});
            const std::vector<float> twoHeads = elements(backend.attention(queries, keys, values, 2));
            const std::array<double, 4> byHand{7.0, 15.0, 6.0, 50.0 / 3.0};
            for (std::size_t i = 0; i < 4; ++i) {
                Assertions::assertNear(byHand[i], static_cast<double>(twoHeads[i]), 1e-5, "each head weighs its own values by its own products");
            }
            // One head of the same two columns: the products are of whole rows, and divided by the root of 2.
            const std::vector<float> oneHead = elements(backend.attention(queries, keys, values, 1));
            const double first = std::exp(static_cast<double>(ln3) / std::numbers::sqrt2); // the weight of the second key for the first query, before sharing
            const double second = std::exp(static_cast<double>(ln2) / std::numbers::sqrt2);
            Assertions::assertNear((4.0 + first * 8.0) / (1.0 + first), static_cast<double>(oneHead[0]), 1e-5, "one head: the product of the whole row, over the root of its columns");
            Assertions::assertNear((10.0 + first * 20.0) / (1.0 + first), static_cast<double>(oneHead[1]), 1e-5, "and the same weights for every column of the head");
            Assertions::assertNear((4.0 + second * 8.0) / (1.0 + second), static_cast<double>(oneHead[2]), 1e-5, "the second query has its own weights");
            // The root of the columns of a head: four columns, a product of 2 ln 3, halved: weights 1/4 and 3/4 again.
            const std::vector<float> wide = elements(backend.attention(matrix(1, 4, {2.0F, 0.0F, 0.0F, 0.0F}), matrix(2, 4, {0.0F, 0.0F, 0.0F, 0.0F, ln3, 0.0F, 0.0F, 0.0F}),
                                                                       matrix(2, 4, {4.0F, 0.0F, 1.0F, -4.0F, 8.0F, 4.0F, 1.0F, 4.0F}), 1));
            for (const auto& [expected, at] : {std::pair{7.0, 0U}, std::pair{3.0, 1U}, std::pair{1.0, 2U}, std::pair{2.0, 3U}}) {
                Assertions::assertNear(expected, static_cast<double>(wide[at]), 1e-5, "a head of four columns divides its products by 2");
            }
            // As many queries as wanted against the same keys; and products too large for an exponential still give weights.
            const std::vector<float> sharp = elements(backend.attention(matrix(3, 1, {1000.0F, -1000.0F, 0.0F}), matrix(2, 1, {1.0F, 0.0F}), matrix(2, 1, {4.0F, 8.0F}), 1));
            Assertions::assertTrue(sharp == std::vector<float>{4.0F, 8.0F, 6.0F}, "a product of 1000 takes all the weight, and overflows nothing");

            requireError(backend.attention(queries, keys, values, 0), ErrorCode::InvalidArgument, "no head");
            requireError(backend.attention(matrix(1, 3, {1.0F, 2.0F, 3.0F}), matrix(1, 3, {1.0F, 2.0F, 3.0F}), matrix(1, 3, {1.0F, 2.0F, 3.0F}), 2), ErrorCode::InvalidArgument,
                         "columns that cannot be shared out to the heads");
            requireError(backend.attention(queries, matrix(2, 1, {0.0F, 1.0F}), values, 1), ErrorCode::ShapeMismatch, "keys of another width");
            requireError(backend.attention(queries, keys, matrix(3, 2, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}), 2), ErrorCode::ShapeMismatch, "values that are not as many as the keys");
            requireError(backend.attention(vector({1.0F, 2.0F}), keys, values, 2), ErrorCode::ShapeMismatch, "queries that are not a matrix");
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

const speclab::Register turnsPairs{"The pairs of a row are turned as the definition says", "compute,unit", [] {
    return speclab::Test("CMP-OP-007")
        .Then("on pairs done by hand each column takes its own cosine and sine, the same for each group of columns; the backends of the processor give the reference's; what does not fit is refused", [] {
            const ReferenceBackend backend;
            // The pair 3, 4 by a quarter of a turn is -4, 3; by two angles, cosines 0.5 and 2 and sines 0.25 and 1, it is 3 x 0.5 - 4 x 0.25 and 4 x 2 + 3 x 1.
            const Tensor rows = matrix(2, 4, {3.0F, 4.0F, 1.0F, 2.0F, 3.0F, 4.0F, 1.0F, 2.0F});
            const Tensor cosines = matrix(2, 2, {0.0F, 0.0F, 0.5F, 2.0F});
            const Tensor sines = matrix(2, 2, {1.0F, 1.0F, 0.25F, 1.0F});
            Assertions::assertTrue(elements(backend.turnPairs(rows, cosines, sines)) == std::vector<float>{-4.0F, 3.0F, -2.0F, 1.0F, 0.5F, 11.0F, 0.0F, 5.0F},
                                   "each row by its own cosines and sines, each group of two columns by the same");
            const Tensor many = patternedTensor({5, 24}, 91);
            const Tensor c = patternedTensor({5, 8}, 92);
            const Tensor s = patternedTensor({5, 8}, 93);
            const auto expected = elements(backend.turnPairs(many, c, s));
            if (const auto fast = Avx2Backend::create(probeProcessor().vectorUnits); fast) {
                Assertions::assertTrue(elements((*fast)->turnPairs(many, c, s)) == expected, "AVX2 gives the reference's, bit for bit");
            }
            const HalfBackend half;
            const auto kept = elements(half.turnPairs(many, c, s));
            Assertions::assertTrue(std::ranges::equal(kept, expected, [](float narrow, float wide) { return narrow == keptInHalf(wide); }), "at half precision it is rounded");

            requireError(backend.turnPairs(rows, matrix(2, 3, {1, 1, 1, 1, 1, 1}), matrix(2, 3, {1, 1, 1, 1, 1, 1})), ErrorCode::ShapeMismatch, "an odd number of cosines");
            requireError(backend.turnPairs(many, patternedTensor({5, 10}, 1), patternedTensor({5, 10}, 1)), ErrorCode::ShapeMismatch, "columns that are no whole number of groups");
            requireError(backend.turnPairs(rows, matrix(1, 2, {1.0F, 1.0F}), matrix(1, 2, {0.0F, 0.0F})), ErrorCode::ShapeMismatch, "cosines for one row of two");
            requireError(backend.turnPairs(rows, cosines, matrix(2, 4, {0, 0, 0, 0, 0, 0, 0, 0})), ErrorCode::ShapeMismatch, "sines that are not as many as the cosines");
            requireError(backend.turnPairs(vector({1.0F, 2.0F}), cosines, sines), ErrorCode::ShapeMismatch, "an operand that is not a matrix");
        })
        .Execute();
}};

const speclab::Register tellsPlaces{"Where a token is in a video turns the columns of a head", "compute,unit", [] {
    return speclab::Test("CMP-BRICK-002")
        .Then("the time, the row and the column of a token each turn their part of a head, the columns of a pair by two angles; the first token and the columns left over are not turned; a product of two turned tokens is told their places", [] {
            // A head of 64 columns: 20 for each of the three, 4 that are left.
            const std::vector<TokenPlace> places{{0, 0, 0}, {3, 0, 0}, {0, 5, 0}, {0, 0, 7}, {2, 3, 4}};
            const auto turns = PlaceTurns::of(places, 64);
            Assertions::require(turns.has_value(), "the turns must be computable");
            const auto c = *turns->cosines.floats();
            const auto s = *turns->sines.floats();
            for (std::size_t token = 0; token < places.size(); ++token) {
                const std::array<double, 3> at{static_cast<double>(places[token].time), static_cast<double>(places[token].row), static_cast<double>(places[token].column)};
                for (std::size_t j = 0; j < 64; ++j) {
                    // By hand: column 23 is the fourth of the part of the rows, slowed by 10000 to the power of 3/10; column 33, ten further, is slowed the same.
                    const double angle = j < 60 ? at[j / 20] * std::pow(10000.0, -static_cast<double>(j % 10) / 10.0) : 0.0;
                    Assertions::assertNear(std::cos(angle), static_cast<double>(c[token * 64 + j]), 1e-7, "the cosine of a column");
                    Assertions::assertNear(std::sin(angle), static_cast<double>(s[token * 64 + j]), 1e-7, "its sine");
                }
            }
            Assertions::assertNear(std::sin(5.0 / std::pow(10000.0, 0.3)), static_cast<double>(s[2 * 64 + 23]), 1e-7, "the figure done by hand");
            Assertions::assertTrue(s[2 * 64 + 22] != s[2 * 64 + 23], "the two columns of a pair have two angles");
            // A head of 32 columns: 10 for each, 2 left.
            const auto narrow = PlaceTurns::of(places, 32);
            Assertions::require(narrow.has_value(), "the turns of a narrower head must be computable");
            Assertions::assertNear(std::sin(4.0), static_cast<double>((*narrow->sines.floats())[4 * 32 + 20]), 1e-7, "the third part begins at column 20");
            Assertions::assertTrue((*narrow->cosines.floats())[4 * 32 + 30] == 1.0F && (*narrow->sines.floats())[4 * 32 + 31] == 0.0F, "the last two are not turned");
            Assertions::assertTrue(!PlaceTurns::of(places, 4).has_value() && !PlaceTurns::of(places, 33).has_value() && !PlaceTurns::of({}, 64).has_value(), "too few columns, an odd number of them, no token");
        })
        .Execute();
}};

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

const speclab::Register attendsWithBias{"An attention adds to its products what its bias says of two places", "compute,unit", [] {
    return speclab::Test("CMP-OP-008")
        .Then("done by hand, the number of a head, a query and a key is added to their product once it is divided, before the softmax; a bias of zeros changes no bit; the bias of places apart is the number of its table for every pair of tokens; what does not fit is refused", [] {
            const ReferenceBackend backend;
            const auto ln3 = static_cast<float>(std::log(3.0));
            const auto ln2 = static_cast<float>(std::numbers::ln2);
            // One head of four columns: a product of 2 ln 2 is halved to ln 2, and ln 3 is added to the other key: weights 2/5 and 3/5.
            const std::vector<float> one = elements(backend.biasedAttention(matrix(1, 4, {2.0F, 0.0F, 0.0F, 0.0F}), matrix(2, 4, {ln2, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F}),
                                                                           matrix(2, 4, {5.0F, 0.0F, 1.0F, -5.0F, 10.0F, 5.0F, 1.0F, 5.0F}), shaped({1, 1, 2}, {0.0F, ln3})));
            for (const auto& [expected, at] : {std::pair{8.0, 0U}, std::pair{3.0, 1U}, std::pair{1.0, 2U}, std::pair{1.0, 3U}}) {
                Assertions::assertNear(expected, static_cast<double>(one[at]), 1e-5, "the bias is added after the division, and before the softmax");
            }
            // Two heads, two queries, two keys that say nothing: the weights are those of the bias alone, each at its place.
            const Tensor nothing = matrix(2, 2, {0.0F, 0.0F, 0.0F, 0.0F});
            const std::vector<float> placed = elements(backend.biasedAttention(nothing, nothing, matrix(2, 2, {4.0F, 12.0F, 8.0F, 24.0F}), shaped({2, 2, 2}, {0.0F, ln3, ln3, 0.0F, 0.0F, 0.0F, 0.0F, ln2})));
            for (const auto& [expected, at] : {std::pair{7.0, 0U}, std::pair{18.0, 1U}, std::pair{5.0, 2U}, std::pair{20.0, 3U}}) {
                Assertions::assertNear(expected, static_cast<double>(placed[at]), 1e-5, "a number for each head, then each query, then each key");
            }
            const Tensor queries = patternedTensor({5, 12}, 41);
            const Tensor keys = patternedTensor({7, 12}, 42);
            const Tensor values = patternedTensor({7, 12}, 43);
            Assertions::assertTrue(elements(backend.biasedAttention(queries, keys, values, shaped({3, 5, 7}, std::vector<float>(105, 0.0F)))) == elements(backend.attention(queries, keys, values, 3)), "zeros change nothing");
            requireError(backend.biasedAttention(queries, keys, values, shaped({3, 7, 5}, std::vector<float>(105, 0.0F))), ErrorCode::ShapeMismatch, "a bias turned the other way");
            requireError(backend.biasedAttention(queries, keys, values, shaped({5, 7}, std::vector<float>(35, 0.0F))), ErrorCode::ShapeMismatch, "a bias of no head");
            requireError(backend.biasedAttention(queries, keys, values, shaped({5, 5, 7}, std::vector<float>(175, 0.0F))), ErrorCode::InvalidArgument, "heads that do not divide the columns");

            // The places of 3 x 2 patches: each row of the table holds its own number, in two heads.
            const std::size_t across = 3;
            const std::size_t down = 2;
            std::vector<float> table;
            for (std::size_t row = 0; row < 3 * 5 + 3; ++row) {
                table.push_back(static_cast<float>(row));
                table.push_back(static_cast<float>(100 + row));
            }
            const auto apart = PlacesApart::bias(shaped({18, 2}, table), across, down);
            Assertions::require(apart.has_value() && std::ranges::equal(apart->shape(), std::vector<std::size_t>{2, 7, 7}), "a number for each head and each pair of tokens");
            const auto numbers = *apart->floats();
            for (std::size_t head = 0; head < 2; ++head) {
                for (int asking = -1; asking < 6; ++asking) {
                    for (int asked = -1; asked < 6; ++asked) {
                        // Written as the paper has it: the row and the column of the one less those of the other, brought from 0 up.
                        const int below = asking / 3 - asked / 3;
                        const int right = asking % 3 - asked % 3;
                        const int row = asking < 0 && asked < 0 ? 17 : asking < 0 ? 15 : asked < 0 ? 16 : (below + 1) * 5 + right + 2;
                        Assertions::require(numbers[(head * 7 + static_cast<std::size_t>(asking + 1)) * 7 + static_cast<std::size_t>(asked + 1)] == static_cast<float>(100 * static_cast<int>(head) + row),
                                            "head {}, token {} looking at token {} takes the row {}", head, asking + 1, asked + 1, row);
                    }
                }
            }
            Assertions::assertTrue(!PlacesApart::bias(shaped({18, 2}, table), 2, 2).has_value() && !PlacesApart::bias(shaped({18, 2}, table), 0, 2).has_value(), "a table of other places is refused");
        })
        .Execute();
}};

const speclab::Register avx2Attends{"The AVX2 backend computes attention within its stated tolerance, and normalises rows as the reference does", "compute,unit", [] {
    return speclab::Test("CMP-AVX-003")
        .Then("for heads whose columns are around every lane boundary, each output of an attention is within the tolerance times the largest value it weighs; rows are normalised bit for bit as the reference normalises them; what the reference refuses is refused", [] {
            const auto created = Avx2Backend::create(probeProcessor().vectorUnits);
            if (!created) {
                return; // this machine cannot run it: CMP-AVX-001 covers the refusal
            }
            const Avx2Backend& fast = **created;
            const ReferenceBackend reference;
            double largestRatio = 0.0;
            for (const std::size_t width : {1U, 7U, 8U, 9U, 31U, 32U, 33U, 64U}) {
                for (const std::size_t heads : {1U, 2U, 6U}) {
                    for (const auto& [asking, asked] : {std::pair{1U, 1U}, std::pair{3U, 5U}, std::pair{9U, 70U}}) {
                        const std::size_t n = width * heads;
                        const Tensor queries = patternedTensor({asking, n}, 11);
                        const Tensor keys = patternedTensor({asked, n}, 12);
                        const Tensor values = patternedTensor({asked, n}, 13);
                        const auto expected = elements(reference.attention(queries, keys, values, heads));
                        const auto computed = elements(fast.attention(queries, keys, values, heads));
                        Assertions::require(computed.size() == expected.size(), "an attention gives {} outputs", expected.size());
                        const auto v = *values.floats();
                        for (std::size_t c = 0; c < n; ++c) {
                            double magnitude = 0.0;
                            for (std::size_t s = 0; s < asked; ++s) {
                                magnitude = std::max(magnitude, std::abs(static_cast<double>(v[s * n + c])));
                            }
                            for (std::size_t t = 0; t < asking; ++t) {
                                const double difference = std::abs(static_cast<double>(computed[t * n + c]) - static_cast<double>(expected[t * n + c]));
                                Assertions::require(difference <= Avx2Backend::attentionTolerance * magnitude,
                                                    "{} heads of {} columns, {} queries and {} keys: an output differs by {} for values up to {}", heads, width,
                                                    asking, asked, difference, magnitude);
                                largestRatio = std::max(largestRatio, magnitude > 0.0 ? difference / magnitude : 0.0);
                            }
                        }
                        // With a bias, within the same tolerance.
                        const Tensor bias = patternedTensor({heads, asking, asked}, 14);
                        const auto moved = elements(reference.biasedAttention(queries, keys, values, bias));
                        const auto movedFast = elements(fast.biasedAttention(queries, keys, values, bias));
                        Assertions::require(movedFast.size() == moved.size(), "as many outputs with a bias");
                        for (std::size_t i = 0; i < moved.size(); ++i) {
                            double magnitude = 0.0;
                            for (std::size_t s = 0; s < asked; ++s) {
                                magnitude = std::max(magnitude, std::abs(static_cast<double>(v[s * n + i % n])));
                            }
                            Assertions::require(std::abs(static_cast<double>(movedFast[i]) - static_cast<double>(moved[i])) <= Avx2Backend::attentionTolerance * magnitude,
                                                "{} heads of {} columns with a bias: an output differs by more than the tolerance", heads, width);
                        }
                    }
                }
            }
            std::println("attention on AVX2: the largest difference from the reference is {:.2e} of the largest value weighed (tolerance {:.0e})", largestRatio,
                         Avx2Backend::attentionTolerance);
            // The products too large for an exponential, as the reference takes them.
            Assertions::assertTrue(elements(fast.attention(matrix(3, 1, {1000.0F, -1000.0F, 0.0F}), matrix(2, 1, {1.0F, 0.0F}), matrix(2, 1, {4.0F, 8.0F}), 1)) ==
                                       std::vector<float>{4.0F, 8.0F, 6.0F},
                                   "a product of 1000 takes all the weight, and overflows nothing");
            // Products too large for a 32-bit float: 1e40 and 2e40 are no numbers the kernel can compare. They are computed
            // again in 64-bit floats, and the larger takes the weight, as with the reference.
            const Tensor hugeQueries = matrix(2, 1, {1e20F, 1.0F});
            const Tensor hugeKeys = matrix(3, 1, {1e20F, 2e20F, 0.0F});
            const Tensor someValues = matrix(3, 1, {1.0F, 2.0F, 3.0F});
            const auto huge = elements(fast.attention(hugeQueries, hugeKeys, someValues, 1));
            Assertions::assertTrue(huge == elements(reference.attention(hugeQueries, hugeKeys, someValues, 1)) && huge[0] == 2.0F,
                                   "products beyond a 32-bit float give the reference's weights, not something that is not a number");
            const Tensor rows = patternedTensor({7, 33}, 21);
            const Tensor weight = patternedTensor({33}, 22);
            const Tensor bias = patternedTensor({33}, 23);
            Assertions::assertTrue(elements(fast.normaliseRows(rows, weight, bias, 1e-6F)) == elements(reference.normaliseRows(rows, weight, bias, 1e-6F)),
                                   "rows are normalised as the reference normalises them, bit for bit");
            requireError(fast.attention(rows, rows, rows, 2), ErrorCode::InvalidArgument, "33 columns for 2 heads");
            requireError(fast.biasedAttention(rows, rows, rows, patternedTensor({2, 7, 7}, 1)), ErrorCode::InvalidArgument, "and with a bias of 2 heads");
            requireError(fast.biasedAttention(rows, rows, rows, patternedTensor({1, 7, 6}, 1)), ErrorCode::ShapeMismatch, "a bias for other keys");
            const Tensor hugeBias = shaped({1, 2, 3}, {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F});
            Assertions::assertTrue(elements(fast.biasedAttention(hugeQueries, hugeKeys, someValues, hugeBias)) == huge, "products beyond a 32-bit float with a bias too");
            requireError(fast.attention(rows, patternedTensor({7, 32}, 1), rows, 1), ErrorCode::ShapeMismatch, "keys of another width");
            requireError(fast.normaliseRows(rows, bias, patternedTensor({3}, 1), 0.0F), ErrorCode::ShapeMismatch, "a bias of another size");
        })
        .Execute();
}};

const speclab::Register roundsToHalf{"A 32-bit float is brought to the nearest 16-bit float, ties to the even one", "compute,unit", [] {
    return speclab::Test("CMP-HALF-001")
        .Then("values done by hand give the bits of their half, at both ends of its range and half way between two; every half comes back as itself; and what is kept is never farther than a neighbour", [] {
            Assertions::assertEqual(0x3C00U, narrowToHalf(1.0F));
            Assertions::assertEqual(0xC000U, narrowToHalf(-2.0F));
            Assertions::assertEqual(0x0000U, narrowToHalf(0.0F));
            Assertions::assertEqual(0x8000U, narrowToHalf(-0.0F));
            Assertions::assertEqual(0x3555U, narrowToHalf(1.0F / 3.0F)); // 0.333251953125, the half nearest to a third
            // The largest half is 65504. Half way to what would follow it, 65520, is a tie whose even side is infinity.
            Assertions::assertEqual(0x7BFFU, narrowToHalf(65504.0F));
            Assertions::assertEqual(0x7BFFU, narrowToHalf(65519.0F));
            Assertions::assertEqual(0x7C00U, narrowToHalf(65520.0F));
            Assertions::assertEqual(0xFC00U, narrowToHalf(-1e9F));
            Assertions::assertEqual(0x7C00U, narrowToHalf(std::numeric_limits<float>::infinity()));
            Assertions::assertTrue(std::isnan(widenFromHalf(narrowToHalf(std::numeric_limits<float>::quiet_NaN()))), "what is not a number stays so");
            // Half way between two halves: 1 and its neighbour 1 + 2^-10. The tie goes to the even one, 1; the next tie, to the even one above.
            Assertions::assertEqual(0x3C00U, narrowToHalf(1.0F + 0x1.0p-11F));
            Assertions::assertEqual(0x3C01U, narrowToHalf(1.0F + 0x1.0p-11F + 0x1.0p-20F));
            Assertions::assertEqual(0x3C02U, narrowToHalf(1.0F + 3.0F * 0x1.0p-11F));
            // The smallest half is 2^-24, a subnormal; 2^-14 is the smallest normal one. Half of the smallest is a tie that goes to zero.
            Assertions::assertEqual(0x0400U, narrowToHalf(0x1.0p-14F));
            Assertions::assertEqual(0x03FFU, narrowToHalf(0x1.0p-14F - 0x1.0p-24F));
            Assertions::assertEqual(0x0001U, narrowToHalf(0x1.0p-24F));
            Assertions::assertEqual(0x0000U, narrowToHalf(0x1.0p-25F));
            Assertions::assertEqual(0x0001U, narrowToHalf(0x1.0p-25F + 0x1.0p-40F));
            Assertions::assertEqual(0x0002U, narrowToHalf(3.0F * 0x1.0p-25F)); // a tie between 1 and 2 of the smallest: the even one
            Assertions::assertEqual(0x8000U, narrowToHalf(-0x1.0p-30F));
            Assertions::assertEqual(0x0000U, narrowToHalf(std::numeric_limits<float>::denorm_min()));
            // A subnormal that rounds up to the smallest normal half.
            Assertions::assertEqual(0x0400U, narrowToHalf(0x1.0p-14F - 0x1.0p-26F));

            // Every half is a 32-bit float exactly, and comes back as itself; widening is that of the reader of weights.
            for (std::uint32_t bits = 0; bits < 0x10000U; ++bits) {
                const auto half = static_cast<std::uint16_t>(bits);
                const float wide = widenFromHalf(half);
                Assertions::require(std::bit_cast<std::uint32_t>(wide) == std::bit_cast<std::uint32_t>(widenHalf(half)), "half {:#06x} is widened as the reader of weights widens it", bits);
                if (!std::isnan(wide)) {
                    Assertions::require(narrowToHalf(wide) == half, "half {:#06x} comes back as itself", bits);
                }
            }
            // What is kept is the nearest: no neighbour of it is nearer to the value.
            for (std::size_t i = 0; i < 20000; ++i) {
                const float value = patterned(i, 71) * (i % 3 == 0 ? 60000.0F : i % 3 == 1 ? 1.0F : 1e-4F);
                const std::uint16_t half = narrowToHalf(value);
                const double kept = static_cast<double>(widenFromHalf(half));
                const double apart = std::abs(kept - static_cast<double>(value));
                Assertions::require(static_cast<double>(keptInHalf(value)) == kept, "what is kept is the half, widened");
                for (const std::uint16_t neighbour : {static_cast<std::uint16_t>(half + 1), static_cast<std::uint16_t>(half - 1)}) {
                    if ((half & 0x7FFFU) == 0 || (neighbour & 0x7C00U) == 0x7C00U) {
                        continue; // around zero the neighbours are of the other sign; beyond the largest there is none
                    }
                    Assertions::require(apart <= std::abs(static_cast<double>(widenFromHalf(neighbour)) - static_cast<double>(value)),
                                        "{} is kept as {}, and a neighbour is nearer", value, kept);
                }
            }
        })
        .Execute();
}};

const speclab::Register keepsTensorsInHalf{"The half-precision backend gives the reference's results, each rounded to a 16-bit float", "compute,unit", [] {
    return speclab::Test("CMP-HALF-002")
        .Then("what it is given and what each operation gives is the reference's, rounded; it says its precision; what the reference refuses it refuses; and no tensor is stored in 16-bit floats", [] {
            const HalfBackend half;
            const ReferenceBackend reference;
            Assertions::assertTrue(half.name() == "half-precision" && half.precision() == ElementType::Float16 && half.domain() == hostDomain, "it names itself and its precision");
            Assertions::assertTrue(toString(ElementType::Float16) == "float16" && elementSize(ElementType::Float16) == 2, "16-bit floats have a name and a size");
            const auto unstored = Tensor::create({2, 2}, ElementType::Float16);
            Assertions::require(!unstored.has_value() && unstored.error().code == ErrorCode::Unsupported, "no tensor is stored in 16-bit floats");

            const auto rounded = [](const Result<Tensor>& tensor) {
                std::vector<float> values = elements(tensor);
                std::ranges::transform(values, values.begin(), keptInHalf);
                return values;
            };
            const Tensor input = patternedTensor({5, 12}, 81);
            const Tensor weight = patternedTensor({7, 12}, 82);
            const Tensor bias = patternedTensor({7}, 83);
            // Placed, a tensor is rounded: weights and frames are held at the precision of the backend.
            const auto placed = half.place(input);
            Assertions::assertTrue(elements(placed) == rounded(Result<Tensor>{input}) && elements(placed) != elements(Result<Tensor>{input}),
                                   "what is placed is rounded, and that changes it");
            Assertions::assertTrue(elements(Result<Tensor>{input}) == std::vector<float>(input.floats()->begin(), input.floats()->end()), "the tensor that was given is left as it was");
            const auto hidden = half.linear(input, weight, bias);
            Assertions::assertTrue(elements(hidden) == rounded(reference.linear(input, weight, bias)) && elements(hidden) != elements(reference.linear(input, weight, bias)),
                                   "a linear layer is the reference's, rounded");
            Assertions::assertTrue(elements(half.gelu(*hidden)) == rounded(reference.gelu(*hidden)), "the activation too");
            Assertions::assertTrue(elements(half.add(*hidden, *hidden)) == rounded(reference.add(*hidden, *hidden)), "a sum");
            const std::array<const Tensor*, 2> parts{&*hidden, &input};
            Assertions::assertTrue(elements(half.concatenateColumns(parts)) == rounded(reference.concatenateColumns(parts)), "a concatenation");
            const auto mean = half.meanOfRows(input);
            Assertions::assertTrue(elements(mean) == rounded(reference.meanOfRows(input)), "a mean of rows");
            Assertions::assertTrue(elements(half.repeatRow(*mean, 3)) == rounded(reference.repeatRow(*mean, 3)), "a repetition");
            Assertions::assertTrue(elements(half.clamp(input, -0.3F, 0.4F)) == rounded(reference.clamp(input, -0.3F, 0.4F)), "a clamp, whose bounds are rounded with the rest");
            Assertions::assertTrue(elements(half.normaliseRows(input, patternedTensor({12}, 84), patternedTensor({12}, 85), 1e-6F)) ==
                                       rounded(reference.normaliseRows(input, patternedTensor({12}, 84), patternedTensor({12}, 85), 1e-6F)),
                                   "a normalisation of rows");
            Assertions::assertTrue(elements(half.attention(input, input, input, 3)) == rounded(reference.attention(input, input, input, 3)), "an attention");
            const std::size_t tokens = input.shape()[0];
            Assertions::assertTrue(elements(half.biasedAttention(input, input, input, patternedTensor({3, tokens, tokens}, 86))) == rounded(reference.biasedAttention(input, input, input, patternedTensor({3, tokens, tokens}, 86))),
                                   "and one with a bias");
            // Every value it gives is a half: rounding it again changes nothing.
            for (const float value : elements(hidden)) {
                Assertions::require(keptInHalf(value) == value, "{} is a 16-bit float", value);
            }
            requireError(half.linear(input, patternedTensor({7, 11}, 1), bias), ErrorCode::ShapeMismatch, "a weight that does not fit");
            requireError(half.attention(input, input, input, 5), ErrorCode::InvalidArgument, "12 columns for 5 heads");
            requireError(half.clamp(input, 1.0F, 0.0F), ErrorCode::InvalidArgument, "bounds that are not ordered");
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
