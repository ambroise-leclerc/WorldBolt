// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for the Vulkan backend. It is compared with the reference backend, operation by
//       operation, within the tolerances it states, on every adapter the drivers of the machine
//       show. A machine or a build without Vulkan must give a reason, not a failure: there the
//       scenarios check the refusal and nothing else. An image the backend hands over is read
//       here as another program would read it, by mapping its descriptor, where the driver allows.

#include <sys/mman.h>

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.vulkan;
import worldbolt.compute.vulkan.backend;
import worldbolt.compute.half;

namespace {

using namespace worldbolt;
using namespace worldbolt::compute;
using speclab::core::Assertions;

/// The larger of a largest difference so far and one more, which has to be a number: a maximum
/// alone would let a result that is not a number through, since nothing compares with it.
template <std::floating_point Real>
Real widened(Real largest, Real difference) {
    Assertions::require(std::isfinite(difference), "a difference between what was computed and what was expected is not a number");
    return std::max(largest, difference);
}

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
std::vector<std::shared_ptr<const VulkanBackend>> everyAdapter(ElementType precision = ElementType::Float32, VulkanBackend::Pace pace = VulkanBackend::Pace::Whole,
                                                               const std::shared_ptr<EventStream>& events = nullptr) {
    std::vector<std::shared_ptr<const VulkanBackend>> backends;
    const auto adapters = enumerateVulkanAdapters();
    if (!adapters) {
        const auto refused = VulkanBackend::create(0, hostDomain, nullptr, precision);
        Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Unsupported && !refused.error().message.empty(),
                            "without Vulkan the backend is refused with a reason");
        return backends;
    }
    for (std::size_t i = 0; i < adapters->size(); ++i) {
        auto backend = VulkanBackend::create(i, hostDomain, events, precision, pace);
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

/// The bytes of an image that was handed over, row by row without the padding of its rows, read
/// through its descriptor as a program that imports it could. Empty when the driver refuses the map.
std::vector<std::uint8_t> mappedPixels(const VulkanBackend::ExportedImage& image) {
    const std::size_t length = image.offset + static_cast<std::size_t>(image.rowBytes) * image.height;
    void* const mapped = ::mmap(nullptr, length, PROT_READ, MAP_SHARED, image.descriptor, 0);
    std::vector<std::uint8_t> pixels;
    if (mapped == MAP_FAILED) {
        return pixels;
    }
    const auto* const bytes = static_cast<const std::uint8_t*>(mapped);
    for (std::uint32_t row = 0; row < image.height; ++row) {
        const auto* const start = bytes + image.offset + static_cast<std::size_t>(row) * image.rowBytes;
        pixels.insert(pixels.end(), start, start + static_cast<std::size_t>(image.width) * 4);
    }
    ::munmap(mapped, length);
    return pixels;
}

const speclab::Register showsWhatItHolds{"The Vulkan backend draws a matrix it holds and hands the image over", "compute,integration", [] {
    return speclab::Test("CMP-VKB-004")
        .Then("the pixels are the grey of the element they fall in, the matrix keeps its proportions, an image is handed over as a DMA-BUF and comes back when it is released", [] {
            for (const auto& created : everyAdapter()) {
                const VulkanBackend& vulkan = *created;
                // Two rows of three: black, mid grey, white; below range, above range, a quarter.
                const Tensor readable = *Tensor::fromFloats({2, 3}, std::array{0.0F, 0.5F, 1.0F, -1.0F, 2.0F, 0.25F});
                const Tensor matrix = placed(vulkan, readable);
                const std::array<std::uint8_t, 6> grey{0, 128, 255, 0, 255, 64};
                constexpr std::uint32_t width = 6;
                constexpr std::uint32_t height = 4;
                const auto pixels = vulkan.drawToHost(matrix, width, height);
                Assertions::require(pixels.has_value(), "the matrix must be drawn: {}", pixels ? "" : pixels.error().message);
                Assertions::assertEqual(width * height * 4, pixels->size());
                for (std::uint32_t y = 0; y < height; ++y) {
                    for (std::uint32_t x = 0; x < width; ++x) {
                        const std::uint8_t expected = grey[(y / 2) * 3 + x / 2];
                        const std::size_t at = (static_cast<std::size_t>(y) * width + x) * 4;
                        Assertions::assertTrue((*pixels)[at] == expected && (*pixels)[at + 1] == expected && (*pixels)[at + 2] == expected &&
                                                   (*pixels)[at + 3] == 255,
                                               std::format("pixel {},{} is opaque grey {}", x, y, expected));
                    }
                }
                // An image of other proportions: the matrix stays whole in the middle, the rest is black.
                const auto wide = vulkan.drawToHost(matrix, 8, 2);
                Assertions::require(wide.has_value(), "the matrix must be drawn in a wider image: {}", wide ? "" : wide.error().message);
                for (std::uint32_t y = 0; y < 2; ++y) {
                    for (std::uint32_t x = 0; x < 8; ++x) {
                        const std::uint8_t expected = x >= 2 && x < 5 ? grey[y * 3 + (x - 2)] : std::uint8_t{0};
                        const std::size_t at = (static_cast<std::size_t>(y) * 8 + x) * 4;
                        Assertions::assertTrue((*wide)[at] == expected && (*wide)[at + 1] == expected && (*wide)[at + 2] == expected &&
                                                   (*wide)[at + 3] == 255,
                                               std::format("pixel {},{} of the wider image is opaque grey {}", x, y, expected));
                    }
                }
                const auto tall = vulkan.drawToHost(matrix, 3, 6);
                Assertions::require(tall.has_value(), "the matrix must be drawn in a taller image: {}", tall ? "" : tall.error().message);
                for (std::uint32_t y = 0; y < 6; ++y) {
                    for (std::uint32_t x = 0; x < 3; ++x) {
                        const std::uint8_t expected = y >= 2 && y < 4 ? grey[(y - 2) * 3 + x] : std::uint8_t{0};
                        const std::size_t at = (static_cast<std::size_t>(y) * 3 + x) * 4;
                        Assertions::assertTrue((*tall)[at] == expected && (*tall)[at + 1] == expected && (*tall)[at + 2] == expected &&
                                                   (*tall)[at + 3] == 255,
                                               std::format("pixel {},{} of the taller image is opaque grey {}", x, y, expected));
                    }
                }
                const auto refusedWith = [](const auto& result, ErrorCode expected, std::string_view what) {
                    Assertions::require(!result.has_value(), "{} must fail", what);
                    Assertions::require(result.error().code == expected && !result.error().message.empty(), "{} must give '{}', not '{}': {}",
                                        what, toString(expected), toString(result.error().code), result.error().message);
                };
                refusedWith(vulkan.drawToHost(readable, width, height), ErrorCode::InvalidArgument, "drawing a matrix that was not placed");
                refusedWith(vulkan.drawToHost(placed(vulkan, patternedTensor({4}, 1)), width, height), ErrorCode::ShapeMismatch,
                            "drawing a vector");
                refusedWith(vulkan.drawToHost(matrix, 0, height), ErrorCode::InvalidArgument, "drawing an image without a column");

                const auto formats = vulkan.exportFormats();
                const VulkanBackend::ImageFormat unknown{.fourcc = VulkanBackend::fourccArgb8888, .modifier = 0x00FF'FFFF'FFFF'FFFEULL};
                if (!formats) {
                    // A driver that cannot export says so, and the backend still computes and draws.
                    refusedWith(formats, ErrorCode::Unsupported, "listing the formats of a driver that exports nothing");
                    refusedWith(vulkan.exportImage(matrix, width, height, unknown), ErrorCode::Unsupported, "exporting without a format");
                    continue;
                }
                Assertions::require(!formats->empty(), "an adapter that exports names a format");
                refusedWith(vulkan.exportImage(matrix, width, height, unknown), ErrorCode::Unsupported, "a modifier the adapter does not export");
                refusedWith(vulkan.exportImage(readable, width, height, formats->front()), ErrorCode::InvalidArgument,
                            "exporting a matrix that was not placed");

                // What another program reads is what was drawn, in every format the driver lets this one map.
                std::size_t mapped = 0;
                for (const VulkanBackend::ImageFormat& format : *formats) {
                    const auto image = vulkan.exportImage(matrix, width, height, format);
                    Assertions::require(image.has_value(), "format {:#x} must be exported: {}", format.modifier, image ? "" : image.error().message);
                    Assertions::assertTrue(image->descriptor >= 0 && image->rowBytes >= width * 4 && image->width == width &&
                                               image->height == height && image->format == format,
                                           "the image says where its pixels are");
                    // Only the layout of a linear image is known to whoever maps it.
                    if (format.modifier == 0) {
                        if (const auto read = mappedPixels(*image); !read.empty()) {
                            Assertions::assertTrue(read == *pixels, "the image read through its descriptor is the one drawn");
                            ++mapped;
                        }
                    }
                    vulkan.releaseImage(image->ticket);
                }
                std::println("    {}: {} formats exported, {} read back through their descriptor", vulkan.device(), formats->size(), mapped);

                // As many images out as the backend keeps, and no more until one comes back.
                const std::uint64_t before = vulkan.activity().imagesExported;
                std::vector<VulkanBackend::ExportedImage> out;
                for (std::size_t i = 0; i < VulkanBackend::maxExportedImages; ++i) {
                    const auto image = vulkan.exportImage(matrix, width, height, formats->front());
                    Assertions::require(image.has_value(), "image {} must be handed over: {}", i, image ? "" : image.error().message);
                    Assertions::assertTrue(std::ranges::none_of(out, [&](const auto& other) {
                                               return other.ticket == image->ticket || other.descriptor == image->descriptor;
                                           }),
                                           "an image that is out is not handed over twice");
                    out.push_back(*image);
                }
                refusedWith(vulkan.exportImage(matrix, width, height, formats->front()), ErrorCode::NotReady, "one image more than the backend keeps");
                vulkan.releaseImage(out[3].ticket);
                const auto again = vulkan.exportImage(matrix, width, height, formats->front());
                Assertions::require(again.has_value(), "a released image can be drawn again: {}", again ? "" : again.error().message);
                Assertions::assertTrue(again->descriptor == out[3].descriptor && again->ticket != out[3].ticket,
                                       "it is the image that came back, under a new ticket");
                Assertions::assertEqual(before + VulkanBackend::maxExportedImages + 1, vulkan.activity().imagesExported);
                // An image of another size takes the place of one that came back.
                vulkan.releaseImage(out[0].ticket);
                const auto larger = vulkan.exportImage(matrix, 2 * width, 2 * height, formats->front());
                Assertions::require(larger.has_value(), "another size must be handed over: {}", larger ? "" : larger.error().message);
                Assertions::assertTrue(larger->width == 2 * width && larger->height == 2 * height, "the image has the size asked");
            }
        })
        .Execute();
}};

const speclab::Register drawsScene{"The Vulkan backend draws a scene of several images, one of them a difference", "compute,integration", [] {
    return speclab::Test("CMP-VKB-005")
        .Then("each tile is drawn in its rectangle from a tensor held row by row or patch by patch, a difference is the distance between two images times its gain, and handing the scene over brings no byte back", [] {
            // Two images of 4 by 4, in fifths so that no grey falls on a rounding.
            const std::array<float, 16> first{0.0F, 0.2F, 0.4F, 0.6F, 0.8F, 1.0F, 0.8F, 0.6F, 0.4F, 0.2F, 0.0F, 0.2F, 0.4F, 0.6F, 0.8F, 1.0F};
            const std::array<float, 16> second{0.2F, 0.2F, 0.0F, 1.0F, 0.6F, 0.4F, 0.8F, 0.2F, 0.4F, 0.6F, 0.2F, 0.0F, 1.0F, 0.6F, 0.4F, 1.0F};
            const auto grey = [](float value) { return static_cast<std::uint8_t>(std::clamp(value, 0.0F, 1.0F) * 255.0F + 0.5F); };
            // The second image as a model that works on patches of 2 by 2 holds it: one row for each patch.
            std::array<float, 16> byPatch{};
            for (std::size_t row = 0; row < 4; ++row) {
                for (std::size_t column = 0; column < 4; ++column) {
                    byPatch[((row / 2) * 2 + column / 2) * 4 + (row % 2) * 2 + column % 2] = second[row * 4 + column];
                }
            }
            const auto refusedWith = [](const auto& result, ErrorCode expected, std::string_view what) {
                Assertions::require(!result.has_value(), "{} must fail", what);
                Assertions::require(result.error().code == expected && !result.error().message.empty(), "{} must give '{}', not '{}': {}",
                                    what, toString(expected), toString(result.error().code), result.error().message);
            };
            for (const auto& created : everyAdapter()) {
                const VulkanBackend& vulkan = *created;
                const Tensor readable = *Tensor::fromFloats({4, 4}, first);
                const Tensor shown = placed(vulkan, readable);
                const Tensor patches = placed(vulkan, *Tensor::fromFloats({4, 4}, byPatch));
                const VulkanBackend::ImageLayout rowByRow{.columns = 4, .rows = 4};
                const VulkanBackend::ImageLayout patchByPatch{.columns = 4, .rows = 4, .patch = 2};
                constexpr std::uint32_t ground = 0xFF102030U; // blue 0x30, green 0x20, red 0x10
                // Three images side by side, one pixel of ground around and between them; the third is the distance, doubled.
                constexpr std::uint32_t width = 16;
                constexpr std::uint32_t height = 6;
                const std::array<VulkanBackend::Tile, 3> tiles{
                    VulkanBackend::Tile{.shown = &shown, .layout = rowByRow, .x = 1, .y = 1, .width = 4, .height = 4},
                    VulkanBackend::Tile{.shown = &patches, .layout = patchByPatch, .x = 6, .y = 1, .width = 4, .height = 4},
                    VulkanBackend::Tile{.shown = &shown, .layout = rowByRow, .minus = &patches, .minusPatch = 2, .gain = 2.0F, .x = 11, .y = 1,
                                        .width = 4, .height = 4}};
                const auto pixels = vulkan.drawSceneToHost(tiles, width, height, ground);
                Assertions::require(pixels.has_value(), "the scene must be drawn: {}", pixels ? "" : pixels.error().message);
                Assertions::assertEqual(width * height * 4, pixels->size());
                for (std::uint32_t y = 0; y < height; ++y) {
                    for (std::uint32_t x = 0; x < width; ++x) {
                        const std::size_t at = (static_cast<std::size_t>(y) * width + x) * 4;
                        const std::array<std::uint8_t, 4> drawn{(*pixels)[at], (*pixels)[at + 1], (*pixels)[at + 2], (*pixels)[at + 3]};
                        std::array<std::uint8_t, 4> expected{0x30, 0x20, 0x10, 0xFF};
                        if (y >= 1 && y < 5 && x % 5 != 0) {
                            const std::size_t element = (y - 1) * 4 + (x % 5 - 1);
                            const std::uint8_t value = x < 5    ? grey(first[element])
                                                       : x < 10 ? grey(second[element])
                                                                : grey(std::abs(first[element] - second[element]) * 2.0F);
                            expected = {value, value, value, 0xFF};
                        }
                        Assertions::assertTrue(drawn == expected, std::format("pixel {},{} is {},{},{},{}", x, y, expected[0], expected[1],
                                                                              expected[2], expected[3]));
                    }
                }

                // A rectangle of other proportions: the image stays whole in its middle, and what it does not cover stays the ground.
                const std::array<VulkanBackend::Tile, 1> narrow{
                    VulkanBackend::Tile{.shown = &patches, .layout = patchByPatch, .x = 0, .y = 0, .width = 2, .height = 4}};
                const auto fitted = vulkan.drawSceneToHost(narrow, 2, 4, ground);
                Assertions::require(fitted.has_value(), "the narrow scene must be drawn: {}", fitted ? "" : fitted.error().message);
                for (std::uint32_t y = 0; y < 4; ++y) {
                    for (std::uint32_t x = 0; x < 2; ++x) {
                        const std::size_t at = (static_cast<std::size_t>(y) * 2 + x) * 4;
                        // Two pixels of the scene for four of the image: each takes the image's pixel it falls in.
                        const std::uint8_t expected = y >= 1 && y < 3 ? grey(second[(y - 1) * 2 * 4 + x * 2]) : std::uint8_t{0x30};
                        Assertions::assertTrue((*fitted)[at] == expected, std::format("pixel {},{} of the narrow scene is {}", x, y, expected));
                    }
                }
                const auto nothing = vulkan.drawSceneToHost({}, 2, 2, ground);
                Assertions::assertTrue(nothing.has_value() && (*nothing)[0] == 0x30 && (*nothing)[15] == 0xFF, "a scene without a tile is its ground");

                // What cannot be drawn.
                const auto with = [&](VulkanBackend::Tile tile) { return vulkan.drawSceneToHost(std::array{tile}, width, height); };
                refusedWith(with({.shown = nullptr, .layout = rowByRow, .width = 4, .height = 4}), ErrorCode::InvalidArgument, "a tile that shows nothing");
                refusedWith(with({.shown = &readable, .layout = rowByRow, .width = 4, .height = 4}), ErrorCode::InvalidArgument,
                            "a tensor that was not placed");
                refusedWith(with({.shown = &shown, .layout = {.columns = 8, .rows = 4}, .width = 4, .height = 4}), ErrorCode::ShapeMismatch,
                            "an image larger than its tensor");
                refusedWith(with({.shown = &shown, .layout = {.columns = 4, .rows = 4, .patch = 3}, .width = 4, .height = 4}),
                            ErrorCode::ShapeMismatch, "patches that do not divide the image");
                refusedWith(with({.shown = &shown, .layout = rowByRow, .minus = &patches, .minusPatch = 3, .width = 4, .height = 4}),
                            ErrorCode::ShapeMismatch, "a difference with an image held otherwise than said");
                refusedWith(with({.shown = &shown, .layout = rowByRow, .x = 14, .y = 1, .width = 4, .height = 4}), ErrorCode::InvalidArgument,
                            "a tile that leaves the scene");
                refusedWith(with({.shown = &shown, .layout = rowByRow, .width = 0, .height = 4}), ErrorCode::InvalidArgument, "a tile without a column");

                // Handed over, the scene crosses no link: what was fetched so far is all that was fetched.
                const auto formats = vulkan.exportFormats();
                if (!formats) {
                    continue;
                }
                const VulkanBackend::Activity before = vulkan.activity();
                for (const VulkanBackend::ImageFormat& format : *formats) {
                    const auto image = vulkan.exportScene(tiles, width, height, format, ground);
                    Assertions::require(image.has_value(), "the scene must be handed over: {}", image ? "" : image.error().message);
                    if (format.modifier == 0) {
                        if (const auto read = mappedPixels(*image); !read.empty()) {
                            Assertions::assertTrue(read == *pixels, "the scene read through its descriptor is the one drawn");
                        }
                    }
                    vulkan.releaseImage(image->ticket);
                }
                const VulkanBackend::Activity after = vulkan.activity();
                Assertions::assertEqual(before.bytesFetched, after.bytesFetched);
                Assertions::assertEqual(before.bytesPlaced, after.bytesPlaced);
                Assertions::assertEqual(before.imagesExported + formats->size(), after.imagesExported);
                // A ground and three tiles for each scene.
                Assertions::assertEqual(before.dispatches + 4 * formats->size(), after.dispatches);
            }
        })
        .Execute();
}};

const speclab::Register drawsShapes{"The Vulkan backend draws boxes and lines over a scene", "compute,integration", [] {
    return speclab::Test("CMP-VKB-006")
        .Then("a box is filled or outlined, a line has its width, an edge is softened over one pixel, a translucent shape lets the ground show, and what is outside the scene is not drawn", [] {
            using Shape = VulkanBackend::Shape;
            constexpr std::uint32_t ground = 0xFF102030U; // blue 0x30, green 0x20, red 0x10
            constexpr std::uint32_t white = 0xFFFFFFFFU;
            constexpr std::uint32_t width = 16;
            constexpr std::uint32_t height = 8;
            for (const auto& created : everyAdapter()) {
                const VulkanBackend& vulkan = *created;
                const auto drawn = [&](std::span<const Shape> shapes) {
                    const auto pixels = vulkan.drawDrawingToHost({.tiles = {}, .shapes = shapes, .background = ground}, width, height);
                    Assertions::require(pixels.has_value(), "the shapes must be drawn: {}", pixels ? "" : pixels.error().message);
                    return *pixels;
                };
                const auto blue = [&](const std::vector<std::uint8_t>& pixels, std::uint32_t x, std::uint32_t y) {
                    return static_cast<int>(pixels[(static_cast<std::size_t>(y) * width + x) * 4]);
                };
                const auto isGround = [&](const std::vector<std::uint8_t>& pixels, std::uint32_t x, std::uint32_t y) {
                    const std::size_t at = (static_cast<std::size_t>(y) * width + x) * 4;
                    return pixels[at] == 0x30 && pixels[at + 1] == 0x20 && pixels[at + 2] == 0x10 && pixels[at + 3] == 0xFF;
                };
                const auto isWhite = [&](const std::vector<std::uint8_t>& pixels, std::uint32_t x, std::uint32_t y) {
                    const std::size_t at = (static_cast<std::size_t>(y) * width + x) * 4;
                    return pixels[at] == 0xFF && pixels[at + 1] == 0xFF && pixels[at + 2] == 0xFF && pixels[at + 3] == 0xFF;
                };

                // A filled box on whole pixels: exactly its pixels, and no other.
                const std::array<Shape, 1> filled{Shape{.x0 = 2, .y0 = 1, .x1 = 6, .y1 = 5, .colour = white}};
                auto pixels = drawn(filled);
                for (std::uint32_t y = 0; y < height; ++y) {
                    for (std::uint32_t x = 0; x < width; ++x) {
                        const bool inside = x >= 2 && x < 6 && y >= 1 && y < 5;
                        Assertions::assertTrue(inside ? isWhite(pixels, x, y) : isGround(pixels, x, y),
                                               std::format("pixel {},{} of the filled box is {}", x, y, inside ? "white" : "the ground"));
                    }
                }
                // An edge in the middle of a pixel covers half of it; a translucent box is half the ground.
                const std::array<Shape, 2> soft{Shape{.x0 = 2.5F, .y0 = 1, .x1 = 6, .y1 = 5, .colour = white},
                                                Shape{.x0 = 9, .y0 = 1, .x1 = 12, .y1 = 5, .colour = 0x80FFFFFFU}};
                pixels = drawn(soft);
                Assertions::assertTrue(std::abs(blue(pixels, 2, 2) - 152) <= 1, std::format("a pixel half covered is half the colour, not {}", blue(pixels, 2, 2)));
                Assertions::assertTrue(isWhite(pixels, 3, 2) && isGround(pixels, 1, 2), "beside it the box is whole, and the ground untouched");
                Assertions::assertTrue(std::abs(blue(pixels, 10, 3) - 152) <= 1, std::format("a translucent box lets half the ground show, not {}", blue(pixels, 10, 3)));

                // An outline, one pixel thick: its edge and not its inside. A line with round ends.
                const std::array<Shape, 2> lined{Shape{.x0 = 8, .y0 = 1, .x1 = 14, .y1 = 7, .outline = 1, .colour = white},
                                                 Shape{.kind = Shape::Kind::Line, .x0 = 2, .y0 = 6.5F, .x1 = 6, .y1 = 6.5F, .radius = 0.5F, .colour = white}};
                pixels = drawn(lined);
                Assertions::assertTrue(isWhite(pixels, 8, 1) && isWhite(pixels, 11, 1) && isWhite(pixels, 13, 6) && isWhite(pixels, 8, 4),
                                       "the outline is on the edge of its box");
                Assertions::assertTrue(isGround(pixels, 9, 2) && isGround(pixels, 11, 4) && isGround(pixels, 12, 5) && isGround(pixels, 14, 4),
                                       "and neither inside it nor outside");
                Assertions::assertTrue(isWhite(pixels, 2, 6) && isWhite(pixels, 5, 6), "a line one pixel wide fills the pixels it runs through");
                Assertions::assertTrue(isGround(pixels, 3, 5) && isGround(pixels, 3, 7), "and none above or below");
                Assertions::assertTrue(std::abs(blue(pixels, 1, 6) - 152) <= 1 && std::abs(blue(pixels, 6, 6) - 152) <= 1,
                                       "its round ends cover half a pixel each");

                // Over an image, and partly or wholly outside the scene.
                const Tensor image = placed(vulkan, *Tensor::fromFloats({1, 1}, std::array{1.0F}));
                const std::array<VulkanBackend::Tile, 1> tiles{
                    VulkanBackend::Tile{.shown = &image, .layout = {.columns = 1, .rows = 1}, .x = 0, .y = 0, .width = 4, .height = 4}};
                const std::array<Shape, 3> over{Shape{.x0 = 1, .y0 = 1, .x1 = 3, .y1 = 3, .colour = 0xFF000000U},
                                                Shape{.x0 = 14, .y0 = 6, .x1 = 40, .y1 = 30, .colour = white},
                                                Shape{.x0 = -30, .y0 = -30, .x1 = -10, .y1 = -10, .colour = white}};
                const VulkanBackend::Activity before = vulkan.activity();
                const auto composed = vulkan.drawDrawingToHost({.tiles = tiles, .shapes = over, .background = ground}, width, height);
                Assertions::require(composed.has_value(), "images and shapes must be drawn together: {}", composed ? "" : composed.error().message);
                Assertions::assertTrue(isWhite(*composed, 0, 0) && blue(*composed, 1, 1) == 0 && blue(*composed, 2, 2) == 0 && isWhite(*composed, 3, 3),
                                       "a shape is drawn over the image under it");
                Assertions::assertTrue(isWhite(*composed, 15, 7) && isWhite(*composed, 14, 6) && isGround(*composed, 13, 6),
                                       "the part of a shape that is in the scene is drawn");
                // The ground, the image and the two shapes that touch the scene: the third asks nothing of the adapter.
                Assertions::assertEqual(before.dispatches + 4, vulkan.activity().dispatches);

                const auto refused = [&](Shape shape) {
                    const auto result = vulkan.drawDrawingToHost({.tiles = {}, .shapes = std::array{shape}, .background = ground}, width, height);
                    return !result.has_value() && result.error().code == ErrorCode::InvalidArgument && !result.error().message.empty();
                };
                Assertions::assertTrue(refused({.x0 = std::numeric_limits<float>::quiet_NaN(), .y0 = 1, .x1 = 2, .y1 = 2}), "a position that is not a number");
                Assertions::assertTrue(refused({.x0 = 5, .y0 = 1, .x1 = 2, .y1 = 2}), "a box whose right is before its left");
                Assertions::assertTrue(refused({.x0 = 1, .y0 = 1, .x1 = 2, .y1 = 2, .radius = -1}), "a negative radius");
                if (const auto formats = vulkan.exportFormats(); formats) {
                    const auto handed = vulkan.exportDrawing({.tiles = tiles, .shapes = over, .background = ground}, width, height, formats->front());
                    Assertions::require(handed.has_value(), "the drawing must be handed over: {}", handed ? "" : handed.error().message);
                    if (formats->front().modifier == 0) {
                        if (const auto read = mappedPixels(*handed); !read.empty()) {
                            Assertions::assertTrue(read == *composed, "the drawing read through its descriptor is the one drawn");
                        }
                    }
                    vulkan.releaseImage(handed->ticket);
                }
            }
        })
        .Execute();
}};

const speclab::Register computesATransformer{"The Vulkan backend normalises rows and computes attention within its stated tolerances", "compute,integration", [] {
    return speclab::Test("CMP-VKB-007")
        .Then("on every adapter, for sizes around the edges of the kernels, each output is within its tolerance of the reference; what stays on the adapter between the kernels of an attention never comes back; what does not fit is refused", [] {
            const ReferenceBackend reference;
            for (const auto& created : everyAdapter()) {
                const VulkanBackend& vulkan = *created;
                double largestNormalised = 0.0;
                for (const std::size_t columns : {2U, 3U, 4U, 5U, 63U, 64U, 65U, 257U}) {
                    for (const std::size_t rows : {1U, 3U, 70U, 130U}) {
                        const Tensor input = patternedTensor({rows, columns}, 31);
                        const Tensor weight = patternedTensor({columns}, 32);
                        const Tensor bias = patternedTensor({columns}, 33);
                        const auto expected = elements(reference.normaliseRows(input, weight, bias, 1e-6F));
                        const auto computed = fetched(vulkan, vulkan.normaliseRows(placed(vulkan, input), placed(vulkan, weight), placed(vulkan, bias), 1e-6F));
                        Assertions::require(computed.size() == expected.size(), "a normalisation gives {} outputs", expected.size());
                        for (std::size_t i = 0; i < expected.size(); ++i) {
                            const double difference = std::abs(static_cast<double>(computed[i]) - static_cast<double>(expected[i]));
                            const double magnitude = std::max(1.0, std::abs(static_cast<double>(expected[i])));
                            Assertions::require(difference <= VulkanBackend::normaliseTolerance * magnitude, "{}: {} rows of {}: an output differs by {} from {}",
                                                vulkan.device(), rows, columns, difference, expected[i]);
                            largestNormalised = std::max(largestNormalised, difference / magnitude);
                        }
                    }
                }
                double largestAttended = 0.0;
                for (const std::size_t width : {1U, 3U, 4U, 5U, 64U, 65U}) {
                    for (const std::size_t heads : {1U, 2U, 6U}) {
                        for (const auto& [asking, asked] : {std::pair{1U, 1U}, std::pair{3U, 5U}, std::pair{70U, 67U}}) {
                            const std::size_t n = width * heads;
                            const Tensor queries = patternedTensor({asking, n}, 41);
                            const Tensor keys = patternedTensor({asked, n}, 42);
                            const Tensor values = patternedTensor({asked, n}, 43);
                            const auto expected = elements(reference.attention(queries, keys, values, heads));
                            const auto computed = fetched(vulkan, vulkan.attention(placed(vulkan, queries), placed(vulkan, keys), placed(vulkan, values), heads));
                            Assertions::require(computed.size() == expected.size(), "an attention gives {} outputs", expected.size());
                            const auto v = *values.floats();
                            for (std::size_t c = 0; c < n; ++c) {
                                double magnitude = 0.0;
                                for (std::size_t s = 0; s < asked; ++s) {
                                    magnitude = std::max(magnitude, std::abs(static_cast<double>(v[s * n + c])));
                                }
                                for (std::size_t t = 0; t < asking; ++t) {
                                    const double difference = std::abs(static_cast<double>(computed[t * n + c]) - static_cast<double>(expected[t * n + c]));
                                    Assertions::require(difference <= VulkanBackend::attentionTolerance * magnitude,
                                                        "{}: {} heads of {} columns, {} queries and {} keys: an output differs by {} for values up to {}", vulkan.device(),
                                                        heads, width, asking, asked, difference, magnitude);
                                    largestAttended = std::max(largestAttended, magnitude > 0.0 ? difference / magnitude : 0.0);
                                }
                            }
                        }
                    }
                }
                std::println("{}: normalisation of rows within {:.2e} of the reference (tolerance {:.0e}); attention within {:.2e} of the largest value weighed "
                             "(tolerance {:.0e})",
                             vulkan.device(), largestNormalised, VulkanBackend::normaliseTolerance, largestAttended, VulkanBackend::attentionTolerance);
                // A product too large for an exponential takes all the weight, on the adapter too.
                const auto sharp = fetched(vulkan, vulkan.attention(placed(vulkan, patternedTensor({3, 1}, 1, 0.0F)), placed(vulkan, patternedTensor({2, 1}, 1, 0.0F)),
                                                                   placed(vulkan, patternedTensor({2, 1}, 44)), 1));
                Assertions::assertNear(static_cast<double>(sharp[0]), static_cast<double>(sharp[2]), 1e-7, "queries of nothing weigh every value the same");

                // A large attention is handed to the adapter at once; a small one waits for what follows it.
                {
                    const std::uint64_t before = vulkan.activity().submissions;
                    const Tensor small = placed(vulkan, patternedTensor({8, 16}, 61));
                    Assertions::require(vulkan.attention(small, small, small, 2).has_value(), "a small attention must be computable");
                    Assertions::assertEqual(before, vulkan.activity().submissions);
                    // 2 heads, 600 queries and 600 keys of 96 columns a head: 69,120,000 multiplications, more than 2 to the power of 26.
                    const Tensor many = placed(vulkan, patternedTensor({600, 192}, 62));
                    const auto large = vulkan.attention(many, many, many, 2);
                    Assertions::require(large.has_value(), "a large attention must be computable: {}", large ? "" : large.error().message);
                    Assertions::assertEqual(before + 1, vulkan.activity().submissions);
                    const auto wantedLarge = elements(reference.attention(patternedTensor({600, 192}, 62), patternedTensor({600, 192}, 62), patternedTensor({600, 192}, 62), 2));
                    const auto computedLarge = fetched(vulkan, large);
                    double apartLarge = 0.0;
                    for (std::size_t at = 0; at < wantedLarge.size(); ++at) {
                        apartLarge = widened(apartLarge, std::abs(static_cast<double>(wantedLarge[at]) - static_cast<double>(computedLarge[at])));
                    }
                    Assertions::assertTrue(apartLarge <= VulkanBackend::attentionTolerance, std::format("and is the reference's all the same: {}", apartLarge));
                }
                // Products too large for a 32-bit float: 1e40 and 2e40 are both more than the adapter can hold. They share the
                // weight, where the reference gives it to the larger; the third value, whose product is 0, has none. Nothing
                // is not a number.
                const auto tensorOf = [](std::size_t rows, std::initializer_list<float> values) {
                    auto tensor = Tensor::fromFloats({rows, 1}, std::vector<float>{values});
                    Assertions::require(tensor.has_value(), "a column must be creatable");
                    return *tensor;
                };
                const auto huge = fetched(vulkan, vulkan.attention(placed(vulkan, tensorOf(2, {1e20F, -1e20F})), placed(vulkan, tensorOf(3, {1e20F, 2e20F, 0.0F})),
                                                                  placed(vulkan, tensorOf(3, {1.0F, 2.0F, 3.0F})), 1));
                Assertions::assertTrue(huge.size() == 2 && huge[0] == 1.5F && huge[1] == 3.0F,
                                       std::format("products beyond a 32-bit float share the weight, and one below every other has none: {} and {}", huge[0], huge[1]));

                // Numbers too large for a 32-bit float to multiply, whose products cancel: 1e20 x 1e20 - 1e20 x 1e20 is 0, as
                // is the product with a key of nothing; the two values are weighed the same, as with the reference.
                const auto rowsOf = [](std::size_t rows, std::size_t columns, std::initializer_list<float> values) {
                    auto tensor = Tensor::fromFloats({rows, columns}, std::vector<float>{values});
                    Assertions::require(tensor.has_value(), "a matrix must be creatable");
                    return *tensor;
                };
                const Tensor largeQuery = rowsOf(1, 2, {1e20F, 1e20F});
                const Tensor cancelling = rowsOf(2, 2, {1e20F, -1e20F, 0.0F, 0.0F});
                const Tensor twoValues = rowsOf(2, 2, {1.0F, 10.0F, 3.0F, 30.0F});
                const auto cancelled = fetched(vulkan, vulkan.attention(placed(vulkan, largeQuery), placed(vulkan, cancelling), placed(vulkan, twoValues), 1));
                Assertions::assertTrue(cancelled == elements(reference.attention(largeQuery, cancelling, twoValues, 1)) && cancelled == std::vector<float>{2.0F, 20.0F},
                                       std::format("products that cancel beyond a 32-bit float are 0, as with the reference: {} and {}", cancelled[0], cancelled[1]));
                // The same with numbers near the largest a 32-bit float holds, whose inverse an adapter may take for 0.
                const Tensor largestQuery = rowsOf(1, 2, {3e38F, 3e38F});
                const Tensor largestKeys = rowsOf(2, 2, {3e38F, -3e38F, 0.0F, 0.0F});
                const auto largestCancelled = fetched(vulkan, vulkan.attention(placed(vulkan, largestQuery), placed(vulkan, largestKeys), placed(vulkan, twoValues), 1));
                Assertions::assertTrue(largestCancelled == std::vector<float>{2.0F, 20.0F},
                                       std::format("near the largest number of a 32-bit float too: {} and {}", largestCancelled[0], largestCancelled[1]));
                // A row whose squares are more than a 32-bit float holds is normalised all the same.
                // And so is a row whose sum itself is more than a 32-bit float holds: 3e38 twice is its bias, 3e38 and -3e38
                // are 1 and -1.
                const Tensor largeRow = rowsOf(4, 2, {1e20F, -1e20F, 3e25F, 1e25F, 3e38F, 3e38F, 3e38F, -3e38F});
                auto onesHost = Tensor::fromFloats({2}, std::vector<float>{1.0F, 1.0F});
                auto noBias = Tensor::fromFloats({2}, std::vector<float>{0.0F, 0.0F});
                Assertions::require(onesHost.has_value() && noBias.has_value(), "the weight and the bias must be creatable");
                const auto normalised = fetched(vulkan, vulkan.normaliseRows(placed(vulkan, largeRow), placed(vulkan, *onesHost), placed(vulkan, *noBias), 1e-6F));
                const auto wanted = elements(reference.normaliseRows(largeRow, *onesHost, *noBias, 1e-6F));
                for (std::size_t at = 0; at < 8; ++at) {
                    Assertions::assertNear(static_cast<double>(wanted[at]), static_cast<double>(normalised[at]), VulkanBackend::normaliseTolerance,
                                           "a row of numbers whose squares overflow a 32-bit float is normalised as the reference normalises it");
                }
                Assertions::assertNear(1.0, static_cast<double>(normalised[0]), 1e-5, "1e20 and -1e20 are 1 and -1 once normalised");
                Assertions::assertTrue(normalised[4] == 0.0F && normalised[5] == 0.0F, "3e38 twice is its bias");
                Assertions::assertNear(-1.0, static_cast<double>(normalised[7]), 1e-5, "3e38 and -3e38 are 1 and -1");
                // Rows of small numbers, whose squares are less than a 32-bit float holds, with nothing added to their variance:
                // 1e-25 and -1e-25 are 1 and -1 too. A row of one value, and a row of nothing, are what is not a number, as with
                // the reference; with something added to their variance they are their bias.
                const Tensor smallRows = rowsOf(3, 2, {1e-25F, -1e-25F, 2.5F, 2.5F, 0.0F, 0.0F});
                const auto small = fetched(vulkan, vulkan.normaliseRows(placed(vulkan, smallRows), placed(vulkan, *onesHost), placed(vulkan, *noBias), 0.0F));
                const auto smallWanted = elements(reference.normaliseRows(smallRows, *onesHost, *noBias, 0.0F));
                Assertions::assertNear(1.0, static_cast<double>(small[0]), 1e-5, "1e-25 and -1e-25 are 1 and -1 once normalised");
                Assertions::assertNear(static_cast<double>(smallWanted[1]), static_cast<double>(small[1]), VulkanBackend::normaliseTolerance, "as the reference normalises them");
                Assertions::assertTrue(std::isnan(small[2]) && std::isnan(small[3]) && std::isnan(small[4]) && std::isnan(small[5]) && std::isnan(smallWanted[2]) &&
                                           std::isnan(smallWanted[4]),
                                       "a row with no variance and nothing added to it is not a number, on the adapter as with the reference");
                // Small numbers, something added to their variance, and large weights: 1e-25 over the root of 1e-6, times
                // 1e25, is 1000, on the adapter as with the reference.
                auto largeWeights = Tensor::fromFloats({2}, std::vector<float>{1e25F, 1e25F});
                Assertions::require(largeWeights.has_value(), "the weights must be creatable");
                const auto weighed = fetched(vulkan, vulkan.normaliseRows(placed(vulkan, smallRows), placed(vulkan, *largeWeights), placed(vulkan, *noBias), 1e-6F));
                const auto weighedWanted = elements(reference.normaliseRows(smallRows, *largeWeights, *noBias, 1e-6F));
                Assertions::assertNear(1000.0, static_cast<double>(weighedWanted[0]), 1e-2, "which the reference gives");
                Assertions::assertNear(static_cast<double>(weighedWanted[0]), static_cast<double>(weighed[0]), VulkanBackend::normaliseTolerance * 1000.0,
                                       "small numbers under large weights are what the reference makes of them");
                Assertions::assertNear(static_cast<double>(weighedWanted[1]), static_cast<double>(weighed[1]), VulkanBackend::normaliseTolerance * 1000.0, "both of them");
                const auto withSomething = fetched(vulkan, vulkan.normaliseRows(placed(vulkan, smallRows), placed(vulkan, *onesHost), placed(vulkan, *noBias), 1e-6F));
                Assertions::assertTrue(withSomething[2] == 0.0F && withSomething[3] == 0.0F && withSomething[4] == 0.0F && withSomething[5] == 0.0F,
                                       "and its bias when something is added to its variance");

                // What does not fit is refused before anything is asked of the adapter.
                const Tensor some = placed(vulkan, patternedTensor({3, 6}, 51));
                requireError(vulkan.attention(some, some, some, 0), ErrorCode::InvalidArgument, "no head");
                requireError(vulkan.attention(some, some, some, 4), ErrorCode::InvalidArgument, "6 columns for 4 heads");
                requireError(vulkan.attention(some, placed(vulkan, patternedTensor({3, 5}, 52)), some, 1), ErrorCode::ShapeMismatch, "keys of another width");
                requireError(vulkan.attention(some, some, placed(vulkan, patternedTensor({4, 6}, 53)), 1), ErrorCode::ShapeMismatch, "values that are not as many as the keys");
                requireError(vulkan.normaliseRows(some, placed(vulkan, patternedTensor({5}, 54)), placed(vulkan, patternedTensor({6}, 55)), 0.0F), ErrorCode::ShapeMismatch,
                             "a weight of another size");
                requireError(vulkan.normaliseRows(some, placed(vulkan, patternedTensor({6}, 54)), placed(vulkan, patternedTensor({6}, 55)), -1.0F),
                             ErrorCode::InvalidArgument, "something negative added to the variance");
            }
        })
        .Execute();
}};

const speclab::Register sumsInHalves{"The Vulkan backend holds its tensors in 16-bit floats and sums in them, within its stated tolerances", "compute,integration", [] {
    return speclab::Test("CMP-VKB-008")
        .Then("on every adapter that computes in them, each operation is within its tolerance of the half-precision backend, however long the sums; half as many bytes cross; what overflows a 16-bit float on the way is summed again; an adapter that does not is refused with a reason", [] {
            const HalfBackend reference;
            const auto apart = [](float one, float other) { return std::abs(static_cast<double>(one) - static_cast<double>(other)); };
            const auto largestOf = [](std::span<const float> values) { return std::ranges::max(values | std::views::transform([](float v) { return std::abs(static_cast<double>(v)); })); };
            const auto given = [&](Tensor tensor) { // what the reference is given is rounded as the adapter's is
                auto kept = reference.place(std::move(tensor));
                Assertions::require(kept.has_value(), "the tensor must be placeable");
                return *std::move(kept);
            };
            for (const auto& created : everyAdapter(ElementType::Float16)) {
                const VulkanBackend& vulkan = *created;
                Assertions::assertTrue(vulkan.precision() == ElementType::Float16 && vulkan.name() == "Vulkan", "it says its precision");

                // Two bytes an element cross, each way, and what comes back is the nearest half of what was given.
                const Tensor values = patternedTensor({7, 33}, 6);
                const auto before = vulkan.activity();
                const Tensor held = placed(vulkan, values);
                Assertions::assertTrue(held.elementType() == ElementType::Float16 && held.byteSize() == 7 * 33 * 2, "held in 16-bit floats");
                const auto back = fetched(vulkan, vulkan.place(held));
                Assertions::assertTrue(std::ranges::equal(back, *values.floats(), [](float kept, float gave) { return kept == keptInHalf(gave); }), "the nearest half of each");
                Assertions::assertEqual(std::uint64_t{7 * 33 * 2}, vulkan.activity().bytesPlaced - before.bytesPlaced);
                Assertions::assertEqual(std::uint64_t{7 * 33 * 2}, vulkan.activity().bytesFetched - before.bytesFetched);

                double largestLinear = 0.0;
                for (const std::size_t in : {1U, 3U, 4U, 5U, 63U, 64U, 65U, 127U, 257U, 4096U}) {
                    constexpr std::size_t rows = 3;
                    constexpr std::size_t out = 5;
                    const Tensor input = given(patternedTensor({rows, in}, 1));
                    const Tensor weight = given(patternedTensor({out, in}, 2));
                    const Tensor bias = given(patternedTensor({out}, 3));
                    const auto expected = elements(reference.linear(input, weight, bias));
                    const auto computed = fetched(vulkan, vulkan.linear(placed(vulkan, input), placed(vulkan, weight), placed(vulkan, bias)));
                    for (std::size_t i = 0; i < expected.size(); ++i) {
                        double magnitude = std::abs(static_cast<double>((*bias.floats())[i % out]));
                        for (std::size_t k = 0; k < in; ++k) {
                            magnitude += std::abs(static_cast<double>((*input.floats())[(i / out) * in + k]) * static_cast<double>((*weight.floats())[(i % out) * in + k]));
                        }
                        const double difference = apart(computed[i], expected[i]);
                        Assertions::require(difference <= VulkanBackend::halfLinearTolerance * magnitude + VulkanBackend::halfFloor * static_cast<double>(in + 1),
                                            "{}: width {}: an output differs by {} for a magnitude of {}", vulkan.device(), in, difference, magnitude);
                        largestLinear = std::max(largestLinear, difference / magnitude);
                    }
                }

                double largestRounded = 0.0;
                const auto rounded = [&](std::string_view what, const Result<Tensor>& wanted, const Result<Tensor>& got) {
                    const auto expected = elements(wanted);
                    const auto computed = fetched(vulkan, got);
                    Assertions::require(computed.size() == expected.size(), "{} gives {} elements", what, expected.size());
                    for (std::size_t i = 0; i < expected.size(); ++i) {
                        const double off = apart(computed[i], expected[i]) / std::max(1.0, std::abs(static_cast<double>(expected[i])));
                        Assertions::require(off <= VulkanBackend::halfRoundingTolerance + VulkanBackend::halfFloor, "{}: {} differs by {} from {}", vulkan.device(), what, off, expected[i]);
                        largestRounded = std::max(largestRounded, off);
                    }
                };
                const Tensor a = given(patternedTensor({7, 33}, 6));
                const Tensor b = given(patternedTensor({7, 33}, 7));
                const Tensor row = given(patternedTensor({1, 33}, 9));
                const Tensor wide = given(patternedTensor({64, 129}, 5, 12.0F));
                const Tensor pa = placed(vulkan, a);
                const Tensor pb = placed(vulkan, b);
                const Tensor pr = placed(vulkan, row);
                rounded("a sum", reference.add(a, b), vulkan.add(pa, pb));
                rounded("a mean", reference.meanOfRows(a), vulkan.meanOfRows(pa));
                rounded("an activation", reference.gelu(wide), vulkan.gelu(placed(vulkan, wide)));
                const Tensor scale = given(patternedTensor({33}, 32));
                const Tensor bias = given(patternedTensor({33}, 33));
                rounded("a normalisation", reference.normaliseRows(a, scale, bias, 1e-6F), vulkan.normaliseRows(pa, placed(vulkan, scale), placed(vulkan, bias), 1e-6F));
                // What only moves or compares values is the same, bit for bit.
                const std::array<const Tensor*, 2> hostParts{&a, &b};
                const std::array<const Tensor*, 2> cardParts{&pa, &pb};
                Assertions::assertTrue(fetched(vulkan, vulkan.concatenateColumns(cardParts)) == elements(reference.concatenateColumns(hostParts)), "the same concatenation");
                Assertions::assertTrue(fetched(vulkan, vulkan.repeatRow(pr, 130)) == elements(reference.repeatRow(row, 130)), "the same repetition");
                Assertions::assertTrue(fetched(vulkan, vulkan.clamp(pa, -0.25F, 0.5F)) == elements(reference.clamp(a, -0.25F, 0.5F)), "the same clamp");

                double largestAttended = 0.0;
                for (const std::size_t width : {1U, 5U, 64U, 65U}) {
                    for (const std::size_t heads : {1U, 6U}) {
                        for (const auto& [asking, asked] : {std::pair{3U, 5U}, std::pair{70U, 67U}, std::pair{4U, 600U}}) {
                            const std::size_t n = width * heads;
                            const Tensor queries = given(patternedTensor({asking, n}, 41));
                            const Tensor keys = given(patternedTensor({asked, n}, 42));
                            const Tensor weighed = given(patternedTensor({asked, n}, 43));
                            const auto expected = elements(reference.attention(queries, keys, weighed, heads));
                            const auto computed = fetched(vulkan, vulkan.attention(placed(vulkan, queries), placed(vulkan, keys), placed(vulkan, weighed), heads));
                            const double magnitude = largestOf(*weighed.floats());
                            for (std::size_t i = 0; i < expected.size(); ++i) {
                                const double off = apart(computed[i], expected[i]) / magnitude;
                                Assertions::require(off <= VulkanBackend::halfAttentionTolerance, "{}: {} heads of {} columns, {} queries and {} keys: an output differs by {}", vulkan.device(), heads,
                                                    width, asking, asked, off);
                                largestAttended = std::max(largestAttended, off);
                            }
                        }
                    }
                }
                std::println("{} in 16-bit floats: largest differences from the half-precision backend: linear {:.2e}, rounded once {:.2e}, attention {:.2e}", vulkan.device(), largestLinear,
                             largestRounded, largestAttended);

                // 300 x 300 is more than a 16-bit float holds: four such that cancel, and 5 beside them, are 5 all the same.
                const auto of = [](std::vector<std::size_t> shape, std::vector<float> numbers) {
                    auto tensor = Tensor::fromFloats(std::move(shape), std::move(numbers));
                    Assertions::require(tensor.has_value(), "the tensor must be creatable");
                    return *tensor;
                };
                const Tensor one = placed(vulkan, of({1, 5}, {300.0F, 300.0F, 300.0F, 300.0F, 5.0F}));
                const auto cancelled = fetched(vulkan, vulkan.linear(one, placed(vulkan, of({1, 5}, {300.0F, -300.0F, 300.0F, -300.0F, 1.0F})), placed(vulkan, of({1}, {0.0F}))));
                Assertions::assertTrue(cancelled == std::vector<float>{5.0F}, std::format("products beyond a 16-bit float cancel: {}", cancelled[0]));
                const auto beyond = fetched(vulkan, vulkan.linear(one, placed(vulkan, of({1, 5}, {300.0F, 300.0F, 0.0F, 0.0F, 0.0F})), placed(vulkan, of({1}, {0.0F}))));
                Assertions::assertTrue(std::isinf(beyond[0]) && beyond[0] > 0.0F, "an output beyond a 16-bit float is infinite, as with the half-precision backend");
                // The same for the products of an attention: 300 x 300 - 300 x 300 is 0, as is the product with a key of nothing.
                const auto shared = fetched(vulkan, vulkan.attention(placed(vulkan, of({1, 4}, {300.0F, 300.0F, 300.0F, 300.0F})),
                                                                     placed(vulkan, of({2, 4}, {300.0F, -300.0F, 300.0F, -300.0F, 0.0F, 0.0F, 0.0F, 0.0F})),
                                                                     placed(vulkan, of({2, 4}, {1.0F, 1.0F, 1.0F, 1.0F, 3.0F, 3.0F, 3.0F, 3.0F})), 1));
                Assertions::assertTrue(shared == std::vector<float>(4, 2.0F), std::format("both values are weighed the same: {}", shared[0]));
                // Two products beyond a 16-bit float, 90,000 and 75,000: the larger takes the weight, where two infinities would share it.
                const auto told = fetched(vulkan, vulkan.attention(placed(vulkan, of({1, 1}, {300.0F})), placed(vulkan, of({2, 1}, {250.0F, 300.0F})), placed(vulkan, of({2, 1}, {1.0F, 3.0F})), 1));
                Assertions::assertTrue(told == std::vector<float>{3.0F}, std::format("products beyond a 16-bit float are still told apart: {}", told[0]));

                // What it holds is drawn as what another backend holds: 0, a half and 1 are the greys 0, 128 and 255.
                const auto drawn = vulkan.drawToHost(placed(vulkan, of({1, 3}, {0.0F, 0.5F, 1.0F})), 3, 1);
                Assertions::require(drawn.has_value(), "a tensor of 16-bit floats must be drawable");
                Assertions::assertTrue(drawn->at(0) == 0 && drawn->at(4) == 128 && drawn->at(8) == 255, std::format("greys {}, {} and {}", drawn->at(0), drawn->at(4), drawn->at(8)));
            }
        })
        .Execute();
}};

const speclab::Register attendsWithBiasOnACard{"The Vulkan backend computes an attention with a bias within the tolerance of its attention, at both precisions", "compute,integration", [] {
    return speclab::Test("CMP-VKB-011")
        .Then("on every adapter each output is within the tolerance of the reference, or of the half-precision backend; one kernel more than without a bias; what does not fit is refused", [] {
            const ReferenceBackend reference;
            const HalfBackend half;
            const auto check = [](const VulkanBackend& vulkan, const Backend& expecting, double tolerance) {
                const auto given = [&](const Tensor& tensor) { return *expecting.place(tensor); };
                double largest = 0.0;
                for (const std::size_t width : {1U, 5U, 64U}) {
                    for (const std::size_t heads : {1U, 2U, 12U}) {
                        for (const auto& [asking, asked] : {std::pair{1U, 1U}, std::pair{3U, 5U}, std::pair{70U, 67U}}) {
                            const std::size_t n = width * heads;
                            const Tensor queries = given(patternedTensor({asking, n}, 41));
                            const Tensor keys = given(patternedTensor({asked, n}, 42));
                            const Tensor values = given(patternedTensor({asked, n}, 43));
                            const Tensor bias = given(patternedTensor({heads, asking, asked}, 44));
                            const auto expected = elements(expecting.biasedAttention(queries, keys, values, bias));
                            const auto computed = fetched(vulkan, vulkan.biasedAttention(placed(vulkan, queries), placed(vulkan, keys), placed(vulkan, values), placed(vulkan, bias)));
                            Assertions::require(computed.size() == expected.size(), "an attention gives {} outputs", expected.size());
                            double magnitude = 0.0;
                            for (const float value : *values.floats()) {
                                magnitude = std::max(magnitude, std::abs(static_cast<double>(value)));
                            }
                            for (std::size_t i = 0; i < expected.size(); ++i) {
                                const double off = std::abs(static_cast<double>(computed[i]) - static_cast<double>(expected[i])) / magnitude;
                                Assertions::require(off <= tolerance, "{}: {} heads of {} columns, {} queries and {} keys: an output differs by {}", vulkan.device(), heads, width, asking, asked, off);
                                largest = widened(largest, off);
                            }
                        }
                    }
                }
                std::println("{}, {}: attention with a bias within {:.2e} of the largest value (tolerance {:.0e})", vulkan.device(), toString(vulkan.precision()), largest, tolerance);
                // The bias alone tells: products of nothing, and a bias that gives all the weight to one key, another for each head.
                const auto of = [](std::vector<std::size_t> shape, std::vector<float> numbers) { return Tensor::fromFloats(std::move(shape), std::move(numbers)).value(); };
                const Tensor nothing = placed(vulkan, of({2, 2}, {0.0F, 0.0F, 0.0F, 0.0F}));
                const auto told = fetched(vulkan, vulkan.biasedAttention(nothing, nothing, placed(vulkan, of({2, 2}, {1.0F, 2.0F, 3.0F, 4.0F})),
                                                                         placed(vulkan, of({2, 2, 2}, {500.0F, 0.0F, 0.0F, 500.0F, 0.0F, 500.0F, 500.0F, 0.0F}))));
                Assertions::assertTrue(told == std::vector<float>{1.0F, 4.0F, 3.0F, 2.0F}, "a number for each head, then each query, then each key");
                const std::uint64_t before = vulkan.activity().dispatches;
                Assertions::require(vulkan.attention(nothing, nothing, nothing, 1).has_value(), "an attention without a bias");
                const std::uint64_t without = vulkan.activity().dispatches - before;
                Assertions::require(vulkan.biasedAttention(nothing, nothing, nothing, placed(vulkan, of({1, 2, 2}, {0.0F, 0.0F, 0.0F, 0.0F}))).has_value(), "and one with");
                Assertions::assertEqual(2 * without + 1, vulkan.activity().dispatches - before);
                requireError(vulkan.biasedAttention(nothing, nothing, nothing, placed(vulkan, of({1, 2, 1}, {0.0F, 0.0F}))), ErrorCode::ShapeMismatch, "a bias of other keys");
                requireError(vulkan.biasedAttention(nothing, nothing, nothing, of({1, 2, 2}, {0.0F, 0.0F, 0.0F, 0.0F})), ErrorCode::InvalidArgument, "a bias that was not placed");
            };
            for (const auto& created : everyAdapter()) {
                check(*created, reference, VulkanBackend::attentionTolerance);
            }
            for (const auto& created : everyAdapter(ElementType::Float16)) {
                check(*created, half, VulkanBackend::halfAttentionTolerance);
            }
        })
        .Execute();
}};

const speclab::Register turnsPairsOnACard{"The Vulkan backend turns pairs within its stated tolerance, at both precisions", "compute,integration", [] {
    return speclab::Test("CMP-VKB-009")
        .Then("on every adapter each element is within its tolerance of the reference, or of the half-precision backend, for one group of columns and for several; what does not fit is refused", [] {
            const ReferenceBackend reference;
            const HalfBackend halfReference;
            for (const ElementType precision : {ElementType::Float32, ElementType::Float16}) {
                const bool half = precision == ElementType::Float16;
                const Backend& against = half ? static_cast<const Backend&>(halfReference) : reference;
                const double tolerance = half ? VulkanBackend::halfRoundingTolerance : VulkanBackend::turnTolerance;
                for (const auto& created : everyAdapter(precision)) {
                    const VulkanBackend& vulkan = *created;
                    double largest = 0.0;
                    for (const auto& [rows, columns, group] : {std::tuple{1U, 2U, 2U}, std::tuple{3U, 64U, 64U}, std::tuple{70U, 192U, 32U}}) {
                        const Tensor input = *against.place(patternedTensor({rows, columns}, 71, 3.0F));
                        const Tensor cosines = *against.place(patternedTensor({rows, group}, 72));
                        const Tensor sines = *against.place(patternedTensor({rows, group}, 73));
                        const auto expected = elements(against.turnPairs(input, cosines, sines));
                        const auto computed = fetched(vulkan, vulkan.turnPairs(placed(vulkan, input), placed(vulkan, cosines), placed(vulkan, sines)));
                        Assertions::require(computed.size() == expected.size(), "as many elements as were given");
                        for (std::size_t i = 0; i < expected.size(); ++i) {
                            const std::size_t at = (i / columns) * group + (i % columns) % group;
                            const double magnitude = std::abs(static_cast<double>((*input.floats())[i]) * static_cast<double>((*cosines.floats())[at])) +
                                                     std::abs(static_cast<double>((*input.floats())[i ^ 1U]) * static_cast<double>((*sines.floats())[at]));
                            const double difference = std::abs(static_cast<double>(computed[i]) - static_cast<double>(expected[i]));
                            Assertions::require(difference <= tolerance * magnitude + (half ? VulkanBackend::halfFloor : 1e-37), "{}: an element differs by {} for a magnitude of {}", vulkan.device(),
                                                difference, magnitude);
                            largest = std::max(largest, magnitude > 0.0 ? difference / magnitude : 0.0);
                        }
                    }
                    std::println("{}, {}: pairs turned within {:.2e} (tolerance {:.0e})", vulkan.device(), toString(precision), largest, tolerance);
                    const Tensor some = placed(vulkan, patternedTensor({2, 6}, 74));
                    requireError(vulkan.turnPairs(some, placed(vulkan, patternedTensor({2, 4}, 75)), placed(vulkan, patternedTensor({2, 4}, 76))), ErrorCode::ShapeMismatch, "six columns by groups of four");
                    requireError(vulkan.turnPairs(patternedTensor({2, 6}, 74), some, some), ErrorCode::InvalidArgument, "rows that were not placed");
                }
            }
        })
        .Execute();
}};

const speclab::Register yieldsTheCard{"A Vulkan backend that yields its card computes the same in short parts", "compute,integration", [] {
    return speclab::Test("CMP-VKB-010")
        .Then("on every adapter and at both precisions, a linear layer cut along a row of groups, one cut between rows of groups and an attention have the same bits whole and in parts, which are handed over one after the other; what is short is not cut", [] {
            const auto sameBits = [](const std::vector<float>& one, const std::vector<float>& other) {
                return one.size() == other.size() && std::ranges::equal(one, other, {}, [](float value) { return std::bit_cast<std::uint32_t>(value); }, [](float value) { return std::bit_cast<std::uint32_t>(value); });
            };
            for (const ElementType precision : {ElementType::Float32, ElementType::Float16}) {
                const std::array<std::shared_ptr<EventStream>, 2> events{std::make_shared<EventStream>(), std::make_shared<EventStream>()};
                const auto whole = everyAdapter(precision, VulkanBackend::Pace::Whole, events[0]);
                const auto yielding = everyAdapter(precision, VulkanBackend::Pace::Yielding, events[1]);
                Assertions::require(whole.size() == yielding.size(), "the same adapters open");
                for (std::size_t adapter = 0; adapter < whole.size(); ++adapter) {
                    Assertions::assertTrue(!whole[adapter]->yields() && yielding[adapter]->yields(), "each says how it computes");
                    // What an operation gives, and in how many batches.
                    const auto both = [&](std::string_view what, const auto& operation) {
                        std::array<std::vector<float>, 2> given;
                        std::array<std::uint64_t, 2> batches{};
                        std::array<std::uint64_t, 2> computed{}; // the elements its kernels said they computed
                        for (std::size_t which = 0; which < 2; ++which) {
                            const VulkanBackend& vulkan = which == 0 ? *whole[adapter] : *yielding[adapter];
                            const std::uint64_t before = vulkan.activity().submissions;
                            const std::uint64_t published = events[which]->published();
                            given[which] = fetched(vulkan, operation(vulkan));
                            batches[which] = vulkan.activity().submissions - before;
                            for (const Event& event : events[which]->from(published)) {
                                computed[which] += event.kind == EventKind::Kernel ? event.count : 0;
                            }
                        }
                        Assertions::require(computed[0] == computed[1] && computed[0] >= given[0].size(), "{}: the parts of {} are said to be as many elements as the whole: {} and {}",
                                            whole[adapter]->device(), what, computed[1], computed[0]);
                        Assertions::require(sameBits(given[0], given[1]), "{}: {} has the same bits in parts", whole[adapter]->device(), what);
                        return batches;
                    };
                    // 600 rows of 512 outputs from 512 inputs: 157 million multiplications, in one row of groups.
                    const auto wide = both("a wide linear layer", [](const VulkanBackend& vulkan) {
                        return vulkan.linear(placed(vulkan, patternedTensor({600, 512}, 81)), placed(vulkan, patternedTensor({512, 512}, 82)), placed(vulkan, patternedTensor({512}, 83)));
                    });
                    Assertions::assertTrue(wide[1] >= wide[0] + 2, std::format("three parts at least: {} batches against {}", wide[1], wide[0]));
                    // Ten million outputs from 8 inputs: 80 million, in several rows of groups.
                    const auto tall = both("a long linear layer", [](const VulkanBackend& vulkan) {
                        return vulkan.linear(placed(vulkan, patternedTensor({20000, 8}, 84)), placed(vulkan, patternedTensor({500, 8}, 85)), placed(vulkan, patternedTensor({500}, 86)));
                    });
                    Assertions::assertTrue(tall[1] >= tall[0] + 1, std::format("two parts at least: {} batches against {}", tall[1], tall[0]));
                    const auto attended = both("an attention", [](const VulkanBackend& vulkan) {
                        return vulkan.attention(placed(vulkan, patternedTensor({640, 256}, 87)), placed(vulkan, patternedTensor({700, 256}, 88)), placed(vulkan, patternedTensor({700, 256}, 89)), 4);
                    });
                    Assertions::assertTrue(attended[1] >= attended[0] + 2, std::format("its products and its sums are cut: {} batches against {}", attended[1], attended[0]));
                    const auto biased = both("an attention with a bias", [](const VulkanBackend& vulkan) {
                        return vulkan.biasedAttention(placed(vulkan, patternedTensor({640, 256}, 87)), placed(vulkan, patternedTensor({700, 256}, 88)), placed(vulkan, patternedTensor({700, 256}, 89)),
                                                      placed(vulkan, patternedTensor({4, 640, 700}, 93)));
                    });
                    Assertions::assertTrue(biased[1] >= biased[0] + 2, std::format("and with a bias: {} batches against {}", biased[1], biased[0]));
                    const auto brief = both("a short linear layer", [](const VulkanBackend& vulkan) {
                        return vulkan.linear(placed(vulkan, patternedTensor({7, 65}, 90)), placed(vulkan, patternedTensor({5, 65}, 91)), placed(vulkan, patternedTensor({5}, 92)));
                    });
                    Assertions::assertEqual(brief[0], brief[1]);
                }
            }
        })
        .Execute();
}};

const speclab::Register aBatchThatWasNotDone{"A batch the driver says is done and that was not is an error, and nothing of it is used", "compute,integration", [] {
    return speclab::Test("CMP-VKB-012")
        .Then("on every adapter, whole and in parts, what was asked in a batch that was dropped is refused when it is fetched, used by another operation or drawn; what was there before is still good, and the same asked again gives the same bits as before", [] {
            for (const VulkanBackend::Pace pace : {VulkanBackend::Pace::Whole, VulkanBackend::Pace::Yielding}) {
                for (const auto& adapter : everyAdapter(ElementType::Float32, pace)) {
                    const VulkanBackend& vulkan = *adapter;
                    vulkan.forgetNextBatch();
                    requireError(vulkan.fetch(placed(vulkan, patternedTensor({6, 6}, 100))), ErrorCode::Io, "to fetch from the first batch of all, dropped");
                    const Tensor before = placed(vulkan, patternedTensor({6, 6}, 101));
                    const std::vector<float> expected = fetched(vulkan, vulkan.add(before, before));

                    const Tensor neverPlaced = placed(vulkan, patternedTensor({6, 6}, 102));
                    const auto neverComputed = vulkan.add(before, neverPlaced);
                    Assertions::require(neverComputed.has_value(), "an operation is only recorded: nothing is known of it yet");
                    vulkan.forgetNextBatch();
                    const auto lost = vulkan.fetch(*neverComputed);
                    requireError(lost, ErrorCode::Io, "to fetch from a batch that was dropped");
                    Assertions::require(lost.error().message.contains("reset"), "the reason is said: {}", lost.error().message);

                    requireError(vulkan.fetch(*neverComputed), ErrorCode::Io, "to fetch it again, in a batch that is done");
                    requireError(vulkan.gelu(*neverComputed), ErrorCode::Io, "to compute from it");
                    requireError(vulkan.add(before, neverPlaced), ErrorCode::Io, "to compute from what was to be placed");
                    Assertions::assertTrue(!vulkan.drawToHost(*neverComputed, 12, 12).has_value(), "to draw it");

                    Assertions::assertTrue(fetched(vulkan, vulkan.add(before, before)) == expected, "what was computed on before still gives the same");

                    vulkan.forgetNextBatch();
                    Assertions::assertTrue(!vulkan.drawToHost(before, 12, 12).has_value(), "a drawing that was dropped is not given");
                    Assertions::assertTrue(vulkan.drawToHost(before, 12, 12).has_value(), "and the next one is");
                }
            }
        })
        .Execute();
}};

} // namespace
