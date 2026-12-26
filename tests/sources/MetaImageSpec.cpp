// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/sources
// Role: scenarios for worldbolt.sources.metaimage. Every file is built here, a header of text and
//       elements byte by byte, from the layout of the format: no file of real data is used or
//       needed.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.metaimage;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

/// Writes a file: a header of text, then elements.
void write(const std::filesystem::path& path, std::string_view header, std::span<const std::uint8_t> elements = {}) {
    std::ofstream file{path, std::ios::binary};
    file.write(header.data(), static_cast<std::streamsize>(header.size()));
    file.write(reinterpret_cast<const char*>(elements.data()), static_cast<std::streamsize>(elements.size()));
    Assertions::require(file.good(), "the test file must be written");
}

/// Integers of `size` bytes, in one byte order.
std::vector<std::uint8_t> integers(std::initializer_list<std::int64_t> values, std::size_t size, bool bigEndian = false) {
    std::vector<std::uint8_t> bytes;
    for (const std::int64_t value : values) {
        for (std::size_t i = 0; i < size; ++i) {
            bytes.push_back(static_cast<std::uint8_t>(static_cast<std::uint64_t>(value) >> (8 * (bigEndian ? size - 1 - i : i))));
        }
    }
    return bytes;
}

std::vector<float> pixelsOf(Source& source) {
    const auto frame = source.next();
    Assertions::require(frame.has_value(), "the source must give a frame: {}", frame ? "" : frame.error().message);
    return {frame->pixels().begin(), frame->pixels().end()};
}

const std::string sequenceHeader =
    "ObjectType = Image\nNDims = 3\nDimSize = 4 2 3\nElementType = MET_USHORT\nBinaryData = True\nBinaryDataByteOrderMSB = False\nCompressedData = False\n"
    "ElementSpacing = 0.2 0.2 1\nElementDataFile = LOCAL\n";

const speclab::Register readsFrames{"A MetaImage file is read frame by frame, its values shown between the smallest and the largest", "sources,unit", [] {
    return speclab::Test("SRC-MHA-001")
        .Then("a sequence of three frames gives three frames of its geometry, each value where the range of the file puts it, in either byte order; a file of two dimensions is one frame; a window replaces the range; and the stream says what it is", [] {
            const TempFile file{"sequence.mha"};
            // Three frames of 4 x 2: values from 100 to 2400 in steps of 100. The range of the file is 100 to 2400.
            const std::initializer_list<std::int64_t> values{100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400};
            write(file.path(), sequenceHeader, integers(values, 2));
            auto source = MetaImageSource::open(file.path(), {.modality = Modality::Ultrasound});
            Assertions::require(source.has_value(), "the file must open: {}", source ? "" : source.error().message);
            const StreamDescription& stream = (*source)->description();
            Assertions::assertTrue(stream.geometry == FrameGeometry{4, 2} && stream.modality == Modality::Ultrasound && stream.origin == Provenance::Real &&
                                       stream.provenance == Provenance::Real && stream.framesPerSecond == 0.0 && stream.metresPerColumn == 0.0 &&
                                       stream.name.starts_with("MetaImage, frames as stored"),
                                   "the stream says its geometry, what the user said of it, and nothing of a rate or of what a column covers");
            Assertions::assertEqual(3U, (*source)->frameCount());
            Assertions::assertTrue((*source)->window() == std::pair{100.0, 2400.0}, "the window is the range of the file");
            for (std::uint64_t index = 0; index < 3; ++index) {
                const auto frame = (*source)->next();
                Assertions::require(frame.has_value(), "frame {} must be given", index);
                Assertions::assertTrue(frame->sequence() == index && frame->time() == Timestamp{std::chrono::seconds{static_cast<std::int64_t>(index)}},
                                       "a frame has its rank, and the time of its rank at one frame a second");
                for (std::size_t i = 0; i < 8; ++i) {
                    const double value = 100.0 * static_cast<double>(index * 8 + i + 1);
                    Assertions::assertNear((value - 100.0) / 2300.0, static_cast<double>(frame->pixels()[i]), 1e-6, "a value is where the range puts it");
                }
            }
            const auto ended = (*source)->next();
            Assertions::require(!ended.has_value() && ended.error().code == ErrorCode::EndOfStream, "after its last frame the stream ends");

            // The other byte order, said by either of the two keys that say it; and a window.
            for (const std::string_view key : {"BinaryDataByteOrderMSB", "ElementByteOrderMSB"}) {
                const TempFile swapped{"swapped.mha"};
                write(swapped.path(), std::format("NDims = 3\nDimSize = 4 2 3\nElementType = MET_USHORT\n{} = True\nElementDataFile = LOCAL\n", key), integers(values, 2, true));
                auto other = MetaImageSource::open(swapped.path(), {.window = std::pair{0.0, 4800.0}});
                Assertions::require(other.has_value(), "the big-endian file must open");
                const std::vector<float> first = pixelsOf(**other);
                Assertions::assertNear(100.0 / 4800.0, static_cast<double>(first[0]), 1e-6, "the first value, in the window that was asked");
                Assertions::assertNear(800.0 / 4800.0, static_cast<double>(first[7]), 1e-6, "and the last of the frame");
            }
            // Two dimensions: one frame. Lines that end with a carriage return, spaces, and lines the reader ignores.
            const TempFile single{"single.mha"};
            write(single.path(),
                  "ObjectType = Image\r\nNDims = 2\r\n  DimSize  =  2 \t  2 \r\nElementType = MET_UCHAR\r\nUltrasoundImageOrientation = MF\r\n"
                  "Seq_Frame0000_ProbeToTrackerTransform = 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\r\nAnyOtherKey = any = value\r\n\r\nElementDataFile = LOCAL\r\n",
                  integers({0, 51, 102, 255}, 1));
            auto one = MetaImageSource::open(single.path());
            Assertions::require(one.has_value(), "a file of two dimensions must open: {}", one ? "" : one.error().message);
            Assertions::assertEqual(1U, (*one)->frameCount());
            const std::vector<float> only = pixelsOf(**one);
            Assertions::assertTrue(only[0] == 0.0F && only[3] == 1.0F, "black and white are the smallest and the largest");
            Assertions::assertNear(0.2, static_cast<double>(only[1]), 1e-6, "51 of 255");
            Assertions::assertNear(0.4, static_cast<double>(only[2]), 1e-6, "102 of 255");
            Assertions::assertTrue(!(*one)->next().has_value(), "and no second frame");
        })
        .Execute();
}};

const speclab::Register readsCompressed{"A compressed MetaImage file gives the frames of the same file that is not", "sources,unit", [] {
    return speclab::Test("SRC-MHA-004")
        .Then("with its size declared or not, and with a window or without, its frames and its range are those of the file it was made from; damaged, longer or shorter than it declares, it is refused when it is opened", [] {
            const std::initializer_list<std::int64_t> values{100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400};
            // The same 48 bytes, compressed by zlib 1.3.2.
            const std::vector<std::uint8_t> stream{0x78, 0xDA, 0x4B, 0x61, 0x38, 0xC1, 0xA0, 0xC3, 0x38, 0x81, 0xF1, 0x0B, 0x63, 0x04, 0xD3, 0x1E, 0x26, 0x05, 0xE6, 0x16, 0xE6, 0x17, 0xCC, 0x3E, 0x2C, 0x1B, 0x58, 0x44, 0x58, 0x2B, 0x58, 0xEF, 0xB0, 0x3A, 0xB0, 0x2D, 0x61, 0xE3, 0x60, 0xCF, 0x61, 0xBF, 0xC0, 0x6E, 0xC2, 0x31, 0x83, 0xE3, 0x0F, 0x47, 0x02, 0x27, 0x00, 0x37, 0xD4, 0x0C, 0x9A};
            const TempFile plain{"plain.mha"};
            write(plain.path(), sequenceHeader, integers(values, 2));
            const auto headerOf = [](std::string_view frames, std::string_view more) {
                return std::format("ObjectType = Image\nNDims = 3\nDimSize = 4 2 {}\nElementType = MET_USHORT\nBinaryData = True\nCompressedData = True\n{}ElementDataFile = LOCAL\n", frames, more);
            };
            for (const bool sized : {true, false}) {
                for (const bool windowed : {true, false}) {
                    const TempFile file{"compressed.mha"};
                    std::vector<std::uint8_t> stored = stream;
                    if (sized) {
                        stored.insert(stored.end(), {1, 2, 3}); // what follows the size that is declared is not of the elements
                    }
                    write(file.path(), headerOf("3", sized ? std::format("CompressedDataSize = {}\n", stream.size()) : ""), stored);
                    const MetaImageOptions options{.window = windowed ? std::optional{std::pair{0.0, 3000.0}} : std::nullopt};
                    auto expected = MetaImageSource::open(plain.path(), options);
                    auto source = MetaImageSource::open(file.path(), options);
                    Assertions::require(expected.has_value() && source.has_value(), "both files must open: {}", source ? "" : source.error().message);
                    Assertions::assertTrue((*source)->window() == (*expected)->window() && (*source)->frameCount() == 3U, "the range and the frames are the same");
                    for (int frame = 0; frame < 3; ++frame) {
                        Assertions::assertTrue(pixelsOf(**source) == pixelsOf(**expected), "and so are its pixels");
                    }
                    const auto ended = (*source)->next();
                    Assertions::require(!ended.has_value() && ended.error().code == ErrorCode::EndOfStream, "after its last frame the stream ends");
                }
            }
            const auto refused = [&](std::string_view frames, const std::vector<std::uint8_t>& stored, std::string_view said) {
                for (const bool windowed : {true, false}) {
                    const TempFile file{"damaged.mha"};
                    write(file.path(), headerOf(frames, ""), stored);
                    const auto source = MetaImageSource::open(file.path(), {.window = windowed ? std::optional{std::pair{0.0, 3000.0}} : std::nullopt});
                    Assertions::require(!source.has_value() && source.error().code == ErrorCode::Format && source.error().message.contains(said) && source.error().message.contains("damaged.mha"),
                                        "it is refused with '{}': {}", said, source ? "opened" : source.error().message);
                }
            };
            refused("2", stream, "holds more than what was declared");
            refused("4", stream, "ends before what was declared");
            std::vector<std::uint8_t> wrongSum = stream;
            wrongSum.back() ^= 1U;
            refused("3", wrongSum, "its sum is not that of what it holds");
            refused("3", {stream.begin(), stream.end() - 6}, "ends");
        })
        .Execute();
}};

const speclab::Register readsEveryType{"A MetaImage file is read in each of the element types the reader accepts", "sources,unit", [] {
    return speclab::Test("SRC-MHA-002")
        .Then("signed and unsigned integers of 8, 16 and 32 bits and floats of 32 and 64 bits give their values; what is not a number is shown black; a file of one value is shown black", [] {
            const auto opened = [](std::string_view type, std::span<const std::uint8_t> elements, std::size_t count) {
                const TempFile file{"typed.mha"};
                write(file.path(), std::format("NDims = 2\nDimSize = {} 1\nElementType = {}\nElementDataFile = LOCAL\n", count, type), elements);
                auto source = MetaImageSource::open(file.path(), {.window = std::pair{-1000.0, 1000.0}});
                Assertions::require(source.has_value(), "a file of {} must open: {}", type, source ? "" : source.error().message);
                return pixelsOf(**source);
            };
            const auto shown = [](double value) { return (value + 1000.0) / 2000.0; };
            const auto near = [&](const std::vector<float>& pixels, std::initializer_list<double> values, std::string_view type) {
                std::size_t i = 0;
                for (const double value : values) {
                    Assertions::assertNear(shown(value), static_cast<double>(pixels[i++]), 1e-6, std::format("{} gives {}", type, value));
                }
            };
            near(opened("MET_UCHAR", integers({0, 200, 255}, 1), 3), {0.0, 200.0, 255.0}, "MET_UCHAR");
            near(opened("MET_CHAR", integers({-128, -1, 127}, 1), 3), {-128.0, -1.0, 127.0}, "MET_CHAR");
            near(opened("MET_USHORT", integers({0, 999, 40000}, 2), 3), {0.0, 999.0, 1000.0}, "MET_USHORT, the last above the window");
            near(opened("MET_SHORT", integers({-1000, -1, 500}, 2), 3), {-1000.0, -1.0, 500.0}, "MET_SHORT");
            near(opened("MET_UINT", integers({0, 750, 4000000000LL}, 4), 3), {0.0, 750.0, 1000.0}, "MET_UINT, the last above the window");
            near(opened("MET_INT", integers({-2000000000LL, -250, 250}, 4), 3), {-1000.0, -250.0, 250.0}, "MET_INT, the first below the window");
            std::vector<std::uint8_t> floats;
            for (const float value : {-500.5F, 0.25F, std::numeric_limits<float>::quiet_NaN()}) {
                const auto bits = std::bit_cast<std::uint32_t>(value);
                for (std::size_t i = 0; i < 4; ++i) {
                    floats.push_back(static_cast<std::uint8_t>(bits >> (8 * i)));
                }
            }
            const std::vector<float> ofFloats = opened("MET_FLOAT", floats, 3);
            near(ofFloats, {-500.5, 0.25}, "MET_FLOAT");
            Assertions::assertEqual(0.0F, ofFloats[2]);
            std::vector<std::uint8_t> doubles;
            for (const double value : {-999.0, 123.456}) {
                const auto bits = std::bit_cast<std::uint64_t>(value);
                for (std::size_t i = 0; i < 8; ++i) {
                    doubles.push_back(static_cast<std::uint8_t>(bits >> (8 * i)));
                }
            }
            near(opened("MET_DOUBLE", doubles, 2), {-999.0, 123.456}, "MET_DOUBLE");

            // One value in the whole file: its range divides by nothing, and it is shown black.
            const TempFile flat{"flat.mha"};
            write(flat.path(), "NDims = 2\nDimSize = 2 2\nElementType = MET_SHORT\nElementDataFile = LOCAL\n", integers({7, 7, 7, 7}, 2));
            auto source = MetaImageSource::open(flat.path());
            Assertions::require(source.has_value(), "a file of one value must open");
            Assertions::assertTrue(std::ranges::all_of(pixelsOf(**source), [](float pixel) { return pixel == 0.0F; }), "a file of one value is shown black");
            // A value so large that adding one to it changes nothing: its range still divides, and it is black, not what is not a number.
            std::vector<std::uint8_t> huge;
            for (int element = 0; element < 2; ++element) {
                const auto bits = std::bit_cast<std::uint64_t>(1e20);
                for (std::size_t i = 0; i < 8; ++i) {
                    huge.push_back(static_cast<std::uint8_t>(bits >> (8 * i)));
                }
            }
            const TempFile large{"large.mha"};
            write(large.path(), "NDims = 2\nDimSize = 2 1\nElementType = MET_DOUBLE\nElementDataFile = LOCAL\n", huge);
            auto ofLarge = MetaImageSource::open(large.path());
            Assertions::require(ofLarge.has_value(), "a file of one large value must open");
            Assertions::assertTrue((*ofLarge)->window().first < (*ofLarge)->window().second, "its window has a span");
            Assertions::assertTrue(std::ranges::all_of(pixelsOf(**ofLarge), [](float pixel) { return pixel == 0.0F; }), "one large value is shown black too");
            // The largest and the smallest values a 64-bit float has, and nothing between: a range whose span is more than
            // a 64-bit float holds. Black, the middle and white are where they should be. And one value, the largest: black.
            const auto doublesOf = [](std::initializer_list<double> numbers) {
                std::vector<std::uint8_t> bytes;
                for (const double number : numbers) {
                    const auto bits = std::bit_cast<std::uint64_t>(number);
                    for (std::size_t i = 0; i < 8; ++i) {
                        bytes.push_back(static_cast<std::uint8_t>(bits >> (8 * i)));
                    }
                }
                return bytes;
            };
            const double most = std::numeric_limits<double>::max();
            const TempFile wide{"wide.mha"};
            write(wide.path(), "NDims = 2\nDimSize = 3 1\nElementType = MET_DOUBLE\nElementDataFile = LOCAL\n", doublesOf({-most, 0.0, most}));
            auto ofWide = MetaImageSource::open(wide.path());
            Assertions::require(ofWide.has_value(), "a file of the widest range must open");
            Assertions::assertTrue(pixelsOf(**ofWide) == std::vector<float>{0.0F, 0.5F, 1.0F}, "the widest range there is still has its black, its middle and its white");
            const TempFile top{"top.mha"};
            write(top.path(), "NDims = 2\nDimSize = 2 1\nElementType = MET_DOUBLE\nElementDataFile = LOCAL\n", doublesOf({most, most}));
            auto ofTop = MetaImageSource::open(top.path());
            Assertions::require(ofTop.has_value(), "a file of the largest value must open");
            Assertions::assertTrue(std::isfinite((*ofTop)->window().first) && std::isfinite((*ofTop)->window().second) && (*ofTop)->window().first < (*ofTop)->window().second &&
                                       std::ranges::all_of(pixelsOf(**ofTop), [](float pixel) { return pixel == 0.0F; }),
                                   "one value, the largest there is, is black under a window that is finite");
        })
        .Execute();
}};

const speclab::Register refusesWhatItDoesNotRead{"A MetaImage file the reader does not read is refused with the reason", "sources,unit", [] {
    return speclab::Test("SRC-MHA-003")
        .Then("compressed elements, elements in another file, several channels, elements as text, other dimensions and types are unsupported; a header that contradicts itself, is not text or does not end, and a file shorter than it declares, are not of the format", [] {
            const auto refused = [](std::string_view header, ErrorCode code, std::string_view said, std::span<const std::uint8_t> elements = {}) {
                const TempFile file{"refused.mha"};
                write(file.path(), header, elements);
                const auto source = MetaImageSource::open(file.path());
                Assertions::require(!source.has_value(), "a file whose header is '{}' must be refused", header.substr(0, 60));
                Assertions::require(source.error().code == code && source.error().message.contains(said) && source.error().message.contains("refused.mha"),
                                    "it is refused as '{}' with '{}', not as '{}' with '{}'", toString(code), said, toString(source.error().code), source.error().message);
            };
            const std::vector<std::uint8_t> eight(8, 0);
            const std::string sound = "NDims = 2\nDimSize = 4 2\nElementType = MET_UCHAR\n";
            refused(sound + "CompressedData = True\nElementDataFile = LOCAL\n", ErrorCode::Format, "compressed stream is damaged", eight);
            refused(sound + "CompressedData = True\nElementDataFile = LOCAL\n", ErrorCode::Unsupported, "gzip", std::vector<std::uint8_t>{0x1F, 0x8B, 8, 0});
            refused(sound + "CompressedData = True\nCompressedDataSize = 9\nElementDataFile = LOCAL\n", ErrorCode::Format, "shorter than the compressed elements it declares", eight);
            refused(sound + "CompressedData = True\nCompressedDataSize = nine\nElementDataFile = LOCAL\n", ErrorCode::Format, "'nine' bytes", eight);
            // Eight bytes cannot stand for four thousand million: refused before a byte is held for them.
            refused("NDims = 3\nDimSize = 4096 4096 256\nElementType = MET_UCHAR\nCompressedData = True\nElementDataFile = LOCAL\n", ErrorCode::Format, "shorter than the frames it declares", eight);
            refused(sound + "ElementDataFile = sequence.raw\n", ErrorCode::Unsupported, "another file");
            refused(sound + "ElementNumberOfChannels = 3\nElementDataFile = LOCAL\n", ErrorCode::Unsupported, "3 channels", eight);
            refused(sound + "BinaryData = False\nElementDataFile = LOCAL\n", ErrorCode::Unsupported, "as text", eight);
            refused(sound + "HeaderSize = 1024\nElementDataFile = LOCAL\n", ErrorCode::Unsupported, "header size", eight);
            refused("NDims = 4\nDimSize = 4 2 1 1\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n", ErrorCode::Unsupported, "dimensions", eight);
            refused("NDims = 2\nDimSize = 4 2\nElementType = MET_LONG_LONG\nElementDataFile = LOCAL\n", ErrorCode::Unsupported, "MET_LONG_LONG", eight);
            refused("ObjectType = Tube\n" + sound + "ElementDataFile = LOCAL\n", ErrorCode::Unsupported, "not an image", eight);

            refused("NDims = 2\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n", ErrorCode::Format, "does not declare", eight);
            refused("NDims = 2\nDimSize = 4 2\nElementDataFile = LOCAL\n", ErrorCode::Format, "does not declare", eight);
            refused("DimSize = 4 2\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n", ErrorCode::Format, "does not declare", eight);
            refused("NDims = 3\nDimSize = 4 2\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n", ErrorCode::Format, "3 dimensions and the sizes of 2", eight);
            refused("NDims = 2\nDimSize = 4 0\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n", ErrorCode::Format, "a dimension of '0'", eight);
            refused("NDims = 2\nDimSize = 4 two\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n", ErrorCode::Format, "a dimension of 'two'", eight);
            refused(sound + "ElementDataFile = LOCAL\n", ErrorCode::Format, "shorter than the frames it declares", std::vector<std::uint8_t>(7, 0));
            refused("NDims = 3\nDimSize = 4 2 3\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n", ErrorCode::Format, "shorter than the frames it declares", std::vector<std::uint8_t>(23, 0));
            refused(sound, ErrorCode::Format, "ends before its header says where its elements are");
            refused("", ErrorCode::Format, "ends before its header");
            refused(sound + "this line has no equals sign\nElementDataFile = LOCAL\n", ErrorCode::Format, "has no '='", eight);
            refused(std::string{"NDims = 2\nDim\0Size = 4 2\n", 24}, ErrorCode::Format, "is not text");
            // A header that never ends: it is not read past what a header can be.
            std::string endless;
            for (std::size_t line = 0; line < 70000; ++line) {
                endless += "Comment = filling\n";
            }
            refused(endless, ErrorCode::Format, "longer than a MetaImage header");

            const auto missing = MetaImageSource::open("/nonexistent/file.mha");
            Assertions::require(!missing.has_value() && missing.error().code == ErrorCode::Io, "a file that does not exist cannot be opened");
            const TempFile file{"sound.mha"};
            write(file.path(), sound + "ElementDataFile = LOCAL\n", eight);
            Assertions::assertTrue(MetaImageSource::open(file.path()).has_value(), "the sound file opens");
            Assertions::assertTrue(!MetaImageSource::open(file.path(), {.origin = Provenance::Replayed}).has_value(), "its origin cannot be 'replayed'");
            Assertions::assertTrue(!MetaImageSource::open(file.path(), {.window = std::pair{5.0, 5.0}}).has_value(), "a window needs a low value below its high value");
            Assertions::assertTrue(MetaImageSource::open(file.path(), {.origin = Provenance::Synthetic})->get()->description().origin == Provenance::Synthetic,
                                   "what the data is, is what the user says");
        })
        .Execute();
}};

} // namespace
