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


/// A turn by three angles, as three rows of three.
std::array<double, 9> turn(double a, double b, double c) {
    const double ca = std::cos(a), sa = std::sin(a), cb = std::cos(b), sb = std::sin(b), cc = std::cos(c), sc = std::sin(c);
    return {ca * cb, ca * sb * sc - sa * cc, ca * sb * cc + sa * sc, sa * cb, sa * sb * sc + ca * cc, sa * sb * cc - ca * sc, -sb, cb * sc, cb * cc};
}

std::array<double, 3> turned(const std::array<double, 9>& by, const std::array<double, 3>& v) {
    return {by[0] * v[0] + by[1] * v[1] + by[2] * v[2], by[3] * v[0] + by[4] * v[1] + by[5] * v[2], by[6] * v[0] + by[7] * v[1] + by[8] * v[2]};
}

constexpr int trackedFrames = 12;

/// The header of a tracked sequence whose probe, turned any way, moves in the frame of its image at a constant speed in
/// each direction (millimetres a second), and the calibration that goes with it. Frames are not evenly spaced in time.
struct Tracked {
    ProbeCalibration calibration;
    std::vector<double> seconds;
    std::string header;
};

Tracked trackedAt(const std::array<double, 3>& speed, double delay, const std::array<double, 9>& probe, std::string_view tool = "Probe") {
    Tracked made;
    const std::array<double, 9> image = turn(0.4, -0.7, 1.1); // of the image in the tool
    constexpr double column = 0.25;
    constexpr double row = 0.5;
    made.calibration = {.tool = std::string{tool}, .pixelToTool = {column * image[0], row * image[1], 0.0, -60.0, column * image[3], row * image[4], 0.0, 12.0, column * image[6], row * image[7], 0.0, 5.0},
                        .delaySeconds = delay};
    made.header = std::format("ObjectType = Image\nNDims = 3\nDimSize = 4 2 {}\nElementType = MET_UCHAR\nBinaryData = True\n", trackedFrames);
    const std::array<double, 3> velocity = turned(probe, turned(image, speed)); // in the frame of the tracker
    for (int frame = 0; frame < trackedFrames; ++frame) {
        const double seconds = 100.0 + 0.1 * frame + (frame % 3 == 1 ? 0.03 : 0.0);
        made.seconds.push_back(seconds);
        const double since = seconds - 100.0;
        made.header += std::format("Seq_Frame{0:04}_{1}ToTrackerTransform = {2} {3} {4} {5} {6} {7} {8} {9} {10} {11} {12} {13} 0 0 0 1 \n", frame, tool, probe[0], probe[1], probe[2],
                                   300.0 + velocity[0] * since, probe[3], probe[4], probe[5], -40.0 + velocity[1] * since, probe[6], probe[7], probe[8], 7.0 + velocity[2] * since);
        made.header += std::format("Seq_Frame{0:04}_{1}ToTrackerTransformStatus = OK\nSeq_Frame{0:04}_StylusToTrackerTransform = -nan(ind) 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1\n"
                                   "Seq_Frame{0:04}_StylusToTrackerTransformStatus = MISSING\nSeq_Frame{0:04}_Timestamp = {2}\n", frame, tool, seconds);
    }
    made.header += "ElementDataFile = LOCAL\n";
    return made;
}

std::vector<std::uint8_t> trackedElements() {
    std::vector<std::uint8_t> elements(4 * 2 * trackedFrames);
    std::ranges::iota(elements, std::uint8_t{0});
    return elements;
}

const speclab::Register followsTheProbe{"A tracked sequence tells how far its probe went along its image, once the probe is calibrated", "sources,unit", [] {
    return speclab::Test("SRC-MHA-005")
        .Then("whatever way the probe is turned, the motion told is the part of its travel along the rows of the image, over the time between two frames and as late as the calibration says; what it went in depth and out of the plane is measured apart; a column has the width of the calibration; and without a calibration nothing is told", [] {
            const TempFile file{"tracked.mha"};
            for (const auto& [a, b, c] : {std::tuple{0.0, 0.0, 0.0}, std::tuple{2.1, -0.3, 0.8}, std::tuple{-1.2, 1.4, 3.0}}) {
                for (const double delay : {0.0, 0.05, 0.2, -0.15}) {
                    const Tracked tracked = trackedAt({12.0, -3.0, 7.0}, delay, turn(a, b, c));
                    write(file.path(), tracked.header, trackedElements());
                    auto source = MetaImageSource::open(file.path(), {.modality = Modality::Ultrasound, .calibration = tracked.calibration});
                    Assertions::require(source.has_value(), "the sequence must open: {}", source ? "" : source.error().message);
                    Assertions::assertNear(0.25e-3, (*source)->description().metresPerColumn, 1e-12, "what a column covers");
                    // The frames whose pose was taken, and no other.
                    std::vector<std::size_t> kept;
                    for (std::size_t i = 0; i < tracked.seconds.size(); ++i) {
                        if (tracked.seconds[i] + delay >= tracked.seconds.front() && tracked.seconds[i] + delay <= tracked.seconds.back()) {
                            kept.push_back(i);
                        }
                    }
                    Assertions::assertEqual(kept.size(), static_cast<std::size_t>((*source)->frameCount()));
                    Assertions::assertEqual(tracked.seconds.size() - kept.size(), static_cast<std::size_t>((*source)->framesWithoutPose()));
                    Assertions::assertTrue((*source)->carriesActions() && !(*source)->actionOfLast(), "nothing is told before the first frame");
                    double elapsed = 0.0;
                    for (std::size_t i = 0; i < kept.size(); ++i) {
                        const auto frame = (*source)->next();
                        Assertions::require(frame.has_value(), "frame {} must be read", i);
                        Assertions::assertEqual(static_cast<std::uint64_t>(i), frame->sequence());
                        Assertions::assertNear(static_cast<float>(kept[i] * 8) / 95.0F, frame->pixels()[0], 1e-6F, "it is the frame of the file whose pose was taken");
                        const double apart = i == 0 ? 0.0 : tracked.seconds[kept[i]] - tracked.seconds[kept[i - 1]];
                        elapsed += apart;
                        Assertions::assertNear(elapsed, std::chrono::duration<double>(frame->time()).count(), 1e-6, "its time is the one the file states");
                        const auto action = (*source)->actionOfLast();
                        Assertions::require(action.has_value(), "frame {} comes with a motion", i);
                        Assertions::assertNear(0.012 * apart, action->probeLateralMetres, 1e-9, "the motion told is the travel along the rows");
                    }
                    Assertions::assertTrue((*source)->next().error().code == ErrorCode::EndOfStream, "and the stream ends there");
                    const double mean = elapsed / static_cast<double>(kept.size() - 1);
                    Assertions::assertNear(0.012 * mean, (*source)->travel().across, 1e-9, "the travel across");
                    Assertions::assertNear(0.003 * mean, (*source)->travel().inDepth, 1e-9, "the travel in depth");
                    Assertions::assertNear(0.007 * mean, (*source)->travel().outOfPlane, 1e-9, "the travel out of the plane");
                }
            }
            // A probe that turns evenly about the origin of its tool, which stays where it is: the image, 60 mm away, goes round it, and
            // between two poses too. Half a radian a second, the poses taken between two frames.
            {
                const Tracked still = trackedAt({0.0, 0.0, 0.0}, 0.05, turn(0.0, 0.0, 0.0));
                std::string header = still.header;
                const auto turnedAt = [&](double seconds) { return turn(0.5 * (seconds - 100.0), 0.0, 0.0); };
                for (std::size_t i = 0; i < still.seconds.size(); ++i) {
                    const auto by = turnedAt(still.seconds[i]);
                    const std::size_t at = header.find(std::format("Seq_Frame{:04}_ProbeToTrackerTransform = ", i));
                    header.replace(at, header.find('\n', at) - at,
                                   std::format("Seq_Frame{:04}_ProbeToTrackerTransform = {} {} {} 300 {} {} {} -40 {} {} {} 7 0 0 0 1", i, by[0], by[1], by[2], by[3], by[4], by[5], by[6], by[7], by[8]));
                }
                write(file.path(), header, trackedElements());
                auto source = MetaImageSource::open(file.path(), {.calibration = still.calibration});
                Assertions::require(source.has_value() && (*source)->next().has_value(), "a probe that turns is followed: {}", source ? "" : source.error().message);
                const auto& m = still.calibration.pixelToTool;
                const std::array<double, 3> centre{m[0] * 1.5 + m[1] * 0.5 + m[3], m[4] * 1.5 + m[5] * 0.5 + m[7], m[8] * 1.5 + m[9] * 0.5 + m[11]}; // of an image of 4 by 2
                for (std::size_t i = 1; i < (*source)->frameCount(); ++i) {
                    Assertions::require((*source)->next().has_value(), "frame {} must be read", i);
                    const auto from = turned(turnedAt(still.seconds[i - 1] + 0.05), centre);
                    const auto to = turned(turnedAt(still.seconds[i] + 0.05), centre);
                    const auto along = turned(turnedAt(still.seconds[i - 1] + 0.05), {m[0] / 0.25, m[4] / 0.25, m[8] / 0.25});
                    const double expected = ((to[0] - from[0]) * along[0] + (to[1] - from[1]) * along[1] + (to[2] - from[2]) * along[2]) / 1000.0;
                    Assertions::assertNear(expected, (*source)->actionOfLast()->probeLateralMetres, 1e-9, "the image goes round the tool");
                }
            }
            write(file.path(), trackedAt({12.0, -3.0, 7.0}, 0.0, turn(0.0, 0.0, 0.0)).header, trackedElements());
            // The same file with no calibration is a sequence like any other.
            auto plain = MetaImageSource::open(file.path(), {});
            Assertions::require(plain.has_value(), "the sequence opens without a calibration");
            Assertions::assertEqual(static_cast<std::uint64_t>(trackedFrames), (*plain)->frameCount());
            Assertions::assertTrue((*plain)->next().has_value() && !(*plain)->carriesActions() && !(*plain)->actionOfLast() && (*plain)->description().metresPerColumn == 0.0,
                                   "and tells nothing of its probe");
        })
        .Execute();
}};

const speclab::Register refusesABrokenTrack{"A tracked sequence is given where its tracker followed the probe, and refused where that cannot be told", "sources,unit", [] {
    return speclab::Test("SRC-MHA-006")
        .Then("a stretch the tracker followed is given alone when it lost the probe elsewhere; a pose that is not a turn and a move, or half a turn from the one before, a time that does not advance, a tool the file does not follow, a delay no pose answers and a calibration that places no image are each refused, with the reason; and the file opens still with no calibration", [] {
            const TempFile file{"tracked.mha"};
            const std::array<double, 9> probe = turn(0.3, 0.2, 0.1);
            const Tracked good = trackedAt({12.0, 0.0, 0.0}, 0.1, probe);
            const auto refused = [&](std::string_view from, std::string_view to, std::string_view reason) {
                std::string header = good.header;
                const std::size_t at = header.find(from);
                Assertions::require(at != std::string::npos, "the header holds '{}'", from);
                header.replace(at, from.size(), to);
                write(file.path(), header, trackedElements());
                const auto source = MetaImageSource::open(file.path(), {.calibration = good.calibration});
                Assertions::require(!source.has_value() && source.error().message.contains(reason), "'{}' is refused for '{}': {}", to, reason, source ? "it opened" : source.error().message);
                Assertions::assertTrue(MetaImageSource::open(file.path(), {}).has_value(), "it opens when its poses are not asked");
            };
            // The tracker lost the probe: the longest stretch it followed is given, whichever way the file says it, and wherever it is.
            const auto keeps = [&](std::string_view from, std::string_view to, std::size_t first, std::size_t end) {
                // Of the stretch, the frames whose pose was taken before its last one.
                std::size_t count = 0;
                while (first + count < end && good.seconds[first + count] + good.calibration.delaySeconds <= good.seconds[end - 1]) {
                    ++count;
                }
                std::string header = good.header;
                const std::size_t at = header.find(from);
                Assertions::require(at != std::string::npos && count > 1, "the header holds '{}'", from);
                header.replace(at, from.size(), to);
                write(file.path(), header, trackedElements());
                auto source = MetaImageSource::open(file.path(), {.calibration = good.calibration});
                Assertions::require(source.has_value(), "a sequence whose tracker lost the probe for a while opens: {}", source ? "" : source.error().message);
                Assertions::assertEqual(count, static_cast<std::size_t>((*source)->frameCount()));
                Assertions::assertEqual(trackedFrames - count, static_cast<std::size_t>((*source)->framesWithoutPose()));
                for (std::size_t i = 0; i < count; ++i) {
                    const auto frame = (*source)->next();
                    Assertions::require(frame.has_value() && (*source)->actionOfLast().has_value(), "frame {} is given with its motion", i);
                    Assertions::assertNear(static_cast<float>((first + i) * 8) / 95.0F, frame->pixels()[0], 1e-6F, "it is a frame of the longest stretch");
                    Assertions::assertNear(i == 0 ? 0.0 : 0.012 * (good.seconds[first + i] - good.seconds[first + i - 1]), (*source)->actionOfLast()->probeLateralMetres, 1e-9, "with the motion that led to it");
                }
                Assertions::assertTrue(!(*source)->next().has_value(), "and none after");
            };
            keeps("Seq_Frame0005_ProbeToTrackerTransform =", "Seq_Frame0005_Other =", 6, trackedFrames);
            keeps("Seq_Frame0003_ProbeToTrackerTransformStatus = OK", "Seq_Frame0003_ProbeToTrackerTransformStatus = MISSING", 4, trackedFrames);
            keeps(std::format("Seq_Frame0008_ProbeToTrackerTransform = {}", probe[0]), "Seq_Frame0008_ProbeToTrackerTransform = -nan(ind)", 0, 8);
            keeps("Seq_Frame0000_ProbeToTrackerTransformStatus = OK", "Seq_Frame0000_ProbeToTrackerTransformStatus = MISSING", 1, trackedFrames);
            refused(std::format("Seq_Frame0004_ProbeToTrackerTransform = {}", probe[0]), "Seq_Frame0004_ProbeToTrackerTransform = 1.5", "not a turn and a move");
            refused(std::format("Seq_Frame0006_Timestamp = {}", good.seconds[6]), "Seq_Frame0006_Timestamp = 100", "frame 6 does not state a time after");
            refused("Seq_Frame0002_Timestamp", "Seq_Frame0002_Stamp", "frame 2 does not state a time after");
            {
                // Every pose mirrors the tool, its columns still of length one and square to each other.
                std::string header = good.header;
                for (int frame = 0; frame < trackedFrames; ++frame) {
                    const std::size_t at = header.find(std::format("Seq_Frame{:04}_ProbeToTrackerTransform = ", frame));
                    header.replace(at, header.find('\n', at) - at,
                                   std::format("Seq_Frame{:04}_ProbeToTrackerTransform = {} {} {} 0 {} {} {} 0 {} {} {} 0 0 0 0 1", frame, -probe[0], probe[1], probe[2], -probe[3], probe[4], probe[5], -probe[6], probe[7], probe[8]));
                }
                write(file.path(), header, trackedElements());
                const auto source = MetaImageSource::open(file.path(), {.calibration = good.calibration});
                Assertions::require(!source.has_value() && source.error().message.contains("frame 0 states a pose that mirrors its tool"), "a mirror is not a pose: {}", source ? "it opened" : source.error().message);
            }
            // A pose that is a turn and a move, but turned by much from the one before it: what is between them cannot be said. Half a
            // turn, and 70 degrees about a diagonal, which turns no axis by as much as 60; 50 degrees about it is followed.
            for (const auto& [degrees, axis, opens] : {std::tuple{180.0, std::array{0.0, 0.0, 1.0}, false}, std::tuple{70.0, std::array{1.0, 1.0, 1.0}, false}, std::tuple{50.0, std::array{1.0, 1.0, 1.0}, true}}) {
                const double angle = degrees * std::numbers::pi / 180.0;
                const double length = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
                const double x = axis[0] / length, y = axis[1] / length, z = axis[2] / length, c = std::cos(angle), s = std::sin(angle), k = 1.0 - c;
                const std::array<double, 9> by{c + x * x * k, x * y * k - z * s, x * z * k + y * s, y * x * k + z * s, c + y * y * k, y * z * k - x * s, z * x * k - y * s, z * y * k + x * s, c + z * z * k};
                std::string header = good.header;
                for (int frame = 7; frame < trackedFrames; ++frame) {
                    const std::size_t at = header.find(std::format("Seq_Frame{:04}_ProbeToTrackerTransform = ", frame));
                    std::string pose;
                    for (std::size_t r = 0; r < 3; ++r) {
                        for (std::size_t q = 0; q < 3; ++q) {
                            pose += std::format("{} ", by[3 * r] * probe[q] + by[3 * r + 1] * probe[3 + q] + by[3 * r + 2] * probe[6 + q]);
                        }
                        pose += "0 ";
                    }
                    header.replace(at, header.find('\n', at) - at, std::format("Seq_Frame{:04}_ProbeToTrackerTransform = {}0 0 0 1", frame, pose));
                }
                write(file.path(), header, trackedElements());
                const auto source = MetaImageSource::open(file.path(), {.calibration = good.calibration});
                Assertions::require(opens ? source.has_value() : !source.has_value() && source.error().message.contains("frame 7 is turned by 60 degrees or more"), "a probe turned by {} degrees at once {}: {}", degrees,
                                    opens ? "is followed" : "is refused", source ? "it opened" : source.error().message);
            }
            write(file.path(), good.header, trackedElements());
            const auto with = [&](auto&& change, std::string_view reason) {
                ProbeCalibration calibration = good.calibration;
                change(calibration);
                const auto source = MetaImageSource::open(file.path(), {.calibration = calibration});
                Assertions::require(!source.has_value() && source.error().message.contains(reason), "a calibration is refused for '{}': {}", reason, source ? "it opened" : source.error().message);
            };
            with([](ProbeCalibration& c) { c.tool = "Needle"; }, "no pose of the tool 'Needle'");
            with([](ProbeCalibration& c) { c.delaySeconds = 60.0; }, "the delay of the calibration");
            with([](ProbeCalibration& c) { c.delaySeconds = std::numeric_limits<double>::quiet_NaN(); }, "finite numbers");
            with([](ProbeCalibration& c) { c.pixelToTool[0] = c.pixelToTool[4] = c.pixelToTool[8] = 0.0; }, "square to each other");
            with([](ProbeCalibration& c) { c.pixelToTool[1] += c.pixelToTool[0]; c.pixelToTool[5] += c.pixelToTool[4]; c.pixelToTool[9] += c.pixelToTool[8]; }, "square to each other");
        })
        .Execute();
}};


const speclab::Register givesAPartOfEachImage{"A part of each image of a sequence is given, and nothing else of it", "sources,unit", [] {
    return speclab::Test("SRC-MHA-007")
        .Then("each pixel is that of the whole image at its place, black and white being those of the whole file; the motion of a tracked probe is that of the centre of the part; and a part that is not inside the image is refused", [] {
            const TempFile file{"part.mha"};
            // A probe that turns about its tool: the parts of its image do not go as far.
            const Tracked still = trackedAt({0.0, 0.0, 0.0}, 0.0, turn(0.0, 0.0, 0.0));
            std::string header = still.header;
            const auto turnedAt = [&](std::size_t i) { return turn(0.5 * (still.seconds[i] - 100.0), 0.0, 0.0); };
            for (std::size_t i = 0; i < still.seconds.size(); ++i) {
                const auto by = turnedAt(i);
                const std::size_t at = header.find(std::format("Seq_Frame{:04}_ProbeToTrackerTransform = ", i));
                header.replace(at, header.find('\n', at) - at,
                               std::format("Seq_Frame{:04}_ProbeToTrackerTransform = {} {} {} 300 {} {} {} -40 {} {} {} 7 0 0 0 1", i, by[0], by[1], by[2], by[3], by[4], by[5], by[6], by[7], by[8]));
            }
            write(file.path(), header, trackedElements());
            for (const ImageRegion region : {ImageRegion{0, 0, {4, 2}}, ImageRegion{1, 0, {3, 1}}, ImageRegion{2, 1, {2, 1}}, ImageRegion{3, 0, {1, 2}}}) {
                auto whole = MetaImageSource::open(file.path(), {.calibration = still.calibration});
                auto part = MetaImageSource::open(file.path(), {.calibration = still.calibration, .region = region});
                Assertions::require(whole.has_value() && part.has_value(), "a part inside the image is given: {}", part ? "" : part.error().message);
                Assertions::assertTrue((*part)->description().geometry == region.geometry && (*part)->window() == (*whole)->window() && (*part)->frameCount() == (*whole)->frameCount(),
                                       "of the size asked, with the black and the white of the whole");
                const auto& m = still.calibration.pixelToTool;
                const double column = region.column + (region.geometry.width - 1.0) / 2.0;
                const double row = region.row + (region.geometry.height - 1.0) / 2.0;
                const std::array<double, 3> centre{m[0] * column + m[1] * row + m[3], m[4] * column + m[5] * row + m[7], m[8] * column + m[9] * row + m[11]};
                for (std::size_t i = 0; i < (*part)->frameCount(); ++i) {
                    const auto all = (*whole)->next();
                    const auto some = (*part)->next();
                    Assertions::require(all.has_value() && some.has_value(), "frame {} must be read", i);
                    for (std::uint32_t y = 0; y < region.geometry.height; ++y) {
                        for (std::uint32_t x = 0; x < region.geometry.width; ++x) {
                            Assertions::require(some->pixels()[y * region.geometry.width + x] == all->pixels()[(region.row + y) * 4 + region.column + x], "a pixel of the part is that of the image, frame {}, {}, {}", i, x, y);
                        }
                    }
                    if (i > 0) {
                        const auto from = turned(turnedAt(i - 1), centre);
                        const auto to = turned(turnedAt(i), centre);
                        const auto along = turned(turnedAt(i - 1), {m[0] / 0.25, m[4] / 0.25, m[8] / 0.25});
                        Assertions::assertNear(((to[0] - from[0]) * along[0] + (to[1] - from[1]) * along[1] + (to[2] - from[2]) * along[2]) / 1000.0, (*part)->actionOfLast()->probeLateralMetres, 1e-9,
                                               "the motion is that of the centre of the part");
                    }
                }
            }
            for (const ImageRegion region : {ImageRegion{0, 0, {5, 2}}, ImageRegion{0, 0, {4, 3}}, ImageRegion{1, 0, {4, 2}}, ImageRegion{0, 1, {4, 2}}, ImageRegion{0, 0, {0, 2}}, ImageRegion{0xFFFF'FFFFU, 0, {2, 2}}}) {
                const auto refused = MetaImageSource::open(file.path(), {.region = region});
                Assertions::require(!refused.has_value() && refused.error().message.contains("is not a part of them"), "a part that is not inside is refused: {}", refused ? "it opened" : refused.error().message);
            }
        })
        .Execute();
}};

} // namespace
