// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/sources
// Role: scenarios for worldbolt.sources.png. Two images written here as numbers were made by the
//       library Pillow 12.2.0 from greys a formula gives again; the others are built part by part
//       from the format. No image of real data is used or needed.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.png;

#include "../TempFile.hpp"
#include "PngBytes.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::PngBytes;
using worldbolt::test::PngImageSpec;
using worldbolt::test::TempFile;

/// 24 x 16 greys of 8 bits: (7x + 3y^2 + xy mod 5) mod 256.
constexpr std::string_view madeOf8Bits =
    "89504e470d0a1a0a0000000d4948445200000018000000100800000000294fe049000000644944415478da75cfa11980400c8351caa5bd06040a854281600716c0b32623b013"
    "1283e7ae11bf7d5fa4c9f5b5096ab9129084a30c864e3bd532187b33b33298021cb3bb7b2a838504f1cb4ac81de0f204b86c11be07b85c359c84bc117e44cfcf00ff0095a70f"
    "41295bb45c0000000049454e44ae426082";
/// 24 x 16 greys of 16 bits: (1500x + 97y^2) mod 65536.
constexpr std::string_view madeOf16Bits =
    "89504e470d0a1a0a0000000d494844520000001800000010100000000079df3c0a000000a54944415478da95d1310ec2300c40d138b21d0a43d96062e9d831124b965e856370"
    "0baec27dbc6664648cd281b64405a589fe9227798865508a8493b604ea5632f60da1830851772010e7b2d25e7bedc1ebc2808f953b34f7b2c16507ecd1a041433dcae79597a6"
    "575d701ef2df591b2ecfb2c159682cb75396856451cbf69f70f7e624da145c1fa5179876189abac3e1deb123e1d3926349fc233c040e14388902cbca4923890e27c84ac87d3b"
    "0000000049454e44ae426082";

PngBytes bytesOf(std::string_view digits) {
    PngBytes bytes;
    for (std::size_t i = 0; i + 1 < digits.size(); i += 2) {
        std::uint8_t byte = 0;
        std::from_chars(digits.data() + i, digits.data() + i + 2, byte, 16);
        bytes.push_back(byte);
    }
    return bytes;
}

/// The samples of an image whose pixels are greys, for each way of writing one.
std::vector<unsigned> samplesOf(std::span<const std::uint16_t> greys, std::uint8_t kind, unsigned white) {
    std::vector<unsigned> samples;
    for (const std::uint16_t grey : greys) {
        samples.insert(samples.end(), kind == 2 || kind == 6 ? 3 : 1, grey);
        if (kind == 4 || kind == 6) {
            samples.push_back(white);
        }
    }
    return samples;
}

/// Refused, with that code and those words.
void refused(const PngBytes& bytes, ErrorCode code, std::string_view words) {
    const auto image = decodePng(bytes);
    Assertions::require(!image.has_value(), "an image that '{}' must be refused", words);
    Assertions::require(image.error().code == code && image.error().message.contains(words), "it is refused because it '{}', and not: {}", words, image.error().message);
}

/// A folder that goes with the scenario.
struct TempFolder {
    TempFile place;
    explicit TempFolder(std::string_view name) : place{name} { std::filesystem::create_directories(place.path()); }
    ~TempFolder() {
        std::error_code ignored;
        std::filesystem::remove_all(place.path(), ignored);
    }
    TempFolder(const TempFolder&) = delete;
    TempFolder& operator=(const TempFolder&) = delete;
};

const speclab::Register decodesGreys{"A PNG image gives the greys it was made of", "sources,unit", [] {
    return speclab::Test("SRC-PNG-001")
        .Then("images made by another program give the greys of their formula; so do images of every number of bits, with a palette, colours that are all grey or an opacity that hides nothing, filtered in each way of the format, their pixels in one part or in many", [] {
            for (const bool deep : {false, true}) {
                const auto image = decodePng(bytesOf(deep ? madeOf16Bits : madeOf8Bits));
                Assertions::require(image.has_value(), "the image must be read: {}", image ? "" : image.error().message);
                Assertions::assertTrue(image->geometry == FrameGeometry{24, 16} && image->white == (deep ? 65535U : 255U) && image->greys.size() == 384, "with its size and its scale");
                for (unsigned y = 0; y < 16; ++y) {
                    for (unsigned x = 0; x < 24; ++x) {
                        const unsigned wanted = deep ? (1500 * x + 97 * y * y) % 65536 : (7 * x + 3 * y * y + (x * y) % 5) % 256;
                        Assertions::require(image->greys[y * 24 + x] == wanted, "the grey at {}, {} is {} and must be {}", x, y, image->greys[y * 24 + x], wanted);
                    }
                }
            }
            for (const auto& [kind, bits] : {std::pair<int, int>{0, 1}, {0, 2}, {0, 4}, {0, 8}, {0, 16}, {2, 8}, {2, 16}, {3, 1}, {3, 2}, {3, 4}, {3, 8}, {4, 8}, {4, 16}, {6, 8}, {6, 16}}) {
                for (const std::uint32_t width : {1U, 7U, 9U}) {
                    const unsigned white = (1U << bits) - 1U;
                    PngImageSpec spec{.width = width, .height = 11, .bits = static_cast<std::uint8_t>(bits), .kind = static_cast<std::uint8_t>(kind)};
                    std::vector<std::uint16_t> greys(width * 11U);
                    for (std::size_t i = 0; i < greys.size(); ++i) {
                        greys[i] = static_cast<std::uint16_t>((i * i * 7919 + i * 31) % (white + 1U));
                    }
                    spec.samples = samplesOf(greys, spec.kind, white);
                    std::vector<std::uint16_t> wanted = greys;
                    if (kind == 3) {
                        PngBytes palette;
                        for (unsigned colour = 0; colour <= white; ++colour) {
                            palette.insert(palette.end(), 3, static_cast<std::uint8_t>(255U - colour * 3U));
                        }
                        spec.before.emplace_back("PLTE", palette);
                        std::ranges::transform(greys, wanted.begin(), [](std::uint16_t colour) { return static_cast<std::uint16_t>((255U - colour * 3U) & 0xFFU); });
                    }
                    spec.before.emplace_back("tEXt", PngBytes{'A', 0, 'b'});
                    for (const std::vector<std::uint8_t>& filters : {std::vector<std::uint8_t>{0}, {1}, {2}, {3}, {4}, {4, 3, 2, 1, 0}}) {
                        for (const std::size_t part : {std::size_t{0}, std::size_t{1}, std::size_t{13}}) {
                            spec.filters = filters;
                            spec.part = part;
                            const auto image = decodePng(test::pngOf(spec));
                            Assertions::require(image.has_value(), "kind {}, {} bits, filter {} must be read: {}", kind, bits, filters.front(), image ? "" : image.error().message);
                            Assertions::require(image->geometry == FrameGeometry{width, 11} && image->white == (kind == 3 ? 255U : white) && image->greys == wanted,
                                                "kind {}, {} bits, filter {}, parts of {}: the greys are those it was made of", kind, bits, filters.front(), part);
                        }
                    }
                }
            }
        })
        .Execute();
}};

const speclab::Register refusesOthers{"A PNG image that is damaged, or whose greys would be made up, is refused with the reason", "sources,unit,risk-control", [] {
    return speclab::Test("SRC-PNG-002")
        .Then("cut anywhere it is refused, and with any one bit changed; so are a colour, a pixel seen through, an interlaced image, an animation, a part that is needed and not known, pixels in parts that do not follow each other, more or fewer pixels than declared, and a size its bytes could not stand for", [] {
            const PngBytes made = bytesOf(madeOf8Bits);
            for (std::size_t size = 0; size < made.size(); ++size) {
                Assertions::require(!decodePng(std::span{made}.first(size)).has_value(), "cut to {} bytes it is refused", size);
            }
            for (std::size_t bit = 0; bit < 8 * made.size(); ++bit) {
                PngBytes changed = made;
                changed[bit / 8] = static_cast<std::uint8_t>(changed[bit / 8] ^ (1U << (bit % 8)));
                Assertions::require(!decodePng(changed).has_value(), "with the bit {} changed it is refused", bit);
            }
            PngBytes longer = made;
            longer.push_back(0);
            refused(longer, ErrorCode::Format, "goes on after its end");

            const PngImageSpec grey{.width = 3, .height = 2, .samples = {1, 2, 3, 4, 5, 6}};
            Assertions::assertTrue(decodePng(test::pngOf(grey)).has_value(), "the image the next ones are made from is read");
            refused(test::pngOf({.width = 2, .height = 1, .kind = 2, .samples = {5, 5, 5, 5, 6, 5}}), ErrorCode::Unsupported, "has a pixel with a colour, column 1, row 0");
            refused(test::pngOf({.width = 2, .height = 1, .kind = 4, .samples = {5, 255, 5, 254}}), ErrorCode::Unsupported, "has a pixel that is not opaque, column 1, row 0");
            refused(test::pngOf({.width = 2, .height = 1, .kind = 3, .samples = {0, 1}, .before = {{"PLTE", {9, 9, 9, 9, 9, 8}}}}), ErrorCode::Unsupported, "has a pixel with a colour, column 1");
            Assertions::assertTrue(decodePng(test::pngOf({.width = 2, .height = 1, .kind = 3, .samples = {0, 0}, .before = {{"PLTE", {9, 9, 9, 9, 9, 8}}}})).has_value(),
                                   "a colour of the palette that no pixel has changes nothing");
            refused(test::pngOf({.width = 2, .height = 1, .kind = 3, .samples = {0, 2}, .before = {{"PLTE", {9, 9, 9, 9, 9, 9}}}}), ErrorCode::Format, "of a colour its palette does not hold");
            refused(test::pngOf({.width = 2, .height = 1, .kind = 3, .samples = {0, 0}}), ErrorCode::Format, "has no palette");
            const auto opaque = [](const PngBytes& opacities) {
                return test::pngOf({.width = 2, .height = 1, .kind = 3, .samples = {0, 1}, .before = {{"PLTE", {9, 9, 9, 8, 8, 8, 7, 7, 7}}, {"tRNS", opacities}}});
            };
            Assertions::assertTrue(decodePng(opaque({255, 255, 0})).has_value() && decodePng(opaque({255})).has_value(), "a colour that is seen through and that no pixel has changes nothing, and one of which nothing is said is opaque");
            refused(opaque({255, 254}), ErrorCode::Unsupported, "has a pixel that is not opaque, column 1");
            refused(opaque({255, 255, 255, 255}), ErrorCode::Format, "how opaque its colours are");
            for (const auto& [name, held, code, words] : {std::tuple{"tRNS", PngBytes{0, 1}, ErrorCode::Unsupported, "has a transparent colour"}, std::tuple{"acTL", PngBytes(8), ErrorCode::Unsupported, "is an animation"},
                                                          std::tuple{"ABCD", PngBytes{1}, ErrorCode::Unsupported, "does not know and that the image needs"},
                                                          std::tuple{"PLTE", PngBytes{1, 2}, ErrorCode::Format, "a palette the format does not allow"}, std::tuple{"IEND", PngBytes{}, ErrorCode::Format, "goes on after its end"}}) {
                PngImageSpec with = grey;
                with.before.emplace_back(name, held);
                refused(test::pngOf(with), code, words);
            }
            PngImageSpec other = grey;
            other.interlaced = 1;
            refused(test::pngOf(other), ErrorCode::Unsupported, "is interlaced");
            other = grey;
            other.filters = {0, 5};
            refused(test::pngOf(other), ErrorCode::Format, "filters its row 1");
            for (const auto& [kind, bits] : {std::pair<int, int>{0, 3}, {2, 4}, {3, 16}, {1, 8}, {7, 8}}) {
                other = grey;
                other.kind = static_cast<std::uint8_t>(kind);
                other.bits = static_cast<std::uint8_t>(bits);
                refused(test::pngFileOf(other, test::pngStoredOf({0})), ErrorCode::Format, "which the format does not have");
            }
            const PngBytes stream = test::pngStoredOf(test::pngRowsOf(grey));
            PngImageSpec declared = grey;
            declared.height = 3;
            refused(test::pngFileOf(declared, stream), ErrorCode::Format, "ends before what was declared of it");
            declared.height = 1;
            refused(test::pngFileOf(declared, stream), ErrorCode::Format, "holds more than what was declared of it");
            declared.width = 4000;
            declared.height = 4000;
            refused(test::pngFileOf(declared, stream), ErrorCode::Format, "is shorter than the image it declares");
            declared.width = 0;
            refused(test::pngFileOf(declared, stream), ErrorCode::Format, "declares an image of 0 x 4000");
            // The pixels in two parts, with another between them.
            PngBytes apart = test::pngFileOf(grey, {});
            apart.resize(apart.size() - 12);
            test::pngPartTo(apart, "IDAT", std::span{stream}.first(4));
            test::pngPartTo(apart, "tEXt", {});
            test::pngPartTo(apart, "IDAT", std::span{stream}.subspan(4));
            test::pngPartTo(apart, "IEND", {});
            refused(apart, ErrorCode::Format, "in parts that do not follow each other");
            refused(test::pngFileOf(grey, {}), ErrorCode::Format, "holds no pixels");
        })
        .Execute();
}};

const speclab::Register streamsSeries{"A PNG image, or a folder of them, is a stream of frames", "sources,unit", [] {
    return speclab::Test("SRC-PNG-003")
        .Then("the images of a folder come in the order of their names, 2 before 10, on the scale of the format unless a window is given; other files are left out; the stream says what it is; and a folder whose images have not one size and one scale, or that holds none, is refused", [] {
            const TempFolder folder{"png-series"};
            const auto at = [&](std::string_view name) { return folder.place.path() / name; };
            const auto grey = [](unsigned value, std::uint32_t width = 2, std::uint8_t bits = 8) {
                return test::pngOf({.width = width, .height = 1, .bits = bits, .samples = std::vector<unsigned>(width, value)});
            };
            const auto empty = PngSource::open(folder.place.path());
            Assertions::assertTrue(!empty.has_value() && empty.error().message.contains("holds no PNG image"), "a folder without an image is refused");
            for (const auto& [name, value] : {std::pair{"f10.png", 40U}, std::pair{"f2.PNG", 20U}, std::pair{"f1.png", 10U}, std::pair{"f0009.png", 30U}}) {
                test::writePng(at(name), grey(value));
            }
            test::writePng(at("notes.txt"), {1, 2, 3});
            test::writePng(at("._f3.png"), {1, 2, 3});
            for (const bool windowed : {false, true}) {
                auto source = PngSource::open(folder.place.path(), {.modality = Modality::Ultrasound, .origin = Provenance::Synthetic, .window = windowed ? std::optional{std::pair{15.0, 35.0}} : std::nullopt});
                Assertions::require(source.has_value(), "the folder must open: {}", source ? "" : source.error().message);
                const StreamDescription& said = (*source)->description();
                Assertions::assertTrue(said.geometry == FrameGeometry{2, 1} && said.modality == Modality::Ultrasound && said.provenance == Provenance::Synthetic && said.origin == Provenance::Synthetic &&
                                           said.framesPerSecond == 0.0 && said.name.contains("in the order of their names") && (*source)->frameCount() == 4,
                                       "the stream says its size, what the user said of it, and that no rate is known");
                std::uint64_t index = 0;
                for (const double value : {10.0, 20.0, 30.0, 40.0}) {
                    const auto frame = (*source)->next();
                    Assertions::require(frame.has_value(), "the frame of {} must be read: {}", value, frame ? "" : frame.error().message);
                    Assertions::assertNear(static_cast<float>(windowed ? std::clamp((value - 15.0) / 20.0, 0.0, 1.0) : value / 255.0), frame->pixels()[1], 1e-6F, "on the scale of the format, or on that of the window");
                    Assertions::assertTrue(frame->sequence() == index++, "in the order of the names");
                }
                Assertions::assertTrue((*source)->next().error().code == ErrorCode::EndOfStream, "and then it ends");
            }
            const auto wide = [&] {
                test::PngImageSpec image{.width = 4, .height = 3};
                for (unsigned i = 0; i < 12; ++i) {
                    image.samples.push_back(20 * i);
                }
                return test::pngOf(image);
            }();
            const TempFile whole{"wide.png"};
            test::writePng(whole.path(), wide);
            auto part = PngSource::openSeries({whole.path(), whole.path()}, "named", {.region = ImageRegion{1, 1, {2, 2}}});
            Assertions::require(part.has_value() && (*part)->description().name == "named" && (*part)->description().geometry == FrameGeometry{2, 2} && (*part)->frameCount() == 2, "images can be given one by one, and a part of each asked for");
            const auto cut = (*part)->next();
            Assertions::require(cut.has_value(), "the part must be read");
            for (const auto& [i, value] : {std::pair{0, 100.0F}, std::pair{1, 120.0F}, std::pair{2, 180.0F}, std::pair{3, 200.0F}}) {
                Assertions::assertNear(value / 255.0F, cut->pixels()[static_cast<std::size_t>(i)], 1e-6F, "each pixel is that of the image at its place");
            }
            Assertions::assertTrue(!PngSource::openSeries({whole.path()}, "", {.region = ImageRegion{3, 0, {2, 2}}}).has_value() && !PngSource::openSeries({}, "").has_value(), "a part that is not inside the image, and no image at all, are refused");
            Assertions::assertTrue(!PngSource::openSeries({whole.path()}, "", {.origin = Provenance::Replayed}).has_value() &&
                                       !PngSource::openSeries({whole.path()}, "", {.window = std::pair{9.0, 9.0}}).has_value(),
                                   "nor is an origin that is not one, or a window with no width, however the images are given");
            auto one = PngSource::open(at("f10.png"));
            Assertions::assertTrue(one.has_value() && (*one)->frameCount() == 1 && (*one)->description().provenance == Provenance::Real, "one image is a stream of one frame, real unless it is said otherwise");
            for (const auto& [width, bits] : {std::pair<std::uint32_t, std::uint8_t>{3, 8}, {2, 16}}) {
                test::writePng(at("f11.png"), grey(1, width, bits));
                const auto mixed = PngSource::open(folder.place.path());
                Assertions::require(!mixed.has_value() && mixed.error().message.contains("f11.png") && mixed.error().message.contains("a series has one size and one scale"), "another size or another scale is refused: {}",
                                    mixed ? "it opened" : mixed.error().message);
            }
            test::writePng(at("f11.png"), test::pngOf({.width = 2, .height = 1, .kind = 2, .samples = {1, 2, 3, 1, 2, 3}}));
            auto coloured = PngSource::open(folder.place.path());
            Assertions::require(coloured.has_value(), "what the pixels of the later images are is known when they are read");
            for (int i = 0; i < 4; ++i) {
                Assertions::assertTrue((*coloured)->next().has_value(), "those before are given");
            }
            const auto last = (*coloured)->next();
            Assertions::assertTrue(!last.has_value() && last.error().message.contains("f11.png") && last.error().message.contains("only greys are read"), "and the one that cannot be read is refused, by its name");
            Assertions::assertTrue(PngSource::open(at("none.png")).error().code == ErrorCode::Io, "a file that is not there is not a damaged one");
            Assertions::assertTrue(!PngSource::open(at("f1.png"), {.origin = Provenance::Replayed}).has_value() && !PngSource::open(at("f1.png"), {.window = std::pair{2.0, 2.0}}).has_value(),
                                   "an origin or a window that means nothing is refused");
        })
        .Execute();
}};

} // namespace
