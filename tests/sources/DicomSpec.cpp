// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/sources
// Role: scenarios for worldbolt.sources.dicom. Every file is built byte by byte by the scenario:
//       no image of a person is used. Expected intensities were computed by hand from the stored
//       values, the rescale and the window.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.dicom;

#include "../TempFile.hpp"
#include "DicomBytes.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::appendImageElements;
using worldbolt::test::DicomBytes;
using worldbolt::test::dicomHeader;
using worldbolt::test::dicomImage;
using worldbolt::test::DicomImageSpec;
using worldbolt::test::dicomPixels;
using worldbolt::test::TempFile;

/// A folder that is unique to a scenario and removed with what it holds when the scenario ends.
class TempFolder {
public:
    explicit TempFolder(std::string_view name) : file_{name} { std::filesystem::create_directory(file_.path()); }
    ~TempFolder() {
        std::error_code ignored;
        std::filesystem::remove_all(file_.path(), ignored);
    }
    [[nodiscard]] std::filesystem::path operator/(std::string_view name) const { return file_.path() / name; }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return file_.path(); }

private:
    TempFile file_;
};

/// A source with the file it reads, which lasts as long as the source does.
struct Opened {
    std::unique_ptr<TempFile> file;
    std::unique_ptr<DicomSource> source;
    [[nodiscard]] DicomSource* operator->() const noexcept { return source.get(); }
    [[nodiscard]] DicomSource& operator*() const noexcept { return *source; }
};

Opened opened(const DicomBytes& bytes, const DicomOptions& options = {}) {
    auto file = std::make_unique<TempFile>("image.dcm");
    bytes.write(file->path());
    auto source = DicomSource::open(file->path(), options);
    Assertions::require(source.has_value(), "the image must open: {}", source ? "" : source.error().message);
    return {std::move(file), std::move(*source)};
}

std::vector<Frame> everyFrame(Source& source) {
    std::vector<Frame> frames;
    for (;;) {
        auto frame = source.next();
        if (!frame) {
            Assertions::require(frame.error().code == ErrorCode::EndOfStream, "only the end of the stream may stop it: {}",
                                frame.error().message);
            return frames;
        }
        frames.push_back(std::move(*frame));
    }
}

/// The intensities of the first frame of an image written from `spec`.
std::vector<float> shown(const DicomImageSpec& spec, const DicomOptions& options = {}) {
    const auto source = opened(dicomImage(spec), options);
    const auto frame = source->next();
    Assertions::require(frame.has_value(), "the first frame must be readable");
    return {frame->pixels().begin(), frame->pixels().end()};
}

void near(std::span<const float> actual, std::initializer_list<double> expected, std::string_view what) {
    Assertions::require(actual.size() == expected.size(), "{}: {} intensities, not {}", what, expected.size(), actual.size());
    std::size_t i = 0;
    for (const double value : expected) {
        Assertions::assertNear(value, static_cast<double>(actual[i]), 1e-6, std::format("{}, pixel {}", what, i));
        ++i;
    }
}

const speclab::Register multiFrame{"A multi-frame image is the stream of its frames", "sources,unit", [] {
    return speclab::Test("SRC-DICOM-001")
        .Then("it is described from what the file states, its frames come in order at the rate the file gives, and it ends", [] {
            const DicomImageSpec spec{.rows = 2, .columns = 3, .frames = 3, .bitsAllocated = 8, .bitsStored = 8, .modality = "US",
                                      .frameTime = "40",
                                      .values = {0, 51, 102, 153, 204, 255, /* frame 1 */ 255, 255, 255, 255, 255, 255,
                                                 /* frame 2 */ 0, 0, 0, 0, 0, 51}};
            const auto source = opened(dicomImage(spec));
            const StreamDescription& stream = source->description();
            Assertions::assertEqual("DICOM multi-frame image, frames as stored (orientation not applied)", stream.name);
            Assertions::assertTrue(stream.geometry == FrameGeometry{3, 2}, "three columns and two rows");
            Assertions::assertTrue(stream.modality == Modality::Ultrasound, "US is ultrasound");
            Assertions::assertTrue(stream.origin == Provenance::Real && stream.provenance == Provenance::Real, "real data unless stated otherwise");
            Assertions::assertNear(25.0, stream.framesPerSecond, 1e-9, "40 ms a frame is 25 frames a second");
            Assertions::assertEqual(3, source->frameCount());
            Assertions::assertEqual("the range of the values", source->windowFrom());

            const auto frames = everyFrame(*source);
            Assertions::require(frames.size() == 3, "three frames");
            near(frames[0].pixels(), {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}, "the first frame over the range 0 to 255");
            near(frames[1].pixels(), {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}, "the second frame");
            near(frames[2].pixels(), {0.0, 0.0, 0.0, 0.0, 0.0, 0.2}, "the third frame");
            Assertions::assertEqual(1, frames[1].sequence());
            Assertions::assertTrue(frames[1].time() == std::chrono::milliseconds{40} && frames[2].time() == std::chrono::milliseconds{80},
                                   "each frame 40 ms after the one before");
            Assertions::assertTrue(source->next().error().code == ErrorCode::EndOfStream, "and the stream stays ended");

            const auto synthetic = opened(dicomImage(spec), {.origin = Provenance::Synthetic});
            Assertions::assertTrue(synthetic->description().origin == Provenance::Synthetic, "the origin the user states");
            DicomImageSpec single = spec;
            single.frames = 1;
            single.modality = "OT";
            const auto one = opened(dicomImage(single));
            Assertions::assertEqual("DICOM image, as stored (orientation not applied)", one->description().name);
            Assertions::assertTrue(one->description().modality == Modality::Unknown && one->description().framesPerSecond == 0.0,
                                   "an image alone has no rate, and a modality the workshop does not name is unknown");
        })
        .Execute();
}};

const speclab::Register skipsWhatItDoesNotNeed{"What the reader does not need is skipped, whatever its form", "sources,unit", [] {
    return speclab::Test("SRC-DICOM-002")
        .Then("implicit representations, sequences with or without stated lengths and the elements about the patient give the same frames", [] {
            const DicomImageSpec spec{.rows = 2, .columns = 2, .frames = 2, .values = {10, 20, 30, 40, 400, 300, 200, 100}};
            const auto plain = opened(dicomImage(spec));
            const auto expected = everyFrame(*plain);

            for (const bool explicitRepresentations : {true, false}) {
                DicomImageSpec same = spec;
                same.explicitRepresentations = explicitRepresentations;
                DicomBytes file{explicitRepresentations ? "1.2.840.10008.1.2.1" : "1.2.840.10008.1.2", explicitRepresentations};
                // What an item holds: two elements, and a sequence inside it that ends with delimiters.
                DicomBytes inner{"1.2.840.10008.1.2.1", explicitRepresentations};
                inner.text(0x0008, 0x0100, "SH", "CODE").text(0x0008, 0x0104, "LO", "A meaning");
                DicomBytes item{"1.2.840.10008.1.2.1", explicitRepresentations};
                item.text(0x0008, 0x1150, "UI", "1.2.3.4").sequence(0x0040, 0xA043, inner.elements(), true);
                file.sequence(0x0008, 0x1140, item.elements(), false);
                file.text(0x0010, 0x0010, "PN", "DOE^JANE").text(0x0010, 0x0020, "LO", "PATIENT-0042").text(0x0010, 0x0030, "DA", "19700101");
                file.sequence(0x0040, 0x0275, item.elements(), true);
                // A private element that happens to hold the bytes of a rows element.
                const std::array<std::uint8_t, 8> decoy{0x28, 0x00, 0x10, 0x00, 0x55, 0x53, 0x02, 0x00};
                file.binary(0x0029, 0x1010, "OB", decoy);
                appendImageElements(file, same);
                file.binary(0x7FE0, 0x0010, "OW", dicomPixels(same));

                const auto source = opened(file);
                Assertions::assertTrue(!source->description().name.contains("DOE") && !source->description().name.contains("PATIENT"),
                                       "nothing about the patient is in what describes the stream");
                const auto frames = everyFrame(*source);
                Assertions::require(frames.size() == expected.size(), "two frames whichever way the file is written");
                for (std::size_t i = 0; i < frames.size(); ++i) {
                    Assertions::assertTrue(std::ranges::equal(frames[i].pixels(), expected[i].pixels()),
                                           std::format("frame {} is the same, explicit representations: {}", i, explicitRepresentations));
                }
            }
        })
        .Execute();
}};

const speclab::Register valuesAndWindows{"Stored pixels become intensities through their bits, the rescale and a window", "sources,unit", [] {
    return speclab::Test("SRC-DICOM-003")
        .Then("the window is the user's, or the first image's, or the range; bits above the stored ones are ignored; MONOCHROME1 is inverted", [] {
            // Twelve bits of a CT: stored 0, 1024, 1064 and 2024 are -1024, 0, 40 and 1000 Hounsfield units.
            const DicomImageSpec ct{.rows = 1, .columns = 4, .bitsStored = 12, .slope = "1", .intercept = "-1024", .windowCenter = "40",
                                    .windowWidth = "400", .values = {0, 1024, 1064, 2024}};
            // The window of center 40 and width 400 shows -160 as black and 239 as white.
            near(shown(ct), {0.0, 160.0 / 399.0, 200.0 / 399.0, 1.0}, "the window the file states");
            const auto stated = opened(dicomImage(ct));
            Assertions::assertEqual("the first image", stated->windowFrom());
            Assertions::assertNear(-160.0, stated->window().first, 1e-9, "black");
            Assertions::assertNear(239.0, stated->window().second, 1e-9, "white");

            near(shown(ct, {.window = std::pair{-1024.0, 1000.0}}), {0.0, 1024.0 / 2024.0, 1064.0 / 2024.0, 1.0}, "the user's window");
            Assertions::assertEqual("the user", opened(dicomImage(ct), {.window = std::pair{0.0, 80.0}})->windowFrom());
            DicomImageSpec unstated = ct;
            unstated.windowCenter.reset();
            unstated.windowWidth.reset();
            near(shown(unstated), {0.0, 1024.0 / 2024.0, 1064.0 / 2024.0, 1.0}, "without a window, the range of the values");
            DicomImageSpec several = ct;
            several.windowCenter = "40\\300";
            several.windowWidth = "400\\2000";
            near(shown(several), {0.0, 160.0 / 399.0, 200.0 / 399.0, 1.0}, "the first of several windows");
            DicomImageSpec flat = ct;
            flat.windowWidth = "0";
            Assertions::assertEqual("the range of the values", opened(dicomImage(flat))->windowFrom());

            // A slope and an intercept with a sign and a fraction.
            const DicomImageSpec scaled{.rows = 1, .columns = 3, .slope = "2.5", .intercept = "+10", .values = {0, 2, 4}};
            const auto rescaled = opened(dicomImage(scaled));
            Assertions::assertNear(10.0, rescaled->window().first, 1e-9, "0 times 2.5 plus 10");
            Assertions::assertNear(20.0, rescaled->window().second, 1e-9, "4 times 2.5 plus 10");

            // Two's complement on 16 bits, then on 12: 0xFFF is -1, 0x800 is -2048, 0x7FF is 2047.
            near(shown({.rows = 1, .columns = 3, .isSigned = true, .values = {-5, 0, 5}}), {0.0, 0.5, 1.0}, "signed 16-bit values");
            near(shown({.rows = 1, .columns = 3, .bitsStored = 12, .isSigned = true, .values = {0x0FFF, 0x0800, 0x07FF}}),
                 {2047.0 / 4095.0, 0.0, 1.0}, "signed 12-bit values");
            // Bits above the stored ones are not part of the value: 0xF064 is 100.
            near(shown({.rows = 1, .columns = 4, .bitsStored = 12, .values = {0xF064, 0x0064, 0, 200}}), {0.5, 0.5, 0.0, 1.0},
                 "twelve bits stored in sixteen");
            // With MONOCHROME1 the smallest value is white.
            near(shown({.rows = 1, .columns = 3, .bitsAllocated = 8, .bitsStored = 8, .photometric = "MONOCHROME1", .values = {0, 255, 51}}),
                 {1.0, 0.0, 0.8}, "inverted intensities");
            // One value everywhere: black, not a division by zero.
            near(shown({.rows = 1, .columns = 2, .values = {7, 7}}), {0.0, 0.0}, "an image of one value");

            const TempFile file{"options.dcm"};
            dicomImage(ct).write(file.path());
            Assertions::assertTrue(DicomSource::open(file.path(), {.window = std::pair{5.0, 5.0}}).error().code == ErrorCode::InvalidArgument,
                                   "a window without a span");
            Assertions::assertTrue(DicomSource::open(file.path(), {.origin = Provenance::Replayed}).error().code == ErrorCode::InvalidArgument,
                                   "an origin that is not one");
        })
        .Execute();
}};

const speclab::Register seriesInAFolder{"A folder that holds one series is the stream of its images", "sources,integration", [] {
    return speclab::Test("SRC-DICOM-004")
        .Then("images come in the order of their instance numbers, each with its own rescale; what is not an image is left aside; what is not one series is refused", [] {
            const auto slice = [](int instance, int value, std::optional<std::string> intercept = {}) {
                return DicomImageSpec{.rows = 1, .columns = 2, .instanceNumber = instance, .intercept = std::move(intercept), .values = {0, value}};
            };
            const TempFolder folder{"series"};
            dicomImage(slice(1, 10)).write(folder / "c.dcm");
            dicomImage(slice(3, 30)).write(folder / "a.dcm");
            dicomImage(slice(2, 20, "100")).write(folder / "b.dcm");
            std::ofstream{folder / "notes.txt"} << "not an image";
            DicomBytes listing{"1.2.840.10008.1.2.1", true};
            listing.text(0x0004, 0x1130, "CS", "A_DISC");
            listing.write(folder / "DICOMDIR");

            auto series = DicomSource::open(folder.path());
            Assertions::require(series.has_value(), "the folder must open: {}", series ? "" : series.error().message);
            Assertions::assertEqual("DICOM series, images in the order of their instance numbers (orientation not applied)",
                                    (*series)->description().name);
            Assertions::assertEqual(3, (*series)->frameCount());
            Assertions::assertTrue((*series)->description().framesPerSecond == 0.0, "images of a series are not instants");
            // Values 0 and 10, then 100 and 120 with the second image's intercept, then 0 and 30: the range is 0 to 120.
            const auto frames = everyFrame(**series);
            Assertions::require(frames.size() == 3, "three images");
            near(frames[0].pixels(), {0.0, 10.0 / 120.0}, "instance 1");
            near(frames[1].pixels(), {100.0 / 120.0, 1.0}, "instance 2, with its own intercept");
            near(frames[2].pixels(), {0.0, 30.0 / 120.0}, "instance 3");
            Assertions::assertTrue(frames[2].time() == std::chrono::seconds{2} && frames[2].sequence() == 2, "one a second, by rank");

            // Without an instance number on every image, the order is that of the file names.
            DicomImageSpec unnumbered = slice(0, 40);
            unnumbered.instanceNumber.reset();
            dicomImage(unnumbered).write(folder / "d.dcm");
            auto byName = DicomSource::open(folder.path());
            Assertions::require(byName.has_value(), "the folder must still open");
            Assertions::assertEqual("DICOM series, images in the order of their file names (orientation not applied)",
                                    (*byName)->description().name);
            const auto named = everyFrame(**byName);
            Assertions::require(named.size() == 4, "four images");
            near(named[0].pixels(), {0.0, 30.0 / 120.0}, "a.dcm first");
            near(named[3].pixels(), {0.0, 40.0 / 120.0}, "d.dcm last");
            std::filesystem::remove(folder / "d.dcm");

            const auto refusedWith = [&](const DicomBytes& extra, ErrorCode code, std::string_view mention, std::string_view what) {
                extra.write(folder / "extra.dcm");
                const auto source = DicomSource::open(folder.path());
                Assertions::require(!source.has_value() && source.error().code == code && source.error().message.contains(mention),
                                    "{} must give '{}' and mention '{}': {}", what, toString(code), mention,
                                    source ? "it opened" : source.error().message);
                std::filesystem::remove(folder / "extra.dcm");
            };
            DicomImageSpec other = slice(4, 40);
            other.series = "1.2.826.0.1.3680043.10.999.2";
            refusedWith(dicomImage(other), ErrorCode::Unsupported, "2 series", "a folder with two series");
            DicomImageSpec wider = slice(4, 40);
            wider.columns = 4;
            refusedWith(dicomImage(wider), ErrorCode::Unsupported, "extra.dcm", "an image of another size");
            DicomImageSpec cine = slice(4, 40);
            cine.frames = 2;
            refusedWith(dicomImage(cine), ErrorCode::Unsupported, "multi-frame", "a multi-frame image inside a series");
            DicomBytes cut = dicomHeader(slice(4, 40));
            const std::array<std::uint8_t, 2> few{1, 2};
            cut.lying(0x7FE0, 0x0010, "OW", 4, few);
            refusedWith(cut, ErrorCode::Format, "extra.dcm", "a damaged image, which is not left aside");

            const TempFolder empty{"empty"};
            std::ofstream{empty / "notes.txt"} << "nothing here";
            const auto none = DicomSource::open(empty.path());
            Assertions::require(!none.has_value() && none.error().code == ErrorCode::Format, "a folder without an image is refused");
        })
        .Execute();
}};

const speclab::Register refusals{"A file this reader cannot show is refused before its pixels are read", "sources,robustness", [] {
    return speclab::Test("SRC-DICOM-005")
        .Then("what breaks the layout or contradicts itself is a Format error, and what is outside the reader is Unsupported, with the reason", [] {
            const auto refused = [](std::span<const std::uint8_t> bytes, ErrorCode code, std::string_view mention, std::string_view what) {
                const TempFile file{"refused.dcm"};
                {
                    std::ofstream out{file.path(), std::ios::binary};
                    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
                }
                const auto source = DicomSource::open(file.path());
                Assertions::require(!source.has_value(), "{} must be refused", what);
                Assertions::require(source.error().code == code && source.error().message.contains(mention),
                                    "{} must give '{}' and mention '{}': {}", what, toString(code), mention, source.error().message);
            };
            const DicomImageSpec sound{.rows = 2, .columns = 3, .values = {1, 2, 3, 4, 5, 6}};
            Assertions::require(opened(dicomImage(sound)).source != nullptr, "the unbroken image must open");
            const auto with = [&](auto change) {
                DicomImageSpec spec = sound;
                change(spec);
                return dicomImage(spec);
            };
            const auto inSyntax = [&](std::string_view transferSyntax) {
                DicomBytes file{transferSyntax, true};
                appendImageElements(file, sound);
                file.binary(0x7FE0, 0x0010, "OW", dicomPixels(sound));
                return file;
            };

            refused(std::vector<std::uint8_t>(200, 0), ErrorCode::Format, "DICM mark", "a file without the mark");
            refused(std::vector<std::uint8_t>(10, 0), ErrorCode::Format, "DICM mark", "a file of ten bytes");
            refused(DicomBytes{"1.2.840.10008.1.2.1", true}.bytes(), ErrorCode::Format, "nothing after its first group", "a first group alone");
            refused(dicomHeader(sound).bytes(), ErrorCode::Format, "no pixel data", "a description without pixels");

            refused(inSyntax("1.2.840.10008.1.2.4.70").bytes(), ErrorCode::Unsupported, "JPEG)", "lossless JPEG");
            refused(inSyntax("1.2.840.10008.1.2.4.90").bytes(), ErrorCode::Unsupported, "JPEG 2000", "JPEG 2000");
            refused(inSyntax("1.2.840.10008.1.2.5").bytes(), ErrorCode::Unsupported, "run-length", "run-length encoding");
            refused(inSyntax("1.2.840.10008.1.2.2").bytes(), ErrorCode::Unsupported, "big endian", "the big-endian syntax");
            refused(inSyntax("1.2.3.4").bytes(), ErrorCode::Unsupported, "1.2.3.4", "a syntax nobody knows");
            DicomBytes encapsulated = dicomHeader(sound);
            encapsulated.lying(0x7FE0, 0x0010, "OB", 0xFFFF'FFFFU, {});
            refused(encapsulated.bytes(), ErrorCode::Unsupported, "compressed pixel data", "pixels without a stated length");

            DicomBytes longer = dicomHeader(sound);
            const std::array<std::uint8_t, 6> six{1, 0, 2, 0, 3, 0};
            longer.lying(0x7FE0, 0x0010, "OW", 1000, six);
            refused(longer.bytes(), ErrorCode::Format, "shorter than the pixels it declares", "pixels longer than the file");
            DicomBytes fewer = dicomHeader(sound);
            fewer.binary(0x7FE0, 0x0010, "OW", six);
            refused(fewer.bytes(), ErrorCode::Format, "6 bytes of pixels", "six bytes for an image of twelve");
            DicomBytes overrun{"1.2.840.10008.1.2.1", true};
            overrun.lying(0x0010, 0x0010, "PN", 5000, six);
            refused(overrun.bytes(), ErrorCode::Format, "longer than the file", "an element longer than the file");
            DicomBytes oversized{"1.2.840.10008.1.2.1", true};
            oversized.text(0x0008, 0x0060, "CS", std::string(2000, 'A'));
            refused(oversized.bytes(), ErrorCode::Format, "2000 bytes", "a modality of 2000 letters");
            DicomBytes unrepresented{"1.2.840.10008.1.2.1", true};
            const std::array<std::uint8_t, 8> noLetters{0x08, 0x00, 0x60, 0x00, '1', '?', 0x02, 0x00};
            unrepresented.raw(noLetters).raw(six);
            refused(unrepresented.bytes(), ErrorCode::Format, "value representation", "an element whose representation is not two letters");

            refused(with([](DicomImageSpec& s) { s.rows = 0; }).bytes(), ErrorCode::Format, "declares images of 3x0", "no rows");
            refused(with([](DicomImageSpec& s) { s.samples = 3; s.photometric = "RGB"; }).bytes(), ErrorCode::Unsupported, "'RGB'", "colour");
            refused(with([](DicomImageSpec& s) { s.photometric = "PALETTE COLOR"; }).bytes(), ErrorCode::Unsupported, "MONOCHROME2 are read",
                    "a palette");
            refused(with([](DicomImageSpec& s) { s.bitsAllocated = 32; s.bitsStored = 32; }).bytes(), ErrorCode::Unsupported, "32 bits",
                    "32 bits per pixel");
            refused(with([](DicomImageSpec& s) { s.bitsStored = 12; s.highBit = 15; }).bytes(), ErrorCode::Unsupported, "low bits",
                    "pixels stored in the high bits");
            refused(with([](DicomImageSpec& s) { s.bitsAllocated = 8; s.bitsStored = 12; }).bytes(), ErrorCode::Format, "12 bits stored in 8",
                    "more bits stored than allocated");
            refused(with([](DicomImageSpec& s) { s.slope = "0"; }).bytes(), ErrorCode::Format, "rescale slope", "a slope of 0");
            refused(with([](DicomImageSpec& s) { s.intercept = "minus ten"; }).bytes(), ErrorCode::Format, "rescale intercept",
                    "an intercept that is not a number");
            DicomBytes noFrames = dicomHeader(sound);
            noFrames.text(0x0028, 0x0008, "IS", "0").binary(0x7FE0, 0x0010, "OW", dicomPixels(sound));
            refused(noFrames.bytes(), ErrorCode::Format, "number of frames", "no frame");
            DicomImageSpec tooMany = sound;
            tooMany.frames = 2;
            DicomBytes promised = dicomHeader(tooMany);
            promised.binary(0x7FE0, 0x0010, "OW", dicomPixels(sound));
            refused(promised.bytes(), ErrorCode::Format, "2 frame(s) that need 24", "two frames declared and one stored");

            // An enhanced object keeps its rescale where this reader does not look.
            DicomBytes item{"1.2.840.10008.1.2.1", true};
            item.text(0x0028, 0x1053, "DS", "2");
            DicomBytes enhanced = dicomHeader(sound);
            enhanced.sequence(0x5200, 0x9229, item.elements(), true).binary(0x7FE0, 0x0010, "OW", dicomPixels(sound));
            refused(enhanced.bytes(), ErrorCode::Unsupported, "enhanced multi-frame object", "an enhanced object");

            // Sequences inside sequences, deeper than the reader follows; then one that holds something else than items.
            std::vector<std::uint8_t> nested;
            for (int depth = 0; depth < 20; ++depth) {
                DicomBytes level{"1.2.840.10008.1.2.1", true};
                level.sequence(0x0040, 0xA730, nested, true);
                nested = level.elements();
            }
            DicomBytes deep = dicomHeader(sound);
            deep.raw(nested).binary(0x7FE0, 0x0010, "OW", dicomPixels(sound));
            refused(deep.bytes(), ErrorCode::Format, "nests sequences", "twenty sequences inside each other");
            DicomBytes notItems = dicomHeader(sound);
            notItems.lying(0x0040, 0xA730, "SQ", 0xFFFF'FFFFU, six).raw(six);
            refused(notItems.bytes(), ErrorCode::Format, "other than items", "a sequence that holds no item");
            DicomBytes unfinished = dicomHeader(sound);
            unfinished.lying(0x0040, 0xA730, "SQ", 0xFFFF'FFFFU, {});
            refused(unfinished.bytes(), ErrorCode::Format, "ends in the middle", "a sequence the file ends in");

            const auto missing = DicomSource::open("/nonexistent/worldbolt/image.dcm");
            Assertions::require(!missing.has_value() && missing.error().code == ErrorCode::Io, "a missing file is an input/output error");
        })
        .Execute();
}};

} // namespace
