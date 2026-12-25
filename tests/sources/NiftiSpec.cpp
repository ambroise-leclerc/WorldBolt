// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/sources
// Role: scenarios for worldbolt.sources.nifti. Every volume is built here, byte by byte, from the
//       layout of the format: no file of real data is used or needed.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.nifti;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

/// What a test volume is made of. The defaults describe a sound file of 16-bit integers.
struct Volume {
    bool bigEndian{false};
    std::int32_t headerSize{348};
    std::int16_t dimensions{3};
    std::array<std::int16_t, 4> extents{4, 2, 3, 1};
    std::int16_t datatype{4};
    std::int16_t bitsPerVoxel{16};
    float dataOffset{352.0F};
    float slope{0.0F};
    float intercept{0.0F};
    std::string magic{"n+1"};
};

class Bytes {
public:
    explicit Bytes(bool bigEndian) : bigEndian_{bigEndian} {}

    void put(std::uint64_t value, std::size_t size, std::size_t offset) {
        if (data.size() < offset + size) {
            data.resize(offset + size, 0);
        }
        for (std::size_t i = 0; i < size; ++i) {
            const std::size_t at = bigEndian_ ? offset + size - 1 - i : offset + i;
            data[at] = static_cast<std::uint8_t>(value >> (8 * i));
        }
    }
    void append(std::uint64_t value, std::size_t size) { put(value, size, data.size()); }

    std::vector<std::uint8_t> data;

private:
    bool bigEndian_;
};

/// The header of `volume`, padded to the position of its voxels.
Bytes header(const Volume& volume) {
    Bytes bytes{volume.bigEndian};
    bytes.data.assign(352, 0);
    bytes.put(static_cast<std::uint32_t>(volume.headerSize), 4, 0);
    bytes.put(static_cast<std::uint16_t>(volume.dimensions), 2, 40);
    for (std::size_t d = 0; d < volume.extents.size(); ++d) {
        bytes.put(static_cast<std::uint16_t>(volume.extents[d]), 2, 42 + 2 * d);
    }
    bytes.put(static_cast<std::uint16_t>(volume.datatype), 2, 70);
    bytes.put(static_cast<std::uint16_t>(volume.bitsPerVoxel), 2, 72);
    bytes.put(std::bit_cast<std::uint32_t>(volume.dataOffset), 4, 108);
    bytes.put(std::bit_cast<std::uint32_t>(volume.slope), 4, 112);
    bytes.put(std::bit_cast<std::uint32_t>(volume.intercept), 4, 116);
    for (std::size_t i = 0; i < volume.magic.size() && i < 4; ++i) {
        bytes.data[344 + i] = static_cast<std::uint8_t>(volume.magic[i]);
    }
    return bytes;
}

void write(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream file{path, std::ios::binary | std::ios::trunc};
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

/// A volume of 16-bit integers 0, 100, 200, ... in the order of the file.
std::vector<std::uint8_t> rampVolume(const Volume& volume) {
    Bytes bytes = header(volume);
    const int count = volume.extents[0] * volume.extents[1] * volume.extents[2];
    for (int i = 0; i < count; ++i) {
        bytes.append(static_cast<std::uint16_t>(static_cast<std::int16_t>(i * 100)), 2);
    }
    return bytes.data;
}

std::vector<Frame> allFrames(Source& source) {
    std::vector<Frame> frames;
    for (;;) {
        auto frame = source.next();
        if (!frame) {
            Assertions::require(frame.error().code == ErrorCode::EndOfStream, "a volume ends with EndOfStream: {}", frame.error().message);
            return frames;
        }
        frames.push_back(std::move(*frame));
    }
}

void requireRefusal(const std::vector<std::uint8_t>& bytes, ErrorCode expected, std::string_view what, std::string_view name = "refused.nii") {
    const TempFile file{name};
    write(file.path(), bytes);
    const auto source = NiftiSource::open(file.path());
    Assertions::require(!source.has_value(), "{} must be refused", what);
    Assertions::require(source.error().code == expected, "{} must give '{}', not '{}': {}", what, toString(expected),
                        toString(source.error().code), source.error().message);
}

const speclab::Register readsSlices{"A volume is read as the stream of its slices", "sources,unit", [] {
    return speclab::Test("SRC-NIFTI-001")
        .Then("each slice is a frame, scaled as the file says and shown over the range of the volume", [] {
            const TempFile file{"ramp.nii"};
            Volume volume;
            volume.slope = 2.0F;
            volume.intercept = -10.0F;
            write(file.path(), rampVolume(volume));
            auto source = NiftiSource::open(file.path(), {.modality = Modality::ComputedTomography});
            Assertions::require(source.has_value(), "a sound volume must open");
            const StreamDescription& stream = (*source)->description();
            Assertions::assertTrue(stream.geometry == FrameGeometry{4, 2}, "slices of 4 x 2");
            Assertions::assertTrue(stream.modality == Modality::ComputedTomography, "the modality the user gave");
            Assertions::assertTrue(stream.provenance == Provenance::Real && stream.origin == Provenance::Real,
                                   "a volume is real data unless the user says otherwise");
            Assertions::assertEqual(3, (*source)->sliceCount());
            // Stored 0 to 2300 by 100; scaled by 2 and shifted by -10: -10 to 4590.
            Assertions::assertTrue((*source)->window() == std::pair{-10.0, 4590.0}, "the window is the range of the volume");

            const std::vector<Frame> frames = allFrames(**source);
            Assertions::require(frames.size() == 3, "three slices, not {}", frames.size());
            for (std::size_t slice = 0; slice < 3; ++slice) {
                Assertions::assertEqual(slice, frames[slice].sequence());
                for (std::size_t i = 0; i < 8; ++i) {
                    const double expected = static_cast<double>(slice * 8 + i) / 23.0; // the ramp over [0, 1]
                    Assertions::assertNear(expected, static_cast<double>(frames[slice].pixels()[i]), 1e-6, "pixel of the ramp");
                }
            }
            Assertions::assertTrue(!(*source)->next().has_value(), "and nothing after the last slice");
        })
        .Execute();
}};

const speclab::Register byteOrdersAndTypes{"Both byte orders and every accepted voxel type give the same values", "sources,unit", [] {
    return speclab::Test("SRC-NIFTI-002")
        .Then("a big-endian file reads like its little-endian twin, and 8, 16, 32-bit integers and 32, 64-bit floats are read", [] {
            const TempFile little{"little.nii"};
            const TempFile big{"big.nii"};
            Volume volume;
            write(little.path(), rampVolume(volume));
            volume.bigEndian = true;
            write(big.path(), rampVolume(volume));
            auto first = NiftiSource::open(little.path());
            auto second = NiftiSource::open(big.path());
            Assertions::require(first.has_value() && second.has_value(), "both files must open");
            const auto a = allFrames(**first);
            const auto b = allFrames(**second);
            Assertions::require(a.size() == b.size(), "the same number of slices");
            for (std::size_t i = 0; i < a.size(); ++i) {
                Assertions::assertTrue(std::ranges::equal(a[i].pixels(), b[i].pixels()), "the same pixels in both byte orders");
            }

            // One slice of 2 x 1 holding -1 (or its unsigned reading) and 3, in each type.
            struct Case {
                std::int16_t datatype;
                std::size_t size;
                std::uint64_t first;
                std::uint64_t second;
                double low;
                double high;
            };
            const std::array<Case, 8> cases{{
                {2, 1, 0xFF, 3, 3.0, 255.0},
                {256, 1, 0xFF, 3, -1.0, 3.0},
                {4, 2, 0xFFFF, 3, -1.0, 3.0},
                {512, 2, 0xFFFF, 3, 3.0, 65535.0},
                {8, 4, 0xFFFFFFFF, 3, -1.0, 3.0},
                {768, 4, 0xFFFFFFFF, 3, 3.0, 4294967295.0},
                {16, 4, std::bit_cast<std::uint32_t>(-1.0F), std::bit_cast<std::uint32_t>(3.0F), -1.0, 3.0},
                {64, 8, std::bit_cast<std::uint64_t>(-1.0), std::bit_cast<std::uint64_t>(3.0), -1.0, 3.0},
            }};
            for (const Case& c : cases) {
                for (const bool bigEndian : {false, true}) {
                    Volume tiny;
                    tiny.bigEndian = bigEndian;
                    tiny.extents = {2, 1, 1, 1};
                    tiny.datatype = c.datatype;
                    tiny.bitsPerVoxel = static_cast<std::int16_t>(c.size * 8);
                    Bytes bytes = header(tiny);
                    bytes.append(c.first, c.size);
                    bytes.append(c.second, c.size);
                    const TempFile file{"typed.nii"};
                    write(file.path(), bytes.data);
                    const auto source = NiftiSource::open(file.path());
                    Assertions::require(source.has_value(), "data type {} must be read", c.datatype);
                    Assertions::require((*source)->window() == std::pair{c.low, c.high}, "data type {}: range {} to {}", c.datatype,
                                        (*source)->window().first, (*source)->window().second);
                }
            }
        })
        .Execute();
}};

const speclab::Register windows{"A window chooses what is black and what is white", "sources,unit", [] {
    return speclab::Test("SRC-NIFTI-003")
        .Then("values outside it are clamped, a volume of one value is black, a value that is not a number is black, and the origin can be stated", [] {
            const TempFile file{"window.nii"};
            write(file.path(), rampVolume({}));
            auto windowed = NiftiSource::open(file.path(), {.origin = Provenance::Synthetic, .window = std::pair{500.0, 1500.0}});
            Assertions::require(windowed.has_value(), "the volume must open with a window");
            Assertions::assertTrue((*windowed)->description().origin == Provenance::Synthetic, "the origin the user stated");
            const auto frames = allFrames(**windowed);
            // First slice holds 0, 100, ..., 700: 0 to 500 are black, 600 is 0.1, 700 is 0.2.
            const std::array<float, 8> expected{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.1F, 0.2F};
            for (std::size_t i = 0; i < 8; ++i) {
                Assertions::assertNear(static_cast<double>(expected[i]), static_cast<double>(frames[0].pixels()[i]), 1e-6, "first slice");
            }
            Assertions::assertTrue(std::ranges::all_of(frames[2].pixels(), [](float p) { return p == 1.0F; }), "1600 and above are white");

            Volume flat;
            flat.extents = {2, 1, 1, 1};
            Bytes constant = header(flat);
            constant.append(7, 2);
            constant.append(7, 2);
            const TempFile flatFile{"flat.nii"};
            write(flatFile.path(), constant.data);
            auto one = NiftiSource::open(flatFile.path());
            Assertions::require(one.has_value(), "a volume of one value must open");
            Assertions::assertTrue(std::ranges::all_of(allFrames(**one)[0].pixels(), [](float p) { return p == 0.0F; }), "it is black");
            // A value so large that adding one to it changes nothing: its range still divides, and it is black.
            Volume huge;
            huge.extents = {2, 1, 1, 1};
            huge.datatype = 64;
            huge.bitsPerVoxel = 64;
            Bytes large = header(huge);
            large.append(std::bit_cast<std::uint64_t>(1e20), 8);
            large.append(std::bit_cast<std::uint64_t>(1e20), 8);
            const TempFile largeFile{"large.nii"};
            write(largeFile.path(), large.data);
            auto ofLarge = NiftiSource::open(largeFile.path());
            Assertions::require(ofLarge.has_value(), "a volume of one large value must open");
            Assertions::assertTrue((*ofLarge)->window().first < (*ofLarge)->window().second &&
                                       std::ranges::all_of(allFrames(**ofLarge)[0].pixels(), [](float p) { return p == 0.0F; }),
                                   "one large value is black too, and not what is not a number");

            Volume floating;
            floating.extents = {3, 1, 1, 1};
            floating.datatype = 16;
            floating.bitsPerVoxel = 32;
            Bytes withNan = header(floating);
            withNan.append(std::bit_cast<std::uint32_t>(std::numeric_limits<float>::quiet_NaN()), 4);
            withNan.append(std::bit_cast<std::uint32_t>(0.0F), 4);
            withNan.append(std::bit_cast<std::uint32_t>(4.0F), 4);
            const TempFile nanFile{"nan.nii"};
            write(nanFile.path(), withNan.data);
            auto holed = NiftiSource::open(nanFile.path());
            Assertions::require(holed.has_value(), "a volume with a hole must open");
            Assertions::assertTrue((*holed)->window() == std::pair{0.0, 4.0}, "the range ignores what is not a number");
            const std::vector<Frame> holedFrames = allFrames(**holed);
            const auto pixels = holedFrames[0].pixels();
            Assertions::assertTrue(pixels[0] == 0.0F && pixels[1] == 0.0F && pixels[2] == 1.0F, "the hole is black");
        })
        .Execute();
}};

const speclab::Register refusals{"A file that is not a volume this source reads is refused", "sources,robustness", [] {
    return speclab::Test("SRC-NIFTI-004")
        .Then("what breaks the layout is a Format error, what is outside the reader's scope is Unsupported", [] {
            const std::vector<std::uint8_t> sound = rampVolume({});
            {
                const TempFile file{"sound.nii"};
                write(file.path(), sound);
                Assertions::require(NiftiSource::open(file.path()).has_value(), "the unbroken volume must open");
            }
            const auto broken = [](auto change) {
                Volume volume;
                change(volume);
                return rampVolume(volume);
            };
            requireRefusal({sound.begin(), sound.begin() + 100}, ErrorCode::Format, "a file cut in its header");
            requireRefusal(broken([](Volume& v) { v.headerSize = 540; }), ErrorCode::Format, "another header size");
            requireRefusal(broken([](Volume& v) { v.magic = "ni1"; }), ErrorCode::Unsupported, "a header without its image");
            requireRefusal(broken([](Volume& v) { v.magic = "xyz"; }), ErrorCode::Unsupported, "an unknown signature");
            requireRefusal(broken([](Volume& v) { v.datatype = 128; v.bitsPerVoxel = 24; }), ErrorCode::Unsupported, "colour voxels");
            requireRefusal(broken([](Volume& v) { v.bitsPerVoxel = 32; }), ErrorCode::Format, "a voxel size that contradicts the type");
            requireRefusal(broken([](Volume& v) { v.dimensions = 1; }), ErrorCode::Format, "one dimension");
            requireRefusal(broken([](Volume& v) { v.dimensions = 8; }), ErrorCode::Format, "eight dimensions");
            requireRefusal(broken([](Volume& v) { v.extents[0] = 0; }), ErrorCode::Format, "a width of 0");
            requireRefusal(broken([](Volume& v) { v.extents[1] = -4; }), ErrorCode::Format, "a negative height");
            requireRefusal(broken([](Volume& v) { v.extents[0] = 9000; }), ErrorCode::Format, "a width beyond the largest frame");
            requireRefusal(broken([](Volume& v) { v.extents[2] = 0; }), ErrorCode::Format, "no slice");
            requireRefusal(broken([](Volume& v) { v.dataOffset = 100.0F; }), ErrorCode::Format, "voxels inside the header");
            requireRefusal(broken([](Volume& v) { v.dataOffset = std::numeric_limits<float>::quiet_NaN(); }), ErrorCode::Format,
                           "a position that is not a number");
            std::vector<std::uint8_t> overstated = sound;
            overstated[46] = 4; // the header now declares four slices, and the file still holds three
            requireRefusal(overstated, ErrorCode::Format, "more slices than the file holds");
            requireRefusal({sound.begin(), sound.end() - 1}, ErrorCode::Format, "a file one byte short");
            requireRefusal(sound, ErrorCode::Unsupported, "a compressed file", "volume.nii.gz");

            const TempFile missing{"missing.nii"};
            const auto absent = NiftiSource::open(missing.path());
            Assertions::require(!absent.has_value() && absent.error().code == ErrorCode::Io, "a missing file is an input/output error");
            const TempFile file{"options.nii"};
            write(file.path(), sound);
            for (const NiftiOptions& options : {NiftiOptions{.origin = Provenance::Replayed}, NiftiOptions{.window = std::pair{5.0, 5.0}},
                                                NiftiOptions{.window = std::pair{9.0, 1.0}}}) {
                const auto refused = NiftiSource::open(file.path(), options);
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument,
                                    "options that cannot be honoured are refused");
            }
        })
        .Execute();
}};

} // namespace
