// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/sources
// Role: builds the bytes of DICOM files for the scenarios, element by element, so that no image of
//       a person is needed to test the reader. Included after `import std;`.

#pragma once

namespace worldbolt::test {

/// The bytes of one DICOM file being written: the 128 bytes and the mark, the first group with the
/// transfer syntax, then whatever the scenario appends.
class DicomBytes {
public:
    /// `explicitRepresentations` is how the elements after the first group are written; the
    /// transfer syntax written in the first group is `transferSyntax`, whatever it is.
    DicomBytes(std::string_view transferSyntax, bool explicitRepresentations) : explicit_{explicitRepresentations} {
        bytes_.assign(128, 0);
        for (const char c : std::string_view{"DICM"}) {
            bytes_.push_back(static_cast<std::uint8_t>(c));
        }
        const bool written = explicit_;
        explicit_ = true; // the first group always has explicit representations
        text(0x0002, 0x0010, "UI", transferSyntax);
        explicit_ = written;
    }

    DicomBytes& word(std::uint16_t group, std::uint16_t element, std::uint16_t value) {
        const std::array<std::uint8_t, 2> bytes{static_cast<std::uint8_t>(value & 0xFF), static_cast<std::uint8_t>(value >> 8)};
        return element_(group, element, "US", bytes);
    }

    /// A text value, padded to an even length: with a zero byte for an identifier, a space otherwise.
    DicomBytes& text(std::uint16_t group, std::uint16_t element, std::string_view representation, std::string_view value) {
        std::vector<std::uint8_t> bytes{value.begin(), value.end()};
        if (bytes.size() % 2 != 0) {
            bytes.push_back(representation == "UI" ? std::uint8_t{0} : std::uint8_t{' '});
        }
        return element_(group, element, representation, bytes);
    }

    DicomBytes& binary(std::uint16_t group, std::uint16_t element, std::string_view representation, std::span<const std::uint8_t> value) {
        return element_(group, element, representation, value);
    }

    /// An element whose header declares `declared` bytes and which is followed by `value`.
    DicomBytes& lying(std::uint16_t group, std::uint16_t element, std::string_view representation, std::uint32_t declared,
                      std::span<const std::uint8_t> value) {
        header(group, element, representation, declared);
        bytes_.insert(bytes_.end(), value.begin(), value.end());
        return *this;
    }

    /// A sequence of one item holding `content`, which is elements written by another DicomBytes
    /// (see `elements`). With `delimited`, the sequence and its item end with delimiters instead of
    /// stating their lengths.
    DicomBytes& sequence(std::uint16_t group, std::uint16_t element, std::span<const std::uint8_t> content, bool delimited) {
        if (!delimited) {
            header(group, element, "SQ", static_cast<std::uint32_t>(content.size() + 8));
            tag(0xFFFE, 0xE000);
            u32(static_cast<std::uint32_t>(content.size()));
            bytes_.insert(bytes_.end(), content.begin(), content.end());
            return *this;
        }
        header(group, element, "SQ", 0xFFFF'FFFFU);
        tag(0xFFFE, 0xE000);
        u32(0xFFFF'FFFFU);
        bytes_.insert(bytes_.end(), content.begin(), content.end());
        tag(0xFFFE, 0xE00D);
        u32(0);
        tag(0xFFFE, 0xE0DD);
        u32(0);
        return *this;
    }

    DicomBytes& raw(std::span<const std::uint8_t> bytes) {
        bytes_.insert(bytes_.end(), bytes.begin(), bytes.end());
        return *this;
    }

    /// The elements written after the first group, alone: what an item of a sequence holds.
    [[nodiscard]] std::vector<std::uint8_t> elements() const {
        // 128 bytes, the mark, then the transfer syntax element: 8 bytes of header and its padded value.
        const std::size_t value = static_cast<std::size_t>(bytes_[138] | (bytes_[139] << 8));
        return {bytes_.begin() + 140 + static_cast<std::ptrdiff_t>(value), bytes_.end()};
    }

    [[nodiscard]] const std::vector<std::uint8_t>& bytes() const noexcept { return bytes_; }

    void write(const std::filesystem::path& path) const {
        std::ofstream file{path, std::ios::binary};
        file.write(reinterpret_cast<const char*>(bytes_.data()), static_cast<std::streamsize>(bytes_.size()));
    }

private:
    void u16(std::uint16_t value) {
        bytes_.push_back(static_cast<std::uint8_t>(value & 0xFF));
        bytes_.push_back(static_cast<std::uint8_t>(value >> 8));
    }
    void u32(std::uint32_t value) {
        u16(static_cast<std::uint16_t>(value & 0xFFFF));
        u16(static_cast<std::uint16_t>(value >> 16));
    }
    void tag(std::uint16_t group, std::uint16_t element) {
        u16(group);
        u16(element);
    }
    void header(std::uint16_t group, std::uint16_t element, std::string_view representation, std::uint32_t length) {
        tag(group, element);
        if (!explicit_) {
            u32(length);
            return;
        }
        bytes_.push_back(static_cast<std::uint8_t>(representation[0]));
        bytes_.push_back(static_cast<std::uint8_t>(representation[1]));
        static constexpr std::array<std::string_view, 7> longForms{"OB", "OW", "OF", "SQ", "UT", "UN", "UC"};
        if (std::ranges::contains(longForms, representation)) {
            u16(0);
            u32(length);
        } else {
            u16(static_cast<std::uint16_t>(length));
        }
    }
    DicomBytes& element_(std::uint16_t group, std::uint16_t element, std::string_view representation, std::span<const std::uint8_t> value) {
        header(group, element, representation, static_cast<std::uint32_t>(value.size()));
        bytes_.insert(bytes_.end(), value.begin(), value.end());
        return *this;
    }

    std::vector<std::uint8_t> bytes_;
    bool explicit_;
};

/// What a scenario says of the image it wants written.
struct DicomImageSpec {
    bool explicitRepresentations{true};
    std::uint16_t rows{2};
    std::uint16_t columns{3};
    std::uint32_t frames{1};
    std::uint16_t bitsAllocated{16};
    std::uint16_t bitsStored{16};
    std::optional<std::uint16_t> highBit{}; ///< Absent: the bit above the stored ones, as usual.
    std::uint16_t samples{1};
    bool isSigned{false};
    std::string photometric{"MONOCHROME2"};
    std::string modality{"CT"};
    std::string series{"1.2.826.0.1.3680043.10.999.1"};
    std::optional<int> instanceNumber{};
    std::optional<std::string> slope{};
    std::optional<std::string> intercept{};
    std::optional<std::string> windowCenter{};
    std::optional<std::string> windowWidth{};
    std::optional<std::string> frameTime{};
    std::vector<int> values{}; ///< Row by row, frame after frame. Missing ones are 0.
};

/// Appends the elements that describe the pixels of `spec`, without the pixels.
inline void appendImageElements(DicomBytes& file, const DicomImageSpec& spec) {
    file.text(0x0008, 0x0060, "CS", spec.modality);
    if (spec.frameTime) {
        file.text(0x0018, 0x1063, "DS", *spec.frameTime);
    }
    file.text(0x0020, 0x000E, "UI", spec.series);
    if (spec.instanceNumber) {
        file.text(0x0020, 0x0013, "IS", std::to_string(*spec.instanceNumber));
    }
    file.word(0x0028, 0x0002, spec.samples).text(0x0028, 0x0004, "CS", spec.photometric);
    if (spec.frames != 1) {
        file.text(0x0028, 0x0008, "IS", std::to_string(spec.frames));
    }
    file.word(0x0028, 0x0010, spec.rows).word(0x0028, 0x0011, spec.columns);
    file.word(0x0028, 0x0100, spec.bitsAllocated).word(0x0028, 0x0101, spec.bitsStored);
    file.word(0x0028, 0x0102, spec.highBit.value_or(static_cast<std::uint16_t>(spec.bitsStored - 1)));
    file.word(0x0028, 0x0103, spec.isSigned ? 1 : 0);
    if (spec.windowCenter) {
        file.text(0x0028, 0x1050, "DS", *spec.windowCenter);
    }
    if (spec.windowWidth) {
        file.text(0x0028, 0x1051, "DS", *spec.windowWidth);
    }
    if (spec.intercept) {
        file.text(0x0028, 0x1052, "DS", *spec.intercept);
    }
    if (spec.slope) {
        file.text(0x0028, 0x1053, "DS", *spec.slope);
    }
}

/// A file that describes the pixels of `spec` and does not hold them yet.
inline DicomBytes dicomHeader(const DicomImageSpec& spec) {
    DicomBytes file{spec.explicitRepresentations ? "1.2.840.10008.1.2.1" : "1.2.840.10008.1.2", spec.explicitRepresentations};
    appendImageElements(file, spec);
    return file;
}

/// The stored pixels of `spec`, little endian.
inline std::vector<std::uint8_t> dicomPixels(const DicomImageSpec& spec) {
    const std::size_t count = static_cast<std::size_t>(spec.rows) * spec.columns * spec.frames;
    std::vector<std::uint8_t> pixels;
    for (std::size_t i = 0; i < count; ++i) {
        const auto stored = static_cast<std::uint16_t>(i < spec.values.size() ? spec.values[i] : 0);
        pixels.push_back(static_cast<std::uint8_t>(stored & 0xFF));
        if (spec.bitsAllocated == 16) {
            pixels.push_back(static_cast<std::uint8_t>(stored >> 8));
        }
    }
    if (pixels.size() % 2 != 0) {
        pixels.push_back(0);
    }
    return pixels;
}

/// A whole image file.
inline DicomBytes dicomImage(const DicomImageSpec& spec) {
    DicomBytes file = dicomHeader(spec);
    file.binary(0x7FE0, 0x0010, spec.bitsAllocated == 16 ? "OW" : "OB", dicomPixels(spec));
    return file;
}

} // namespace worldbolt::test
