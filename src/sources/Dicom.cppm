// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.sources.dicom
// Role: a source that reads DICOM images (ADR-015). A multi-frame image becomes the stream of its
//       frames; a folder that holds one series becomes the stream of its images, in the order of
//       their instance numbers.
//
// What is read: files with the DICM mark, in the two uncompressed little-endian transfer
// syntaxes (implicit and explicit value representations), whose pixels are one sample of 8 or 16
// bits, MONOCHROME1 or MONOCHROME2. What is not: compressed pixel data, the retired big-endian
// syntax, colour, enhanced multi-frame objects, and the orientation and position of the images,
// which are ignored: images are shown as stored.
//
// A file is untrusted input, and it holds data about a person. The reader keeps only the elements
// it needs to show pixels; the others, the identity of the patient among them, are skipped without
// being kept. It does nothing else about that identity: it neither removes it from a file nor
// checks that the user may process the file. That is the user's responsibility (ADR-015).

export module worldbolt.sources.dicom;

import std;
import worldbolt.core;
import worldbolt.sources;

namespace worldbolt {

[[nodiscard]] constexpr std::uint32_t dicomTag(std::uint16_t group, std::uint16_t element) noexcept {
    return (static_cast<std::uint32_t>(group) << 16) | element;
}

constexpr std::uint32_t undefinedLength = 0xFFFF'FFFFU;
constexpr std::uint32_t itemTag = dicomTag(0xFFFE, 0xE000);
constexpr std::uint32_t itemEndTag = dicomTag(0xFFFE, 0xE00D);
constexpr std::uint32_t sequenceEndTag = dicomTag(0xFFFE, 0xE0DD);
constexpr std::uint32_t pixelDataTag = dicomTag(0x7FE0, 0x0010);
constexpr int deepestSequence = 16;      ///< Sequences nested deeper than this are refused.
constexpr std::uint32_t longestValue = 1024; ///< The longest value of an element this reader keeps.

constexpr std::string_view implicitLittleEndian = "1.2.840.10008.1.2";
constexpr std::string_view explicitLittleEndian = "1.2.840.10008.1.2.1";

/// What a transfer syntax this reader does not read is called, for the refusal.
[[nodiscard]] std::string_view nameOfTransferSyntax(std::string_view uid) {
    if (uid == "1.2.840.10008.1.2.2") { return "explicit big endian, which is retired"; }
    if (uid == "1.2.840.10008.1.2.1.99") { return "deflated"; }
    if (uid == "1.2.840.10008.1.2.5") { return "run-length encoded"; }
    if (uid.starts_with("1.2.840.10008.1.2.4.5") || uid.starts_with("1.2.840.10008.1.2.4.6") || uid == "1.2.840.10008.1.2.4.70") {
        return "JPEG";
    }
    if (uid.starts_with("1.2.840.10008.1.2.4.8")) { return "JPEG-LS"; }
    if (uid.starts_with("1.2.840.10008.1.2.4.9")) { return "JPEG 2000"; }
    if (uid.starts_with("1.2.840.10008.1.2.4.10")) { return "video"; }
    return "not one this reader knows";
}

/// What the reader keeps of one image file. Nothing here identifies a person.
struct DicomImage {
    std::filesystem::path path;
    std::string series;      ///< Series instance identifier: what the images of one series share.
    std::string modality;    ///< The two letters DICOM gives: "CT", "MR", "US".
    std::string photometric; ///< "MONOCHROME1" or "MONOCHROME2".
    std::optional<std::int64_t> instanceNumber;
    std::uint32_t rows{0};
    std::uint32_t columns{0};
    std::uint32_t frames{1};
    std::uint16_t samples{1};
    std::uint16_t bitsAllocated{0};
    std::uint16_t bitsStored{0};
    std::uint16_t highBit{0};
    std::uint16_t pixelRepresentation{0}; ///< 0: unsigned. 1: two's complement.
    double slope{1.0};
    double intercept{0.0};
    std::optional<double> windowCenter;
    std::optional<double> windowWidth;
    std::optional<double> frameTimeMilliseconds;
    bool enhanced{false};  ///< It keeps its rescale and window per frame, in sequences this reader skips.
    bool hasPixels{false};
    std::uint64_t pixelOffset{0};
    std::uint64_t pixelBytes{0};
};

/// Reads one file from its start, never past its end.
class DicomReader {
public:
    DicomReader(std::ifstream file, std::uint64_t size, std::string name) : file_{std::move(file)}, size_{size}, name_{std::move(name)} {}

    [[nodiscard]] std::uint64_t position() const noexcept { return position_; }
    [[nodiscard]] std::uint64_t remaining() const noexcept { return size_ - position_; }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }

    [[nodiscard]] Result<void> read(std::span<std::uint8_t> out) {
        if (out.size() > remaining()) {
            return fail(ErrorCode::Format, std::format("'{}' ends in the middle of an element", name_));
        }
        file_.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
        if (file_.gcount() != static_cast<std::streamsize>(out.size())) {
            return fail(ErrorCode::Io, std::format("'{}' could not be read", name_));
        }
        position_ += out.size();
        return {};
    }

    [[nodiscard]] Result<void> skip(std::uint64_t bytes) {
        if (bytes > remaining()) {
            return fail(ErrorCode::Format, std::format("'{}' declares an element longer than the file", name_));
        }
        position_ += bytes;
        file_.seekg(static_cast<std::streamoff>(position_));
        return {};
    }

    [[nodiscard]] Result<std::uint16_t> u16() {
        std::array<std::uint8_t, 2> bytes{};
        if (auto got = read(bytes); !got) {
            return std::unexpected(got.error());
        }
        return static_cast<std::uint16_t>(bytes[0] | (bytes[1] << 8));
    }

    [[nodiscard]] Result<std::uint32_t> u32() {
        std::array<std::uint8_t, 4> bytes{};
        if (auto got = read(bytes); !got) {
            return std::unexpected(got.error());
        }
        return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
               (static_cast<std::uint32_t>(bytes[2]) << 16) | (static_cast<std::uint32_t>(bytes[3]) << 24);
    }

    /// Goes back over bytes that were just read.
    void rewind(std::uint64_t bytes) {
        position_ -= std::min(bytes, position_);
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(position_));
    }

    /// A tag: its group, then its element.
    [[nodiscard]] Result<std::uint32_t> tag() {
        const auto group = u16();
        const auto element = u16();
        if (!group || !element) {
            return std::unexpected(!group ? group.error() : element.error());
        }
        return dicomTag(*group, *element);
    }

private:
    std::ifstream file_;
    std::uint64_t size_;
    std::uint64_t position_{0};
    std::string name_;
};

struct ElementHeader {
    std::uint32_t tag{0};
    std::uint32_t length{0}; ///< undefinedLength for a sequence that ends with a delimiter.
};

/// The tag and the length of the next element. With explicit value representations, the two
/// letters of the representation decide how the length is written; items and delimiters never
/// have one.
[[nodiscard]] Result<ElementHeader> readElementHeader(DicomReader& reader, bool explicitRepresentations) {
    const auto tag = reader.tag();
    if (!tag) {
        return std::unexpected(tag.error());
    }
    if (!explicitRepresentations || (*tag >> 16) == 0xFFFE) {
        const auto length = reader.u32();
        if (!length) {
            return std::unexpected(length.error());
        }
        return ElementHeader{*tag, *length};
    }
    std::array<std::uint8_t, 2> representation{};
    if (auto got = reader.read(representation); !got) {
        return std::unexpected(got.error());
    }
    const auto letter = [](std::uint8_t c) { return c >= 'A' && c <= 'Z'; };
    if (!letter(representation[0]) || !letter(representation[1])) {
        return fail(ErrorCode::Format, std::format("'{}' has an element without a value representation at byte {}", reader.name(),
                                                   reader.position() - 2));
    }
    const std::string_view vr{reinterpret_cast<const char*>(representation.data()), 2};
    static constexpr std::array<std::string_view, 13> longForms{"OB", "OD", "OF", "OL", "OV", "OW", "SQ", "UC", "UN", "UR", "UT", "SV", "UV"};
    if (std::ranges::contains(longForms, vr)) {
        if (auto reserved = reader.skip(2); !reserved) {
            return std::unexpected(reserved.error());
        }
        const auto length = reader.u32();
        if (!length) {
            return std::unexpected(length.error());
        }
        return ElementHeader{*tag, *length};
    }
    const auto length = reader.u16();
    if (!length) {
        return std::unexpected(length.error());
    }
    return ElementHeader{*tag, *length};
}

[[nodiscard]] Result<void> skipSequence(DicomReader& reader, bool explicitRepresentations, int depth);

/// Skips the elements of an item that ends with a delimiter.
[[nodiscard]] Result<void> skipItem(DicomReader& reader, bool explicitRepresentations, int depth) {
    for (;;) {
        const auto header = readElementHeader(reader, explicitRepresentations);
        if (!header) {
            return std::unexpected(header.error());
        }
        if (header->tag == itemEndTag) {
            return {};
        }
        if (header->length == undefinedLength) {
            if (auto skipped = skipSequence(reader, explicitRepresentations, depth + 1); !skipped) {
                return skipped;
            }
        } else if (auto skipped = reader.skip(header->length); !skipped) {
            return skipped;
        }
    }
}

/// Skips the items of a sequence that ends with a delimiter.
[[nodiscard]] Result<void> skipSequence(DicomReader& reader, bool explicitRepresentations, int depth) {
    if (depth > deepestSequence) {
        return fail(ErrorCode::Format, std::format("'{}' nests sequences more than {} deep", reader.name(), deepestSequence));
    }
    for (;;) {
        const auto tag = reader.tag();
        const auto length = reader.u32();
        if (!tag || !length) {
            return std::unexpected(!tag ? tag.error() : length.error());
        }
        if (*tag == sequenceEndTag) {
            return {};
        }
        if (*tag != itemTag) {
            return fail(ErrorCode::Format, std::format("'{}' has a sequence that holds something other than items", reader.name()));
        }
        if (*length == undefinedLength) {
            if (auto skipped = skipItem(reader, explicitRepresentations, depth); !skipped) {
                return skipped;
            }
        } else if (auto skipped = reader.skip(*length); !skipped) {
            return skipped;
        }
    }
}

/// The text of a value, without the spaces and the zero bytes that pad it.
[[nodiscard]] std::string trimmed(std::span<const std::uint8_t> value) {
    std::string_view text{reinterpret_cast<const char*>(value.data()), value.size()};
    while (!text.empty() && (text.back() == ' ' || text.back() == '\0')) {
        text.remove_suffix(1);
    }
    while (!text.empty() && text.front() == ' ') {
        text.remove_prefix(1);
    }
    return std::string{text};
}

/// The first of the numbers a value holds, separated by backslashes.
[[nodiscard]] std::optional<double> firstNumber(std::string_view text) {
    text = text.substr(0, text.find('\\'));
    while (!text.empty() && (text.front() == ' ' || text.front() == '+')) {
        text.remove_prefix(1);
    }
    while (!text.empty() && text.back() == ' ') {
        text.remove_suffix(1);
    }
    double value = 0.0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || !std::isfinite(value)) {
        return std::nullopt;
    }
    return value;
}

/// True when the file starts as a DICOM file does: 128 bytes, then the mark "DICM". Nothing else of it is read.
export [[nodiscard]] bool hasDicomMark(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    std::array<char, 132> start{};
    file.read(start.data(), static_cast<std::streamsize>(start.size()));
    return file.gcount() == static_cast<std::streamsize>(start.size()) && std::string_view{start.data() + 128, 4} == "DICM";
}

/// Reads what the reader keeps of one file: the elements that describe its pixels, and where the
/// pixels are. Every length is checked against the file before it is used.
[[nodiscard]] Result<DicomImage> readDicomImage(const std::filesystem::path& path) {
    const std::string name = path.string();
    std::error_code sizeError;
    const std::uintmax_t size = std::filesystem::file_size(path, sizeError);
    std::ifstream file{path, std::ios::binary};
    if (sizeError || !file) {
        return fail(ErrorCode::Io, std::format("cannot open '{}'", name));
    }
    DicomReader reader{std::move(file), size, name};
    std::array<std::uint8_t, 132> start{};
    if (size < start.size() || !reader.read(start).has_value() ||
        std::string_view{reinterpret_cast<const char*>(start.data()) + 128, 4} != "DICM") {
        return fail(ErrorCode::Format, std::format("'{}' is not a DICOM file: it lacks the DICM mark", name));
    }

    DicomImage image;
    image.path = path;
    std::string transferSyntax;
    bool inMetaGroup = true;
    bool explicitRepresentations = true; // the first group always is
    std::vector<std::uint8_t> value;
    while (reader.remaining() >= 8) {
        if (inMetaGroup) {
            // The first group ends where another group starts: the tag is read ahead to know.
            const auto ahead = reader.tag();
            if (!ahead) {
                return std::unexpected(ahead.error());
            }
            reader.rewind(4);
            if ((*ahead >> 16) != 0x0002) {
                inMetaGroup = false;
                if (transferSyntax != implicitLittleEndian && transferSyntax != explicitLittleEndian) {
                    return fail(ErrorCode::Unsupported,
                                std::format("'{}' is in the transfer syntax {} ({}): only the two uncompressed little-endian syntaxes are read",
                                            name, transferSyntax.empty() ? "it does not state" : transferSyntax,
                                            nameOfTransferSyntax(transferSyntax)));
                }
                explicitRepresentations = transferSyntax == explicitLittleEndian;
            }
        }
        const auto header = readElementHeader(reader, explicitRepresentations);
        if (!header) {
            return std::unexpected(header.error());
        }
        if (header->tag == pixelDataTag) {
            if (header->length == undefinedLength) {
                return fail(ErrorCode::Unsupported, std::format("'{}' holds compressed pixel data, which is not read", name));
            }
            if (header->length > reader.remaining()) {
                return fail(ErrorCode::Format, std::format("'{}' is shorter than the pixels it declares", name));
            }
            image.hasPixels = true;
            image.pixelOffset = reader.position();
            image.pixelBytes = header->length;
            break; // nothing after the pixels is needed
        }
        if (header->length == undefinedLength) {
            if (header->tag == dicomTag(0x5200, 0x9229) || header->tag == dicomTag(0x5200, 0x9230)) {
                image.enhanced = true;
            }
            if (auto skipped = skipSequence(reader, explicitRepresentations, 1); !skipped) {
                return std::unexpected(skipped.error());
            }
            continue;
        }
        const bool kept = [&] {
            switch (header->tag) {
            case dicomTag(0x0002, 0x0010): case dicomTag(0x0008, 0x0060): case dicomTag(0x0018, 0x1063):
            case dicomTag(0x0020, 0x000E): case dicomTag(0x0020, 0x0013): case dicomTag(0x0028, 0x0002):
            case dicomTag(0x0028, 0x0004): case dicomTag(0x0028, 0x0008): case dicomTag(0x0028, 0x0010):
            case dicomTag(0x0028, 0x0011): case dicomTag(0x0028, 0x0100): case dicomTag(0x0028, 0x0101):
            case dicomTag(0x0028, 0x0102): case dicomTag(0x0028, 0x0103): case dicomTag(0x0028, 0x1050):
            case dicomTag(0x0028, 0x1051): case dicomTag(0x0028, 0x1052): case dicomTag(0x0028, 0x1053):
                return true;
            default: return false;
            }
        }();
        if (header->tag == dicomTag(0x5200, 0x9229) || header->tag == dicomTag(0x5200, 0x9230)) {
            image.enhanced = true;
        }
        if (!kept) {
            if (auto skipped = reader.skip(header->length); !skipped) {
                return std::unexpected(skipped.error());
            }
            continue;
        }
        if (header->length > longestValue) {
            return fail(ErrorCode::Format, std::format("'{}' has a value of {} bytes where a short one is expected", name, header->length));
        }
        value.resize(header->length);
        if (auto got = reader.read(value); !got) {
            return std::unexpected(got.error());
        }
        const std::string text = trimmed(value);
        const auto number = firstNumber(text);
        const auto unsignedShort = [&]() -> Result<std::uint16_t> {
            if (value.size() != 2) {
                return fail(ErrorCode::Format, std::format("'{}' has a 16-bit value of {} bytes", name, value.size()));
            }
            return static_cast<std::uint16_t>(value[0] | (value[1] << 8));
        };
        const auto needNumber = [&](std::string_view what) -> Result<double> {
            if (!number) {
                return fail(ErrorCode::Format, std::format("'{}' has a {} that is not a number", name, what));
            }
            return *number;
        };
        Result<std::uint16_t> word{std::uint16_t{0}};
        switch (header->tag) {
        case dicomTag(0x0002, 0x0010): transferSyntax = text; break;
        case dicomTag(0x0008, 0x0060): image.modality = text; break;
        case dicomTag(0x0020, 0x000E): image.series = text; break;
        case dicomTag(0x0028, 0x0004): image.photometric = text; break;
        case dicomTag(0x0020, 0x0013):
            if (number && *number == std::floor(*number) && std::abs(*number) < 1e15) {
                image.instanceNumber = static_cast<std::int64_t>(*number);
            }
            break;
        case dicomTag(0x0018, 0x1063): image.frameTimeMilliseconds = number; break;
        case dicomTag(0x0028, 0x1050): image.windowCenter = number; break;
        case dicomTag(0x0028, 0x1051): image.windowWidth = number; break;
        case dicomTag(0x0028, 0x0008): {
            const auto frames = needNumber("number of frames");
            if (!frames || *frames < 1.0 || *frames > 1e7 || *frames != std::floor(*frames)) {
                return fail(ErrorCode::Format, std::format("'{}' declares an invalid number of frames", name));
            }
            image.frames = static_cast<std::uint32_t>(*frames);
            break;
        }
        case dicomTag(0x0028, 0x1052): {
            const auto intercept = needNumber("rescale intercept");
            if (!intercept) {
                return std::unexpected(intercept.error());
            }
            image.intercept = *intercept;
            break;
        }
        case dicomTag(0x0028, 0x1053): {
            const auto slope = needNumber("rescale slope");
            if (!slope || *slope == 0.0) {
                return fail(ErrorCode::Format, std::format("'{}' has a rescale slope that is not a number other than 0", name));
            }
            image.slope = *slope;
            break;
        }
        default:
            word = unsignedShort();
            if (!word) {
                return std::unexpected(word.error());
            }
            switch (header->tag) {
            case dicomTag(0x0028, 0x0002): image.samples = *word; break;
            case dicomTag(0x0028, 0x0010): image.rows = *word; break;
            case dicomTag(0x0028, 0x0011): image.columns = *word; break;
            case dicomTag(0x0028, 0x0100): image.bitsAllocated = *word; break;
            case dicomTag(0x0028, 0x0101): image.bitsStored = *word; break;
            case dicomTag(0x0028, 0x0102): image.highBit = *word; break;
            default: image.pixelRepresentation = *word; break;
            }
            break;
        }
    }
    if (inMetaGroup) {
        return fail(ErrorCode::Format, std::format("'{}' holds nothing after its first group", name));
    }
    return image;
}

/// What an image must be for this reader to show its pixels.
[[nodiscard]] Result<void> checkDicomImage(const DicomImage& image) {
    const std::string name = image.path.string();
    if (!image.hasPixels) {
        return fail(ErrorCode::Format, std::format("'{}' holds no pixel data", name));
    }
    if (image.enhanced) {
        return fail(ErrorCode::Unsupported,
                    std::format("'{}' is an enhanced multi-frame object: it keeps its rescale and its window per frame, which is not read", name));
    }
    if (image.samples != 1 || (image.photometric != "MONOCHROME1" && image.photometric != "MONOCHROME2")) {
        return fail(ErrorCode::Unsupported,
                    std::format("'{}' holds {} sample(s) per pixel with the interpretation '{}': only MONOCHROME1 and MONOCHROME2 are read",
                                name, image.samples, image.photometric));
    }
    if (!FrameGeometry{image.columns, image.rows}.valid()) {
        return fail(ErrorCode::Format, std::format("'{}' declares images of {}x{}", name, image.columns, image.rows));
    }
    if (image.bitsAllocated != 8 && image.bitsAllocated != 16) {
        return fail(ErrorCode::Unsupported, std::format("'{}' allocates {} bits per pixel: only 8 and 16 are read", name, image.bitsAllocated));
    }
    if (image.bitsStored < 1 || image.bitsStored > image.bitsAllocated || image.pixelRepresentation > 1) {
        return fail(ErrorCode::Format, std::format("'{}' declares pixels of {} bits stored in {}", name, image.bitsStored, image.bitsAllocated));
    }
    if (image.highBit != image.bitsStored - 1) {
        return fail(ErrorCode::Unsupported, std::format("'{}' stores its pixels away from the low bits, which is not read", name));
    }
    const std::uint64_t needed = static_cast<std::uint64_t>(image.rows) * image.columns * (image.bitsAllocated / 8U) * image.frames;
    if (image.pixelBytes < needed) {
        return fail(ErrorCode::Format,
                    std::format("'{}' holds {} bytes of pixels for {} frame(s) that need {}", name, image.pixelBytes, image.frames, needed));
    }
    return {};
}

} // namespace worldbolt

export namespace worldbolt {

struct DicomOptions {
    /// What the data was when it was produced. A file in a clinical format is taken to hold real
    /// data unless the user says otherwise.
    Provenance origin{Provenance::Real};
    /// The values shown as black and as white, after the rescale the file states (Hounsfield units
    /// for a CT). Absent: the window the first image states, and failing that the smallest and the
    /// largest value of the stream.
    std::optional<std::pair<double, double>> window{};
};

class DicomSource final : public Source {
public:
    /// The most images a folder may hold.
    static constexpr std::size_t maxImages = 100'000;

    /// Opens one image file, or a folder that holds the images of one series.
    ///
    /// Fails with Format for a file that breaks the layout of DICOM or contradicts itself, with
    /// Unsupported for what is outside this reader (a compressed or big-endian transfer syntax,
    /// colour, an enhanced object, several series in one folder), and with Io for what cannot be
    /// opened.
    [[nodiscard]] static Result<std::unique_ptr<DicomSource>> open(const std::filesystem::path& path, const DicomOptions& options = {}) {
        if (options.origin == Provenance::Replayed) {
            return fail(ErrorCode::InvalidArgument, "the origin of an image cannot be 'replayed'");
        }
        if (options.window && !(options.window->first < options.window->second)) {
            return fail(ErrorCode::InvalidArgument, "the window of an image needs a low value below its high value");
        }
        std::error_code statusError;
        const bool folder = std::filesystem::is_directory(path, statusError);
        std::vector<DicomImage> images;
        bool byInstanceNumber = false;
        if (folder) {
            auto series = readSeries(path);
            if (!series) {
                return std::unexpected(series.error());
            }
            images = std::move(series->first);
            byInstanceNumber = series->second;
        } else {
            auto image = readDicomImage(path);
            if (!image) {
                return std::unexpected(image.error());
            }
            if (auto checked = checkDicomImage(*image); !checked) {
                return std::unexpected(checked.error());
            }
            images.push_back(std::move(*image));
        }

        const DicomImage& first = images.front();
        const FrameGeometry geometry{first.columns, first.rows};
        std::unique_ptr<DicomSource> source{new DicomSource{std::move(images), geometry}};
        const DicomImage& kept = source->images_.front();
        double framesPerSecond = 0.0;
        if (!folder && kept.frames > 1 && kept.frameTimeMilliseconds && *kept.frameTimeMilliseconds > 0.0) {
            framesPerSecond = 1000.0 / *kept.frameTimeMilliseconds;
        }
        source->description_ = {
            .name = folder ? std::format("DICOM series, images in the order of their {} (orientation not applied)",
                                         byInstanceNumber ? "instance numbers" : "file names")
                    : kept.frames > 1 ? std::string{"DICOM multi-frame image, frames as stored (orientation not applied)"}
                                      : std::string{"DICOM image, as stored (orientation not applied)"},
            .geometry = geometry,
            .modality = modalityOf(kept.modality),
            .provenance = options.origin,
            .origin = options.origin,
            .framesPerSecond = framesPerSecond};
        if (options.window) {
            source->low_ = options.window->first;
            source->high_ = options.window->second;
            source->windowFrom_ = "the user";
        } else if (kept.windowCenter && kept.windowWidth && *kept.windowWidth >= 1.0) {
            // The linear window of DICOM: the values from c - 0.5 - (w - 1) / 2 to c - 0.5 + (w - 1) / 2.
            const double half = (*kept.windowWidth - 1.0) / 2.0;
            source->low_ = *kept.windowCenter - 0.5 - half;
            source->high_ = *kept.windowCenter - 0.5 + half;
            if (!(source->low_ < source->high_)) {
                source->high_ = source->low_ + 1.0;
            }
            source->windowFrom_ = "the first image";
        } else if (auto ranged = source->findRange(); !ranged) {
            return std::unexpected(ranged.error());
        }
        return source;
    }

    [[nodiscard]] const StreamDescription& description() const noexcept override { return description_; }
    /// The frames of the stream: those of the image, or one per image of the series.
    [[nodiscard]] std::uint64_t frameCount() const noexcept { return frames_; }
    /// The values shown as black and as white, after the rescale.
    [[nodiscard]] std::pair<double, double> window() const noexcept { return {low_, high_}; }
    /// Where that window comes from: "the user", "the first image" or "the range of the values".
    [[nodiscard]] std::string_view windowFrom() const noexcept { return windowFrom_; }

    [[nodiscard]] Result<Frame> next() override {
        if (index_ >= frames_) {
            return fail(ErrorCode::EndOfStream, "there is no more image");
        }
        const DicomImage& image = imageOf(index_);
        if (auto read = readFrame(index_); !read) {
            return std::unexpected(read.error());
        }
        // Without a frame rate, images are not instants: each is given the time of its rank at one a second.
        const double seconds = description_.framesPerSecond > 0.0 ? static_cast<double>(index_) / description_.framesPerSecond
                                                                  : static_cast<double>(index_);
        auto frame = Frame::create(description_.geometry, index_,
                                   std::chrono::duration_cast<Timestamp>(std::chrono::duration<double>{seconds}));
        if (!frame) {
            return frame;
        }
        const auto pixels = frame->pixels();
        const double span = high_ - low_;
        const bool inverted = image.photometric == "MONOCHROME1"; // there the smallest value is white
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            const double shown = std::clamp((valueAt(image, i) - low_) / span, 0.0, 1.0);
            pixels[i] = static_cast<float>(inverted ? 1.0 - shown : shown);
        }
        ++index_;
        return frame;
    }

private:
    DicomSource(std::vector<DicomImage> images, FrameGeometry geometry)
        : images_{std::move(images)}, buffer_(geometry.pixelCount() * (images_.front().bitsAllocated / 8U)) {
        frames_ = images_.size() == 1 ? images_.front().frames : images_.size();
    }

    [[nodiscard]] static Modality modalityOf(std::string_view letters) {
        if (letters == "US" || letters == "IVUS") { return Modality::Ultrasound; }
        if (letters == "CT") { return Modality::ComputedTomography; }
        if (letters == "MR") { return Modality::MagneticResonance; }
        if (letters == "CR" || letters == "DX" || letters == "XA" || letters == "RF" || letters == "MG") { return Modality::Radiograph; }
        return Modality::Unknown;
    }

    /// The images of the one series a folder holds, and whether they are in the order of their
    /// instance numbers. Files without the DICM mark are not DICOM and are left aside, and so are
    /// DICOM files without pixels, such as a directory of the medium. A DICOM file that cannot be
    /// read refuses the whole folder: a series with a missing image would be shown as complete.
    [[nodiscard]] static Result<std::pair<std::vector<DicomImage>, bool>> readSeries(const std::filesystem::path& folder) {
        std::vector<std::filesystem::path> files;
        std::error_code listError;
        for (std::filesystem::directory_iterator entry{folder, listError}, end; !listError && entry != end; entry.increment(listError)) {
            std::error_code kindError;
            if (entry->is_regular_file(kindError) && hasDicomMark(entry->path())) {
                files.push_back(entry->path());
                if (files.size() > maxImages) {
                    return fail(ErrorCode::Unsupported, std::format("'{}' holds more than {} DICOM files", folder.string(), maxImages));
                }
            }
        }
        if (listError) {
            return fail(ErrorCode::Io, std::format("cannot list '{}'", folder.string()));
        }
        std::ranges::sort(files);
        std::vector<DicomImage> images;
        std::set<std::string> series;
        for (const std::filesystem::path& file : files) {
            auto image = readDicomImage(file);
            if (!image) {
                return std::unexpected(image.error());
            }
            if (!image->hasPixels) {
                continue;
            }
            if (auto checked = checkDicomImage(*image); !checked) {
                return std::unexpected(checked.error());
            }
            series.insert(image->series);
            images.push_back(std::move(*image));
        }
        if (images.empty()) {
            return fail(ErrorCode::Format, std::format("'{}' holds no DICOM image", folder.string()));
        }
        if (series.size() != 1) {
            return fail(ErrorCode::Unsupported,
                        std::format("'{}' holds the images of {} series: give the folder of one series", folder.string(), series.size()));
        }
        const DicomImage& first = images.front();
        for (const DicomImage& image : images) {
            if (image.frames != 1) {
                return fail(ErrorCode::Unsupported, std::format("'{}' is a multi-frame image inside a series: open it alone", image.path.string()));
            }
            if (image.rows != first.rows || image.columns != first.columns || image.bitsAllocated != first.bitsAllocated ||
                image.photometric != first.photometric) {
                return fail(ErrorCode::Unsupported,
                            std::format("'{}' does not have the size or the pixels of the first image of its series", image.path.string()));
            }
        }
        const bool numbered = std::ranges::all_of(images, [](const DicomImage& image) { return image.instanceNumber.has_value(); });
        if (numbered) {
            std::ranges::stable_sort(images, {}, [](const DicomImage& image) { return *image.instanceNumber; });
        }
        return std::pair{std::move(images), numbered};
    }

    [[nodiscard]] const DicomImage& imageOf(std::uint64_t frame) const noexcept {
        return images_.size() == 1 ? images_.front() : images_[static_cast<std::size_t>(frame)];
    }

    /// Reads the stored pixels of one frame of the stream into the buffer.
    [[nodiscard]] Result<void> readFrame(std::uint64_t frame) {
        const DicomImage& image = imageOf(frame);
        const std::uint64_t within = images_.size() == 1 ? frame : 0;
        std::ifstream file{image.path, std::ios::binary};
        file.seekg(static_cast<std::streamoff>(image.pixelOffset + within * buffer_.size()));
        file.read(reinterpret_cast<char*>(buffer_.data()), static_cast<std::streamsize>(buffer_.size()));
        if (!file || file.gcount() != static_cast<std::streamsize>(buffer_.size())) {
            return fail(ErrorCode::Io, std::format("frame {} could not be read from '{}'", frame, image.path.string()));
        }
        return {};
    }

    /// Pixel `i` of the buffer as the value the file means: its stored bits, signed or not, then
    /// the rescale of its image.
    [[nodiscard]] double valueAt(const DicomImage& image, std::size_t i) const noexcept {
        std::uint32_t stored = image.bitsAllocated == 8 ? buffer_[i]
                                                        : static_cast<std::uint32_t>(buffer_[2 * i] | (buffer_[2 * i + 1] << 8));
        stored &= (1U << image.bitsStored) - 1U;
        double value = static_cast<double>(stored);
        if (image.pixelRepresentation == 1 && (stored & (1U << (image.bitsStored - 1U))) != 0) {
            value -= static_cast<double>(1U << image.bitsStored);
        }
        return value * image.slope + image.intercept;
    }

    /// The smallest and the largest value of the stream, read frame by frame.
    [[nodiscard]] Result<void> findRange() {
        double low = std::numeric_limits<double>::infinity();
        double high = -std::numeric_limits<double>::infinity();
        const std::size_t pixelCount = description_.geometry.pixelCount();
        for (std::uint64_t frame = 0; frame < frames_; ++frame) {
            if (auto read = readFrame(frame); !read) {
                return read;
            }
            const DicomImage& image = imageOf(frame);
            for (std::size_t i = 0; i < pixelCount; ++i) {
                const double value = valueAt(image, i);
                low = std::min(low, value);
                high = std::max(high, value);
            }
        }
        // Images of one value are shown black, over a span that divides.
        low_ = low;
        high_ = low < high ? high : low + 1.0;
        windowFrom_ = "the range of the values";
        return {};
    }

    std::vector<DicomImage> images_;
    StreamDescription description_;
    std::uint64_t frames_{0};
    double low_{0.0};
    double high_{1.0};
    std::string_view windowFrom_{"the range of the values"};
    std::vector<std::uint8_t> buffer_;
    std::uint64_t index_{0};
};

} // namespace worldbolt
