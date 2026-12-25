// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.sources.metaimage
// Role: a source that reads a MetaImage file (.mha), the format several public sets of ultrasound
//       sequences are distributed in (roadmap, D1; docs/datasets.md): a header of text, one
//       "Key = Value" a line, then the elements. A file of two dimensions is one frame; of three,
//       one frame for each plane along the last, in the order they are stored.
//
// What is read: elements that follow the header in the same file, of one channel, as integers of
// 8, 16 or 32 bits or floats of 32 or 64 bits, in either byte order; as they are, or compressed in
// the zlib format, all frames in one stream, which is how the format does it. A compressed file is
// read once whole when it is opened, to find it damaged there and not in the middle of a session.
//
// What is not, and is refused with the reason: elements in another file; several channels. And what is ignored: every other line of the header. A file of a tracked
// sequence states a pose of the probe for each frame there: it is not read, and no action is
// made of it. The format gives the spacing of the elements and no unit for it: nothing is stated
// of what a column covers.
//
// As for the other clinical formats, the reader keeps the elements it needs to show pixels and
// nothing else of the header; this is not de-identification, and what the data is, real or not,
// is for whoever gives the file to say (ADR-010).

export module worldbolt.sources.metaimage;

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.inflate;

namespace worldbolt {

/// The header of a MetaImage file is text: this is the most of it that is read.
constexpr std::size_t metaImageHeaderLimit = 1U << 20;

/// What an element is, among the types this reader accepts.
enum class MetaElement : std::uint8_t { Unsigned8, Signed8, Unsigned16, Signed16, Unsigned32, Signed32, Float32, Float64 };

[[nodiscard]] constexpr std::size_t bytesOf(MetaElement element) noexcept {
    switch (element) {
    case MetaElement::Unsigned8:
    case MetaElement::Signed8: return 1;
    case MetaElement::Unsigned16:
    case MetaElement::Signed16: return 2;
    case MetaElement::Unsigned32:
    case MetaElement::Signed32:
    case MetaElement::Float32: return 4;
    case MetaElement::Float64: return 8;
    }
    return 0;
}

/// One element as a number.
[[nodiscard]] double elementOf(const std::uint8_t* bytes, MetaElement element, bool bigEndian) {
    const std::size_t size = bytesOf(element);
    std::uint64_t raw = 0;
    for (std::size_t i = 0; i < size; ++i) {
        raw = (raw << 8) | bytes[bigEndian ? i : size - 1 - i];
    }
    switch (element) {
    case MetaElement::Unsigned8: return static_cast<double>(static_cast<std::uint8_t>(raw));
    case MetaElement::Signed8: return static_cast<double>(static_cast<std::int8_t>(raw));
    case MetaElement::Unsigned16: return static_cast<double>(static_cast<std::uint16_t>(raw));
    case MetaElement::Signed16: return static_cast<double>(static_cast<std::int16_t>(raw));
    case MetaElement::Unsigned32: return static_cast<double>(static_cast<std::uint32_t>(raw));
    case MetaElement::Signed32: return static_cast<double>(static_cast<std::int32_t>(raw));
    case MetaElement::Float32: return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(raw)));
    case MetaElement::Float64: return std::bit_cast<double>(raw);
    }
    return 0.0;
}

/// Where a value is between the black and the white of a window, from 0 to 1. Halves are taken
/// before the difference: the span of two finite values is then finite, whatever they are. A
/// value that is not a number is shown black, and so is everything when the window has no span.
[[nodiscard]] float shownIn(double value, double low, double high) noexcept {
    const double span = high * 0.5 - low * 0.5;
    if (std::isnan(value) || !(span > 0.0)) {
        return 0.0F;
    }
    return static_cast<float>(std::clamp((value * 0.5 - low * 0.5) / span, 0.0, 1.0));
}

[[nodiscard]] std::string_view trimmed(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r");
    if (first == std::string_view::npos) {
        return {};
    }
    return text.substr(first, text.find_last_not_of(" \t\r") - first + 1);
}

} // namespace worldbolt

export namespace worldbolt {

struct MetaImageOptions {
    /// The format does not say which modality produced an image: the user does.
    Modality modality{Modality::Unknown};
    /// What the data was when it was produced. A file in a format of acquired images is taken to
    /// hold real data unless the user says otherwise.
    Provenance origin{Provenance::Real};
    /// The values shown as black and as white. Absent: the smallest and the largest value of the file.
    std::optional<std::pair<double, double>> window{};
};

class MetaImageSource final : public Source {
public:
    [[nodiscard]] static Result<std::unique_ptr<MetaImageSource>> open(const std::filesystem::path& path, const MetaImageOptions& options = {}) {
        if (options.origin == Provenance::Replayed) {
            return fail(ErrorCode::InvalidArgument, "the origin of an image cannot be 'replayed'");
        }
        if (options.window && !(options.window->first < options.window->second)) {
            return fail(ErrorCode::InvalidArgument, "the window of an image needs a low value below its high value");
        }
        std::ifstream file{path, std::ios::binary};
        if (!file) {
            return fail(ErrorCode::Io, std::format("cannot open '{}'", path.string()));
        }
        const auto wrong = [&](ErrorCode code, std::string_view what) { return fail(code, std::format("'{}' {}", path.string(), what)); };
        // The header: lines of "Key = Value", up to the one that says where the elements are.
        std::optional<std::size_t> dimensions;
        std::vector<std::uint64_t> extents;
        std::optional<MetaElement> element;
        bool bigEndian = false;
        bool binary = true;
        bool compressed = false;
        std::optional<std::uint64_t> compressedBytes; // as the header says it, when it does
        bool located = false;
        std::string line;
        std::size_t read = 0;
        while (!located) {
            line.clear();
            for (char c = 0; file.get(c);) {
                if (++read > metaImageHeaderLimit) {
                    return wrong(ErrorCode::Format, "has a header longer than a MetaImage header is: it is not read further");
                }
                if (c == '\n') {
                    break;
                }
                if (c == '\0') {
                    return wrong(ErrorCode::Format, "is not a MetaImage file: its header is not text");
                }
                line.push_back(c);
            }
            if (!file && line.empty()) {
                return wrong(ErrorCode::Format, "ends before its header says where its elements are");
            }
            const std::size_t equals = line.find('=');
            if (equals == std::string::npos) {
                if (trimmed(line).empty()) {
                    continue;
                }
                return wrong(ErrorCode::Format, "is not a MetaImage file: a line of its header has no '='");
            }
            const std::string_view key = trimmed(std::string_view{line}.substr(0, equals));
            const std::string_view value = trimmed(std::string_view{line}.substr(equals + 1));
            const auto yes = [&] { return value == "True" || value == "true" || value == "TRUE"; };
            const auto whole = [&](std::string_view text) -> std::optional<std::uint64_t> {
                std::uint64_t number = 0;
                const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), number);
                return error == std::errc{} && end == text.data() + text.size() ? std::optional{number} : std::nullopt;
            };
            if (key == "ObjectType") {
                if (value != "Image") {
                    return wrong(ErrorCode::Unsupported, "is not an image: only MetaImage files of the object type Image are read");
                }
            } else if (key == "NDims") {
                const auto count = whole(value);
                if (!count || *count < 2 || *count > 3) {
                    return wrong(ErrorCode::Unsupported, std::format("declares '{}' dimensions: images of 2 dimensions and sequences of 3 are read", value));
                }
                dimensions = static_cast<std::size_t>(*count);
            } else if (key == "DimSize") {
                extents.clear();
                // Sizes separated by spaces or tabulations, as many as there are.
                for (std::size_t at = value.find_first_not_of(" \t"); at != std::string_view::npos;) {
                    const std::size_t end = value.find_first_of(" \t", at);
                    const std::string_view text = value.substr(at, end == std::string_view::npos ? end : end - at);
                    at = end == std::string_view::npos ? end : value.find_first_not_of(" \t", end);
                    const auto extent = whole(text);
                    if (!extent || *extent == 0 || *extent > 0xFFFF'FFFFULL) {
                        return wrong(ErrorCode::Format, std::format("declares a dimension of '{}'", text));
                    }
                    extents.push_back(*extent);
                }
            } else if (key == "ElementType") {
                static constexpr std::array<std::pair<std::string_view, MetaElement>, 8> known{
                    {{"MET_UCHAR", MetaElement::Unsigned8}, {"MET_CHAR", MetaElement::Signed8}, {"MET_USHORT", MetaElement::Unsigned16},
                     {"MET_SHORT", MetaElement::Signed16}, {"MET_UINT", MetaElement::Unsigned32}, {"MET_INT", MetaElement::Signed32},
                     {"MET_FLOAT", MetaElement::Float32}, {"MET_DOUBLE", MetaElement::Float64}}};
                const auto found = std::ranges::find(known, value, [](const auto& entry) { return entry.first; });
                if (found == known.end()) {
                    return wrong(ErrorCode::Unsupported, std::format("holds elements of the type {}, which is not read", value));
                }
                element = found->second;
            } else if (key == "ElementNumberOfChannels") {
                if (whole(value) != 1U) {
                    return wrong(ErrorCode::Unsupported, std::format("holds {} channels for each element: images of one channel are read", value));
                }
            } else if (key == "BinaryData") {
                binary = yes();
            } else if (key == "BinaryDataByteOrderMSB" || key == "ElementByteOrderMSB") {
                bigEndian = yes();
            } else if (key == "CompressedData") {
                compressed = yes();
            } else if (key == "CompressedDataSize") {
                compressedBytes = whole(value);
                if (!compressedBytes) {
                    return wrong(ErrorCode::Format, std::format("declares compressed elements of '{}' bytes", value));
                }
            } else if (key == "HeaderSize") {
                return wrong(ErrorCode::Unsupported, "places its elements by a header size: only elements that follow the header are read");
            } else if (key == "ElementDataFile") {
                if (value != "LOCAL") {
                    return wrong(ErrorCode::Unsupported, "keeps its elements in another file: only elements that follow the header in the same file are read");
                }
                located = true;
            }
            // Every other line is ignored: nothing else of the header is kept.
        }
        if (!binary) {
            return wrong(ErrorCode::Unsupported, "holds its elements as text: only binary elements are read");
        }
        if (!dimensions || !element || extents.empty()) {
            return wrong(ErrorCode::Format, "does not declare its dimensions, their sizes and the type of its elements");
        }
        if (extents.size() != *dimensions) {
            return wrong(ErrorCode::Format, std::format("declares {} dimensions and the sizes of {}", *dimensions, extents.size()));
        }
        const FrameGeometry geometry{static_cast<std::uint32_t>(extents[0]), static_cast<std::uint32_t>(extents[1])};
        if (!geometry.valid()) {
            return wrong(ErrorCode::Format, std::format("declares frames of {}x{}", extents[0], extents[1]));
        }
        const std::uint64_t frames = extents.size() == 3 ? extents[2] : 1;
        const auto dataOffset = static_cast<std::uint64_t>(read);
        std::error_code sizeError;
        const std::uintmax_t fileBytes = std::filesystem::file_size(path, sizeError);
        const std::uint64_t frameBytes = static_cast<std::uint64_t>(geometry.pixelCount()) * bytesOf(*element);
        if (sizeError || fileBytes < dataOffset || frames > (std::numeric_limits<std::uint64_t>::max() - dataOffset) / frameBytes) {
            return wrong(ErrorCode::Format, "is shorter than the frames it declares");
        }
        std::uint64_t stored = fileBytes - dataOffset;
        if (compressed) {
            if (compressedBytes && *compressedBytes > stored) {
                return wrong(ErrorCode::Format, "is shorter than the compressed elements it declares");
            }
            stored = compressedBytes.value_or(stored);
        }
        // Before anything is held for a frame: a few bytes cannot stand for the frames of a large header.
        if (compressed ? frames * frameBytes / mostInflation > stored : stored < frames * frameBytes) {
            return wrong(ErrorCode::Format, "is shorter than the frames it declares");
        }
        std::unique_ptr<MetaImageSource> source{new MetaImageSource{std::move(file), path, geometry, frames, dataOffset, *element, bigEndian}};
        if (compressed) {
            source->compressedBytes_ = stored;
        }
        source->description_ = {.name = "MetaImage, frames as stored (orientation and spacing not applied)",
                                .geometry = geometry,
                                .modality = options.modality,
                                .provenance = options.origin,
                                .origin = options.origin,
                                .framesPerSecond = 0.0};
        if (options.window) {
            source->low_ = options.window->first;
            source->high_ = options.window->second;
            if (auto whole = source->readWhole(); !whole) {
                return std::unexpected(whole.error());
            }
        } else if (auto ranged = source->findRange(); !ranged) {
            return std::unexpected(ranged.error());
        }
        return source;
    }

    [[nodiscard]] const StreamDescription& description() const noexcept override { return description_; }
    [[nodiscard]] std::uint64_t frameCount() const noexcept { return frames_; }
    /// The values shown as black and as white.
    [[nodiscard]] std::pair<double, double> window() const noexcept { return {low_, high_}; }

    [[nodiscard]] Result<Frame> next() override {
        if (index_ >= frames_) {
            return fail(ErrorCode::EndOfStream, "the file has no more frame");
        }
        if (auto read = readFrame(index_); !read) {
            return std::unexpected(read.error());
        }
        // The file does not say when its frames were taken: each is given the time of its rank at one frame a second.
        auto frame = Frame::create(description_.geometry, index_, std::chrono::seconds{static_cast<std::int64_t>(index_)});
        if (!frame) {
            return frame;
        }
        const auto pixels = frame->pixels();
        const std::size_t size = bytesOf(element_);
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = flat_ ? 0.0F : shownIn(elementOf(buffer_.data() + i * size, element_, bigEndian_), low_, high_);
        }
        ++index_;
        return frame;
    }

private:
    MetaImageSource(std::ifstream file, std::filesystem::path path, FrameGeometry geometry, std::uint64_t frames, std::uint64_t dataOffset, MetaElement element,
                    bool bigEndian)
        : file_{std::move(file)}, path_{std::move(path)}, frames_{frames}, dataOffset_{dataOffset}, element_{element}, bigEndian_{bigEndian},
          buffer_(geometry.pixelCount() * bytesOf(element)) {}

    /// The next frame of the compressed stream, which is read in order: from its beginning again when a frame before is asked.
    [[nodiscard]] Result<void> inflateFrame(std::uint64_t index) {
        const auto named = [&](const Error& error) { return fail(error.code, std::format("'{}' cannot be read: {}", path_.string(), error.message)); };
        if (!inflater_ || index < inflated_) {
            inflater_.emplace([this, at = dataOffset_, left = *compressedBytes_](std::span<std::uint8_t> into) mutable -> std::size_t {
                const auto asked = static_cast<std::streamsize>(std::min<std::uint64_t>(into.size(), left));
                file_.clear();
                file_.seekg(static_cast<std::streamoff>(at));
                file_.read(reinterpret_cast<char*>(into.data()), asked);
                const auto got = static_cast<std::uint64_t>(std::max<std::streamsize>(file_.gcount(), 0));
                at += got;
                left -= got;
                return static_cast<std::size_t>(got);
            });
            inflated_ = 0;
        }
        for (; inflated_ <= index; ++inflated_) {
            if (auto read = inflater_->read(buffer_); !read) {
                return named(read.error());
            }
        }
        if (inflated_ == frames_) {
            if (auto ended = inflater_->finish(); !ended) {
                return named(ended.error());
            }
        }
        return {};
    }

    /// Reads a compressed file whole, so that it is found damaged when it is opened. One that is not compressed has its size alone checked.
    [[nodiscard]] Result<void> readWhole() { return compressedBytes_ ? inflateFrame(frames_ - 1) : Result<void>{}; }

    [[nodiscard]] Result<void> readFrame(std::uint64_t index) {
        if (compressedBytes_) {
            return inflateFrame(index);
        }
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(dataOffset_ + index * buffer_.size()));
        file_.read(reinterpret_cast<char*>(buffer_.data()), static_cast<std::streamsize>(buffer_.size()));
        if (file_.gcount() != static_cast<std::streamsize>(buffer_.size())) {
            return fail(ErrorCode::Io, std::format("frame {} of '{}' could not be read", index, path_.string()));
        }
        return {};
    }

    /// The smallest and the largest finite value of the file, read frame by frame.
    [[nodiscard]] Result<void> findRange() {
        double low = std::numeric_limits<double>::infinity();
        double high = -std::numeric_limits<double>::infinity();
        const std::size_t size = bytesOf(element_);
        for (std::uint64_t frame = 0; frame < frames_; ++frame) {
            if (auto read = readFrame(frame); !read) {
                return read;
            }
            for (std::size_t i = 0; i < buffer_.size() / size; ++i) {
                const double value = elementOf(buffer_.data() + i * size, element_, bigEndian_);
                if (std::isfinite(value)) {
                    low = std::min(low, value);
                    high = std::max(high, value);
                }
            }
        }
        if (!(low < high)) {
            // The span is that of the smallest value its neighbours are apart by: one, or more for a value so large
            // that adding one to it changes nothing.
            // A file of one value, or with no finite value: shown black, over a span that divides.
            // The window is given a span, so that it can be said: of one, or of what separates a large value from the
            // next; under the largest value there is, when the value is that one. Everything is then at its black.
            low_ = std::isfinite(low) ? low : 0.0;
            high_ = std::max(low_ + 1.0, std::nextafter(low_, std::numeric_limits<double>::infinity()));
            if (!std::isfinite(high_)) {
                high_ = low_;
                low_ = std::nextafter(high_, -std::numeric_limits<double>::infinity());
                flat_ = true;
            }
            return {};
        }
        low_ = low;
        high_ = high;
        return {};
    }

    std::ifstream file_;
    std::filesystem::path path_;
    StreamDescription description_;
    std::uint64_t frames_;
    std::uint64_t dataOffset_;
    MetaElement element_;
    bool bigEndian_;
    double low_{0.0};
    double high_{1.0};
    bool flat_{false}; ///< The file holds one value, the largest there is: it is shown black, under its window.
    std::vector<std::uint8_t> buffer_;
    std::optional<std::uint64_t> compressedBytes_; ///< The size of the compressed elements. None: they are not compressed.
    std::optional<Inflater> inflater_;
    std::uint64_t inflated_{0}; ///< Frames that came out of `inflater_`.
    std::uint64_t index_{0};
};

} // namespace worldbolt
