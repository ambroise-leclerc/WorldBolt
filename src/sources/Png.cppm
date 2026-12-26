// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.sources.png
// Role: a source that reads PNG images (ISO/IEC 15948). One image is a stream of one frame; a folder
//       is the stream of the images it holds, in the order of their names, numbers as numbers.
//
// What is read: images of one shade of grey, of 1 to 16 bits, and images of colours, with a palette
// or without, when every pixel of them is grey, which is how many programs write a grey image. What
// is not, and is refused: a pixel that has a colour, since what grey stands for it would be made up;
// one that is not opaque; interlaced images; animations. The decoder is the workshop's own, over its
// own reader of the zlib format, so that no library reads an untrusted file.
//
// A file is untrusted input: every length is checked against the file before it is used, and the
// check of every part. A file can say anything beside its pixels, a name or a date among them: none
// of it is kept, shown or recorded. The format does not say what a grey means, how it was corrected
// for a screen aside, which is not applied: values are given as stored.

export module worldbolt.sources.png;

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.inflate;

namespace worldbolt {

constexpr std::array<std::uint8_t, 8> pngSignature{0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
constexpr std::uintmax_t largestPng = std::uintmax_t{1} << 30; ///< The largest file that is read, in bytes.

/// The check of a part of the file: CRC-32, as the format has it.
[[nodiscard]] std::uint32_t pngCheckOf(std::span<const std::uint8_t> bytes) noexcept {
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> made{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t value = i;
            for (int bit = 0; bit < 8; ++bit) {
                value = (value & 1U) != 0 ? 0xEDB8'8320U ^ (value >> 1) : value >> 1;
            }
            made[i] = value;
        }
        return made;
    }();
    std::uint32_t check = 0xFFFF'FFFFU;
    for (const std::uint8_t byte : bytes) {
        check = table[(check ^ byte) & 0xFFU] ^ (check >> 8);
    }
    return check ^ 0xFFFF'FFFFU;
}

/// Four bytes as a number, the highest first.
[[nodiscard]] constexpr std::uint32_t pngNumber(std::span<const std::uint8_t> bytes) noexcept {
    return (std::uint32_t{bytes[0]} << 24) | (std::uint32_t{bytes[1]} << 16) | (std::uint32_t{bytes[2]} << 8) | bytes[3];
}

/// What an image says of itself first.
struct PngHead {
    FrameGeometry geometry;
    unsigned bits{8};     ///< Of a sample.
    unsigned channels{1}; ///< Samples of a pixel: 1, 2 with its opacity, 3 colours, 4 with its opacity.
    bool palette{false};  ///< The sample is the number of a colour.

    /// The largest grey: what white is.
    [[nodiscard]] unsigned white() const noexcept { return palette ? 255U : (1U << bits) - 1U; }
    bool operator==(const PngHead&) const = default;
};

/// Reads the first part of an image: `bytes` starts with the file.
[[nodiscard]] Result<PngHead> readPngHead(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < 33 || !std::ranges::equal(bytes.first(8), pngSignature)) {
        return fail(ErrorCode::Format, "is not a PNG image");
    }
    const auto part = bytes.subspan(8, 25);
    if (pngNumber(part) != 13 || !std::ranges::equal(part.subspan(4, 4), std::string_view{"IHDR"})) {
        return fail(ErrorCode::Format, "does not begin with what a PNG image says of itself");
    }
    if (pngCheckOf(part.subspan(4, 17)) != pngNumber(part.subspan(21))) {
        return fail(ErrorCode::Format, "is damaged: the check of its first part is not that of what it holds");
    }
    const auto said = part.subspan(8, 13);
    PngHead head{.geometry = {pngNumber(said), pngNumber(said.subspan(4))}, .bits = said[8]};
    if (!head.geometry.valid()) {
        return fail(ErrorCode::Format, std::format("declares an image of {} x {}", head.geometry.width, head.geometry.height));
    }
    const unsigned kind = said[9];
    const bool small = head.bits == 1 || head.bits == 2 || head.bits == 4;
    const bool whole = head.bits == 8 || head.bits == 16;
    if (!(kind == 0 && (small || whole)) && !(kind == 3 && (small || head.bits == 8)) && !((kind == 2 || kind == 4 || kind == 6) && whole)) {
        return fail(ErrorCode::Format, std::format("declares pixels of the kind {} with samples of {} bits, which the format does not have", kind, head.bits));
    }
    head.palette = kind == 3;
    head.channels = kind == 2 ? 3 : kind == 4 ? 2 : kind == 6 ? 4 : 1;
    if (said[10] != 0 || said[11] != 0 || said[12] > 1) {
        return fail(ErrorCode::Format, "declares a way to compress, to filter or to order its rows that the format does not have");
    }
    if (said[12] == 1) {
        return fail(ErrorCode::Unsupported, "is interlaced: only images stored row after row are read");
    }
    return head;
}

} // namespace worldbolt

export namespace worldbolt {

/// Whether a name comes before another, the numbers in them compared as numbers: 2 before 10.
[[nodiscard]] bool comesBefore(std::string_view a, std::string_view b) {
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    const std::string_view wholeA = a;
    const std::string_view wholeB = b;
    while (!a.empty() && !b.empty()) {
        if (digit(a.front()) && digit(b.front())) {
            const auto number = [&](std::string_view& text) {
                text.remove_prefix(std::min(text.find_first_not_of('0'), text.size()));
                std::size_t length = 0;
                while (length < text.size() && digit(text[length])) {
                    ++length;
                }
                const std::string_view found = text.substr(0, length);
                text.remove_prefix(length);
                return found;
            };
            const std::string_view first = number(a);
            const std::string_view second = number(b);
            if (first.size() != second.size()) {
                return first.size() < second.size();
            }
            if (first != second) {
                return first < second;
            }
            continue;
        }
        if (a.front() != b.front()) {
            return static_cast<unsigned char>(a.front()) < static_cast<unsigned char>(b.front());
        }
        a.remove_prefix(1);
        b.remove_prefix(1);
    }
    return a.empty() != b.empty() ? a.empty() : wholeA < wholeB; // the same but for zeros before a number: any order that is always the same
}

/// A PNG image as greys, in the order of its rows.
struct PngImage {
    FrameGeometry geometry{};
    unsigned white{255}; ///< The largest value a grey can have: 255, 65535, or less for 1, 2 or 4 bits.
    std::vector<std::uint16_t> greys;
};

/// Decodes the bytes of a PNG file. Fails with Format for what is damaged or is not the format, and
/// with Unsupported for what is of the format and is not read: see the head of this file.
[[nodiscard]] Result<PngImage> decodePng(std::span<const std::uint8_t> bytes) {
    const auto head = readPngHead(bytes);
    if (!head) {
        return std::unexpected(head.error());
    }
    std::vector<std::span<const std::uint8_t>> stored; // the parts that hold the pixels
    std::size_t storedBytes = 0;
    std::vector<std::uint8_t> greyOf;  // of each colour of the palette
    std::vector<bool> coloured;        // whether it is one
    std::vector<bool> seenThrough;     // whether it is not opaque
    bool ended = false;
    bool closed = false; // the parts that hold the pixels follow each other
    for (std::size_t at = 33; at < bytes.size();) {
        if (ended) {
            return fail(ErrorCode::Format, "goes on after its end");
        }
        if (bytes.size() - at < 12 || pngNumber(bytes.subspan(at)) > bytes.size() - at - 12) {
            return fail(ErrorCode::Format, "is cut short: a part of it goes past the end of the file");
        }
        const std::size_t size = pngNumber(bytes.subspan(at));
        const auto named = bytes.subspan(at + 4, 4);
        const auto held = bytes.subspan(at + 8, size);
        if (pngCheckOf(bytes.subspan(at + 4, size + 4)) != pngNumber(bytes.subspan(at + 8 + size))) {
            return fail(ErrorCode::Format, "is damaged: the check of a part is not that of what it holds");
        }
        at += size + 12;
        const auto is = [&](std::string_view name) { return std::ranges::equal(named, name); };
        if (is("IDAT")) {
            if (closed) {
                return fail(ErrorCode::Format, "holds its pixels in parts that do not follow each other");
            }
            stored.push_back(held);
            storedBytes += size;
            continue;
        }
        closed = !stored.empty();
        if (is("PLTE")) {
            if (closed || !greyOf.empty() || size == 0 || size % 3 != 0 || size > 768) {
                return fail(ErrorCode::Format, "holds a palette the format does not allow");
            }
            for (std::size_t i = 0; i < size; i += 3) {
                greyOf.push_back(held[i]);
                coloured.push_back(held[i] != held[i + 1] || held[i] != held[i + 2]);
                seenThrough.push_back(false);
            }
        } else if (is("IEND")) {
            if (size != 0) {
                return fail(ErrorCode::Format, "ends with a part that holds something");
            }
            ended = true;
        } else if (is("tRNS") && head->palette) {
            if (closed || size == 0 || size > greyOf.size()) {
                return fail(ErrorCode::Format, "says how opaque its colours are in a way the format does not allow");
            }
            std::ranges::transform(held, seenThrough.begin(), [](std::uint8_t opacity) { return opacity != 255; });
        } else if (is("tRNS")) {
            return fail(ErrorCode::Unsupported, "has a transparent colour: what would be seen through it is not known");
        } else if (is("acTL")) {
            return fail(ErrorCode::Unsupported, "is an animation: only its first image would be read");
        } else if ((named[0] & 0x20U) == 0) {
            // The case of its first letter says whether an image can be shown without knowing a part.
            return fail(ErrorCode::Unsupported, "holds a part this reader does not know and that the image needs");
        }
        // Every other part is ignored: what it says is not kept.
    }
    if (!ended) {
        return fail(ErrorCode::Format, "is cut short: it has no end");
    }
    if (stored.empty() || (head->palette && greyOf.empty())) {
        return fail(ErrorCode::Format, stored.empty() ? "holds no pixels" : "has no palette, which its pixels refer to");
    }
    const std::size_t width = head->geometry.width;
    const std::size_t rowBytes = (width * head->channels * head->bits + 7) / 8;
    const std::size_t apart = std::max<std::size_t>(1, head->channels * head->bits / 8); // from a byte to that of the pixel before
    // Before anything is held for its rows: a few bytes cannot stand for a large image.
    if (static_cast<std::uint64_t>(rowBytes + 1) * head->geometry.height / mostInflation > storedBytes) {
        return fail(ErrorCode::Format, "is shorter than the image it declares");
    }
    std::size_t part = 0;
    std::size_t within = 0;
    Inflater inflater{[&](std::span<std::uint8_t> out) {
        std::size_t given = 0;
        while (given < out.size() && part < stored.size()) {
            const std::size_t count = std::min(out.size() - given, stored[part].size() - within);
            std::ranges::copy(stored[part].subspan(within, count), out.begin() + static_cast<std::ptrdiff_t>(given));
            given += count;
            within += count;
            if (within == stored[part].size()) {
                ++part;
                within = 0;
            }
        }
        return given;
    }};
    PngImage image{.geometry = head->geometry, .white = head->white(), .greys = {}};
    image.greys.reserve(head->geometry.pixelCount());
    std::vector<std::uint8_t> above(rowBytes);
    std::vector<std::uint8_t> row(rowBytes + 1);
    for (std::uint32_t y = 0; y < head->geometry.height; ++y) {
        if (auto read = inflater.read(row); !read) {
            return std::unexpected(read.error());
        }
        const std::uint8_t filter = row[0];
        const std::span<std::uint8_t> now = std::span{row}.subspan(1);
        if (filter > 4) {
            return fail(ErrorCode::Format, std::format("filters its row {} in a way the format does not have", y));
        }
        for (std::size_t i = 0; i < rowBytes; ++i) {
            const int left = i >= apart ? now[i - apart] : 0;
            const int up = above[i];
            const int upLeft = i >= apart ? above[i - apart] : 0;
            int from = 0;
            if (filter == 1) {
                from = left;
            } else if (filter == 2) {
                from = up;
            } else if (filter == 3) {
                from = (left + up) / 2;
            } else if (filter == 4) {
                // The one of the three that is nearest to left + up - upLeft, in this order when two are.
                const int toLeft = std::abs(up - upLeft);
                const int toUp = std::abs(left - upLeft);
                const int toUpLeft = std::abs(left + up - 2 * upLeft);
                from = toLeft <= toUp && toLeft <= toUpLeft ? left : toUp <= toUpLeft ? up : upLeft;
            }
            now[i] = static_cast<std::uint8_t>(now[i] + from);
        }
        const auto sample = [&](std::size_t index) -> unsigned {
            if (head->bits == 16) {
                return (unsigned{now[2 * index]} << 8) | now[2 * index + 1];
            }
            if (head->bits == 8) {
                return now[index];
            }
            const std::size_t bit = index * head->bits; // the first pixel is in the highest bits
            return (unsigned{now[bit / 8]} >> (8 - head->bits - bit % 8)) & ((1U << head->bits) - 1U);
        };
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t first = x * head->channels;
            unsigned grey = sample(first);
            if (head->palette) {
                if (grey >= greyOf.size()) {
                    return fail(ErrorCode::Format, std::format("has a pixel, column {}, row {}, of a colour its palette does not hold", x, y));
                }
                if (coloured[grey]) {
                    return fail(ErrorCode::Unsupported, std::format("has a pixel with a colour, column {}, row {}: only greys are read", x, y));
                }
                if (seenThrough[grey]) {
                    return fail(ErrorCode::Unsupported, std::format("has a pixel that is not opaque, column {}, row {}: what would be seen through it is not known", x, y));
                }
                grey = greyOf[grey];
            } else if (head->channels >= 3 && (sample(first + 1) != grey || sample(first + 2) != grey)) {
                return fail(ErrorCode::Unsupported, std::format("has a pixel with a colour, column {}, row {}: only greys are read", x, y));
            }
            if (head->channels % 2 == 0 && sample(first + head->channels - 1) != head->white()) {
                return fail(ErrorCode::Unsupported, std::format("has a pixel that is not opaque, column {}, row {}: what would be seen through it is not known", x, y));
            }
            image.greys.push_back(static_cast<std::uint16_t>(grey));
        }
        std::ranges::copy(now, above.begin());
    }
    if (auto finished = inflater.finish(); !finished) {
        return std::unexpected(finished.error());
    }
    return image;
}

struct PngOptions {
    /// The format does not say which modality produced an image: the user does.
    Modality modality{Modality::Unknown};
    /// What the data was when it was produced: real unless the user says otherwise.
    Provenance origin{Provenance::Real};
    /// The greys shown as black and as white. Absent: 0 and the largest the format can hold, so that images of a
    /// series are on one scale.
    std::optional<std::pair<double, double>> window{};
    /// The part of each image that is given. Absent: the whole of it.
    std::optional<ImageRegion> region{};
};

class PngSource final : public Source {
public:
    /// The most images a folder may hold.
    static constexpr std::size_t maxImages = 100'000;

    /// Whether the name of a file is that of a PNG image: it ends in .png, whatever its case, and does not begin with a dot.
    [[nodiscard]] static bool named(const std::filesystem::path& file) {
        std::string extension = file.extension().string();
        std::ranges::transform(extension, extension.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; });
        return extension == ".png" && !file.filename().string().starts_with('.');
    }

    /// Opens one image, or the folder of a series: every file of it whose name ends in .png and does not begin with a dot.
    /// The first image is decoded, and of the others what they say of themselves is read: images of another size or of another
    /// number of bits are refused. The other pixels are decoded, and refused if they must be, when their frame is asked.
    [[nodiscard]] static Result<std::unique_ptr<PngSource>> open(const std::filesystem::path& path, const PngOptions& options = {}) {
        if (options.origin == Provenance::Replayed) {
            return fail(ErrorCode::InvalidArgument, "the origin of an image cannot be 'replayed'");
        }
        if (options.window && !(options.window->first < options.window->second)) {
            return fail(ErrorCode::InvalidArgument, "the window of an image needs a low value below its high value");
        }
        std::error_code statusError;
        const bool folder = std::filesystem::is_directory(path, statusError);
        std::vector<std::filesystem::path> images{path};
        if (folder) {
            auto listed = imagesOf(path);
            if (!listed) {
                return std::unexpected(listed.error());
            }
            images = std::move(*listed);
        }
        return openSeries(std::move(images), folder ? "PNG images of a folder, in the order of their names" : "PNG image, as stored", options);
    }

    /// Opens the images given as one series, in the order they are given: one image at least. `name` is that of the stream.
    [[nodiscard]] static Result<std::unique_ptr<PngSource>> openSeries(std::vector<std::filesystem::path> images, std::string name, const PngOptions& options = {}) {
        if (images.empty()) {
            return fail(ErrorCode::InvalidArgument, "a series has an image at least");
        }
        std::unique_ptr<PngSource> source{new PngSource};
        source->images_ = std::move(images);
        const auto first = decoded(source->images_.front());
        if (!first) {
            return std::unexpected(first.error());
        }
        source->white_ = first->white;
        source->whole_ = first->geometry;
        source->region_ = options.region.value_or(ImageRegion{0, 0, first->geometry});
        if (!source->region_.within(first->geometry)) {
            return fail(ErrorCode::InvalidArgument, std::format("the images are of {} x {} pixels: {} x {} from column {}, row {}, is not a part of them", first->geometry.width, first->geometry.height,
                                                                source->region_.geometry.width, source->region_.geometry.height, source->region_.column, source->region_.row));
        }
        for (const std::filesystem::path& image : source->images_ | std::views::drop(1)) {
            const auto head = headOf(image);
            if (!head) {
                return std::unexpected(head.error());
            }
            if (head->geometry != first->geometry || head->white() != first->white) {
                return fail(ErrorCode::Unsupported, std::format("'{}' is an image of {} x {} with greys up to {}, and the first of its folder is of {} x {} up to {}: a series has one size and one scale",
                                                                image.string(), head->geometry.width, head->geometry.height, head->white(), first->geometry.width, first->geometry.height,
                                                                first->white));
            }
        }
        source->description_ = {.name = std::move(name),
                                .geometry = source->region_.geometry,
                                .modality = options.modality,
                                .provenance = options.origin,
                                .origin = options.origin,
                                .framesPerSecond = 0.0};
        source->low_ = options.window ? options.window->first : 0.0;
        source->high_ = options.window ? options.window->second : static_cast<double>(first->white);
        return source;
    }

    [[nodiscard]] const StreamDescription& description() const noexcept override { return description_; }
    [[nodiscard]] std::uint64_t frameCount() const noexcept { return images_.size(); }
    /// The greys shown as black and as white.
    [[nodiscard]] std::pair<double, double> window() const noexcept { return {low_, high_}; }

    [[nodiscard]] Result<Frame> next() override {
        if (index_ >= images_.size()) {
            return fail(ErrorCode::EndOfStream, "there is no more image");
        }
        const auto image = decoded(images_[index_]);
        if (!image) {
            return std::unexpected(image.error());
        }
        if (image->geometry != whole_ || image->white != white_) {
            return fail(ErrorCode::Format, std::format("'{}' changed since the series was opened", images_[index_].string()));
        }
        // The format does not say when an image was taken: each is given the time of its rank at one a second.
        auto frame = Frame::create(description_.geometry, index_, Timestamp{std::chrono::seconds{static_cast<std::int64_t>(index_)}});
        if (!frame) {
            return frame;
        }
        const auto shown = [&](std::uint16_t grey) { return static_cast<float>(std::clamp((static_cast<double>(grey) - low_) / (high_ - low_), 0.0, 1.0)); };
        for (std::size_t y = 0; y < region_.geometry.height; ++y) {
            const auto row = std::span{image->greys}.subspan((region_.row + y) * whole_.width + region_.column, region_.geometry.width);
            std::ranges::transform(row, frame->pixels().subspan(y * region_.geometry.width).begin(), shown);
        }
        ++index_;
        return frame;
    }

private:
    PngSource() = default;

    [[nodiscard]] static Result<std::vector<std::filesystem::path>> imagesOf(const std::filesystem::path& folder) {
        std::vector<std::filesystem::path> images;
        std::error_code listError;
        for (std::filesystem::directory_iterator entry{folder, listError}, end; !listError && entry != end; entry.increment(listError)) {
            std::error_code ignored;
            if (!named(entry->path()) || !entry->is_regular_file(ignored)) {
                continue;
            }
            if (images.size() == maxImages) {
                return fail(ErrorCode::Unsupported, std::format("'{}' holds more than {} PNG images", folder.string(), maxImages));
            }
            images.push_back(entry->path());
        }
        if (listError) {
            return fail(ErrorCode::Io, std::format("cannot list '{}'", folder.string()));
        }
        if (images.empty()) {
            return fail(ErrorCode::Format, std::format("'{}' holds no PNG image", folder.string()));
        }
        std::ranges::sort(images, [](const std::filesystem::path& a, const std::filesystem::path& b) { return comesBefore(a.filename().string(), b.filename().string()); });
        return images;
    }

    /// The first `most` bytes of a file, or all of them when it has fewer.
    [[nodiscard]] static Result<std::vector<std::uint8_t>> bytesOf(const std::filesystem::path& path, std::uintmax_t most) {
        std::error_code sizeError;
        const std::uintmax_t size = std::filesystem::file_size(path, sizeError);
        std::ifstream file{path, std::ios::binary};
        if (sizeError || !file) {
            return fail(ErrorCode::Io, std::format("cannot open '{}'", path.string()));
        }
        if (size > largestPng) {
            return fail(ErrorCode::Unsupported, std::format("'{}' is larger than {} bytes, the most this reader takes", path.string(), largestPng));
        }
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(std::min(size, most)));
        file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (file.gcount() != static_cast<std::streamsize>(bytes.size())) {
            return fail(ErrorCode::Io, std::format("'{}' could not be read whole", path.string()));
        }
        return bytes;
    }
    [[nodiscard]] static std::unexpected<Error> of(const std::filesystem::path& path, const Error& error) {
        return fail(error.code, std::format("'{}': {}", path.string(), error.message));
    }
    [[nodiscard]] static Result<PngHead> headOf(const std::filesystem::path& path) {
        const auto bytes = bytesOf(path, 33);
        if (!bytes) {
            return std::unexpected(bytes.error());
        }
        auto head = readPngHead(*bytes);
        return head ? std::move(head) : Result<PngHead>{of(path, head.error())};
    }
    [[nodiscard]] static Result<PngImage> decoded(const std::filesystem::path& path) {
        const auto bytes = bytesOf(path, largestPng);
        if (!bytes) {
            return std::unexpected(bytes.error());
        }
        auto image = decodePng(*bytes);
        return image ? std::move(image) : Result<PngImage>{of(path, image.error())};
    }

    std::vector<std::filesystem::path> images_;
    StreamDescription description_;
    unsigned white_{255};
    FrameGeometry whole_{}; ///< Of the images; the frames are those of the region.
    ImageRegion region_{};
    double low_{0.0};
    double high_{255.0};
    std::size_t index_{0};
};

} // namespace worldbolt
