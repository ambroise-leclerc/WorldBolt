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
// What is not, and is refused with the reason: elements in another file; several channels. And what is ignored: every other line of the header. The poses
// that a file of a tracked sequence states for its frames are read when whoever opens it gives
// the calibration of the probe, and are ignored otherwise. The format gives the spacing of the elements and no unit for it: nothing is stated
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

/// What ties the images of a tracked probe to the tool the tracker follows. A file does not say
/// it: it is measured on the probe, and whoever published a set states it.
struct ProbeCalibration {
    /// The tool whose pose is the probe's: the lines read are Seq_Frame<n>_<tool>ToTrackerTransform.
    std::string tool{"Probe"};
    /// Three rows of four: where a pixel of the image as it is stored, (column, row, 0, 1), is in
    /// the frame of the tool, in millimetres.
    std::array<double, 12> pixelToTool{};
    /// How long after the time a frame states its pose was taken, in seconds.
    double delaySeconds{0.0};

    bool operator==(const ProbeCalibration&) const = default;
};

/// How far a tracked probe went from one frame to the next, on average and without its sign, in
/// metres: along the rows of its image, which is what an action says, and in the two directions
/// an action does not say.
struct ProbeTravel {
    double across{0.0};
    double inDepth{0.0};
    double outOfPlane{0.0};
};

/// A part of an image as it is stored, in pixels: from a column and a row, so many across and down.
struct ImageRegion {
    std::uint32_t column{0};
    std::uint32_t row{0};
    FrameGeometry geometry{};

    /// Whether it is a part of an image of `whole`, with a pixel at least.
    [[nodiscard]] constexpr bool within(FrameGeometry whole) const noexcept {
        return geometry.valid() && geometry.width <= whole.width && column <= whole.width - geometry.width && geometry.height <= whole.height && row <= whole.height - geometry.height;
    }

    bool operator==(const ImageRegion&) const = default;
};

struct MetaImageOptions {
    /// The format does not say which modality produced an image: the user does.
    Modality modality{Modality::Unknown};
    /// What the data was when it was produced. A file in a format of acquired images is taken to
    /// hold real data unless the user says otherwise.
    Provenance origin{Provenance::Real};
    /// The values shown as black and as white. Absent: the smallest and the largest value of the file.
    std::optional<std::pair<double, double>> window{};
    /// What makes the motion of the probe of the poses of a tracked sequence. Absent: its poses are ignored.
    std::optional<ProbeCalibration> calibration{};
    /// The part of each image that is given. Absent: the whole of it. Black and white, unless `window` says them, are still
    /// the smallest and the largest value of the whole file; the motion of a tracked probe is that of the centre of the part.
    std::optional<ImageRegion> region{};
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
        std::map<std::uint64_t, TrackedPose> poses; // of the frames that state one, when a calibration was given
        if (options.calibration) {
            if (auto usable = check(*options.calibration); !usable) {
                return std::unexpected(usable.error());
            }
        }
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
            } else if (options.calibration && key.starts_with("Seq_Frame")) {
                notePose(poses, key.substr(9), value, options.calibration->tool);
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
        const ImageRegion region = options.region.value_or(ImageRegion{.geometry = geometry});
        if (!region.within(geometry)) {
            return wrong(ErrorCode::InvalidArgument, std::format("holds images of {} x {}: {} x {} from column {}, row {}, is not a part of them", geometry.width, geometry.height,
                                                                 region.geometry.width, region.geometry.height, region.column, region.row));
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
        std::unique_ptr<MetaImageSource> source{new MetaImageSource{std::move(file), path, geometry, region, frames, dataOffset, *element, bigEndian}};
        if (compressed) {
            source->compressedBytes_ = stored;
        }
        if (options.calibration) {
            if (auto followed = source->follow(poses, *options.calibration, region); !followed) {
                return wrong(followed.error().code, followed.error().message);
            }
        }
        source->description_ = {.name = "MetaImage, frames as stored (orientation and spacing not applied)",
                                .geometry = region.geometry,
                                .modality = options.modality,
                                .provenance = options.origin,
                                .origin = options.origin,
                                .framesPerSecond = 0.0,
                                .metresPerColumn = options.calibration ? lengthOf(columnOf(*options.calibration)) / 1000.0 : 0.0};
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
    /// The frames the source gives: those of the file, less those whose pose was not taken.
    [[nodiscard]] std::uint64_t frameCount() const noexcept { return end_ - first_; }
    /// The frames of the file that are not given: the tracker did not see the tool, or did elsewhere in the file for
    /// longer, or their pose would have been taken before the first or after the last.
    [[nodiscard]] std::uint64_t framesWithoutPose() const noexcept { return frames_ - frameCount(); }
    /// Whether each frame comes with the motion of the probe that led to it.
    [[nodiscard]] bool carriesActions() const noexcept { return !tracked_.empty(); }
    /// The motion that led to the frame `next` gave last, or nothing when the poses are not read, and before the first
    /// frame. That of the first frame is none: nothing says where the probe came from.
    [[nodiscard]] std::optional<Action> actionOfLast() const noexcept {
        return tracked_.empty() || index_ == first_ ? std::nullopt : std::optional{tracked_[static_cast<std::size_t>(index_ - first_ - 1)].action};
    }
    /// How far the probe went from one frame to the next, in each direction.
    [[nodiscard]] const ProbeTravel& travel() const noexcept { return travel_; }
    /// The values shown as black and as white.
    [[nodiscard]] std::pair<double, double> window() const noexcept { return {low_, high_}; }

    [[nodiscard]] Result<Frame> next() override {
        if (index_ >= end_) {
            return fail(ErrorCode::EndOfStream, "the file has no more frame");
        }
        if (auto read = readFrame(index_); !read) {
            return std::unexpected(read.error());
        }
        // A file that is not tracked does not say when its frames were taken: each is given the time of its rank at one frame a second.
        const std::uint64_t rank = index_ - first_;
        auto frame = Frame::create(description_.geometry, rank,
                                   tracked_.empty() ? Timestamp{std::chrono::seconds{static_cast<std::int64_t>(rank)}} : tracked_[static_cast<std::size_t>(rank)].time);
        if (!frame) {
            return frame;
        }
        const auto pixels = frame->pixels();
        const std::size_t size = bytesOf(element_);
        const std::size_t width = region_.geometry.width;
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            const std::size_t stored = (region_.row + i / width) * whole_.width + region_.column + i % width;
            pixels[i] = flat_ ? 0.0F : shownIn(elementOf(buffer_.data() + stored * size, element_, bigEndian_), low_, high_);
        }
        ++index_;
        return frame;
    }

private:
    MetaImageSource(std::ifstream file, std::filesystem::path path, FrameGeometry geometry, ImageRegion region, std::uint64_t frames, std::uint64_t dataOffset, MetaElement element,
                    bool bigEndian)
        : file_{std::move(file)}, path_{std::move(path)}, whole_{geometry}, region_{region}, frames_{frames}, dataOffset_{dataOffset}, element_{element}, bigEndian_{bigEndian},
          end_{frames}, buffer_(geometry.pixelCount() * bytesOf(element)) {}

    using Vector = std::array<double, 3>;

    /// What a frame states of its tool: its pose, three rows of four, and when the frame was taken.
    struct TrackedPose {
        std::optional<std::array<double, 12>> toTracker;
        std::optional<bool> followed; ///< Whether the tracker says that it saw the tool.
        std::optional<double> seconds;
    };

    /// A frame that is given with the motion that led to it.
    struct TrackedFrame {
        Timestamp time{};
        Action action{};
    };

    [[nodiscard]] static double dot(const Vector& a, const Vector& b) noexcept { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
    [[nodiscard]] static double lengthOf(const Vector& a) noexcept { return std::sqrt(dot(a, a)); }
    [[nodiscard]] static Vector scaled(const Vector& a, double by) noexcept { return {a[0] * by, a[1] * by, a[2] * by}; }
    /// What a column of the image, and a row, is in the frame of the tool, in millimetres.
    [[nodiscard]] static Vector columnOf(const ProbeCalibration& of) noexcept { return {of.pixelToTool[0], of.pixelToTool[4], of.pixelToTool[8]}; }
    [[nodiscard]] static Vector rowOf(const ProbeCalibration& of) noexcept { return {of.pixelToTool[1], of.pixelToTool[5], of.pixelToTool[9]}; }

    /// A calibration places an image: its columns and its rows have a length, and are square to each other.
    [[nodiscard]] static Result<void> check(const ProbeCalibration& calibration) {
        if (!std::ranges::all_of(calibration.pixelToTool, [](double value) { return std::isfinite(value); }) || !std::isfinite(calibration.delaySeconds)) {
            return fail(ErrorCode::InvalidArgument, "the calibration of a probe is made of finite numbers");
        }
        const Vector column = columnOf(calibration);
        const Vector row = rowOf(calibration);
        const double product = lengthOf(column) * lengthOf(row);
        if (!(product > 0.0) || !std::isfinite(product) || std::abs(dot(column, row)) > 0.01 * product) {
            return fail(ErrorCode::InvalidArgument, "the calibration of a probe gives its image columns and rows that have a length and are square to each other");
        }
        return {};
    }

    /// Keeps what a line of a tracked sequence says of the pose of `tool` or of the time of a frame. `key` is what follows "Seq_Frame".
    static void notePose(std::map<std::uint64_t, TrackedPose>& poses, std::string_view key, std::string_view value, std::string_view tool) {
        std::uint64_t frame = 0;
        const auto [end, error] = std::from_chars(key.data(), key.data() + key.size(), frame);
        if (error != std::errc{} || end == key.data() + key.size() || *end != '_') {
            return;
        }
        const std::string_view what = key.substr(static_cast<std::size_t>(end - key.data()) + 1);
        std::vector<double> numbers;
        const auto read = [&] {
            for (const char* at = value.data(); at != value.data() + value.size() && numbers.size() <= 16;) {
                if (*at == ' ' || *at == '\t') {
                    ++at;
                    continue;
                }
                double number = 0.0;
                const auto [next, failed] = std::from_chars(at, value.data() + value.size(), number);
                if (failed != std::errc{} || !std::isfinite(number)) {
                    return false; // among them "nan", which a tracker writes for a tool it did not see
                }
                numbers.push_back(number);
                at = next;
            }
            return true;
        };
        if (what == "Timestamp") {
            if (read() && numbers.size() == 1) {
                poses[frame].seconds = numbers[0];
            }
        } else if (what.starts_with(tool)) {
            const std::string_view rest = what.substr(tool.size());
            if (rest == "ToTrackerTransformStatus") {
                poses[frame].followed = value == "OK";
            } else if (rest == "ToTrackerTransform" && read() && numbers.size() == 16 && numbers[12] == 0.0 && numbers[13] == 0.0 && numbers[14] == 0.0 && numbers[15] == 1.0) {
                poses[frame].toTracker.emplace();
                std::ranges::copy_n(numbers.begin(), 12, poses[frame].toTracker->begin());
            }
        }
    }

    /// Makes the motion of the probe of its poses: from one frame to the next, how far the centre
    /// of the image went along the rows of the image it left. The pose of a frame is that of
    /// `delaySeconds` after its time, between the two poses that were taken around it; a frame for
    /// which none was is not given, nor is any but those of the longest stretch the tracker followed.
    [[nodiscard]] Result<void> follow(const std::map<std::uint64_t, TrackedPose>& poses, const ProbeCalibration& calibration, const ImageRegion& region) {
        /// A pose of the tool in the frame of the tracker: where its origin is, and its three axes.
        struct Posed {
            double seconds;
            Vector origin;
            std::array<Vector, 3> axes;
        };
        /// Where the image is, when the tool is somewhere.
        struct Placed {
            Vector centre;
            std::array<Vector, 3> axes; ///< Of the image, in the frame of the tracker: along its rows, in depth, out of its plane.
        };
        const auto plus = [](const Vector& a, const Vector& b) { return Vector{a[0] + b[0], a[1] + b[1], a[2] + b[2]}; };
        const auto cross = [](const Vector& a, const Vector& b) { return Vector{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; };
        const auto turned = [&](const Posed& pose, const Vector& v) { return plus(plus(scaled(pose.axes[0], v[0]), scaled(pose.axes[1], v[1])), scaled(pose.axes[2], v[2])); };
        const auto unit = [](const Vector& v) { return scaled(v, 1.0 / lengthOf(v)); };
        const Vector column = columnOf(calibration);
        const Vector row = rowOf(calibration);
        const Vector normal = cross(column, row);
        const double middleColumn = region.column + (static_cast<double>(region.geometry.width) - 1.0) / 2.0;
        const double middleRow = region.row + (static_cast<double>(region.geometry.height) - 1.0) / 2.0;
        Vector centre{};
        for (std::size_t i = 0; i < 3; ++i) {
            centre[i] = column[i] * middleColumn + row[i] * middleRow + calibration.pixelToTool[4 * i + 3];
        }
        // A tracker loses its tool now and then. What the probe did meanwhile is not known, and is not made up: the longest
        // stretch of frames that all have their pose is given, and no other.
        const auto isFollowed = [&](std::uint64_t frame) {
            const auto found = poses.find(frame);
            return found != poses.end() && found->second.toTracker && found->second.followed != false;
        };
        std::uint64_t start = 0;
        std::uint64_t stop = 0;
        for (std::uint64_t at = 0, from = 0; at <= frames_; ++at) {
            if (at == frames_ || !isFollowed(at)) {
                if (at - from > stop - start) {
                    start = from;
                    stop = at;
                }
                from = at + 1;
            }
        }
        first_ = start;
        end_ = stop;
        if (end_ - first_ < 2) {
            return fail(ErrorCode::Format, std::format("states no pose of the tool '{}' for two frames that follow each other, or says that the tracker did not see it", calibration.tool));
        }
        std::vector<Posed> taken;
        for (std::uint64_t frame = first_; frame < end_; ++frame) {
            const auto found = poses.find(frame);
            const auto states = [&](std::string_view what) { return fail(ErrorCode::Format, std::format("is not a tracked sequence that can be followed: its frame {} {}", frame, what)); };
            const auto& pose = *found->second.toTracker;
            // A pose turns and carries: the three columns of its turn are of length one and square to each other, and in the
            // order that no mirror gives, which their determinant tells: 1 for a turn, -1 for a mirror.
            for (std::size_t a = 0; a < 3; ++a) {
                for (std::size_t b = a; b < 3; ++b) {
                    const double product = pose[a] * pose[b] + pose[4 + a] * pose[4 + b] + pose[8 + a] * pose[8 + b];
                    if (std::abs(product - (a == b ? 1.0 : 0.0)) > 1e-3) {
                        return states("states a pose that is not a turn and a move");
                    }
                }
            }
            if (!(pose[0] * (pose[5] * pose[10] - pose[6] * pose[9]) - pose[1] * (pose[4] * pose[10] - pose[6] * pose[8]) + pose[2] * (pose[4] * pose[9] - pose[5] * pose[8]) > 0.0)) {
                return states("states a pose that mirrors its tool, which is not a turn and a move");
            }
            if (!found->second.seconds || (!taken.empty() && !(*found->second.seconds > taken.back().seconds))) {
                return states("does not state a time after that of the frame before");
            }
            const Posed now{.seconds = *found->second.seconds, .origin = {pose[3], pose[7], pose[11]}, .axes = {{{pose[0], pose[4], pose[8]}, {pose[1], pose[5], pose[9]}, {pose[2], pose[6], pose[10]}}}};
            // Between two poses the tool is placed on the way from one to the other, which is known only while it turns by little.
            // The products of the axes with themselves add up to 1 + 2 cos(angle) for a turn by that angle: 2 at 60 degrees.
            if (!taken.empty() && !(dot(now.axes[0], taken.back().axes[0]) + dot(now.axes[1], taken.back().axes[1]) + dot(now.axes[2], taken.back().axes[2]) > 2.0)) {
                return states("is turned by 60 degrees or more from the one before: its probe cannot be followed");
            }
            taken.push_back(now);
        }
        const auto placedWith = [&](const Posed& pose) {
            return Placed{.centre = plus(pose.origin, turned(pose, centre)), .axes = {unit(turned(pose, column)), unit(turned(pose, row)), unit(turned(pose, normal))}};
        };
        /// Where the image is at a time that is between the first and the last pose. Between two poses the origin of the tool goes
        /// straight and the tool turns evenly about one axis; the image, which can be far from that origin, is placed after.
        const auto placedAt = [&](double seconds) {
            const auto next = std::ranges::upper_bound(taken, seconds, {}, &Posed::seconds);
            if (next == taken.end()) {
                return placedWith(taken.back());
            }
            const Posed& before = *std::prev(next);
            const double part = (seconds - before.seconds) / (next->seconds - before.seconds);
            Posed between{.seconds = seconds, .origin = plus(scaled(before.origin, 1.0 - part), scaled(next->origin, part)), .axes = before.axes};
            // The products of the axes across two poses add up to twice the axis of the turn, times the sine of its angle.
            Vector about{};
            double along = 0.0;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                about = plus(about, scaled(cross(before.axes[axis], next->axes[axis]), 0.5));
                along += dot(before.axes[axis], next->axes[axis]);
            }
            if (const double sine = lengthOf(about); sine > 1e-12) {
                const double angle = part * std::atan2(sine, (along - 1.0) / 2.0);
                about = scaled(about, 1.0 / sine);
                for (Vector& axis : between.axes) {
                    axis = plus(plus(scaled(axis, std::cos(angle)), scaled(cross(about, axis), std::sin(angle))), scaled(about, dot(about, axis) * (1.0 - std::cos(angle))));
                }
            }
            return placedWith(between);
        };
        const auto posed = [&](std::uint64_t frame) {
            const double seconds = taken[static_cast<std::size_t>(frame - start)].seconds + calibration.delaySeconds;
            return seconds >= taken.front().seconds && seconds <= taken.back().seconds;
        };
        while (first_ < end_ && !posed(first_)) {
            ++first_;
        }
        while (end_ > first_ && !posed(end_ - 1)) {
            --end_;
        }
        if (first_ == end_) {
            return fail(ErrorCode::InvalidArgument, std::format("has no frame whose pose was taken {} s after it: the delay of the calibration is not that of this sequence", calibration.delaySeconds));
        }
        index_ = first_;
        std::optional<Placed> before;
        const double began = taken[static_cast<std::size_t>(first_ - start)].seconds;
        for (std::uint64_t frame = first_; frame < end_; ++frame) {
            const double seconds = taken[static_cast<std::size_t>(frame - start)].seconds;
            const Placed now = placedAt(seconds + calibration.delaySeconds);
            TrackedFrame tracked{.time = Timestamp{std::llround((seconds - began) * 1e9)}};
            if (before) {
                const Vector moved{now.centre[0] - before->centre[0], now.centre[1] - before->centre[1], now.centre[2] - before->centre[2]};
                tracked.action.probeLateralMetres = dot(moved, before->axes[0]) / 1000.0;
                travel_.across += std::abs(tracked.action.probeLateralMetres);
                travel_.inDepth += std::abs(dot(moved, before->axes[1])) / 1000.0;
                travel_.outOfPlane += std::abs(dot(moved, before->axes[2])) / 1000.0;
            }
            tracked_.push_back(tracked);
            before = now;
        }
        const double moves = std::max(1.0, static_cast<double>(end_ - first_) - 1.0);
        travel_ = {.across = travel_.across / moves, .inDepth = travel_.inDepth / moves, .outOfPlane = travel_.outOfPlane / moves};
        return {};
    }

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
    FrameGeometry whole_; ///< Of an image in the file.
    ImageRegion region_;  ///< What is given of it.
    StreamDescription description_;
    std::uint64_t frames_;
    std::uint64_t dataOffset_;
    MetaElement element_;
    bool bigEndian_;
    std::uint64_t first_{0}; ///< The first frame of the file that is given.
    std::uint64_t end_;      ///< One after the last.
    double low_{0.0};
    double high_{1.0};
    bool flat_{false}; ///< The file holds one value, the largest there is: it is shown black, under its window.
    std::vector<std::uint8_t> buffer_;
    std::optional<std::uint64_t> compressedBytes_; ///< The size of the compressed elements. None: they are not compressed.
    std::optional<Inflater> inflater_;
    std::uint64_t inflated_{0}; ///< Frames that came out of `inflater_`.
    std::uint64_t index_{0};
    std::vector<TrackedFrame> tracked_; ///< One for each frame given, when the poses are read.
    ProbeTravel travel_{};
};

} // namespace worldbolt
