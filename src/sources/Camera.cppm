// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.sources.camera
// Role: a camera joined to the machine as a source (ADR-024). `CameraDevice` is what gives images as
//       the camera does; `CameraSource` makes frames of them: greys, the middle of the image, at the
//       size that is asked. The two are apart so that the second is verified without a camera.
//
// A camera goes on whether it is read or not. The source gives the newest image there is, never one
// that waited, and the frames it gives bear the camera's own numbers and times: an image that was not
// taken is a gap in the numbers, and is counted.

export module worldbolt.sources.camera;

import std;
import worldbolt.core;
import worldbolt.sources;

export namespace worldbolt {

/// What a camera gives, once it was asked for images the source reads.
struct CameraFormat {
    std::string name;            ///< As the camera names itself.
    FrameGeometry geometry;
    std::size_t bytesPerRow{0};  ///< Two bytes a pixel at least: a grey, then a colour that is not read.
    double framesPerSecond{0.0}; ///< What it states, or 0 when it states nothing. It can give fewer.
};

/// An image as the camera gave it: rows of pixels of two bytes, the first of which is the grey.
struct CameraImage {
    std::vector<std::uint8_t> bytes;
    std::uint64_t sequence{0}; ///< The camera's own count: it counts those nobody took.
    Timestamp time{0};         ///< When it was taken, as the driver says, or came, when it does not: on the steady clock of the machine.
    bool timed{true};          ///< Whether the driver said when it was taken.
};

class CameraDevice {
public:
    CameraDevice() = default;
    CameraDevice(const CameraDevice&) = delete;
    CameraDevice& operator=(const CameraDevice&) = delete;
    virtual ~CameraDevice() = default;

    [[nodiscard]] virtual const CameraFormat& format() const noexcept = 0;

    /// The newest image, waited for when every one there is was given. Fails when none comes.
    [[nodiscard]] virtual Result<CameraImage> newest() = 0;
};

/// Opens a camera by its path, such as /dev/video0, and starts it. A camera that is open already in
/// this program is given again and not opened twice: a session started again takes the place of one
/// that still holds it. It stops when nobody holds it any more. Fails with Unsupported where the
/// workshop has no way to read a camera.
[[nodiscard]] Result<std::shared_ptr<CameraDevice>> openCamera(const std::filesystem::path& path);

class CameraSource final : public Source {
public:
    /// Frames of `geometry`: the largest part of the middle of the image that has its proportions, each
    /// pixel the mean of what it covers. Refuses a size larger than that part: nothing is made up.
    [[nodiscard]] static Result<std::unique_ptr<CameraSource>> create(std::shared_ptr<CameraDevice> device, FrameGeometry geometry) {
        if (device == nullptr) {
            return fail(ErrorCode::InvalidArgument, "a camera source needs a camera");
        }
        const CameraFormat& given = device->format();
        if (!geometry.valid() || !given.geometry.valid() || given.bytesPerRow < std::size_t{2} * given.geometry.width) {
            return fail(ErrorCode::InvalidArgument, "a camera source needs a valid size, and a camera that gives images of one");
        }
        const double scale = std::min(static_cast<double>(given.geometry.width) / geometry.width, static_cast<double>(given.geometry.height) / geometry.height);
        if (scale < 1.0) {
            return fail(ErrorCode::InvalidArgument, std::format("the camera gives images of {}x{}: frames of {}x{} would be larger than what it sees", given.geometry.width, given.geometry.height,
                                                                geometry.width, geometry.height));
        }
        return std::unique_ptr<CameraSource>{new CameraSource{std::move(device), geometry, scale}};
    }

    [[nodiscard]] const StreamDescription& description() const noexcept override { return description_; }

    [[nodiscard]] Result<Frame> next() override {
        const auto image = device_->newest();
        if (!image) {
            return std::unexpected(image.error());
        }
        const CameraFormat& given = device_->format();
        if (image->bytes.size() < given.bytesPerRow * given.geometry.height) {
            return fail(ErrorCode::Format, std::format("the camera gave {} bytes, where an image of its size has {}", image->bytes.size(), given.bytesPerRow * given.geometry.height));
        }
        if (!first_) {
            first_ = {image->sequence, image->time};
        } else if (image->sequence <= last_ || image->time < lastTime_) {
            return fail(ErrorCode::Format, "the camera gave an image that is not after the one before it");
        } else {
            missed_ += image->sequence - last_ - 1;
        }
        last_ = image->sequence;
        lastTime_ = image->time;
        timed_ = image->timed;
        auto frame = Frame::create(description_.geometry, image->sequence - first_->first, image->time - first_->second);
        if (!frame) {
            return std::unexpected(frame.error());
        }
        // Across first, row by row, then down: a mean over a rectangle is one of means over its rows.
        std::ranges::fill(sums_, 0.0);
        const std::uint32_t width = description_.geometry.width;
        for (const Covered& row : down_) {
            std::ranges::fill(rowMeans_, 0.0);
            const std::span<const std::uint8_t> bytes = std::span{image->bytes}.subspan(row.from * given.bytesPerRow, given.bytesPerRow);
            for (const Covered& column : across_) {
                rowMeans_[column.into] += column.weight * bytes[std::size_t{2} * column.from];
            }
            for (std::uint32_t x = 0; x < width; ++x) {
                sums_[static_cast<std::size_t>(row.into) * width + x] += row.weight * rowMeans_[x];
            }
        }
        std::ranges::transform(sums_, frame->pixels().begin(), [](double sum) { return static_cast<float>(std::clamp(sum / 255.0, 0.0, 1.0)); });
        return frame;
    }

    /// How many images the camera counted between the frames given, and that nobody took.
    [[nodiscard]] std::uint64_t missed() const noexcept { return missed_; }

    [[nodiscard]] std::optional<Taken> taken() const noexcept override {
        if (!first_) {
            return std::nullopt;
        }
        return Taken{.at = std::chrono::steady_clock::time_point{std::chrono::duration_cast<std::chrono::steady_clock::duration>(lastTime_)}, .byTheDevice = timed_, .missed = missed_};
    }

private:
    /// A row or a column of the image, a row or a column of the frame it is part of, and for how much.
    struct Covered {
        std::uint32_t from;
        std::uint32_t into;
        double weight;
    };

    CameraSource(std::shared_ptr<CameraDevice> device, FrameGeometry geometry, double scale)
        : device_{std::move(device)}, across_{covered(device_->format().geometry.width, geometry.width, scale)}, down_{covered(device_->format().geometry.height, geometry.height, scale)},
          rowMeans_(geometry.width, 0.0), sums_(geometry.pixelCount(), 0.0) {
        const CameraFormat& given = device_->format();
        description_ = {.name = std::format("camera {}", given.name),
                        .geometry = geometry,
                        .modality = Modality::Camera,
                        .provenance = Provenance::Real,
                        .origin = Provenance::Real,
                        .framesPerSecond = given.framesPerSecond};
    }

    [[nodiscard]] static std::vector<Covered> covered(std::uint32_t whole, std::uint32_t asked, double scale) {
        std::vector<Covered> parts;
        const double start = 0.5 * (whole - asked * scale);
        for (std::uint32_t into = 0; into < asked; ++into) {
            const double from = std::max(0.0, start + into * scale);
            const double to = std::min(static_cast<double>(whole), start + (into + 1.0) * scale);
            for (auto at = static_cast<std::uint32_t>(from); at < whole && at < to; ++at) {
                const double part = std::min(to, at + 1.0) - std::max(from, static_cast<double>(at));
                if (part > 0.0) {
                    parts.push_back({.from = at, .into = into, .weight = part / (to - from)});
                }
            }
        }
        return parts;
    }

    std::shared_ptr<CameraDevice> device_;
    std::vector<Covered> across_;
    std::vector<Covered> down_;
    std::vector<double> rowMeans_;
    std::vector<double> sums_;
    StreamDescription description_;
    std::optional<std::pair<std::uint64_t, Timestamp>> first_; ///< The number and the time of the first image given.
    std::uint64_t last_{0};
    Timestamp lastTime_{0};
    bool timed_{true};
    std::uint64_t missed_{0};
};

} // namespace worldbolt
