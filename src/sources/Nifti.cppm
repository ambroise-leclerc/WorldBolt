// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.sources.nifti
// Role: a source that reads a volume in the NIfTI-1 format, the first way real images enter the
//       workshop. A volume becomes a stream of its slices, in the order the file stores them: a
//       3D image is treated as a sequence of 2D frames.
//
// What is read: one uncompressed `.nii` file, of either byte order, whose voxels are 8, 16 or
// 32-bit integers or 32 or 64-bit floats. What is not: compressed files, header and image in two
// files, colour and complex voxels, NIfTI-2, and the orientation of the volume, which is ignored:
// slices are shown as stored.
//
// The file is untrusted input, and it may hold data about a person. Nothing of its free-text
// fields is read or shown.

export module worldbolt.sources.nifti;

import std;
import worldbolt.core;
import worldbolt.sources;

namespace worldbolt {

constexpr std::size_t niftiHeaderBytes = 348;

/// Reads integers and floats of one byte order from the header.
class NiftiFields {
public:
    NiftiFields(std::span<const std::uint8_t> bytes, bool swapped) : bytes_{bytes}, swapped_{swapped} {}

    [[nodiscard]] std::uint16_t u16(std::size_t offset) const { return static_cast<std::uint16_t>(raw(offset, 2)); }
    [[nodiscard]] std::int16_t i16(std::size_t offset) const { return static_cast<std::int16_t>(u16(offset)); }
    [[nodiscard]] std::int32_t i32(std::size_t offset) const { return static_cast<std::int32_t>(raw(offset, 4)); }
    [[nodiscard]] float f32(std::size_t offset) const { return std::bit_cast<float>(static_cast<std::uint32_t>(raw(offset, 4))); }

private:
    [[nodiscard]] std::uint64_t raw(std::size_t offset, std::size_t size) const {
        std::uint64_t value = 0;
        for (std::size_t i = 0; i < size; ++i) {
            const std::size_t at = swapped_ ? offset + i : offset + size - 1 - i;
            value = (value << 8) | bytes_[at];
        }
        return value;
    }

    std::span<const std::uint8_t> bytes_;
    bool swapped_; ///< True when the file is big-endian.
};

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

/// One voxel of `size` bytes as a number, for the data types this reader accepts.
[[nodiscard]] double voxel(const std::uint8_t* bytes, std::int16_t datatype, std::size_t size, bool bigEndian) {
    std::uint64_t bits = 0;
    for (std::size_t i = 0; i < size; ++i) {
        bits = (bits << 8) | bytes[bigEndian ? i : size - 1 - i];
    }
    switch (datatype) {
    case 2: return static_cast<double>(static_cast<std::uint8_t>(bits));
    case 256: return static_cast<double>(static_cast<std::int8_t>(bits));
    case 4: return static_cast<double>(static_cast<std::int16_t>(bits));
    case 512: return static_cast<double>(static_cast<std::uint16_t>(bits));
    case 8: return static_cast<double>(static_cast<std::int32_t>(bits));
    case 768: return static_cast<double>(static_cast<std::uint32_t>(bits));
    case 16: return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(bits)));
    case 64: return std::bit_cast<double>(bits);
    default: return 0.0;
    }
}

} // namespace worldbolt

export namespace worldbolt {

struct NiftiOptions {
    /// NIfTI does not say which modality produced a volume: the user does.
    Modality modality{Modality::Unknown};
    /// What the data was when it was produced. A file in a clinical format is taken to hold real
    /// data unless the user says otherwise.
    Provenance origin{Provenance::Real};
    /// The values shown as black and as white, in the units of the file after its scaling. Absent:
    /// the smallest and the largest value of the volume.
    std::optional<std::pair<double, double>> window{};
};

class NiftiSource final : public Source {
public:
    [[nodiscard]] static Result<std::unique_ptr<NiftiSource>> open(const std::filesystem::path& path, const NiftiOptions& options = {}) {
        if (options.origin == Provenance::Replayed) {
            return fail(ErrorCode::InvalidArgument, "the origin of a volume cannot be 'replayed'");
        }
        if (options.window && !(options.window->first < options.window->second)) {
            return fail(ErrorCode::InvalidArgument, "the window of a volume needs a low value below its high value");
        }
        if (path.extension() == ".gz") {
            return fail(ErrorCode::Unsupported, std::format("'{}' is compressed: only uncompressed .nii files are read", path.string()));
        }
        std::ifstream file{path, std::ios::binary};
        if (!file) {
            return fail(ErrorCode::Io, std::format("cannot open '{}'", path.string()));
        }
        std::array<std::uint8_t, niftiHeaderBytes> header{};
        file.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()));
        if (file.gcount() != static_cast<std::streamsize>(header.size())) {
            return fail(ErrorCode::Format, std::format("'{}' is too short to be a NIfTI file", path.string()));
        }
        // The first field is the size of the header, 348: it also tells the byte order.
        bool bigEndian = false;
        if (NiftiFields{header, false}.i32(0) != 348) {
            if (NiftiFields{header, true}.i32(0) != 348) {
                return fail(ErrorCode::Format, std::format("'{}' is not a NIfTI-1 file", path.string()));
            }
            bigEndian = true;
        }
        const NiftiFields fields{header, bigEndian};
        if (std::string_view{reinterpret_cast<const char*>(header.data()) + 344, 3} != "n+1") {
            return fail(ErrorCode::Unsupported,
                        std::format("'{}' is not a single-file NIfTI-1 volume, the only kind that is read", path.string()));
        }
        const std::int16_t dimensions = fields.i16(40);
        if (dimensions < 2 || dimensions > 7) {
            return fail(ErrorCode::Format, std::format("'{}' declares {} dimensions", path.string(), dimensions));
        }
        const std::int16_t width = fields.i16(42);
        const std::int16_t height = fields.i16(44);
        std::uint64_t slices = 1;
        for (std::int16_t d = 3; d <= dimensions; ++d) {
            const std::int16_t extent = fields.i16(40 + 2 * static_cast<std::size_t>(d));
            if (extent < 1) {
                return fail(ErrorCode::Format, std::format("'{}' declares a dimension of {}", path.string(), extent));
            }
            slices *= static_cast<std::uint64_t>(extent);
        }
        const FrameGeometry geometry{static_cast<std::uint32_t>(std::max<std::int16_t>(width, 0)),
                                     static_cast<std::uint32_t>(std::max<std::int16_t>(height, 0))};
        if (!geometry.valid()) {
            return fail(ErrorCode::Format, std::format("'{}' declares slices of {}x{}", path.string(), width, height));
        }
        const std::int16_t datatype = fields.i16(70);
        std::size_t voxelBytes = 0;
        switch (datatype) {
        case 2: case 256: voxelBytes = 1; break;
        case 4: case 512: voxelBytes = 2; break;
        case 8: case 768: case 16: voxelBytes = 4; break;
        case 64: voxelBytes = 8; break;
        default:
            return fail(ErrorCode::Unsupported,
                        std::format("'{}' holds voxels of NIfTI data type {}, which is not read", path.string(), datatype));
        }
        if (fields.i16(72) != static_cast<std::int16_t>(voxelBytes * 8)) {
            return fail(ErrorCode::Format, std::format("'{}' declares a voxel size that contradicts its data type", path.string()));
        }
        const float offsetField = fields.f32(108);
        if (!(offsetField >= 352.0F) || offsetField > 1e9F || offsetField != std::floor(offsetField)) {
            return fail(ErrorCode::Format, std::format("'{}' declares an invalid position for its voxels", path.string()));
        }
        const auto dataOffset = static_cast<std::uint64_t>(offsetField);
        std::error_code sizeError;
        const std::uintmax_t fileBytes = std::filesystem::file_size(path, sizeError);
        const std::uint64_t sliceBytes = static_cast<std::uint64_t>(geometry.pixelCount()) * voxelBytes;
        if (sizeError || slices > (std::numeric_limits<std::uint64_t>::max() - dataOffset) / sliceBytes ||
            fileBytes < dataOffset + slices * sliceBytes) {
            return fail(ErrorCode::Format, std::format("'{}' is shorter than the volume it declares", path.string()));
        }
        // A slope of 0 means that the values are not scaled.
        float slope = fields.f32(112);
        float intercept = fields.f32(116);
        if (slope == 0.0F || !std::isfinite(slope) || !std::isfinite(intercept)) {
            slope = 1.0F;
            intercept = 0.0F;
        }

        std::unique_ptr<NiftiSource> source{new NiftiSource{std::move(file), path, geometry, slices, dataOffset, datatype, voxelBytes,
                                                            bigEndian, static_cast<double>(slope), static_cast<double>(intercept)}};
        source->description_ = {.name = "NIfTI volume, slices as stored (orientation not applied)",
                                .geometry = geometry,
                                .modality = options.modality,
                                .provenance = options.origin,
                                .origin = options.origin,
                                .framesPerSecond = 0.0};
        if (options.window) {
            source->low_ = options.window->first;
            source->high_ = options.window->second;
        } else if (auto ranged = source->findRange(); !ranged) {
            return std::unexpected(ranged.error());
        }
        return source;
    }

    [[nodiscard]] const StreamDescription& description() const noexcept override { return description_; }
    [[nodiscard]] std::uint64_t sliceCount() const noexcept { return slices_; }
    /// The values shown as black and as white.
    [[nodiscard]] std::pair<double, double> window() const noexcept { return {low_, high_}; }

    [[nodiscard]] Result<Frame> next() override {
        if (index_ >= slices_) {
            return fail(ErrorCode::EndOfStream, "the volume has no more slice");
        }
        if (auto read = readSlice(index_); !read) {
            return std::unexpected(read.error());
        }
        // Slices are not instants: each is given the time of its rank at one slice a second.
        auto frame = Frame::create(description_.geometry, index_, std::chrono::seconds{static_cast<std::int64_t>(index_)});
        if (!frame) {
            return frame;
        }
        const auto pixels = frame->pixels();
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            const double value = voxel(buffer_.data() + i * voxelBytes_, datatype_, voxelBytes_, bigEndian_) * slope_ + intercept_;
            pixels[i] = flat_ ? 0.0F : shownIn(value, low_, high_);
        }
        ++index_;
        return frame;
    }

private:
    NiftiSource(std::ifstream file, std::filesystem::path path, FrameGeometry geometry, std::uint64_t slices, std::uint64_t dataOffset,
                std::int16_t datatype, std::size_t voxelBytes, bool bigEndian, double slope, double intercept)
        : file_{std::move(file)}, path_{std::move(path)}, slices_{slices}, dataOffset_{dataOffset}, datatype_{datatype},
          voxelBytes_{voxelBytes}, bigEndian_{bigEndian}, slope_{slope}, intercept_{intercept},
          buffer_(geometry.pixelCount() * voxelBytes) {}

    [[nodiscard]] Result<void> readSlice(std::uint64_t index) {
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(dataOffset_ + index * buffer_.size()));
        file_.read(reinterpret_cast<char*>(buffer_.data()), static_cast<std::streamsize>(buffer_.size()));
        if (file_.gcount() != static_cast<std::streamsize>(buffer_.size())) {
            return fail(ErrorCode::Io, std::format("slice {} of '{}' could not be read", index, path_.string()));
        }
        return {};
    }

    /// The smallest and the largest finite value of the volume, read slice by slice.
    [[nodiscard]] Result<void> findRange() {
        double low = std::numeric_limits<double>::infinity();
        double high = -std::numeric_limits<double>::infinity();
        for (std::uint64_t slice = 0; slice < slices_; ++slice) {
            if (auto read = readSlice(slice); !read) {
                return read;
            }
            for (std::size_t i = 0; i < buffer_.size() / voxelBytes_; ++i) {
                const double value = voxel(buffer_.data() + i * voxelBytes_, datatype_, voxelBytes_, bigEndian_) * slope_ + intercept_;
                if (std::isfinite(value)) {
                    low = std::min(low, value);
                    high = std::max(high, value);
                }
            }
        }
        if (!(low < high)) {
            // The span is that of the smallest value its neighbours are apart by: one, or more for a value so large
            // that adding one to it changes nothing.
            // A volume of one value, or with no finite value: shown black, over a span that divides.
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
    std::uint64_t slices_;
    std::uint64_t dataOffset_;
    std::int16_t datatype_;
    std::size_t voxelBytes_;
    bool bigEndian_;
    double slope_;
    double intercept_;
    double low_{0.0};
    double high_{1.0};
    bool flat_{false}; ///< The volume holds one value, the largest there is: it is shown black, under its window.
    std::vector<std::uint8_t> buffer_;
    std::uint64_t index_{0};
};

} // namespace worldbolt
