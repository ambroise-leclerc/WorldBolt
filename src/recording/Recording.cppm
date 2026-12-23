// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.recording
// Role: the recording file of the workshop (.wbrec): a stream description followed by its frames.
//       The writer is used by the recording sink, the reader by the replay source.
//
// Layout, every integer little-endian whatever the machine:
//
//   header   8 bytes  "WBREC001"
//            u32      width
//            u32      height
//            u8       modality          (worldbolt::Modality)
//            u8       origin            (worldbolt::Provenance of the recorded stream)
//            u16      reserved, 0
//            f64      frames per second (IEEE 754 binary64)
//            u32      length of the name, at most 256
//            bytes    name, UTF-8, not terminated
//   frame    u64      sequence
//            i64      time in nanoseconds since the first frame of the stream
//            f32[]    width * height intensities, row-major (IEEE 754 binary32)
//
// A reader treats the file as untrusted: sizes are bounded before anything is allocated, and a
// frame cut short is a Format error, not an end of stream.

export module worldbolt.recording;

import std;
import worldbolt.core;

namespace worldbolt {

constexpr std::string_view recordingMagic = "WBREC001";
constexpr std::uint32_t maxNameLength = 256;

void putU32(std::string& out, std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<char>((value >> shift) & 0xFFU));
    }
}

void putU64(std::string& out, std::uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
        out.push_back(static_cast<char>((value >> shift) & 0xFFU));
    }
}

[[nodiscard]] std::uint32_t getU32(std::span<const char> bytes) {
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        value |= static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i])) << (8 * i);
    }
    return value;
}

[[nodiscard]] std::uint64_t getU64(std::span<const char> bytes) {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        value |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i])) << (8 * i);
    }
    return value;
}

} // namespace worldbolt

export namespace worldbolt {

class RecordingWriter {
public:
    /// Creates (or replaces) the file and writes its header. The description's provenance is not
    /// stored: a recording keeps the origin of its data, and is `Replayed` when read back.
    [[nodiscard]] static Result<RecordingWriter> create(const std::filesystem::path& path,
                                                        const StreamDescription& description) {
        if (!description.geometry.valid()) {
            return fail(ErrorCode::InvalidArgument, "cannot record a stream with an invalid geometry");
        }
        if (description.name.size() > maxNameLength) {
            return fail(ErrorCode::InvalidArgument,
                        std::format("stream name is longer than {} bytes", maxNameLength));
        }
        if (description.origin == Provenance::Replayed) {
            return fail(ErrorCode::InvalidArgument, "the origin of a stream cannot be 'replayed'");
        }
        std::ofstream file{path, std::ios::binary | std::ios::trunc};
        if (!file) {
            return fail(ErrorCode::Io, std::format("cannot create '{}'", path.string()));
        }
        std::string header{recordingMagic};
        putU32(header, description.geometry.width);
        putU32(header, description.geometry.height);
        header.push_back(static_cast<char>(description.modality));
        header.push_back(static_cast<char>(description.origin));
        header.push_back('\0');
        header.push_back('\0');
        putU64(header, std::bit_cast<std::uint64_t>(description.framesPerSecond));
        putU32(header, static_cast<std::uint32_t>(description.name.size()));
        header += description.name;
        file.write(header.data(), static_cast<std::streamsize>(header.size()));
        if (!file) {
            return fail(ErrorCode::Io, std::format("cannot write the header of '{}'", path.string()));
        }
        return RecordingWriter{std::move(file), path, description.geometry};
    }

    [[nodiscard]] Result<void> write(const Frame& frame) {
        if (frame.geometry() != geometry_) {
            return fail(ErrorCode::ShapeMismatch, "the frame does not have the geometry of the recording");
        }
        buffer_.clear();
        putU64(buffer_, frame.sequence());
        putU64(buffer_, static_cast<std::uint64_t>(frame.time().count()));
        for (const float pixel : frame.pixels()) {
            putU32(buffer_, std::bit_cast<std::uint32_t>(pixel));
        }
        file_.write(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
        if (!file_) {
            return fail(ErrorCode::Io, std::format("cannot write to '{}'", path_.string()));
        }
        ++frameCount_;
        return {};
    }

    /// Flushes the file. A recording that was not closed may miss its last frames.
    [[nodiscard]] Result<void> close() {
        if (file_.is_open()) {
            file_.close();
            if (file_.fail()) {
                return fail(ErrorCode::Io, std::format("cannot close '{}'", path_.string()));
            }
        }
        return {};
    }

    [[nodiscard]] std::uint64_t frameCount() const noexcept { return frameCount_; }

private:
    RecordingWriter(std::ofstream file, std::filesystem::path path, FrameGeometry geometry)
        : file_{std::move(file)}, path_{std::move(path)}, geometry_{geometry} {}

    std::ofstream file_;
    std::filesystem::path path_;
    FrameGeometry geometry_;
    std::string buffer_;
    std::uint64_t frameCount_{0};
};

class RecordingReader {
public:
    [[nodiscard]] static Result<RecordingReader> open(const std::filesystem::path& path) {
        std::ifstream file{path, std::ios::binary};
        if (!file) {
            return fail(ErrorCode::Io, std::format("cannot open '{}'", path.string()));
        }
        // magic, width, height, modality, origin, reserved, frame rate, name length
        std::array<char, 8 + 4 + 4 + 1 + 1 + 2 + 8 + 4> fixed{};
        file.read(fixed.data(), static_cast<std::streamsize>(fixed.size()));
        if (file.gcount() != static_cast<std::streamsize>(fixed.size())) {
            return fail(ErrorCode::Format, std::format("'{}' is too short to be a recording", path.string()));
        }
        const std::span<const char> bytes{fixed};
        if (std::string_view{fixed.data(), recordingMagic.size()} != recordingMagic) {
            return fail(ErrorCode::Format, std::format("'{}' is not a WorldBolt recording", path.string()));
        }
        StreamDescription description;
        description.geometry = FrameGeometry{getU32(bytes.subspan(8)), getU32(bytes.subspan(12))};
        if (!description.geometry.valid()) {
            return fail(ErrorCode::Format,
                        std::format("'{}' declares an invalid geometry {}x{}", path.string(),
                                    description.geometry.width, description.geometry.height));
        }
        const auto modality = static_cast<unsigned char>(fixed[16]);
        const auto origin = static_cast<unsigned char>(fixed[17]);
        if (modality > static_cast<unsigned char>(Modality::MagneticResonance)) {
            return fail(ErrorCode::Format, std::format("'{}' declares an unknown modality {}", path.string(), modality));
        }
        if (origin > static_cast<unsigned char>(Provenance::Simulated)) {
            return fail(ErrorCode::Format, std::format("'{}' declares an invalid origin {}", path.string(), origin));
        }
        description.modality = static_cast<Modality>(modality);
        description.origin = static_cast<Provenance>(origin);
        description.provenance = Provenance::Replayed;
        description.framesPerSecond = std::bit_cast<double>(getU64(bytes.subspan(20)));
        if (!std::isfinite(description.framesPerSecond) || description.framesPerSecond < 0.0) {
            return fail(ErrorCode::Format, std::format("'{}' declares an invalid frame rate", path.string()));
        }
        const std::uint32_t nameLength = getU32(bytes.subspan(28));
        if (nameLength > maxNameLength) {
            return fail(ErrorCode::Format, std::format("'{}' declares a name of {} bytes", path.string(), nameLength));
        }
        description.name.resize(nameLength);
        file.read(description.name.data(), static_cast<std::streamsize>(nameLength));
        if (file.gcount() != static_cast<std::streamsize>(nameLength)) {
            return fail(ErrorCode::Format, std::format("'{}' is cut short in its header", path.string()));
        }
        return RecordingReader{std::move(file), path, std::move(description)};
    }

    [[nodiscard]] const StreamDescription& description() const noexcept { return description_; }

    /// The next frame, EndOfStream after the last one, Format when a frame is cut short.
    [[nodiscard]] Result<Frame> next() {
        const std::size_t frameBytes = 16 + description_.geometry.pixelCount() * 4;
        buffer_.resize(frameBytes);
        file_.read(buffer_.data(), static_cast<std::streamsize>(frameBytes));
        const auto read = static_cast<std::size_t>(file_.gcount());
        if (read == 0) {
            return fail(ErrorCode::EndOfStream, "the recording has no more frame");
        }
        if (read != frameBytes) {
            return fail(ErrorCode::Format,
                        std::format("'{}' is cut short: {} of the {} bytes of a frame", path_.string(), read, frameBytes));
        }
        const std::span<const char> bytes{buffer_};
        auto frame = Frame::create(description_.geometry, getU64(bytes),
                                   Timestamp{static_cast<std::int64_t>(getU64(bytes.subspan(8)))});
        if (!frame) {
            return std::unexpected(frame.error());
        }
        const auto pixels = frame->pixels();
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = std::bit_cast<float>(getU32(bytes.subspan(16 + i * 4)));
        }
        return frame;
    }

private:
    RecordingReader(std::ifstream file, std::filesystem::path path, StreamDescription description)
        : file_{std::move(file)}, path_{std::move(path)}, description_{std::move(description)} {}

    std::ifstream file_;
    std::filesystem::path path_;
    StreamDescription description_;
    std::vector<char> buffer_;
};

} // namespace worldbolt
