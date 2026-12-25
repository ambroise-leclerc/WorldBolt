// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.recording
// Role: the recording file of the workshop (.wbrec): a stream description followed by its frames.
//       The writer is used by the recording sink, the reader by the replay source.
//
// Layout of version 2, every integer little-endian whatever the machine:
//
//   header   8 bytes  "WBREC002"
//            u32      width
//            u32      height
//            u8       modality          (worldbolt::Modality)
//            u8       origin            (worldbolt::Provenance of the recorded stream)
//            u16      flags: bit 0, the frames carry actions; the others 0
//            f64      frames per second (IEEE 754 binary64)
//            f64      metres one column covers across, or 0 when the stream does not say
//            u32      length of the name, at most 256
//            bytes    name, UTF-8, not terminated
//   frame    u64      sequence
//            i64      time in nanoseconds since the first frame of the stream
//            f64      how far the probe was moved along the surface since the frame before, in
//                     metres: the action that led to the frame (ADR-007). 0 without the flag
//            f32[]    width * height intensities, row-major (IEEE 754 binary32)
//
// Version 3, "WBREC003", is version 2 with the terms under which the data may be used, after the
// name: a u32, their length, at most 1400 bytes, then a line "key<tab>text\n" for each entry, in
// the order of the keys (worldbolt.terms). It is written only for a stream that states terms, and
// a program that knows only version 2 refuses it rather than leave them out without a word.
//
// Version 1, "WBREC001", is still read: it has neither the metres of a column nor the action of a
// frame, and its two bytes of flags were reserved and are not looked at.
//
// A reader treats the file as untrusted: sizes are bounded before anything is allocated, and a
// frame cut short is a Format error, not an end of stream.

export module worldbolt.recording;

import std;
import worldbolt.core;
import worldbolt.terms;

namespace worldbolt {

constexpr std::string_view recordingMagic = "WBREC002";
constexpr std::string_view recordingMagicOfVersion1 = "WBREC001";
constexpr std::string_view recordingMagicOfVersion3 = "WBREC003";
constexpr std::uint32_t maxTermsLength = 1400;
constexpr std::uint16_t recordingCarriesActions = 1;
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

/// The entries of the terms, from the lines a recording holds. Nothing when a line is not one, or
/// says a key a second time.
[[nodiscard]] std::optional<std::map<std::string, std::string, std::less<>>> termsFrom(std::string_view text) {
    std::map<std::string, std::string, std::less<>> entries;
    while (!text.empty()) {
        const std::size_t end = text.find('\n');
        const std::size_t tab = text.find('\t');
        if (end == std::string_view::npos || tab == std::string_view::npos || tab > end ||
            !entries.emplace(text.substr(0, tab), text.substr(tab + 1, end - tab - 1)).second) {
            return std::nullopt;
        }
        text.remove_prefix(end + 1);
    }
    return entries;
}

} // namespace worldbolt

export namespace worldbolt {

class RecordingWriter {
public:
    /// Creates (or replaces) the file and writes its header. The description's provenance is not
    /// stored: a recording keeps the origin of its data, and is `Replayed` when read back. With
    /// `withActions`, each frame is written with the action that led to it; without, the
    /// recording says that nothing told it what was done.
    ///
    /// With `onlyIfNew`, the file is created only if nothing has its name, a link that leads
    /// nowhere included, and what is there is left as it is: for whoever must not write over a
    /// recording. Its refusal says that the file exists.
    [[nodiscard]] static Result<RecordingWriter> create(const std::filesystem::path& path,
                                                        const StreamDescription& description, bool withActions = false, bool onlyIfNew = false) {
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
        if (!std::isfinite(description.metresPerColumn) || description.metresPerColumn < 0.0) {
            return fail(ErrorCode::InvalidArgument, "what a column covers is a finite number of metres, or 0 when it is not known");
        }
        // Terms that could not be told of the recording are refused now, and not when it is used.
        std::string terms;
        if (!description.terms.empty()) {
            const auto told = termsOf(description.terms);
            if (!told) {
                return fail(ErrorCode::InvalidArgument, told.error().message);
            }
            if (*told) {
                for (const auto& [key, text] : entriesOf(**told)) {
                    terms += std::format("{}\t{}\n", key, text);
                }
            }
        }
        if (terms.size() > maxTermsLength) {
            return fail(ErrorCode::InvalidArgument, std::format("the terms of the data are longer than {} bytes", maxTermsLength));
        }
        std::ofstream file{path, onlyIfNew ? std::ios::binary | std::ios::noreplace : std::ios::binary | std::ios::trunc};
        if (!file) {
            std::error_code ignored;
            if (onlyIfNew && std::filesystem::symlink_status(path, ignored).type() != std::filesystem::file_type::not_found && !ignored) {
                return fail(ErrorCode::Io, std::format("'{}' exists: a recording is not written over", path.string()));
            }
            return fail(ErrorCode::Io, std::format("cannot create '{}'", path.string()));
        }
        std::string header{terms.empty() ? recordingMagic : recordingMagicOfVersion3};
        putU32(header, description.geometry.width);
        putU32(header, description.geometry.height);
        header.push_back(static_cast<char>(description.modality));
        header.push_back(static_cast<char>(description.origin));
        header.push_back(static_cast<char>(withActions ? recordingCarriesActions : 0));
        header.push_back('\0');
        putU64(header, std::bit_cast<std::uint64_t>(description.framesPerSecond));
        putU64(header, std::bit_cast<std::uint64_t>(description.metresPerColumn));
        putU32(header, static_cast<std::uint32_t>(description.name.size()));
        header += description.name;
        if (!terms.empty()) {
            putU32(header, static_cast<std::uint32_t>(terms.size()));
            header += terms;
        }
        file.write(header.data(), static_cast<std::streamsize>(header.size()));
        const std::uint64_t begun = header.size();
        if (!file) {
            if (onlyIfNew) {
                // What this call created and could not begin is not left where a recording would be looked for.
                file.close();
                std::error_code ignored;
                std::filesystem::remove(path, ignored);
            }
            return fail(ErrorCode::Io, std::format("cannot write the header of '{}'", path.string()));
        }
        return RecordingWriter{std::move(file), path, description.geometry, withActions, begun};
    }

    /// Writes a frame, with the action that led to it when the recording carries actions. An
    /// action given to a recording that carries none is refused: it would be lost without a word.
    /// So is a frame without its action in a recording that carries them: a zero written in its
    /// place would say that the probe stayed still.
    [[nodiscard]] Result<void> write(const Frame& frame, const Action* action = nullptr) {
        if (frame.geometry() != geometry_) {
            return fail(ErrorCode::ShapeMismatch, "the frame does not have the geometry of the recording");
        }
        if (action != nullptr && !withActions_) {
            return fail(ErrorCode::InvalidArgument, "this recording was created without actions: the action of a frame would be lost");
        }
        if (action == nullptr && withActions_) {
            return fail(ErrorCode::InvalidArgument, "this recording was created with actions: a frame needs the one that led to it");
        }
        if (action != nullptr && !std::isfinite(action->probeLateralMetres)) {
            return fail(ErrorCode::InvalidArgument, "an action is a finite number of metres");
        }
        buffer_.clear();
        putU64(buffer_, frame.sequence());
        putU64(buffer_, static_cast<std::uint64_t>(frame.time().count()));
        putU64(buffer_, std::bit_cast<std::uint64_t>(action != nullptr ? action->probeLateralMetres : 0.0));
        for (const float pixel : frame.pixels()) {
            putU32(buffer_, std::bit_cast<std::uint32_t>(pixel));
        }
        file_.write(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
        if (!file_) {
            return fail(ErrorCode::Io, std::format("cannot write to '{}'", path_.string()));
        }
        ++frameCount_;
        bytes_ += buffer_.size();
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
    /// The bytes given to the file, its header included: its size once it is closed.
    [[nodiscard]] std::uint64_t byteCount() const noexcept { return bytes_; }
    /// The bytes the last frame took, with its number, its time and its action. 0 before the first.
    [[nodiscard]] std::uint64_t bytesOfTheLastFrame() const noexcept { return frameCount_ > 0 ? buffer_.size() : 0; }
    [[nodiscard]] bool carriesActions() const noexcept { return withActions_; }

private:
    RecordingWriter(std::ofstream file, std::filesystem::path path, FrameGeometry geometry, bool withActions, std::uint64_t begun)
        : file_{std::move(file)}, path_{std::move(path)}, geometry_{geometry}, withActions_{withActions}, bytes_{begun} {}

    std::ofstream file_;
    std::filesystem::path path_;
    FrameGeometry geometry_;
    bool withActions_;
    std::string buffer_;
    std::uint64_t frameCount_{0};
    std::uint64_t bytes_{0};
};

class RecordingReader {
public:
    [[nodiscard]] static Result<RecordingReader> open(const std::filesystem::path& path) {
        std::ifstream file{path, std::ios::binary};
        if (!file) {
            return fail(ErrorCode::Io, std::format("cannot open '{}'", path.string()));
        }
        // magic, width, height, modality, origin, flags, frame rate; then, in version 2, the metres of a column;
        // then the length of the name
        std::array<char, 8 + 4 + 4 + 1 + 1 + 2 + 8 + 8 + 4> fixed{};
        file.read(fixed.data(), 8);
        if (file.gcount() != 8) {
            return fail(ErrorCode::Format, std::format("'{}' is too short to be a recording", path.string()));
        }
        const std::string_view magic{fixed.data(), recordingMagic.size()};
        if (magic != recordingMagic && magic != recordingMagicOfVersion1 && magic != recordingMagicOfVersion3) {
            return fail(ErrorCode::Format, std::format("'{}' is not a WorldBolt recording", path.string()));
        }
        const int version = magic == recordingMagicOfVersion1 ? 1 : (magic == recordingMagic ? 2 : 3);
        const std::size_t fixedBytes = version >= 2 ? fixed.size() : fixed.size() - 8;
        file.read(fixed.data() + 8, static_cast<std::streamsize>(fixedBytes - 8));
        if (file.gcount() != static_cast<std::streamsize>(fixedBytes - 8)) {
            return fail(ErrorCode::Format, std::format("'{}' is too short to be a recording", path.string()));
        }
        const std::span<const char> bytes{fixed};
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
        bool withActions = false;
        if (version >= 2) {
            const auto flags = static_cast<std::uint16_t>(static_cast<unsigned char>(fixed[18]) | (static_cast<unsigned char>(fixed[19]) << 8));
            if ((flags & ~recordingCarriesActions) != 0) {
                return fail(ErrorCode::Format, std::format("'{}' declares flags this version does not know: {:#06x}", path.string(), flags));
            }
            withActions = (flags & recordingCarriesActions) != 0;
            description.metresPerColumn = std::bit_cast<double>(getU64(bytes.subspan(28)));
            if (!std::isfinite(description.metresPerColumn) || description.metresPerColumn < 0.0) {
                return fail(ErrorCode::Format, std::format("'{}' declares an invalid width of a column", path.string()));
            }
        }
        const std::uint32_t nameLength = getU32(bytes.subspan(version >= 2 ? 36 : 28));
        if (nameLength > maxNameLength) {
            return fail(ErrorCode::Format, std::format("'{}' declares a name of {} bytes", path.string(), nameLength));
        }
        description.name.resize(nameLength);
        file.read(description.name.data(), static_cast<std::streamsize>(nameLength));
        if (file.gcount() != static_cast<std::streamsize>(nameLength)) {
            return fail(ErrorCode::Format, std::format("'{}' is cut short in its header", path.string()));
        }
        if (version == 3) {
            std::array<char, 4> length{};
            file.read(length.data(), 4);
            const std::uint32_t termsLength = file.gcount() == 4 ? getU32(length) : 0;
            if (termsLength == 0 || termsLength > maxTermsLength) {
                return fail(ErrorCode::Format, std::format("'{}' does not hold the terms its version says it does", path.string()));
            }
            std::string text(termsLength, '\0');
            file.read(text.data(), static_cast<std::streamsize>(termsLength));
            if (file.gcount() != static_cast<std::streamsize>(termsLength)) {
                return fail(ErrorCode::Format, std::format("'{}' is cut short in its header", path.string()));
            }
            auto entries = termsFrom(text);
            if (!entries) {
                return fail(ErrorCode::Format, std::format("'{}' holds terms that are not lines of a key and its text", path.string()));
            }
            // Read by the same rules as those of a weights file, and kept as they are said: a recording whose terms cannot be told is refused.
            const auto told = termsOf(*entries);
            if (!told || !*told) {
                return fail(ErrorCode::Format, std::format("'{}': {}", path.string(), told ? "it states no licence among its terms" : told.error().message));
            }
            description.terms = entriesOf(**told);
        }
        return RecordingReader{std::move(file), path, std::move(description), version, withActions};
    }

    [[nodiscard]] const StreamDescription& description() const noexcept { return description_; }
    /// The version of the format the file is written in: 1 to 3.
    [[nodiscard]] int version() const noexcept { return version_; }
    /// Whether the frames carry the actions that led to them.
    [[nodiscard]] bool carriesActions() const noexcept { return withActions_; }
    /// The action that led to the frame `next` gave last. Nothing when the recording carries no
    /// action, and before the first frame.
    [[nodiscard]] const std::optional<Action>& actionOfLast() const noexcept { return actionOfLast_; }

    /// The next frame, EndOfStream after the last one, Format when a frame is cut short.
    [[nodiscard]] Result<Frame> next() {
        const std::size_t head = version_ >= 2 ? 24 : 16;
        const std::size_t frameBytes = head + description_.geometry.pixelCount() * 4;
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
        if (withActions_) {
            const double moved = std::bit_cast<double>(getU64(bytes.subspan(16)));
            if (!std::isfinite(moved)) {
                return fail(ErrorCode::Format, std::format("'{}' holds an action that is not a number", path_.string()));
            }
            actionOfLast_ = Action{.probeLateralMetres = moved};
        }
        const auto pixels = frame->pixels();
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = std::bit_cast<float>(getU32(bytes.subspan(head + i * 4)));
        }
        return frame;
    }

private:
    RecordingReader(std::ifstream file, std::filesystem::path path, StreamDescription description, int version, bool withActions)
        : file_{std::move(file)}, path_{std::move(path)}, description_{std::move(description)}, version_{version}, withActions_{withActions} {}

    std::ifstream file_;
    std::filesystem::path path_;
    StreamDescription description_;
    int version_;
    bool withActions_;
    std::optional<Action> actionOfLast_;
    std::vector<char> buffer_;
};

} // namespace worldbolt
