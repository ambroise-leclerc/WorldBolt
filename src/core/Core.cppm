// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.core
// Role: the vocabulary every other module speaks: errors, stream descriptions, frames and the
//       measures that compare two frames. It imports nothing but the standard library.

export module worldbolt.core;

import std;

export namespace worldbolt {

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

enum class ErrorCode : std::uint8_t {
    InvalidArgument, ///< A parameter is outside what the function accepts.
    EndOfStream,     ///< A source has no more frame. This is how a stream ends, not a fault.
    Io,              ///< The operating system refused a file operation.
    Format,          ///< A recording does not have the expected layout.
    ShapeMismatch,   ///< Two frames that must have the same geometry do not.
    NotReady,        ///< A model has not observed enough frames to predict.
    Unsupported,     ///< The machine or the system cannot do what was asked.
};

[[nodiscard]] constexpr std::string_view toString(ErrorCode code) noexcept {
    switch (code) {
    case ErrorCode::InvalidArgument: return "invalid argument";
    case ErrorCode::EndOfStream: return "end of stream";
    case ErrorCode::Io: return "input/output error";
    case ErrorCode::Format: return "format error";
    case ErrorCode::ShapeMismatch: return "shape mismatch";
    case ErrorCode::NotReady: return "not ready";
    case ErrorCode::Unsupported: return "unsupported";
    }
    return "unknown error";
}

struct Error {
    ErrorCode code;
    std::string message;
};

/// Every fallible function of the workshop returns a Result: no exception crosses a module
/// boundary on purpose.
template <typename T>
using Result = std::expected<T, Error>;

[[nodiscard]] inline std::unexpected<Error> fail(ErrorCode code, std::string message) {
    return std::unexpected(Error{code, std::move(message)});
}

// ---------------------------------------------------------------------------------------------
// Stream description
// ---------------------------------------------------------------------------------------------

/// The numeric values are written in recordings: never renumber an entry, only append.
enum class Modality : std::uint8_t {
    Unknown = 0,
    Ultrasound = 1,
    Radiograph = 2,
    ComputedTomography = 3,
    MagneticResonance = 4,
    Camera = 5, ///< What a camera sees by visible light: no medical image.
};

[[nodiscard]] constexpr std::string_view toString(Modality modality) noexcept {
    switch (modality) {
    case Modality::Unknown: return "unknown";
    case Modality::Ultrasound: return "ultrasound";
    case Modality::Radiograph: return "radiograph";
    case Modality::ComputedTomography: return "computed tomography";
    case Modality::MagneticResonance: return "magnetic resonance";
    case Modality::Camera: return "camera";
    }
    return "unknown";
}

/// Where the frames of a stream come from. The numeric values are written in recordings: never
/// renumber an entry, only append.
enum class Provenance : std::uint8_t {
    Synthetic = 0, ///< Computed by a procedure, with no acquisition and no physical model.
    Real = 1,      ///< Acquired from a device or read from clinical data.
    Simulated = 2, ///< Produced by a physical simulation of the imaging chain.
    Replayed = 3,  ///< Read back from a recording made by the workshop.
};

[[nodiscard]] constexpr std::string_view toString(Provenance provenance) noexcept {
    switch (provenance) {
    case Provenance::Synthetic: return "synthetic";
    case Provenance::Real: return "real";
    case Provenance::Simulated: return "simulated";
    case Provenance::Replayed: return "replayed";
    }
    return "unknown";
}

struct FrameGeometry {
    std::uint32_t width{0};
    std::uint32_t height{0};

    /// The largest side a frame may have. It bounds the allocation a recording can ask for.
    static constexpr std::uint32_t maxSide = 8192;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return width > 0 && height > 0 && width <= maxSide && height <= maxSide;
    }
    [[nodiscard]] constexpr std::size_t pixelCount() const noexcept {
        return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    }
    friend constexpr bool operator==(const FrameGeometry&, const FrameGeometry&) = default;
};

/// What a source says about the stream it produces.
///
/// `origin` is what the data was when it was first produced. It equals `provenance` except for a
/// replayed stream, where it is the provenance of the recorded stream: a recording of real data
/// stays real data, whatever replays it.
struct StreamDescription {
    std::string name;
    FrameGeometry geometry;
    Modality modality{Modality::Unknown};
    Provenance provenance{Provenance::Synthetic};
    Provenance origin{Provenance::Synthetic};
    double framesPerSecond{0.0};
    /// What one column of a frame covers across, in metres: what turns a displacement of the
    /// probe into a displacement of the image. 0 when the stream does not say.
    double metresPerColumn{0.0};
    /// The terms under which the data may be used, in the words of worldbolt.terms ("licence",
    /// "licence_limits"...), when whoever brought it stated them (ADR-022). They stay with the
    /// data: a recording keeps them, and so does the recording of its replay. Empty: not stated.
    std::map<std::string, std::string, std::less<>> terms{};
};

/// When the last frame of a source that does not wait was taken: a camera goes on whether it is read or not (ADR-024).
struct Taken {
    std::chrono::steady_clock::time_point at;
    bool byTheDevice{true};  ///< Whether the device said when. Otherwise it is when the image came, and what went before is not known.
    std::uint64_t missed{0}; ///< How many images the device counted since the first frame given, and that nobody took.
};

/// What is done to the scene between two frames, as far as whoever does it knows: here, how far
/// the probe was moved along the surface (ADR-007). It is what a robot knows of itself, with no
/// image: an action says what was done, never what was seen.
struct Action {
    double probeLateralMetres{0.0};
    bool operator==(const Action&) const = default;
};

// ---------------------------------------------------------------------------------------------
// Frames
// ---------------------------------------------------------------------------------------------

/// Time since the first frame of the stream.
using Timestamp = std::chrono::nanoseconds;

/// One image of a stream: a row-major grid of intensities in [0, 1].
class Frame {
public:
    /// A black frame. Fails with InvalidArgument when the geometry is not valid.
    [[nodiscard]] static Result<Frame> create(FrameGeometry geometry, std::uint64_t sequence, Timestamp time) {
        if (!geometry.valid()) {
            return fail(ErrorCode::InvalidArgument,
                        std::format("frame geometry {}x{} is outside 1..{}", geometry.width, geometry.height,
                                    FrameGeometry::maxSide));
        }
        return Frame{geometry, sequence, time};
    }

    [[nodiscard]] FrameGeometry geometry() const noexcept { return geometry_; }
    [[nodiscard]] std::uint64_t sequence() const noexcept { return sequence_; }
    [[nodiscard]] Timestamp time() const noexcept { return time_; }

    [[nodiscard]] std::span<float> pixels() noexcept { return pixels_; }
    [[nodiscard]] std::span<const float> pixels() const noexcept { return pixels_; }

    /// Unchecked access: x < width and y < height are the caller's responsibility.
    [[nodiscard]] float& at(std::uint32_t x, std::uint32_t y) noexcept {
        return pixels_[static_cast<std::size_t>(y) * geometry_.width + x];
    }
    [[nodiscard]] float at(std::uint32_t x, std::uint32_t y) const noexcept {
        return pixels_[static_cast<std::size_t>(y) * geometry_.width + x];
    }

    void setSequence(std::uint64_t sequence) noexcept { sequence_ = sequence; }
    void setTime(Timestamp time) noexcept { time_ = time; }

private:
    Frame(FrameGeometry geometry, std::uint64_t sequence, Timestamp time)
        : geometry_{geometry}, sequence_{sequence}, time_{time}, pixels_(geometry.pixelCount(), 0.0F) {}

    FrameGeometry geometry_;
    std::uint64_t sequence_;
    Timestamp time_;
    std::vector<float> pixels_;
};

// ---------------------------------------------------------------------------------------------
// Measures
// ---------------------------------------------------------------------------------------------

/// Mean of the squared differences of two frames of the same geometry.
[[nodiscard]] inline Result<double> meanSquaredError(const Frame& a, const Frame& b) {
    if (a.geometry() != b.geometry()) {
        return fail(ErrorCode::ShapeMismatch,
                    std::format("cannot compare a {}x{} frame with a {}x{} frame", a.geometry().width,
                                a.geometry().height, b.geometry().width, b.geometry().height));
    }
    const auto left = a.pixels();
    const auto right = b.pixels();
    double sum = 0.0;
    for (std::size_t i = 0; i < left.size(); ++i) {
        const double difference = static_cast<double>(left[i]) - static_cast<double>(right[i]);
        sum += difference * difference;
    }
    return sum / static_cast<double>(left.size());
}

/// Peak signal-to-noise ratio in decibels for intensities in [0, 1]. Infinite when the error is 0.
[[nodiscard]] inline double peakSignalToNoiseRatio(double meanSquaredErrorValue) noexcept {
    if (meanSquaredErrorValue <= 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    return -10.0 * std::log10(meanSquaredErrorValue);
}

} // namespace worldbolt
