// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.sources
// Role: where frames come from. `Source` is the interface; this file holds the synthetic
//       ultrasound phantom and the replay of a recording. Real and simulated sources will
//       implement the same interface (ADR-005).

export module worldbolt.sources;

import std;
import worldbolt.core;
import worldbolt.recording;

namespace worldbolt {

/// SplitMix64 finaliser: a fixed integer mixing, so the phantom does not depend on the
/// implementation-defined sequences of the standard library's distributions.
[[nodiscard]] constexpr std::uint64_t mix(std::uint64_t value) noexcept {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

/// A number in [0, 1) that depends only on its four arguments.
[[nodiscard]] constexpr double unitHash(std::uint64_t seed, std::uint64_t a, std::uint64_t b, std::uint64_t c) noexcept {
    const std::uint64_t mixed = mix(mix(mix(mix(seed) ^ a) ^ b) ^ c);
    return static_cast<double>(mixed >> 11) * (1.0 / 9007199254740992.0);
}

[[nodiscard]] constexpr double smoothStep(double edge0, double edge1, double x) noexcept {
    const double t = std::clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

} // namespace worldbolt

export namespace worldbolt {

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

class Source {
public:
    Source() = default;
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;
    virtual ~Source() = default;

    [[nodiscard]] virtual const StreamDescription& description() const noexcept = 0;

    /// The next frame of the stream, or an EndOfStream error after the last one.
    [[nodiscard]] virtual Result<Frame> next() = 0;

    /// When the last frame given was taken, for a source of what goes on by itself. Nothing for one that is computed or read
    /// from a file, whose frames have no age, and before the first frame.
    [[nodiscard]] virtual std::optional<Taken> taken() const noexcept { return std::nullopt; }
};

struct SyntheticUltrasoundConfig {
    FrameGeometry geometry{128, 128};
    double framesPerSecond{30.0};
    /// Number of frames before the end of the stream. 0: the stream never ends.
    std::uint64_t frameCount{0};
    /// Selects the speckle texture and the noise. The same seed gives the same frames.
    std::uint64_t seed{1};
    /// Pulsations of the cavity per second.
    double cyclesPerSecond{1.2};
    /// Standard deviation of the noise added to every frame, in intensity units.
    double noiseLevel{0.02};
};

/// A procedural phantom that looks like a B-mode view of a pulsating cavity: echogenic tissue with
/// a speckle texture that stays attached to it, an anechoic cavity whose size follows a sine, a
/// brighter wall, attenuation with depth, and noise that changes at every frame.
///
/// It is a test pattern with known dynamics, not a simulation of ultrasound physics: nothing
/// learned or measured on it says anything about a clinical image.
class SyntheticUltrasoundSource final : public Source {
public:
    [[nodiscard]] static Result<std::unique_ptr<SyntheticUltrasoundSource>> create(const SyntheticUltrasoundConfig& config) {
        if (!config.geometry.valid()) {
            return fail(ErrorCode::InvalidArgument, "the synthetic source needs a valid geometry");
        }
        if (!(config.framesPerSecond > 0.0) || !std::isfinite(config.framesPerSecond)) {
            return fail(ErrorCode::InvalidArgument, "the frame rate must be a positive number");
        }
        if (!(config.cyclesPerSecond >= 0.0) || !std::isfinite(config.cyclesPerSecond)) {
            return fail(ErrorCode::InvalidArgument, "the pulsation rate must not be negative");
        }
        if (!(config.noiseLevel >= 0.0) || !std::isfinite(config.noiseLevel)) {
            return fail(ErrorCode::InvalidArgument, "the noise level must not be negative");
        }
        return std::unique_ptr<SyntheticUltrasoundSource>{new SyntheticUltrasoundSource{config}};
    }

    [[nodiscard]] const StreamDescription& description() const noexcept override { return description_; }

    [[nodiscard]] Result<Frame> next() override {
        if (config_.frameCount != 0 && index_ >= config_.frameCount) {
            return fail(ErrorCode::EndOfStream, "the synthetic source produced all its frames");
        }
        auto frame = render(config_, index_);
        if (frame) {
            ++index_;
        }
        return frame;
    }

    /// Frame `index` of the stream a configuration describes. It depends on nothing else, so any
    /// frame can be computed again without producing those before it.
    [[nodiscard]] static Result<Frame> render(const SyntheticUltrasoundConfig& config, std::uint64_t index) {
        const double seconds = static_cast<double>(index) / config.framesPerSecond;
        auto frame = Frame::create(config.geometry, index,
                                   std::chrono::duration_cast<Timestamp>(std::chrono::duration<double>{seconds}));
        if (!frame) {
            return frame;
        }
        const double pulsation = 1.0 + 0.25 * std::sin(2.0 * std::numbers::pi * config.cyclesPerSecond * seconds);
        const double radiusX = 0.42 * pulsation;
        const double radiusY = 0.24 * pulsation;
        const double width = static_cast<double>(config.geometry.width);
        const double height = static_cast<double>(config.geometry.height);
        for (std::uint32_t y = 0; y < config.geometry.height; ++y) {
            const double depth = (static_cast<double>(y) + 0.5) / height;        // 0 at the probe, 1 at the bottom
            const double attenuation = std::exp(-0.9 * depth);
            for (std::uint32_t x = 0; x < config.geometry.width; ++x) {
                const double lateral = 2.0 * (static_cast<double>(x) + 0.5) / width - 1.0; // -1 left, 1 right
                const double dx = lateral / radiusX;
                const double dy = (depth - 0.5) / radiusY;
                const double distance = std::sqrt(dx * dx + dy * dy);            // 1 on the cavity's edge
                const double tissue = smoothStep(0.92, 1.0, distance);           // 0 inside, 1 outside
                const double wall = std::exp(-std::pow((distance - 1.04) / 0.06, 2.0));
                const double echogenicity = 0.04 + 0.46 * tissue + 0.35 * wall;
                // Rayleigh-distributed speckle of mean 1, fixed in the image for a given seed.
                const double uniform = unitHash(config.seed, x, y, 0);
                const double speckle = std::sqrt(-2.0 * std::log(1.0 - uniform)) / 1.2533141373155003;
                // Gaussian noise that changes at every frame (Box-Muller on two hashed uniforms).
                const double u1 = unitHash(config.seed, x, y, 2 * index + 1);
                const double u2 = unitHash(config.seed, x, y, 2 * index + 2);
                const double noise = config.noiseLevel * std::sqrt(-2.0 * std::log(1.0 - u1)) *
                                     std::cos(2.0 * std::numbers::pi * u2);
                const double intensity = echogenicity * speckle * attenuation + noise;
                frame->at(x, y) = static_cast<float>(std::clamp(intensity, 0.0, 1.0));
            }
        }
        return frame;
    }

private:
    explicit SyntheticUltrasoundSource(const SyntheticUltrasoundConfig& config)
        : config_{config},
          description_{.name = "synthetic pulsating cavity",
                       .geometry = config.geometry,
                       .modality = Modality::Ultrasound,
                       .provenance = Provenance::Synthetic,
                       .origin = Provenance::Synthetic,
                       .framesPerSecond = config.framesPerSecond} {}

    SyntheticUltrasoundConfig config_;
    StreamDescription description_;
    std::uint64_t index_{0};
};

/// Replays a recording made by the workshop. Its description says `Replayed`, and keeps the origin
/// of the recorded data.
class ReplaySource final : public Source {
public:
    [[nodiscard]] static Result<std::unique_ptr<ReplaySource>> open(const std::filesystem::path& path) {
        auto reader = RecordingReader::open(path);
        if (!reader) {
            return std::unexpected(reader.error());
        }
        return std::unique_ptr<ReplaySource>{new ReplaySource{std::move(*reader)}};
    }

    [[nodiscard]] const StreamDescription& description() const noexcept override { return reader_.description(); }
    [[nodiscard]] Result<Frame> next() override { return reader_.next(); }
    /// Whether the recording carries the actions that led to its frames.
    [[nodiscard]] bool carriesActions() const noexcept { return reader_.carriesActions(); }
    /// The action that led to the frame `next` gave last, or nothing when the recording has none.
    [[nodiscard]] const std::optional<Action>& actionOfLast() const noexcept { return reader_.actionOfLast(); }

private:
    explicit ReplaySource(RecordingReader reader) : reader_{std::move(reader)} {}

    RecordingReader reader_;
};

} // namespace worldbolt
