// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.sources.simulated
// Role: a source whose frames come from a physical simulation of the imaging chain (ADR-016): a
//       B-mode view of tissue computed with the linear model of pulse-echo imaging.
//
//         tissue     a field of scatterers attached to the tissue, which moves and deforms
//         pulse      what the probe receives from one scatterer: a carrier under a Gaussian
//                    envelope in depth, a Gaussian beam across
//         echo       the sum of what every scatterer returns, attenuated with depth
//         receiver   noise added, depth gain, envelope of the echo, logarithmic compression
//
//       What the probe sees depends on where it is: its pose is an input of every frame, which
//       is what lets a simulated robot hold it (ADR-007).
//
// It is a first-order model: one scattering, a beam that does not change with depth, a straight
// path, a linear array. It has no refraction, no shadow behind a structure, no reverberation, no
// harmonics, and of elevation only that a plane away from the cavity cuts less of it, in other
// tissue: the beam has no thickness. Its speckle is physical in kind, and nothing measured on it says
// anything about a clinical image.

export module worldbolt.sources.simulated;

import std;
import worldbolt.core;
import worldbolt.sources;

namespace worldbolt {

/// SplitMix64 finaliser: a fixed integer mixing, so that the field does not depend on the
/// implementation-defined sequences of the standard library's distributions.
[[nodiscard]] constexpr std::uint64_t scramble(std::uint64_t value) noexcept {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

/// A number of mean 0 and variance 1, uniform between -sqrt(3) and sqrt(3), that depends only on
/// its arguments. A scatterer's strength needs no particular law: the sum over a resolution cell
/// is what the image shows.
[[nodiscard]] constexpr double strength(std::uint64_t seed, std::int64_t a, std::int64_t b, std::uint64_t c) noexcept {
    const std::uint64_t mixed =
        scramble(scramble(scramble(scramble(seed) ^ static_cast<std::uint64_t>(a)) ^ static_cast<std::uint64_t>(b)) ^ c);
    return (static_cast<double>(mixed >> 11) * (1.0 / 9007199254740992.0) - 0.5) * 3.4641016151377544;
}

/// The standard deviation of a Gaussian whose full width at half maximum is `width`.
[[nodiscard]] constexpr double deviationOf(double width) noexcept { return width / 2.3548200450309493; }

} // namespace worldbolt

export namespace worldbolt {

/// Where the probe is: the position of the centre of its aperture along the surface of the
/// tissue, in metres, in the frame of the tissue.
struct ProbePose {
    double lateralMetres{0.0};
    double outOfPlaneMetres{0.0}; ///< How far the plane of the image is from the centres of the cavities, across that plane.
    bool operator==(const ProbePose&) const = default;
};

/// What says where the probe is at each frame: a script, or a simulated robot that holds it.
class ProbeMotion {
public:
    ProbeMotion() = default;
    ProbeMotion(const ProbeMotion&) = delete;
    ProbeMotion& operator=(const ProbeMotion&) = delete;
    virtual ~ProbeMotion() = default;

    /// The pose of the probe when frame `frame` is acquired, `seconds` after the first.
    [[nodiscard]] virtual ProbePose poseAt(std::uint64_t frame, double seconds) const = 0;
};

/// A probe that goes back and forth along the surface, following a sine.
class SweepingProbe final : public ProbeMotion {
public:
    SweepingProbe(double amplitudeMetres, double periodSeconds) : amplitude_{amplitudeMetres}, period_{periodSeconds} {}
    [[nodiscard]] ProbePose poseAt(std::uint64_t, double seconds) const override {
        return {.lateralMetres = period_ > 0.0 ? amplitude_ * std::sin(2.0 * std::numbers::pi * seconds / period_) : 0.0};
    }

private:
    double amplitude_;
    double period_;
};

/// A cavity beside the first: a hole in the tissue, with a wall as the first has, that the tissue carries as it moves
/// away from the first and back. Its place is that of its centre in tissue at rest. It can pulsate too, by its own cycle:
/// the tissue then moves away from it as from the first, and carries the first.
struct CarriedCavity {
    double radiusMetres{0.0}; ///< At rest.
    double lateralMetres{0.0};
    double depthMetres{0.0};
    double pulsation{0.0}; ///< How much its radius changes, as a fraction of its value at rest. 0: it does not pulsate.
    double cyclesPerSecond{0.0};
    double cyclePhase{0.0}; ///< Where its pulsation is in its cycle at the first frame, as a part of a cycle.
    bool operator==(const CarriedCavity&) const = default;
};

struct SimulatedUltrasoundConfig {
    FrameGeometry geometry{128, 128};
    double widthMetres{0.040}; ///< What the image covers across.
    double depthMetres{0.040}; ///< What the image covers in depth, from the surface.
    double framesPerSecond{30.0};
    /// Number of frames before the end of the stream. 0: the stream never ends.
    std::uint64_t frameCount{0};
    /// Selects the scatterers and the noise. The same seed gives the same tissue.
    std::uint64_t seed{1};

    // The probe and its receiver.
    double centreFrequencyHertz{2.5e6};
    double speedOfSoundMetresPerSecond{1540.0};
    /// The length of the pulse: the width at half maximum of its envelope, in periods of the carrier.
    double pulseCycles{2.0};
    /// The width at half maximum of the beam, across.
    double beamWidthMetres{0.0012};
    /// How far out of its plane the probe has to go to see wholly other scatterers.
    double sliceMetres{0.003};
    /// What tissue takes from the wave, in decibels per centimetre travelled and per megahertz.
    double attenuation{0.5};
    /// The part of that loss the receiver's depth gain gives back: 1 gives back all of it, and
    /// amplifies the noise as much.
    double depthGain{1.0};
    /// The receiver's noise, in decibels relative to the echo of tissue at the surface.
    double noiseDecibels{-40.0};
    /// What the display shows between black and white, in decibels.
    double dynamicRangeDecibels{50.0};

    // The tissue: a cavity that pulsates in tissue that moves away from it and back.
    double cavityLateralMetres{0.0};    ///< Of its centre, across from the origin of the tissue, to the right when positive.
    double cavityDepthMetres{0.020};    ///< Of its centre, under the surface.
    double cavityRadiusMetres{0.008};   ///< At rest.
    double cavityPulsation{0.2};        ///< How much the radius changes, as a fraction of its value at rest.
    double cyclesPerSecond{1.2};        ///< Pulsations per second.
    double cyclePhase{0.0};             ///< Where the pulsation is in its cycle at the first frame, as a part of a cycle from 0 to 1.
    double wallThicknessMetres{0.0025}; ///< Of the brighter tissue around the cavity, at rest.
    double wallDecibels{6.0};           ///< Its echo relative to the tissue's.
    double cavityDecibels{-30.0};       ///< The echo of what fills the cavity, relative to the tissue's.

    /// The cavities beside the first, `mostCavities` with it at most. None: a scene of one cavity.
    std::vector<CarriedCavity> others{};

    /// The number of the scene these values were drawn from (`sceneOf`). 0: the scene of ADR-016,
    /// or values that were set one by one. It changes nothing of what is rendered: it is what the
    /// stream says of itself.
    std::uint64_t scene{0};
};

/// The radius of the cavity at a time, in seconds since the first frame.
[[nodiscard]] double cavityRadiusAt(const SimulatedUltrasoundConfig& config, double seconds) noexcept {
    return config.cavityRadiusMetres *
           (1.0 + config.cavityPulsation * std::sin(2.0 * std::numbers::pi * (config.cyclesPerSecond * seconds + config.cyclePhase)));
}

/// The same of a cavity beside the first.
[[nodiscard]] double cavityRadiusAt(const CarriedCavity& cavity, double seconds) noexcept {
    return cavity.pulsation != 0.0 ? cavity.radiusMetres * (1.0 + cavity.pulsation * std::sin(2.0 * std::numbers::pi * (cavity.cyclesPerSecond * seconds + cavity.cyclePhase)))
                                   : cavity.radiusMetres;
}

/// The radius of the disc a plane cuts in a sphere, `outOfPlane` from its centre: 0 when it does not reach it.
[[nodiscard]] double sectionOf(double radius, double outOfPlane) noexcept {
    return outOfPlane == 0.0 ? radius : std::sqrt(std::max(0.0, radius * radius - outOfPlane * outOfPlane));
}

/// The scene of a number: what `base` describes for 0, and for any other number a scene drawn
/// from it, the same for the same number on every machine. What is drawn: where the cavity is,
/// across and in depth, its size, how much and how fast it pulsates and where it is in its cycle
/// at the first frame; the frequency of the probe and the width of its beam; and what tissue
/// takes from the wave. The geometry, the field of view, the seed of the tissue and the frame
/// rate are those of `base`: a scene is what is looked at, a seed the grain of what it is made
/// of. Every scene keeps its cavity whole in a field of view of 40 mm by 40 mm, at its largest.
[[nodiscard]] SimulatedUltrasoundConfig sceneOf(std::uint64_t number, SimulatedUltrasoundConfig base = {}) {
    if (number == 0) {
        return base;
    }
    std::uint64_t drawn = 0;
    // A number between two bounds, the same for a scene and the rank of what is drawn.
    const auto between = [&](double low, double high) {
        const double unit = strength(0x5CE7EULL ^ number, static_cast<std::int64_t>(drawn++), 0, 0) / 3.4641016151377544 + 0.5;
        return low + (high - low) * unit;
    };
    SimulatedUltrasoundConfig scene = base;
    scene.scene = number;
    scene.cavityRadiusMetres = between(0.005, 0.009);
    scene.cavityPulsation = between(0.08, 0.28);
    scene.cyclesPerSecond = between(0.8, 1.8);
    scene.cyclePhase = between(0.0, 1.0);
    // The cavity at its largest, with its wall, stays 2 mm inside a field of view of 40 mm by 40 mm.
    const double reach = scene.cavityRadiusMetres * (1.0 + scene.cavityPulsation) + scene.wallThicknessMetres + 0.002;
    scene.cavityLateralMetres = between(-(0.020 - reach), 0.020 - reach);
    scene.cavityDepthMetres = between(reach, 0.040 - reach);
    scene.centreFrequencyHertz = between(2.0e6, 3.5e6);
    scene.beamWidthMetres = between(0.0010, 0.0018);
    scene.attenuation = between(0.3, 0.7);
    return scene;
}

/// How the tissue is moved at an instant by the cavities that pulsate.
///
/// Tissue keeps its area as a cavity changes: a point at the distance rho of its centre is moved, in the same direction,
/// to the distance r such that r^2 - radius^2 = rho^2 - rest^2. Of two cavities that pulsate, the law of the first is
/// applied, then that of the second around where the first carried its centre. Each keeps every area, and so do the two
/// one after the other; the area of each hole is that of its radius at that instant, whatever shape the other gives it. The
/// place of a point depends on the instant and not on what came before it: tissue comes back where it was. Taken in the
/// other order, the two laws put a point elsewhere, by a little: the order is a choice of the model.
class TissueMotion {
public:
    /// `outOfPlane` is how far the plane is from the centre of the first cavity, a sphere: what is said above is then of the
    /// discs it cuts, at rest and now.
    TissueMotion(const SimulatedUltrasoundConfig& config, double seconds, double outOfPlane = 0.0) {
        pulses_[count_++] = {.cavity = 0, .across = config.cavityLateralMetres, .depth = config.cavityDepthMetres, .rest = sectionOf(config.cavityRadiusMetres, outOfPlane),
                             .now = sectionOf(cavityRadiusAt(config, seconds), outOfPlane)};
        for (std::size_t i = 0; i < config.others.size() && count_ < pulses_.size(); ++i) {
            const CarriedCavity& other = config.others[i];
            if (other.pulsation != 0.0) {
                const auto [across, depth] = forward(other.lateralMetres, other.depthMetres);
                pulses_[count_++] = {.cavity = i + 1, .across = across, .depth = depth, .rest = other.radiusMetres, .now = cavityRadiusAt(other, seconds)};
            }
        }
    }

    /// Where a point of the tissue at rest is now. The law of the cavity numbered `but`, the first being 0, is left out: the
    /// middle of a cavity is not moved by its own.
    [[nodiscard]] std::pair<double, double> forward(double across, double depth, std::size_t but = none) const noexcept {
        for (const Pulse& pulse : pulses()) {
            if (pulse.cavity == but) {
                continue;
            }
            const double fromCentreX = across - pulse.across;
            const double fromCentreZ = depth - pulse.depth;
            const double before = std::hypot(fromCentreX, fromCentreZ);
            if (before <= 0.0) {
                continue;
            }
            const double scale = std::sqrt(std::max(0.0, before * before - pulse.rest * pulse.rest + pulse.now * pulse.now)) / before;
            across = pulse.across + fromCentreX * scale;
            depth = pulse.depth + fromCentreZ * scale;
        }
        return {across, depth};
    }

    /// Whether a place is now inside the cavity numbered `cavity`, whose centre is at rest at (`atAcross`, `atDepth`) and
    /// whose radius is `rest`: whether the way back of the way the tissue moves leads into it.
    [[nodiscard]] bool isInside(std::size_t cavity, double atAcross, double atDepth, double rest, double across, double depth) const noexcept {
        for (const Pulse& pulse : pulses() | std::views::reverse) {
            const double fromCentreX = across - pulse.across;
            const double fromCentreZ = depth - pulse.depth;
            const double now = std::hypot(fromCentreX, fromCentreZ);
            const double before = now * now - pulse.now * pulse.now + pulse.rest * pulse.rest;
            if (before <= 0.0 || now <= 0.0) {
                return pulse.cavity == cavity; // nothing at rest comes here: it is in the hole of this one
            }
            const double back = std::sqrt(before) / now;
            across = pulse.across + fromCentreX * back;
            depth = pulse.depth + fromCentreZ * back;
        }
        return std::hypot(across - atAcross, depth - atDepth) < rest;
    }

    /// How far a point of the tissue can be from where it is at rest: a bound.
    [[nodiscard]] double reach() const noexcept {
        double reach = std::abs(pulses_[0].now - pulses_[0].rest);
        for (const Pulse& pulse : pulses().subspan(1)) {
            // What the tissue makes of a hole is not round, and is a little nearer to its middle on one side.
            reach += 1.5 * std::abs(pulse.now - pulse.rest);
        }
        return reach;
    }
    [[nodiscard]] bool byOneCavity() const noexcept { return count_ == 1; }

    static constexpr std::size_t none = std::numeric_limits<std::size_t>::max();

private:
    /// The law of a cavity: its centre where the laws before it carried it, its radius at rest and now.
    struct Pulse {
        std::size_t cavity{0};
        double across{0.0};
        double depth{0.0};
        double rest{0.0};
        double now{0.0};
    };
    [[nodiscard]] std::span<const Pulse> pulses() const noexcept { return std::span{pulses_}.first(count_); }

    std::array<Pulse, 4> pulses_{};
    std::size_t count_{0};
};

/// Where a point of the tissue is at an instant, from where it is at rest (`TissueMotion`). A
/// point inside a cavity that pulsates is not tissue: it is given back where it is.
[[nodiscard]] std::pair<double, double> carried(const SimulatedUltrasoundConfig& config, double seconds, double acrossAtRest, double depthAtRest) noexcept {
    const bool inAHole = std::hypot(acrossAtRest - config.cavityLateralMetres, depthAtRest - config.cavityDepthMetres) < config.cavityRadiusMetres ||
                         std::ranges::any_of(config.others, [&](const CarriedCavity& other) {
                             return other.pulsation != 0.0 && std::hypot(acrossAtRest - other.lateralMetres, depthAtRest - other.depthMetres) < other.radiusMetres;
                         });
    return inAHole ? std::pair{acrossAtRest, depthAtRest} : TissueMotion{config, seconds}.forward(acrossAtRest, depthAtRest);
}

/// The most cavities a scene is given.
constexpr std::size_t mostCavities = 4;

/// A scene with `count` cavities, the first included, the others drawn from the number of the
/// scene: the radius of each, between 3 and 5 mm, and a place where it is whole in a field of view of
/// 40 mm by 40 mm with 1 mm to spare, its wall possibly cut by an edge, and where its wall is 1 mm
/// clear of the wall of the first cavity at its largest, and of those of the others. The same for the
/// same scene on every machine, and the second is the same whether there is a third or not. A
/// scene where one finds no such place among 64 draws is given back with those that did: a
/// reader asks how many `others` it has.
[[nodiscard]] SimulatedUltrasoundConfig withCavities(SimulatedUltrasoundConfig scene, std::size_t count) {
    scene.others.clear();
    for (std::size_t rank = 1; rank < std::min(count, mostCavities); ++rank) {
        std::uint64_t drawn = 0;
        const auto between = [&](double low, double high) {
            const double unit = strength(0x2CA71ULL ^ scene.scene, static_cast<std::int64_t>(drawn++), static_cast<std::int64_t>(rank) - 1, 0) / 3.4641016151377544 + 0.5;
            return low + (high - low) * unit;
        };
        const double radius = between(0.003, 0.005);
        const double reach = radius + 0.001;
        const double apart = scene.cavityRadiusMetres * (1.0 + std::abs(scene.cavityPulsation)) + 2.0 * scene.wallThicknessMetres + radius + 0.001;
        bool placed = false;
        for (int attempt = 0; attempt < 64 && !placed; ++attempt) {
            const double across = between(-(0.020 - reach), 0.020 - reach);
            const double depth = between(reach, 0.040 - reach);
            placed = std::hypot(across - scene.cavityLateralMetres, depth - scene.cavityDepthMetres) >= apart &&
                     std::ranges::all_of(scene.others, [&](const CarriedCavity& other) {
                         return std::hypot(across - other.lateralMetres, depth - other.depthMetres) >= other.radiusMetres + radius + 2.0 * scene.wallThicknessMetres + 0.001;
                     });
            if (placed) {
                scene.others.push_back({.radiusMetres = radius, .lateralMetres = across, .depthMetres = depth});
            }
        }
        if (!placed) {
            break;
        }
    }
    return scene;
}

/// A scene whose second cavity pulsates too, when it has one: by how much, 8 to 28 % and no more than 1 mm so that it
/// stays whole in the image, how fast, 0.8 to 1.8 times a second, and from where in its cycle are drawn
/// from the number of the scene. Where its cavities are is what it was.
[[nodiscard]] SimulatedUltrasoundConfig withSecondPulsating(SimulatedUltrasoundConfig scene) {
    if (!scene.others.empty()) {
        const auto between = [&](std::int64_t which, double low, double high) {
            return low + (high - low) * (strength(0x2B3A7ULL ^ scene.scene, which, 0, 0) / 3.4641016151377544 + 0.5);
        };
        CarriedCavity& second = scene.others.front();
        second.pulsation = between(0, 0.08, std::min(0.28, 0.001 / second.radiusMetres));
        second.cyclesPerSecond = between(1, 0.8, 1.8);
        second.cyclePhase = between(2, 0.0, 1.0);
    }
    return scene;
}

/// "second", "third", "fourth": the place of `others[index]` among the cavities of a scene.
[[nodiscard]] constexpr std::string_view rankOf(std::size_t index) noexcept {
    constexpr std::array<std::string_view, mostCavities - 1> ranks{"second", "third", "fourth"};
    return index < ranks.size() ? ranks[index] : std::string_view{"further"};
}

/// Whether the cavity, at its largest and with its wall, is whole in the field of view of a probe
/// that stays over the origin of the tissue.
[[nodiscard]] bool keepsItsCavityWhole(const SimulatedUltrasoundConfig& config) noexcept {
    const double reach = config.cavityRadiusMetres * (1.0 + std::abs(config.cavityPulsation)) + config.wallThicknessMetres;
    return std::abs(config.cavityLateralMetres) + reach <= config.widthMetres / 2.0 && config.cavityDepthMetres - reach >= 0.0 &&
           config.cavityDepthMetres + reach <= config.depthMetres;
}

/// What a scene is, in words: the figures a run prints of the stream it was given.
[[nodiscard]] std::string describeScene(const SimulatedUltrasoundConfig& config) {
    std::string others;
    for (std::size_t i = 0; i < config.others.size(); ++i) {
        const CarriedCavity& other = config.others[i];
        others += std::format("; a {} cavity of {:.1f} mm of radius, {:+.1f} mm across and {:.1f} mm deep at rest, {}", rankOf(i), other.radiusMetres * 1e3, other.lateralMetres * 1e3,
                              other.depthMetres * 1e3,
                              other.pulsation == 0.0 ? std::string{"which does not pulsate and is carried by the tissue"}
                                                     : std::format("whose radius changes by {:.0f} % {:.2f} times a second, from {:.2f} of a cycle: the tissue carries each of the two as the other changes",
                                                                   other.pulsation * 100.0, other.cyclesPerSecond, other.cyclePhase - std::floor(other.cyclePhase)));
    }
    return std::format("{}a cavity of {:.1f} mm of radius, {:+.1f} mm across and {:.1f} mm deep, whose radius changes by {:.0f} % {:.2f} times a second, "
                       "from {:.2f} of a cycle{}; a probe of {:.2f} MHz with a beam of {:.2f} mm; tissue that takes {:.2f} dB per cm and per MHz",
                       config.scene != 0 ? std::format("{}: ", config.scene) : std::string{}, config.cavityRadiusMetres * 1e3,
                       config.cavityLateralMetres * 1e3, config.cavityDepthMetres * 1e3, config.cavityPulsation * 100.0, config.cyclesPerSecond,
                       config.cyclePhase - std::floor(config.cyclePhase),
                       others,
                       config.centreFrequencyHertz / 1e6, config.beamWidthMetres * 1e3, config.attenuation);
}

/// A B-mode view of a pulsating cavity, computed from scatterers and a pulse.
class SimulatedUltrasoundSource final : public Source {
public:
    /// The most samples the simulation takes in depth for one row of the image.
    static constexpr std::uint32_t maxSamplesPerRow = 64;
    /// The farthest a probe is taken out of the plane of the cavities.
    static constexpr double farthestOutOfPlane = 0.1;
    /// The thinnest slice: from the farthest place, the number of a slice stays one an integer holds.
    static constexpr double thinnestSlice = 1e-6;

    /// `motion` says where the probe is at each frame; without one the probe stays over the cavity.
    [[nodiscard]] static Result<std::unique_ptr<SimulatedUltrasoundSource>> create(const SimulatedUltrasoundConfig& config,
                                                                                   std::shared_ptr<const ProbeMotion> motion = nullptr) {
        if (auto checked = check(config); !checked) {
            return std::unexpected(checked.error());
        }
        std::unique_ptr<SimulatedUltrasoundSource> source{new SimulatedUltrasoundSource{config, std::move(motion)}};
        // What the stream says of itself: the scene it is of, and that it has other cavities when it has some.
        const auto pulsating = std::ranges::count_if(config.others, [](const CarriedCavity& other) { return other.pulsation != 0.0; });
        source->description_ = {.name = std::format("simulated ultrasound, linear pulse-echo model of a pulsating cavity{}{}",
                                                    config.scene != 0 ? std::format(", scene {}", config.scene) : std::string{},
                                                    config.others.empty()       ? std::string{}
                                                    : config.others.size() == 1 ? std::string{pulsating != 0 ? ", with a second cavity that pulsates too" : ", with a second cavity that does not pulsate"}
                                                    : pulsating == 0            ? std::format(", with {} other cavities that do not pulsate", config.others.size())
                                                                                : std::format(", with {} other cavities, {} of which {} too", config.others.size(), pulsating, pulsating == 1 ? "pulsates" : "pulsate")),
                                .geometry = config.geometry,
                                .modality = Modality::Ultrasound,
                                .provenance = Provenance::Simulated,
                                .origin = Provenance::Simulated,
                                .framesPerSecond = config.framesPerSecond,
                                .metresPerColumn = config.widthMetres / static_cast<double>(config.geometry.width)};
        return source;
    }

    [[nodiscard]] const StreamDescription& description() const noexcept override { return description_; }
    [[nodiscard]] const SimulatedUltrasoundConfig& config() const noexcept { return config_; }

    /// The pose of the probe at a frame: what its motion says, or over the cavity.
    [[nodiscard]] ProbePose poseAt(std::uint64_t index) const {
        return motion_ != nullptr ? motion_->poseAt(index, static_cast<double>(index) / config_.framesPerSecond) : ProbePose{};
    }

    [[nodiscard]] Result<Frame> next() override {
        if (config_.frameCount != 0 && index_ >= config_.frameCount) {
            return fail(ErrorCode::EndOfStream, "the simulated stream has ended");
        }
        auto frame = render(config_, index_, poseAt(index_));
        if (frame) {
            ++index_;
        }
        return frame;
    }

    /// How many samples the simulation takes in depth for one row of the image: enough for four
    /// samples in each period of the echo of the carrier.
    [[nodiscard]] static std::uint32_t samplesPerRow(const SimulatedUltrasoundConfig& config) noexcept {
        const double period = config.speedOfSoundMetresPerSecond / config.centreFrequencyHertz / 2.0; // in depth, there and back
        const double row = config.depthMetres / config.geometry.height;
        return static_cast<std::uint32_t>(std::clamp(std::ceil(4.0 * row / period), 1.0, 1e9));
    }

    /// The envelope of the echo before the display compresses it, one value per pixel, row by
    /// row, in units of the standard deviation of one quadrature of the echo of tissue at the
    /// surface. In those units the envelope of uniform tissue has a mean of sqrt(pi / 2).
    [[nodiscard]] static Result<std::vector<float>> renderEnvelope(const SimulatedUltrasoundConfig& config, std::uint64_t index,
                                                                   ProbePose pose) {
        if (auto checked = check(config); !checked) {
            return std::unexpected(checked.error());
        }
        if (!std::isfinite(pose.lateralMetres) || !std::isfinite(pose.outOfPlaneMetres) || std::abs(pose.outOfPlaneMetres) > farthestOutOfPlane) {
            return fail(ErrorCode::InvalidArgument, "the probe is not at a place that can be seen from");
        }
        if (pose.outOfPlaneMetres != 0.0 && !config.others.empty()) {
            return fail(ErrorCode::InvalidArgument, "out of the plane of its cavities, a scene has one: how several change together there is not modelled");
        }
        const std::size_t width = config.geometry.width;
        const std::size_t height = config.geometry.height;
        const std::size_t perRow = samplesPerRow(config);
        const double dx = config.widthMetres / static_cast<double>(width);
        const double dz = config.depthMetres / static_cast<double>(height) / static_cast<double>(perRow);
        const double time = static_cast<double>(index) / config.framesPerSecond;

        // The pulse: a Gaussian beam across; in depth a carrier under a Gaussian envelope, taken in
        // phase and in quadrature so that the envelope of the echo can be found.
        const double wavelength = config.speedOfSoundMetresPerSecond / config.centreFrequencyHertz;
        const double beamDeviation = deviationOf(config.beamWidthMetres) / dx;                       // in columns
        const double pulseDeviation = deviationOf(config.pulseCycles * wavelength / 2.0) / dz;       // in samples
        const double radiansPerSample = 2.0 * std::numbers::pi * dz / (wavelength / 2.0);
        const auto half = [](double deviation) { return static_cast<std::ptrdiff_t>(std::ceil(3.0 * deviation)); };
        const std::ptrdiff_t beamHalf = half(beamDeviation);
        const std::ptrdiff_t pulseHalf = half(pulseDeviation);
        std::vector<double> beam(static_cast<std::size_t>(2 * beamHalf + 1));
        std::vector<double> inPhase(static_cast<std::size_t>(2 * pulseHalf + 1));
        std::vector<double> quadrature(inPhase.size());
        for (std::ptrdiff_t i = -beamHalf; i <= beamHalf; ++i) {
            beam[static_cast<std::size_t>(i + beamHalf)] = std::exp(-0.5 * static_cast<double>(i * i) / (beamDeviation * beamDeviation));
        }
        for (std::ptrdiff_t k = -pulseHalf; k <= pulseHalf; ++k) {
            const double envelope = std::exp(-0.5 * static_cast<double>(k * k) / (pulseDeviation * pulseDeviation));
            inPhase[static_cast<std::size_t>(k + pulseHalf)] = envelope * std::cos(radiansPerSample * static_cast<double>(k));
            quadrature[static_cast<std::size_t>(k + pulseHalf)] = envelope * std::sin(radiansPerSample * static_cast<double>(k));
        }
        // A scatterer lies between samples and meets the pulse joined by straight lines between
        // its samples. The energy of such a pulse is the integral of its square, which for each
        // interval is (a^2 + ab + b^2) / 3: with one scatterer of unit variance per cell of the
        // grid, it is the variance of the echo.
        const auto energyOf = [](std::span<const double> taps) {
            double energy = (taps.front() * taps.front() + taps.back() * taps.back()) / 3.0; // the two ends, which join 0
            for (std::size_t i = 0; i + 1 < taps.size(); ++i) {
                energy += (taps[i] * taps[i] + taps[i] * taps[i + 1] + taps[i + 1] * taps[i + 1]) / 3.0;
            }
            return energy;
        };
        // The standard deviation of one quadrature of the echo of tissue, before any loss.
        const double tissueDeviation = std::sqrt(energyOf(beam) * (energyOf(inPhase) + energyOf(quadrature)) / 2.0);

        // The scatterers the pulse reaches: the image and a margin of the size of the pulse. Each
        // scatterer is a point somewhere between four samples of the field, and is shared between
        // them according to how near each is.
        // One more column and one more sample on each side, so that a scatterer just outside
        // what the pulse reaches still gives its share to the samples inside.
        const std::size_t marginX = static_cast<std::size_t>(beamHalf) + 1;
        const std::size_t marginZ = static_cast<std::size_t>(pulseHalf) + 1;
        const std::size_t columns = width + 2 * marginX;
        const std::size_t samples = height * perRow + 2 * marginZ;
        std::vector<double> field(columns * samples);
        // The place of the first column and of the first sample of the field, in the frame of the tissue.
        const double firstX = pose.lateralMetres - (static_cast<double>(marginX) + (static_cast<double>(width) - 1.0) / 2.0) * dx;
        const double firstZ = (0.5 - static_cast<double>(marginZ)) * dz;
        const auto place = [&](double x, double z, double value) {
            const double gx = (x - firstX) / dx;
            const double gz = (z - firstZ) / dz;
            const double floorX = std::floor(gx);
            const double floorZ = std::floor(gz);
            if (floorX < 0.0 || floorZ < 0.0 || floorX + 1.0 >= static_cast<double>(columns) || floorZ + 1.0 >= static_cast<double>(samples)) {
                return; // out of what the pulse reaches
            }
            const auto c = static_cast<std::size_t>(floorX);
            const auto k = static_cast<std::size_t>(floorZ);
            const double fx = gx - floorX;
            const double fz = gz - floorZ;
            field[c * samples + k] += value * (1.0 - fx) * (1.0 - fz);
            field[c * samples + k + 1] += value * (1.0 - fx) * fz;
            field[(c + 1) * samples + k] += value * fx * (1.0 - fz);
            field[(c + 1) * samples + k + 1] += value * fx * fz;
        };
        const Tissue tissue{config, time, index, dx, dz, pose.outOfPlaneMetres};
        tissue.scatterers(firstX, firstX + static_cast<double>(columns) * dx, firstZ, firstZ + static_cast<double>(samples) * dz, place);

        // Across: every column of the image receives the scatterers its beam covers.
        std::vector<double> beamed(width * samples);
        for (std::size_t c = 0; c < width; ++c) {
            for (std::size_t i = 0; i < beam.size(); ++i) {
                const double weight = beam[i];
                const double* from = &field[(c + i + 1) * samples];
                double* to = &beamed[c * samples];
                for (std::size_t k = 0; k < samples; ++k) {
                    to[k] += weight * from[k];
                }
            }
        }

        // In depth: the two quadratures of the echo, the loss on the way there and back, the
        // receiver's noise and its depth gain; then the envelope, averaged over the samples of a row.
        const double decibelsPerMetre = config.attenuation * 100.0 * config.centreFrequencyHertz / 1e6;
        const double noiseDeviation = std::pow(10.0, config.noiseDecibels / 20.0);
        std::vector<float> envelope(width * height);
        for (std::size_t c = 0; c < width; ++c) {
            const double* column = &beamed[c * samples];
            for (std::size_t r = 0; r < height; ++r) {
                double sum = 0.0;
                for (std::size_t s = 0; s < perRow; ++s) {
                    const std::size_t k = r * perRow + s; // its centre is at sample k + marginZ of the column
                    double i = 0.0;
                    double q = 0.0;
                    for (std::size_t tap = 0; tap < inPhase.size(); ++tap) {
                        const double value = column[k + tap + 1];
                        i += inPhase[tap] * value;
                        q += quadrature[tap] * value;
                    }
                    const double depth = (static_cast<double>(k) + 0.5) * dz;
                    const double loss = std::pow(10.0, -decibelsPerMetre * 2.0 * depth / 20.0);
                    const double gain = std::pow(10.0, config.depthGain * decibelsPerMetre * 2.0 * depth / 20.0);
                    const auto sample = static_cast<std::int64_t>(c * height * perRow + k);
                    i = (i / tissueDeviation * loss + noiseDeviation * strength(config.seed ^ 0x5EEDULL, sample, 1, index)) * gain;
                    q = (q / tissueDeviation * loss + noiseDeviation * strength(config.seed ^ 0x5EEDULL, sample, 2, index)) * gain;
                    sum += std::sqrt(i * i + q * q);
                }
                envelope[r * width + c] = static_cast<float>(sum / static_cast<double>(perRow));
            }
        }
        return envelope;
    }

    /// Frame `index` of the stream described by `config`, seen from `pose`: the envelope shown over
    /// the dynamic range of the display, whose white is 12 decibels above the mean of tissue.
    [[nodiscard]] static Result<Frame> render(const SimulatedUltrasoundConfig& config, std::uint64_t index, ProbePose pose = {}) {
        const auto envelope = renderEnvelope(config, index, pose);
        if (!envelope) {
            return std::unexpected(envelope.error());
        }
        const auto nanoseconds = static_cast<std::int64_t>(std::llround(static_cast<double>(index) / config.framesPerSecond * 1e9));
        auto frame = Frame::create(config.geometry, index, Timestamp{nanoseconds});
        if (!frame) {
            return frame;
        }
        const double white = std::sqrt(std::numbers::pi / 2.0) * std::pow(10.0, 12.0 / 20.0);
        const auto pixels = frame->pixels();
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            const double relative = static_cast<double>((*envelope)[i]) / white;
            const double decibels = relative > 0.0 ? 20.0 * std::log10(relative) : -std::numeric_limits<double>::infinity();
            pixels[i] = static_cast<float>(std::clamp((decibels + config.dynamicRangeDecibels) / config.dynamicRangeDecibels, 0.0, 1.0));
        }
        return frame;
    }

private:
    /// The tissue at one instant: where each of its points came from, and what it returns.
    class Tissue {
    public:
        Tissue(const SimulatedUltrasoundConfig& config, double time, std::uint64_t frame, double dx, double dz, double outOfPlane)
            : seed_{config.seed}, frame_{frame}, dx_{dx}, dz_{dz}, centreAcross_{config.cavityLateralMetres},
              centreDepth_{config.cavityDepthMetres}, rest_{sectionOf(config.cavityRadiusMetres, outOfPlane)}, radius_{sectionOf(cavityRadiusAt(config, time), outOfPlane)},
              wall_{config.wallThicknessMetres}, walled_{sectionOf(config.cavityRadiusMetres + config.wallThicknessMetres, outOfPlane)}, wallGain_{std::pow(10.0, config.wallDecibels / 20.0)},
              cavityGain_{std::pow(10.0, config.cavityDecibels / 20.0)}, others_{config.others}, motion_{config, time, outOfPlane} {
            const double slices = outOfPlane / config.sliceMetres;
            slice_ = static_cast<std::int64_t>(std::floor(slices));
            const double turned = (slices - std::floor(slices)) * std::numbers::pi / 2.0;
            ofThis_ = std::cos(turned);
            ofNext_ = outOfPlane == 0.0 ? 0.0 : std::sin(turned);
        }

        /// Gives `place(x, z, strength)` every scatterer that is now inside the rectangle, in the
        /// frame of the tissue: `x` across from its origin and `z` under its surface.
        ///
        /// Tissue at rest has one scatterer in each cell of a grid, at a place of its own inside
        /// the cell. It fills the plane: there is tissue above the first row of the image too, as
        /// if the probe stood on a layer of it, so that tissue drawn towards the cavity leaves no
        /// gap under the probe. Tissue keeps its area when the cavity changes: a point that is at a distance
        /// rho of the centre at rest is at the distance r such that the ring between the cavity
        /// and the point has the same area, r^2 - radius^2 = rho^2 - rest^2. What fills the cavity
        /// moves too fast to be followed: it has other scatterers at each frame.
        template <typename Place>
        void scatterers(double x0, double x1, double z0, double z1, Place&& place) const {
            // Tissue: the cells at rest that can have moved into the rectangle.
            const double reach = motion_.reach();
            const auto firstColumn = static_cast<std::int64_t>(std::floor((x0 - reach) / dx_));
            const auto lastColumn = static_cast<std::int64_t>(std::floor((x1 + reach) / dx_));
            const auto firstSample = static_cast<std::int64_t>(std::floor((z0 - reach) / dz_));
            const auto lastSample = static_cast<std::int64_t>(std::floor((z1 + reach) / dz_));
            for (std::int64_t i = firstColumn; i <= lastColumn; ++i) {
                for (std::int64_t j = firstSample; j <= lastSample; ++j) {
                    const double restX = (static_cast<double>(i) + within(seed_, i, j, 1)) * dx_;
                    const double restZ = (static_cast<double>(j) + within(seed_, i, j, 2)) * dz_;
                    const double fromCentreX = restX - centreAcross_;
                    const double fromCentreZ = restZ - centreDepth_;
                    const double atRest = std::hypot(fromCentreX, fromCentreZ);
                    if (atRest < rest_) {
                        continue; // inside the cavity at rest: not tissue
                    }
                    // Another cavity is a hole of the tissue at rest, with its wall: the tissue carries both.
                    bool inAnother = false;
                    bool inAWall = atRest < walled_;
                    for (const CarriedCavity& other : others_) {
                        const double fromOther = std::hypot(restX - other.lateralMetres, restZ - other.depthMetres);
                        inAnother = inAnother || fromOther < other.radiusMetres;
                        inAWall = inAWall || fromOther < other.radiusMetres + wall_;
                    }
                    if (inAnother) {
                        continue;
                    }
                    const double gain = inAWall ? wallGain_ : 1.0;
                    const auto [across, depth] = motion_.forward(restX, restZ);
                    place(across, depth, gain * echoOf(i, j));
                }
            }
            // What fills the cavity, in the cells of the same grid that are inside it now.
            const auto [atAcross, atDepth] = motion_.forward(centreAcross_, centreDepth_, 0);
            const double around = motion_.byOneCavity() ? radius_ : radius_ + motion_.reach();
            const auto cavityFirstColumn = static_cast<std::int64_t>(std::floor(std::max(x0, atAcross - around) / dx_));
            const auto cavityLastColumn = static_cast<std::int64_t>(std::floor(std::min(x1, atAcross + around) / dx_));
            const auto cavityFirstSample = static_cast<std::int64_t>(std::floor(std::max(z0, atDepth - around) / dz_));
            const auto cavityLastSample = static_cast<std::int64_t>(std::floor(std::min(z1, atDepth + around) / dz_));
            for (std::int64_t i = cavityFirstColumn; i <= cavityLastColumn; ++i) {
                for (std::int64_t j = cavityFirstSample; j <= cavityLastSample; ++j) {
                    const double x = (static_cast<double>(i) + within(seed_ ^ 0xB100DULL, i, j, 2 * frame_ + 1)) * dx_;
                    const double z = (static_cast<double>(j) + within(seed_ ^ 0xB100DULL, i, j, 2 * frame_ + 2)) * dz_;
                    if (motion_.byOneCavity() ? std::hypot(x - centreAcross_, z - centreDepth_) < radius_ : motion_.isInside(0, centreAcross_, centreDepth_, rest_, x, z)) {
                        place(x, z, cavityGain_ * strength(seed_ ^ 0xB100DULL, i, j, 2 * frame_ + 3));
                    }
                }
            }
            for (std::size_t rank = 0; rank < others_.size(); ++rank) {
                fill(rank + 1, others_[rank], seed_ ^ 0x2B100DULL ^ (static_cast<std::uint64_t>(rank) << 32), x0, x1, z0, z1, place);
            }
        }

    private:
        /// What the scatterer of a cell returns, seen from this plane. Every slice has scatterers of its own; between two, what
        /// is seen turns from those of one to those of the other, so that its variance is the same everywhere.
        [[nodiscard]] double echoOf(std::int64_t i, std::int64_t j) const noexcept {
            const auto of = [&](std::int64_t slice) { return strength(slice == 0 ? seed_ : seed_ ^ scramble(0x511CEULL ^ static_cast<std::uint64_t>(slice)), i, j, 0); };
            return ofNext_ == 0.0 ? of(slice_) : ofThis_ * of(slice_) + ofNext_ * of(slice_ + 1);
        }

        /// A place inside a cell, from 0 to 1 along one axis, that depends only on its arguments.
        [[nodiscard]] static double within(std::uint64_t seed, std::int64_t a, std::int64_t b, std::uint64_t c) noexcept {
            return strength(seed ^ 0x9A7EULL, a, b, c) / 3.4641016151377544 + 0.5;
        }

        /// What fills the cavity numbered `number`, beside the first, which is 0: other scatterers at each frame, as in the
        /// first, in the cells of the grid that are inside it now.
        template <typename Place>
        void fill(std::size_t number, const CarriedCavity& cavity, std::uint64_t seed, double x0, double x1, double z0, double z1, Place&& place) const {
            const double around = motion_.reach() + cavity.radiusMetres;
            const auto [nowAcross, nowDepth] = motion_.forward(cavity.lateralMetres, cavity.depthMetres, number);
            const auto firstColumn = static_cast<std::int64_t>(std::floor(std::max(x0, nowAcross - around) / dx_));
            const auto lastColumn = static_cast<std::int64_t>(std::floor(std::min(x1, nowAcross + around) / dx_));
            const auto firstSample = static_cast<std::int64_t>(std::floor(std::max(z0, nowDepth - around) / dz_));
            const auto lastSample = static_cast<std::int64_t>(std::floor(std::min(z1, nowDepth + around) / dz_));
            for (std::int64_t i = firstColumn; i <= lastColumn; ++i) {
                for (std::int64_t j = firstSample; j <= lastSample; ++j) {
                    const double x = (static_cast<double>(i) + within(seed, i, j, 2 * frame_ + 1)) * dx_;
                    const double z = (static_cast<double>(j) + within(seed, i, j, 2 * frame_ + 2)) * dz_;
                    if (motion_.isInside(number, cavity.lateralMetres, cavity.depthMetres, cavity.radiusMetres, x, z)) {
                        place(x, z, cavityGain_ * strength(seed, i, j, 2 * frame_ + 3));
                    }
                }
            }
        }

        std::uint64_t seed_;
        std::uint64_t frame_;
        double dx_;
        double dz_;
        double centreAcross_;
        double centreDepth_;
        double rest_;
        double radius_;
        double wall_;
        double walled_; ///< The radius of the first cavity with its wall, at rest, as the plane cuts it.
        double wallGain_;
        double cavityGain_;
        const std::vector<CarriedCavity>& others_; ///< Of the configuration, which outlives the frame that is rendered.
        TissueMotion motion_;
        std::int64_t slice_{0};
        double ofThis_{1.0};
        double ofNext_{0.0};
    };

    SimulatedUltrasoundSource(const SimulatedUltrasoundConfig& config, std::shared_ptr<const ProbeMotion> motion)
        : config_{config}, motion_{std::move(motion)} {}

    /// What a configuration must be for the model to mean something.
    [[nodiscard]] static Result<void> check(const SimulatedUltrasoundConfig& config) {
        const auto positive = [](double value) { return std::isfinite(value) && value > 0.0; };
        if (!config.geometry.valid()) {
            return fail(ErrorCode::InvalidArgument, "the geometry of the simulated source is out of range");
        }
        if (!positive(config.widthMetres) || !positive(config.depthMetres) || !positive(config.framesPerSecond)) {
            return fail(ErrorCode::InvalidArgument, "the field of view and the frame rate of the simulated source must be positive");
        }
        if (!positive(config.centreFrequencyHertz) || !positive(config.speedOfSoundMetresPerSecond) || !positive(config.pulseCycles) ||
            !positive(config.beamWidthMetres) || !positive(config.sliceMetres) || config.sliceMetres < thinnestSlice) {
            return fail(ErrorCode::InvalidArgument, "the frequency, the speed of sound, the pulse, the beam and the slice of the probe must be positive, and the slice 1 micrometre at least");
        }
        if (!std::isfinite(config.attenuation) || config.attenuation < 0.0 || !std::isfinite(config.depthGain) || config.depthGain < 0.0 ||
            config.depthGain > 1.0 || !std::isfinite(config.noiseDecibels) || !positive(config.dynamicRangeDecibels)) {
            return fail(ErrorCode::InvalidArgument, "the attenuation, the depth gain, the noise or the dynamic range is not usable");
        }
        if (!positive(config.cavityRadiusMetres) || !std::isfinite(config.cavityDepthMetres) || !std::isfinite(config.cavityLateralMetres) ||
            !std::isfinite(config.cyclePhase) || !std::isfinite(config.cavityPulsation) ||
            std::abs(config.cavityPulsation) >= 1.0 || !std::isfinite(config.cyclesPerSecond) || !std::isfinite(config.wallThicknessMetres) ||
            config.wallThicknessMetres < 0.0 || !std::isfinite(config.wallDecibels) || !std::isfinite(config.cavityDecibels)) {
            return fail(ErrorCode::InvalidArgument, "the cavity of the simulated tissue is not usable");
        }
        if (config.others.size() >= mostCavities) {
            return fail(ErrorCode::InvalidArgument, std::format("a scene has {} cavities at most, not {}", mostCavities, config.others.size() + 1));
        }
        for (std::size_t i = 0; i < config.others.size(); ++i) {
            const CarriedCavity& other = config.others[i];
            if (!positive(other.radiusMetres) || !std::isfinite(other.lateralMetres) || !std::isfinite(other.depthMetres) || !std::isfinite(other.pulsation) ||
                std::abs(other.pulsation) >= 1.0 || !std::isfinite(other.cyclesPerSecond) || !std::isfinite(other.cyclePhase)) {
                return fail(ErrorCode::InvalidArgument, std::format("the {} cavity of the simulated tissue is not usable", rankOf(i)));
            }
            // At rest, each with its wall: a hole of the tissue cannot be in another, nor in its wall. Tissue that is carried
            // keeps apart what is apart at rest.
            const auto clearOf = [&](double across, double depth, double radius, std::string_view which) -> Result<void> {
                const double apart = std::hypot(other.lateralMetres - across, other.depthMetres - depth);
                const double needed = radius + other.radiusMetres + 2.0 * config.wallThicknessMetres;
                if (apart < needed) {
                    return fail(ErrorCode::InvalidArgument, std::format("the {} cavity is {:.1f} mm from the {}, and the two with their walls need {:.1f} mm: they would be in each other", rankOf(i),
                                                                        apart * 1e3, which, needed * 1e3));
                }
                return {};
            };
            if (auto apart = clearOf(config.cavityLateralMetres, config.cavityDepthMetres, config.cavityRadiusMetres, "first"); !apart) {
                return apart;
            }
            for (std::size_t before = 0; before < i; ++before) {
                const CarriedCavity& one = config.others[before];
                if (auto apart = clearOf(one.lateralMetres, one.depthMetres, one.radiusMetres, rankOf(before)); !apart) {
                    return apart;
                }
            }
        }
        if (samplesPerRow(config) > maxSamplesPerRow) {
            return fail(ErrorCode::InvalidArgument,
                        std::format("a carrier of {} MHz needs {} samples in depth per row of this image, and at most {} are taken: "
                                    "lower the frequency, or take more rows or less depth",
                                    config.centreFrequencyHertz / 1e6, samplesPerRow(config), maxSamplesPerRow));
        }
        const double beamColumns = config.beamWidthMetres / (config.widthMetres / config.geometry.width);
        if (beamColumns > 256.0) {
            return fail(ErrorCode::InvalidArgument, "the beam covers more than 256 columns of this image");
        }
        return {};
    }

    SimulatedUltrasoundConfig config_;
    std::shared_ptr<const ProbeMotion> motion_;
    StreamDescription description_;
    std::uint64_t index_{0};
};

} // namespace worldbolt
