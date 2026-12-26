// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.robot
// Role: the simulated robot of the workshop (ADR-007): an arm that holds the probe of the
//       simulated source over tissue that moves under it, and is guided by what the images show.
//       It closes a loop: where the arm is decides what the source renders, and what a frame
//       shows decides where the arm goes.
//
//         ProbeHolder   the arm, simulated by MuJoCo: commands in, the place of the probe out
//         HeldProbe     what the source asks for the pose of the probe, and what the session asks
//                       for the action the arm made
//         GuidanceSink  looks for the cavity in a frame and tells the arm where to go
//
//       The functions that call MuJoCo are in RobotMujoco.cpp when the build has MuJoCo, in
//       RobotAbsent.cpp otherwise. Nothing here moves anything real.

export module worldbolt.robot;

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.models;
import worldbolt.sinks;

export namespace worldbolt {

/// The actions of a probe whose motion is known in advance: how far it moved between two frames.
class ScriptedActions final : public ActionSource {
public:
    ScriptedActions(std::shared_ptr<const ProbeMotion> motion, double framesPerSecond)
        : motion_{std::move(motion)}, framesPerSecond_{framesPerSecond} {}

    [[nodiscard]] Action actionBefore(std::uint64_t frame) override {
        if (frame == 0 || motion_ == nullptr || !(framesPerSecond_ > 0.0)) {
            return {};
        }
        const auto at = [this](std::uint64_t f) { return motion_->poseAt(f, static_cast<double>(f) / framesPerSecond_).lateralMetres; };
        return {.probeLateralMetres = at(frame) - at(frame - 1)};
    }

private:
    std::shared_ptr<const ProbeMotion> motion_;
    double framesPerSecond_;
};

/// Where the cavity is in a frame, in columns from the centre of the image, to the right when
/// positive: the centre of what is darker than `threshold`, each pixel counting for how much
/// darker it is. Nothing when the frame holds too little that is dark to say: less than
/// `leastDarkness`, as a fraction of a frame that would be black.
[[nodiscard]] std::optional<double> cavityOffsetColumns(const Frame& frame, float threshold = 0.35F, double leastDarkness = 0.002) {
    const std::uint32_t width = frame.geometry().width;
    const std::uint32_t height = frame.geometry().height;
    double weight = 0.0;
    double moment = 0.0;
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const double darkness = std::max(0.0, static_cast<double>(threshold - frame.at(x, y)));
            weight += darkness;
            moment += darkness * static_cast<double>(x);
        }
    }
    if (!(weight > leastDarkness * static_cast<double>(threshold) * static_cast<double>(width) * static_cast<double>(height))) {
        return std::nullopt;
    }
    return moment / weight - (static_cast<double>(width) - 1.0) / 2.0;
}

/// How a drift goes from one side to the other and back.
enum class DriftPace : std::uint8_t {
    Regular, ///< As a sine: always the same, and as long on one side as on the other.
    Resting, ///< It rests on one side, as breathing does once the air is out, and goes to the other and back in less time.
    Uneven,  ///< The same, and no two cycles are alike: each lasts, and goes as far, up to `TissueDrift::unevenness` more or less.
};

/// The names of the paces, as they are asked for.
[[nodiscard]] constexpr std::string_view nameOf(DriftPace pace) noexcept {
    return pace == DriftPace::Regular ? "regular" : pace == DriftPace::Resting ? "resting" : "uneven";
}

/// How the tissue moves under the arm, across: back and forth, as with breathing. The arm does
/// not know it; it is what the guidance has to follow.
struct TissueDrift {
    double amplitudeMetres{0.004};
    double periodSeconds{4.0};
    DriftPace pace{DriftPace::Regular};
    std::uint64_t seed{0}; ///< Which cycles an uneven drift has. The same for a seed on every machine.

    /// How much longer or shorter than `periodSeconds` a cycle of an uneven drift is at most, and farther or nearer than
    /// `amplitudeMetres` it goes, as a part of them.
    static constexpr double unevenness = 0.3;

    /// The shortest period a drift is given, a cycle of an uneven one lasting as much less as `unevenness` says: the cycles
    /// of an uneven one are gone through one by one, and one that is no part of the time it is added to would never end them.
    static constexpr double shortestPeriodSeconds = 0.1;

    /// Where the tissue is, from where it is at 0 seconds. It stays there with a period shorter than that. The cycles of an
    /// uneven drift are gone through from the first: whoever asks at each frame of a session asks a `DriftFollowed`.
    [[nodiscard]] double at(double seconds) const noexcept {
        if (!(periodSeconds >= shortestPeriodSeconds) || !std::isfinite(seconds)) {
            return 0.0;
        }
        if (pace == DriftPace::Regular) {
            return amplitudeMetres * std::sin(2.0 * std::numbers::pi * seconds / periodSeconds);
        }
        if (pace == DriftPace::Resting) {
            return amplitudeMetres * resting(seconds / periodSeconds);
        }
        double start = 0.0;
        std::uint64_t cycle = 0;
        for (double end = lasting(0); seconds >= end; end = start + lasting(cycle)) {
            start = end;
            ++cycle;
        }
        return within(cycle, std::max(seconds, 0.0) - start);
    }

    /// How long a cycle of an uneven drift lasts, the first being 0.
    [[nodiscard]] double lasting(std::uint64_t cycle) const noexcept { return periodSeconds * (1.0 + unevenness * drawn(2 * cycle)); }

    /// Where the tissue is `seconds` after a cycle of an uneven drift started. A cycle starts and ends in the middle, so that
    /// two that follow each other meet whatever their sizes.
    [[nodiscard]] double within(std::uint64_t cycle, double seconds) const noexcept {
        return amplitudeMetres * (1.0 + unevenness * drawn(2 * cycle + 1)) * resting(seconds / lasting(cycle));
    }

    bool operator==(const TissueDrift&) const = default;

private:
    /// A cycle that rests on one side: 1 less twice the sixth power of a cosine, the curve used for breathing in
    /// radiotherapy (Lujan et al., 1999), started where it is 0.
    [[nodiscard]] static double resting(double cycles) noexcept {
        const double start = std::acos(std::pow(0.5, 1.0 / 6.0));
        const double cosine = std::cos(std::numbers::pi * cycles + start);
        const double square = cosine * cosine;
        return 1.0 - 2.0 * square * square * square;
    }
    /// A number between -1 and 1 for a place in the draws of the seed (splitmix64).
    [[nodiscard]] double drawn(std::uint64_t place) const noexcept {
        std::uint64_t mixed = seed * 0x9E3779B97F4A7C15ULL + (place + 1) * 0xD1B54A32D192ED03ULL;
        mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ULL;
        mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBULL;
        mixed ^= mixed >> 31;
        return 2.0 * (static_cast<double>(mixed >> 11) * 0x1.0p-53) - 1.0;
    }
};

/// A drift that keeps when each of its uneven cycles started, so that asking late in a session costs no more than early. It
/// gives what the drift gives, to the last bit, in any order of the times.
class DriftFollowed {
public:
    explicit DriftFollowed(TissueDrift drift) : drift_{drift} {}

    [[nodiscard]] const TissueDrift& drift() const noexcept { return drift_; }

    [[nodiscard]] double at(double seconds) {
        if (drift_.pace != DriftPace::Uneven || !(drift_.periodSeconds >= TissueDrift::shortestPeriodSeconds) || !std::isfinite(seconds)) {
            return drift_.at(seconds);
        }
        while (seconds >= ends_.back()) {
            ends_.push_back(ends_.back() + drift_.lasting(ends_.size() - 1));
        }
        const double asked = std::max(seconds, 0.0);
        const auto after = std::ranges::upper_bound(ends_, asked); // the first that ends after it: there is one, and it is not the first of all
        return drift_.within(static_cast<std::uint64_t>(after - ends_.begin()) - 1, asked - *std::prev(after));
    }

private:
    TissueDrift drift_;
    std::vector<double> ends_{0.0}; ///< When each cycle ended, after the 0 the first starts at.
};

/// Reads a drift as it is asked for: MM:SECONDS, millimetres to each side and the length of a cycle, then `:resting` or
/// `:uneven` when it is not regular. Fails with InvalidArgument.
[[nodiscard]] Result<TissueDrift> driftNamed(std::string_view text) {
    const auto wrong = [&] {
        return fail(ErrorCode::InvalidArgument,
                    std::format("'{}' is not a drift such as 4:4 or 4:4:resting (millimetres to each side, seconds, 0.1 at least, then regular, resting or uneven)", text));
    };
    TissueDrift drift;
    const std::size_t first = text.find(':');
    if (first == std::string_view::npos || first == 0) {
        return wrong();
    }
    const std::size_t second = text.find(':', first + 1);
    const std::string_view seconds = text.substr(first + 1, second == std::string_view::npos ? std::string_view::npos : second - first - 1);
    // The whole of the text is a number, and one that a double holds.
    const auto reads = [](std::string_view number, double& into) {
        const auto [end, wrongly] = std::from_chars(number.data(), number.data() + number.size(), into);
        return wrongly == std::errc{} && end == number.data() + number.size();
    };
    double millimetres = 0.0;
    if (!reads(text.substr(0, first), millimetres) || !reads(seconds, drift.periodSeconds) || !(millimetres >= 0.0) || !(millimetres <= 1000.0) ||
        !(drift.periodSeconds >= TissueDrift::shortestPeriodSeconds) || !std::isfinite(drift.periodSeconds)) {
        return wrong();
    }
    drift.amplitudeMetres = millimetres / 1000.0;
    if (second != std::string_view::npos) {
        const std::string_view name = text.substr(second + 1);
        const auto paces = {DriftPace::Regular, DriftPace::Resting, DriftPace::Uneven};
        const auto found = std::ranges::find(paces, name, [](DriftPace pace) { return nameOf(pace); });
        if (found == paces.end()) {
            return wrong();
        }
        drift.pace = *found;
    }
    return drift;
}

/// A drift in words, after "the tissue".
[[nodiscard]] std::string describe(const TissueDrift& drift) {
    // With the fewest decimals that give the number back, for two drifts are told apart by these words: "4.0", "2.54".
    const auto said = [](double number, double parts) {
        std::string digits;
        for (int decimals = 1; decimals <= 24; ++decimals) {
            digits = std::format("{:.{}f}", number * parts, decimals);
            double read = 0.0;
            if (std::from_chars(digits.data(), digits.data() + digits.size(), read).ec == std::errc{} && read / parts == number) {
                break;
            }
        }
        return digits;
    };
    return std::format("drifts {} mm to each side in {} s{}", said(drift.amplitudeMetres, 1000.0), said(drift.periodSeconds, 1.0),
                       drift.pace == DriftPace::Regular   ? ""
                       : drift.pace == DriftPace::Resting ? ", resting on one side"
                                                          : ", resting on one side, each cycle lasting and going as far as that by 30 % more or less at most");
}

/// The arm that holds the probe: two links that turn in the plane of the surface, each joint
/// driven by a position servo, simulated by MuJoCo. Its tip is commanded along the line the image
/// plane cuts in the surface; what it does across that line is measured, not controlled.
/// The arm seen from above: where its shoulder, its elbow and its wrist are, in metres. The first
/// of each pair is along the line of the tip, from its resting place; the second is across it,
/// negative behind the image plane, where the base of the arm stands.
struct ArmJoints {
    std::array<double, 2> shoulder{};
    std::array<double, 2> elbow{};
    std::array<double, 2> wrist{};
    /// How far above the face of the probe the links turn, in metres: the joints are all at that height.
    double linksAboveTip{0.0};
    /// Half of what the probe measures along the line and across it, as it is simulated.
    std::array<double, 2> probeHalf{};
    /// How far the probe has turned about the vertical from the way it faces at rest.
    double yawRadians{0.0};
};

class ProbeHolder {
public:
    /// How far to each side of its resting place the tip may be commanded.
    static constexpr double reachMetres = 0.05;

    /// The arm at rest, its tip over the origin of the tissue. Fails with Unsupported, and the
    /// reason, when this build has no MuJoCo.
    [[nodiscard]] static Result<std::shared_ptr<ProbeHolder>> create();

    ~ProbeHolder();
    ProbeHolder(const ProbeHolder&) = delete;
    ProbeHolder& operator=(const ProbeHolder&) = delete;

    /// "MuJoCo 4.2.0, two-link arm with position servos"
    [[nodiscard]] std::string description() const;

    /// Asks for the tip at `lateralMetres` along the line, from its resting place. Fails with
    /// InvalidArgument beyond what the arm is allowed to reach, and keeps its previous command.
    [[nodiscard]] Result<void> command(double lateralMetres);
    /// The last command accepted.
    [[nodiscard]] double commandedMetres() const noexcept;

    /// Lets time pass until `seconds` since the arm was created. Does nothing for a time already
    /// past. Fails with Io when the simulation reports that it has become unstable.
    [[nodiscard]] Result<void> advanceTo(double seconds);
    [[nodiscard]] double seconds() const noexcept;

    /// Where the tip is along the line, from its resting place.
    [[nodiscard]] double lateralMetres() const noexcept;
    /// How far the tip is from the line: out of the image plane.
    [[nodiscard]] double outOfPlaneMetres() const noexcept;
    /// How far the probe has turned about the vertical from the way it faces at rest.
    [[nodiscard]] double yawRadians() const noexcept;
    /// Where the joints of the arm are now, seen from above: what a view of the arm draws.
    [[nodiscard]] ArmJoints joints() const noexcept;

    /// The simulation. Defined with the functions that call MuJoCo.
    class Simulation;

private:
    explicit ProbeHolder(std::unique_ptr<Simulation> simulation);

    std::unique_ptr<Simulation> simulation_;
};

/// The probe as the arm holds it over tissue that drifts. The source asks it where the probe is
/// at each frame; the session asks it what the arm did since the frame before. Asking for a frame
/// lets the simulated time pass until that frame.
class HeldProbe final : public ProbeMotion, public ActionSource {
public:
    /// `outOfPlane` is how the tissue drifts across the plane of the image, which the arm cannot follow: by default it does not.
    HeldProbe(std::shared_ptr<ProbeHolder> holder, TissueDrift drift, double framesPerSecond, TissueDrift outOfPlane = {.amplitudeMetres = 0.0})
        : holder_{std::move(holder)}, drift_{drift}, outOfPlane_{outOfPlane}, framesPerSecond_{framesPerSecond} {}

    /// The pose of the probe in the frame of the tissue: where the arm holds it, less where the
    /// tissue has drifted to.
    [[nodiscard]] ProbePose poseAt(std::uint64_t frame, double seconds) const override {
        return {.lateralMetres = tipAt(frame) - tissueAt(seconds), .outOfPlaneMetres = tissueOutOfPlaneAt(seconds)};
    }

    /// How far the tissue has drifted out of the plane of the image. The arm's own few hundredths of a millimetre are not in it.
    [[nodiscard]] double tissueOutOfPlaneAt(double seconds) const {
        const std::lock_guard lock{mutex_};
        return outOfPlane_.drift().amplitudeMetres == 0.0 ? 0.0 : outOfPlane_.at(seconds);
    }

    /// Where the tissue has drifted to.
    [[nodiscard]] double tissueAt(double seconds) const {
        const std::lock_guard lock{mutex_};
        return drift_.at(seconds);
    }

    /// How far the arm moved the probe since the frame before, as its own joints tell it. The
    /// drift of the tissue is not in it: the arm does not know it.
    [[nodiscard]] Action actionBefore(std::uint64_t frame) override {
        return {.probeLateralMetres = frame == 0 ? 0.0 : tipAt(frame) - tipAt(frame - 1)};
    }

    /// Where the arm held the probe at a frame, along the line.
    [[nodiscard]] double tipAt(std::uint64_t frame) const {
        const std::lock_guard lock{mutex_};
        while (tips_.size() <= frame) {
            if (auto advanced = holder_->advanceTo(static_cast<double>(tips_.size()) / framesPerSecond_); !advanced && !failure_) {
                failure_ = advanced.error();
            }
            tips_.push_back(holder_->lateralMetres());
            farthestOutOfPlane_ = std::max(farthestOutOfPlane_, std::abs(holder_->outOfPlaneMetres()));
            farthestYaw_ = std::max(farthestYaw_, std::abs(holder_->yawRadians()));
        }
        return tips_[static_cast<std::size_t>(frame)];
    }

    /// What went wrong in the simulation, if anything did: from then on its figures mean nothing.
    [[nodiscard]] std::optional<Error> failure() const {
        const std::lock_guard lock{mutex_};
        return failure_;
    }

    [[nodiscard]] const TissueDrift& drift() const noexcept { return drift_.drift(); }
    [[nodiscard]] double framesPerSecond() const noexcept { return framesPerSecond_; }
    [[nodiscard]] ProbeHolder& holder() const noexcept { return *holder_; }
    /// The farthest the tip was from the image plane at a frame so far.
    [[nodiscard]] double farthestOutOfPlaneMetres() const {
        const std::lock_guard lock{mutex_};
        return farthestOutOfPlane_;
    }
    /// The most the probe had turned about the vertical at a frame so far.
    [[nodiscard]] double farthestYawRadians() const {
        const std::lock_guard lock{mutex_};
        return farthestYaw_;
    }

private:
    std::shared_ptr<ProbeHolder> holder_;
    mutable DriftFollowed drift_;
    mutable DriftFollowed outOfPlane_;
    double framesPerSecond_;
    mutable std::mutex mutex_;
    mutable std::vector<double> tips_;
    mutable double farthestOutOfPlane_{0.0};
    mutable double farthestYaw_{0.0};
    mutable std::optional<Error> failure_;
};

/// Which frame the guidance looks at.
enum class GuidanceFrame : std::uint8_t {
    Observed,  ///< The frame that was just acquired: guidance with no delay, which no real system has.
    Predicted, ///< The model's prediction of that frame, made before it was acquired: what a system
               ///< that needs one frame period to acquire and process has in hand.
};

/// How a guidance that looks further than the frame being acquired finds where the cavity will be.
enum class Anticipation : std::uint8_t {
    GoesOn, ///< In the frame the model predicts for a probe that goes on moving as it last did.
    Stays,  ///< In the frame the model predicts for a probe that stays: the arm is commanded from where it is.
    Tracks, ///< From where the cavity was seen in the frame of the arm over the last frames: a straight line in time.
    Learns, ///< From the same places: by how each step followed from those before it so far, learned as the frames come.
};

/// The names of the ways to anticipate, as they are asked for.
[[nodiscard]] constexpr std::string_view nameOf(Anticipation by) noexcept {
    return by == Anticipation::GoesOn ? "moving" : by == Anticipation::Stays ? "staying" : by == Anticipation::Tracks ? "tracking" : "learning";
}
[[nodiscard]] Result<Anticipation> anticipationNamed(std::string_view name) {
    for (const Anticipation by : {Anticipation::GoesOn, Anticipation::Stays, Anticipation::Tracks, Anticipation::Learns}) {
        if (name == nameOf(by)) {
            return by;
        }
    }
    return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a way to anticipate: moving, staying, tracking or learning", name));
}
/// The same, as a run says it.
[[nodiscard]] constexpr std::string_view describe(Anticipation by) noexcept {
    return by == Anticipation::GoesOn  ? "in the frame predicted for a probe that goes on moving"
           : by == Anticipation::Stays ? "in the frame predicted for a probe that stays"
           : by == Anticipation::Tracks ? "along a straight line through where it was over the last frames"
                                       : "by how it moved so far, learned as the frames come";
}
/// Whether it goes by where the cavity was seen, and asks the model for no other frame.
[[nodiscard]] constexpr bool followsPlaces(Anticipation by) noexcept { return by == Anticipation::Tracks || by == Anticipation::Learns; }

/// Foresees a number seen again and again, by how each of its steps followed from the `order` steps before it so far:
/// a weighted sum of them, whose weights are fitted by least squares on every step seen, held towards none.
class StepsFollowed {
public:
    static constexpr std::size_t order = 12;
    static constexpr std::size_t learnedFrom = 24; ///< Steps to fit on before anything is foreseen.

    /// The number at `frame`. After a frame that was missed, its steps start again; what was learned stays.
    void see(std::uint64_t frame, double value) {
        if (last_ && frame == last_->first + 1) {
            // After steps that were foreseen, what is between the last of them and this number is not a step it made.
            const double step = foreseenLast_ ? next().value_or(0.0) : value - last_->second;
            if (guessed_ != 0) {
                guessed_ -= foreseenLast_ ? 0 : 1;
                steps_.erase(steps_.begin()); // nothing is learned from steps that were foreseen
            } else if (steps_.size() == order) {
                for (std::size_t i = 0; i < order; ++i) {
                    for (std::size_t j = 0; j < order; ++j) {
                        products_[i * order + j] += steps_[i] * steps_[j];
                    }
                    targets_[i] += steps_[i] * step;
                }
                ++seen_;
                steps_.erase(steps_.begin());
            }
            steps_.push_back(step);
        } else {
            steps_.clear();
            guessed_ = 0;
        }
        foreseenLast_ = false;
        last_ = std::pair{frame, value};
        least_ = std::min(least_, value);
        most_ = std::max(most_, value);
    }

    /// Takes the number to have gone on at `frame`, where it was not seen, as what was learned has it: gives where it is then
    /// expected, never farther than it was ever seen, or nothing when the frame does not follow the last or too little was
    /// seen to say.
    std::optional<double> goOn(std::uint64_t frame) {
        if (!last_ || frame != last_->first + 1) {
            return std::nullopt;
        }
        const auto step = next();
        if (!step) {
            return std::nullopt;
        }
        // The step that is kept is the one that was taken: one that grew past where the number was seen would go on growing.
        const double there = within(last_->second + *step);
        steps_.erase(steps_.begin());
        steps_.push_back(there - last_->second);
        guessed_ = order;
        foreseenLast_ = true;
        last_ = std::pair{frame, there};
        return last_->second;
    }

    /// How far the number is expected to go in `ahead` more frames, or nothing until enough was seen.
    [[nodiscard]] std::optional<double> expected(std::uint32_t ahead) const {
        if (seen_ < learnedFrom || steps_.size() < order) {
            return std::nullopt;
        }
        double diagonal = 0.0;
        for (std::size_t i = 0; i < order; ++i) {
            diagonal += products_[i * order + i];
        }
        if (!(diagonal > 0.0)) {
            return 0.0; // it never moved
        }
        // Least squares by elimination, on a matrix that the hold keeps positive.
        std::array<double, order * order> matrix = products_;
        std::array<double, order> weights = targets_;
        for (std::size_t i = 0; i < order; ++i) {
            matrix[i * order + i] += 1e-3 * diagonal;
        }
        for (std::size_t pivot = 0; pivot < order; ++pivot) {
            for (std::size_t row = pivot + 1; row < order; ++row) {
                const double part = matrix[row * order + pivot] / matrix[pivot * order + pivot];
                for (std::size_t column = pivot; column < order; ++column) {
                    matrix[row * order + column] -= part * matrix[pivot * order + column];
                }
                weights[row] -= part * weights[pivot];
            }
        }
        for (std::size_t row = order; row-- > 0;) {
            for (std::size_t column = row + 1; column < order; ++column) {
                weights[row] -= matrix[row * order + column] * weights[column];
            }
            weights[row] /= matrix[row * order + row];
        }
        std::vector<double> steps = steps_;
        double gone = 0.0;
        for (std::uint32_t frame = 0; frame < ahead; ++frame) {
            const double next = std::inner_product(weights.begin(), weights.end(), steps.end() - static_cast<std::ptrdiff_t>(order), 0.0);
            gone += next;
            steps.push_back(next);
        }
        return gone;
    }

    /// Whether some of the steps it goes by were foreseen, and not seen.
    [[nodiscard]] bool goesByForeseen() const noexcept { return guessed_ != 0; }
    /// A number, or the nearest to it of those between the least and the most that were seen.
    [[nodiscard]] double within(double value) const noexcept { return std::max(least_, std::min(most_, value)); }

private:
    /// The next step, as it is expected.
    [[nodiscard]] std::optional<double> next() const { return expected(1); }

    std::optional<std::pair<std::uint64_t, double>> last_;
    std::size_t guessed_{0};    ///< How many steps are to be seen before none of the last ones was foreseen.
    double least_{std::numeric_limits<double>::infinity()};
    double most_{-std::numeric_limits<double>::infinity()};
    bool foreseenLast_{false};  ///< Whether the last number was foreseen, and not seen.
    std::vector<double> steps_; ///< The last ones, the oldest first.
    std::array<double, order * order> products_{};
    std::array<double, order> targets_{};
    std::size_t seen_{0};
};

/// The drift across the plane of the image as a probe is given it: none when nothing was asked, with the seed of the session.
/// An uneven one goes by the same cycles as the drift along the line when both have the same period, as one breath moves both.
[[nodiscard]] TissueDrift outOfPlaneOf(const std::optional<TissueDrift>& asked, std::uint64_t seed) {
    TissueDrift drift = asked.value_or(TissueDrift{.amplitudeMetres = 0.0});
    drift.seed = seed;
    return drift;
}

/// Reads a drift across the plane of the image, as `driftNamed` does: between 0, not included, and 50 mm to each side.
[[nodiscard]] Result<TissueDrift> outOfPlaneNamed(std::string_view text) {
    auto drift = driftNamed(text);
    if (drift && !(drift->amplitudeMetres > 0.0 && drift->amplitudeMetres <= 0.05)) {
        return fail(ErrorCode::InvalidArgument, std::format("'{}' does not take the cavity out of the plane by more than 0 mm and 50 mm at most", text));
    }
    return drift;
}

struct GuidanceStatistics {
    std::uint64_t frames{0};          ///< Frames received.
    std::uint64_t guided{0};          ///< Frames in which the cavity was found and the arm commanded.
    double meanAbsoluteOffsetMetres{0.0};  ///< Of the cavity from the centre of the image, over all frames: the truth, not the estimate.
    double worstAbsoluteOffsetMetres{0.0};
    std::uint64_t foreseen{0};        ///< Frames in which it was not found, and the arm commanded to where it was expected (`goOnUnseen`).
    std::uint64_t uncut{0};           ///< Frames whose plane cut nothing of the cavity (`knowCavity`).
    std::uint64_t mistaken{0};        ///< Of these, those in which a cavity was found all the same.
    double meanAbsoluteEstimateErrorMetres{0.0}; ///< Of the estimated offset against the true one of the same frame, over guided frames.
};

/// What the guidance made of one frame: the truth of the simulation beside what it estimated.
struct GuidanceLook {
    std::uint64_t frame{0};               ///< The frame it received.
    double tipMetres{0.0};                ///< Where the arm held the probe at that frame, along the line.
    double trueOffsetMetres{0.0};         ///< How far the cavity really was from the centre of the image, to the right when positive.
    std::optional<double> estimateMetres; ///< How far it estimated it to be, or nothing when it did not find it.
    bool looked{false};                   ///< There was a frame to look for it in: a model that has not seen enough predicts none.
    bool goneOn{false};                   ///< It did not find it, and commanded the arm by what it had learned (`goOnUnseen`).
};

/// Guides the arm from the frames: finds the cavity in the frame it is told to look at, and
/// commands the arm to bring the probe over it. It also keeps the truth of the simulation, how
/// far the cavity really was from the centre of each frame, which is what the guidance is judged on.
class GuidanceSink final : public Sink {
public:
    /// `metresPerColumn` is what one column of the image covers across; `gain` is the part of the
    /// estimated offset the arm is asked to correct at each frame.
    GuidanceSink(std::shared_ptr<HeldProbe> probe, GuidanceFrame look, double metresPerColumn, double gain = 1.0)
        : probe_{std::move(probe)}, look_{look}, metresPerColumn_{metresPerColumn}, gain_{gain} {}

    /// Has the guidance look further than the frame being acquired: at the frame `model` predicts
    /// `frames` frames after it, from what it had observed before it. An arm takes several frames
    /// to reach where it is commanded: this commands it to where the cavity is expected to be.
    /// The model is asked when a frame is consumed, after the session asked it for the frame
    /// being acquired and before it observes that frame: `model` must be the model of the
    /// session, and outlive the sink. Only a guidance that looks at predictions looks further.
    /// `by` says how. The arm is commanded from where it is: what the image shows has to be free of
    /// the motion it is already making, which `GoesOn` is not (ADR-007).
    void lookAhead(const WorldModel& model, std::uint32_t frames, Anticipation by = Anticipation::GoesOn) noexcept {
        further_ = &model;
        ahead_ = frames;
        by_ = by;
    }
    /// Has every command reach the arm so many frames after the guidance gave it, as over a link and a controller that take
    /// time. 0, as it is without a word: at once. The guidance is not told: it still goes by where the arm is.
    void delayCommands(std::uint32_t frames) noexcept { late_ = frames; }
    /// Has the guidance go on while it finds no cavity: a guidance that learns how the cavity moves then commands the arm to
    /// where that says it is, or for the part of the way its gain says. Any other, one that only watches, and this one until it has learned enough, leaves the arm its last command.
    void goOnUnseen(bool on) noexcept { goesOnUnseen_ = on; }
    [[nodiscard]] bool goesOnUnseen() const noexcept { return goesOnUnseen_ && commands() && by_ == Anticipation::Learns && ahead() != 0; }

    /// Tells what counts the frames, and not the guidance, which cavity the source shows: whether the plane of a frame cut it.
    void knowCavity(const SimulatedUltrasoundConfig& config) { cavity_ = config; }
    [[nodiscard]] std::uint32_t commandDelay() const noexcept { return late_; }

    /// How many frames further than the one being acquired the guidance looks. 0: at that frame.
    [[nodiscard]] std::uint32_t ahead() const noexcept { return look_ == GuidanceFrame::Predicted && further_ != nullptr ? ahead_ : 0; }

    [[nodiscard]] Anticipation anticipation() const noexcept { return by_; }

    [[nodiscard]] Result<void> consume(const Step& step) override {
        const std::uint64_t frame = step.observed.sequence();
        const double seconds = static_cast<double>(frame) / probe_->framesPerSecond();
        // The cavity is at the origin of the tissue: seen from the probe it is at minus the pose.
        const double trueOffset = -probe_->poseAt(frame, seconds).lateralMetres;
        if (const auto failure = probe_->failure()) {
            return std::unexpected(*failure);
        }
        ++statistics_.frames;
        last_ = GuidanceLook{.frame = frame, .tipMetres = probe_->tipAt(frame), .trueOffsetMetres = trueOffset, .estimateMetres = std::nullopt};
        absoluteOffsets_ += std::abs(trueOffset);
        statistics_.meanAbsoluteOffsetMetres = absoluteOffsets_ / static_cast<double>(statistics_.frames);
        statistics_.worstAbsoluteOffsetMetres = std::max(statistics_.worstAbsoluteOffsetMetres, std::abs(trueOffset));

        const bool uncut = cavity_ && sectionOf(cavityRadiusAt(*cavity_, seconds), probe_->tissueOutOfPlaneAt(seconds)) <= 0.0;
        statistics_.uncut += uncut ? 1 : 0;

        // What was commanded so many frames ago reaches the arm now, whatever this frame shows.
        while (!onTheirWay_.empty() && onTheirWay_.front().first <= frame) {
            const auto reached = probe_->holder().command(onTheirWay_.front().second);
            onTheirWay_.pop_front();
            if (!reached) {
                return reached;
            }
        }

        const Frame* looked = look_ == GuidanceFrame::Observed ? &step.observed : step.predicted;
        if (looked == nullptr) {
            return {}; // the model is not ready: the arm keeps its command
        }
        std::optional<Frame> expected;
        if (ahead() != 0 && !followsPlaces(by_)) {
            // The frame expected so many frames after the one being acquired, which the model has not observed.
            auto predicted = by_ == Anticipation::Stays ? further_->predictHeld(1 + ahead_) : further_->predict(1 + ahead_);
            if (!predicted) {
                if (predicted.error().code == ErrorCode::NotReady) {
                    return {};
                }
                return std::unexpected(predicted.error());
            }
            expected = std::move(*predicted);
            looked = &*expected;
        }
        last_->looked = true;
        const auto columns = cavityOffsetColumns(*looked);
        if (!columns && !goesOnUnseen()) {
            return {}; // the cavity is not in view: the arm keeps its command
        }
        const double tip = probe_->tipAt(frame);
        // A model told nothing of the arm shows the cavity from where the probe was one frame before: that is where it
        // was then, in the frame of the arm, and one more frame is to be foreseen. Taken as seen from where the probe
        // is, the arm's own motion would be followed, and commanded again.
        const bool byPlaces = ahead() != 0 && followsPlaces(by_);
        const std::uint64_t before = !byPlaces || further_->usesActions() || frame == 0 ? 0 : 1;
        if (!columns) {
            const auto now = followed_.goOn(frame - before);
            if (!now) {
                return {}; // too little was learned to say where it is
            }
            ++statistics_.foreseen;
            last_->goneOn = true;
            const double there = followed_.within(*now + followed_.expected(ahead_ + static_cast<std::uint32_t>(before)).value_or(0.0));
            return commandTo(frame, tip + gain_ * (there - tip));
        }
        const double place = probe_->tipAt(frame - before) + *columns * metresPerColumn_;
        // What it goes by is what it says: how far the cavity is from the centre of the image, seen from where the probe is.
        const double estimate = before == 0 ? *columns * metresPerColumn_ : place - tip;
        last_->estimateMetres = estimate;
        ++statistics_.guided;
        statistics_.mistaken += uncut ? 1 : 0;
        estimateErrors_ += std::abs(estimate - trueOffset);
        statistics_.meanAbsoluteEstimateErrorMetres = estimateErrors_ / static_cast<double>(statistics_.guided);
        // The cavity seen to the right means the probe is too far left: go right by that much.
        const double offset = byPlaces ? place + expectedDrift(frame - before, place, ahead_ + static_cast<std::uint32_t>(before)) - tip : estimate;
        const double target = tip + gain_ * offset;
        // Just after the cavity is seen again, what is foreseen still rests on steps that were not seen: no place farther than
        // the cavity ever was is asked for then.
        return commandTo(frame, followed_.goesByForeseen() ? followed_.within(target) : target);
    }

    [[nodiscard]] Result<void> finish() override { return {}; }

    [[nodiscard]] const GuidanceStatistics& statistics() const noexcept { return statistics_; }
    [[nodiscard]] GuidanceFrame look() const noexcept { return look_; }
    /// Whether it commands the arm: with a gain of zero it watches, and the arm stays where it is.
    [[nodiscard]] bool commands() const noexcept { return gain_ > 0.0; }
    /// What it made of the last frame it received, or nothing before the first.
    [[nodiscard]] const std::optional<GuidanceLook>& last() const noexcept { return last_; }

private:
    /// How many of the last frames in which the cavity was found say where it is going.
    static constexpr std::size_t trackedFrames = 8;

    /// Commands the arm, at `frame`, to a place of its line, or to the end of the line when the place is beyond it.
    [[nodiscard]] Result<void> commandTo(std::uint64_t frame, double place) {
        const double target = std::clamp(place, -ProbeHolder::reachMetres, ProbeHolder::reachMetres);
        if (late_ != 0) {
            onTheirWay_.emplace_back(frame + late_, target);
            return {};
        }
        return probe_->holder().command(target);
    }

    /// How far the cavity is expected to go in `ahead` frames from where it was seen at `frame`: `at`, in the frame of the
    /// arm, where the motion of the arm is not in it.
    [[nodiscard]] double expectedDrift(std::uint64_t frame, double at, std::uint32_t ahead) {
        // The last places are kept whatever foresees: a line goes through them whenever what was learned cannot say.
        seen_.emplace_back(static_cast<double>(frame), at);
        if (seen_.size() > trackedFrames) {
            seen_.erase(seen_.begin());
        }
        if (by_ == Anticipation::Learns) {
            followed_.see(frame, at);
            if (const auto learned = followed_.expected(ahead)) {
                return *learned;
            }
        }
        if (seen_.size() < trackedFrames) {
            return 0.0;
        }
        double meanFrame = 0.0;
        double meanPlace = 0.0;
        for (const auto& [when, place] : seen_) {
            meanFrame += when / static_cast<double>(seen_.size());
            meanPlace += place / static_cast<double>(seen_.size());
        }
        double along = 0.0;
        double squares = 0.0;
        for (const auto& [when, place] : seen_) {
            along += (when - meanFrame) * (place - meanPlace);
            squares += (when - meanFrame) * (when - meanFrame);
        }
        return along / squares * static_cast<double>(ahead);
    }

    bool goesOnUnseen_{false};
    std::optional<SimulatedUltrasoundConfig> cavity_;
    std::shared_ptr<HeldProbe> probe_;
    GuidanceFrame look_;
    const WorldModel* further_{nullptr};
    std::uint32_t ahead_{0};
    Anticipation by_{Anticipation::GoesOn};
    std::vector<std::pair<double, double>> seen_; ///< The last frames in which the cavity was found, and where it was along the line.
    StepsFollowed followed_;                      ///< How it moved so far, for a guidance that learns it.
    std::uint32_t late_{0};
    std::deque<std::pair<std::uint64_t, double>> onTheirWay_; ///< The commands that have not reached the arm: at which frame each will, and where to.
    double metresPerColumn_;
    double gain_;
    GuidanceStatistics statistics_{};
    std::optional<GuidanceLook> last_;
    double absoluteOffsets_{0.0};
    double estimateErrors_{0.0};
};

} // namespace worldbolt
