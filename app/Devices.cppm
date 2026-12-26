// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the devices of an experiment, as a window shows them (ADR-017, point 5). A source or a
//       sink is a device: it has a view of its own, which can be taken out of the first window
//       into a window of its own. This module draws the view of the simulated arm: the line of
//       its tip with the tissue, the cavity and where the guidance saw it, now and over the last
//       moments, and the arm seen from above; that of the recorder: its file, the last frames it
//       wrote with their actions, and the room left for it; and what stands in the first window for a device
//       that was taken out: its picture, and the link that still joins it to the machine.
//
// The arm is simulated: nothing real is moved, and its view says so (ADR-007). What is drawn of
// it is what its simulation said at the last step of the session.

export module worldbolt.app.devices;

import std;
import worldbolt.core;
import worldbolt.robot;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.shown;

export namespace worldbolt::app {

/// One moment of the arm, kept to draw how it followed the cavity over time.
struct ArmMoment {
    double tissueMetres{0.0};         ///< Where the cavity was along the line: the truth of the simulation.
    double tipMetres{0.0};            ///< Where the tip was.
    std::optional<double> seenMetres; ///< Where the guidance saw the cavity, or nothing when it did not find it.
    bool cut{true};                   ///< The plane of the image cut the cavity: it was there to be seen.
};

/// The simulated arm at the last step of a session.
struct ArmShown {
    /// How many moments are kept and drawn: four seconds of a stream of thirty frames a second.
    static constexpr std::size_t momentsKept = 120;

    std::string simulator;        ///< What simulates it.
    ArmJoints joints{};           ///< Its joints, seen from above.
    double tipMetres{0.0};        ///< Where its tip is along its line, from its resting place.
    double commandedMetres{0.0};  ///< Where it was last asked to be.
    double outOfPlaneMetres{0.0}; ///< How far its tip is from its line.
    double tissueMetres{0.0};     ///< Where the tissue, and the cavity in it, has drifted to along the line.
    double reachMetres{0.0};      ///< How far to each side the tip may be commanded.
    double imageMetres{0.0};      ///< What the image covers of the line, centred on the tip. 0: not known.
    double imageDepthMetres{0.0}; ///< How deep under the surface the image goes. 0: not known.
    double cavityDepthMetres{0.0};  ///< How deep the centre of the cavity is.
    double cavityRadiusMetres{0.0}; ///< The radius of what the plane of the image cuts of it at this step: it pulsates, and can leave the plane. 0: not known, or not cut.
    double cavityAwayMetres{0.0};   ///< How far its centre is from the plane of the image, across it.
    bool cut{true};                 ///< The plane of the image cuts the cavity: there is something of it to see.
    std::uint32_t commandDelay{0};  ///< How many frames a command takes to reach the arm.
    bool unlooked{false};           ///< The guidance had no frame to look at: the model has predicted none yet.
    bool goneOn{false};             ///< The guidance did not find it, and commanded the arm by what it had learned.
    /// Where the guidance saw the cavity along the line in the last frame: where the tip was, plus
    /// how far from the centre of the image it estimated the cavity. Nothing when it did not find it.
    std::optional<double> seenMetres;
    bool looksAtPrediction{true}; ///< The guidance looks at the frame the model predicted, not at the one acquired.
    bool guided{true};            ///< The guidance commands the arm; otherwise it only watches.
    GuidanceStatistics tracking{}; ///< How well the cavity was kept under the tip so far.
    std::vector<ArmMoment> past;  ///< The last moments, the oldest first, the last being this one.
    double secondsBetween{0.0};   ///< Between two moments.
    std::string failure;          ///< What went wrong in the simulation, if anything did.
};

/// A frame a recorder wrote: the number it carries, and how far the probe had moved to come to it,
/// when the recording keeps that.
struct FrameWritten {
    std::uint64_t sequence{0};
    std::optional<double> movedMetres{};
};

/// What a recorder does: it writes the frames of the session; it was never asked to; or it was, and
/// its recording is over.
enum class RecorderIs : std::uint8_t { Writing, Waiting, Ended };

/// The recorder of a session, a sink, as it is after the last step.
struct RecorderShown {
    /// How many of the last frames written are kept to be drawn.
    static constexpr std::size_t framesKept = 12;

    RecorderIs is{RecorderIs::Writing};
    std::filesystem::path file{}; ///< Waiting: the one it was given, which it writes when it is asked to, or the first of its numbered names that is free.
    Provenance origin{Provenance::Synthetic}; ///< Of the data it writes, as the recording will say it.
    bool withActions{false};
    double framesPerSecond{0.0};
    std::uint64_t frames{0};           ///< Written since the session started.
    std::uint64_t bytes{0};            ///< Given to the file, its header included.
    std::uint64_t bytesOfAFrame{0};    ///< The size of the last frame written, with what goes with it. 0 before the first.
    std::vector<FrameWritten> past{};  ///< The last frames written, oldest first.
    std::optional<std::uint64_t> room{}; ///< What the storage of the file says is left to this program, or nothing when it does not say.
};

/// What is drawn of a device: shapes for the card, words for the page in fractions of the area
/// of the view, and the lines that say more.
struct DeviceDrawing {
    std::vector<compute::VulkanBackend::Shape> shapes;
    std::vector<Caption> captions;
    std::vector<std::pair<std::string, std::string>> rows;
};

/// The colours of the views of devices, as a word reads: opacity, red, green, blue.
struct DeviceColours {
    static constexpr std::uint32_t backdrop = 0xE410151BU;
    static constexpr std::uint32_t stroke = 0xFFC9D4E0U;
    static constexpr std::uint32_t body = 0xFF3C4B5AU;
    static constexpr std::uint32_t line = 0xFF6A7A8AU;      ///< The line of the tip, and its ends.
    static constexpr std::uint32_t cavity = 0xFF58A6FFU;    ///< Where the cavity is: blue.
    static constexpr std::uint32_t seen = 0xFF56D364U;      ///< Where the guidance saw the cavity: green.
    static constexpr std::uint32_t cavityBeyond = 0x6058A6FFU; ///< In three dimensions: the part of the cavity the image does not cover, faint.
    static constexpr std::uint32_t seenBeyond = 0x6056D364U;   ///< And a place where it was seen that the image no longer covers.
    static constexpr std::uint32_t commanded = 0xFFF2CC60U; ///< Where the tip was asked to be: amber.
    static constexpr std::uint32_t tip = 0xFFFFFFFFU;       ///< Where the tip is: white.
    static constexpr std::uint32_t image = 0x38E6EDF3U;     ///< What the image covers of the line: a pale band.
    static constexpr std::uint32_t tissue = 0xFFB08968U;    ///< The marks of the tissue, which drift with it.
    static constexpr std::uint32_t pastCavity = 0xD058A6FFU; ///< Over time: where the cavity was.
    static constexpr std::uint32_t pastCavityAway = 0x5058A6FFU; ///< And where it was while the image cut none of it, faint.
    static constexpr std::uint32_t pastTip = 0xD0FFFFFFU;    ///< Over time: where the tip was.
    static constexpr std::uint32_t pastSeen = 0xF056D364U;   ///< Over time: where the cavity was seen.
    static constexpr std::uint32_t guide = 0x506A7A8AU;      ///< The middle of the line, drawn down through its past.
    static constexpr std::uint32_t link = 0xFF7D8894U;      ///< The link of a device that was taken out.
    static constexpr std::uint32_t moving = 0xFFFFFFFFU;
};

/// "+1.2 mm"
[[nodiscard]] std::string millimetres(double metres) { return std::format("{:+.1f} mm", metres * 1e3); }

/// From where the arm is looked at: its line enlarged beside the arm from above, which tells
/// millimetres apart; or in three dimensions, from behind on one of its sides or facing the image
/// plane.
enum class ArmEye : std::uint8_t { Line, Left, Right, Facing };

/// How a point of the arm is brought to a view: turned about the vertical, then seen from a
/// height, with no perspective, so that a length keeps its scale wherever it is. The first
/// coordinate is along the line of the tip, the second across it, away from the base, the third
/// up from the surface of the tissue.
struct ArmProjection {
    double azimuth{0.0};   ///< Radians the eye has turned about the vertical.
    double elevation{0.0}; ///< Radians above the surface: 0 along it, a quarter turn from above.

    /// To the right and up in the view, in metres.
    [[nodiscard]] std::array<double, 2> operator()(const std::array<double, 3>& point) const noexcept {
        const double away = point[1] * std::cos(azimuth) - point[0] * std::sin(azimuth);
        return {point[0] * std::cos(azimuth) + point[1] * std::sin(azimuth), point[2] * std::cos(elevation) + away * std::sin(elevation)};
    }
};

[[nodiscard]] constexpr ArmProjection projectionOf(ArmEye eye) noexcept {
    constexpr double degree = std::numbers::pi / 180.0;
    return eye == ArmEye::Left    ? ArmProjection{-35.0 * degree, 28.0 * degree}
           : eye == ArmEye::Right ? ArmProjection{35.0 * degree, 28.0 * degree}
                                  : ArmProjection{0.0, 0.0};
}

/// What there was to see of the cavity in the last frame and what the guidance made of not finding it, in words; nothing when
/// it was found.
[[nodiscard]] std::string whyNotSeen(const ArmShown& arm) {
    if (arm.seenMetres) {
        return {};
    }
    const std::string there = arm.cut ? std::string{} : std::format("{:.1f} mm out of the image: ", std::abs(arm.cavityAwayMetres) * 1e3);
    if (!arm.guided) {
        return there + "nothing commands the arm";
    }
    if (arm.commandDelay != 0) {
        // What the arm does now was asked before: what is said is what is asked of it now.
        return there + (arm.goneOn ? std::format("commanded as it learned, {} frame{} late", arm.commandDelay, arm.commandDelay == 1 ? "" : "s") : std::string{"no new command is given"});
    }
    return there + (arm.goneOn ? "the arm goes on as it learned" : "the arm keeps its last command");
}

/// Whether the guidance found the cavity in the last frame it looked at, in words, for a panel that does not show the arm;
/// nothing before it looked at one.
[[nodiscard]] std::string whetherFound(const ArmShown& arm) {
    if (arm.tracking.frames == 0) {
        return {};
    }
    if (arm.unlooked) {
        return "not looked for yet: the model has predicted no frame to look at";
    }
    const std::string_view frame = arm.looksAtPrediction ? "predicted" : "observed";
    const std::string all = std::format("found in {} of {} frames", arm.tracking.guided, arm.tracking.frames);
    return arm.seenMetres ? std::format("found in the {} frame; {}", frame, all) : std::format("not found in the {} frame; {}; {}", frame, whyNotSeen(arm), all);
}

/// The lines that say more of the arm, whatever it is looked at from. `marks` explains its colours.
[[nodiscard]] std::vector<std::pair<std::string, std::string>> armRows(const ArmShown& arm, std::string marks) {
    std::vector<std::pair<std::string, std::string>> rows;
    rows.emplace_back("Arm", std::format("{} (simulated: nothing real is moved)", arm.simulator));
    rows.emplace_back("Tip", std::format("{} along its line, asked {}, {} off its line", millimetres(arm.tipMetres),
                                                 millimetres(arm.commandedMetres), millimetres(arm.outOfPlaneMetres)));
    rows.emplace_back("Cavity", std::format("{} along the line, {:.1f} mm from the tip: the truth of the simulation; {}", millimetres(arm.tissueMetres),
                                                    std::abs(arm.tissueMetres - arm.tipMetres) * 1e3,
                                                    arm.seenMetres ? std::format("seen at {}, {:.1f} mm from where it is", millimetres(*arm.seenMetres),
                                                                                 std::abs(*arm.seenMetres - arm.tissueMetres) * 1e3)
                                                                   : std::string{arm.unlooked ? "not looked for yet" : "not seen in the last frame"}));
    if (arm.cavityAwayMetres != 0.0 || !arm.cut) {
        rows.emplace_back("Out of the plane", std::format("the centre of the cavity is {:.1f} mm from the plane of the image, which cuts {}: the truth of the simulation. The arm cannot follow there",
                                                          std::abs(arm.cavityAwayMetres) * 1e3, arm.cut ? std::format("a disc of {:.1f} mm of radius", arm.cavityRadiusMetres * 1e3) : std::string{"nothing of it"}));
    }
    if (const std::string why = whyNotSeen(arm); !why.empty() && arm.tracking.frames > 0 && !arm.unlooked) {
        rows.emplace_back("Not seen", why);
    }
    rows.emplace_back("Guidance",
                              std::format("{} in the {}{}", arm.guided ? "commands the arm from where it sees the cavity" : "none: the arm is left where it is, and the cavity is only looked for",
                                          arm.looksAtPrediction ? "frame the model predicted, before it was acquired" : "frame that was just acquired",
                                          arm.imageMetres > 0.0 ? std::format("; the image covers {:.0f} mm of the line", arm.imageMetres * 1e3) : std::string{}));
    if (arm.tracking.frames > 0) {
        rows.emplace_back("Tracking",
                                  std::format("cavity off centre by {:.2f} mm on average, {:.2f} mm at worst; found in {} of {} frames{}",
                                              arm.tracking.meanAbsoluteOffsetMetres * 1e3, arm.tracking.worstAbsoluteOffsetMetres * 1e3,
                                              arm.tracking.guided, arm.tracking.frames,
                                              arm.tracking.guided > 0 ? std::format(", and seen {:.2f} mm from where it was on average",
                                                                                    arm.tracking.meanAbsoluteEstimateErrorMetres * 1e3)
                                                                      : std::string{}) +
                                      (arm.tracking.uncut > 0 ? std::format("; the image cut none of it in {}", arm.tracking.uncut) : std::string{}) +
                                      (arm.tracking.foreseen > 0 ? std::format("; gone on by what was learned in {}", arm.tracking.foreseen) : std::string{}));
    }
    if (!arm.failure.empty()) {
        rows.emplace_back("Simulation", std::format("failed: {}: from then on its figures mean nothing", arm.failure));
    }
    rows.emplace_back("The marks", std::move(marks));
    return rows;
}

/// The arm in `where` in three dimensions, twice from one eye: what is under its probe, enlarged,
/// and beside it, or under it in a view that is not wide, the whole arm. In both, the surface of
/// the tissue with a stroke every ten millimetres of it, which drift with it, the plane of the
/// image under the probe, the cavity where it is in that plane, and where along the line the
/// guidance saw it. The guidance says nothing of a depth: what it saw is a stroke through the depth
/// of the image. Neither scale follows the arm: it would seem to stay in place while the tissue moved.
[[nodiscard]] DeviceDrawing drawArmInSpace(Area where, const ArmShown& arm, ArmEye eye) {
    using Shape = compute::VulkanBackend::Shape;
    using Point = std::array<double, 3>;
    using Range = std::array<double, 2>;
    DeviceDrawing drawing;
    std::vector<Shape>& shapes = drawing.shapes;
    shapes.push_back({.x0 = where.x, .y0 = where.y, .x1 = where.x + where.width, .y1 = where.y + where.height, .radius = 10.0F, .colour = DeviceColours::backdrop});
    const ArmProjection seen = projectionOf(eye);
    const double depth = arm.imageDepthMetres;
    const double above = arm.joints.linksAboveTip;
    const double side = arm.joints.elbow[0] >= 0.0 ? 1.0 : -1.0;

    // Where a box of the simulation goes in an area of the view: at the largest scale that holds it.
    struct Fitted {
        Area view;
        Area inside;
        ArmProjection seen;
        std::array<double, 2> centre{};
        double scale{0.0};

        [[nodiscard]] std::array<float, 2> operator()(const Point& point) const {
            const auto at = seen(point);
            // A simulation that failed can say anything: what it says is kept in the view.
            const auto kept = [](double value, float from, float length) {
                return std::isfinite(value) ? static_cast<float>(std::clamp(value, static_cast<double>(from), static_cast<double>(from + length))) : from;
            };
            return {kept(static_cast<double>(inside.x + 0.5F * inside.width) + (at[0] - centre[0]) * scale, view.x + 8.0F, view.width - 16.0F),
                    kept(static_cast<double>(inside.y + 0.5F * inside.height) - (at[1] - centre[1]) * scale, view.y + 8.0F, view.height - 16.0F)};
        }
    };
    const auto fit = [&](Area inside, Range alongs, Range acrosses, Range heights) {
        Range least{std::numeric_limits<double>::max(), std::numeric_limits<double>::max()};
        Range most{std::numeric_limits<double>::lowest(), std::numeric_limits<double>::lowest()};
        for (const double x : alongs) {
            for (const double y : acrosses) {
                for (const double z : heights) {
                    const auto corner = seen({x, y, z});
                    for (const std::size_t axis : {0UZ, 1UZ}) {
                        least[axis] = std::min(least[axis], corner[axis]);
                        most[axis] = std::max(most[axis], corner[axis]);
                    }
                }
            }
        }
        return Fitted{.view = where, .inside = inside, .seen = seen, .centre = {0.5 * (least[0] + most[0]), 0.5 * (least[1] + most[1])},
                      .scale = std::min(static_cast<double>(inside.width) / (most[0] - least[0]), static_cast<double>(inside.height) / (most[1] - least[1]))};
    };
    const auto line = [&](const Fitted& placed, const Point& from, const Point& to, float wide, std::uint32_t colour) {
        const auto a = placed(from);
        const auto b = placed(to);
        shapes.push_back({.kind = Shape::Kind::Line, .x0 = a[0], .y0 = a[1], .x1 = b[0], .y1 = b[1], .radius = wide / 2.0F, .colour = colour});
    };
    const auto disc = [&](const Fitted& placed, const Point& at, float radius, std::uint32_t colour) {
        auto centre = placed(at);
        centre[0] = std::clamp(centre[0], where.x + radius, where.x + where.width - radius);
        centre[1] = std::clamp(centre[1], where.y + radius, where.y + where.height - radius);
        shapes.push_back({.x0 = centre[0] - radius, .y0 = centre[1] - radius, .x1 = centre[0] + radius, .y1 = centre[1] + radius, .radius = radius, .colour = colour});
    };
    const double cosine = std::cos(arm.joints.yawRadians);
    const double sine = std::sin(arm.joints.yawRadians);
    const auto ofTheProbe = [&](double along, double across, double up) {
        return Point{arm.tipMetres + along * cosine - across * sine, arm.outOfPlaneMetres + along * sine + across * cosine, up};
    };

    // What is under the probe and around it: the tissue as far as `along` and `across` the line, the image, and the
    // probe as high as `height`.
    const auto aroundTheTip = [&](const Fitted& placed, double along, double across, double height) {
        line(placed, {-along, -across, 0.0}, {along, -across, 0.0}, 1.0F, DeviceColours::tissue);
        line(placed, {-along, across, 0.0}, {along, across, 0.0}, 1.0F, DeviceColours::tissue);
        const int first = static_cast<int>(std::ceil((-along - arm.tissueMetres) / 0.010));
        const int last = static_cast<int>(std::floor((along - arm.tissueMetres) / 0.010));
        for (int mark = first; mark <= last; ++mark) {
            const double at = arm.tissueMetres + 0.010 * mark;
            line(placed, {at, -across, 0.0}, {at, across, 0.0}, 1.0F, DeviceColours::tissue);
        }
        line(placed, {-arm.reachMetres, 0.0, 0.0}, {arm.reachMetres, 0.0, 0.0}, 1.6F, DeviceColours::line);
        if (arm.imageMetres > 0.0 && depth > 0.0) {
            constexpr int strokes = 16;
            for (int stroke = 0; stroke <= strokes; ++stroke) {
                const double at = arm.imageMetres * (static_cast<double>(stroke) / strokes - 0.5);
                const bool edge = stroke == 0 || stroke == strokes;
                line(placed, ofTheProbe(at, 0.0, 0.0), ofTheProbe(at, 0.0, -depth), edge ? 1.6F : 1.0F, edge ? DeviceColours::line : DeviceColours::image);
            }
            line(placed, ofTheProbe(-0.5 * arm.imageMetres, 0.0, -depth), ofTheProbe(0.5 * arm.imageMetres, 0.0, -depth), 1.6F, DeviceColours::line);
            // The cavity and what was seen of it, in the plane of the image and as far from its middle as the image has
            // them: what the plane cuts of it, and nothing when it cuts none. What is beyond the
            // edges of the image is faint: it is where the simulation has it, and is not in the image.
            const auto covered = [&](double fromTheMiddle, double deep) { return std::abs(fromTheMiddle) <= 0.5 * arm.imageMetres && deep >= 0.0 && deep <= depth; };
            if (arm.cavityRadiusMetres > 0.0) {
                constexpr int sides = 32;
                const auto around = [&](int corner) {
                    const double angle = 2.0 * std::numbers::pi * corner / sides;
                    return std::pair{arm.tissueMetres - arm.tipMetres + arm.cavityRadiusMetres * std::cos(angle), arm.cavityDepthMetres - arm.cavityRadiusMetres * std::sin(angle)};
                };
                for (int corner = 0; corner < sides; ++corner) {
                    const auto [fromAlong, fromDeep] = around(corner);
                    const auto [toAlong, toDeep] = around(corner + 1);
                    line(placed, ofTheProbe(fromAlong, 0.0, -fromDeep), ofTheProbe(toAlong, 0.0, -toDeep), 2.2F,
                         covered(fromAlong, fromDeep) && covered(toAlong, toDeep) ? DeviceColours::cavity : DeviceColours::cavityBeyond);
                }
            }
            if (arm.seenMetres) {
                const double fromTheMiddle = *arm.seenMetres - arm.tipMetres;
                line(placed, ofTheProbe(fromTheMiddle, 0.0, 0.0), ofTheProbe(fromTheMiddle, 0.0, -depth), 1.8F,
                     covered(fromTheMiddle, 0.0) ? DeviceColours::seen : DeviceColours::seenBeyond);
            }
        }
        // The probe: the edges of its box.
        const auto [halfAlong, halfAcross] = arm.joints.probeHalf;
        const std::array<Range, 4> corners{{{-halfAlong, -halfAcross}, {halfAlong, -halfAcross}, {halfAlong, halfAcross}, {-halfAlong, halfAcross}}};
        for (std::size_t corner = 0; corner < corners.size(); ++corner) {
            const auto& here = corners[corner];
            const auto& next = corners[(corner + 1) % corners.size()];
            line(placed, ofTheProbe(here[0], here[1], 0.0), ofTheProbe(next[0], next[1], 0.0), 1.6F, DeviceColours::tip);
            line(placed, ofTheProbe(here[0], here[1], 0.0), ofTheProbe(here[0], here[1], height), 1.6F, DeviceColours::tip);
            if (height >= above) {
                line(placed, ofTheProbe(here[0], here[1], above), ofTheProbe(next[0], next[1], above), 1.6F, DeviceColours::tip);
            }
        }
        line(placed, {arm.commandedMetres, 0.0, 0.0}, {arm.commandedMetres, 0.0, 0.012}, 2.0F, DeviceColours::commanded);
        disc(placed, {arm.tipMetres, arm.outOfPlaneMetres, 0.0}, 3.0F, DeviceColours::tip);
    };

    // Two places: side by side, or one above the other where the view is not wide.
    constexpr float pad = 14.0F;
    constexpr float head = 76.0F; // the words above: four lines, the last ones saying why the cavity is not seen
    constexpr float foot = 26.0F; // and those below each
    const bool stacked = where.width < 1.15F * where.height;
    const float wide = where.width - 2.0F * pad;
    const float high = where.height - head - foot;
    const Area enlarged = stacked ? Area{where.x + pad, where.y + head, wide, 0.5F * high - foot} : Area{where.x + pad, where.y + head, 0.55F * wide, high};
    const Area whole = stacked ? Area{where.x + pad, where.y + head + 0.5F * high, wide, 0.5F * high}
                               : Area{where.x + pad + 0.58F * wide, where.y + head, 0.42F * wide, high};

    // Under the probe: as far as its image can go.
    const double nearAlong = arm.reachMetres + 0.5 * arm.imageMetres;
    constexpr double nearAcross = 0.025;
    constexpr double nearHeight = 0.020;
    const Fitted near = fit(enlarged, {-nearAlong, nearAlong}, {-nearAcross, nearAcross}, {-depth, nearHeight});
    aroundTheTip(near, nearAlong, nearAcross, std::min(nearHeight, above));

    // The whole arm, wherever it reaches.
    const Fitted all = fit(whole, {-side * nearAlong, side * 0.23}, {-0.38, 0.04}, {-depth, above + 0.025});
    aroundTheTip(all, nearAlong, 0.04, above);
    // The arm straight down on the surface, faint: how high it is can then be read.
    const auto at = [](const Range& joint, double height) { return Point{joint[0], joint[1], height}; };
    line(all, at(arm.joints.shoulder, 0.0), at(arm.joints.elbow, 0.0), 2.0F, DeviceColours::guide);
    line(all, at(arm.joints.elbow, 0.0), at(arm.joints.wrist, 0.0), 2.0F, DeviceColours::guide);
    line(all, at(arm.joints.shoulder, 0.0), at(arm.joints.shoulder, above), 1.0F, DeviceColours::guide);
    line(all, at(arm.joints.elbow, 0.0), at(arm.joints.elbow, above), 1.0F, DeviceColours::guide);
    // Its links, about as thick as they are simulated, or as can be seen.
    const auto thick = [&](double metres, float atLeast) { return std::max(atLeast, static_cast<float>(metres * all.scale)); };
    line(all, at(arm.joints.shoulder, above), at(arm.joints.elbow, above), thick(0.030, 3.0F), DeviceColours::stroke);
    line(all, at(arm.joints.elbow, above), at(arm.joints.wrist, above), thick(0.024, 2.5F), DeviceColours::stroke);
    disc(all, at(arm.joints.shoulder, above), thick(0.020, 3.0F), DeviceColours::body);
    disc(all, at(arm.joints.elbow, above), thick(0.016, 2.5F), DeviceColours::body);

    const auto words = [&](std::string text, float left, float top, float width, float height, CaptionPlace place) {
        drawing.captions.push_back({.text = std::move(text), .x = static_cast<double>((left - where.x) / where.width), .y = static_cast<double>((top - where.y) / where.height),
                                    .width = static_cast<double>(width / where.width), .height = static_cast<double>(height / where.height), .place = place});
    };
    words(std::format("tip {}, asked {}\ncavity {}, {}", millimetres(arm.tipMetres), millimetres(arm.commandedMetres), millimetres(arm.tissueMetres),
                      arm.seenMetres ? std::format("seen at {} in the {} frame", millimetres(*arm.seenMetres), arm.looksAtPrediction ? "predicted" : "observed")
                                     : arm.unlooked ? std::string{"not looked for yet: no frame is predicted"}
                                     : std::format("not seen in the {} frame{}", arm.looksAtPrediction ? "predicted" : "observed", arm.tracking.frames > 0 ? std::format("\n{}", whyNotSeen(arm)) : std::string{})),
          where.x + pad, where.y + 8.0F, wide, head - 10.0F, CaptionPlace::Inside);
    words(std::format("under the probe, {:.1f} times larger{}", near.scale / all.scale,
                      arm.imageMetres > 0.0 && depth > 0.0 ? std::format(": the image is {:.0f} mm by {:.0f} mm deep", arm.imageMetres * 1e3, depth * 1e3) : std::string{}),
          enlarged.x, enlarged.y + enlarged.height, enlarged.width, foot - 4.0F, CaptionPlace::Foot);
    words(eye == ArmEye::Facing ? "the arm, facing the image plane" : eye == ArmEye::Left ? "the arm, from behind, on the left" : "the arm, from behind, on the right", whole.x,
          whole.y + whole.height, whole.width, foot - 4.0F, CaptionPlace::Foot);
    drawing.rows = armRows(arm, "white box, the probe as it is simulated, cut short where it is enlarged, and white dot, its tip; pale strokes under it, the plane of the "
                                "image; blue circle, what that plane cuts of the cavity, where it is and as large as it is; green stroke, where the guidance saw it along the line, "
                                "of which it says no depth; both are faint where the image does not cover them; amber stroke, where the tip was asked to be; brown strokes, the surface of the tissue every 10 mm. The faint "
                                "lines are the arm brought straight down on the surface: they are drawn to show how high it is, and nothing of the simulation is there");
    return drawing;
}

/// The arm in `where`. To the left, the line of its tip enlarged to its whole reach: the tissue
/// as marks that drift with it, what the image covers, where the cavity is, where the guidance
/// saw it, where the tip was asked to be and where it is; under the line, the same over the last
/// moments, the newest at the top, so that what was estimated can be compared with the truth and
/// the delay of the arm be seen. To the right, the whole arm seen from above, at its own scale, on
/// which those few millimetres could not be told apart.
/// From another eye, in three dimensions (`drawArmInSpace`).
[[nodiscard]] DeviceDrawing drawArm(Area where, const ArmShown& arm, ArmEye eye = ArmEye::Line) {
    using Shape = compute::VulkanBackend::Shape;
    DeviceDrawing drawing;
    if (where.width <= 0.0F || where.height <= 0.0F || arm.reachMetres <= 0.0) {
        return drawing;
    }
    std::vector<Shape>& shapes = drawing.shapes;
    if (where.width < 260.0F || where.height < 200.0F) {
        // Too small for the arm to be told from its line: the view says so, and draws nothing that could be misread.
        shapes.push_back({.x0 = where.x, .y0 = where.y, .x1 = where.x + where.width, .y1 = where.y + where.height, .radius = 10.0F,
                          .colour = DeviceColours::backdrop});
        drawing.captions.push_back({.text = "this view is too small for the arm: enlarge it", .x = 0.04, .y = 0.1, .width = 0.92, .height = 0.8,
                                    .place = CaptionPlace::Inside});
        return drawing;
    }
    if (eye != ArmEye::Line) {
        return drawArmInSpace(where, arm, eye);
    }
    const auto box = [&](float left, float top, float right, float bottom, float radius, std::uint32_t colour) {
        shapes.push_back({.x0 = left, .y0 = top, .x1 = right, .y1 = bottom, .radius = radius, .colour = colour});
    };
    const auto line = [&](float x0, float y0, float x1, float y1, float wide, std::uint32_t colour) {
        shapes.push_back({.kind = Shape::Kind::Line, .x0 = x0, .y0 = y0, .x1 = x1, .y1 = y1, .radius = wide / 2.0F, .colour = colour});
    };
    const auto disc = [&](float x, float y, float radius, std::uint32_t colour) { box(x - radius, y - radius, x + radius, y + radius, radius, colour); };
    const auto ring = [&](float x, float y, float radius, float thick, std::uint32_t colour) {
        shapes.push_back({.x0 = x - radius, .y0 = y - radius, .x1 = x + radius, .y1 = y + radius, .radius = radius, .outline = thick, .colour = colour});
    };
    const auto words = [&](std::string text, float left, float top, float right, float bottom, CaptionPlace place) {
        drawing.captions.push_back({.text = std::move(text),
                                    .x = static_cast<double>((left - where.x) / where.width),
                                    .y = static_cast<double>((top - where.y) / where.height),
                                    .width = static_cast<double>((right - left) / where.width),
                                    .height = static_cast<double>((bottom - top) / where.height),
                                    .place = place});
    };
    box(where.x, where.y, where.x + where.width, where.y + where.height, 10.0F, DeviceColours::backdrop);
    // In a view wider than high the arm is beside its line; in one that is not, under it.
    const bool stacked = where.width < 1.15F * where.height;
    const float pad = std::max(14.0F, 0.035F * where.width);
    const float left = where.x + pad;
    const float right = stacked ? where.x + where.width - pad : where.x + 0.60F * where.width;
    const float middle = 0.5F * (left + right);
    const float bottom = where.y + where.height - 26.0F;
    const float foot = stacked ? where.y + 0.56F * where.height : bottom; // where the past of the line ends

    // The line of the tip, enlarged: its whole reach across the column.
    const float lineY = where.y + std::max(54.0F, 0.17F * where.height);
    const float perMetre = (right - left) / static_cast<float>(2.0 * arm.reachMetres);
    const auto along = [&](double metres) { return middle + static_cast<float>(std::clamp(metres, -arm.reachMetres, arm.reachMetres)) * perMetre; };
    if (arm.imageMetres > 0.0) {
        box(along(arm.tipMetres - 0.5 * arm.imageMetres), lineY - 13.0F, along(arm.tipMetres + 0.5 * arm.imageMetres), lineY + 13.0F, 3.0F,
            DeviceColours::image);
    }
    line(left, lineY, right, lineY, 1.6F, DeviceColours::line);
    line(left, lineY - 6.0F, left, lineY + 6.0F, 1.6F, DeviceColours::line);
    line(right, lineY - 6.0F, right, lineY + 6.0F, 1.6F, DeviceColours::line);
    line(middle, lineY - 4.0F, middle, lineY + 4.0F, 1.2F, DeviceColours::line);
    // The tissue: a mark every ten millimetres of it, which drifts with it. The cavity is at its origin.
    const int marks = static_cast<int>(std::floor(2.0 * arm.reachMetres / 0.010)) + 1;
    for (int mark = -marks; mark <= marks; ++mark) {
        const double at = arm.tissueMetres + 0.010 * mark;
        if (mark != 0 && std::abs(at) <= arm.reachMetres) {
            line(along(at), lineY + 3.0F, along(at), lineY + 10.0F, 1.4F, DeviceColours::tissue);
        }
    }
    ring(along(arm.tissueMetres), lineY, 11.0F, 2.2F, arm.cut ? DeviceColours::cavity : DeviceColours::cavityBeyond);
    if (arm.seenMetres) {
        const float x = along(*arm.seenMetres);
        line(x - 6.0F, lineY - 6.0F, x + 6.0F, lineY + 6.0F, 2.0F, DeviceColours::seen);
        line(x - 6.0F, lineY + 6.0F, x + 6.0F, lineY - 6.0F, 2.0F, DeviceColours::seen);
    }
    line(along(arm.commandedMetres), lineY - 15.0F, along(arm.commandedMetres), lineY + 15.0F, 2.0F, DeviceColours::commanded);
    disc(along(arm.tipMetres), lineY, 4.5F, DeviceColours::tip);
    words(std::format("the line of the tip, enlarged: {:.0f} mm to each side", arm.reachMetres * 1e3), left, where.y + 6.0F, right, lineY - 20.0F,
          CaptionPlace::Foot);
    const std::string_view looked = arm.looksAtPrediction ? "predicted" : "observed";
    words(std::format("tip {}, asked {}\ncavity {}, {}", millimetres(arm.tipMetres), millimetres(arm.commandedMetres), millimetres(arm.tissueMetres),
                      arm.seenMetres ? std::format("seen at {} in the {} frame", millimetres(*arm.seenMetres), looked)
                                     : arm.unlooked ? std::string{"not looked for yet: no frame is predicted"}
                                     : std::format("not seen in the {} frame{}", looked, arm.tracking.frames > 0 ? std::format("\n{}", whyNotSeen(arm)) : std::string{})),
          left, lineY + 18.0F, right, lineY + 76.0F, CaptionPlace::Inside);

    // The same over time, under the line: the newest moment at the top, one row a moment. The line is enlarged
    // again to the smallest part of the reach that holds where the cavity and the tip were and where the cavity
    // was seen, so that no mark of the past is moved to its edge; two strokes from the line say which part that is.
    const float pastTop = lineY + 78.0F; // under the words, which have four lines when the cavity is not seen
    if (arm.past.size() >= 2 && foot - pastTop >= 40.0F) {
        const std::size_t count = std::min(arm.past.size(), ArmShown::momentsKept);
        const auto moment = [&](std::size_t age) -> const ArmMoment& { return arm.past[arm.past.size() - 1 - age]; };
        double farthest = 0.0;
        for (std::size_t age = 0; age < count; ++age) {
            farthest = std::max({farthest, std::abs(moment(age).tissueMetres), std::abs(moment(age).tipMetres),
                                 std::abs(moment(age).seenMetres.value_or(0.0))});
        }
        double span = arm.reachMetres;
        for (const double part : {0.1, 0.2, 0.4}) {
            if (farthest <= part * arm.reachMetres) {
                span = part * arm.reachMetres;
                break;
            }
        }
        const float perMetrePast = (right - left) / static_cast<float>(2.0 * span);
        const auto alongPast = [&](double metres) { return middle + static_cast<float>(std::clamp(metres, -span, span)) * perMetrePast; };
        const float perMoment = (foot - pastTop) / static_cast<float>(ArmShown::momentsKept - 1);
        const auto down = [&](std::size_t age) { return pastTop + static_cast<float>(age) * perMoment; };
        line(middle, pastTop, middle, foot, 1.0F, DeviceColours::guide);
        if (span < arm.reachMetres) {
            line(along(-span), lineY + 12.0F, left, pastTop, 1.0F, DeviceColours::guide);
            line(along(span), lineY + 12.0F, right, pastTop, 1.0F, DeviceColours::guide);
        }
        // Every moment is drawn: an arm that swings about the cavity from one frame to the next would look steady,
        // or swing at another pace, if some were left out.
        for (std::size_t age = 0; age < count; ++age) {
            const ArmMoment& now = moment(age);
            if (age + 1 < count) {
                const ArmMoment& before = moment(age + 1);
                line(alongPast(now.tissueMetres), down(age), alongPast(before.tissueMetres), down(age + 1), 1.8F, now.cut ? DeviceColours::pastCavity : DeviceColours::pastCavityAway);
                line(alongPast(now.tipMetres), down(age), alongPast(before.tipMetres), down(age + 1), 1.4F, DeviceColours::pastTip);
            }
            if (now.seenMetres) {
                disc(alongPast(*now.seenMetres), down(age), 1.7F, DeviceColours::pastSeen);
            }
        }
        words(std::format("the last {:.1f} s, newest at the top: {:.0f} mm to each side", static_cast<double>(count - 1) * arm.secondsBetween, span * 1e3),
              left, foot, right, foot + 22.0F, CaptionPlace::Foot);
    }

    // The whole arm from above, in a place of its own: its base behind the image plane, its two links, the probe
    // at its wrist as wide as its image, and the cavity under it.
    const float columnLeft = stacked ? left : where.x + 0.64F * where.width;
    const float columnRight = where.x + where.width - pad;
    const float top = stacked ? foot + 34.0F : where.y + 14.0F;
    const bool elbowToTheRight = arm.joints.elbow[0] >= 0.0;
    constexpr float acrossMetres = 0.45F; // from past the image plane to behind the base
    constexpr float alongMetres = 0.36F;  // from past the line of the tip to past the elbow
    const float scale = std::min((columnRight - columnLeft) / alongMetres, (bottom - top) / acrossMetres);
    // The origin of the line of the tip is a quarter of the way in from the side the elbow is not on.
    const float origin = 0.5F * (columnLeft + columnRight) + (elbowToTheRight ? -0.09F : 0.09F) * scale;
    const float planeY = 0.5F * (top + bottom) - 0.175F * scale; // the image plane is near the top; the base below it
    const auto seen = [&](const std::array<double, 2>& joint) {
        return std::array<float, 2>{origin + static_cast<float>(joint[0]) * scale, planeY - static_cast<float>(joint[1]) * scale};
    };
    const auto shoulder = seen(arm.joints.shoulder);
    const auto elbow = seen(arm.joints.elbow);
    const auto wrist = seen(arm.joints.wrist);
    line(origin - static_cast<float>(arm.reachMetres) * scale, planeY, origin + static_cast<float>(arm.reachMetres) * scale, planeY, 1.4F,
         DeviceColours::line);
    box(shoulder[0] - 0.040F * scale, shoulder[1] - 0.025F * scale, shoulder[0] + 0.040F * scale, shoulder[1] + 0.030F * scale, 3.0F,
        DeviceColours::body);
    line(shoulder[0], shoulder[1], elbow[0], elbow[1], std::max(3.0F, 0.030F * scale), DeviceColours::stroke);
    line(elbow[0], elbow[1], wrist[0], wrist[1], std::max(2.5F, 0.024F * scale), DeviceColours::stroke);
    disc(shoulder[0], shoulder[1], std::max(3.0F, 0.020F * scale), DeviceColours::body);
    disc(elbow[0], elbow[1], std::max(2.5F, 0.016F * scale), DeviceColours::body);
    const float probe = 0.5F * static_cast<float>(arm.imageMetres > 0.0 ? arm.imageMetres : 0.040) * scale;
    box(wrist[0] - probe, wrist[1] - 0.012F * scale, wrist[0] + probe, wrist[1] + 0.012F * scale, 2.0F, DeviceColours::tip);
    disc(origin + static_cast<float>(std::clamp(arm.tissueMetres, -arm.reachMetres, arm.reachMetres)) * scale, planeY - 0.030F * scale, 3.0F,
         arm.cut ? DeviceColours::cavity : DeviceColours::cavityBeyond);
    words("the arm, seen from above", columnLeft, bottom, columnRight, where.y + where.height - 4.0F, CaptionPlace::Foot);

    drawing.rows = armRows(arm, "on the enlarged line: blue ring, where the cavity is, faint while the image cuts none of it; green cross, where the guidance saw it; amber stroke, "
                                           "where the tip was asked to be; white dot, where the tip is; pale band, what the image covers; brown marks, "
                                           "the tissue every 10 mm. Under the line, the same over time, enlarged again to the part of the line the two "
                                           "faint strokes come from: blue the cavity, white the tip, green where the cavity was seen");
    return drawing;
}

/// "3.2 MiB"
[[nodiscard]] std::string sizeInWords(std::uint64_t bytes) {
    const double value = static_cast<double>(bytes);
    return bytes >= (1ULL << 30U)   ? std::format("{:.1f} GiB", value / static_cast<double>(1ULL << 30U))
           : bytes >= (1ULL << 20U) ? std::format("{:.1f} MiB", value / static_cast<double>(1ULL << 20U))
           : bytes >= (1ULL << 10U) ? std::format("{:.1f} KiB", value / static_cast<double>(1ULL << 10U))
                                    : std::format("{} B", bytes);
}

/// How long a recorder can go on in the room it has, at the rate of its source, or nothing when
/// something of that is not known.
[[nodiscard]] std::optional<std::string> timeLeft(const RecorderShown& recorder) {
    if (!recorder.room || recorder.bytesOfAFrame == 0 || !(recorder.framesPerSecond > 0.0)) {
        return std::nullopt;
    }
    if (recorder.is != RecorderIs::Writing) {
        return std::nullopt;
    }
    const double seconds = static_cast<double>(*recorder.room / recorder.bytesOfAFrame) / recorder.framesPerSecond;
    return seconds >= 7200.0 ? std::format("{:.0f} hours", std::floor(seconds / 3600.0)) : seconds >= 120.0 ? std::format("{:.0f} minutes", std::floor(seconds / 60.0)) : std::format("{:.0f} seconds", std::floor(seconds));
}

/// The lines of the recorder: what it writes, where, and what the recording will say.
[[nodiscard]] std::vector<std::pair<std::string, std::string>> recorderRows(const RecorderShown& recorder) {
    std::vector<std::pair<std::string, std::string>> rows;
    if (recorder.is == RecorderIs::Waiting) {
        rows.emplace_back("Recorder", "writes nothing: the window has a control that starts it");
        rows.emplace_back("File", std::format("{}, or the first of its numbered names that is free", recorder.file.string()));
        rows.emplace_back("Room left", recorder.room ? std::format("{} left to this program where the file goes", sizeInWords(*recorder.room)) : std::string{"the storage of the file does not say"});
        return rows;
    }
    rows.emplace_back("File", recorder.file.string());
    if (recorder.is == RecorderIs::Ended) {
        rows.emplace_back("Written", std::format("{} frames, {}: the recording is over and its file is closed", recorder.frames, sizeInWords(recorder.bytes)));
    } else {
        rows.emplace_back("Written", std::format("{} frames, {} given to the file since it was started; a recording that is not over may miss its last frames", recorder.frames, sizeInWords(recorder.bytes)));
    }
    if (recorder.bytesOfAFrame > 0) {
        rows.emplace_back("A frame", std::format("{}: its number, its time, its action and its pixels, in 32-bit floats", sizeInWords(recorder.bytesOfAFrame)));
    }
    rows.emplace_back("Actions", recorder.withActions ? "each frame is written with how far the probe had moved to come to it" : "none: nothing tells this session how its probe moves, and the recording says so");
    rows.emplace_back("Its data", std::format("{}: the recording keeps it, and says that it is replayed when it is read back", toString(recorder.origin)));
    const auto left = timeLeft(recorder);
    rows.emplace_back("Room left", !recorder.room ? std::string{"the storage of the file does not say"}
                                                  : std::format("{} left to this program where the file is{}", sizeInWords(*recorder.room), left ? std::format(": {} more at {:g} frames a second", *left, recorder.framesPerSecond) : ""));
    return rows;
}

/// The view of the recorder in an area of a scene. On the left, a cassette that the frames enter,
/// with dots on the way while `moves`; then the last frames written, one box each, the newest on
/// the left where they enter, each with a stroke where its action puts it when the recording keeps
/// actions, the largest of those shown at the edge of a box; under them, a bar of what the file
/// holds in the room it had. The view says what it cannot draw.
[[nodiscard]] DeviceDrawing drawRecorder(Area where, const RecorderShown& recorder, bool moves, double seconds) {
    using Shape = compute::VulkanBackend::Shape;
    DeviceDrawing drawing;
    drawing.rows = recorderRows(recorder);
    if (where.width <= 0.0F || where.height <= 0.0F) {
        return drawing;
    }
    std::vector<Shape>& shapes = drawing.shapes;
    shapes.push_back({.x0 = where.x, .y0 = where.y, .x1 = where.x + where.width, .y1 = where.y + where.height, .radius = 10.0F, .colour = DeviceColours::backdrop});
    const auto words = [&](std::string text, float left, float top, float right, float bottom, CaptionPlace place) {
        drawing.captions.push_back({.text = std::move(text),
                                    .x = static_cast<double>((left - where.x) / where.width),
                                    .y = static_cast<double>((top - where.y) / where.height),
                                    .width = static_cast<double>((right - left) / where.width),
                                    .height = static_cast<double>((bottom - top) / where.height),
                                    .place = place});
    };
    if (where.width < 360.0F || where.height < 190.0F) {
        words("this view is too small for the recorder: enlarge it", where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F, where.y + where.height - 8.0F, CaptionPlace::Inside);
        return drawing;
    }
    const float pad = 16.0F;
    const float middle = where.y + 0.36F * where.height;
    const float size = std::min(0.13F * where.width, 0.20F * where.height);
    // The way in, and the cassette.
    const float cassette = where.x + pad + 34.0F;
    const float wide = 1.5F * size;
    shapes.push_back({.kind = Shape::Kind::Line, .x0 = where.x + pad, .y0 = middle, .x1 = cassette - 4.0F, .y1 = middle, .radius = 1.2F, .colour = DeviceColours::link});
    if (moves && recorder.is == RecorderIs::Writing) {
        const float phase = static_cast<float>(seconds * 0.8 - std::floor(seconds * 0.8));
        for (int dot = 0; dot < 2; ++dot) {
            const float at = where.x + pad + (cassette - 4.0F - where.x - pad) * (static_cast<float>(dot) + phase) / 2.0F;
            shapes.push_back({.x0 = at - 2.6F, .y0 = middle - 2.6F, .x1 = at + 2.6F, .y1 = middle + 2.6F, .radius = 2.6F, .colour = DeviceColours::moving});
        }
    }
    shapes.push_back({.x0 = cassette, .y0 = middle - 0.5F * size, .x1 = cassette + wide, .y1 = middle + 0.5F * size, .radius = 6.0F, .outline = 1.8F, .colour = DeviceColours::stroke});
    for (const float reel : {0.30F, 0.70F}) {
        const float x = cassette + reel * wide;
        const float radius = 0.17F * size;
        shapes.push_back({.x0 = x - radius, .y0 = middle - radius, .x1 = x + radius, .y1 = middle + radius, .radius = radius, .outline = 1.6F, .colour = DeviceColours::stroke});
    }
    words(recorder.is == RecorderIs::Waiting ? std::format("nothing is written\nthe control that records writes {}", recorder.file.filename().string())
                                             : std::format("{}\n{} frames, {}{}", recorder.file.filename().string(), recorder.frames, sizeInWords(recorder.bytes), recorder.is == RecorderIs::Ended ? ": over, its file is closed" : ""),
          where.x + pad, where.y + 6.0F, where.x + where.width - pad, where.y + 36.0F, CaptionPlace::Inside);
    // The last frames written, the newest where they enter.
    const float strip = cassette + wide + 14.0F;
    const float cell = (where.x + where.width - pad - strip) / static_cast<float>(RecorderShown::framesKept);
    const float half = std::min(0.5F * size, 0.9F * cell);
    double largest = 0.0;
    for (const FrameWritten& frame : recorder.past) {
        largest = std::max(largest, std::abs(frame.movedMetres.value_or(0.0)));
    }
    for (std::size_t i = 0; i < recorder.past.size() && i < RecorderShown::framesKept; ++i) {
        const FrameWritten& frame = recorder.past[recorder.past.size() - 1 - i];
        const float left = strip + static_cast<float>(i) * cell + 2.0F;
        const float right = left + cell - 4.0F;
        shapes.push_back({.x0 = left, .y0 = middle - half, .x1 = right, .y1 = middle + half, .radius = 2.0F, .outline = 1.4F, .colour = i == 0 ? DeviceColours::stroke : DeviceColours::line});
        if (frame.movedMetres) {
            const float reach = 0.5F * (right - left) - 3.0F;
            const float x = 0.5F * (left + right) + (largest > 0.0 ? static_cast<float>(*frame.movedMetres / largest) : 0.0F) * reach;
            shapes.push_back({.kind = Shape::Kind::Line, .x0 = x, .y0 = middle - half + 4.0F, .x1 = x, .y1 = middle + half - 4.0F, .radius = 1.2F, .colour = DeviceColours::commanded});
        }
    }
    const float under = middle + std::max(half, 0.5F * size) + 6.0F;
    words(recorder.past.empty() ? std::string{"no frame written yet"}
                                : std::format("the last {} written, from frame {} back to frame {}{}", recorder.past.size(), recorder.past.back().sequence, recorder.past.front().sequence,
                                              !recorder.withActions ? std::string{"\nno action is written with them"}
                                              : largest > 0.0       ? std::format("\namber: how far the probe had moved, {:.2f} mm at the edge of a box", largest * 1e3)
                                                                    : std::string{"\namber: how far the probe had moved, nowhere here"}),
          strip, under, where.x + where.width - pad, under + 44.0F, CaptionPlace::Inside);
    // What the file holds in the room it had.
    const float barTop = where.y + where.height - 26.0F;
    const float left = where.x + pad;
    const float right = where.x + where.width - pad;
    if (recorder.room) {
        const double whole = static_cast<double>(recorder.bytes) + static_cast<double>(*recorder.room);
        shapes.push_back({.x0 = left, .y0 = barTop, .x1 = right, .y1 = barTop + 10.0F, .radius = 2.0F, .outline = 1.2F, .colour = DeviceColours::line});
        shapes.push_back({.x0 = left, .y0 = barTop, .x1 = left + (whole > 0.0 ? static_cast<float>(static_cast<double>(recorder.bytes) / whole) : 0.0F) * (right - left), .y1 = barTop + 10.0F, .colour = DeviceColours::commanded});
        const auto time = timeLeft(recorder);
        words(std::format("{} left where the file is{}", sizeInWords(*recorder.room), time ? std::format(", room for {} more", *time) : ""), left, barTop - 20.0F, right, barTop - 4.0F, CaptionPlace::Inside);
    } else {
        words("the storage of the file does not say what is left", left, barTop - 20.0F, right, barTop - 4.0F, CaptionPlace::Inside);
    }
    return drawing;
}

/// What stands in the first window for a device that was taken out into a window of its own: a
/// frame where its view was, and the link that still joins it to the machine, towards `towardsX`,
/// with dots on it while `moves`. `seconds` moves the dots. `overImages` is whether it is drawn
/// over the images of a scene, in a view that floats: it then has a ground of its own.
[[nodiscard]] DeviceDrawing drawTakenOut(Area where, std::string_view device, std::string_view stillJoined, float towardsX, bool moves, double seconds,
                                         bool overImages = false) {
    using Shape = compute::VulkanBackend::Shape;
    DeviceDrawing drawing;
    if (where.width < 80.0F || where.height < 80.0F) {
        return drawing;
    }
    std::vector<Shape>& shapes = drawing.shapes;
    if (overImages) {
        shapes.push_back({.x0 = where.x, .y0 = where.y, .x1 = where.x + where.width, .y1 = where.y + where.height, .radius = 10.0F,
                          .colour = DeviceColours::backdrop});
    }
    const float inset = 0.5F * std::max(0.0F, where.height - std::min(where.height, where.width));
    const float top = where.y + inset;
    const float bottom = where.y + where.height - inset;
    shapes.push_back({.x0 = where.x + 4.0F, .y0 = top + 4.0F, .x1 = where.x + where.width - 4.0F, .y1 = bottom - 4.0F, .radius = 12.0F, .outline = 1.6F,
                      .colour = DeviceColours::line});
    // A socket where the device was plugged, and its link to the machine.
    const float y = 0.5F * (top + bottom);
    const float x = where.x + 0.5F * where.width;
    const float radius = std::min(26.0F, 0.12F * where.width);
    shapes.push_back({.x0 = x - radius, .y0 = y - radius, .x1 = x + radius, .y1 = y + radius, .radius = radius, .outline = 2.0F, .colour = DeviceColours::stroke});
    shapes.push_back({.x0 = x - 0.35F * radius, .y0 = y - 0.35F * radius, .x1 = x + 0.35F * radius, .y1 = y + 0.35F * radius, .radius = 0.35F * radius,
                      .colour = DeviceColours::stroke});
    const float from = x + (towardsX >= x ? radius + 6.0F : -radius - 6.0F);
    shapes.push_back({.kind = Shape::Kind::Line, .x0 = from, .y0 = y, .x1 = towardsX, .y1 = y, .radius = 1.2F, .colour = DeviceColours::link});
    if (moves) {
        const float phase = static_cast<float>(seconds * 0.8 - std::floor(seconds * 0.8));
        for (int dot = 0; dot < 3; ++dot) {
            const float along = (static_cast<float>(dot) + phase) / 3.0F;
            const float at = from + (towardsX - from) * along;
            shapes.push_back({.x0 = at - 2.6F, .y0 = y - 2.6F, .x1 = at + 2.6F, .y1 = y + 2.6F, .radius = 2.6F, .colour = DeviceColours::moving});
        }
    }
    drawing.captions.push_back({.text = std::format("{}, taken out\nit is in a window of its own\n{}", device, stillJoined),
                                .x = static_cast<double>(4.0F / where.width),
                                .y = static_cast<double>((y + radius + 10.0F - where.y) / where.height),
                                .width = static_cast<double>((where.width - 8.0F) / where.width),
                                .height = static_cast<double>(std::max(1.0F, bottom - 6.0F - (y + radius + 10.0F)) / where.height),
                                .place = CaptionPlace::Inside});
    return drawing;
}

} // namespace worldbolt::app
