// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the devices of an experiment, as a window shows them (ADR-017, point 5). A source or a
//       sink is a device: it has a view of its own, which can be taken out of the first window
//       into a window of its own. This module draws the view of the simulated arm: the line of
//       its tip with the tissue, the cavity and where the guidance saw it, now and over the last
//       moments, and the arm seen from above; and what stands in the first window for a device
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
    static constexpr std::uint32_t commanded = 0xFFF2CC60U; ///< Where the tip was asked to be: amber.
    static constexpr std::uint32_t tip = 0xFFFFFFFFU;       ///< Where the tip is: white.
    static constexpr std::uint32_t image = 0x38E6EDF3U;     ///< What the image covers of the line: a pale band.
    static constexpr std::uint32_t tissue = 0xFFB08968U;    ///< The marks of the tissue, which drift with it.
    static constexpr std::uint32_t pastCavity = 0xD058A6FFU; ///< Over time: where the cavity was.
    static constexpr std::uint32_t pastTip = 0xD0FFFFFFU;    ///< Over time: where the tip was.
    static constexpr std::uint32_t pastSeen = 0xF056D364U;   ///< Over time: where the cavity was seen.
    static constexpr std::uint32_t guide = 0x506A7A8AU;      ///< The middle of the line, drawn down through its past.
    static constexpr std::uint32_t link = 0xFF7D8894U;      ///< The link of a device that was taken out.
    static constexpr std::uint32_t moving = 0xFFFFFFFFU;
};

/// "+1.2 mm"
[[nodiscard]] std::string millimetres(double metres) { return std::format("{:+.1f} mm", metres * 1e3); }

/// The arm in `where`. To the left, the line of its tip enlarged to its whole reach: the tissue
/// as marks that drift with it, what the image covers, where the cavity is, where the guidance
/// saw it, where the tip was asked to be and where it is; under the line, the same over the last
/// moments, the newest at the top, so that what was estimated can be compared with the truth and
/// the delay of the arm be seen. To the right, the whole arm seen from above, at its own scale, on
/// which those few millimetres could not be told apart.
[[nodiscard]] DeviceDrawing drawArm(Area where, const ArmShown& arm) {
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
    ring(along(arm.tissueMetres), lineY, 11.0F, 2.2F, DeviceColours::cavity);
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
                                     : std::format("not seen in the {} frame", looked)),
          left, lineY + 18.0F, right, lineY + 54.0F, CaptionPlace::Inside);

    // The same over time, under the line: the newest moment at the top, one row a moment. The line is enlarged
    // again to the smallest part of the reach that holds where the cavity and the tip were and where the cavity
    // was seen, so that no mark of the past is moved to its edge; two strokes from the line say which part that is.
    const float pastTop = lineY + 64.0F;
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
                line(alongPast(now.tissueMetres), down(age), alongPast(before.tissueMetres), down(age + 1), 1.8F, DeviceColours::pastCavity);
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
         DeviceColours::cavity);
    words("the arm, seen from above", columnLeft, bottom, columnRight, where.y + where.height - 4.0F, CaptionPlace::Foot);

    drawing.rows.emplace_back("Arm", std::format("{} (simulated: nothing real is moved)", arm.simulator));
    drawing.rows.emplace_back("Tip", std::format("{} along its line, asked {}, {} off its line", millimetres(arm.tipMetres),
                                                 millimetres(arm.commandedMetres), millimetres(arm.outOfPlaneMetres)));
    drawing.rows.emplace_back("Cavity", std::format("{} along the line, {:.1f} mm from the tip: the truth of the simulation; {}", millimetres(arm.tissueMetres),
                                                    std::abs(arm.tissueMetres - arm.tipMetres) * 1e3,
                                                    arm.seenMetres ? std::format("seen at {}, {:.1f} mm from where it is", millimetres(*arm.seenMetres),
                                                                                 std::abs(*arm.seenMetres - arm.tissueMetres) * 1e3)
                                                                   : std::string{"not seen in the last frame"}));
    drawing.rows.emplace_back("Guidance",
                              std::format("{} in the {}{}", arm.guided ? "commands the arm from where it sees the cavity" : "none: the arm is left where it is, and the cavity is only looked for",
                                          arm.looksAtPrediction ? "frame the model predicted, before it was acquired" : "frame that was just acquired",
                                          arm.imageMetres > 0.0 ? std::format("; the image covers {:.0f} mm of the line", arm.imageMetres * 1e3) : std::string{}));
    if (arm.tracking.frames > 0) {
        drawing.rows.emplace_back("Tracking",
                                  std::format("cavity off centre by {:.2f} mm on average, {:.2f} mm at worst; found in {} of {} frames{}",
                                              arm.tracking.meanAbsoluteOffsetMetres * 1e3, arm.tracking.worstAbsoluteOffsetMetres * 1e3,
                                              arm.tracking.guided, arm.tracking.frames,
                                              arm.tracking.guided > 0 ? std::format(", and seen {:.2f} mm from where it was on average",
                                                                                    arm.tracking.meanAbsoluteEstimateErrorMetres * 1e3)
                                                                      : std::string{}));
    }
    if (!arm.failure.empty()) {
        drawing.rows.emplace_back("Simulation", std::format("failed: {}: from then on its figures mean nothing", arm.failure));
    }
    drawing.rows.emplace_back("The marks", "on the enlarged line: blue ring, where the cavity is; green cross, where the guidance saw it; amber stroke, "
                                           "where the tip was asked to be; white dot, where the tip is; pale band, what the image covers; brown marks, "
                                           "the tissue every 10 mm. Under the line, the same over time, enlarged again to the part of the line the two "
                                           "faint strokes come from: blue the cavity, white the tip, green where the cavity was seen");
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
