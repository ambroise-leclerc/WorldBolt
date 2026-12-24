// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the devices of an experiment, as a window shows them (ADR-017, point 5). A source or a
//       sink is a device: it has a view of its own, which can be taken out of the first window
//       into a window of its own. This module draws the view of the simulated arm, seen from
//       above, and what stands in the first window for a device that was taken out: its picture,
//       and the link that still joins it to the machine.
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

/// The simulated arm at the last step of a session.
struct ArmShown {
    std::string simulator;        ///< What simulates it.
    ArmJoints joints{};           ///< Its joints, seen from above.
    double tipMetres{0.0};        ///< Where its tip is along its line, from its resting place.
    double commandedMetres{0.0};  ///< Where it was last asked to be.
    double outOfPlaneMetres{0.0}; ///< How far its tip is from its line.
    double tissueMetres{0.0};     ///< Where the tissue, and the cavity in it, has drifted to along the line.
    double reachMetres{0.0};      ///< How far to each side the tip may be commanded.
    GuidanceStatistics tracking{}; ///< How well the cavity was kept under the tip so far.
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
    static constexpr std::uint32_t commanded = 0xFFF2CC60U; ///< Where the tip was asked to be: amber.
    static constexpr std::uint32_t tip = 0xFFFFFFFFU;       ///< Where the tip is: white.
    static constexpr std::uint32_t link = 0xFF7D8894U;      ///< The link of a device that was taken out.
    static constexpr std::uint32_t moving = 0xFFFFFFFFU;
};

/// "+1.2 mm"
[[nodiscard]] std::string millimetres(double metres) { return std::format("{:+.1f} mm", metres * 1e3); }

/// The arm in `where`: along the top, the line of its tip enlarged, with where the cavity is,
/// where the tip was asked to be and where it is; under it, the whole arm seen from above, at its
/// own scale, on which those few millimetres could not be told apart.
[[nodiscard]] DeviceDrawing drawArm(Area where, const ArmShown& arm) {
    using Shape = compute::VulkanBackend::Shape;
    DeviceDrawing drawing;
    if (where.width < 260.0F || where.height < 200.0F || arm.reachMetres <= 0.0) {
        return drawing; // too small for the arm to be told from its line
    }
    std::vector<Shape>& shapes = drawing.shapes;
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
    const float pad = 0.06F * where.width;
    const float left = where.x + pad;
    const float right = where.x + where.width - pad;
    const float middle = 0.5F * (left + right);

    // The line of the tip, enlarged: its whole reach across the view.
    const float lineY = where.y + 0.25F * where.height;
    const float perMetre = (right - left) / static_cast<float>(2.0 * arm.reachMetres);
    const auto along = [&](double metres) { return middle + static_cast<float>(std::clamp(metres, -arm.reachMetres, arm.reachMetres)) * perMetre; };
    line(left, lineY, right, lineY, 1.6F, DeviceColours::line);
    line(left, lineY - 6.0F, left, lineY + 6.0F, 1.6F, DeviceColours::line);
    line(right, lineY - 6.0F, right, lineY + 6.0F, 1.6F, DeviceColours::line);
    line(middle, lineY - 4.0F, middle, lineY + 4.0F, 1.2F, DeviceColours::line);
    ring(along(arm.tissueMetres), lineY, 11.0F, 2.2F, DeviceColours::cavity);
    line(along(arm.commandedMetres), lineY - 15.0F, along(arm.commandedMetres), lineY + 15.0F, 2.0F, DeviceColours::commanded);
    disc(along(arm.tipMetres), lineY, 4.5F, DeviceColours::tip);
    words(std::format("the line of the tip, enlarged: {:.0f} mm to each side", arm.reachMetres * 1e3), left, where.y + 6.0F, right, lineY - 20.0F,
          CaptionPlace::Foot);
    words(std::format("tip {}, asked {}\ncavity {}: {:.1f} mm from the tip", millimetres(arm.tipMetres), millimetres(arm.commandedMetres),
                      millimetres(arm.tissueMetres), std::abs(arm.tissueMetres - arm.tipMetres) * 1e3),
          left, lineY + 18.0F, right, lineY + 54.0F, CaptionPlace::Inside);

    // The whole arm from above: its base behind the image plane, its two links, its wrist over the tip.
    const float top = lineY + 62.0F;
    const float bottom = where.y + where.height - 30.0F;
    const float acrossMetres = 0.44F; // from behind the base to past the image plane
    const float scale = std::min((right - left) / 0.62F, (bottom - top) / acrossMetres);
    const float planeY = top + 0.05F * scale; // the image plane is near the top; the base below it
    const auto seen = [&](const std::array<double, 2>& joint) {
        return std::array<float, 2>{middle + static_cast<float>(joint[0]) * scale, planeY - static_cast<float>(joint[1]) * scale};
    };
    const auto shoulder = seen(arm.joints.shoulder);
    const auto elbow = seen(arm.joints.elbow);
    const auto wrist = seen(arm.joints.wrist);
    line(middle - static_cast<float>(arm.reachMetres) * scale, planeY, middle + static_cast<float>(arm.reachMetres) * scale, planeY, 1.4F,
         DeviceColours::line);
    box(shoulder[0] - 0.040F * scale, shoulder[1] - 0.025F * scale, shoulder[0] + 0.040F * scale, shoulder[1] + 0.030F * scale, 3.0F,
        DeviceColours::body);
    line(shoulder[0], shoulder[1], elbow[0], elbow[1], std::max(3.0F, 0.030F * scale), DeviceColours::stroke);
    line(elbow[0], elbow[1], wrist[0], wrist[1], std::max(2.5F, 0.024F * scale), DeviceColours::stroke);
    disc(shoulder[0], shoulder[1], std::max(3.0F, 0.020F * scale), DeviceColours::body);
    disc(elbow[0], elbow[1], std::max(2.5F, 0.016F * scale), DeviceColours::body);
    box(wrist[0] - 0.030F * scale, wrist[1] - 0.012F * scale, wrist[0] + 0.030F * scale, wrist[1] + 0.012F * scale, 2.0F, DeviceColours::tip);
    words("the arm, seen from above", left, bottom, right, where.y + where.height - 6.0F, CaptionPlace::Foot);

    drawing.rows.emplace_back("Arm", std::format("{} (simulated: nothing real is moved)", arm.simulator));
    drawing.rows.emplace_back("Tip", std::format("{} along its line, asked {}, {} off its line", millimetres(arm.tipMetres),
                                                 millimetres(arm.commandedMetres), millimetres(arm.outOfPlaneMetres)));
    if (arm.tracking.frames > 0) {
        drawing.rows.emplace_back("Tracking",
                                  std::format("cavity off centre by {:.2f} mm on average, {:.2f} mm at worst; found in {} of {} frames",
                                              arm.tracking.meanAbsoluteOffsetMetres * 1e3, arm.tracking.worstAbsoluteOffsetMetres * 1e3,
                                              arm.tracking.guided, arm.tracking.frames));
    }
    if (!arm.failure.empty()) {
        drawing.rows.emplace_back("Simulation", std::format("failed: {}: from then on its figures mean nothing", arm.failure));
    }
    drawing.rows.emplace_back("The marks", "on the enlarged line: blue ring, where the cavity is; amber stroke, where the tip was asked to be; "
                                           "white dot, where the tip is");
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
