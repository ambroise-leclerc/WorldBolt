// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the views of the devices of an experiment: the simulated arm drawn from a
//       pose whose every figure is chosen, what stands for a device that was taken out of the
//       first window, and what the conductor of a session keeps of its arm.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.robot;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.conductor;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using Shape = compute::VulkanBackend::Shape;

constexpr Area area{0.0F, 0.0F, 620.0F, 400.0F};

std::vector<Shape> coloured(const DeviceDrawing& drawing, std::uint32_t colour) {
    std::vector<Shape> found;
    std::ranges::copy_if(drawing.shapes, std::back_inserter(found), [&](const Shape& shape) { return shape.colour == colour; });
    return found;
}

float middleOf(const Shape& shape) { return 0.5F * (shape.x0 + shape.x1); }

std::string wordsOf(const DeviceDrawing& drawing, std::string_view start) {
    const auto found = std::ranges::find_if(drawing.captions, [&](const Caption& caption) { return caption.text.starts_with(start); });
    return found != drawing.captions.end() ? found->text : std::string{};
}

std::string rowOf(const DeviceDrawing& drawing, std::string_view label) {
    const auto found = std::ranges::find(drawing.rows, label, &std::pair<std::string, std::string>::first);
    return found != drawing.rows.end() ? found->second : std::string{};
}

/// An arm whose every figure is chosen: at rest in shape, its tip 10 mm along its line, asked at
/// 20 mm, the cavity at -25 mm, with a reach of 50 mm.
ArmShown chosenArm() {
    ArmShown arm;
    arm.simulator = "a test simulator";
    arm.joints = {.shoulder = {0.0, -0.35}, .elbow = {0.20, -0.20}, .wrist = {0.01, 0.0}};
    arm.tipMetres = 0.010;
    arm.commandedMetres = 0.020;
    arm.outOfPlaneMetres = 0.0005;
    arm.tissueMetres = -0.025;
    arm.reachMetres = 0.050;
    arm.tracking = {.frames = 40, .guided = 38, .meanAbsoluteOffsetMetres = 0.0003, .worstAbsoluteOffsetMetres = 0.0011};
    return arm;
}

const speclab::Register drawsTheArm{"The simulated arm is drawn from what its simulation says", "app,unit", [] {
    return speclab::Test("APP-DEVICE-001")
        .Then("on its enlarged line the cavity, the place asked and the tip are where their millimetres put them, and the arm is drawn from its joints", [] {
            const ArmShown arm = chosenArm();
            const DeviceDrawing drawing = drawArm(area, arm);
            // The enlarged line: the longest line of its colour, the whole reach from one end to the other.
            const auto lines = coloured(drawing, DeviceColours::line);
            const Shape axis = *std::ranges::max_element(lines, {}, [](const Shape& line) { return std::abs(line.x1 - line.x0); });
            const float perMillimetre = (axis.x1 - axis.x0) / 100.0F;
            const float centre = 0.5F * (axis.x0 + axis.x1);
            const auto cavity = coloured(drawing, DeviceColours::cavity);
            const auto asked = coloured(drawing, DeviceColours::commanded);
            Assertions::require(cavity.size() == 1 && asked.size() == 1, "one mark for the cavity and one for the place asked");
            Assertions::assertTrue(std::abs(middleOf(cavity[0]) - (centre - 25.0F * perMillimetre)) < 0.01F, "the cavity is 25 mm to the left of the middle");
            Assertions::assertTrue(std::abs(middleOf(asked[0]) - (centre + 20.0F * perMillimetre)) < 0.01F, "the place asked is 20 mm to the right");
            // The tip is the white dot on the line; the wrist of the arm drawn below is white too, and is not on it.
            const auto white = coloured(drawing, DeviceColours::tip);
            const auto tip = std::ranges::find_if(white, [&](const Shape& shape) { return std::abs(0.5F * (shape.y0 + shape.y1) - axis.y0) < 0.01F; });
            Assertions::require(tip != white.end(), "the tip is on its line");
            Assertions::assertTrue(std::abs(middleOf(*tip) - (centre + 10.0F * perMillimetre)) < 0.01F, "the tip is 10 mm to the right");
            Assertions::assertTrue(wordsOf(drawing, "tip ") == "tip +10.0 mm, asked +20.0 mm\ncavity -25.0 mm: 35.0 mm from the tip", "the words say the same millimetres");
            Assertions::assertTrue(wordsOf(drawing, "the line of the tip") == "the line of the tip, enlarged: 50 mm to each side", "the enlargement is said");

            // The arm from above: its two links are the two thickest lines of the colour of a stroke, joined at the elbow.
            auto links = coloured(drawing, DeviceColours::stroke);
            std::erase_if(links, [](const Shape& shape) { return shape.kind != Shape::Kind::Line; });
            Assertions::require(links.size() == 2, "the arm has two links, not {}", links.size());
            Assertions::assertTrue(links[0].x1 == links[1].x0 && links[0].y1 == links[1].y0, "the upper arm ends where the forearm starts");
            const float scale = std::hypot(links[0].x1 - links[0].x0, links[0].y1 - links[0].y0) / static_cast<float>(std::hypot(0.20, 0.15));
            Assertions::assertTrue(std::abs(std::hypot(links[1].x1 - links[1].x0, links[1].y1 - links[1].y0) / static_cast<float>(std::hypot(0.19, 0.20)) - scale) <
                                       1e-3F * scale,
                                   "both links are drawn at one scale");
            Assertions::assertTrue(links[0].y0 > links[1].y1, "the base is below the wrist: behind the image plane");
            Assertions::assertTrue(wordsOf(drawing, "the arm, seen from above") == "the arm, seen from above", "what is drawn is said");

            Assertions::assertTrue(rowOf(drawing, "Arm") == "a test simulator (simulated: nothing real is moved)", "the arm says that it is simulated");
            Assertions::assertTrue(rowOf(drawing, "Tip") == "+10.0 mm along its line, asked +20.0 mm, +0.5 mm off its line", "the row has what the picture cannot");
            Assertions::assertTrue(rowOf(drawing, "Tracking") == "cavity off centre by 0.30 mm on average, 1.10 mm at worst; found in 38 of 40 frames",
                                   "how well the cavity was kept is the guidance's own figures");
            Assertions::assertTrue(!rowOf(drawing, "The marks").empty() && rowOf(drawing, "Simulation").empty(), "the marks are explained, and nothing failed");
            for (const Caption& caption : drawing.captions) {
                Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 && caption.y + caption.height <= 1.0,
                                       std::format("the words '{}' are in the view", caption.text.substr(0, 20)));
            }
        })
        .Then("a mark beyond the reach stays at the end of the line, a failed simulation says so, and a view too small is left empty", [] {
            ArmShown arm = chosenArm();
            arm.tissueMetres = 0.2;
            arm.failure = "io: the simulation of the arm became unstable";
            const DeviceDrawing drawing = drawArm(area, arm);
            const auto lines = coloured(drawing, DeviceColours::line);
            const Shape axis = *std::ranges::max_element(lines, {}, [](const Shape& line) { return std::abs(line.x1 - line.x0); });
            Assertions::assertTrue(std::abs(middleOf(coloured(drawing, DeviceColours::cavity)[0]) - axis.x1) < 0.01F, "a cavity beyond the reach is drawn at the end");
            Assertions::assertTrue(wordsOf(drawing, "tip ").contains("cavity +200.0 mm"), "and its words keep its true place");
            Assertions::assertTrue(rowOf(drawing, "Simulation") == "failed: io: the simulation of the arm became unstable: from then on its figures mean nothing",
                                   "a simulation that failed says that its figures mean nothing");
            Assertions::assertTrue(drawArm({0.0F, 0.0F, 200.0F, 150.0F}, arm).shapes.empty(), "a view too small is left empty");
            arm.reachMetres = 0.0;
            Assertions::assertTrue(drawArm(area, arm).shapes.empty(), "an arm without a reach has no line to draw");
        })
        .Execute();
}};

const speclab::Register standsForADevice{"A device taken out of the first window leaves its link there", "app,unit", [] {
    return speclab::Test("APP-DEVICE-002")
        .Then("where its view was there is a frame, a socket and a link towards the machine, with dots while the session runs, and words that say where the device is", [] {
            const Area place{8.0F, 8.0F, 400.0F, 700.0F};
            const DeviceDrawing still = drawTakenOut(place, "the source", "the session takes no frame now", 420.0F, false, 0.0);
            const auto link = coloured(still, DeviceColours::link);
            Assertions::require(link.size() == 1 && link[0].kind == Shape::Kind::Line, "one link is drawn");
            Assertions::assertTrue(link[0].x1 == 420.0F && link[0].x0 > place.x + 0.5F * place.width && link[0].y0 == link[0].y1,
                                   "it goes straight from the socket to where the machine is");
            Assertions::assertTrue(coloured(still, DeviceColours::moving).empty(), "nothing moves on it while the session does not run");
            Assertions::assertTrue(coloured(still, DeviceColours::backdrop).empty(), "in the place of an image it needs no ground");
            Assertions::require(still.captions.size() == 1 && still.captions[0].text == "the source, taken out\nit is in a window of its own\nthe session takes no frame now",
                                "the words say where the device is, and whether it is still used");
            const Caption& words = still.captions[0];
            Assertions::assertTrue(words.x >= 0.0 && words.y > 0.5 && words.x + words.width <= 1.0 && words.y + words.height <= 1.0, "the words are under the socket, in the place");

            const DeviceDrawing running = drawTakenOut(place, "the source", "its frames still enter the session", 420.0F, true, 0.25);
            const auto dots = coloured(running, DeviceColours::moving);
            Assertions::assertEqual(3U, dots.size());
            for (const Shape& dot : dots) {
                Assertions::assertTrue(middleOf(dot) >= link[0].x0 && middleOf(dot) <= link[0].x1, "a dot is on the link");
            }
            const DeviceDrawing later = drawTakenOut(place, "the source", "its frames still enter the session", 420.0F, true, 0.5);
            Assertions::assertTrue(coloured(later, DeviceColours::moving).front().x0 > dots.front().x0, "later, a dot is further along the link");

            // In a view that floats over images, it has its ground, and its link can go the other way.
            const DeviceDrawing floating = drawTakenOut({300.0F, 200.0F, 620.0F, 400.0F}, "the arm", "the session still commands it", 308.0F, true, 0.0, true);
            Assertions::assertEqual(1U, coloured(floating, DeviceColours::backdrop).size());
            const Shape back = coloured(floating, DeviceColours::link).front();
            Assertions::assertTrue(back.x1 == 308.0F && back.x0 > back.x1, "the link goes to the left when the machine is there");
            Assertions::assertTrue(drawTakenOut({0.0F, 0.0F, 60.0F, 60.0F}, "the arm", "", 0.0F, true, 0.0).shapes.empty(), "a place too small is left empty");
        })
        .Execute();
}};

const speclab::Register conductsAnArm{"A conducted session keeps what its simulated arm was at the last step", "app,integration", [] {
    return speclab::Test("APP-DEVICE-003")
        .Then("with the arm, the session tells where its tip, its joints and the cavity are after each step; without it, it tells nothing of an arm", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.frames = 0;
            {
                auto plain = Conductor::create(options, nullptr);
                if (!plain) {
                    Assertions::require(plain.error().code == ErrorCode::Unsupported, "only a machine without a card refuses: {}", plain.error().message);
                    return;
                }
                Assertions::assertTrue(!(*plain)->state().arm.has_value(), "a session without an arm tells nothing of one");
            }
            options.robot = true;
            options.drift = {0.004, 4.0};
            auto made = Conductor::create(options, nullptr);
            if (!made) {
                // A build without MuJoCo has no arm: it says so, and nothing more is checked.
                Assertions::require(made.error().code == ErrorCode::Unsupported && !made.error().message.empty(),
                                    "only a build without the simulator refuses the arm: {}", made.error().message);
                return;
            }
            Conductor& conductor = **made;
            const auto atRest = conductor.state().arm;
            Assertions::require(atRest.has_value(), "the arm is told of before the first step");
            Assertions::assertTrue(atRest->simulator.starts_with("MuJoCo ") && atRest->reachMetres == ProbeHolder::reachMetres && atRest->tracking.frames == 0,
                                   "it names its simulator and its reach");
            Assertions::assertNear(0.0, atRest->tipMetres, 1e-9, "at rest the tip is over the origin");
            Assertions::assertNear(-0.35, atRest->joints.shoulder[1], 1e-9, "and the shoulder behind the image plane");
            for (int step = 0; step < 45; ++step) {
                const auto beat = conductor.tick();
                Assertions::require(beat.has_value() && *beat, "step {} must run", step);
            }
            const auto later = conductor.state().arm;
            Assertions::require(later.has_value() && later->failure.empty(), "the arm is told of after the steps, and its simulation did not fail");
            Assertions::assertEqual(45U, later->tracking.frames);
            // The tissue drifts 4 mm to each side in 4 s: after 44 frames at 30 a second it is where its drift puts it.
            const double expected = TissueDrift{0.004, 4.0}.at(44.0 / 30.0);
            Assertions::assertNear(expected, later->tissueMetres, 1e-9, "the cavity is where the drift of the tissue puts it at the last frame");
            Assertions::assertTrue(std::abs(later->tipMetres) > 0.0005 && std::abs(later->tipMetres - later->tissueMetres) < 0.002,
                                   "guided by the frames, the tip has followed the cavity to within 2 mm");
            Assertions::assertNear(later->tipMetres, later->joints.wrist[0], 1e-9, "the wrist is over the tip");
            // A session started again has a new arm, at rest.
            Assertions::require(conductor.restart().has_value(), "the session must start again");
            Assertions::assertNear(0.0, conductor.state().arm->tipMetres, 1e-9, "a session started again has its arm at rest");
        })
        .Execute();
}};

} // namespace
