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
import worldbolt.app.engine;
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
/// 20 mm, the cavity at -25 mm and seen at -23 mm in an image that covers 40 mm, with a reach of
/// 50 mm, and a past of five moments in which the cavity went from -5 to -25 mm and the tip from
/// 0 to 10 mm, the cavity not being seen at the third.
ArmShown chosenArm() {
    ArmShown arm;
    arm.simulator = "a test simulator";
    arm.joints = {.shoulder = {0.0, -0.35}, .elbow = {0.20, -0.20}, .wrist = {0.01, 0.0}};
    arm.tipMetres = 0.010;
    arm.commandedMetres = 0.020;
    arm.outOfPlaneMetres = 0.0005;
    arm.tissueMetres = -0.025;
    arm.reachMetres = 0.050;
    arm.imageMetres = 0.040;
    arm.seenMetres = -0.023;
    arm.tracking = {.frames = 40,
                    .guided = 38,
                    .meanAbsoluteOffsetMetres = 0.0003,
                    .worstAbsoluteOffsetMetres = 0.0011,
                    .meanAbsoluteEstimateErrorMetres = 0.00025};
    for (int moment = 0; moment < 5; ++moment) {
        const double cavity = -0.005 - 0.005 * moment;
        arm.past.push_back({.tissueMetres = cavity,
                            .tipMetres = 0.0025 * moment,
                            .seenMetres = moment == 2 ? std::nullopt : std::optional<double>{cavity + 0.002}});
    }
    arm.secondsBetween = 0.5;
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
            // The cavity is the blue ring on the line; the arm drawn beside it has a blue dot too, which is not a ring.
            auto cavity = coloured(drawing, DeviceColours::cavity);
            std::erase_if(cavity, [](const Shape& shape) { return shape.outline == 0.0F; });
            const auto asked = coloured(drawing, DeviceColours::commanded);
            Assertions::require(cavity.size() == 1 && asked.size() == 1, "one mark for the cavity and one for the place asked");
            Assertions::assertTrue(std::abs(middleOf(cavity[0]) - (centre - 25.0F * perMillimetre)) < 0.01F, "the cavity is 25 mm to the left of the middle");
            // Where the guidance saw it: a green cross, both strokes centred 23 mm to the left.
            const auto cross = coloured(drawing, DeviceColours::seen);
            Assertions::require(cross.size() == 2, "the place where the cavity was seen is a cross of two strokes");
            for (const Shape& stroke : cross) {
                Assertions::assertTrue(std::abs(middleOf(stroke) - (centre - 23.0F * perMillimetre)) < 0.01F && std::abs(0.5F * (stroke.y0 + stroke.y1) - axis.y0) < 0.01F,
                                       "the cross is on the line, 23 mm to the left");
            }
            // What the image covers: a band of 40 mm centred on the tip.
            const auto band = coloured(drawing, DeviceColours::image);
            Assertions::require(band.size() == 1, "one band for what the image covers");
            Assertions::assertTrue(std::abs(band[0].x0 - (centre - 10.0F * perMillimetre)) < 0.01F && std::abs(band[0].x1 - (centre + 30.0F * perMillimetre)) < 0.01F,
                                   "the image covers from 10 mm left of the middle to 30 mm right of it: 20 mm to each side of the tip");
            // The tissue: a mark every 10 mm of it, which has drifted by 25 mm with the cavity; none where the cavity is.
            const auto tissue = coloured(drawing, DeviceColours::tissue);
            std::vector<int> marksAt;
            for (const Shape& mark : tissue) {
                marksAt.push_back(static_cast<int>(std::lround((middleOf(mark) - centre) / perMillimetre)));
            }
            std::ranges::sort(marksAt);
            Assertions::assertTrue(marksAt == std::vector<int>{-45, -35, -15, -5, 5, 15, 25, 35, 45}, "the marks of the tissue are every 10 mm from the cavity, within the reach");
            Assertions::assertTrue(std::abs(middleOf(asked[0]) - (centre + 20.0F * perMillimetre)) < 0.01F, "the place asked is 20 mm to the right");
            // The tip is the white dot on the line; the wrist of the arm drawn below is white too, and is not on it.
            const auto white = coloured(drawing, DeviceColours::tip);
            const auto tip = std::ranges::find_if(white, [&](const Shape& shape) { return std::abs(0.5F * (shape.y0 + shape.y1) - axis.y0) < 0.01F; });
            Assertions::require(tip != white.end(), "the tip is on its line");
            Assertions::assertTrue(std::abs(middleOf(*tip) - (centre + 10.0F * perMillimetre)) < 0.01F, "the tip is 10 mm to the right");
            Assertions::assertTrue(wordsOf(drawing, "tip ") == "tip +10.0 mm, asked +20.0 mm\ncavity -25.0 mm, seen at -23.0 mm in the predicted frame",
                                   "the words say the same millimetres, and in which frame the cavity was seen");

            // Over time, under the line: the newest moment at the top, every moment drawn.
            const auto cavityPast = coloured(drawing, DeviceColours::pastCavity);
            const auto tipPast = coloured(drawing, DeviceColours::pastTip);
            const auto seenPast = coloured(drawing, DeviceColours::pastSeen);
            Assertions::require(cavityPast.size() == 4 && tipPast.size() == 4, "five moments are four strokes for the cavity and four for the tip");
            Assertions::assertTrue(std::abs(cavityPast[0].x0 - (centre - 25.0F * perMillimetre)) < 0.01F && std::abs(cavityPast[0].x1 - (centre - 20.0F * perMillimetre)) < 0.01F &&
                                       std::abs(cavityPast[3].x1 - (centre - 5.0F * perMillimetre)) < 0.01F,
                                   "the cavity was at -25, then -20 mm, and at -5 mm four moments before, the newest first");
            Assertions::assertTrue(std::abs(tipPast[0].x0 - (centre + 10.0F * perMillimetre)) < 0.01F && std::abs(tipPast[3].x1 - centre) < 0.01F,
                                   "the tip was at +10 mm and, four moments before, at the middle");
            Assertions::assertTrue(cavityPast[0].y0 > axis.y0 && cavityPast[0].y1 > cavityPast[0].y0 && cavityPast[1].y0 == cavityPast[0].y1,
                                   "time goes down from the line: an older moment is lower");
            const float perMoment = cavityPast[0].y1 - cavityPast[0].y0;
            Assertions::assertTrue(std::abs(perMoment * static_cast<float>(ArmShown::momentsKept - 1) - (area.height - 26.0F - cavityPast[0].y0)) < 0.05F,
                                   "a moment has the height that lets all those kept fit, however few there are yet");
            // The moment at which the cavity was not seen has no dot.
            Assertions::require(seenPast.size() == 4, "of the five moments, the cavity was seen at four");
            Assertions::assertTrue(std::abs(middleOf(seenPast[0]) - (centre - 23.0F * perMillimetre)) < 0.01F && std::abs(middleOf(seenPast[3]) - (centre - 3.0F * perMillimetre)) < 0.01F,
                                   "it was seen 2 mm to the right of where it was");
            Assertions::assertTrue(std::abs(0.5F * (seenPast[2].y0 + seenPast[2].y1) - (cavityPast[0].y0 + 3.0F * perMoment)) < 0.01F,
                                   "the third dot is of the fourth moment: the third moment, at which it was not seen, has none");
            Assertions::assertTrue(wordsOf(drawing, "the last ") == "the last 2.0 s, newest at the top: 50 mm to each side",
                                   "the time the past covers is said, and its scale: the cavity was 25 mm away, which only the whole reach holds");
            Assertions::assertEqual(1U, coloured(drawing, DeviceColours::guide).size());

            // A past that stays near the middle is enlarged again: to the smallest part of the reach that holds it.
            ArmShown near = arm;
            near.past = {{.tissueMetres = 0.0, .tipMetres = 0.0, .seenMetres = std::nullopt},
                         {.tissueMetres = 0.002, .tipMetres = 0.001, .seenMetres = 0.0025},
                         {.tissueMetres = 0.004, .tipMetres = 0.003, .seenMetres = 0.0045}};
            const DeviceDrawing enlarged = drawArm(area, near);
            const auto nearCavity = coloured(enlarged, DeviceColours::pastCavity);
            const auto nearSeen = coloured(enlarged, DeviceColours::pastSeen);
            Assertions::require(nearCavity.size() == 2 && nearSeen.size() == 2, "three moments are two strokes, and the two newest were seen");
            Assertions::assertTrue(std::abs(nearCavity[0].x0 - (centre + 40.0F * perMillimetre)) < 0.01F && std::abs(nearCavity[1].x1 - centre) < 0.01F,
                                   "4 mm is drawn where 40 mm is on the line: the past is ten times larger");
            Assertions::assertTrue(std::abs(middleOf(nearSeen[0]) - (centre + 45.0F * perMillimetre)) < 0.01F, "and where the cavity was seen is at the same scale");
            Assertions::assertTrue(wordsOf(enlarged, "the last ") == "the last 1.0 s, newest at the top: 5 mm to each side", "the scale of the past is said");
            // Two strokes go from the part of the line that is enlarged, 5 mm to each side of its middle, to the sides of the past.
            auto funnel = coloured(enlarged, DeviceColours::guide);
            std::erase_if(funnel, [](const Shape& shape) { return shape.x0 == shape.x1; });
            Assertions::require(funnel.size() == 2, "two strokes say which part of the line is enlarged");
            Assertions::assertTrue(std::abs(funnel[0].x0 - (centre - 5.0F * perMillimetre)) < 0.01F && funnel[0].x1 == axis.x0 &&
                                       std::abs(funnel[1].x0 - (centre + 5.0F * perMillimetre)) < 0.01F && funnel[1].x1 == axis.x1,
                                   "they start 5 mm to each side of the middle of the line and end at its ends");
            near.past[1].tipMetres = 0.0051;
            Assertions::assertTrue(wordsOf(drawArm(area, near), "the last ").ends_with("10 mm to each side"), "a tip that went past 5 mm needs the next scale");
            near.past[1].tipMetres = 0.001;
            near.past[1].seenMetres = -0.012;
            const DeviceDrawing wider = drawArm(area, near);
            Assertions::assertTrue(wordsOf(wider, "the last ").ends_with("20 mm to each side"), "and so does a place where the cavity was seen: it is not moved to the edge");
            Assertions::assertTrue(std::abs(middleOf(coloured(wider, DeviceColours::pastSeen)[1]) - (centre - 12.0F * 2.5F * perMillimetre)) < 0.01F,
                                   "seen 12 mm to the left, it is drawn 12 mm to the left at that scale");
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
            Assertions::assertTrue(links[0].x0 > axis.x1, "the arm is beside the line and its past, not over them");
            // The probe at the wrist is as wide as its image at the scale of the arm, and the cavity is a dot beyond the image plane.
            auto probe = coloured(drawing, DeviceColours::tip);
            std::erase_if(probe, [&](const Shape& shape) { return shape.x0 < axis.x1; });
            Assertions::require(probe.size() == 1, "the probe is the one white shape of the arm");
            Assertions::assertNear(0.040 * static_cast<double>(scale), static_cast<double>(probe[0].x1 - probe[0].x0), 0.01 * static_cast<double>(scale) / 10.0,
                                   "the probe is as wide as what its image covers");
            Assertions::assertNear(static_cast<double>(links[1].x1), static_cast<double>(middleOf(probe[0])), 0.01, "and is at the wrist");
            Assertions::assertTrue(wordsOf(drawing, "the arm, seen from above") == "the arm, seen from above", "what is drawn is said");

            Assertions::assertTrue(rowOf(drawing, "Arm") == "a test simulator (simulated: nothing real is moved)", "the arm says that it is simulated");
            Assertions::assertTrue(rowOf(drawing, "Tip") == "+10.0 mm along its line, asked +20.0 mm, +0.5 mm off its line", "the row has what the picture cannot");
            Assertions::assertTrue(rowOf(drawing, "Tracking") ==
                                       "cavity off centre by 0.30 mm on average, 1.10 mm at worst; found in 38 of 40 frames, and seen 0.25 mm from where it was on average",
                                   "how well the cavity was kept is the guidance's own figures");
            Assertions::assertTrue(rowOf(drawing, "Cavity") == "-25.0 mm along the line, 35.0 mm from the tip: the truth of the simulation; seen at -23.0 mm, 2.0 mm from where it is",
                                   "the truth and what was estimated are side by side");
            Assertions::assertTrue(rowOf(drawing, "Guidance") ==
                                       "commands the arm from where it sees the cavity in the frame the model predicted, before it was acquired; the image covers 40 mm of the line",
                                   "which frame guides the arm is said");
            Assertions::assertTrue(!rowOf(drawing, "The marks").empty() && rowOf(drawing, "Simulation").empty(), "the marks are explained, and nothing failed");
            for (const Caption& caption : drawing.captions) {
                Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 && caption.y + caption.height <= 1.0,
                                       std::format("the words '{}' are in the view", caption.text.substr(0, 20)));
            }
        })
        .Then("a mark beyond the reach stays at the end of the line, a failed simulation says so, and a view too small is left empty", [] {
            ArmShown arm = chosenArm();
            arm.tissueMetres = 0.2;
            arm.seenMetres.reset();
            arm.looksAtPrediction = false;
            arm.guided = false;
            arm.past.resize(1);
            arm.failure = "io: the simulation of the arm became unstable";
            const DeviceDrawing drawing = drawArm(area, arm);
            const auto lines = coloured(drawing, DeviceColours::line);
            const Shape axis = *std::ranges::max_element(lines, {}, [](const Shape& line) { return std::abs(line.x1 - line.x0); });
            Assertions::assertTrue(std::abs(middleOf(coloured(drawing, DeviceColours::cavity)[0]) - axis.x1) < 0.01F, "a cavity beyond the reach is drawn at the end");
            Assertions::assertTrue(wordsOf(drawing, "tip ").ends_with("cavity +200.0 mm, not seen in the observed frame\nnothing commands the arm"), "and its words keep its true place, and say that it was not seen");
            Assertions::assertTrue(coloured(drawing, DeviceColours::seen).empty(), "a cavity that was not seen has no cross");
            Assertions::assertTrue(coloured(drawing, DeviceColours::pastCavity).empty() && wordsOf(drawing, "the last ").empty(), "one moment is no past to draw");
            Assertions::assertTrue(rowOf(drawing, "Cavity").ends_with("not seen in the last frame"), "the row says so too");
            Assertions::assertTrue(rowOf(drawing, "Guidance").starts_with("none: the arm is left where it is, and the cavity is only looked for in the frame that was just acquired"),
                                   "an arm that is not guided says so");
            Assertions::assertTrue(rowOf(drawing, "Simulation") == "failed: io: the simulation of the arm became unstable: from then on its figures mean nothing",
                                   "a simulation that failed says that its figures mean nothing");
            // A cavity the image cuts none of is drawn faint, now and over time, and why it is not seen is said.
            ArmShown away = chosenArm();
            away.seenMetres.reset();
            away.cut = false;
            away.cavityAwayMetres = -0.0092;
            away.tracking.uncut = 12;
            away.past[4].cut = away.past[3].cut = false;
            const DeviceDrawing lost = drawArm(area, away);
            Assertions::assertTrue(coloured(lost, DeviceColours::cavity).empty() && coloured(lost, DeviceColours::cavityBeyond).size() == 2, "its ring and its dot are faint");
            Assertions::assertTrue(coloured(lost, DeviceColours::pastCavityAway).size() == 2 && coloured(lost, DeviceColours::pastCavity).size() == 2, "and so is its line while it was away, and no longer");
            Assertions::assertTrue(wordsOf(lost, "tip ").ends_with("not seen in the predicted frame\n9.2 mm out of the image: the arm keeps its last command"), "the view says why, and what the arm does");
            Assertions::assertTrue(rowOf(lost, "Out of the plane").starts_with("the centre of the cavity is 9.2 mm from the plane of the image, which cuts nothing of it: the truth of the simulation") &&
                                       rowOf(lost, "Not seen") == "9.2 mm out of the image: the arm keeps its last command" && rowOf(lost, "Tracking").ends_with("; the image cut none of it in 12"),
                                   "and its lines");
            // The words have room for their three lines and one more, of 14 pixels each, and what is drawn under them is under them.
            for (const ArmEye eye : {ArmEye::Line, ArmEye::Left, ArmEye::Right, ArmEye::Facing}) {
                const DeviceDrawing from = drawArm(area, away, eye);
                const auto words = std::ranges::find_if(from.captions, [](const Caption& caption) { return caption.text.starts_with("tip "); });
                Assertions::require(words != from.captions.end(), "the words are there from every place");
                Assertions::assertTrue(words->height * static_cast<double>(area.height) >= 56.0, "there is room to say why the cavity is not seen");
                const double foot = static_cast<double>(area.y) + (words->y + words->height) * static_cast<double>(area.height);
                if (eye == ArmEye::Line) {
                    Assertions::assertTrue(std::ranges::all_of(coloured(from, DeviceColours::pastCavity), [&](const Shape& shape) { return static_cast<double>(shape.y0) >= foot - 0.01; }), "the past is under the words");
                }
            }
            away.goneOn = true;
            away.tracking.foreseen = 7;
            const DeviceDrawing goesOn = drawArm(area, away, ArmEye::Left);
            Assertions::assertTrue(wordsOf(goesOn, "tip ").ends_with("the arm goes on as it learned") && rowOf(goesOn, "Tracking").ends_with("in 12; gone on by what was learned in 7"), "one that goes on is said to, from any place it is looked at");
            // A command that takes time is asked now and does nothing yet; one asked before can still arrive.
            ArmShown late = away;
            late.commandDelay = 4;
            Assertions::assertTrue(rowOf(drawArm(area, late), "Not seen").ends_with(": commanded as it learned, 4 frames late"), "with a delay, what is said is what is asked");
            late.goneOn = false;
            Assertions::assertTrue(rowOf(drawArm(area, late), "Not seen").ends_with(": no new command is given"), "and the arm is not said to keep a command while others are on their way");
            away.cut = true;
            away.cavityRadiusMetres = 0.0031;
            Assertions::assertTrue(rowOf(drawArm(area, away), "Not seen") == "the arm goes on as it learned" && rowOf(drawArm(area, away), "Out of the plane").contains("which cuts a disc of 3.1 mm of radius"), "one that could be seen is not said to be away");
            Assertions::assertTrue(rowOf(drawArm(area, chosenArm()), "Not seen").empty() && rowOf(drawArm(area, chosenArm()), "Out of the plane").empty(), "and a cavity that is seen in its plane has none of these lines");
            // A view too small for the arm to be told from its line draws its ground alone, and says why.
            const DeviceDrawing small = drawArm({0.0F, 0.0F, 200.0F, 150.0F}, arm);
            Assertions::assertTrue(small.shapes.size() == 1 && small.shapes[0].colour == DeviceColours::backdrop && small.rows.empty(), "a view too small draws no arm");
            Assertions::assertTrue(small.captions.size() == 1 && small.captions[0].text == "this view is too small for the arm: enlarge it", "and says so");
            // The smallest view that draws the arm draws all of it: the line, its past and the arm, in the view.
            const Area least{0.0F, 0.0F, 260.0F, 200.0F};
            const DeviceDrawing tight = drawArm(least, chosenArm());
            Assertions::assertTrue(coloured(tight, DeviceColours::pastCavity).size() == 4 && coloured(tight, DeviceColours::cavity).size() == 2, "the smallest view still has the line, its past and the arm");
            for (const Shape& shape : tight.shapes) {
                Assertions::assertTrue(std::min(shape.x0, shape.x1) >= -1.0F && std::max(shape.x0, shape.x1) <= least.width + 1.0F &&
                                           std::min(shape.y0, shape.y1) >= -1.0F && std::max(shape.y0, shape.y1) <= least.height + 1.0F,
                                       "every shape of the smallest view is in it");
            }

            // In a view that is not wider than high, as the window of the arm can be, the arm is under its line and
            // the past of the line, which have the whole width.
            const Area high{10.0F, 20.0F, 480.0F, 600.0F};
            const DeviceDrawing stacked = drawArm(high, chosenArm());
            const auto highLines = coloured(stacked, DeviceColours::line);
            const Shape highAxis = *std::ranges::max_element(highLines, {}, [](const Shape& line) { return std::abs(line.x1 - line.x0); });
            Assertions::assertTrue(highAxis.x1 - highAxis.x0 > 0.9F * high.width, "the line has the whole width");
            auto highLinks = coloured(stacked, DeviceColours::stroke);
            std::erase_if(highLinks, [](const Shape& shape) { return shape.kind != Shape::Kind::Line; });
            const auto highPast = coloured(stacked, DeviceColours::pastCavity);
            Assertions::require(highLinks.size() == 2 && highPast.size() == 4, "the arm and the past are both drawn");
            Assertions::assertTrue(highLinks[1].y1 > highPast.back().y1 && highLinks[0].y0 < high.y + high.height, "the arm is under the past, in the view");
            for (const Caption& caption : stacked.captions) {
                Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 && caption.y + caption.height <= 1.0,
                                       std::format("the words '{}' are in the view", caption.text.substr(0, 20)));
            }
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

const speclab::Register drawsInSpace{"The arm in three dimensions is drawn at the scale of its simulation, from the eye that is chosen", "app,unit", [] {
    return speclab::Test("APP-DEVICE-005")
        .Then("facing the image plane, the image, the cavity, the place where it was seen, the place asked and the probe are where their millimetres put them, along the line and in depth, enlarged under the probe and at one other scale with the whole arm; from another eye the same points are turned; what a failed simulation says stays in the view", [] {
            ArmShown arm = chosenArm();
            arm.joints.linksAboveTip = 0.12;
            arm.joints.probeHalf = {0.03, 0.01};
            arm.imageDepthMetres = 0.040;
            arm.cavityDepthMetres = 0.018;
            arm.cavityRadiusMetres = 0.008;
            // The projection: from above it is the plan; from the side a quarter turn away, what was across is along.
            constexpr double quarter = std::numbers::pi / 2.0;
            const auto plan = ArmProjection{0.0, quarter}({0.1, 0.2, 0.3});
            const auto aside = ArmProjection{quarter, 0.0}({0.1, 0.2, 0.3});
            Assertions::assertTrue(std::hypot(plan[0] - 0.1, plan[1] - 0.2) < 1e-12 && std::hypot(aside[0] - 0.2, aside[1] - 0.3) < 1e-12, "from above it is the plan of the arm, and from its side its profile");

            const DeviceDrawing facing = drawArm(area, arm, ArmEye::Facing);
            // What is under the probe is on the left, the whole arm on the right.
            const auto partOf = [&](const DeviceDrawing& drawing, std::uint32_t colour, bool enlarged) {
                auto found = coloured(drawing, colour);
                std::erase_if(found, [&](const Shape& shape) { return (shape.x0 < 348.0F) != enlarged; });
                return found;
            };
            const auto longest = [](const std::vector<Shape>& lines) { return *std::ranges::max_element(lines, {}, [](const Shape& line) { return std::hypot(line.x1 - line.x0, line.y1 - line.y0); }); };
            std::array<double, 2> perMetre{};
            for (const bool enlarged : {true, false}) {
                const auto lines = partOf(facing, DeviceColours::line, enlarged);
                Assertions::require(lines.size() == 4, "the line of the tip, and three edges of the image: {}", lines.size());
                const Shape axis = longest(lines); // the reach: 50 mm to each side
                const float middle = 0.5F * (axis.x0 + axis.x1);
                const float scale = (axis.x1 - axis.x0) / 0.100F;
                perMetre[enlarged ? 0 : 1] = static_cast<double>(scale);
                const auto isAt = [&](float x, float y, double along, double up, std::string_view what) {
                    Assertions::assertTrue(std::abs(x - (middle + static_cast<float>(along) * scale)) < 0.05F && std::abs(y - (axis.y0 - static_cast<float>(up) * scale)) < 0.05F,
                                           std::format("{} is where its millimetres put it{}", what, enlarged ? ", enlarged" : ""));
                };
                isAt(lines[1].x0, lines[1].y0, -0.010, 0.0, "the image starts 20 mm to the left of the tip");
                isAt(lines[1].x1, lines[1].y1, -0.010, -0.040, "its edge goes 40 mm deep");
                isAt(lines[2].x1, lines[2].y1, 0.030, -0.040, "the other edge is 40 mm to the right");
                // The cavity and what was seen are 35 and 33 mm to the left of the middle of an image that covers 20: faint.
                Assertions::assertTrue(partOf(facing, DeviceColours::cavity, enlarged).empty() && partOf(facing, DeviceColours::seen, enlarged).empty(), "what the image does not cover is not drawn as in it");
                const auto cavity = partOf(facing, DeviceColours::cavityBeyond, enlarged);
                Assertions::require(cavity.size() == 32, "the cavity is a circle of 32 strokes, not {}", cavity.size());
                for (const Shape& stroke : cavity) {
                    const float fromCentre = std::hypot(stroke.x0 - (middle - 0.025F * scale), stroke.y0 - (axis.y0 + 0.018F * scale));
                    Assertions::assertTrue(std::abs(fromCentre - 0.008F * scale) < 0.05F, "each at its radius from where it is, 18 mm deep");
                }
                const auto found = partOf(facing, DeviceColours::seenBeyond, enlarged);
                Assertions::require(found.size() == 1, "what the guidance saw is one stroke");
                isAt(found[0].x0, found[0].y0, -0.023, 0.0, "it starts at the surface, where it was seen along the line");
                isAt(found[0].x1, found[0].y1, -0.023, -0.040, "and goes through the depth of the image");
                const auto asked = partOf(facing, DeviceColours::commanded, enlarged);
                Assertions::require(asked.size() == 1, "the place asked is one stroke");
                isAt(asked[0].x0, asked[0].y0, 0.020, 0.0, "it is where the tip was asked to be");
                const auto probe = partOf(facing, DeviceColours::tip, enlarged);
                Assertions::require(probe.size() == (enlarged ? 9U : 13U), "the edges of the box of the probe and its tip: {}", probe.size());
                isAt(probe[0].x0, probe[0].y0, -0.020, 0.0, "the box is 30 mm to each side of the tip");
                isAt(probe[0].x1, probe[0].y1, 0.040, 0.0, "as it is simulated");
                isAt(middleOf(probe.back()), 0.5F * (probe.back().y0 + probe.back().y1), 0.010, 0.0, "the tip is a dot on the line");
                if (!enlarged) {
                    const auto links = partOf(facing, DeviceColours::stroke, false);
                    Assertions::require(links.size() == 2, "the arm has two links");
                    isAt(links[0].x0, links[0].y0, 0.0, 0.12, "the shoulder is 120 mm above the surface");
                    isAt(links[0].x1, links[0].y1, 0.20, 0.12, "and so is the elbow");
                    isAt(links[1].x1, links[1].y1, 0.01, 0.12, "and the wrist, over the tip");
                }
            }
            Assertions::assertTrue(perMetre[0] > 2.0 * perMetre[1], "what is under the probe is enlarged");
            Assertions::assertTrue(partOf(facing, DeviceColours::stroke, true).empty(), "the links are not drawn there");
            Assertions::assertEqual(std::format("under the probe, {:.1f} times larger: the image is 40 mm by 40 mm deep", perMetre[0] / perMetre[1]), wordsOf(facing, "under the probe"));

            // From the left: 35 degrees about the vertical, 28 above the surface. The whole arm, against the length of the line of the tip.
            const DeviceDrawing left = drawArm(area, arm, ArmEye::Left);
            const double turned = -35.0 * std::numbers::pi / 180.0;
            const double raised = 28.0 * std::numbers::pi / 180.0;
            const Shape reach = partOf(left, DeviceColours::line, false).front();
            const double scale = static_cast<double>(std::hypot(reach.x1 - reach.x0, reach.y1 - reach.y0)) / (0.100 * std::hypot(std::cos(turned), std::sin(turned) * std::sin(raised)));
            const auto links = partOf(left, DeviceColours::stroke, false);
            Assertions::require(links.size() == 2, "the arm has two links");
            // From the shoulder to the elbow: 200 mm along the line and 150 mm towards it, at one height.
            Assertions::assertNear((0.20 * std::cos(turned) + 0.15 * std::sin(turned)) * scale, static_cast<double>(links[0].x1 - links[0].x0), 0.05, "the upper arm is turned as the eye is");
            Assertions::assertNear(-(0.15 * std::cos(turned) - 0.20 * std::sin(turned)) * std::sin(raised) * scale, static_cast<double>(links[0].y1 - links[0].y0), 0.05, "and seen from above by as much");
            const auto edges = partOf(left, DeviceColours::line, false);
            Assertions::assertNear(0.040 * std::cos(raised) * scale, static_cast<double>(edges[1].y1 - edges[1].y0), 0.05, "a depth is shortened by the height of the eye, and stays upright");
            Assertions::assertTrue(edges[1].x0 == edges[1].x1, "whatever it is seen from");
            Assertions::assertTrue(wordsOf(left, "the arm, from behind") == "the arm, from behind, on the left" && rowOf(left, "Tip") == rowOf(facing, "Tip") && rowOf(left, "The marks") != rowOf(drawArm(area, arm), "The marks"),
                                   "the eye is said, the lines are those of the arm, and its marks are explained");

            // A probe that has turned and left its line takes its image with it, and with it the cavity and what was seen: 35 and 33 mm to the left of its middle.
            ArmShown astray = arm;
            astray.joints.yawRadians = 0.3;
            astray.outOfPlaneMetres = 0.002;
            const DeviceDrawing turnedProbe = drawArm(area, astray, ArmEye::Facing);
            const Shape reachThen = longest(partOf(turnedProbe, DeviceColours::line, true));
            const double enlargement = static_cast<double>(reachThen.x1 - reachThen.x0) / 0.100;
            const double centre = 0.5 * static_cast<double>(reachThen.x0 + reachThen.x1);
            double meanOfCavity = 0.0;
            for (const Shape& stroke : partOf(turnedProbe, DeviceColours::cavityBeyond, true)) {
                meanOfCavity += static_cast<double>(stroke.x0) / 32.0;
            }
            Assertions::assertNear(centre + (0.010 - 0.035 * std::cos(0.3)) * enlargement, meanOfCavity, 0.05, "the cavity is in the plane of the image, turned as it is");
            Assertions::assertNear(centre + (0.010 - 0.033 * std::cos(0.3)) * enlargement, static_cast<double>(partOf(turnedProbe, DeviceColours::seenBeyond, true)[0].x0), 0.05, "and so is what was seen of it");

            // Half out of the image: 15 mm to the left of its middle, with a radius of 8, the cavity passes the edge at 20.
            ArmShown partly = arm;
            partly.tissueMetres = -0.005;
            partly.seenMetres = -0.004;
            const DeviceDrawing half = drawArm(area, partly, ArmEye::Facing);
            const Shape edgeOfImage = partOf(half, DeviceColours::line, true)[1];
            const auto within = partOf(half, DeviceColours::cavity, true);
            const auto beyond = partOf(half, DeviceColours::cavityBeyond, true);
            Assertions::require(within.size() + beyond.size() == 32 && !within.empty() && !beyond.empty(), "a part of the circle is in the image and a part is not: {} and {}", within.size(), beyond.size());
            Assertions::assertTrue(std::ranges::all_of(within, [&](const Shape& stroke) { return std::min(stroke.x0, stroke.x1) >= edgeOfImage.x0 - 0.01F; }) &&
                                       std::ranges::all_of(beyond, [&](const Shape& stroke) { return std::min(stroke.x0, stroke.x1) < edgeOfImage.x0; }),
                                   "what is drawn as in the image is within its edge, and the rest is faint");
            Assertions::assertTrue(partOf(half, DeviceColours::seen, true).size() == 1 && partOf(half, DeviceColours::seenBeyond, true).empty(), "and what was seen, 14 mm from the middle, is in it");

            // Without what is seen, or without a depth, nothing is drawn of them.
            ArmShown blind = arm;
            blind.seenMetres.reset();
            Assertions::assertTrue(coloured(drawArm(area, blind, ArmEye::Right), DeviceColours::seenBeyond).empty(), "a cavity that was not seen has no stroke");
            blind.imageDepthMetres = 0.0;
            Assertions::assertTrue(coloured(drawArm(area, blind, ArmEye::Right), DeviceColours::cavityBeyond).empty(), "without the depth of the image, the cavity has no place in it");
            // Whatever the eye and the shape of the view, all is in it: even when the simulation says what is not a number.
            ArmShown broken = arm;
            broken.tipMetres = std::numeric_limits<double>::quiet_NaN();
            broken.joints.elbow = {std::numeric_limits<double>::infinity(), 5.0};
            for (const ArmEye eye : {ArmEye::Left, ArmEye::Right, ArmEye::Facing}) {
                for (const Area view : {area, Area{10.0F, 20.0F, 480.0F, 600.0F}, Area{0.0F, 0.0F, 260.0F, 200.0F}}) {
                    for (const ArmShown& one : {arm, broken}) {
                        const DeviceDrawing drawn = drawArm(view, one, eye);
                        for (const Shape& shape : drawn.shapes) {
                            Assertions::assertTrue(std::min(shape.x0, shape.x1) >= view.x - 0.01F && std::max(shape.x0, shape.x1) <= view.x + view.width + 0.01F &&
                                                       std::min(shape.y0, shape.y1) >= view.y - 0.01F && std::max(shape.y0, shape.y1) <= view.y + view.height + 0.01F,
                                                   "every shape is in the view");
                        }
                        for (const Caption& caption : drawn.captions) {
                            Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 && caption.y + caption.height <= 1.0,
                                                   std::format("the words '{}' are in the view", caption.text.substr(0, 20)));
                        }
                    }
                }
            }
            Assertions::assertTrue(coloured(drawArm({0.0F, 0.0F, 200.0F, 150.0F}, arm, ArmEye::Left), DeviceColours::tip).empty(), "a view too small draws no arm from there either");
        })
        .Execute();
}};

const speclab::Register conductsAnArm{"A conducted session keeps what its simulated arm was at the last step", "app,integration", [] {
    return speclab::Test("APP-DEVICE-003")
        .Then("with the arm, the session tells where its tip, its joints and the cavity are after each step, where the guidance saw the cavity, and the last moments; without it, it tells nothing of an arm", [] {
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
            // What the guidance estimated is beside the truth: where it saw the cavity along the line, in the predicted frame.
            Assertions::assertTrue(later->guided && later->looksAtPrediction, "by default the arm is guided by the frame the model predicted");
            Assertions::assertNear(0.040, later->imageMetres, 1e-12, "the image of the simulated source covers 40 mm of the line");
            // In depth: the scene the source renders, and the radius of its cavity at the time of the last frame, which pulsates.
            const auto rendered = simulatedConfig(options);
            Assertions::require(rendered.has_value(), "the scene must be told");
            const double phase = 2.0 * std::numbers::pi * (rendered->cyclesPerSecond * 44.0 / 30.0 + rendered->cyclePhase);
            Assertions::assertTrue(later->imageDepthMetres == rendered->depthMetres && later->cavityDepthMetres == rendered->cavityDepthMetres, "the depth of the image and of the cavity are those of the scene");
            Assertions::assertNear(rendered->cavityRadiusMetres * (1.0 + rendered->cavityPulsation * std::sin(phase)), later->cavityRadiusMetres, 1e-9, "and the cavity is as large as at that frame");
            Assertions::require(later->seenMetres.has_value(), "the cavity was seen in the last frame");
            Assertions::assertTrue(std::abs(*later->seenMetres - later->tissueMetres) < 0.0015, "and seen within a millimetre and a half of where it was");
            // The moments kept: one a step, the oldest first, each with the truth of its frame.
            Assertions::require(later->past.size() == 45, "one moment is kept for each of the 45 steps, not {}", later->past.size());
            Assertions::assertNear(1.0 / 30.0, later->secondsBetween, 1e-12, "a moment is a frame period");
            for (const std::size_t moment : {std::size_t{0}, std::size_t{10}, std::size_t{44}}) {
                Assertions::assertNear(TissueDrift{0.004, 4.0}.at(static_cast<double>(moment) / 30.0), later->past[moment].tissueMetres, 1e-9,
                                       std::format("at moment {} the cavity is where the drift of the tissue put it at that frame", moment));
            }
            Assertions::assertTrue(later->past.back().tipMetres == later->tipMetres && later->past.back().seenMetres == later->seenMetres,
                                   "the last moment is this one");
            Assertions::assertTrue(!later->past.front().seenMetres.has_value(), "the first frame had no prediction to see the cavity in");
            for (int step = 0; step < 85; ++step) {
                Assertions::require(conductor.tick().has_value(), "step {} must run", 45 + step);
            }
            const auto full = conductor.state().arm;
            Assertions::require(full.has_value() && full->past.size() == ArmShown::momentsKept, "only the last moments are kept");
            Assertions::assertNear(TissueDrift{0.004, 4.0}.at(10.0 / 30.0), full->past.front().tissueMetres, 1e-9, "after 130 steps the oldest kept is the eleventh");
            // Out of the plane of the image: what is drawn is what the plane cuts, by the geometry of a sphere, frame by frame.
            {
                Options leaving = options;
                leaving.outOfPlane = TissueDrift{0.010, 5.0};
                leaving.anticipate = 1;
                leaving.anticipateBy = Anticipation::Learns;
                leaving.goOnUnseen = true;
                leaving.commandDelay = 2;
                auto gone = Conductor::create(leaving, nullptr);
                Assertions::require(gone.has_value(), "the session must be ready: {}", gone ? "" : gone.error().message);
                std::uint64_t uncut = 0;
                std::uint64_t went = 0;
                for (int step = 0; step < 120; ++step) {
                    Assertions::require((*gone)->tick().has_value(), "step {} must run", step);
                    const auto shown = (*gone)->state().arm;
                    // Persistence has a frame to give once it has seen one: at the first there is none to look at, and nothing is said not to be there.
                    Assertions::assertTrue(shown->unlooked == (step == 0) && drawArm({0.0F, 0.0F, 620.0F, 400.0F}, *shown).rows.size() > 3, "whether there was a frame to look at");
                    if (step == 0) {
                        Assertions::assertTrue(std::ranges::none_of(drawArm({0.0F, 0.0F, 620.0F, 400.0F}, *shown).rows, [](const auto& line) { return line.first == "Not seen"; }), "nothing was looked for");
                    }
                    const double seconds = step / 30.0;
                    const double across = TissueDrift{0.010, 5.0}.at(seconds);
                    const double radius = rendered->cavityRadiusMetres * (1.0 + rendered->cavityPulsation * std::sin(2.0 * std::numbers::pi * (rendered->cyclesPerSecond * seconds + rendered->cyclePhase)));
                    Assertions::assertEqual(2U, shown->commandDelay);
                    Assertions::assertNear(across, shown->cavityAwayMetres, 1e-9, "the cavity is as far from the plane as its drift puts it");
                    Assertions::assertNear(std::sqrt(std::max(0.0, radius * radius - across * across)), shown->cavityRadiusMetres, 1e-9, "and drawn as large as the plane cuts it");
                    Assertions::assertTrue(shown->cut == (radius > std::abs(across)) && shown->past.back().cut == shown->cut, "or not at all");
                    uncut += shown->cut ? 0U : 1U;
                    went += shown->goneOn ? 1U : 0U;
                    Assertions::assertTrue(shown->tracking.uncut == uncut && shown->tracking.foreseen == went && !(shown->goneOn && shown->seenMetres), "each frame is counted once");
                }
                Assertions::assertTrue(uncut > 30 && went > 10, "it left the plane, and the guidance went on");
            }
            // A session started again has a new arm, at rest.
            Assertions::require(conductor.restart().has_value(), "the session must start again");
            Assertions::assertNear(0.0, conductor.state().arm->tipMetres, 1e-9, "a session started again has its arm at rest");
            Assertions::assertTrue(conductor.state().arm->past.empty() && !conductor.state().arm->seenMetres.has_value(), "and no past");
        })
        .Execute();
}};

const speclab::Register drawsTheRecorder{"The recorder is drawn with the last frames it wrote, their actions and the room it has", "app,unit", [] {
    return speclab::Test("APP-DEVICE-006")
        .Then("a box for each of the last frames, the newest where they enter, with a stroke where its action puts it; a bar of what the file holds in the room it had; words that say the file, the frames and the time left; and what is not known is said to be so", [] {
            constexpr Area place{100.0F, 50.0F, 620.0F, 240.0F};
            RecorderShown recorder{.file = "/somewhere/loop.wbrec", .origin = Provenance::Simulated, .withActions = true, .framesPerSecond = 30.0, .frames = 40, .bytes = 1ULL << 20U, .bytesOfAFrame = 1ULL << 14U, .past = {}, .room = 3ULL << 20U};
            for (const auto& [sequence, moved] : {std::pair{37ULL, -0.002}, std::pair{38ULL, 0.0}, std::pair{39ULL, 0.001}}) {
                recorder.past.push_back({.sequence = sequence, .movedMetres = moved});
            }
            const DeviceDrawing drawing = drawRecorder(place, recorder, true, 0.25);
            for (const Shape& shape : drawing.shapes) {
                Assertions::assertTrue(shape.x0 >= place.x && shape.x1 <= place.x + place.width && shape.y0 >= place.y && shape.y1 <= place.y + place.height, "all is in its place");
            }
            Assertions::assertEqual(std::string{"loop.wbrec\n40 frames, 1.0 MiB"}, wordsOf(drawing, "loop.wbrec"));
            // The strokes of the actions, the newest first: 1 mm at half of the reach to the right, none in the middle, 2 mm at the left edge.
            std::vector<Shape> strokes = coloured(drawing, DeviceColours::commanded);
            Assertions::require(strokes.size() == 4 && strokes[0].kind == Shape::Kind::Line, "a stroke for each frame, and the bar");
            const Shape bar = strokes.back();
            strokes.pop_back();
            std::vector<Shape> boxes = coloured(drawing, DeviceColours::line);
            Assertions::require(boxes.size() == 3, "two boxes of older frames, and the outline of the bar");
            const Shape outline = boxes.back();
            const float cell = boxes[1].x0 - boxes[0].x0;
            const float newest = middleOf(boxes[0]) - cell;
            const float reach = middleOf(boxes[1]) - strokes[2].x0;
            Assertions::assertTrue(reach > 0.25F * cell && strokes[2].x0 > boxes[1].x0, "the largest is at the left edge of its box, and inside it");
            Assertions::assertNear(static_cast<double>(middleOf(boxes[0])), static_cast<double>(strokes[1].x0), 1e-3, "a probe that did not move is in the middle");
            Assertions::assertNear(0.5 * static_cast<double>(reach), static_cast<double>(strokes[0].x0 - newest), 1e-3, "half the motion, the other way, is half as far on the other side");
            Assertions::assertEqual(std::string{"the last 3 written, from frame 39 back to frame 37\namber: how far the probe had moved, 2.00 mm at the edge of a box"}, wordsOf(drawing, "the last 3"));
            // 1 MiB written where 3 are left: a quarter. 192 frames more, at 30 a second.
            Assertions::assertNear(0.25, static_cast<double>((bar.x1 - bar.x0) / (outline.x1 - outline.x0)), 1e-5, "the bar is what the file holds in the room it had");
            Assertions::assertEqual(std::string{"3.0 MiB left where the file is, room for 6 seconds more"}, wordsOf(drawing, "3.0 MiB"));
            Assertions::assertEqual(2U, coloured(drawing, DeviceColours::moving).size());
            Assertions::assertTrue(rowOf(drawing, "File") == "/somewhere/loop.wbrec" && rowOf(drawing, "Its data").starts_with("simulated") && rowOf(drawing, "Room left").contains("6 seconds more at 30 frames a second"), rowOf(drawing, "Room left"));

            // Without actions, without an answer of the storage, before the first frame.
            const DeviceDrawing bare = drawRecorder(place, {.file = "a.wbrec", .framesPerSecond = 30.0}, false, 0.25);
            Assertions::assertTrue(coloured(bare, DeviceColours::commanded).empty() && coloured(bare, DeviceColours::moving).empty() && !wordsOf(bare, "no frame written yet").empty() &&
                                       !wordsOf(bare, "the storage of the file does not say").empty() && rowOf(bare, "Room left") == "the storage of the file does not say" && rowOf(bare, "Actions").starts_with("none"),
                                   "nothing is drawn of what is not known");
            recorder.withActions = false;
            for (FrameWritten& frame : recorder.past) {
                frame.movedMetres.reset();
            }
            Assertions::assertTrue(wordsOf(drawRecorder(place, recorder, true, 0.0), "the last 3").ends_with("no action is written with them") && coloured(drawRecorder(place, recorder, true, 0.0), DeviceColours::commanded).size() == 1,
                                   "a recording without actions has no stroke");
            const DeviceDrawing small = drawRecorder({0.0F, 0.0F, 200.0F, 100.0F}, recorder, true, 0.0);
            Assertions::assertTrue(small.shapes.size() == 1 && small.captions.size() == 1 && small.captions[0].text.contains("too small") && !small.rows.empty(), "a view too small says so, and keeps its lines");
        })
        .Execute();
}};

} // namespace
