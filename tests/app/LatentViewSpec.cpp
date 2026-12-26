// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the view of the latents: the directions rows of numbers vary along, on rows
//       whose directions are chosen; the drawing, from latents whose every figure is chosen; and
//       the trace a session keeps of the latents of a committed model while someone looks.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.compute.backend;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.latentview;
import worldbolt.app.conductor;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using Shape = compute::VulkanBackend::Shape;

const std::filesystem::path fourth = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v4.safetensors";

const speclab::Register findsDirections{"The directions along which rows vary most are found, with what each holds", "app,unit", [] {
    return speclab::Test("APP-LATENTVIEW-001")
        .Then("rows spread along two chosen directions give them back, largest first, with their shares, and a row is placed along them", [] {
            // Two directions at right angles in five numbers; the rows vary four times more along the first than along the second.
            const std::vector<double> first{0.6, 0.0, 0.8, 0.0, 0.0};
            const std::vector<double> second{0.0, 1.0, 0.0, 0.0, 0.0};
            const std::vector<double> centre{10.0, -3.0, 0.5, 7.0, 0.0};
            // Every pair of four places along each, so that the two do not vary together: 16 rows.
            std::vector<std::vector<double>> rows;
            std::vector<std::array<double, 2>> along;
            for (const double a : {-4.0, -2.0, 2.0, 4.0}) {
                for (const double b : {-2.0, -1.0, 1.0, 2.0}) {
                    along.push_back({a, b});
                    std::vector<double> made = centre;
                    for (std::size_t i = 0; i < made.size(); ++i) {
                        made[i] += a * first[i] + b * second[i];
                    }
                    rows.push_back(std::move(made));
                }
            }
            const auto axes = principalAxes(rows, 3);
            Assertions::require(axes.has_value(), "the directions must be found: {}", axes ? "" : axes.error().message);
            Assertions::require(axes->axes.size() == 3 && axes->shares.size() == 3, "three directions were asked");
            for (std::size_t i = 0; i < first.size(); ++i) {
                Assertions::assertNear(first[i], axes->axes[0][i], 1e-9, "the first direction is the one the rows vary most along");
                Assertions::assertNear(second[i], axes->axes[1][i], 1e-9, "the second is the other");
                Assertions::assertNear(0.0, axes->axes[2][i], 1e-9, "and there is no third: nothing varies along it");
            }
            // The places along the first are twice those along the second: variances of 10 and 2.5, four to one.
            Assertions::assertNear(0.8, axes->shares[0], 1e-9, "the first holds four fifths of the variation");
            Assertions::assertNear(0.2, axes->shares[1], 1e-9, "the second one fifth");
            Assertions::assertNear(1.0, axes->shares[0] + axes->shares[1], 1e-9, "together they hold all of it");
            Assertions::assertNear(0.0, axes->shares[2], 1e-9, "and the third nothing");
            // A row is placed along them from the centre of the rows, which is near the centre they were drawn about.
            const std::vector<double> placed = axes->project(rows[5]);
            const std::vector<double> middle = axes->project(axes->centre);
            Assertions::assertTrue(std::abs(middle[0]) < 1e-9 && std::abs(middle[1]) < 1e-9, "the centre is at the middle");
            Assertions::assertNear(along[5][0], placed[0], 1e-9, "a row is where it was put along the first direction");
            Assertions::assertNear(along[5][1], placed[1], 1e-9, "and along the second");

            // The same rows among many more numbers than there are rows: the same directions, found among the rows.
            std::vector<std::vector<double>> wide;
            for (const std::vector<double>& row : rows) {
                std::vector<double> longer(200, 1.5);
                std::ranges::copy(row, longer.begin() + 90);
                wide.push_back(std::move(longer));
            }
            const auto among = principalAxes(wide, 3);
            Assertions::require(among.has_value(), "the directions must be found among more numbers than rows");
            for (std::size_t i = 0; i < 200; ++i) {
                Assertions::assertNear(i >= 90 && i < 95 ? axes->axes[0][i - 90] : 0.0, among->axes[0][i], 1e-9, "the same first direction");
                Assertions::assertNear(i >= 90 && i < 95 ? axes->axes[1][i - 90] : 0.0, among->axes[1][i], 1e-9, "the same second");
                Assertions::assertNear(0.0, among->axes[2][i], 1e-9, "and no third");
            }
            Assertions::assertNear(axes->shares[0], among->shares[0], 1e-9, "which holds as much");
            Assertions::assertNear(axes->shares[1], among->shares[1], 1e-9, "and so does the second");

            // Rows that vary along one number only, which a search started evenly among the numbers could miss or not:
            // every direction is found whatever it is.
            std::vector<std::vector<double>> lone;
            for (const double a : {-1.0, 1.0, -3.0, 3.0}) {
                lone.push_back({5.0, 5.0, a, 5.0});
            }
            const auto single = principalAxes(lone, 2);
            Assertions::require(single.has_value(), "the directions must be found");
            Assertions::assertTrue(single->axes[0] == std::vector<double>{0.0, 0.0, 1.0, 0.0} && single->shares[0] == 1.0 && single->shares[1] == 0.0,
                                   "a single number that varies is the one direction, and holds everything");
            // Two directions that hold the same: both are found, at right angles.
            std::vector<std::vector<double>> even;
            for (const double a : {-1.0, 1.0}) {
                for (const double b : {-1.0, 1.0}) {
                    even.push_back({a, b, 0.0});
                }
            }
            const auto both = principalAxes(even, 2);
            Assertions::require(both.has_value(), "the directions must be found");
            Assertions::assertNear(0.5, both->shares[0], 1e-12, "each of two equal directions holds half");
            Assertions::assertNear(0.5, both->shares[1], 1e-12, "each of two equal directions holds half");
            Assertions::assertNear(0.0, both->axes[0][0] * both->axes[1][0] + both->axes[0][1] * both->axes[1][1], 1e-12, "and they are at right angles");

            const std::vector<std::vector<double>> one{{1.0, 2.0}};
            Assertions::assertTrue(!principalAxes(one).has_value(), "one row has no direction");
            const std::vector<std::vector<double>> uneven{{1.0, 2.0}, {1.0}};
            Assertions::assertTrue(!principalAxes(uneven).has_value(), "rows of two lengths are refused");
            const std::vector<std::vector<double>> same{{1.0, 2.0}, {1.0, 2.0}, {1.0, 2.0}};
            const auto still = principalAxes(same);
            Assertions::require(still.has_value() && still->shares[0] == 0.0, "rows that do not vary have directions that hold nothing");
        })
        .Execute();
}};

std::vector<Shape> coloured(const DeviceDrawing& drawing, std::uint32_t colour, bool withoutOpacity = false) {
    std::vector<Shape> found;
    std::ranges::copy_if(drawing.shapes, std::back_inserter(found), [&](const Shape& shape) {
        return withoutOpacity ? (shape.colour & 0x00FFFFFFU) == (colour & 0x00FFFFFFU) : shape.colour == colour;
    });
    return found;
}

std::string wordsOf(const DeviceDrawing& drawing, std::string_view start) {
    const auto found = std::ranges::find_if(drawing.captions, [&](const Caption& caption) { return caption.text.starts_with(start); });
    return found != drawing.captions.end() ? found->text : std::string{};
}

const speclab::Register drawsLatents{"The latents are drawn along their two directions, and say how much those hold", "app,unit", [] {
    return speclab::Test("APP-LATENTVIEW-002")
        .Then("the paths are placed at one scale about the middle, the newest step marked, each patch coloured by its side, and what is not ready is said", [] {
            LatentsShown latents;
            latents.gathered = 80;
            latents.fitAfter = 50;
            latents.fitted = true;
            latents.shares = {0.93, 0.04};
            latents.latent = 64;
            latents.ofLast = {{-2.0F, 0.0F}, {0.0F, 1.0F}, {2.0F, 0.0F}};
            latents.predicted = {{0.0F, -4.0F}, {1.0F, 0.0F}};
            latents.across = 2;
            latents.patches = {-1.0F, 0.0F, 0.5F, 1.0F};
            const Area area{100.0F, 50.0F, 640.0F, 400.0F};
            const DeviceDrawing drawing = drawLatents(area, latents);

            // The plot is a square: its frame is the outline of the colour of a frame.
            const auto frames = coloured(drawing, LatentColours::frame);
            const auto plot = std::ranges::find_if(frames, [](const Shape& shape) { return shape.outline > 0.0F; });
            Assertions::require(plot != frames.end(), "the plot has a frame");
            const float side = plot->x1 - plot->x0;
            Assertions::assertNear(static_cast<double>(side), static_cast<double>(plot->y1 - plot->y0), 1e-3, "the plot is a square: both directions at one scale");
            const float centreX = 0.5F * (plot->x0 + plot->x1);
            const float centreY = 0.5F * (plot->y0 + plot->y1);
            // The farthest point from the middle, 4 along the second direction, is 0.46 of the side away; the others in proportion.
            const float unit = 0.46F * side / 4.0F;
            const auto blue = coloured(drawing, LatentColours::ofLast, true);
            const auto amber = coloured(drawing, LatentColours::predicted, true);
            std::vector<Shape> blueStrokes;
            std::ranges::copy_if(blue, std::back_inserter(blueStrokes), [&](const Shape& shape) { return shape.kind == Shape::Kind::Line && shape.x1 <= plot->x1; });
            std::vector<Shape> amberStrokes;
            std::ranges::copy_if(amber, std::back_inserter(amberStrokes), [&](const Shape& shape) { return shape.kind == Shape::Kind::Line && shape.x1 <= plot->x1; });
            Assertions::require(blueStrokes.size() == 2 && amberStrokes.size() == 1, "three steps are two strokes, two steps one");
            Assertions::assertTrue(std::abs(blueStrokes[0].x0 - (centreX - 2.0F * unit)) < 0.01F && std::abs(blueStrokes[0].y0 - centreY) < 0.01F &&
                                       std::abs(blueStrokes[0].x1 - centreX) < 0.01F && std::abs(blueStrokes[0].y1 - (centreY - unit)) < 0.01F,
                                   "the first direction goes across and the second up, from the middle");
            Assertions::assertTrue(std::abs(amberStrokes[0].y0 - (centreY + 4.0F * unit)) < 0.01F && std::abs(amberStrokes[0].x1 - (centreX + unit)) < 0.01F,
                                   "the path predicted is at the same scale");
            Assertions::assertTrue((blueStrokes[0].colour >> 24) < (blueStrokes[1].colour >> 24) && (blueStrokes[1].colour >> 24) == 0xFFU,
                                   "an older step is fainter, and the last stroke is whole");
            // The newest step of each path is marked where it is.
            const auto marks = coloured(drawing, LatentColours::newest);
            Assertions::require(marks.size() == 2, "the newest step of each path is marked");
            Assertions::assertTrue(std::abs(0.5F * (marks[0].x0 + marks[0].x1) - (centreX + 2.0F * unit)) < 0.01F &&
                                       std::abs(0.5F * (marks[1].x0 + marks[1].x1) - (centreX + unit)) < 0.01F,
                                   "at the last point of its path");
            Assertions::assertEqual("the mean latents of each step, of the last frame and predicted, along the two directions that hold 93 % and 4 % of what the "
                                    "two together vary by",
                                    wordsOf(drawing, "the mean latent"));

            // The four patches, to the right of the plot: blue, dark, half amber, amber.
            std::vector<Shape> cells;
            std::ranges::copy_if(drawing.shapes, std::back_inserter(cells), [&](const Shape& shape) { return shape.kind == Shape::Kind::Box && shape.x0 > plot->x1 && shape.outline == 0.0F; });
            Assertions::require(cells.size() == 4, "one square for each patch, not {}", cells.size());
            Assertions::assertTrue(cells[0].colour == LatentColours::ofLast && cells[1].colour == LatentColours::nothing && cells[3].colour == LatentColours::predicted,
                                   "a patch is coloured by its side of the first direction, and dark at the middle");
            Assertions::assertEqual(between(LatentColours::nothing, LatentColours::predicted, 0.5F), cells[2].colour);
            Assertions::assertTrue(cells[1].x0 > cells[0].x0 && cells[2].y0 > cells[0].y0 && std::abs(cells[2].x0 - cells[0].x0) < 0.01F, "in the order of the rows of the frame");
            for (const Caption& caption : drawing.captions) {
                Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 && caption.y + caption.height <= 1.0,
                                       std::format("the words '{}' are in the view", caption.text.substr(0, 24)));
            }
            Assertions::assertTrue(!drawing.rows.empty() && drawing.rows.back().first == "Cost", "the rows say what the view costs");

            // A patch that was picked: its square is framed, and its own path is drawn about its own middle, at the scale of the others.
            LatentsShown picking = latents;
            picking.patch = 8;
            picking.picked = 2;
            picking.pickedPath = {{100.0F, 50.0F}, {104.0F, 50.0F}, {102.0F, 56.0F}}; // far from the means: its middle is (102, 52)
            const DeviceDrawing picked = drawLatents(area, picking);
            const auto green = coloured(picked, LatentColours::picked, true);
            std::vector<Shape> greenStrokes;
            std::ranges::copy_if(green, std::back_inserter(greenStrokes), [](const Shape& shape) { return shape.kind == Shape::Kind::Line; });
            Assertions::require(greenStrokes.size() == 2, "three steps of the picked patch are two strokes");
            Assertions::assertTrue(std::abs(greenStrokes[0].x0 - (centreX - 2.0F * unit)) < 0.01F && std::abs(greenStrokes[0].y0 - (centreY + 2.0F * unit)) < 0.01F &&
                                       std::abs(greenStrokes[1].x1 - centreX) < 0.01F && std::abs(greenStrokes[1].y1 - (centreY - 4.0F * unit)) < 0.01F,
                                   "the path of the picked patch is drawn about its own middle, at the scale of the two others");
            const auto frameOfPicked = std::ranges::find_if(green, [](const Shape& shape) { return shape.kind == Shape::Kind::Box && shape.outline > 0.0F; });
            Assertions::require(frameOfPicked != green.end(), "the square of the picked patch is framed");
            Assertions::assertTrue(std::abs(frameOfPicked->x0 + 1.0F - (cells[2].x0 - 0.5F)) < 0.01F && std::abs(frameOfPicked->y0 + 1.0F - (cells[2].y0 - 0.5F)) < 0.01F,
                                   "the frame is around the third square: the first of the second row");
            Assertions::assertTrue(wordsOf(picked, "blue:").ends_with("green: the patch picked, about its own middle"), "the words say what the green path is");
            const auto pickedRow = std::ranges::find(picked.rows, "Picked", &std::pair<std::string, std::string>::first);
            Assertions::require(pickedRow != picked.rows.end() && pickedRow->second.starts_with("the patch of column 1 and row 2 of the frame"), "the row says which patch");
            const auto noneRow = std::ranges::find(drawing.rows, "Picked", &std::pair<std::string, std::string>::first);
            Assertions::require(noneRow != drawing.rows.end() && noneRow->second.starts_with("no patch"), "and that none is picked when none is");

            // The pointer goes by the same places as the drawing: the middle of each square is that patch, and beside them nothing.
            for (std::size_t patch = 0; patch < 4; ++patch) {
                const auto at = patchAt(area, latents, 0.5F * (cells[patch].x0 + cells[patch].x1), 0.5F * (cells[patch].y0 + cells[patch].y1));
                Assertions::require(at.has_value() && *at == patch, "the middle of square {} is patch {}", patch, patch);
            }
            Assertions::assertTrue(!patchAt(area, latents, centreX, centreY).has_value(), "the plot of the paths is no patch");
            Assertions::assertTrue(!patchAt(area, latents, cells[3].x1 + 3.0F, cells[3].y1 + 3.0F).has_value(), "past the last square there is none");
            Assertions::assertTrue(!patchAt(area, {}, cells[0].x0 + 1.0F, cells[0].y0 + 1.0F).has_value(), "and before the directions are fitted there are no squares to point at");

            // Before the directions are fitted, and in a view too small, nothing is drawn that could be misread.
            LatentsShown gathering;
            gathering.gathered = 12;
            gathering.fitAfter = 50;
            const DeviceDrawing waiting = drawLatents(area, gathering);
            Assertions::assertTrue(waiting.shapes.size() == 1 && wordsOf(waiting, "12 of") == "12 of the 50 steps after which the two directions are fitted",
                                   "before the fit, the view says how far it is");
            Assertions::assertEqual("no latents yet: the model has to observe two frames", wordsOf(drawLatents(area, {}), "no latents"));
            const DeviceDrawing small = drawLatents({0.0F, 0.0F, 200.0F, 120.0F}, latents);
            Assertions::assertTrue(small.shapes.size() == 1 && wordsOf(small, "this view") == "this view is too small for the latents: enlarge it", "a view too small says so");
            Assertions::assertTrue(drawLatents({0.0F, 0.0F, 0.0F, 0.0F}, latents).shapes.empty(), "and a view with no size draws nothing");
        })
        .Execute();
}};

const speclab::Register followsLatents{"A session's latents are followed while someone looks, and only then", "app,integration", [] {
    return speclab::Test("APP-LATENTVIEW-003")
        .Then("not wanted, the trace keeps nothing and the session measures the same; wanted, it fits its directions once and shows the cavity among the patches", [] {
            LatentsShown resumed;
            const auto measured = [&](bool wanted, LatentsShown* shown) {
                auto model = PatchPredictor::load(fourth, std::make_shared<compute::ReferenceBackend>());
                Assertions::require(model.has_value(), "the committed weights must give a model");
                auto source = SimulatedUltrasoundSource::create({.frameCount = 78, .seed = 100});
                Assertions::require(source.has_value(), "the source must be creatable");
                MetricsSink metrics;
                LatentTrace trace{**model};
                trace.want(wanted);
                Session session{**source, **model};
                session.attach(metrics);
                session.attach(trace);
                Assertions::require(session.run(70).has_value(), "the session must run");
                if (shown != nullptr) {
                    *shown = trace.shown();
                }
                const double error = metrics.statistics().meanSquaredError;
                if (wanted) {
                    // Nobody looks for five steps, then someone does for three: the path starts again, along the same directions.
                    trace.want(false);
                    Assertions::require(session.run(5).has_value(), "the session must run on");
                    trace.want(true);
                    trace.want(true);
                    Assertions::require(session.run(3).has_value(), "the session must run on");
                    resumed = trace.shown();
                }
                return error;
            };
            LatentsShown unseen;
            LatentsShown seen;
            const double without = measured(false, &unseen);
            const double with = measured(true, &seen);
            Assertions::assertEqual(without, with);
            Assertions::assertTrue(unseen.gathered == 0 && !unseen.fitted && unseen.ofLast.empty(), "a trace nobody looks at keeps nothing");

            // 70 frames: the model has latents from its third step on.
            Assertions::assertEqual(68U, seen.gathered);
            Assertions::assertTrue(seen.fitted && seen.fitAfter == LatentTrace::fitAfterSteps && seen.latent == 64 && seen.across == 16, "the directions are fitted, once");
            Assertions::assertTrue(seen.ofLast.size() == 68 && seen.predicted.size() == 68 && seen.patches.size() == 256, "a point for each step, a value for each patch");
            std::println("the latents of version 4 on the simulated source: the two directions hold {:.0f} % and {:.0f} % of what the mean latent varies by",
                         seen.shares[0] * 100.0, seen.shares[1] * 100.0);
            Assertions::assertTrue(seen.shares[0] > 0.5 && seen.shares[0] + seen.shares[1] <= 1.0 + 1e-9 && seen.shares[1] > 0.0 && seen.shares[1] < seen.shares[0],
                                   "the first direction holds more than half of the variation, and the second less than the first");
            // The cavity is in the middle of the frame: its patches are far along the first direction, those of the corners are not.
            const auto at = [&](std::size_t row, std::size_t column) { return std::abs(seen.patches[row * 16 + column]); };
            const float middle = (at(7, 7) + at(7, 8) + at(8, 7) + at(8, 8)) / 4.0F;
            const float corners = (at(0, 0) + at(0, 15) + at(15, 0) + at(15, 15)) / 4.0F;
            Assertions::assertTrue(middle > 3.0F * corners, std::format("the patches of the cavity stand out: {} against {} at the corners", middle, corners));
            // The path goes back and forth with the cavity: over the steps kept it covers both sides of the middle.
            const auto [least, most] = std::ranges::minmax(seen.ofLast, {}, [](const std::array<float, 2>& point) { return point[0]; });
            Assertions::assertTrue(least[0] < 0.0F && most[0] > 0.0F, "the mean latent goes to both sides of the middle along the first direction");

            // After a gap the path is of the steps since someone looked again, and is not joined to what was before.
            Assertions::assertTrue(resumed.fitted && resumed.shares == seen.shares, "the directions are kept across a gap");
            Assertions::assertTrue(resumed.ofLast.size() == 3 && resumed.predicted.size() == 3 && resumed.gathered == 71,
                                   std::format("after a gap the path starts again: {} points", resumed.ofLast.size()));
            // A picked patch is followed from the step after it was picked, and a patch the frame does not have is let go.
            {
                auto model = PatchPredictor::load(fourth, std::make_shared<compute::ReferenceBackend>());
                auto source = SimulatedUltrasoundSource::create({.frameCount = 62, .seed = 100});
                Assertions::require(model.has_value() && source.has_value(), "the model and the source must be made");
                LatentTrace trace{**model};
                trace.want(true);
                trace.pick(7 * 16 + 8);
                Session session{**source, **model};
                session.attach(trace);
                Assertions::require(session.run(55).has_value(), "the session must run");
                const LatentsShown fifty = trace.shown();
                // The directions are fitted at the fiftieth step with latents, the 52nd of the session: the picked patch has a path from then on.
                Assertions::assertTrue(fifty.picked == std::size_t{7 * 16 + 8} && fifty.pickedPath.size() == 4 && fifty.patch == 8,
                                       std::format("the picked patch has a point for each step since the directions were fitted: {}", fifty.pickedPath.size()));
                Assertions::assertTrue(fifty.pickedPath.back()[0] == fifty.patches[7 * 16 + 8], "its last point is where its square says it is");
                trace.pick(3);
                Assertions::require(session.run(2).has_value(), "the session must run on");
                Assertions::assertTrue(trace.shown().picked == std::size_t{3} && trace.shown().pickedPath.size() == 2, "another patch starts another path");
                trace.pick(4096);
                Assertions::require(session.run(1).has_value(), "the session must run on");
                Assertions::assertTrue(!trace.shown().picked.has_value() && trace.shown().pickedPath.empty(), "a patch the frame does not have is let go");
            }
            // Only the last steps are kept.
            Assertions::assertTrue(LatentTrace::stepsKept >= 68, "this run is shorter than what is kept");
        })
        .Then("a conducted session offers the latents of a learned model, and keeps whether they are wanted when it is started again", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.frames = 0;
            {
                auto plain = Conductor::create(options, nullptr);
                if (!plain) {
                    Assertions::require(plain.error().code == ErrorCode::Unsupported, "only a machine without a card refuses: {}", plain.error().message);
                    return;
                }
                Assertions::assertTrue(!(*plain)->state().hasLatents && !(*plain)->latents().has_value(), "persistence has no latents");
            }
            options.model = ModelKind::Learned;
            options.weights = fourth;
            options.backend = BackendKind::Reference;
            auto made = Conductor::create(options, nullptr);
            Assertions::require(made.has_value(), "the session must be conducted: {}", made ? "" : made.error().message);
            Conductor& conductor = **made;
            Assertions::assertTrue(conductor.state().hasLatents && conductor.latents().has_value(), "a learned model has latents");
            for (int step = 0; step < 5; ++step) {
                Assertions::require(conductor.tick().has_value(), "a step must run");
            }
            Assertions::assertEqual(0U, conductor.latents()->gathered);
            conductor.wantLatents(true);
            for (int step = 0; step < 5; ++step) {
                Assertions::require(conductor.tick().has_value(), "a step must run");
            }
            Assertions::assertEqual(5U, conductor.latents()->gathered);
            Assertions::require(conductor.restart().has_value(), "the session must start again");
            Assertions::assertEqual(0U, conductor.latents()->gathered);
            for (int step = 0; step < 4; ++step) {
                Assertions::require(conductor.tick().has_value(), "a step must run");
            }
            Assertions::assertEqual(2U, conductor.latents()->gathered);
            conductor.wantLatents(false);
            Assertions::require(conductor.tick().has_value(), "a step must run");
            Assertions::assertEqual(2U, conductor.latents()->gathered);
            // A patch that was picked stays picked when the session is started again.
            conductor.pickPatch(5);
            Assertions::assertTrue(conductor.latents()->picked == std::size_t{5}, "the patch is picked");
            Assertions::require(conductor.restart().has_value(), "the session must start again");
            Assertions::assertTrue(conductor.latents()->picked == std::size_t{5}, "and still is after the session started again");
            conductor.pickPatch(std::nullopt);
            Assertions::assertTrue(!conductor.latents()->picked.has_value(), "until it is let go");
            conductor.wantLatents(false);
            Assertions::require(conductor.tick().has_value() && conductor.tick().has_value() && conductor.tick().has_value(), "steps must run");
            // Looked at again before its directions are fitted, it gathers afresh: they are fitted on steps that follow each other.
            conductor.wantLatents(true);
            Assertions::require(conductor.tick().has_value(), "a step must run");
            Assertions::assertEqual(1U, conductor.latents()->gathered);
        })
        .Execute();
}};

} // namespace
