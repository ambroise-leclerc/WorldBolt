// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the graph of a session placed on the hardware: that each brick is drawn where
//       it is computed, that what is moved is said with its numbers, and that a place that is
//       pressed is the one that is drawn there.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.modelview;
import worldbolt.app.conductor;
import worldbolt.app.graphview;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using Shape = compute::VulkanBackend::Shape;

const speclab::Register placedWhereComputed{"The graph of a session draws each brick where it is computed", "app,unit", [] {
    return speclab::Test("APP-GRAPH-001")
        .Then("each brick is in the row of its backend and in no other, a time is shown only when it was measured, what is moved is listed with its numbers, and a line is red when it goes to another backend or to a card; the last frame is moved a second time only when the decoder is not where the encoder is; a place under a point is the one drawn there; a rule has no place, and a view too small says so", [] {
            const Area where{10.0F, 20.0F, 900.0F, 420.0F};
            ConductedWith with;
            with.stream.geometry = {128, 128};
            with.bricks = BricksShown{.bricks = {.patch = 8, .pixels = 64, .latent = 32, .encoderHidden = 128, .predictorInputs = 128, .predictorHidden = 128, .decoderHidden = 128},
                                      .geometry = {128, 128},
                                      .computedBy = "what computes them"};
            const auto moved = [](const DeviceDrawing& drawn, std::string_view label) { return std::ranges::count(drawn.rows, label, [](const auto& row) -> std::string_view { return row.first; }); };
            const auto red = [](const DeviceDrawing& drawn) {
                return std::ranges::count_if(drawn.shapes, [](const Shape& shape) { return shape.kind == Shape::Kind::Line && shape.colour == ModelColours::crossing; });
            };
            // The words of a brick, and the place of the view they are written in.
            const auto placeOf = [&](const DeviceDrawing& drawn, std::string_view brick) {
                const auto found = std::ranges::find_if(drawn.captions, [&](const Caption& caption) { return caption.text.starts_with(brick); });
                Assertions::require(found != drawn.captions.end(), "the {} is in the graph", brick);
                const auto place = graphPlaceAt(where, where.x + static_cast<float>(found->x + 0.5 * found->width) * where.width, where.y + static_cast<float>(found->y + 0.5 * found->height) * where.height);
                Assertions::require(place.has_value(), "and in a place that can be pressed");
                return *place;
            };
            std::size_t looked = 0;
            for (const auto& [one, wordsOfOne] : graphRows) {
                for (const auto& [other, wordsOfOther] : graphRows) {
                    const BricksPlaced placed{.on = {one, other, one}};
                    const DeviceDrawing drawn = drawGraph(where, with, "a model", placed);
                    for (std::size_t brick = 0; brick < graphBricks.size(); ++brick) {
                        const GraphPlace place = placeOf(drawn, graphBricks[brick]);
                        Assertions::require(place.brick == brick && place.on == placed.on[brick], "the {} is drawn where it is computed", graphBricks[brick]);
                    }
                    const long crossings = (computesOnACard(one) ? 2 : 0) + (one != other ? 2 : 0);
                    Assertions::require(red(drawn) == 5 * crossings && moved(drawn, "Moved, and crosses") == crossings && moved(drawn, "Moved") == 4 - crossings, "five strokes for each of {} that cross", crossings);
                    ++looked;
                }
            }
            Assertions::assertEqual(25U, looked);

            // The decoder elsewhere: the last frame goes there too. The sizes: 256 patches of 64 pixels, latents of 32.
            const DeviceDrawing apart = drawGraph(where, with, "a model", BricksPlaced{.on = {BackendKind::Avx2, BackendKind::Avx2, BackendKind::Vulkan}});
            std::vector<std::string> crosses;
            for (const auto& [label, value] : apart.rows) {
                if (label == "Moved, and crosses") {
                    crosses.push_back(value);
                }
            }
            Assertions::assertTrue(crosses == std::vector<std::string>{"the latents predicted to the decoder, 8192 numbers", "the last frame once more, to the decoder, which adds the change to it, 16384 numbers",
                                                                       "the frame predicted to the program, 16384 numbers"} &&
                                       moved(apart, "Moved") == 2,
                                   "what goes to the card and back is said, with its numbers");

            const auto says = [](const DeviceDrawing& drawn, std::string_view text) { return std::ranges::any_of(drawn.captions, [&](const Caption& caption) { return caption.text.contains(text); }); };
            const BricksPlaced all{.on = {BackendKind::Avx2, BackendKind::Avx2, BackendKind::Avx2}};
            BrickTimes times{.seconds = {1e-3, 2e-3, 3e-3}, .runs = 0};
            Assertions::assertTrue(!says(drawGraph(where, with, "a model", all, &times), " ms"), "a brick that did not run has no time");
            times.runs = 4;
            const DeviceDrawing timed = drawGraph(where, with, "a model", all, &times, "no card is here");
            Assertions::assertTrue(says(timed, "encoder\n1.000 ms") && says(timed, "predictor\n2.000 ms") && says(timed, "decoder\n3.000 ms"), "its time is beside its name");
            Assertions::assertTrue(timed.rows[0].first == "Refused" && timed.rows[0].second.ends_with("no card is here") && moved(apart, "Refused") == 0, "why a place was refused is said first");

            const DeviceDrawing rule = drawGraph(where, with, "persistence", std::nullopt, &times);
            Assertions::assertTrue(says(rule, "persistence\na rule") && !says(rule, "encoder") && red(rule) == 0 && moved(rule, "Moved") == 0, "a rule is followed by the program");

            Assertions::assertTrue(!graphPlaceAt(where, where.x + 2.0F, where.y + 2.0F) && !graphPlaceAt(where, where.x + 0.5F * where.width, where.y + 20.0F), "the edge and the row of the program take no brick");
            const Area small{0.0F, 0.0F, graphLeastWidth - 1.0F, 420.0F};
            Assertions::assertTrue(says(drawGraph(small, with, "a model", all), "too small"), "too small, the view says so");
            for (float x = 0.0F; x < small.width; x += 20.0F) {
                for (float y = 0.0F; y < small.height; y += 20.0F) {
                    Assertions::require(!graphPlaceAt(small, x, y), "and has no place to press");
                }
            }
            // What is drawn stays in its area.
            for (const Shape& shape : apart.shapes) {
                Assertions::require(shape.x0 >= where.x && std::max(shape.x0, shape.x1) <= where.x + where.width && std::min(shape.y0, shape.y1) >= where.y && std::max(shape.y0, shape.y1) <= where.y + where.height,
                                    "a shape is in the view: {}, {} to {}, {}", shape.x0, shape.y0, shape.x1, shape.y1);
            }
        })
        .Execute();
}};

} // namespace
