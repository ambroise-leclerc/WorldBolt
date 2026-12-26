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
import worldbolt.app.experimentview;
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
            Options simulated;
            simulated.source = SourceKind::Simulated;
            const std::vector<GraphOffer> sources = graphSources(simulated);
            // The words of a brick, and the place of the view they are written in.
            const auto placeOf = [&](const DeviceDrawing& drawn, const std::optional<BricksPlaced>& placed, std::string_view brick) {
                const auto found = std::ranges::find_if(drawn.captions, [&](const Caption& caption) { return caption.text.starts_with(brick); });
                Assertions::require(found != drawn.captions.end(), "the {} is in the graph", brick);
                const auto place = graphPlaceAt(graphPlaces(where, sources, placed), where.x + static_cast<float>(found->x + 0.5 * found->width) * where.width, where.y + static_cast<float>(found->y + 0.5 * found->height) * where.height);
                Assertions::require(place.has_value(), "and in a place that can be pressed");
                return *place;
            };
            std::size_t looked = 0;
            for (const auto& [one, wordsOfOne] : graphRows) {
                for (const auto& [other, wordsOfOther] : graphRows) {
                    const BricksPlaced placed{.on = {one, other, one}};
                    const DeviceDrawing drawn = drawGraph(where, with, "a model", sources, placed);
                    for (std::size_t brick = 0; brick < graphBricks.size(); ++brick) {
                        const GraphOffer place = placeOf(drawn, placed, graphBricks[brick]);
                        Assertions::require(place.joined && place.control == std::format("model:{}", graphBricks[brick]) && place.value == nameOf(placed.on[brick]), "the {} is drawn where it is computed", graphBricks[brick]);
                    }
                    const long crossings = (computesOnACard(one) ? 2 : 0) + (one != other ? 2 : 0);
                    Assertions::require(red(drawn) == 5 * crossings && moved(drawn, "Moved, and crosses") == crossings && moved(drawn, "Moved") == 4 - crossings, "five strokes for each of {} that cross", crossings);
                    ++looked;
                }
            }
            Assertions::assertEqual(25U, looked);

            // The decoder elsewhere: the last frame goes there too. The sizes: 256 patches of 64 pixels, latents of 32.
            const DeviceDrawing apart = drawGraph(where, with, "a model", sources, BricksPlaced{.on = {BackendKind::Avx2, BackendKind::Avx2, BackendKind::Vulkan}});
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
            Assertions::assertTrue(!says(drawGraph(where, with, "a model", sources, all, &times), " ms"), "a brick that did not run has no time");
            times.runs = 4;
            const DeviceDrawing timed = drawGraph(where, with, "a model", sources, all, &times, "no card is here");
            Assertions::assertTrue(says(timed, "encoder\n1.000 ms") && says(timed, "predictor\n2.000 ms") && says(timed, "decoder\n3.000 ms"), "its time is beside its name");
            Assertions::assertTrue(timed.rows[0].first == "Refused" && timed.rows[0].second.ends_with("no card is here") && moved(apart, "Refused") == 0, "why a place was refused is said first");

            const DeviceDrawing rule = drawGraph(where, with, "persistence", sources, std::nullopt, &times);
            Assertions::assertTrue(says(rule, "persistence\na rule") && !says(rule, "encoder") && red(rule) == 0 && moved(rule, "Moved") == 0, "a rule is followed by the program");

            const auto places = graphPlaces(where, sources, all);
            Assertions::assertTrue(places.size() == 2 + 15 && !graphPlaceAt(places, where.x + 2.0F, where.y + 2.0F) && !graphPlaceAt(places, where.x + 0.5F * where.width, where.y + 20.0F), "the edge and the middle of the program are no place");
            Assertions::assertTrue(graphPlaces(where, sources, std::nullopt).size() == 2, "a rule has no brick to place");
            const Area small{0.0F, 0.0F, graphLeastWidth - 1.0F, 420.0F};
            Assertions::assertTrue(says(drawGraph(small, with, "a model", sources, all), "too small") && graphPlaces(small, sources, all).empty(), "too small, the view says so, and has no place to press");
            // What is drawn stays in its area.
            for (const Shape& shape : apart.shapes) {
                Assertions::require(shape.x0 >= where.x && std::max(shape.x0, shape.x1) <= where.x + where.width && std::min(shape.y0, shape.y1) >= where.y && std::max(shape.y0, shape.y1) <= where.y + where.height,
                                    "a shape is in the view: {}, {} to {}, {}", shape.x0, shape.y0, shape.x1, shape.y1);
            }
        })
        .Execute();
}};

const speclab::Register offersTheSources{"The graph of a session offers the sources it can be made of", "app,unit", [] {
    return speclab::Test("APP-GRAPH-002")
        .Then("the two sources that make their frames are offered, with the one in force; a file is, when the window was given a folder or reads one already; a session on a file with no folder has nothing else to join; each is drawn in a place of its own, apart from the others, and only the one in force is joined by a line; a folder without a file says so", [] {
            const auto wordsOf = [](const Options& options) {
                std::vector<std::string> words;
                for (const GraphOffer& source : graphSources(options)) {
                    words.push_back((source.joined ? "*" : "") + source.words);
                }
                return words;
            };
            Options options;
            Assertions::assertTrue(wordsOf(options) == std::vector<std::string>{"*synthetic", "simulated"}, "without a folder, no file");
            options.recordings = std::filesystem::path{WORLDBOLT_MODELS_DIR}; // it holds none the workshop reads
            options.source = SourceKind::Simulated;
            Assertions::assertTrue(wordsOf(options) == std::vector<std::string>{"synthetic", "*simulated", "a file"}, "with a folder, a file too");
            const auto none = graphFileToJoin(options);
            Assertions::assertTrue(!none && none.error().message.contains("holds no file the workshop reads"), "and the reason when the folder has none");
            Options reads;
            reads.source = SourceKind::Replay;
            reads.input = "somewhere.wbrec";
            Assertions::assertTrue(wordsOf(reads) == std::vector<std::string>{"*a file"}, "on a file and without a folder, nothing else can be joined");

            // Drawn in the smallest view there is: every place apart, and the line of the source leaves the one in force.
            const Area where{5.0F, 6.0F, graphLeastWidth, graphLeastHeight};
            ConductedWith with;
            with.stream.name = "the stream";
            with.stream.geometry = {128, 128};
            for (const SourceKind kind : {SourceKind::Synthetic, SourceKind::Simulated, SourceKind::Replay}) {
                options.source = kind;
                const std::vector<GraphOffer> sources = graphSources(options);
                const std::vector<GraphPlace> places = graphPlaces(where, sources, std::nullopt);
                Assertions::require(places.size() == 3, "three sources, three places");
                const DeviceDrawing drawn = drawGraph(where, with, "persistence", sources, std::nullopt);
                for (std::size_t at = 0; at < places.size(); ++at) {
                    const Area box = places[at].box;
                    Assertions::require(box.height >= 14.0F && (at == 0 || box.y > places[at - 1].box.y + places[at - 1].box.height), "a place has room for its word, under the one before");
                    const bool leaves = std::ranges::any_of(drawn.shapes, [&](const Shape& shape) {
                        return shape.kind == Shape::Kind::Line && shape.x0 == box.x + box.width && shape.y0 > box.y && shape.y0 < box.y + box.height;
                    });
                    Assertions::require(leaves == places[at].offer.joined, "a line leaves the source in force, and no other");
                    const auto under = graphPlaceAt(places, box.x + 0.5F * box.width, box.y + 0.5F * box.height);
                    Assertions::require(under && under->words == sources[at].words, "and the place under a point is the one drawn there");
                }
                Assertions::require(drawn.rows.front().first == "Source" && drawn.rows.front().second.starts_with("the stream. A press joins another"), "the view says what a press does");
            }
        })
        .Execute();
}};

} // namespace
