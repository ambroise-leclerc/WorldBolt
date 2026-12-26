// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the view of a model as its bricks: that the sizes it shows are those of the
//       tensors of a committed weights file, and that its drawing joins the bricks as the model
//       joins them.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.models.filter;
import worldbolt.models.learned;
import worldbolt.sources;
import worldbolt.session;
import worldbolt.sinks;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.half;
import worldbolt.compute.safetensors;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.latentview;
import worldbolt.app.modelview;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using Shape = compute::VulkanBackend::Shape;

const speclab::Register bricksAreTheWeights{"The bricks a model says it is made of are the tensors of its weights", "app,integration", [] {
    return speclab::Test("APP-MODELVIEW-001")
        .Then("for a committed model told the motion and one told nothing, each size is the shape of a tensor of the file, and the weights counted are the numbers the file holds for the three bricks", [] {
            for (const std::string_view version : {"v3", "v6"}) {
                const auto path = std::filesystem::path{WORLDBOLT_MODELS_DIR} / std::format("patch-predictor-{}.safetensors", version);
                const auto file = compute::readSafetensors(path);
                Assertions::require(file.has_value(), "the weights of {} must be readable", version);
                auto model = PatchPredictor::create(*file, std::make_shared<const compute::ReferenceBackend>());
                Assertions::require(model.has_value(), "the weights of {} must give a model", version);
                const PatchPredictor::Bricks bricks = (*model)->bricks();
                const auto shape = [&](std::string_view name) {
                    const compute::Tensor* tensor = file->find(name);
                    Assertions::require(tensor != nullptr && tensor->rank() == 2, "the file of {} has a matrix named '{}'", version, name);
                    return std::pair{tensor->shape()[0], tensor->shape()[1]};
                };
                Assertions::assertTrue(shape("encoder.0.weight") == std::pair{bricks.encoderHidden, bricks.pixels} &&
                                           shape("encoder.2.weight") == std::pair{bricks.latent, bricks.encoderHidden},
                                       "the encoder is its two matrices");
                Assertions::assertTrue(shape("predictor.0.weight") == std::pair{bricks.predictorHidden, bricks.predictorInputs} &&
                                           shape("predictor.2.weight") == std::pair{bricks.latent, bricks.predictorHidden},
                                       "the predictor is its two matrices");
                Assertions::assertTrue(shape("decoder.0.weight") == std::pair{bricks.decoderHidden, bricks.latent} &&
                                           shape("decoder.2.weight") == std::pair{bricks.pixels, bricks.decoderHidden},
                                       "the decoder is its two matrices");
                Assertions::assertTrue(bricks.patch == 8 && bricks.pixels == 64 && bricks.toldTheMotion == (version == "v6") &&
                                           bricks.motionFeatures == (version == "v6" ? PatchPredictor::motionFeatures : 0) &&
                                           bricks.predictorInputs == 4 * bricks.latent + bricks.motionFeatures,
                                       "a patch is 8 x 8, and the predictor is given four latents, with the motion when the model is told one");
                // The weights counted are the numbers of the file, less its example.
                std::size_t numbers = 0;
                for (const auto& [name, tensor] : file->tensors) {
                    numbers += name.starts_with("golden.") ? 0 : tensor.elementCount();
                }
                const BricksShown shown{.bricks = bricks, .geometry = {128, 128}, .computedBy = "the reference backend, on the processor"};
                Assertions::assertEqual(numbers, shown.encoderWeights() + shown.predictorWeights() + shown.decoderWeights());
                Assertions::assertEqual(256U, shown.patches());
            }
        })
        .Execute();
}};

const speclab::Register drawsBricks{"The view of a model joins its bricks as the model joins them", "app,unit", [] {
    return speclab::Test("APP-MODELVIEW-002")
        .Then("seven boxes and six links, each link from the edge of a box to the edge of the next; the words of each give the sizes of what it is and of what passes; a model told nothing says nothing of a motion; a view too small says so", [] {
            BricksShown shown;
            shown.bricks = {.patch = 4, .pixels = 16, .seen = 16, .latent = 10, .encoderHidden = 20, .predictorInputs = 44, .predictorHidden = 30, .decoderHidden = 24,
                            .toldTheMotion = true, .motionFeatures = 4};
            shown.geometry = {32, 24};
            shown.computedBy = "the Vulkan backend, on a card";
            const Area where{50.0F, 20.0F, 900.0F, 360.0F};
            const DeviceDrawing drawing = drawModel(where, shown);
            std::vector<Shape> boxes;
            std::vector<Shape> links;
            for (const Shape& shape : drawing.shapes) {
                Assertions::assertTrue(std::min(shape.x0, shape.x1) >= where.x - 0.5F && std::max(shape.x0, shape.x1) <= where.x + where.width + 0.5F &&
                                           std::min(shape.y0, shape.y1) >= where.y - 0.5F && std::max(shape.y0, shape.y1) <= where.y + where.height + 0.5F,
                                       "every shape is in the area of the view");
                if (shape.kind == Shape::Kind::Box && shape.outline > 0.0F) {
                    boxes.push_back(shape);
                } else if (shape.kind == Shape::Kind::Line && shape.y0 == shape.y1) {
                    links.push_back(shape);
                }
            }
            Assertions::require(boxes.size() == 7 && links.size() == 6, "two frames, the encoder twice, the predictor, the decoder and the frame predicted; six links: {} and {}",
                                boxes.size(), links.size());
            const auto ofColour = [&](std::uint32_t colour) { return std::ranges::count_if(boxes, [&](const Shape& box) { return box.colour == colour; }); };
            Assertions::assertTrue(ofColour(ModelColours::frame) == 3 && ofColour(ModelColours::encoder) == 2 && ofColour(ModelColours::predictor) == 1 &&
                                       ofColour(ModelColours::decoder) == 1,
                                   "each brick has its colour");
            // A link starts on the right edge of a box and ends on the left edge of another, at a height both have.
            for (const Shape& link : links) {
                const auto from = std::ranges::find_if(boxes, [&](const Shape& box) { return std::abs(box.x1 - link.x0) < 0.01F && link.y0 > box.y0 && link.y0 < box.y1; });
                const auto to = std::ranges::find_if(boxes, [&](const Shape& box) { return std::abs(box.x0 - link.x1) < 0.01F && link.y0 > box.y0 && link.y0 < box.y1; });
                Assertions::assertTrue(from != boxes.end() && to != boxes.end() && to->x0 > from->x1, "a link goes from a box to the next");
            }
            // The predictor is given both encoders: two links end on it; one leaves it; the decoder gives one to the frame.
            const Shape& predictor = *std::ranges::find_if(boxes, [](const Shape& box) { return box.colour == ModelColours::predictor; });
            Assertions::assertEqual(2, std::ranges::count_if(links, [&](const Shape& link) { return std::abs(link.x1 - predictor.x0) < 0.01F; }));
            Assertions::assertEqual(1, std::ranges::count_if(links, [&](const Shape& link) { return std::abs(link.x0 - predictor.x1) < 0.01F; }));

            const auto says = [&](std::string_view text) {
                return std::ranges::any_of(drawing.captions, [&](const Caption& caption) { return caption.text.contains(text); });
            };
            const auto count = [&](std::string_view text) {
                return std::ranges::count_if(drawing.captions, [&](const Caption& caption) { return caption.text == text; });
            };
            for (const Caption& caption : drawing.captions) {
                Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 && caption.y + caption.height <= 1.0,
                                       std::format("the words '{}' are in the view", caption.text));
            }
            // 32 x 24 in patches of 4: 8 x 6 = 48 patches of 16 numbers; latents of 10.
            Assertions::assertTrue(count("48 x 16") == 3 && count("48 x 10") == 3, "what passes is said on each link: patches in and out, latents between");
            Assertions::assertTrue(says("encoder\n16 > 20 > 10") && says("encoder\nthe same weights") && says("predictor\n44 > 30 > 10") && says("decoder\n10 > 24 > 16") &&
                                       says("the motion told, 4 numbers") && says("the frame predicted\n32 x 24"),
                                   "each brick says its sizes");
            // Told the motion, the model sees its frames displaced, and adds the change to the last frame displaced.
            Assertions::assertTrue(count("the frame before\n32 x 24\n\ndisplaced as the probe moved") == 1 && count("the last frame\n32 x 24\n\ndisplaced as the probe moved") == 1 &&
                                       says("the last frame, displaced, plus the change"),
                                   "a model told the motion says that its frames are displaced, where they go in and where the change is added");
            const auto row = [&](const DeviceDrawing& drawn, std::string_view label) {
                const auto found = std::ranges::find_if(drawn.rows, [&](const auto& line) { return line.first == label; });
                return found != drawn.rows.end() ? found->second : std::string{};
            };
            // 16*20+20+20*10+10 = 550; 44*30+30+30*10+10 = 1660; 10*24+24+24*16+16 = 664.
            Assertions::assertTrue(row(drawing, "Encoder").contains("550 weights") && row(drawing, "Predictor").contains("1660 weights") &&
                                       row(drawing, "Decoder").contains("664 weights") && row(drawing, "Weights").starts_with("2874 in all"),
                                   "the weights of each brick are counted");
            Assertions::assertTrue(row(drawing, "Frames").contains("8 x 6 patches of 4 x 4: 48 rows of 16 numbers") && row(drawing, "Computed by") == "the Vulkan backend, on a card" &&
                                       row(drawing, "Predictor").contains("4 numbers that say how far the frames were displaced") &&
                                       row(drawing, "What this is").contains("they are not measured") &&
                                       row(drawing, "Time of each brick").starts_with("not measured: the model said nothing of its bricks yet"),
                                   "the lines say the frames, who computes, the motion, that these are sizes, and that no time was said");

            // What each brick took, as the model said it in a stream: the mean over the steps, in the boxes and in a line.
            {
                EventStream events;
                const std::uint32_t ofEncoder = events.name(PatchPredictor::brickNames[0]);
                const std::uint32_t ofPredictor = events.name(PatchPredictor::brickNames[1]);
                const std::uint32_t ofDecoder = events.name(PatchPredictor::brickNames[2]);
                Assertions::assertTrue(brickTimes(events.totals(), events).runs == 0, "before anything is said, no time is known");
                for (int step = 0; step < 4; ++step) {
                    events.publish({.kind = EventKind::Part, .what = ofEncoder, .took = std::chrono::microseconds{400 + 100 * step}});
                    events.publish({.kind = EventKind::Part, .what = ofPredictor, .took = std::chrono::microseconds{120}});
                    events.publish({.kind = EventKind::Part, .what = ofDecoder, .took = std::chrono::microseconds{300}});
                    events.publish({.kind = EventKind::Part, .what = events.name("predict"), .took = std::chrono::microseconds{1500}});
                }
                const BrickTimes times = brickTimes(events.totals(), events);
                Assertions::require(times.runs == 4 && times.predictions == 4 && times.ofThePredictions() && std::abs(times.seconds[0] - 550e-6) < 1e-12 &&
                                        std::abs(times.seconds[1] - 120e-6) < 1e-12 && std::abs(times.seconds[2] - 300e-6) < 1e-12 && std::abs(times.wholeSeconds - 1500e-6) < 1e-12,
                                    "the times are the means of what was said over four predictions");
                const DeviceDrawing timedDrawing = drawModel(where, shown, &times);
                const auto saysTimed = [&](std::string_view text) {
                    return std::ranges::any_of(timedDrawing.captions, [&](const Caption& caption) { return caption.text.contains(text); });
                };
                Assertions::assertTrue(saysTimed("0.550 ms each time, for both frames") && saysTimed("0.120 ms each time") && saysTimed("0.300 ms each time"), "each brick says what it took");
                Assertions::assertEqual(std::string{"encoder 0.550 ms for both frames, predictor 0.120 ms with what it is given, decoder 0.300 ms: the mean over the 4 times each ran "
                                                    "for a prediction since the session was last started, read by the model on the clock of the machine around each brick. They "
                                                    "are the bricks of the 4 predictions the session asked for, each of which took 1.500 ms as the session timed it: the other "
                                                    "0.530 ms are the frames cut into patches, displaced, placed, summed, bounded and brought back"},
                                        row(timedDrawing, "Time of each brick"));
                Assertions::assertTrue(!times.stages && row(timedDrawing, "Where the time goes").empty(), "where the time of a prediction goes was not said: no line, and no bar");
                // Its stages said too: a bar under the bricks, whose parts are as wide as their time, and a line with each.
                EventStream staged;
                constexpr std::array<int, 7> spent{100, 200, 300, 40, 1000, 10, 350}; // microseconds: 2000 in all
                for (int step = 0; step < 2; ++step) {
                    for (const std::string_view name : PatchPredictor::brickNames) {
                        staged.publish({.kind = EventKind::Part, .what = staged.name(name), .took = std::chrono::microseconds{50}});
                    }
                    for (std::size_t stage = 0; stage < spent.size(); ++stage) {
                        staged.publish({.kind = EventKind::Part, .what = staged.name(PatchPredictor::stageNames[stage]), .took = std::chrono::microseconds{spent[stage]}});
                    }
                }
                const BrickTimes withStages = brickTimes(staged.totals(), staged);
                Assertions::require(withStages.stages.has_value() && std::abs(withStages.allStages() - 2000e-6) < 1e-12, "the stages add up to the prediction");
                BricksShown card = shown;
                card.computedAtOnce = false;
                card.timedByAdapter = true;
                const DeviceDrawing barred = drawModel(where, card, &withStages);
                float reached = where.x + 14.0F;
                for (std::size_t stage = 0; stage < spent.size(); ++stage) {
                    const auto piece = std::ranges::find_if(barred.shapes, [&](const Shape& shape) {
                        return shape.kind == Shape::Kind::Box && shape.outline == 0.0F && shape.colour == ModelColours::stages[stage] && std::abs(shape.x0 - reached) < 0.01F;
                    });
                    const float wide = 872.0F * static_cast<float>(spent[stage]) / 2000.0F;
                    Assertions::require(piece != barred.shapes.end() && std::abs(piece->x1 - piece->x0 - wide) < 0.01F && piece->y1 <= where.y + where.height, "stage {} is as wide as its time", stage);
                    reached = piece->x1;
                }
                for (const Shape& shape : barred.shapes) {
                    Assertions::assertTrue(shape.outline == 0.0F || shape.y1 < where.y + where.height - 40.0F, "the bricks are above the bar");
                }
                Assertions::assertTrue(std::ranges::any_of(barred.captions,
                                                           [](const Caption& caption) {
                                                               return caption.text == "a prediction, 2.000 ms: frames cut 0.100, patches placed 0.200, written down 0.300, handed over 0.040, waited for "
                                                                                      "1.000, put back as an image 0.350";
                                                           }) &&
                                           row(barred, "Where the time goes").contains("1.000 ms to wait until it is done, 0.010 ms to give back that memory and copy the result") &&
                                           row(barred, "Where the time goes").contains("the card spent 0.150 ms on the three bricks, by its own clock"),
                                       row(barred, "Where the time goes"));
                Assertions::assertTrue(row(drawModel(where, shown, &withStages), "Where the time goes").contains("nothing is moved"), "on the processor, nothing is said to be moved");
                // One prediction whose stages were not said: none is shown, rather than a mean over others.
                for (const std::string_view name : PatchPredictor::brickNames) {
                    staged.publish({.kind = EventKind::Part, .what = staged.name(name), .took = std::chrono::microseconds{50}});
                }
                Assertions::assertTrue(!brickTimes(staged.totals(), staged).stages, "stages of fewer predictions than the bricks are not shown");
                // Something else asked the model to predict, as a guidance that looks further ahead does: its runs are in the means,
                // and the means are no longer compared with the time of a prediction of the session.
                for (int extra = 0; extra < 8; ++extra) {
                    events.publish({.kind = EventKind::Part, .what = ofEncoder, .took = std::chrono::microseconds{550}});
                    events.publish({.kind = EventKind::Part, .what = ofPredictor, .took = std::chrono::microseconds{120}});
                    events.publish({.kind = EventKind::Part, .what = ofDecoder, .took = std::chrono::microseconds{300}});
                }
                const BrickTimes mixed = brickTimes(events.totals(), events);
                Assertions::require(mixed.runs == 12 && mixed.predictions == 4 && !mixed.ofThePredictions(), "twelve runs for four predictions of the session");
                const std::string said = row(drawModel(where, shown, &mixed), "Time of each brick");
                Assertions::assertTrue(said.contains("the mean over the 12 times each ran") && said.contains("The session asked for 4 predictions and timed them; the bricks ran 12 times") &&
                                           said.contains("They are not compared with the time of a prediction of the session") && !said.contains("the other"),
                                       said);
                // Bricks that did not run as many times as each other are not those of the same predictions: no mean is given.
                events.publish({.kind = EventKind::Part, .what = ofEncoder, .took = std::chrono::microseconds{550}});
                Assertions::assertTrue(brickTimes(events.totals(), events).runs == 0, "bricks that ran unequal times have no means");
                Assertions::assertEqual(drawing.shapes.size(), timedDrawing.shapes.size());
                // One brick that said nothing: no time is given for any, rather than a mean of some.
                EventStream partial;
                partial.publish({.kind = EventKind::Part, .what = partial.name(PatchPredictor::brickNames[0]), .took = std::chrono::microseconds{400}});
                Assertions::assertTrue(brickTimes(partial.totals(), partial).runs == 0, "a model that said one brick only has no times");
            }
            // On what records its kernels and computes them together, the time of a brick is not known: it is said, not drawn.
            {
                BricksShown onCard = shown;
                onCard.computedAtOnce = false;
                const DeviceDrawing deferred = drawModel(where, onCard, nullptr);
                Assertions::assertTrue(row(deferred, "Time of each brick").starts_with("not measured: what computes this model records its kernels and computes them together") &&
                                           std::ranges::none_of(deferred.captions, [](const Caption& caption) { return caption.text.contains(" ms "); }),
                                       row(deferred, "Time of each brick"));
                // Unless the card writes it on its own clock: then it is drawn, and the line says whose clock it is.
                onCard.timedByAdapter = true;
                Assertions::assertTrue(row(drawModel(where, onCard), "Time of each brick").starts_with("not measured: the model said nothing of its bricks yet"), "nothing was said yet");
                const BrickTimes times{.seconds = {20e-6, 30e-6, 10e-6}, .runs = 4, .predictions = 4, .wholeSeconds = 400e-6};
                const DeviceDrawing timed = drawModel(where, onCard, &times);
                Assertions::assertTrue(std::ranges::any_of(timed.captions, [](const Caption& caption) { return caption.text.contains("0.030 ms each time"); }) &&
                                           row(timed, "Time of each brick").contains("written by the card on its own clock") &&
                                           row(timed, "Time of each brick").contains("the other 0.340 ms are") && row(timed, "Time of each brick").ends_with("handed to the card and waited for"),
                                       row(timed, "Time of each brick"));
            }

            // Told nothing: no word of a motion.
            BricksShown untold = shown;
            untold.bricks.toldTheMotion = false;
            untold.bricks.motionFeatures = 0;
            untold.bricks.predictorInputs = 40;
            const DeviceDrawing plain = drawModel(where, untold);
            Assertions::assertTrue(std::ranges::none_of(plain.captions, [](const Caption& caption) { return caption.text.contains("motion") || caption.text.contains("displaced"); }) &&
                                       std::ranges::any_of(plain.captions, [](const Caption& caption) { return caption.text.contains("the last frame plus the change"); }) &&
                                       !row(plain, "Predictor").contains("displaced") && !row(plain, "Predicted frame").contains("displaced"),
                                   "a model told nothing says nothing of a motion");
            // A model that starts from a filter says it, where the change is added, and counts its weights with the others.
            BricksShown started = shown;
            started.bricks.fromFilter = true;
            const DeviceDrawing filtered = drawModel(where, started);
            Assertions::assertTrue(std::ranges::any_of(filtered.captions, [](const Caption& caption) { return caption.text.contains("what a filter predicts from the two frames plus the change"); }) &&
                                       row(filtered, "Filter").contains("7 x 7 pixels") && row(filtered, "Filter").contains("99 weights") && row(filtered, "Weights").starts_with("2973 in all") &&
                                       row(filtered, "Predicted frame").starts_with("what the filter predicts plus the change") && row(drawing, "Filter").empty(),
                                   "what the change is added to is said");
            // Its weights are drawn where there is room, a square each, by their sign and size, and summed in a line; without them nothing is.
            started.filter.assign(PixelFilter::numbers, 0.0F);
            started.filter[24] = -0.5F;      // the pixel itself, in the last frame
            started.filter[49 + 24] = 0.25F; // and in the frame before
            const DeviceDrawing weighed = drawModel(where, started);
            const auto squares = [](const DeviceDrawing& of, std::uint32_t colour) {
                return std::ranges::count_if(of.shapes, [&](const auto& shape) { return shape.outline == 0.0F && shape.colour == colour && shape.x1 - shape.x0 < 12.0F; });
            };
            Assertions::require(weighed.shapes.size() == filtered.shapes.size() + 98 && squares(weighed, ModelColours::nothing) == 96 && squares(weighed, ModelColours::darker) == 1,
                                "98 squares: {} more, {} of nothing, {} of the largest", weighed.shapes.size() - filtered.shapes.size(), squares(weighed, ModelColours::nothing), squares(weighed, ModelColours::darker));
            const auto taken = std::ranges::find_if(weighed.shapes, [](const auto& shape) { return shape.colour == ModelColours::darker; });
            const auto added = std::ranges::find_if(weighed.shapes, [](const auto& shape) { return shape.colour == between(ModelColours::nothing, ModelColours::lighter, 0.5F); });
            Assertions::assertTrue(added != weighed.shapes.end() && added->x0 < taken->x0 && added->y0 == taken->y0, "the frame before is on the left of the last, half as bright");
            Assertions::assertTrue(row(weighed, "Its weights").contains("weigh -0.500 together, and those in the frame before +0.250") && row(weighed, "Its weights").ends_with("the brightest is 0.500") &&
                                       row(filtered, "Its weights").empty(),
                                   row(weighed, "Its weights"));
            Assertions::assertTrue(row(weighed, "What this is").contains("The maps of the filter are of none: they are weights of the file") && !row(filtered, "What this is").contains("The maps of the filter"), "the weights are not said to be of a prediction");
            const DeviceDrawing low = drawModel({where.x, where.y, where.width, 224.0F}, started);
            Assertions::assertTrue(squares(low, ModelColours::nothing) == 0 && !row(low, "Its weights").empty(), "with no room for them they are not drawn over the words");
            const DeviceDrawing narrow = drawModel({where.x, where.y, 600.0F, 250.0F}, started);
            Assertions::assertTrue(squares(narrow, ModelColours::nothing) == 0 && narrow.captions.size() == drawModel({where.x, where.y, 600.0F, 250.0F}, shown).captions.size(), "nor in a box too narrow for its words and them");
            // Where they are drawn the words of the box end above them.
            const auto words = std::ranges::find_if(weighed.captions, [](const Caption& caption) { return caption.text.starts_with("the frame predicted"); });
            const auto named = std::ranges::find_if(weighed.captions, [](const Caption& caption) { return caption.text.starts_with("the filter, on"); });
            // A caption is placed in parts of the area, a shape in pixels.
            const float topOfTheMaps = taken->y0 - static_cast<float>(PixelFilter::reach) * (taken->y1 - taken->y0);
            Assertions::assertTrue(words != weighed.captions.end() && named != weighed.captions.end() && words->y + words->height <= named->y + 1e-6 && static_cast<double>(where.y) + (named->y + named->height) * static_cast<double>(where.height) <= static_cast<double>(topOfTheMaps), "the words of the box, those of the maps, the maps");
            // A predictor that is not given four latents is not this model: nothing is joined.
            BricksShown other = shown;
            other.bricks.predictorInputs = 50;
            const DeviceDrawing notThis = drawModel(where, other);
            Assertions::assertTrue(notThis.shapes.size() == 1 && notThis.captions.size() == 1 && notThis.captions[0].text.contains("its bricks are not drawn"),
                                   "bricks that are not joined this way are not drawn as if they were");
            const DeviceDrawing small = drawModel({0.0F, 0.0F, 300.0F, 200.0F}, shown);
            Assertions::assertTrue(small.shapes.size() == 1 && small.captions[0].text.contains("too small") && !small.rows.empty(), "a view too small says so, and keeps its lines");
            Assertions::assertTrue(drawModel({0.0F, 0.0F, 0.0F, 0.0F}, shown).shapes.empty(), "no area, nothing drawn");
        })
        .Execute();
}};

const speclab::Register saysWhoComputesEachBrick{"The view of a model says who computes each brick, and what crosses between them", "app,integration", [] {
    return speclab::Test("APP-MODELVIEW-005")
        .Then("of a model with one backend no box names it and nothing crosses; with its predictor on another, each brick names its own, the links on both sides of the predictor are those that cross, and the lines count what does; a brick whose time cannot be told leaves none told", [] {
            const std::shared_ptr<const compute::Backend> reference = std::make_shared<const compute::ReferenceBackend>();
            const std::shared_ptr<const compute::Backend> half = std::make_shared<const compute::HalfBackend>();
            const std::filesystem::path sixth = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";
            const auto weights = compute::readSafetensors(sixth);
            Assertions::require(weights.has_value(), "version 6 must be readable");
            const auto shownBy = [&](PatchPredictor::Backends backends) {
                const auto model = PatchPredictor::create(*weights, std::move(backends));
                Assertions::require(model.has_value(), "the model must be assembled");
                return bricksShownOf(**model, {128, 128});
            };
            const Area where{0.0F, 0.0F, 900.0F, 360.0F};
            const auto row = [](const DeviceDrawing& drawn, std::string_view label) {
                const auto found = std::ranges::find_if(drawn.rows, [&](const auto& each) { return each.first == label; });
                return found != drawn.rows.end() ? found->second : std::string{};
            };
            const auto crossing = [](const DeviceDrawing& drawn) {
                return std::ranges::count_if(drawn.shapes, [](const Shape& shape) { return shape.kind == Shape::Kind::Line && shape.y0 == shape.y1 && shape.colour == ModelColours::crossing; });
            };
            const auto says = [](const DeviceDrawing& drawn, std::string_view words) {
                return std::ranges::count_if(drawn.captions, [&](const Caption& caption) { return caption.text.contains(words); });
            };
            const BricksShown one = shownBy({reference, reference, reference});
            const DeviceDrawing whole = drawModel(where, one);
            Assertions::assertTrue(!one.sharedOut && crossing(whole) == 0 && says(whole, "crosses") == 0 && says(whole, "\non ") == 0 && row(whole, "What crosses").empty() &&
                                       row(whole, "Computed by") == "the reference backend, on the processor",
                                   "one backend: it is said once");

            const BricksShown shared = shownBy({reference, half, reference});
            const DeviceDrawing drawn = drawModel(where, shared);
            Assertions::assertTrue(shared.crosses(0, 1) && shared.crosses(1, 2) && !shared.crosses(0, 2), "the predictor alone is elsewhere");
            Assertions::assertTrue(crossing(drawn) == 3 && says(drawn, std::format("256 x {}, crosses", shared.bricks.latent)) == 3, "the latents of two frames go to it, and those it predicts come from it");
            Assertions::assertTrue(says(drawn, "\non reference") == 2 && says(drawn, "\non half-precision") == 1, "each brick names who computes it");
            const std::size_t latents = 256 * shared.bricks.latent;
            Assertions::assertTrue(row(drawn, "What crosses").starts_with(std::format("the latents of the two frames, {} numbers each, from the encoder to the predictor; the latents predicted, {} numbers, "
                                                                                     "from the predictor to the decoder. What goes", latents, latents)) &&
                                       row(drawn, "Computed by").contains("the predictor by the half-precision backend"),
                                   row(drawn, "What crosses"));

            const DeviceDrawing decoder = drawModel(where, shownBy({reference, reference, half}));
            Assertions::assertTrue(crossing(decoder) == 1 && row(decoder, "What crosses").contains("the last frame is placed twice, 16384 numbers for the encoder and 16384 for the decoder"), row(decoder, "What crosses"));
            // Two backends of one kind are two backends.
            Assertions::assertTrue(shownBy({reference, reference, std::make_shared<const compute::ReferenceBackend>()}).crosses(1, 2), "what is told apart is the backend, not its name");

            // The words of a time say whose clock it is of; and one brick that cannot be timed leaves no mean.
            const BrickTimes times{.seconds = {20e-6, 30e-6, 10e-6}, .runs = 4, .predictions = 4, .wholeSeconds = 400e-6, .stages = std::array{1e-5, 1e-5, 3e-4, 1e-5, 1e-5, 1e-5, 5e-5}};
            const DeviceDrawing timed = drawModel(where, shared, &times);
            Assertions::assertTrue(row(timed, "Time of each brick").contains("where its backend computes at once, and written by the card") &&
                                       row(timed, "Where the time goes").contains("0.300 ms to ask its operations, which is computing those of a backend that computes at once") &&
                                       says(timed, "asked, brick after brick 0.300") == 1,
                                   row(timed, "Where the time goes"));
            BricksShown untimed = shared;
            (*untimed.sharedOut)[1].atOnce = false;
            Assertions::assertTrue(row(drawModel(where, untimed), "Time of each brick").starts_with("not measured: one of the backends records its kernels"), "a brick nobody times is said");
        })
        .Execute();
}};

const speclab::Register drawsWhatPasses{"What passes between the bricks is drawn on the links that carry it, for the last prediction", "app,integration", [] {
    return speclab::Test("APP-MODELVIEW-003")
        .Then("one number of each patch is the one its rows give; its square is where the patch is in the frame, as bright as its part of the largest, violet where it darkens; followed only while it is looked at; and not drawn for a frame of other patches", [] {
            // Six patches of two numbers, three across: the numbers are known.
            const auto rowsOf = [](std::vector<float> values) {
                auto tensor = compute::Tensor::fromFloats({6, 2}, std::move(values));
                Assertions::require(tensor.has_value(), "six rows of two numbers are a tensor");
                return std::move(*tensor);
            };
            const PatchPredictor::StepPasses passes{.latents = {.before = rowsOf({3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}),
                                                                .ofLast = rowsOf({0, 0, 6, 8, 0, 0, 0, 0, 0, 0, 0, 0}),
                                                                .predicted = rowsOf({0, 0, 0, 0, -3, 4, 0, 0, 0, 0, 0, 0})},
                                                    .change = rowsOf({0.2F, 0.4F, 0, 0, 0, 0, 0, 0, -0.5F, -0.7F, 0.1F, -0.1F})};
            const PassingShown passing = passingOf(passes, 41, 3);
            const float half = std::sqrt(0.5F);
            Assertions::assertTrue(passing.patches() == 6 && passing.frame == 41 && std::abs(passing.before[0] - 5.0F * half) < 1e-5F && std::abs(passing.ofLast[1] - 10.0F * half) < 1e-5F &&
                                       std::abs(passing.predicted[2] - 5.0F * half) < 1e-5F && passing.predicted[3] == 0.0F,
                                   "a latent is the root mean square of its numbers, whatever their signs");
            Assertions::assertTrue(std::abs(passing.change[0] - 0.3F) < 1e-6F && std::abs(passing.change[4] + 0.6F) < 1e-6F && std::abs(passing.change[5]) < 1e-6F &&
                                       std::abs(passing.mostOfAChange() - 0.6F) < 1e-6F && std::abs(passing.mostOfALatent() - 10.0F * half) < 1e-5F,
                                   "a change is the mean over the pixels, with its sign");

            BricksShown shown;
            shown.bricks = {.patch = 8, .pixels = 64, .seen = 64, .latent = 10, .encoderHidden = 20, .predictorInputs = 40, .predictorHidden = 30, .decoderHidden = 24};
            shown.geometry = {24, 16};
            shown.computedBy = "the reference backend";
            const Area where{50.0F, 20.0F, 900.0F, 360.0F};
            const DeviceDrawing without = drawModel(where, shown);
            const DeviceDrawing drawing = drawModel(where, shown, nullptr, &passing);
            const auto cellsOf = [](const DeviceDrawing& drawn) {
                std::vector<Shape> cells;
                std::ranges::copy_if(drawn.shapes, std::back_inserter(cells), [](const Shape& shape) { return shape.kind == Shape::Kind::Box && shape.outline == 0.0F && shape.radius == 0.0F; });
                return cells;
            };
            const std::vector<Shape> cells = cellsOf(drawing);
            Assertions::require(cells.size() == 4 * 6 && cellsOf(without).empty(), "four maps of six patches, and none without what passed: {}", cells.size());
            // Every map is between the edges of two boxes, and its patches three across.
            for (std::size_t map = 0; map < 4; ++map) {
                for (std::size_t patch = 0; patch < 6; ++patch) {
                    const Shape& cell = cells[map * 6 + patch];
                    const Shape& first = cells[map * 6];
                    const float side = first.x1 - first.x0;
                    Assertions::assertTrue(side >= 1.0F && std::abs(cell.x0 - first.x0 - side * static_cast<float>(patch % 3)) < 0.01F &&
                                               std::abs(cell.y0 - first.y0 - side * static_cast<float>(patch / 3)) < 0.01F && std::abs(cell.y1 - cell.y0 - side) < 0.01F,
                                           "a square is where its patch is in the frame");
                    for (const Shape& box : drawing.shapes) {
                        Assertions::assertTrue(box.outline == 0.0F || cell.x1 <= box.x0 + 0.01F || cell.x0 >= box.x1 - 0.01F, "a map covers no brick");
                    }
                }
            }
            const auto colour = [&](std::size_t map, std::size_t patch) { return cells[map * 6 + patch].colour; };
            Assertions::assertTrue(colour(0, 0) == between(ModelColours::nothing, ModelColours::encoder, 0.5F) && colour(1, 1) == ModelColours::encoder &&
                                       colour(2, 2) == between(ModelColours::nothing, ModelColours::predictor, 0.5F) && colour(0, 1) == ModelColours::nothing,
                                   "the latents share a scale: half of the largest is half as bright");
            Assertions::assertTrue(colour(3, 4) == ModelColours::darker && colour(3, 0) == between(ModelColours::nothing, ModelColours::lighter, passing.change[0] / passing.mostOfAChange()) &&
                                       colour(3, 1) == ModelColours::nothing,
                                   "a patch that darkens is violet, one that lightens green, one that does not change dark");
            const auto row = [&](const DeviceDrawing& drawn, std::string_view label) {
                const auto found = std::ranges::find_if(drawn.rows, [&](const auto& line) { return line.first == label; });
                return found != drawn.rows.end() ? found->second : std::string{};
            };
            Assertions::assertTrue(row(drawing, "What passed").starts_with("for frame 41, a number for each patch") && row(drawing, "What passed").contains("from -0.6000 to +0.3000") &&
                                       row(drawing, "How it is known").contains("a second time") && row(without, "What passed").empty(),
                                   "the lines say of which frame, between what, and at what cost");
            shown.geometry = {16, 24};
            Assertions::assertTrue(cellsOf(drawModel(where, shown, nullptr, &passing)).empty(), "as many patches, placed otherwise: what passed is not of this frame");

            // Over a session: nothing until it is looked at, then what passed for the prediction just scored.
            auto loaded = PatchPredictor::load(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors", std::make_shared<const compute::ReferenceBackend>());
            Assertions::require(loaded.has_value(), "version 6 must load");
            const PatchPredictor& model = **loaded;
            PassingTrace trace{model};
            auto source = SyntheticUltrasoundSource::create({.geometry = {64, 48}, .frameCount = 8, .seed = 3});
            Assertions::require(source.has_value(), "the source must be creatable");
            Session session{**source, **loaded};
            session.attach(trace);
            const auto step = [&] { Assertions::require(session.step().value_or(false), "the session must run a step"); };
            step();
            step();
            step();
            Assertions::assertTrue(!trace.shown(), "nobody looks: nothing is followed");
            trace.want(true);
            step();
            const auto fourth = trace.shown();
            Assertions::require(fourth.has_value() && fourth->frame == 3 && fourth->across == 8 && fourth->patches() == 48, "what passed for the fourth frame");
            step();
            const auto fifth = trace.shown();
            Assertions::require(fifth.has_value() && fifth->frame == 4 && fifth->change != fourth->change, "and for the next");
            Assertions::assertTrue(fifth->before == fourth->ofLast, "the last frame of a prediction is the frame before of the next, through one encoder");
            trace.want(false);
            trace.want(true);
            Assertions::assertTrue(!trace.shown(), "looked at again, what passed long ago is not shown");
        })
        .Execute();
}};

/// The reference backend, that refuses to multiply while it is asked to.
class Refusing final : public compute::Backend {
public:
    mutable bool refuses{false};

    [[nodiscard]] std::string_view name() const noexcept override { return reference_.name(); }
    [[nodiscard]] compute::ElementType precision() const noexcept override { return reference_.precision(); }
    [[nodiscard]] compute::DomainId domain() const noexcept override { return reference_.domain(); }
    [[nodiscard]] Result<compute::Tensor> linear(const compute::Tensor& input, const compute::Tensor& weight, const compute::Tensor& bias) const override {
        if (refuses) {
            return fail(ErrorCode::Io, "no memory is left");
        }
        return reference_.linear(input, weight, bias);
    }
    [[nodiscard]] Result<compute::Tensor> gelu(const compute::Tensor& input) const override { return reference_.gelu(input); }
    [[nodiscard]] Result<compute::Tensor> add(const compute::Tensor& first, const compute::Tensor& second) const override { return reference_.add(first, second); }
    [[nodiscard]] Result<compute::Tensor> concatenateColumns(std::span<const compute::Tensor* const> parts) const override { return reference_.concatenateColumns(parts); }
    [[nodiscard]] Result<compute::Tensor> meanOfRows(const compute::Tensor& input) const override { return reference_.meanOfRows(input); }
    [[nodiscard]] Result<compute::Tensor> repeatRow(const compute::Tensor& row, std::size_t rows) const override { return reference_.repeatRow(row, rows); }
    [[nodiscard]] Result<compute::Tensor> clamp(const compute::Tensor& input, float low, float high) const override { return reference_.clamp(input, low, high); }

private:
    compute::ReferenceBackend reference_;
};

/// Has the backend refuse, or no longer, when the step comes to it.
class Refuses final : public Sink {
public:
    Refuses(const Refusing& backend, const bool& whether) : backend_{&backend}, whether_{&whether} {}
    [[nodiscard]] Result<void> consume(const Step&) override {
        backend_->refuses = *whether_;
        return {};
    }

private:
    const Refusing* backend_;
    const bool* whether_;
};

const speclab::Register viewsDoNotStopASession{"A view that cannot have what it shows says so, and the session goes on", "app,robustness", [] {
    return speclab::Test("APP-MODELVIEW-004")
        .Then("when the computation made for the views alone is refused, the session predicts, scores and observes as without them; the views give the reason, and show again what they can have again", [] {
            const auto backend = std::make_shared<const Refusing>();
            const auto path = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";
            auto loaded = PatchPredictor::load(path, backend);
            auto plain = PatchPredictor::load(path, std::make_shared<const compute::ReferenceBackend>());
            Assertions::require(loaded.has_value() && plain.has_value(), "version 6 must load");
            const SyntheticUltrasoundConfig scene{.geometry = {64, 48}, .frameCount = 8, .seed = 3};
            auto source = SyntheticUltrasoundSource::create(scene);
            auto same = SyntheticUltrasoundSource::create(scene);
            Assertions::require(source.has_value() && same.has_value(), "the sources must be creatable");
            // Refused only while the views are fed: between the prediction of a step and its observation.
            bool whether = false;
            const bool never = false;
            Refuses refusing{*backend, whether};
            Refuses accepting{*backend, never};
            PassingTrace passing{**loaded};
            LatentTrace latents{**loaded};
            passing.want(true);
            latents.want(true);
            Session watched{**source, **loaded};
            watched.attach(refusing);
            watched.attach(passing);
            watched.attach(latents);
            watched.attach(accepting);
            Session alone{**same, **plain};
            MetricsSink ofWatched;
            MetricsSink ofAlone;
            watched.attach(ofWatched);
            alone.attach(ofAlone);
            const auto step = [&] {
                const auto done = watched.step();
                Assertions::require(done.has_value() && *done && alone.step().value_or(false), "the session must go on: {}", done ? "" : done.error().message);
            };
            const auto rowOf = [&] {
                const auto shown = passing.shown();
                const BricksShown bricks{.bricks = (*loaded)->bricks(), .geometry = {64, 48}, .computedBy = "a backend that refuses"};
                const DeviceDrawing drawing = drawModel({0.0F, 0.0F, 900.0F, 360.0F}, bricks, nullptr, shown ? &*shown : nullptr);
                const auto found = std::ranges::find_if(drawing.rows, [](const auto& row) { return row.first == "What passed"; });
                return found != drawing.rows.end() ? found->second : std::string{};
            };
            step();
            step();
            step();
            Assertions::assertTrue(rowOf().starts_with("for frame 2,") && latents.shown().refused.empty(), "both views have what they show");
            whether = true;
            step();
            step();
            Assertions::assertTrue(rowOf().starts_with("not known for frame 4: no memory is left"), std::format("the view says why: '{}'", rowOf()));
            Assertions::assertEqual(std::string{"no memory is left"}, latents.shown().refused);
            const DeviceDrawing said = drawLatents({0.0F, 0.0F, 600.0F, 300.0F}, latents.shown());
            Assertions::require(said.captions.size() == 1 && said.captions[0].text.contains("could not be had: no memory is left"), "and so does that of the latents");
            whether = false;
            step();
            Assertions::assertTrue(rowOf().starts_with("for frame 5,") && latents.shown().refused.empty(), "what can be had again is shown again");
            Assertions::assertTrue(latents.shown().gathered == 1, "and the path of the latents starts again after the gap");
            const PredictionStatistics with = ofWatched.statistics();
            const PredictionStatistics without = ofAlone.statistics();
            Assertions::assertTrue(with.frames == 6 && with.scoredFrames == without.scoredFrames && with.meanSquaredError == without.meanSquaredError && with.worstSquaredError == without.worstSquaredError, "the errors of the session are those of one nobody looked at");
        })
        .Execute();
}};

} // namespace
