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
import worldbolt.models.learned;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.shown;
import worldbolt.app.devices;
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
            shown.bricks = {.patch = 4, .pixels = 16, .latent = 10, .encoderHidden = 20, .predictorInputs = 44, .predictorHidden = 30, .decoderHidden = 24,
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

} // namespace
