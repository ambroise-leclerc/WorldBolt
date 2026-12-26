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
import worldbolt.app.graphtext;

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
            with.bricks = BricksShown{.bricks = {.patch = 8, .pixels = 64, .seen = 64, .latent = 32, .encoderHidden = 128, .predictorInputs = 128, .predictorHidden = 128, .decoderHidden = 128},
                                      .geometry = {128, 128},
                                      .computedBy = "what computes them"};
            const auto moved = [](const DeviceDrawing& drawn, std::string_view label) { return std::ranges::count(drawn.rows, label, [](const auto& row) -> std::string_view { return row.first; }); };
            const auto red = [](const DeviceDrawing& drawn) {
                return std::ranges::count_if(drawn.shapes, [](const Shape& shape) { return shape.kind == Shape::Kind::Line && shape.colour == ModelColours::crossing; });
            };
            Options simulated;
            simulated.source = SourceKind::Simulated;
            const auto offers = [&](const std::optional<BricksPlaced>& placed) {
                Options options = simulated;
                options.model = placed ? ModelKind::Learned : ModelKind::Persistence;
                return graphOffers(options, placed);
            };
            // The words of a brick, and the place of the view they are written in.
            const auto placeOf = [&](const DeviceDrawing& drawn, const std::optional<BricksPlaced>& placed, std::string_view brick) {
                const auto found = std::ranges::find_if(drawn.captions, [&](const Caption& caption) { return caption.text.starts_with(brick); });
                Assertions::require(found != drawn.captions.end(), "the {} is in the graph", brick);
                const auto place = graphPlaceAt(graphPlaces(where, offers(placed)), where.x + static_cast<float>(found->x + 0.5 * found->width) * where.width, where.y + static_cast<float>(found->y + 0.5 * found->height) * where.height);
                Assertions::require(place.has_value(), "and in a place that can be pressed");
                return place->offer;
            };
            std::size_t looked = 0;
            for (const auto& [one, wordsOfOne] : graphRows) {
                for (const auto& [other, wordsOfOther] : graphRows) {
                    const BricksPlaced placed{.on = {one, other, one}};
                    const DeviceDrawing drawn = drawGraph(where, with, "a model", offers(placed));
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
            const DeviceDrawing apart = drawGraph(where, with, "a model", offers(BricksPlaced{.on = {BackendKind::Avx2, BackendKind::Avx2, BackendKind::Vulkan}}));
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
            Assertions::assertTrue(!says(drawGraph(where, with, "a model", offers(all), &times), " ms"), "a brick that did not run has no time");
            times.runs = 4;
            const DeviceDrawing timed = drawGraph(where, with, "a model", offers(all), &times, "no card is here");
            Assertions::assertTrue(says(timed, "encoder\n1.000 ms") && says(timed, "predictor\n2.000 ms") && says(timed, "decoder\n3.000 ms"), "its time is beside its name");
            Assertions::assertTrue(timed.rows[0].first == "Refused" && timed.rows[0].second.ends_with("no card is here") && moved(apart, "Refused") == 0, "why a place was refused is said first");

            const DeviceDrawing rule = drawGraph(where, with, "persistence", offers(std::nullopt), &times);
            Assertions::assertTrue(says(rule, "persistence") && says(rule, "no weights were given") && !says(rule, "encoder") && red(rule) == 0 && moved(rule, "Moved") == 0, "a rule is followed by the program");

            const auto places = graphPlaces(where, offers(all));
            Assertions::assertTrue(std::ranges::count_if(places, [](const GraphPlace& place) { return place.offer.control.starts_with("model:"); }) == 15 && !graphPlaceAt(places, where.x + 2.0F, where.y + 2.0F) && !graphPlaceAt(places, where.x + 0.5F * where.width, where.y + 20.0F), "the edge and where the frames go over are no place");
            Assertions::assertTrue(std::ranges::none_of(graphPlaces(where, offers(std::nullopt)), [](const GraphPlace& place) { return place.offer.control.starts_with("model:"); }), "a rule has no brick to place");
            const Area small{0.0F, 0.0F, graphLeastWidth - 1.0F, 420.0F};
            Assertions::assertTrue(says(drawGraph(small, with, "a model", offers(all)), "too small") && graphPlaces(small, offers(all)).empty(), "too small, the view says so, and has no place to press");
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
                const GraphOffers offers = graphOffers(options, std::nullopt);
                std::vector<GraphPlace> places = graphPlaces(where, offers);
                places.resize(std::min<std::size_t>(places.size(), 3)); // the sources come first
                Assertions::require(places.size() == 3 && sources.size() == 3, "three sources, three places");
                const DeviceDrawing drawn = drawGraph(where, with, "persistence", offers);
                for (std::size_t at = 0; at < places.size(); ++at) {
                    const Area box = places[at].box;
                    Assertions::require(box.height >= 14.0F && (at == 0 || box.y > places[at - 1].box.y + places[at - 1].box.height), "a place has room for its word, under the one before");
                    const bool leaves = std::ranges::any_of(drawn.shapes, [&](const Shape& shape) {
                        return shape.kind == Shape::Kind::Line && shape.x0 == box.x + box.width && shape.y0 > box.y && shape.y0 < box.y + box.height;
                    });
                    Assertions::require(leaves == places[at].offer.joined, "a line leaves the source in force, and no other");
                    const auto under = graphPlaceAt(places, box.x + 0.5F * box.width, box.y + 0.5F * box.height);
                    Assertions::require(under && under->offer.words == sources[at].words, "and the place under a point is the one drawn there");
                }
                Assertions::require(drawn.rows.front().first == "Source" && drawn.rows.front().second.starts_with("the stream. A press joins another"), "the view says what a press does");
            }
        })
        .Execute();
}};

const speclab::Register offersTheOutputs{"The graph of a session offers what it can give, and draws the loop of the arm", "app,unit", [] {
    return speclab::Test("APP-GRAPH-003")
        .Then("the error of the model is always given and takes no press; the arm has a place over the simulated source only, and the recorder when the session has one; what is joined is reached by a line, what is not is not; the arm is reached by the frame that guides it, and a line goes from it to the source it moves the probe of; a recording asked on the command line is not taken away", [] {
            const Area where{5.0F, 6.0F, 900.0F, 460.0F};
            ConductedWith with;
            with.stream.name = "the stream";
            with.stream.geometry = {128, 128};
            Options options;
            const auto wordsOf = [](const GraphOffers& offers) {
                std::vector<std::string> words;
                for (const GraphOffer& output : offers.outputs) {
                    words.push_back((output.joined ? "*" : "") + output.words);
                }
                return words;
            };
            Assertions::assertTrue(wordsOf(graphOffers(options, std::nullopt)) == std::vector<std::string>{"*its error"}, "no arm holds the probe of a test pattern");
            options.source = SourceKind::Simulated;
            const RecorderShown waiting{.is = RecorderIs::Waiting, .file = "somewhere.wbrec"};
            RecorderShown writing = waiting;
            writing.is = RecorderIs::Writing;
            Assertions::assertTrue(wordsOf(graphOffers(options, std::nullopt, waiting, true)) == std::vector<std::string>{"*its error", "the arm", "the recorder"}, "over the simulated source, one does");
            const auto answers = [&](const GraphOffers& offers, std::string_view words) {
                const std::vector<GraphPlace> places = graphPlaces(where, offers);
                const auto place = std::ranges::find(places, words, [](const GraphPlace& one) -> std::string_view { return one.offer.words; });
                Assertions::require(place != places.end(), "'{}' has a place", words);
                return place->answers();
            };
            const GraphOffers asked = graphOffers(options, std::nullopt, writing, true);
            const GraphOffers whole = graphOffers(options, std::nullopt, writing, false);
            Assertions::assertTrue(!answers(asked, "its error") && answers(asked, "the arm") && answers(asked, "the recorder"), "the error is no choice; the others are");
            Assertions::assertTrue(!answers(whole, "the recorder") && wordsOf(whole).back() == "*the recorder", "a recording of the whole session is not taken away here");

            // The lines that end on the left of a box of the outputs, by their colour, and those that come back to the source.
            const auto reaching = [&](const GraphOffers& offers, std::string_view words, std::uint32_t colour) {
                const std::vector<GraphPlace> places = graphPlaces(where, offers);
                const Area box = std::ranges::find(places, words, [](const GraphPlace& one) -> std::string_view { return one.offer.words; })->box;
                const DeviceDrawing drawn = drawGraph(where, with, "persistence", offers);
                return std::ranges::count_if(drawn.shapes, [&](const Shape& shape) {
                    return shape.kind == Shape::Kind::Line && shape.colour == colour && shape.y0 == shape.y1 && shape.x1 == box.x && shape.y1 > box.y && shape.y1 < box.y + box.height;
                });
            };
            const auto closes = [&](const GraphOffers& offers) {
                const Area source = graphPlaces(where, offers)[1].box; // the simulated one is the second
                const DeviceDrawing drawn = drawGraph(where, with, "persistence", offers);
                return std::ranges::count_if(drawn.shapes, [&](const Shape& shape) {
                    return shape.kind == Shape::Kind::Line && shape.colour == GraphColours::given && shape.y0 == shape.y1 && shape.x1 == source.x + source.width && shape.y1 > source.y && shape.y1 < source.y + source.height;
                });
            };
            const GraphOffers idle = graphOffers(options, std::nullopt, waiting, true);
            Assertions::assertTrue(reaching(idle, "its error", GraphColours::source) == 1 && reaching(idle, "its error", ModelColours::link) == 1, "an error is between a frame predicted and the frame observed");
            Assertions::assertTrue(reaching(idle, "the recorder", GraphColours::source) == 0 && reaching(idle, "the arm", GraphColours::source) == 0 && reaching(idle, "the arm", ModelColours::link) == 0 && closes(idle) == 0, "what is not joined is reached by nothing");
            Assertions::assertTrue(reaching(asked, "the recorder", GraphColours::source) == 1, "a recorder writes the frames observed");
            options.robot = true;
            for (const auto& [guide, observed, predicted] : {std::tuple{GuideKind::Predicted, 0, 1}, std::tuple{GuideKind::Observed, 1, 0}, std::tuple{GuideKind::None, 0, 0}}) {
                options.guide = guide;
                const GraphOffers held = graphOffers(options, std::nullopt);
                Assertions::require(reaching(held, "the arm", GraphColours::source) == observed && reaching(held, "the arm", ModelColours::link) == predicted && closes(held) == 1,
                                    "the arm is reached by what guides it, and moves the probe");
            }
            // The same with the bricks of a learned model, and everything in the view.
            with.bricks = BricksShown{.bricks = {.patch = 8, .pixels = 64, .seen = 64, .latent = 32, .encoderHidden = 128, .predictorInputs = 128, .predictorHidden = 128, .decoderHidden = 128}, .geometry = {128, 128}, .computedBy = "what computes them"};
            options.guide = GuideKind::Predicted;
            options.model = ModelKind::Learned;
            options.compare = ModelKind::Shift;
            const DeviceDrawing learned = drawGraph(where, with, "a model", graphOffers(options, BricksPlaced{.on = {BackendKind::Avx2, BackendKind::Avx2, BackendKind::Vulkan}}, writing, true));
            for (const Shape& shape : learned.shapes) {
                Assertions::require(std::min(shape.x0, shape.x1) >= where.x && std::max(shape.x0, shape.x1) <= where.x + where.width && std::min(shape.y0, shape.y1) >= where.y && std::max(shape.y0, shape.y1) <= where.y + where.height,
                                    "a shape is in the view");
            }
            Assertions::assertTrue(std::ranges::any_of(learned.rows, [](const auto& row) { return row.first == "The arm" && row.second.contains("guided by the frame predicted") && row.second.ends_with("Nothing real is moved"); }), "and the view says that nothing real is moved");
        })
        .Execute();
}};

const speclab::Register offersThePredictors{"The graph of a session offers the models it can run, and the one it is compared with", "app,unit", [] {
    return speclab::Test("APP-GRAPH-004")
        .Then("each predictor that learns nothing has its place, the same in both rows, and the learned model one over all its bricks when there are weights and it does not run; the one in force is fed by the source and reaches the error, and so does the one it is compared with, in the colours of the chart; the one that runs is not offered to be compared with itself, and a press takes a comparison away; no place covers another", [] {
            const Area where{5.0F, 6.0F, graphLeastWidth, graphLeastHeight};
            ConductedWith with;
            with.stream.geometry = {128, 128};
            Options options;
            options.source = SourceKind::Simulated;
            const std::array all{ModelKind::Persistence, ModelKind::Linear, ModelKind::Filter, ModelKind::Learned, ModelKind::Shift};
            const auto ends = [&](const DeviceDrawing& drawn, float x, Area box, std::uint32_t colour) {
                return std::ranges::count_if(drawn.shapes, [&](const Shape& shape) { return shape.kind == Shape::Kind::Line && shape.colour == colour && shape.y0 == shape.y1 && shape.x1 == x && shape.y1 > box.y && shape.y1 < box.y + box.height; });
            };
            for (const ModelKind kind : all) {
                std::vector<ModelKind> comparable{ModelKind::Persistence, ModelKind::Linear, ModelKind::Filter, ModelKind::Shift};
                std::erase(comparable, kind);
                for (const std::optional<ModelKind> other : {std::optional<ModelKind>{}, std::optional{comparable.back()}}) {
                    options.model = kind;
                    options.compare = other;
                    const bool learned = kind == ModelKind::Learned;
                    const std::optional<BricksPlaced> placed = learned ? std::optional{BricksPlaced{.on = {BackendKind::Avx2, BackendKind::Avx2, BackendKind::Avx2}}} : std::nullopt;
                    with.bricks = learned ? std::optional{BricksShown{.bricks = {.patch = 8, .pixels = 64, .seen = 64, .latent = 32, .encoderHidden = 128, .predictorInputs = 128, .predictorHidden = 128, .decoderHidden = 128}, .geometry = {128, 128}, .computedBy = "what computes them"}} : std::nullopt;
                    const GraphOffers offers = graphOffers(options, placed, {}, false, all, comparable);
                    Assertions::require(offers.rules.size() == 4 && offers.compared.size() == comparable.size() && std::ranges::count(offers.rules, true, &GraphOffer::joined) == (learned ? 0 : 1) && offers.learned && offers.learned->joined == learned,
                                        "one model runs, and it is not compared with itself");
                    const std::vector<GraphPlace> places = graphPlaces(where, offers);
                    Assertions::require(std::ranges::count(places, std::string{"the learned model"}, [](const GraphPlace& place) { return place.offer.words; }) == (learned ? 0 : 1), "the learned model has a place until it runs: its bricks have theirs then");
                    for (std::size_t a = 0; a < places.size(); ++a) {
                        for (std::size_t b = a + 1; b < places.size(); ++b) {
                            const Area& one = places[a].box;
                            const Area& two = places[b].box;
                            Assertions::require(one.x + one.width <= two.x || two.x + two.width <= one.x || one.y + one.height <= two.y || two.y + two.height <= one.y, "'{}' and '{}' are apart", places[a].offer.words, places[b].offer.words);
                        }
                        Assertions::require(places[a].box.height >= 14.0F, "a place has room for its words");
                    }
                    const DeviceDrawing drawn = drawGraph(where, with, "a model", offers);
                    const Area error = GraphGrid{where}.part(4, 0, offers.outputs.size());
                    Assertions::require(ends(drawn, error.x, error, ModelColours::link) == 1 && ends(drawn, error.x, error, GraphColours::compared) == (other ? 1 : 0), "the error is reached by the model, and by the one it is compared with");
                    for (const GraphPlace& place : places) {
                        if (place.offer.control == "model" || place.offer.control == "compare") {
                            const bool fed = ends(drawn, place.box.x, place.box, ModelColours::link) == 1;
                            Assertions::require(fed == place.offer.joined, "'{}' is fed when it runs, and only then", place.offer.words);
                            Assertions::require(place.answers() == (!place.offer.joined || place.offer.control == "compare"), "a model is changed for another, a comparison is taken away");
                        }
                    }
                }
            }
            options.model = ModelKind::Linear;
            options.compare.reset();
            const GraphOffers alone = graphOffers(options, std::nullopt);
            Assertions::assertTrue(alone.rules.size() == 1 && alone.rules[0].joined && !alone.learned && std::ranges::any_of(drawGraph(where, with, "linear", alone).captions, [](const Caption& caption) { return caption.text.contains("no learned model to join"); }),
                                   "without weights the view says that there is no learned model");
        })
        .Execute();
}};

const speclab::Register offersTheWeights{"The graph of a session shows the files it reads and the weights it can be given", "app,unit", [] {
    return speclab::Test("APP-GRAPH-005")
        .Then("each weights file of the folder has a place, by what tells its name from the others, and the one read is joined to every brick wherever it is computed; with a rule none is read; of a folder that holds many, those around the one in force are shown and the view says how many are not; the file of the source is joined to it, and a source that makes its frames has none", [] {
            const Area where{5.0F, 6.0F, 900.0F, 460.0F};
            Options options;
            options.source = SourceKind::Simulated;
            options.model = ModelKind::Learned;
            options.weights = "somewhere/patch-predictor-v2.safetensors";
            const auto wordsOf = [](const std::vector<GraphOffer>& weights) {
                std::vector<std::string> words;
                for (const GraphOffer& one : weights) {
                    words.push_back((one.joined ? "*" : "") + one.words);
                }
                return words;
            };
            const FilesOffered three{.names = {"patch-predictor-v1.safetensors", "patch-predictor-v2.safetensors", "patch-predictor-v3-trial.safetensors"}, .found = 3};
            Assertions::assertTrue(wordsOf(graphWeights(options, three)) == std::vector<std::string>{"v1", "*v2", "v3-trial"}, "a file is told by what its name does not share");
            Assertions::assertTrue(wordsOf(graphWeights(options, {.names = {"patch-predictor-v2.safetensors"}, .found = 1})) == std::vector<std::string>{"*patch-predictor-v2"}, "alone, by its whole name");
            Assertions::assertTrue(wordsOf(graphWeights(options, {.names = {"patch.safetensors", "patch-predictor-v2.safetensors"}, .found = 2})) == std::vector<std::string>{"patch", "*patch-predictor-v2"}, "and names that share no whole word are not cut");
            FilesOffered many;
            for (int number = 10; number < 40; ++number) {
                many.names.push_back(std::format("run-{}.safetensors", number));
            }
            many.found = 45;
            for (const int number : {10, 13, 25, 38, 39}) {
                options.weights = std::format("somewhere/run-{}.safetensors", number);
                const GraphOffers offers = graphOffers(options, std::nullopt, {}, false, {}, {}, many);
                Assertions::require(offers.weights.size() == graphWeightsShown && std::ranges::count(offers.weights, true, &GraphOffer::joined) == 1 && std::ranges::find(offers.weights, true, &GraphOffer::joined)->words == std::to_string(number) && offers.weightsLeftOut == 45 - graphWeightsShown,
                                    "the one in force is among those shown, wherever it is in the folder: {}", number);
            }

            // The lines in the colour of the storage that end on the left of each brick.
            ConductedWith with;
            with.stream.geometry = {128, 128};
            with.bricks = BricksShown{.bricks = {.patch = 8, .pixels = 64, .seen = 64, .latent = 32, .encoderHidden = 128, .predictorInputs = 128, .predictorHidden = 128, .decoderHidden = 128}, .geometry = {128, 128}, .computedBy = "what computes them"};
            options.weights = "somewhere/patch-predictor-v2.safetensors";
            const auto drawnOf = [&](const GraphOffers& offers) { return drawGraph(where, with, "a model", offers); };
            const auto reaches = [](const DeviceDrawing& drawn, float x, float from, float to) {
                return std::ranges::any_of(drawn.shapes, [&](const Shape& shape) { return shape.kind == Shape::Kind::Line && shape.colour == GraphColours::storage && shape.x1 == x && shape.y1 >= from && shape.y1 <= to; });
            };
            const GraphGrid grid{where};
            for (const auto& [kind, name] : graphRows) {
                const GraphOffers offers = graphOffers(options, BricksPlaced{.on = {kind, BackendKind::Avx2, kind}}, {}, false, {}, {}, three);
                const DeviceDrawing drawn = drawnOf(offers);
                for (std::size_t brick = 0; brick < graphBricks.size(); ++brick) {
                    const Area box = grid.box(*graphRowOf(offers.bricks->on[brick]), brick + 1);
                    Assertions::require(reaches(drawn, box.x, box.y, box.y + box.height), "the weights go to the {}", graphBricks[brick]);
                }
                for (const Shape& shape : drawn.shapes) {
                    Assertions::require(std::min(shape.x0, shape.x1) >= where.x && std::max(shape.x0, shape.x1) <= where.x + where.width && std::max(shape.y0, shape.y1) <= where.y + where.height, "a shape is in the view");
                }
            }
            options.model = ModelKind::Persistence;
            const GraphOffers rule = graphOffers(options, std::nullopt, {}, false, {}, {}, three);
            const DeviceDrawing ruled = drawnOf(rule);
            Assertions::assertTrue(std::ranges::none_of(rule.weights, &GraphOffer::joined) && std::ranges::none_of(ruled.shapes, [](const Shape& shape) { return shape.colour == GraphColours::storage; }) &&
                                       std::ranges::any_of(ruled.rows, [](const auto& row) { return row.first == "Weights" && row.second.starts_with("none is read"); }),
                                   "a rule reads no weights, and a file offered then is one to press");
            options.source = SourceKind::Replay;
            options.input = "elsewhere/loop.wbrec";
            const GraphOffers reading = graphOffers(options, std::nullopt);
            const DeviceDrawing read = drawnOf(reading);
            const Area source = grid.part(0, reading.sources.size() - 1, reading.sources.size());
            Assertions::assertTrue(reading.file == "loop.wbrec" && reaches(read, source.x + 0.5F * source.width, source.y + source.height - 1.0F, source.y + source.height + 1.0F), "the file of the source goes to it");
        })
        .Execute();
}};

const speclab::Register showsTheTrainer{"The graph of a session shows the training of the window, on the processor that computes it", "app,unit", [] {
    return speclab::Test("APP-GRAPH-006")
        .Then("without a training there is no trainer; with one it has a place, which starts it, then stops it, and offers nothing while it stops; it is joined to the storage it reads while it runs, and to the weights once they are written, which have a place when they are not among those of the folder", [] {
            const Area where{5.0F, 6.0F, 900.0F, 460.0F};
            Options options;
            options.source = SourceKind::Simulated;
            options.model = ModelKind::Persistence;
            ConductedWith with;
            with.stream.geometry = {128, 128};
            const auto offered = [&](std::optional<GraphTrainer> trainer, const FilesOffered& files = {}) { return graphOffers(options, std::nullopt, {}, false, {}, {}, files, std::move(trainer)); };
            const auto controls = [&](const GraphOffers& offers) {
                std::vector<std::string> found;
                for (const GraphPlace& place : graphPlaces(where, offers)) {
                    if (place.offer.words == "the trainer" || place.offer.control.starts_with("training")) {
                        found.push_back(place.offer.words + ":" + place.offer.control);
                    }
                }
                return found;
            };
            const auto lines = [&](const GraphOffers& offers, std::uint32_t colour) {
                const DeviceDrawing drawn = drawGraph(where, with, "a rule", offers);
                for (const Shape& shape : drawn.shapes) {
                    Assertions::require(std::min(shape.x0, shape.x1) >= where.x && std::max(shape.x0, shape.x1) <= where.x + where.width && std::max(shape.y0, shape.y1) <= where.y + where.height, "a shape is in the view");
                }
                return std::ranges::count_if(drawn.shapes, [&](const Shape& shape) { return shape.kind == Shape::Kind::Line && shape.colour == colour; });
            };
            Assertions::assertTrue(controls(offered(std::nullopt)).empty(), "without a training there is none");
            GraphTrainer trainer{.said = "not started", .output = "elsewhere/new.safetensors"};
            Assertions::assertTrue(controls(offered(trainer)) == std::vector<std::string>{"the trainer:training"} && lines(offered(trainer), GraphColours::storage) == 0 && lines(offered(trainer), GraphColours::trainer) == 0,
                                   "before it runs it can be started, and nothing is read nor written");
            trainer.said = "step 10 of 30";
            trainer.runs = true;
            trainer.recordings = 2;
            Assertions::assertTrue(controls(offered(trainer)) == std::vector<std::string>{"the trainer:training"} && lines(offered(trainer), GraphColours::storage) == 0 && lines(offered(trainer), GraphColours::trainer) == 3,
                                   "while it runs it reads the storage");
            trainer.stopping = true;
            Assertions::assertTrue(controls(offered(trainer)) == std::vector<std::string>{"the trainer:"}, "asked to stop, it offers nothing");
            trainer.stopping = false;
            trainer.runs = false;
            trainer.written = true;
            Assertions::assertTrue(controls(offered(trainer)) == std::vector<std::string>{"the trainer:training", "new:training:use"} && lines(offered(trainer), GraphColours::storage) == 0 && lines(offered(trainer), GraphColours::trainer) == 3,
                                   "what it wrote has a place, and a line goes to it");
            options.weights = "elsewhere/old.safetensors";
            Assertions::assertTrue(controls(offered(trainer, {.names = {"new.safetensors", "old.safetensors"}, .found = 2})) == std::vector<std::string>{"the trainer:training"}, "and only one, when it is a file of the folder");
            // Its place is that of no other, wherever it is pressed.
            const GraphOffers whole = offered(trainer);
            const Area box = GraphGrid{where}.trainer();
            const auto places = graphPlaces(where, whole);
            for (const float down : {0.1F, 0.5F, 0.9F}) {
                const auto place = graphPlaceAt(places, box.x + 0.5F * box.width, box.y + down * box.height);
                Assertions::assertTrue(place && place->offer.words == "the trainer", "its place is its own");
            }
        })
        .Execute();
}};

const speclab::Register writesTheGraph{"The graph of a session is written as text", "app,unit", [] {
    return speclab::Test("APP-GRAPH-007")
        .Then("what is joined is there, each brick in the backend that computes it, what is moved is on the lines, and what could be joined and is not is left out", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.model = ModelKind::Learned;
            options.weights = "somewhere/patch-predictor-v7.safetensors";
            options.robot = true;
            options.guide = GuideKind::Predicted;
            options.compare = ModelKind::Linear;
            const std::vector comparable{ModelKind::Persistence, ModelKind::Linear};
            const BricksShown shown{.bricks = {.patch = 8, .pixels = 64, .seen = 64, .latent = 32, .encoderHidden = 128, .predictorInputs = 128, .predictorHidden = 128, .decoderHidden = 128}, .geometry = {128, 128}, .computedBy = "what computes them"};
            StreamDescription stream;
            stream.name = "a \"simulated\" source";
            stream.geometry = {128, 128};
            const GraphOffers offers = graphOffers(options, BricksPlaced{.on = {BackendKind::Avx2, BackendKind::Vulkan, BackendKind::Avx2}}, {}, false, {}, comparable,
                                                   {.names = {"patch-predictor-v6.safetensors", "patch-predictor-v7.safetensors"}, .found = 2});
            const std::string_view expected = R"(flowchart LR
    subgraph program ["the program, in its memory"]
        source["a #quot;simulated#quot; source<br/>128 x 128"]
        compared["linear, run on the same frames"]
        error["its error"]
        arm["the simulated arm: nothing real is moved"]
    end
    subgraph on1 ["processor AVX2"]
        encoder["encoder"]
        decoder["decoder"]
    end
    subgraph on3 ["card Vulkan"]
        predictor["predictor"]
    end
    subgraph storage ["storage"]
        weights[("patch-predictor-v7.safetensors")]
    end
    source -->|"the two last frames to the encoder, 16384 numbers each"| encoder
    encoder -->|"their latents to the predictor, 8192 numbers each"| predictor
    predictor -->|"the latents predicted to the decoder, 8192 numbers"| decoder
    decoder -->|"the frame predicted to the program, 16384 numbers"| error
    weights -.->|"placed when the session is made"| encoder & predictor & decoder
    source -->|"the last frames"| compared
    compared -->|"the frame predicted"| error
    source -->|"the frame observed"| error
    decoder -->|"the frame predicted guides it"| arm
    arm -->|"moves the probe"| source
)";
            Assertions::assertEqual(std::string{expected}, graphText(offers, stream, "a model", shown));
            // An encoder that sees around its patches is given more than them, and the decoder is given the last frame apart, even on one backend.
            BricksShown around = shown;
            around.bricks.margin = 4;
            around.bricks.seen = 256;
            const std::vector<GraphMove> moves = graphMoves({.on = {BackendKind::Avx2, BackendKind::Avx2, BackendKind::Avx2}}, around);
            Assertions::assertTrue(moves.size() == 5 && moves[0].what.contains("65536 numbers each") && moves[3].what.contains("the last frame once more") && moves[3].what.contains("16384 numbers"),
                                   "what the encoder sees goes to it, and the frame to the decoder");
            BricksShown filteredFirst = shown;
            filteredFirst.bricks.fromFilter = true;
            const std::vector<GraphMove> started = graphMoves({.on = {BackendKind::Avx2, BackendKind::Avx2, BackendKind::Avx2}}, filteredFirst);
            Assertions::assertTrue(started.size() == 5 && started[3].what.contains("what the filter predicts, to the decoder"), "a model that starts from a filter gives its decoder what the filter predicts");

            Options file;
            file.source = SourceKind::Replay;
            file.input = "elsewhere/loop.wbrec";
            const std::string_view rule = R"(flowchart LR
    subgraph program ["the program, in its memory"]
        source["a #quot;simulated#quot; source<br/>128 x 128"]
        model["persistence"]
        error["its error"]
    end
    subgraph storage ["storage"]
        file[("loop.wbrec")]
    end
    file -->|"read"| source
    source -->|"the last frames"| model
    model -->|"the frame predicted"| error
    source -->|"the frame observed"| error
)";
            Assertions::assertEqual(std::string{rule}, graphText(graphOffers(file, std::nullopt), stream, "persistence", std::nullopt));
        })
        .Then("the command line makes the session ready and runs no frame; with what shows, records or saves a session it is refused", [] {
            const auto parse = [](std::initializer_list<std::string_view> arguments) { return parseOptions(std::vector<std::string_view>{arguments}); };
            const auto options = parse({"--graph", "--source", "simulated", "--model", "shift"});
            Assertions::require(options.has_value(), "--graph takes what a session is made of");
            const auto text = graphReport(*options);
            Assertions::assertTrue(text && text->starts_with("flowchart LR") && text->contains("model[\"shifted persistence\"]"), "the graph of that session");
            for (const auto& refused : {std::vector<std::string_view>{"--graph", "--view"}, {"--graph", "--record", "a.wbrec"}, {"--graph", "--model", "learned", "--weights", "a.safetensors", "--save-plan", "a.wbplan"}, {"--graph", "--probe"}, {"--graph", "--save-experiment", "a.wbexp"}}) {
                Assertions::require(!parseOptions(refused).has_value(), "{} is refused with --graph", refused[1]);
            }
        })
        .Execute();
}};

} // namespace
