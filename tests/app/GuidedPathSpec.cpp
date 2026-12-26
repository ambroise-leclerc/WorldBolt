// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the guided path through an experiment: that its stations say the figures
//       of the session and nothing else, say what a session lacks, and are drawn where a press
//       finds them.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.sinks;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.modelview;
import worldbolt.app.conductor;
import worldbolt.app.explained;
import worldbolt.app.guided;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;

/// The path of a session that is described by hand, with its lines as its panel lists them.
std::vector<PathStation> pathOf(const Conducted& state, const ConductedWith& with) {
    return guidedPath(state, with, explainedFigures(state, with, nullptr, Totals{}, ""), explainedFigures(state, with, nullptr, Totals{}, "arm"));
}

/// A session of persistence over a synthetic stream, without an arm.
std::pair<Conducted, ConductedWith> plainSession() {
    Conducted state;
    state.kind = ModelKind::Persistence;
    state.model = "persistence";
    state.steps = 40;
    state.statistics.frames = 40;
    state.statistics.scoredFrames = 39;
    state.statistics.meanSquaredError = 0.004321;
    state.statistics.lastSquaredError = 0.004;
    ConductedWith with;
    with.stream.name = "synthetic ultrasound";
    with.stream.geometry = {96, 64};
    with.stream.modality = Modality::Ultrasound;
    with.stream.framesPerSecond = 30.0;
    return {state, with};
}

/// The same with a learned model, as the engine describes one, and a simulated arm.
std::pair<Conducted, ConductedWith> learnedSessionWithArm() {
    auto [state, with] = plainSession();
    state.kind = ModelKind::Learned;
    state.model = "patch predictor";
    state.hasLatents = true;
    with.stream.origin = Provenance::Simulated;
    with.stream.provenance = Provenance::Simulated;
    with.engine = "weights sha256 0123abcd\nread        571 KiB through the mapping lane in 0.21 ms\nengine      AVX2 backend, 8 floats at a time\n"
                  "plan        ee4938b2660a, 14 operations\n  held      1 holding\nchosen      by the command line";
    BricksShown bricks;
    bricks.geometry = with.stream.geometry;
    bricks.bricks.patch = 8;
    bricks.bricks.pixels = 64;
    bricks.bricks.seen = 64;
    bricks.bricks.latent = 24;
    bricks.bricks.encoderHidden = 48;
    bricks.bricks.predictorInputs = 96;
    bricks.bricks.predictorHidden = 64;
    bricks.bricks.decoderHidden = 48;
    bricks.computedBy = "AVX2 backend";
    with.bricks = bricks;
    with.robot = "a simulated arm";
    ArmShown arm;
    arm.simulator = "a simulated arm";
    arm.looksAtPrediction = true;
    arm.guided = true;
    arm.tracking.frames = 40;
    arm.tracking.guided = 39;
    arm.tracking.meanAbsoluteOffsetMetres = 0.000213;
    arm.tracking.worstAbsoluteOffsetMetres = 0.000587;
    state.arm = arm;
    return {state, with};
}

const speclab::Register saysTheSession{"A guided path says the figures of its session, and what the session lacks", "app,unit", [] {
    return speclab::Test("APP-PATH-001")
        .Then("a path has five stations, from the frames to the arm; each figure it says is a line of the session or a size its model states; every line it lists says where it comes from; a session without weights, latents or an arm is told so, with what to start instead", [] {
            const auto [state, with] = learnedSessionWithArm();
            const std::vector<PathStation> path = pathOf(state, with);
            Assertions::require(path.size() == pathStations, "a path has {} stations", pathStations);
            const std::array<std::string_view, 5> ids{"source", "weights", "latent", "score", "arm"};
            for (std::size_t station = 0; station < path.size(); ++station) {
                Assertions::assertEqual(std::string{ids[station]}, path[station].id);
                Assertions::assertTrue(path[station].here && !path[station].name.empty() && !path[station].figure.empty() && !path[station].title.empty() && !path[station].text.empty(),
                                       std::format("the station {} of a whole session is there, with its words", ids[station]));
                Assertions::assertTrue(!path[station].lines.empty(), std::format("the station {} lists lines of the session", ids[station]));
                for (const Explained& line : path[station].lines) {
                    Assertions::assertTrue(!line.from.empty(), std::format("the line '{}' of the station {} says where it comes from", line.label, ids[station]));
                }
            }
            // The views of the window each station names, for a window to open them.
            Assertions::assertTrue(path[0].views.empty() && path[1].views == std::vector<std::string>{"machine"} && path[2].views == std::vector<std::string>{"model", "latents"} &&
                                       path[3].views.empty() && path[4].views == std::vector<std::string>{"arm"},
                                   "the weights name the machine, a latent the bricks and the latents, the arm its view");
            // The frames: what the stream says of itself, and its origin.
            Assertions::assertEqual(std::string{"96 x 64, simulated"}, path[0].figure);
            Assertions::assertTrue(path[0].text.contains("synthetic ultrasound") && path[0].text.contains("Its data is simulated") && path[0].text.contains("40 frames were taken") &&
                                       path[0].text.contains("30 a second"),
                                   path[0].text);
            // The weights: what the engine said when the model was assembled, word for word.
            Assertions::assertEqual(std::string{"571 KiB"}, path[1].figure);
            Assertions::assertTrue(path[1].text.contains("read 571 KiB through the mapping lane in 0.21 ms") && path[1].text.contains("AVX2 backend, 8 floats at a time") &&
                                       path[1].text.contains("chosen by the command line"),
                                   path[1].text);
            Assertions::assertTrue(std::ranges::any_of(path[1].lines, [](const Explained& line) { return line.label == "read" && line.value.starts_with("571 KiB"); }),
                                   "and its lines are those of the engine");
            // A latent: sizes the model and the stream state, and their products.
            Assertions::assertEqual(std::string{"24 numbers a patch"}, path[2].figure);
            Assertions::assertTrue(path[2].text.contains("cut into 96 patches of 8 x 8") && path[2].text.contains("64 numbers of each patch into 24") &&
                                       path[2].text.contains("96 x 24 = 2304") && path[2].text.contains("frame of 6144 numbers") && !path[2].text.contains("the probe was moved"),
                                   path[2].text);
            // The score: the session's own.
            Assertions::assertEqual(std::string{"0.004321 mean squared"}, path[3].figure);
            Assertions::assertTrue(path[3].text.contains("before the model sees what it predicted") && path[3].text.contains("0.004321 over 39 frames scored of 40 observed"), path[3].text);
            const auto mean = std::ranges::find(path[3].lines, std::string_view{"Mean error"}, [](const Explained& line) { return std::string_view{line.label}; });
            Assertions::require(mean != path[3].lines.end() && mean->value == "0.004321 (mean squared)", "the line of the mean error is the session's");
            // The arm: both measures side by side, and what they are not.
            Assertions::assertEqual(std::string{"0.213 mm off centre"}, path[4].figure);
            Assertions::assertTrue(path[4].title == "Why a model that predicts well can guide badly" && path[4].text.contains("nothing real is moved") &&
                                       path[4].text.contains("the frame the model predicted") && path[4].text.contains("commands the arm") &&
                                       path[4].text.contains("mean squared error of the predictions is 0.004321") &&
                                       path[4].text.contains("0.213 mm from the centre of the image on average, 0.587 mm at worst, over 40 frames") &&
                                       path[4].text.contains("None of it is evidence about a robot or a patient"),
                                   path[4].text);

            // A model told the motion says so; an arm that only watches, and one guided by the frame acquired, say so.
            auto [told, toldWith] = learnedSessionWithArm();
            toldWith.bricks->bricks.toldTheMotion = true;
            told.arm->guided = false;
            told.arm->looksAtPrediction = false;
            const std::vector<PathStation> other = pathOf(told, toldWith);
            Assertions::assertTrue(other[2].text.contains("and from how far the probe was moved"), "a model told the motion is said to be");
            Assertions::assertTrue(other[4].text.contains("the frame just acquired, which no real system has in time") && other[4].text.contains("only watches"), other[4].text);

            // The arm received a frame before any prediction was scored: its offset is said, and no error is.
            auto [first, firstWith] = learnedSessionWithArm();
            first.statistics = {};
            first.statistics.frames = 1;
            first.arm->tracking.frames = 1;
            const std::vector<PathStation> starting = pathOf(first, firstWith);
            Assertions::assertTrue(starting[4].text.contains("In this session no prediction was scored yet, and the cavity was 0.213 mm from the centre") &&
                                       !starting[4].text.contains("0.000000") && !starting[3].text.contains("0.000000"),
                                   starting[4].text);
            Assertions::assertTrue(std::ranges::none_of(starting[4].lines, [](const Explained& line) { return line.label == "Mean error"; }),
                                   "and no line of an error is listed where none was measured");

            // A session of persistence, without an arm: three stations say what it lacks, and what to start instead.
            const auto [plain, plainWith] = plainSession();
            const std::vector<PathStation> bare = pathOf(plain, plainWith);
            Assertions::require(bare.size() == pathStations, "a session that lacks things has its five stations all the same");
            Assertions::assertTrue(bare[0].here && bare[3].here && !bare[1].here && !bare[2].here && !bare[4].here, "the frames and the score are there; the rest is not");
            Assertions::assertEqual(std::string{"96 x 64, synthetic"}, bare[0].figure);
            for (const std::size_t station : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
                Assertions::assertEqual(std::string{"none in this session"}, bare[station].figure);
                Assertions::assertTrue(bare[station].lines.empty() && bare[station].look.empty() && bare[station].views.empty(), "a station that is not there lists no figure and names no view");
            }
            Assertions::assertTrue(bare[1].text.contains("persistence, has no weights") && bare[1].text.contains("Choose the learned patch predictor"), bare[1].text);
            Assertions::assertTrue(bare[2].text.contains("has no latent"), bare[2].text);
            Assertions::assertTrue(bare[4].text.contains("This session has no arm") && bare[4].text.contains("--robot") && bare[4].text.contains("nothing real is moved"), bare[4].text);
            // Before any frame is scored, no error is said.
            auto [early, earlyWith] = plainSession();
            early.statistics = {};
            const std::vector<PathStation> unscored = pathOf(early, earlyWith);
            Assertions::assertTrue(unscored[3].figure == "no frame scored yet" && unscored[3].text.contains("So far no frame was scored") && !unscored[3].text.contains("0.000000"),
                                   unscored[3].text);
        })
        .Execute();
}};

const speclab::Register isDrawnWhereItIsPressed{"A guided path is drawn as its stations, and a press on a station finds it", "app,unit", [] {
    return speclab::Test("APP-PATH-002")
        .Then("the stations are boxes in a row, in their order, joined from the first to the last; the one explained is the only one marked, and its words are told under the row; a press in a box finds its station and a press elsewhere none; an area too small says so and finds nothing", [] {
            using Shape = compute::VulkanBackend::Shape;
            const auto [state, with] = learnedSessionWithArm();
            const std::vector<PathStation> path = pathOf(state, with);
            const Area where{40.0F, 30.0F, 900.0F, 420.0F};
            for (std::size_t current = 0; current < pathStations; ++current) {
                const PathDrawing drawn = drawPath(where, path, current);
                // The boxes: one outlined for each station, in a row from left to right, inside the area.
                std::vector<Shape> boxes;
                for (const Shape& shape : drawn.shapes) {
                    if (shape.kind != Shape::Kind::Line && shape.outline > 0.0F) {
                        boxes.push_back(shape);
                    }
                    Assertions::require(shape.x0 >= where.x - 0.01F && shape.x1 <= where.x + where.width + 0.01F && shape.y0 >= where.y - 0.01F &&
                                            shape.y1 <= where.y + where.height + 0.01F,
                                        "every shape is in the area of the view");
                }
                Assertions::require(boxes.size() == pathStations, "a box for each station, not {}", boxes.size());
                for (std::size_t station = 0; station < pathStations; ++station) {
                    const Area box = stationBox(where, station);
                    Assertions::assertTrue(boxes[station].x0 == box.x && boxes[station].y0 == box.y && boxes[station].x1 == box.x + box.width, "the box drawn is the box of the station");
                    Assertions::assertTrue(station == 0 || boxes[station].x0 > boxes[station - 1].x1, "each to the right of the one before");
                    Assertions::assertTrue((boxes[station].colour == PathColours::current) == (station == current), "only the station explained is marked");
                    // A press in the box finds the station; so does one near its corners.
                    Assertions::require(stationAt(where, box.x + 0.5F * box.width, box.y + 0.5F * box.height) == station, "a press in the middle of a box finds its station");
                    Assertions::assertTrue(stationAt(where, box.x + 1.0F, box.y + 1.0F) == station && stationAt(where, box.x + box.width - 1.0F, box.y + box.height - 1.0F) == station,
                                           "and near its corners");
                    Assertions::assertTrue(!stationAt(where, box.x + box.width + 2.0F, box.y + 5.0F).has_value() && !stationAt(where, box.x + 5.0F, box.y + box.height + 2.0F).has_value(),
                                           "a press between two boxes, or under them, finds none");
                }
                // The links: four arrows, each of three lines.
                Assertions::assertEqual(std::size_t{3} * (pathStations - 1),
                                        static_cast<std::size_t>(std::ranges::count_if(drawn.shapes, [](const Shape& shape) { return shape.kind == Shape::Kind::Line; })));
                // The words: one caption in each box, then the explanation, told under the row.
                Assertions::require(drawn.captions.size() == pathStations + 1, "a caption a box, and the explanation");
                for (const Caption& caption : drawn.captions) {
                    Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 + 1e-6 && caption.y + caption.height <= 1.0 + 1e-6,
                                           "the words are placed in fractions of the view");
                }
                for (std::size_t station = 0; station < pathStations; ++station) {
                    Assertions::assertTrue(drawn.captions[station].place == CaptionPlace::Inside &&
                                               drawn.captions[station].text == std::format("{}. {}\n{}", station + 1, path[station].name, path[station].figure),
                                           "a box says its number, its name and its figure");
                }
                const Caption& told = drawn.captions.back();
                const Area firstBox = stationBox(where, 0);
                Assertions::assertTrue(told.place == CaptionPlace::Told && told.text.starts_with(std::format("{} of 5. {}\n{}", current + 1, path[current].title, path[current].text)) &&
                                           told.text.ends_with(path[current].look) && static_cast<float>(told.y) * where.height >= firstBox.y - where.y + firstBox.height,
                                       "the explanation of the station is told under the row, with where else to look");
                // The lines under the view: those of the station, then what the words are.
                Assertions::require(drawn.rows.size() == path[current].lines.size() + 1 && drawn.rows.back().label == "What this is" && !drawn.rows.back().from.empty(),
                                    "the lines are those of the station, and one that says the words are not a measure");
            }
            // A station the session has not is drawn dim, and can still be pressed and explained.
            const auto [plain, plainWith] = plainSession();
            const std::vector<PathStation> bare = pathOf(plain, plainWith);
            const PathDrawing lacking = drawPath(where, bare, 0);
            Assertions::assertEqual(std::ptrdiff_t{3}, std::ranges::count_if(lacking.shapes, [](const Shape& shape) { return shape.outline > 0.0F && shape.colour == PathColours::lacking; }));
            Assertions::assertTrue(drawPath(where, bare, 4).captions.back().text.contains("This session has no arm"), "and says what the session lacks");
            // Past the last station, the last is explained.
            Assertions::assertTrue(drawPath(where, path, 99).captions.back().text.starts_with("5 of 5."), "a station past the last is the last");
            // Too small: it says so, draws no station and finds none.
            const Area small{0.0F, 0.0F, 400.0F, 150.0F};
            const PathDrawing tiny = drawPath(small, path, 2);
            Assertions::assertTrue(tiny.captions.size() == 1 && tiny.captions.front().text.contains("too small for a path") &&
                                       std::ranges::none_of(tiny.shapes, [](const Shape& shape) { return shape.outline > 0.0F; }) && !tiny.rows.empty(),
                                   "an area too small says so, and keeps its lines");
            Assertions::assertTrue(!stationAt(small, 60.0F, 30.0F).has_value(), "and a press there finds no station");
            Assertions::assertTrue(drawPath({0.0F, 0.0F, 0.0F, 0.0F}, path, 0).shapes.empty() && drawPath(where, {}, 0).shapes.empty(), "nothing is drawn in no area, or of no path");
        })
        .Execute();
}};

const speclab::Register followsAConductedSession{"The path of a conducted session says what that session measured", "app,integration", [] {
    return speclab::Test("APP-PATH-003")
        .Then("with a learned model and the simulated arm, the stations say the error the session measured, the offset its guidance measured, the weights its engine read and the sizes of its model; started again with persistence, the weights and the latent are said to be lacking", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.robot = true;
            options.drift = {0.004, 4.0};
            options.model = ModelKind::Learned;
            options.weights = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v5.safetensors";
            auto made = Conductor::create(options, std::make_shared<EventStream>());
            if (!made) {
                // A machine without a card to draw, or a build without the simulator of the arm: it says so, and nothing more is checked.
                Assertions::require(made.error().code == ErrorCode::Unsupported && !made.error().message.empty(), "only what the machine lacks refuses: {}", made.error().message);
                return;
            }
            Conductor& conductor = **made;
            for (int step = 0; step < 30; ++step) {
                const auto done = conductor.tick();
                Assertions::require(done.has_value() && *done, "a step of the session");
            }
            const Conducted state = conductor.state();
            const std::vector<PathStation> path = guidedPath(conductor);
            Assertions::require(path.size() == pathStations && std::ranges::all_of(path, [](const PathStation& station) { return station.here; }),
                                "a session with weights and an arm has all its stations");
            Assertions::assertEqual(std::string{"64 x 64, simulated"}, path[0].figure);
            Assertions::assertTrue(path[0].text.contains("30 frames were taken"), path[0].text);
            // The weights: the figure is in what the engine of the session said.
            Assertions::assertTrue(conductor.with().engine.contains("read        " + path[1].figure + " through"), std::format("the weights read are the engine's: {}", path[1].figure));
            Assertions::assertTrue(std::ranges::any_of(path[1].lines, [](const Explained& line) { return line.label == "weights"; }) &&
                                       std::ranges::any_of(path[1].lines, [](const Explained& line) { return line.id.starts_with("moved: "); }),
                                   "with the digest of the file, and the bytes the engine said it moved");
            const BricksShown bricks = *conductor.with().bricks;
            Assertions::assertEqual(std::format("{} numbers a patch", bricks.bricks.latent), path[2].figure);
            Assertions::assertTrue(path[2].text.contains(std::format("cut into {} patches", bricks.patches())), path[2].text);
            Assertions::assertEqual(std::format("{:.6f} mean squared", state.statistics.meanSquaredError), path[3].figure);
            Assertions::require(state.arm.has_value() && state.arm->tracking.frames == 30, "the guidance received the frames of the session");
            Assertions::assertEqual(std::format("{:.3f} mm off centre", state.arm->tracking.meanAbsoluteOffsetMetres * 1e3), path[4].figure);
            std::println("the path of a session of 30 frames with the arm: {} | {} | {} | {} | {}", path[0].figure, path[1].figure, path[2].figure, path[3].figure, path[4].figure);

            Assertions::require(conductor.restart(ModelKind::Persistence).has_value(), "the model must be changed");
            Assertions::require(conductor.tick().has_value(), "a step of the second session");
            const std::vector<PathStation> after = guidedPath(conductor);
            Assertions::assertTrue(!after[1].here && !after[2].here && after[4].here && after[1].text.contains("has no weights"),
                                   "with persistence, the weights and the latent are lacking, and the arm is still there");
        })
        .Execute();
}};

} // namespace
