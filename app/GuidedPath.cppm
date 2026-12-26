// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: a guided path through the experiment a window shows (ADR-017; roadmap, A9): five
//       stations from the source of the frames to the simulated arm, each with what it is, the
//       figures of this very session that it speaks of, and where to look. It answers three
//       questions the workshop is asked: where the weights travel, what a latent is, and why a
//       model that predicts well can guide badly.
//
// The words are written here; a page only places them. Every figure in them is one of the lines
// of the session (`worldbolt.app.explained`) or a size the weights and the stream state: a
// station says nothing that the session does not, and says what the session lacks when it lacks
// it. What a station says of how the workshop works is a statement about the code, not a measure.

export module worldbolt.app.guided;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.sinks;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.modelview;
import worldbolt.app.conductor;
import worldbolt.app.explained;

export namespace worldbolt::app {

/// A station of the path: one thing of the experiment, explained with the session's own figures.
struct PathStation {
    std::string id;     ///< "source", "weights", "latent", "score", "arm".
    std::string name;   ///< In a word or two, for its box.
    std::string figure; ///< One figure of the session for its box, or what the session lacks.
    std::string title;  ///< What the station answers.
    std::string text;   ///< The explanation, with the figures of the session in it.
    std::string look;   ///< Where else in the window it is shown. Empty: nowhere else.
    bool here{true};    ///< False when the session has no such thing: the text says what to start instead.
    /// The views of the window that show it, by their names there: "machine", "model", "latents",
    /// "arm". A window opens them when it is asked, where the session has them.
    std::vector<std::string> views{};
    /// The lines of the session the station speaks of, each with where it comes from.
    std::vector<Explained> lines{};
};

/// How many stations a path has.
constexpr std::size_t pathStations = 5;

/// The path through a session: its stations in order, from the source to the arm. `figures` are
/// the lines of the session as its panel shows them, `armFigures` those of its arm.
[[nodiscard]] std::vector<PathStation> guidedPath(const Conducted& state, const ConductedWith& with, const std::vector<Explained>& figures,
                                                  const std::vector<Explained>& armFigures) {
    const StreamDescription& stream = with.stream;
    const std::string origin = stream.provenance == stream.origin ? std::string{toString(stream.origin)}
                                                                 : std::format("{}, {}", toString(stream.origin), toString(stream.provenance));
    const PredictionStatistics& measured = state.statistics;
    const auto labelled = [&](std::initializer_list<std::string_view> labels) {
        std::vector<Explained> chosen;
        for (const Explained& line : figures) {
            if (!line.detail && std::ranges::contains(labels, std::string_view{line.label})) {
                chosen.push_back(line);
            }
        }
        return chosen;
    };
    // What the engine said when the model was assembled: a label, and its words.
    const auto said = [&](std::string_view label) -> std::string {
        for (const Explained& line : figures) {
            if (line.detail && line.id.starts_with("said ") && line.label == label) {
                return line.value;
            }
        }
        return {};
    };
    std::vector<PathStation> path;

    // 1. The frames.
    {
        PathStation station{.id = "source",
                            .name = "The frames",
                            .figure = std::format("{} x {}, {}", stream.geometry.width, stream.geometry.height, origin),
                            .title = "Where the frames come from",
                            .text = {},
                            .look = "The image on the left of the scene is the frame the source gave last."};
        station.text = std::format("A session takes its frames one at a time from a source: here {}, frames of {} x {} ({}){}. Its data is {}: every stream "
                                   "states its origin, and whatever is said of this session is said of {} data, not of a patient (ADR-010). {} frames were taken "
                                   "since the session was last started.",
                                   stream.name, stream.geometry.width, stream.geometry.height, toString(stream.modality),
                                   stream.framesPerSecond > 0.0 ? std::format(", {:g} a second", stream.framesPerSecond) : std::string{}, origin, origin,
                                   measured.frames);
        station.lines = labelled({"Frames"});
        path.push_back(std::move(station));
    }

    // 2. The weights.
    {
        PathStation station{.id = "weights", .name = "The weights", .figure = {}, .title = "Where the weights travel", .text = {}, .look = {}};
        const std::string read = said("read");
        const std::string engine = said("engine");
        if (with.engine.empty() || read.empty()) {
            station.here = false;
            station.figure = "none in this session";
            station.text = std::format("The model of this session, {}, has no weights: it is a rule written in the code, and nothing travels. Choose the learned patch "
                                       "predictor, with the control Model, to follow weights from their file to where they are computed with.",
                                       state.model);
        } else {
            station.figure = read.substr(0, read.find(" through"));
            const std::string chosen = said("chosen");
            station.text = std::format("The weights of a learned model are numbers in a file. For this session the engine read {}. It then placed them where the "
                                       "model is computed: {}. {}Nothing moves without being counted: a byte placed where a backend computes, or brought back, is an "
                                       "event the engine publishes, and the lines below are sums of those events (ADR-012, ADR-017).",
                                       read, engine.empty() ? std::string{"the engine did not say where"} : engine,
                                       chosen.empty() ? std::string{} : std::format("What computes was chosen {}. ", chosen));
            station.look = "The panel Machine shows the links the bytes crossed, and what each link gave when it was measured.";
            station.views = {"machine"};
            for (const Explained& line : figures) {
                if (line.detail && (line.id.starts_with("said ") || line.id.starts_with("moved: ") || line.id.starts_with("held: "))) {
                    station.lines.push_back(line);
                }
            }
        }
        path.push_back(std::move(station));
    }

    // 3. A latent.
    {
        PathStation station{.id = "latent", .name = "A latent", .figure = {}, .title = "What a latent is", .text = {}, .look = {}};
        if (!with.bricks || with.bricks->patches() == 0) {
            station.here = false;
            station.figure = "none in this session";
            station.text = std::format("The model of this session, {}, works on the pixels of a frame and holds nothing else of it: it has no latent. Choose the "
                                       "learned patch predictor, with the control Model, to see what a model keeps of a frame.",
                                       state.model);
        } else {
            const BricksShown& shown = *with.bricks;
            const auto& b = shown.bricks;
            const std::size_t patches = shown.patches();
            const std::size_t pixels = static_cast<std::size_t>(shown.geometry.width) * shown.geometry.height;
            station.figure = std::format("{} numbers a patch", b.latent);
            station.text = std::format("This model does not predict pixels from pixels. A frame of {} x {} is cut into {} patches of {} x {}; one encoder turns the "
                                       "{} numbers of each patch{} into {}: that is the latent of the patch, what the model holds of it. The predictor gives the latent "
                                       "of each patch in the frame to come from its latents in the last two frames{}, and the decoder turns that back into pixels. A "
                                       "frame of {} numbers is {} x {} = {} once encoded. A latent has no unit and no meaning of its own: only what the "
                                       "decoder makes of it can be compared with an image.{}",
                                       shown.geometry.width, shown.geometry.height, patches, b.patch, b.patch, b.seen, b.margin != 0 ? std::format(", with the {} pixels around it,", b.margin) : std::string{}, b.latent,
                                       b.toldTheMotion ? " and from how far the probe was moved" : "", pixels, patches, b.latent, patches * b.latent,
                                       b.fromFilter ? " What the decoder gives is a change: here it is added to what a filter, a weighted sum of the pixels around each pixel, predicts from the two frames." : "");
            station.look = "The panel Model draws these bricks. The panel Latents shows the latents of this session projected on two axes: press a patch of an image "
                           "to follow its own.";
            station.views = {"model", "latents"};
            const std::string sizes = "sizes, as the weights and the stream state them, and their products: nothing here is measured";
            station.lines.push_back({"Patches", std::format("{} in a frame, of {} x {} pixels", patches, b.patch, b.patch), false, sizes});
            station.lines.push_back({"Latent", std::format("{} numbers for the {} of a patch", b.latent, b.pixels), false, sizes});
            station.lines.push_back({"A frame, encoded", std::format("{} numbers for {} pixels", patches * b.latent, pixels), false, sizes});
        }
        path.push_back(std::move(station));
    }

    // 4. The score.
    {
        PathStation station{.id = "score",
                            .name = "The score",
                            .figure = measured.scoredFrames > 0 ? std::format("{:.6f} mean squared", measured.meanSquaredError) : std::string{"no frame scored yet"},
                            .title = "How a prediction is judged",
                            .text = {},
                            .look = "The image in the middle of the scene is the prediction, and the one on the right its difference with the frame, made brighter."};
        station.text = std::format("A prediction is judged before the model sees what it predicted: the session takes a frame, compares it with the frame the model "
                                   "had predicted for that instant, and only then lets the model observe it (ADR-005). The error of a step is the mean, over the "
                                   "pixels, of the square of the difference, intensities between 0 and 1. {} A figure means something only beside that of a "
                                   "predictor that learns nothing: choose persistence with the control Model, and read the same line over the same frames.",
                                   measured.scoredFrames > 0 ? std::format("So far: {:.6f} over {} frames scored of {} observed.", measured.meanSquaredError,
                                                                           measured.scoredFrames, measured.frames)
                                                             : std::string{"So far no frame was scored: the first ones have no prediction to be compared with."});
        station.lines = labelled({"Model", "Frames", "Error of the last step", "Mean error", "To predict"});
        path.push_back(std::move(station));
    }

    // 5. The arm.
    {
        PathStation station{.id = "arm", .name = "The arm", .figure = {}, .title = "Why a model that predicts well can guide badly", .text = {}, .look = {}};
        if (!state.arm) {
            station.here = false;
            station.figure = "none in this session";
            station.text = "This session has no arm. Started with --robot, a simulated arm holds the probe over tissue that drifts and is asked to keep the cavity "
                           "under it, guided by the frames: nothing real is moved. The error of a prediction is a mean over every pixel of a frame; an arm guided by "
                           "a frame depends on one thing in it, where the cavity is. The two are not the same measure, and the order of two models on one is not "
                           "always their order on the other (ADR-007).";
        } else {
            const ArmShown& arm = *state.arm;
            const auto& tracking = arm.tracking;
            station.figure = tracking.frames > 0 ? std::format("{:.3f} mm off centre", tracking.meanAbsoluteOffsetMetres * 1e3) : std::string{"no frame yet"};
            station.text = std::format(
                "A simulated arm holds the probe over tissue that drifts: nothing real is moved. The guidance looks at {}, finds where the cavity is in it, and {}. "
                "The error of a prediction is a mean over every pixel of a frame; the arm depends on one thing in that frame, where the cavity is, and on having "
                "it in time. A prediction can be close on average and still put the cavity beside where it will be. {} These are two measures of two "
                "things: ADR-007 records a model that predicts a swept probe better than persistence does, and guides the arm worse than persistence does. "
                "None of it is evidence about a robot or a patient.",
                arm.looksAtPrediction ? "the frame the model predicted" : "the frame just acquired, which no real system has in time",
                arm.guided ? "commands the arm to bring it under the probe" : "only watches: the arm is not commanded",
                tracking.frames > 0 ? std::format("In this session {}, and the cavity was {:.3f} mm from the centre of the image on average, {:.3f} mm at worst, "
                                                  "over {} frames.",
                                                  // An error is said only once a prediction was scored: before that it is not a measure.
                                                  measured.scoredFrames > 0
                                                      ? std::format("the mean squared error of the predictions is {:.6f}", measured.meanSquaredError)
                                                      : std::string{"no prediction was scored yet"},
                                                  tracking.meanAbsoluteOffsetMetres * 1e3, tracking.worstAbsoluteOffsetMetres * 1e3, tracking.frames)
                                    : std::string{"In this session no frame reached the guidance yet."});
            station.look = "The panel Arm shows the arm from above, where the cavity is and where the guidance saw it.";
            station.views = {"arm"};
            station.lines = labelled({"Mean error"});
            for (const Explained& line : armFigures) {
                if (line.label != "Session") {
                    station.lines.push_back(line);
                }
            }
        }
        path.push_back(std::move(station));
    }
    return path;
}

/// The path through a conducted session.
[[nodiscard]] std::vector<PathStation> guidedPath(const Conductor& conductor) {
    return guidedPath(conductor.state(), conductor.with(), explainedFigures(conductor, ""), explainedFigures(conductor, "arm"));
}

/// The colours of the view of a path, as a word reads: opacity, red, green, blue.
struct PathColours {
    static constexpr std::uint32_t station = 0xFF7D8894U; ///< A station.
    static constexpr std::uint32_t current = 0xFFF2CC60U; ///< The one that is explained: amber.
    static constexpr std::uint32_t lacking = 0xFF4A5560U; ///< One the session has not: dim.
    static constexpr std::uint32_t filled = 0x2AF2CC60U;  ///< Under the one that is explained.
    static constexpr std::uint32_t link = 0xFF7D8894U;    ///< From a station to the next.
};

/// The least area in which a path is drawn; in a smaller one it says so.
constexpr float pathLeastWidth = 520.0F;
constexpr float pathLeastHeight = 190.0F;

/// The box of a station in an area: the stations are a row along its top.
[[nodiscard]] Area stationBox(Area where, std::size_t station) {
    const float pad = 12.0F;
    const float gap = 18.0F;
    const float width = (where.width - 2.0F * pad - static_cast<float>(pathStations - 1) * gap) / static_cast<float>(pathStations);
    const float height = std::clamp(0.24F * where.height, 46.0F, 84.0F);
    return {where.x + pad + static_cast<float>(station) * (width + gap), where.y + pad, width, height};
}

/// The station whose box holds a point of the area, or nothing.
[[nodiscard]] std::optional<std::size_t> stationAt(Area where, float x, float y) {
    if (where.width < pathLeastWidth || where.height < pathLeastHeight) {
        return std::nullopt;
    }
    for (std::size_t station = 0; station < pathStations; ++station) {
        const Area box = stationBox(where, station);
        if (x >= box.x && x < box.x + box.width && y >= box.y && y < box.y + box.height) {
            return station;
        }
    }
    return std::nullopt;
}

/// What is drawn of a path: shapes for the card, words for the page, and the lines of the
/// station that is explained, each with where it comes from.
struct PathDrawing {
    std::vector<compute::VulkanBackend::Shape> shapes;
    std::vector<Caption> captions;
    std::vector<Explained> rows;
};

/// The view of a path in an area of a scene: its stations as a row of boxes joined from the
/// first to the last, the one that is explained marked, and under them what it answers, its
/// explanation and where else to look.
[[nodiscard]] PathDrawing drawPath(Area where, const std::vector<PathStation>& path, std::size_t current) {
    using Shape = compute::VulkanBackend::Shape;
    PathDrawing drawing;
    if (where.width <= 0.0F || where.height <= 0.0F || path.empty()) {
        return drawing;
    }
    current = std::min(current, path.size() - 1);
    const PathStation& explained = path[current];
    const auto words = [&](std::string text, float left, float top, float right, float bottom, CaptionPlace place) {
        drawing.captions.push_back({.text = std::move(text),
                                    .x = static_cast<double>((left - where.x) / where.width),
                                    .y = static_cast<double>((top - where.y) / where.height),
                                    .width = static_cast<double>((right - left) / where.width),
                                    .height = static_cast<double>((bottom - top) / where.height),
                                    .place = place});
    };
    drawing.shapes.push_back({.x0 = where.x, .y0 = where.y, .x1 = where.x + where.width, .y1 = where.y + where.height, .radius = 10.0F, .colour = DeviceColours::backdrop});
    drawing.rows = explained.lines;
    drawing.rows.push_back({"What this is", "an explanation written in the code, with the figures of this session set in it", true,
                            "the words of a station are a statement about how the workshop works, checked by reading and not measured; each figure in them is one "
                            "of the lines above, or a size the weights and the stream state"});
    if (where.width < pathLeastWidth || where.height < pathLeastHeight) {
        words("this view is too small for a path: enlarge it", where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F, where.y + where.height - 8.0F,
              CaptionPlace::Inside);
        return drawing;
    }
    for (std::size_t station = 0; station < path.size() && station < pathStations; ++station) {
        const Area box = stationBox(where, station);
        const bool marked = station == current;
        if (marked) {
            drawing.shapes.push_back({.x0 = box.x, .y0 = box.y, .x1 = box.x + box.width, .y1 = box.y + box.height, .radius = 6.0F, .colour = PathColours::filled});
        }
        drawing.shapes.push_back({.x0 = box.x,
                                  .y0 = box.y,
                                  .x1 = box.x + box.width,
                                  .y1 = box.y + box.height,
                                  .radius = 6.0F,
                                  .outline = marked ? 2.2F : 1.4F,
                                  .colour = marked ? PathColours::current : path[station].here ? PathColours::station : PathColours::lacking});
        words(std::format("{}. {}\n{}", station + 1, path[station].name, path[station].figure), box.x + 3.0F, box.y + 3.0F, box.x + box.width - 3.0F,
              box.y + box.height - 3.0F, CaptionPlace::Inside);
        if (station + 1 < path.size() && station + 1 < pathStations) {
            const Area next = stationBox(where, station + 1);
            const float y = box.y + 0.5F * box.height;
            const float x0 = box.x + box.width;
            const float x1 = next.x;
            drawing.shapes.push_back({.kind = Shape::Kind::Line, .x0 = x0, .y0 = y, .x1 = x1, .y1 = y, .radius = 1.1F, .colour = PathColours::link});
            drawing.shapes.push_back({.kind = Shape::Kind::Line, .x0 = x1 - 6.0F, .y0 = y - 4.0F, .x1 = x1, .y1 = y, .radius = 1.1F, .colour = PathColours::link});
            drawing.shapes.push_back({.kind = Shape::Kind::Line, .x0 = x1 - 6.0F, .y0 = y + 4.0F, .x1 = x1, .y1 = y, .radius = 1.1F, .colour = PathColours::link});
        }
    }
    const Area first = stationBox(where, 0);
    const float top = first.y + first.height + 12.0F;
    std::string text = std::format("{} of {}. {}\n{}", current + 1, path.size(), explained.title, explained.text);
    if (!explained.look.empty()) {
        text += "\n" + explained.look;
    }
    words(std::move(text), where.x + 14.0F, top, where.x + where.width - 14.0F, where.y + where.height - 8.0F, CaptionPlace::Told);
    return drawing;
}

} // namespace worldbolt::app
