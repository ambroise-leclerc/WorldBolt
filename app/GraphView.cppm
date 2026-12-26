// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the experiment as a graph placed on the hardware, as a window shows it and as it is changed
//       there (ADR-017; roadmap, A6). A row for the program and one for each backend, in the order
//       processor then card; a column for each brick of the learned model, between where the frames
//       come from and what the session gives. A brick is where it is computed, a line is what is
//       moved. Every place that can be pressed is a control of the window under another form: it
//       names the one it stands for, and the value it gives it.
//
// Nothing here is measured but the time of a brick, which the view of the model gives too.

export module worldbolt.app.graphview;

import std;
import worldbolt.core;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.modelview;
import worldbolt.app.conductor;
import worldbolt.app.experimentview;

export namespace worldbolt::app {

/// The backends a brick can be put on, from the top of the view down, under the row of the program.
constexpr std::array<std::pair<BackendKind, std::string_view>, 5> graphRows{{{BackendKind::Reference, "processor\nreference"},
                                                                            {BackendKind::Avx2, "processor\nAVX2"},
                                                                            {BackendKind::Half, "processor\n16-bit floats"},
                                                                            {BackendKind::Vulkan, "card\nVulkan"},
                                                                            {BackendKind::VulkanHalf, "card, Vulkan\n16-bit floats"}}};
constexpr std::array<std::string_view, 3> graphBricks{"encoder", "predictor", "decoder"};
constexpr float graphLeastWidth = 560.0F;
constexpr float graphLeastHeight = 320.0F;

/// The colours of this view, as a word reads: opacity, red, green, blue. The ends are those of the view of an experiment.
struct GraphColours {
    static constexpr std::uint32_t source = 0xFF7EE787U;
    static constexpr std::uint32_t given = 0xFF58A6FFU;
    static constexpr std::uint32_t place = 0xFF2F3B48U;  ///< A place a brick can take: faint.
    static constexpr std::uint32_t device = 0xFF55626FU; ///< Around the rows of a device.
};

/// The rows and columns of the view in its area. Row 0 is the program, as high as two others, column 0
/// the source and column 4 what the session gives.
struct GraphGrid {
    static constexpr float pad = 14.0F;
    static constexpr float told = 104.0F; ///< The words of the rows.
    static constexpr float gap = 30.0F;   ///< Between two columns, where the lines go.
    static constexpr float apart = 12.0F; ///< Between the program, the processor and the card.
    static constexpr std::size_t programRows = 2;
    Area where{};

    [[nodiscard]] float rowHeight() const noexcept { return (where.height - 2.0F * pad - 2.0F * apart) / static_cast<float>(graphRows.size() + programRows); }
    [[nodiscard]] float heightOf(std::size_t row) const noexcept { return row == 0 ? static_cast<float>(programRows) * rowHeight() : rowHeight(); }
    [[nodiscard]] float columnWidth() const noexcept { return (where.width - 2.0F * pad - told - 4.0F * gap) / 5.0F; }
    [[nodiscard]] float top(std::size_t row) const noexcept {
        const float between = row == 0 ? 0.0F : computesOnACard(graphRows[row - 1].first) ? 2.0F * apart : apart;
        return where.y + pad + between + static_cast<float>(row == 0 ? 0 : row - 1 + programRows) * rowHeight();
    }
    [[nodiscard]] float left(std::size_t column) const noexcept { return where.x + pad + told + static_cast<float>(column) * (columnWidth() + gap); }
    [[nodiscard]] Area box(std::size_t row, std::size_t column) const noexcept { return {left(column), top(row) + 3.0F, columnWidth(), heightOf(row) - 6.0F}; }
    /// One of `of` places on top of each other in a column of the program.
    [[nodiscard]] Area part(std::size_t column, std::size_t at, std::size_t of) const noexcept {
        const Area all = box(0, column);
        const float each = (all.height + 4.0F) / static_cast<float>(std::max<std::size_t>(of, 1));
        return {all.x, all.y + static_cast<float>(at) * each, all.width, each - 4.0F};
    }
    [[nodiscard]] bool fits() const noexcept { return where.width >= graphLeastWidth && where.height >= graphLeastHeight; }
};

/// The row of a backend. Nothing for a word that names none, as "the fastest".
[[nodiscard]] constexpr std::optional<std::size_t> graphRowOf(BackendKind kind) noexcept {
    for (std::size_t row = 0; row < graphRows.size(); ++row) {
        if (graphRows[row].first == kind) {
            return row + 1;
        }
    }
    return std::nullopt;
}

/// What can be joined to the session from its graph, or is: the words of its place, and the control of
/// the window it stands for with the value it gives it.
struct GraphOffer {
    std::string words;
    std::string control;
    std::string value{};
    bool joined{false};
};

/// The value of the place of a file: whichever the folder offers first, found when the place is pressed.
constexpr std::string_view firstFile = "first";

/// The sources a session can be made of from its graph, the one in force among them: those the choices of an
/// experiment offer. A session on a file stays on it when no folder of files was given: there is then nothing
/// else to join. No folder is read here: a window draws this many times a second.
[[nodiscard]] std::vector<GraphOffer> graphSources(const Options& options) {
    const bool file = !makesItsFrames(options);
    std::vector<GraphOffer> sources;
    if (!file || !options.recordings.empty()) {
        sources.push_back({.words = "synthetic", .control = "experiment:source", .value = "synthetic", .joined = options.source == SourceKind::Synthetic});
        sources.push_back({.words = "simulated", .control = "experiment:source", .value = "simulated", .joined = options.source == SourceKind::Simulated});
    }
    if (file || !options.recordings.empty()) {
        sources.push_back({.words = "a file", .control = "experiment:recording", .value = std::string{firstFile}, .joined = file});
    }
    return sources;
}

/// The file the place of a file joins: the one the window was opened on, or the first of its folder.
/// Fails when there is none.
[[nodiscard]] Result<std::string> graphFileToJoin(const Options& options) {
    for (const ExperimentChoice& choice : experimentChoices(options)) {
        if (choice.id == "recording") {
            const auto first = std::ranges::find_if(choice.answers, [](const auto& answer) { return !answer.first.empty(); });
            if (first != choice.answers.end()) {
                return first->first;
            }
        }
    }
    return fail(ErrorCode::NotReady, std::format("the folder {} holds no file the workshop reads", options.recordings.string()));
}

/// A place of the view that is drawn, and can be pressed when it is not joined.
struct GraphPlace {
    Area box{};
    GraphOffer offer;
};

/// Every place of the view: the sources, and each brick of a learned model on each backend. None in a view too small to have any.
[[nodiscard]] std::vector<GraphPlace> graphPlaces(Area where, std::span<const GraphOffer> sources, const std::optional<BricksPlaced>& placed) {
    const GraphGrid grid{where};
    std::vector<GraphPlace> places;
    if (!grid.fits()) {
        return places;
    }
    for (std::size_t at = 0; at < sources.size(); ++at) {
        places.push_back({.box = grid.part(0, at, sources.size()), .offer = sources[at]});
    }
    for (std::size_t row = 0; placed && row < graphRows.size(); ++row) {
        for (std::size_t brick = 0; brick < graphBricks.size(); ++brick) {
            const BackendKind on = graphRows[row].first;
            places.push_back({.box = grid.box(row + 1, brick + 1),
                              .offer = {.words = std::string{graphBricks[brick]}, .control = std::format("model:{}", graphBricks[brick]), .value = std::string{nameOf(on)}, .joined = placed->on[brick] == on}});
        }
    }
    return places;
}

/// The place under a point of the scene. Nothing between the places.
[[nodiscard]] std::optional<GraphOffer> graphPlaceAt(std::span<const GraphPlace> places, float x, float y) {
    const auto under = std::ranges::find_if(places, [&](const GraphPlace& place) {
        return x >= place.box.x && x < place.box.x + place.box.width && y >= place.box.y && y < place.box.y + place.box.height;
    });
    return under != places.end() ? std::optional{under->offer} : std::nullopt;
}

/// What is moved for a prediction from one end of the graph to the other: from and to the program,
/// or a brick.
struct GraphMove {
    static constexpr std::size_t source = 0; ///< Bricks are 1 to 3.
    static constexpr std::size_t given = 4;
    std::size_t from{0};
    std::size_t to{0};
    std::string what;     ///< In words, with its numbers.
    bool crosses{false};  ///< From one backend to another, or between the program and a card.
};

/// What is moved by a model whose bricks are placed so, in the order it is computed.
[[nodiscard]] std::vector<GraphMove> graphMoves(const BricksPlaced& placed, const BricksShown& shown) {
    const auto& on = placed.on;
    const std::size_t frame = shown.patches() * shown.bricks.pixels;
    const std::size_t latents = shown.patches() * shown.bricks.latent;
    std::vector<GraphMove> moves;
    moves.push_back({GraphMove::source, 1, std::format("the two last frames to the encoder, {} numbers each", frame), computesOnACard(on[0])});
    moves.push_back({1, 2, std::format("their latents to the predictor, {} numbers each", latents), on[0] != on[1]});
    moves.push_back({2, 3, std::format("the latents predicted to the decoder, {} numbers", latents), on[1] != on[2]});
    if (on[2] != on[0]) {
        // Where both are on one backend the last frame is there already.
        moves.push_back({GraphMove::source, 3, std::format("the last frame once more, to the decoder, which adds the change to it, {} numbers", frame), computesOnACard(on[2])});
    }
    moves.push_back({3, GraphMove::given, std::format("the frame predicted to the program, {} numbers", frame), computesOnACard(on[2])});
    return moves;
}

/// The graph of a session in an area of a scene. `sources` are those that can be joined; `placed` says who computes each brick of a learned
/// model, and is nothing for another model; `refused` is why the last place that was pressed was not
/// joined, when it was not.
[[nodiscard]] DeviceDrawing drawGraph(Area where, const ConductedWith& with, std::string_view model, std::span<const GraphOffer> sources, const std::optional<BricksPlaced>& placed, const BrickTimes* times = nullptr,
                                      std::string_view refused = {}) {
    using Shape = compute::VulkanBackend::Shape;
    DeviceDrawing drawing;
    if (where.width <= 0.0F || where.height <= 0.0F) {
        return drawing;
    }
    const auto words = [&](std::string text, float left, float top, float right, float bottom) {
        drawing.captions.push_back({.text = std::move(text),
                                    .x = static_cast<double>((left - where.x) / where.width),
                                    .y = static_cast<double>((top - where.y) / where.height),
                                    .width = static_cast<double>((right - left) / where.width),
                                    .height = static_cast<double>((bottom - top) / where.height),
                                    .place = CaptionPlace::Inside});
    };
    drawing.shapes.push_back({.x0 = where.x, .y0 = where.y, .x1 = where.x + where.width, .y1 = where.y + where.height, .radius = 10.0F, .colour = DeviceColours::backdrop});

    // A place is drawn for a backend this view knows: the session says which computes, so each brick has one.
    const bool bricks = placed && with.bricks && std::ranges::all_of(placed->on, [](BackendKind kind) { return graphRowOf(kind).has_value(); });
    const std::vector<GraphMove> moves = bricks ? graphMoves(*placed, *with.bricks) : std::vector<GraphMove>{};
    if (!refused.empty()) {
        drawing.rows.emplace_back("Refused", std::format("the place that was pressed last was not joined: {}", refused));
    }
    std::string others;
    for (const GraphOffer& one : sources) {
        if (!one.joined) {
            others += (others.empty() ? "" : ", ") + one.words;
        }
    }
    drawing.rows.emplace_back("Source", std::format("{}{}", with.stream.name, others.empty() ? std::string{}
                                                                                             : std::format(". A press joins another in its place: {}. What was chosen for this source only is then left out, and the session starts again", others)));
    if (bricks) {
        drawing.rows.emplace_back("Placed", std::format("the encoder on {}, the predictor on {}, the decoder on {}", nameOf(placed->on[0]), nameOf(placed->on[1]), nameOf(placed->on[2])));
        for (const GraphMove& move : moves) {
            drawing.rows.emplace_back(move.crosses ? "Moved, and crosses" : "Moved", move.what);
        }
        drawing.rows.emplace_back("Computed by", with.bricks->computedBy);
        drawing.rows.emplace_back("To place a brick", "press a place of its column, or choose in the panel of the session: the session starts again from its first frame. An experiment saved then holds "
                                                      "where each brick is");
    } else {
        drawing.rows.emplace_back("Placed", "this model is a rule written in the code: the program follows it, and no backend computes it. A learned model has three bricks to place");
    }
    drawing.rows.emplace_back("What this is", "the session as what is joined, and where each part is computed. The numbers moved are sizes the weights and the stream state, not measures; the time of "
                                              "a brick, where one is shown, is a measure of its operations, on the clock of the card for a brick there: what is moved, and the wait for it, are not in it. The training of a "
                                              "model is not in this graph");
    const GraphGrid grid{where};
    if (!grid.fits()) {
        words("this view is too small for the graph of a session: enlarge it", where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F, where.y + where.height - 8.0F);
        return drawing;
    }

    const auto outlined = [&](Area box, std::uint32_t colour, float thickness) {
        drawing.shapes.push_back({.x0 = box.x, .y0 = box.y, .x1 = box.x + box.width, .y1 = box.y + box.height, .radius = 6.0F, .outline = thickness, .colour = colour});
    };
    // One or two lines of words, in the middle of their height where it has the room.
    const auto inMiddle = [&](std::string text, float left, float top, float to, float bottom) {
        const float half = text.contains('\n') ? 15.0F : 8.0F;
        words(std::move(text), left, std::max(top, 0.5F * (top + bottom) - half), to, bottom);
    };
    const auto node = [&](Area box, std::uint32_t colour, std::string text) {
        outlined(box, colour, 1.8F);
        inMiddle(std::move(text), box.x + 3.0F, box.y, box.x + box.width - 3.0F, box.y + box.height);
    };
    // The rows of the program, of the processor and of the card, each device around its own.
    const float right = where.x + where.width - 6.0F;
    const auto device = [&](std::size_t first, std::size_t last) {
        const float from = grid.top(first);
        outlined({where.x + 6.0F, from, right - where.x - 6.0F, grid.top(last) + grid.heightOf(last) - from}, GraphColours::device, 1.0F);
    };
    std::size_t onProcessor = 0;
    while (onProcessor < graphRows.size() && !computesOnACard(graphRows[onProcessor].first)) {
        ++onProcessor;
    }
    device(0, 0);
    device(1, onProcessor);
    device(onProcessor + 1, graphRows.size());
    inMiddle("the program\nits memory", where.x + 10.0F, grid.top(0), grid.left(0) - 4.0F, grid.top(0) + grid.heightOf(0));
    for (std::size_t row = 0; row < graphRows.size(); ++row) {
        inMiddle(std::string{graphRows[row].second}, where.x + 10.0F, grid.top(row + 1), grid.left(0) - 4.0F, grid.top(row + 1) + grid.rowHeight());
    }

    // The sources on top of each other, the one in force with the size of its frames where there is room for two lines.
    Area source = grid.box(0, 0);
    for (std::size_t at = 0; at < sources.size(); ++at) {
        const Area box = grid.part(0, at, sources.size());
        if (sources[at].joined) {
            source = box;
            node(box, GraphColours::source, box.height < 30.0F ? sources[at].words : std::format("{}\n{} x {}", sources[at].words, with.stream.geometry.width, with.stream.geometry.height));
        } else {
            outlined(box, GraphColours::place, 1.0F);
            inMiddle(sources[at].words, box.x + 3.0F, box.y, box.x + box.width - 3.0F, box.y + box.height);
        }
    }
    if (std::ranges::none_of(sources, &GraphOffer::joined)) {
        node(source, GraphColours::source, "the source");
    }
    node(grid.box(0, 4), GraphColours::given, with.robot.empty() ? std::string{"what it gives\nits error"} : std::string{"what it gives\nerror, arm"});
    const auto line = [&](float x0, float y0, float x1, float y1, std::uint32_t colour) {
        drawing.shapes.push_back({.kind = Shape::Kind::Line, .x0 = x0, .y0 = y0, .x1 = x1, .y1 = y1, .radius = 1.2F, .colour = colour});
    };
    // From the right of a box along, down or up in the space before the box it goes to, and into it.
    const auto joined = [&](Area from, Area to, float leaves, float enters, float aside, std::uint32_t colour) {
        const float y0 = from.y + leaves * from.height;
        const float y1 = to.y + enters * to.height;
        const float turn = to.x - 0.5F * GraphGrid::gap + aside;
        line(from.x + from.width, y0, turn, y0, colour);
        line(turn, y0, turn, y1, colour);
        line(turn, y1, to.x, y1, colour);
        line(to.x - 5.0F, y1 - 3.5F, to.x, y1, colour);
        line(to.x - 5.0F, y1 + 3.5F, to.x, y1, colour);
    };
    if (!bricks) {
        const Area first = grid.box(0, 1);
        const Area last = grid.box(0, 3);
        const Area rule{first.x, first.y, last.x + last.width - first.x, first.height};
        joined(source, rule, 0.5F, 0.5F, 0.0F, ModelColours::link);
        joined(rule, grid.box(0, 4), 0.5F, 0.5F, 0.0F, ModelColours::link);
        node(rule, ModelColours::predictor, std::format("{}\na rule: no backend computes it", model));
        return drawing;
    }

    constexpr std::array<std::uint32_t, 3> colours{ModelColours::encoder, ModelColours::predictor, ModelColours::decoder};
    std::array<Area, 5> ends{source, Area{}, Area{}, Area{}, grid.box(0, 4)};
    const bool timed = times != nullptr && times->runs > 0;
    for (std::size_t brick = 0; brick < graphBricks.size(); ++brick) {
        for (std::size_t row = 0; row < graphRows.size(); ++row) {
            const Area box = grid.box(row + 1, brick + 1);
            if (graphRows[row].first != placed->on[brick]) {
                outlined(box, GraphColours::place, 1.0F);
                continue;
            }
            ends[brick + 1] = box;
            node(box, colours[brick], timed ? std::format("{}\n{:.3f} ms", graphBricks[brick], times->seconds[brick] * 1e3) : std::string{graphBricks[brick]});
        }
    }
    for (const GraphMove& move : moves) {
        const std::uint32_t colour = move.crosses ? ModelColours::crossing : ModelColours::link;
        if (move.from != GraphMove::source || move.to != 3) {
            joined(ends[move.from], ends[move.to], move.from == GraphMove::source ? 0.6F : 0.5F, 0.5F, -3.0F, colour);
            continue;
        }
        // The last frame goes to the decoder too: over the top of the program, where nothing else is, then down beside what the predictor gives.
        const Area to = ends[3];
        const float along = grid.top(0) + 5.0F;
        const float leaves = source.y + 0.3F * source.height;
        const float up = source.x + source.width + 0.5F * GraphGrid::gap + 5.0F;
        const float down = to.x - 0.5F * GraphGrid::gap + 5.0F;
        const float enters = to.y + 0.2F * to.height;
        line(source.x + source.width, leaves, up, leaves, colour);
        line(up, leaves, up, along, colour);
        line(up, along, down, along, colour);
        line(down, along, down, enters, colour);
        line(down, enters, to.x, enters, colour);
        line(to.x - 5.0F, enters - 3.5F, to.x, enters, colour);
        line(to.x - 5.0F, enters + 3.5F, to.x, enters, colour);
    }
    const Area first = grid.box(0, 1);
    const Area last = grid.box(0, 2);
    words("press a place to join it, or to put a brick there\nred: it goes to another backend, or a card", first.x, first.y + 0.3F * first.height, last.x + last.width + 0.2F * GraphGrid::gap, first.y + first.height + 4.0F);
    return drawing;
}

} // namespace worldbolt::app
