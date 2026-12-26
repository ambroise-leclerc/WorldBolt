// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the experiment as a graph placed on the hardware, as a window shows it and as it is changed
//       there (ADR-017; roadmap, A6). A row for the program and one for each backend, in the order
//       processor then card; a column for each brick of the learned model, between where the frames
//       come from and what the session gives. A brick is where it is computed, a line is what is
//       moved, and a place that is pressed takes the brick of its column.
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

export namespace worldbolt::app {

/// The backends a brick can be put on, from the top of the view down, under the row of the program.
constexpr std::array<std::pair<BackendKind, std::string_view>, 5> graphRows{{{BackendKind::Reference, "processor\nreference"},
                                                                            {BackendKind::Avx2, "processor\nAVX2"},
                                                                            {BackendKind::Half, "processor\n16-bit floats"},
                                                                            {BackendKind::Vulkan, "card\nVulkan"},
                                                                            {BackendKind::VulkanHalf, "card, Vulkan\n16-bit floats"}}};
constexpr std::array<std::string_view, 3> graphBricks{"encoder", "predictor", "decoder"};
constexpr float graphLeastWidth = 560.0F;
constexpr float graphLeastHeight = 280.0F;

/// The colours of this view, as a word reads: opacity, red, green, blue. The ends are those of the view of an experiment.
struct GraphColours {
    static constexpr std::uint32_t source = 0xFF7EE787U;
    static constexpr std::uint32_t given = 0xFF58A6FFU;
    static constexpr std::uint32_t place = 0xFF2F3B48U;  ///< A place a brick can take: faint.
    static constexpr std::uint32_t device = 0xFF55626FU; ///< Around the rows of a device.
};

/// The rows and columns of the view in its area. Row 0 is the program, column 0 the source and
/// column 4 what the session gives.
struct GraphGrid {
    static constexpr float pad = 14.0F;
    static constexpr float told = 104.0F; ///< The words of the rows.
    static constexpr float gap = 30.0F;   ///< Between two columns, where the lines go.
    static constexpr float apart = 12.0F; ///< Between the program, the processor and the card.
    Area where{};

    [[nodiscard]] float rowHeight() const noexcept { return (where.height - 2.0F * pad - 2.0F * apart) / static_cast<float>(graphRows.size() + 1); }
    [[nodiscard]] float columnWidth() const noexcept { return (where.width - 2.0F * pad - told - 4.0F * gap) / 5.0F; }
    [[nodiscard]] float top(std::size_t row) const noexcept {
        const float between = row == 0 ? 0.0F : computesOnACard(graphRows[row - 1].first) ? 2.0F * apart : apart;
        return where.y + pad + between + static_cast<float>(row) * rowHeight();
    }
    [[nodiscard]] float left(std::size_t column) const noexcept { return where.x + pad + told + static_cast<float>(column) * (columnWidth() + gap); }
    [[nodiscard]] Area box(std::size_t row, std::size_t column) const noexcept { return {left(column), top(row) + 3.0F, columnWidth(), rowHeight() - 6.0F}; }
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

/// A brick, 0 to 2, and the backend it would be put on.
struct GraphPlace {
    std::size_t brick{0};
    BackendKind on{BackendKind::Reference};
};

/// The place of the view under a point of the scene. Nothing between the places, and in a view too small to have any.
[[nodiscard]] std::optional<GraphPlace> graphPlaceAt(Area where, float x, float y) {
    const GraphGrid grid{where};
    if (!grid.fits()) {
        return std::nullopt;
    }
    for (std::size_t row = 0; row < graphRows.size(); ++row) {
        for (std::size_t brick = 0; brick < graphBricks.size(); ++brick) {
            const Area box = grid.box(row + 1, brick + 1);
            if (x >= box.x && x < box.x + box.width && y >= box.y && y < box.y + box.height) {
                return GraphPlace{.brick = brick, .on = graphRows[row].first};
            }
        }
    }
    return std::nullopt;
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

/// The graph of a session in an area of a scene. `placed` says who computes each brick of a learned
/// model, and is nothing for another model; `refused` is why the last place that was pressed did not
/// take its brick, when it did not.
[[nodiscard]] DeviceDrawing drawGraph(Area where, const ConductedWith& with, std::string_view model, const std::optional<BricksPlaced>& placed, const BrickTimes* times = nullptr,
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
        drawing.rows.emplace_back("Refused", std::format("the place that was pressed last did not take its brick: {}", refused));
    }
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
    // Two lines of words, in the middle of their height where it has the room.
    const auto inMiddle = [&](std::string text, float left, float top, float to, float bottom) {
        words(std::move(text), left, std::max(top, 0.5F * (top + bottom) - 15.0F), to, bottom);
    };
    const auto node = [&](Area box, std::uint32_t colour, std::string text) {
        outlined(box, colour, 1.8F);
        inMiddle(std::move(text), box.x + 3.0F, box.y, box.x + box.width - 3.0F, box.y + box.height);
    };
    // The rows of the program, of the processor and of the card, each device around its own.
    const float right = where.x + where.width - 6.0F;
    const auto device = [&](std::size_t first, std::size_t last) {
        const float from = grid.top(first);
        outlined({where.x + 6.0F, from, right - where.x - 6.0F, grid.top(last) + grid.rowHeight() - from}, GraphColours::device, 1.0F);
    };
    std::size_t onProcessor = 0;
    while (onProcessor < graphRows.size() && !computesOnACard(graphRows[onProcessor].first)) {
        ++onProcessor;
    }
    device(0, 0);
    device(1, onProcessor);
    device(onProcessor + 1, graphRows.size());
    inMiddle("the program\nits memory", where.x + 10.0F, grid.top(0), grid.left(0) - 4.0F, grid.top(0) + grid.rowHeight());
    for (std::size_t row = 0; row < graphRows.size(); ++row) {
        inMiddle(std::string{graphRows[row].second}, where.x + 10.0F, grid.top(row + 1), grid.left(0) - 4.0F, grid.top(row + 1) + grid.rowHeight());
    }

    node(grid.box(0, 0), GraphColours::source, std::format("the source\n{} x {}", with.stream.geometry.width, with.stream.geometry.height));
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
        joined(grid.box(0, 0), rule, 0.5F, 0.5F, 0.0F, ModelColours::link);
        joined(rule, grid.box(0, 4), 0.5F, 0.5F, 0.0F, ModelColours::link);
        node(rule, ModelColours::predictor, std::format("{}\na rule: no backend computes it", model));
        return drawing;
    }

    constexpr std::array<std::uint32_t, 3> colours{ModelColours::encoder, ModelColours::predictor, ModelColours::decoder};
    std::array<Area, 5> ends{grid.box(0, 0), Area{}, Area{}, Area{}, grid.box(0, 4)};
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
        // The last frame goes to the decoder over the first row, whose middle is free, and beside what the predictor gives.
        const bool again = move.from == GraphMove::source && move.to == 3;
        joined(ends[move.from], ends[move.to], move.from == GraphMove::source ? (again ? 0.2F : 0.6F) : 0.5F, again ? 0.2F : 0.5F, again ? 5.0F : -3.0F,
               move.crosses ? ModelColours::crossing : ModelColours::link);
    }
    const Area first = grid.box(0, 1);
    const Area last = grid.box(0, 2);
    words("press a place: its brick goes there\nred: it goes to another backend, or a card", first.x, first.y + 0.24F * first.height, last.x + last.width + 0.2F * GraphGrid::gap, first.y + first.height + 4.0F);
    return drawing;
}

} // namespace worldbolt::app
