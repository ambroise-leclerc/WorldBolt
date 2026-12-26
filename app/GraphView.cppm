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
constexpr float graphLeastWidth = 760.0F;
constexpr float graphLeastHeight = 400.0F;
/// The row of the storage, under those of the backends, and how many weights files it shows at most.
constexpr std::size_t graphStorageRow = graphRows.size() + 1;
constexpr std::size_t graphWeightsShown = 8;

/// The colours of this view, as a word reads: opacity, red, green, blue. The ends are those of the view of an experiment.
struct GraphColours {
    static constexpr std::uint32_t source = 0xFF7EE787U;
    static constexpr std::uint32_t given = 0xFF58A6FFU;
    static constexpr std::uint32_t predicts = 0xFF58A6FFU; ///< A predictor that learns nothing, and the one it is compared with: as their lines in the chart of the errors.
    static constexpr std::uint32_t compared = 0xFFF2CC60U;
    static constexpr std::uint32_t trainer = 0xFFFFA198U; ///< A training that runs, what it reads and what it wrote.
    static constexpr std::uint32_t storage = 0xFFD2A8FFU; ///< What is read of a file.
    static constexpr std::uint32_t place = 0xFF2F3B48U;  ///< A place a brick can take: faint.
    static constexpr std::uint32_t device = 0xFF55626FU; ///< Around the rows of a device.
};

/// The rows and columns of the view in its area. Row 0 is the program, as high as three others, column 0
/// the source and column 4 what the session gives.
struct GraphGrid {
    static constexpr float pad = 14.0F;
    static constexpr float told = 104.0F; ///< The words of the rows.
    static constexpr float gap = 30.0F;   ///< Between two columns, where the lines go.
    static constexpr float apart = 12.0F; ///< Between the program, the processor and the card.
    static constexpr std::size_t programRows = 3;
    Area where{};

    [[nodiscard]] float rowHeight() const noexcept { return (where.height - 2.0F * pad - 3.0F * apart) / static_cast<float>(graphRows.size() + programRows + 1); }
    [[nodiscard]] float heightOf(std::size_t row) const noexcept { return row == 0 ? static_cast<float>(programRows) * rowHeight() : rowHeight(); }
    [[nodiscard]] float columnWidth() const noexcept { return (where.width - 2.0F * pad - told - 4.0F * gap) / 5.0F; }
    [[nodiscard]] float top(std::size_t row) const noexcept {
        const float between = row == 0 ? 0.0F : row == graphStorageRow ? 3.0F * apart : computesOnACard(graphRows[row - 1].first) ? 2.0F * apart : apart;
        return where.y + pad + between + static_cast<float>(row == 0 ? 0 : row - 1 + programRows) * rowHeight();
    }
    [[nodiscard]] float left(std::size_t column) const noexcept { return where.x + pad + told + static_cast<float>(column) * (columnWidth() + gap); }
    [[nodiscard]] Area box(std::size_t row, std::size_t column) const noexcept { return {left(column), top(row) + 3.0F, columnWidth(), heightOf(row) - 6.0F}; }
    /// The two rows of the predictors that learn nothing, over the bricks: the one that predicts, and under it the one it is compared with.
    static constexpr float lanes = 17.0F; ///< Above them, where the frames go over.
    static constexpr float feed = 9.0F;     ///< Between them, where they are fed.
    static constexpr float foot = 22.0F; ///< Under them: a line of words, and what comes back.
    static constexpr std::size_t rules = 5; ///< Side by side over the three columns of the bricks.
    static constexpr float beside = 20.0F; ///< Between two of them.
    [[nodiscard]] Area rule(std::size_t which, bool compared) const noexcept {
        Area all = box(0, 1);
        const float width = (3.0F * columnWidth() + 2.0F * gap - static_cast<float>(rules - 1) * beside) / static_cast<float>(rules);
        all.x += static_cast<float>(which) * (width + beside);
        all.width = width;
        const float each = 0.5F * (all.height - lanes - feed - foot);
        return {all.x, all.y + lanes + (compared ? each + feed : 0.0F), all.width, each};
    }
    /// All the places of the bricks together.
    [[nodiscard]] Area bricks() const noexcept {
        const Area first = box(1, 1);
        const Area last = box(graphRows.size(), 3);
        return {first.x, first.y, last.x + last.width - first.x, last.y + last.height - first.y};
    }
    /// One of `of` weights files side by side in the storage, under the bricks and what is given.
    [[nodiscard]] Area file(std::size_t at, std::size_t of) const noexcept {
        const Area first = box(graphStorageRow, 1);
        const float each = (left(4) + columnWidth() - first.x + 6.0F) / static_cast<float>(std::max<std::size_t>(of, 1));
        return {first.x + static_cast<float>(at) * each, first.y, each - 6.0F, first.height};
    }
    /// The two steps, back and forward, under the words of the program.
    [[nodiscard]] Area step(bool forward) const noexcept {
        const Area all = box(0, 0);
        const float each = 0.5F * (told - 14.0F);
        return {where.x + pad + (forward ? each + 4.0F : 0.0F), all.y + all.height - 22.0F, each, 20.0F};
    }
    /// The trainer: with the processor, which computes it whatever computes the session, under what is given.
    [[nodiscard]] Area trainer() const noexcept {
        const Area first = box(1, 4);
        const Area last = box(3, 4);
        return {first.x, first.y, first.width, last.y + last.height - first.y};
    }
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
    bool leaves{false}; ///< Joined, a press takes it away.
};

/// A training the window can start and follow, as the graph shows it.
struct GraphTrainer {
    std::string said{};            ///< Where it stands, in a few words.
    bool runs{false};
    bool stopping{false};          ///< It was asked to stop, and ends what it is doing.
    std::size_t recordings{0};     ///< What it learns from. 0: it has not read them yet.
    std::filesystem::path output{}; ///< The weights file it writes.
    bool written{false};
};

/// What the graph of a session offers: what is joined, and what can be in its place or beside it.
struct GraphOffers {
    std::vector<GraphOffer> sources;
    std::vector<GraphOffer> rules;    ///< The predictors that need no weights: the one that predicts is joined, when one does.
    std::vector<GraphOffer> compared; ///< The same, under it: the one run on the same frames to compare with is joined.
    std::optional<GraphOffer> learned{}; ///< The learned model, when there are weights for one.
    std::vector<GraphOffer> outputs;
    std::vector<GraphOffer> weights{}; ///< The weights files of the folder of those of the session, `graphWeightsShown` at most.
    std::size_t weightsLeftOut{0};     ///< And how many more the folder holds, which the panel offers.
    std::string file{};                ///< The name of what the source reads, when it reads something.
    std::optional<BricksPlaced> bricks{}; ///< Who computes each brick of a learned model. Nothing for another model.
    GuideKind guide{GuideKind::None};     ///< What guides the simulated arm, when it is joined.
    std::optional<GraphTrainer> trainer{}; ///< When the window was given a training.
    std::size_t toUndo{0};                 ///< The changes made from the window that can be undone.
    std::size_t toRedo{0};
    std::string undoes{}; ///< What undoing the last one changes.
    std::string redoes{};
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

/// What a session gives, as places: the error of the model always; the simulated arm over the simulated
/// source, the only one it can move the probe of; the recorder when the session has one. `canRecord`
/// is whether the window starts and ends a recording.
[[nodiscard]] std::vector<GraphOffer> graphOutputs(const Options& options, const std::optional<RecorderShown>& recorder, bool canRecord) {
    std::vector<GraphOffer> outputs{{.words = "its error", .control = {}, .joined = true}};
    if (options.source == SourceKind::Simulated) {
        outputs.push_back({.words = "the arm", .control = "experiment:arm", .joined = options.robot, .leaves = true});
    }
    if (recorder) {
        outputs.push_back({.words = "the recorder", .control = canRecord ? "record" : "", .joined = recorder->is == RecorderIs::Writing, .leaves = true});
    }
    return outputs;
}

/// The predictors that learn nothing, in the order of their places, by the words of their places.
constexpr std::array<std::pair<ModelKind, std::string_view>, GraphGrid::rules> graphRules{{{ModelKind::Persistence, "persistence"}, {ModelKind::Linear, "linear"}, {ModelKind::Filter, "filter"}, {ModelKind::Recent, "recent"}, {ModelKind::Shift, "shifted"}}};

/// The weights files a session can be given from its graph, those of the folder of its own: `files` as `weightsBeside` tells them. Each has
/// for words what tells its name from the others. When there are too many, those around the one in force are kept.
[[nodiscard]] std::vector<GraphOffer> graphWeights(const Options& options, const FilesOffered& files) {
    std::vector<std::string> names = files.names;
    const std::string inForce = options.weights.filename().string();
    if (names.size() > graphWeightsShown) {
        const auto at = static_cast<std::size_t>(std::ranges::find(names, inForce) - names.begin());
        const std::size_t first = std::min(at - std::min(at, graphWeightsShown / 2), names.size() - graphWeightsShown);
        names = std::vector(names.begin() + static_cast<std::ptrdiff_t>(first), names.begin() + static_cast<std::ptrdiff_t>(first + graphWeightsShown));
    }
    std::size_t same = 0;
    if (names.size() > 1) {
        // What all the names start with, up to a mark that ends a word of it.
        const std::string& one = names.front();
        while (same < one.size() && std::ranges::all_of(names, [&](const std::string& name) { return same < name.size() && name[same] == one[same]; })) {
            ++same;
        }
        while (same > 0 && !std::string_view{"-_ ."}.contains(one[same - 1])) {
            --same;
        }
    }
    std::vector<GraphOffer> weights;
    for (const std::string& name : names) {
        const std::string stem = std::filesystem::path{name}.stem().string();
        weights.push_back({.words = stem.size() > same ? stem.substr(same) : stem, .control = "experiment:weights", .value = name, .joined = options.model == ModelKind::Learned && name == inForce});
    }
    return weights;
}

/// What the graph offers of a session made of `options`. `models` are those the session offers, and `comparable` those it can be
/// compared with; what is in force is a place in any case.
[[nodiscard]] GraphOffers graphOffers(const Options& options, std::optional<BricksPlaced> bricks, const std::optional<RecorderShown>& recorder = {}, bool canRecord = false,
                                      std::span<const ModelKind> models = {}, std::span<const ModelKind> comparable = {}, const FilesOffered& weights = {}, std::optional<GraphTrainer> trainer = {}) {
    GraphOffers offers{.sources = graphSources(options), .rules = {}, .compared = {}, .outputs = graphOutputs(options, recorder, canRecord), .bricks = std::move(bricks), .guide = options.robot ? options.guide : GuideKind::None};
    offers.weights = graphWeights(options, weights);
    offers.weightsLeftOut = weights.found - std::min(weights.found, offers.weights.size());
    if (trainer && trainer->written) {
        // What it wrote is a weights file as the others: it has a place of its own when it is not among those of the folder.
        const std::filesystem::path folder = options.weights.parent_path();
        const bool shown = trainer->output.parent_path() == folder && std::ranges::contains(offers.weights, trainer->output.filename().string(), &GraphOffer::value);
        if (!shown) {
            offers.weights.push_back({.words = trainer->output.stem().string(), .control = "training:use", .joined = options.model == ModelKind::Learned && options.weights == trainer->output});
        }
    }
    offers.trainer = std::move(trainer);
    if (!makesItsFrames(options)) {
        offers.file = withoutMark(options.input).filename().string();
    }
    for (const auto& [kind, words] : graphRules) {
        if (options.model == kind || std::ranges::contains(models, kind)) {
            offers.rules.push_back({.words = std::string{words}, .control = "model", .value = std::string{toString(kind)}, .joined = options.model == kind});
        }
        if (options.compare == kind || std::ranges::contains(comparable, kind)) {
            offers.compared.push_back({.words = std::format("vs {}", words), .control = "compare", .value = std::string{toString(kind)}, .joined = options.compare == kind, .leaves = true});
        }
    }
    if (options.model == ModelKind::Learned || std::ranges::contains(models, ModelKind::Learned)) {
        offers.learned = GraphOffer{.words = "the learned model", .control = "model", .value = std::string{toString(ModelKind::Learned)}, .joined = options.model == ModelKind::Learned};
    }
    return offers;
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

/// A place of the view that is drawn. A press joins it, or takes away one that leaves.
struct GraphPlace {
    Area box{};
    GraphOffer offer;

    [[nodiscard]] bool answers() const noexcept { return !offer.control.empty() && (!offer.joined || offer.leaves); }
};

/// The column of a predictor that learns nothing, from the value its place gives.
[[nodiscard]] std::size_t graphRuleColumn(const GraphOffer& offer) {
    const auto found = std::ranges::find_if(graphRules, [&](const auto& rule) { return toString(rule.first) == offer.value; });
    return static_cast<std::size_t>(found - graphRules.begin());
}

/// Every place of the view: the sources, the predictors, each brick of a learned model on each backend, the weights files, and what the session gives. None in a view too small to have any.
[[nodiscard]] std::vector<GraphPlace> graphPlaces(Area where, const GraphOffers& offers) {
    const std::optional<BricksPlaced>& placed = offers.bricks;
    const GraphGrid grid{where};
    std::vector<GraphPlace> places;
    if (!grid.fits()) {
        return places;
    }
    for (const auto& [column, offered] : {std::pair{0U, &offers.sources}, std::pair{4U, &offers.outputs}}) {
        for (std::size_t at = 0; at < offered->size(); ++at) {
            places.push_back({.box = grid.part(column, at, offered->size()), .offer = (*offered)[at]});
        }
    }
    for (const bool compared : {false, true}) {
        for (const GraphOffer& offer : compared ? offers.compared : offers.rules) {
            places.push_back({.box = grid.rule(graphRuleColumn(offer), compared), .offer = offer});
        }
    }
    if (offers.learned && !offers.learned->joined) {
        places.push_back({.box = grid.bricks(), .offer = *offers.learned}); // its bricks have no place until it is joined
    }
    if (offers.toUndo != 0) {
        places.push_back({.box = grid.step(false), .offer = {.words = "undo", .control = "undo"}});
    }
    if (offers.toRedo != 0) {
        places.push_back({.box = grid.step(true), .offer = {.words = "redo", .control = "redo"}});
    }
    if (offers.trainer) {
        places.push_back({.box = grid.trainer(), .offer = {.words = "the trainer", .control = offers.trainer->stopping ? "" : "training", .joined = offers.trainer->runs, .leaves = true}});
    }
    for (std::size_t at = 0; at < offers.weights.size(); ++at) {
        places.push_back({.box = grid.file(at, offers.weights.size()), .offer = offers.weights[at]});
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
[[nodiscard]] std::optional<GraphPlace> graphPlaceAt(std::span<const GraphPlace> places, float x, float y) {
    const auto under = std::ranges::find_if(places, [&](const GraphPlace& place) {
        return x >= place.box.x && x < place.box.x + place.box.width && y >= place.box.y && y < place.box.y + place.box.height;
    });
    return under != places.end() ? std::optional{*under} : std::nullopt;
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
    const std::size_t seen = shown.patches() * shown.bricks.seen;
    const std::size_t latents = shown.patches() * shown.bricks.latent;
    std::vector<GraphMove> moves;
    moves.push_back({GraphMove::source, 1, std::format("the two last frames to the encoder, {} numbers each", seen), computesOnACard(on[0])});
    moves.push_back({1, 2, std::format("their latents to the predictor, {} numbers each", latents), on[0] != on[1]});
    moves.push_back({2, 3, std::format("the latents predicted to the decoder, {} numbers", latents), on[1] != on[2]});
    if (on[2] != on[0] || shown.bricks.margin != 0 || shown.bricks.fromFilter) {
        // Where both are on one backend the last frame is there already, unless the encoder was given more than its patches.
        moves.push_back({GraphMove::source, 3, std::format("{}, to the decoder, which adds the change to it, {} numbers", shown.bricks.fromFilter ? "what the filter predicts" : "the last frame once more", frame), computesOnACard(on[2])});
    }
    moves.push_back({3, GraphMove::given, std::format("the frame predicted to the program, {} numbers", frame), computesOnACard(on[2])});
    return moves;
}

/// The graph of a session in an area of a scene. `offers` is what is joined and what can be; `refused` is why the last place that was pressed was not
/// joined, when it was not.
[[nodiscard]] DeviceDrawing drawGraph(Area where, const ConductedWith& with, std::string_view model, const GraphOffers& offers, const BrickTimes* times = nullptr,
                                      std::string_view refused = {}) {
    using Shape = compute::VulkanBackend::Shape;
    const std::vector<GraphOffer>& sources = offers.sources;
    const std::optional<BricksPlaced>& placed = offers.bricks;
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
    const auto compared = std::ranges::find(offers.compared, true, &GraphOffer::joined);
    drawing.rows.emplace_back("Model", std::format("{}. A press joins another in its place, and the session starts again{}", model,
                                                   offers.learned ? "" : ". No weights were given: there is no learned model to join"));
    if (!offers.compared.empty()) {
        drawing.rows.emplace_back("Compared with", compared == offers.compared.end() ? "nothing: a press runs a predictor that learns nothing on the same frames, beside the model"
                                                                                     : std::format("{}, run on the same frames beside the model: it changes nothing the session measures, and is no part of an experiment. A press takes it away",
                                                                                                   graphRules[graphRuleColumn(*compared)].second));
    }
    if (!offers.weights.empty()) {
        const auto read = std::ranges::find(offers.weights, true, &GraphOffer::joined);
        drawing.rows.emplace_back("Weights", std::format("{}. A press on a file gives its weights to the learned model, and the session starts again{}",
                                                         read != offers.weights.end() ? std::format("read from {} when the session was made, and kept where each brick is computed", read->value) : std::string{"none is read: the model is a rule"},
                                                         offers.weightsLeftOut != 0 ? std::format(". {} more are in the folder: the panel offers them", offers.weightsLeftOut) : std::string{}));
    }
    if (offers.toUndo != 0) {
        drawing.rows.emplace_back("Undo", std::format("{} change{} can be undone. The last: {}", offers.toUndo, offers.toUndo > 1 ? "s" : "", offers.undoes));
    }
    if (offers.toRedo != 0) {
        drawing.rows.emplace_back("Redo", std::format("{} change{} undone can be made again. The next: {}", offers.toRedo, offers.toRedo > 1 ? "s" : "", offers.redoes));
    }
    if (offers.trainer) {
        const GraphTrainer& trainer = *offers.trainer;
        drawing.rows.emplace_back("The trainer", std::format("{}{}. It is computed by the processor beside the session, reads recordings from the storage and writes weights to {}. {}", trainer.said,
                                                             trainer.recordings != 0 ? std::format(", from {} recording{}", trainer.recordings, trainer.recordings > 1 ? "s" : "") : std::string{}, trainer.output.filename().string(),
                                                             trainer.stopping ? "It was asked to stop, and does so after what it is doing"
                                                             : trainer.runs   ? "A press asks it to stop: nothing is then written"
                                                                              : "A press starts it"));
    }
    if (!offers.file.empty()) {
        drawing.rows.emplace_back("Read", std::format("{}, from which the source takes its frames", offers.file));
    }
    const auto output = [&](std::string_view name) { return std::ranges::find(offers.outputs, name, &GraphOffer::words); };
    drawing.rows.emplace_back("Gives", "the error of each frame predicted, scored against the frame observed before the model is shown it");
    if (const auto arm = output("the arm"); arm != offers.outputs.end()) {
        drawing.rows.emplace_back("The arm", !arm->joined ? "not joined: a press lets the simulated arm hold the probe of the simulated source, over the scene of ADR-007, and starts the session again. Nothing real is moved"
                                             : offers.guide == GuideKind::None
                                                 ? "holds the probe of the source, and nothing guides it. A press takes it away. Nothing real is moved"
                                                 : std::format("guided by the frame {}, it moves the probe of the source: what is seen next depends on what was predicted or seen. A press takes it away. Nothing real is moved",
                                                               offers.guide == GuideKind::Observed ? "observed" : "predicted"));
    }
    if (const auto recorder = output("the recorder"); recorder != offers.outputs.end()) {
        drawing.rows.emplace_back("The recorder", recorder->control.empty() ? "the frames of the whole session, written as they are observed: it was asked on the command line, and is not taken away here"
                                                  : recorder->joined        ? "writes the frames observed. A press ends the recording; until then nothing else can be joined"
                                                                            : "not joined: a press records from the next frame on, and starts nothing again. It is no part of an experiment");
    }
    drawing.rows.emplace_back("What this is", "the session as what is joined, and where each part is computed. The numbers moved are sizes the weights and the stream state, not measures; the time of "
                                              "a brick, where one is shown, is a measure of its operations, on the clock of the card for a brick there: what is moved, and the wait for it, are not in it. A red line goes to another backend or to a card. A "
                                              "training runs beside the session, and is no part of it");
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
    device(graphStorageRow, graphStorageRow);
    inMiddle("storage\nfiles", where.x + 10.0F, grid.top(graphStorageRow), grid.left(0) - 4.0F, grid.top(graphStorageRow) + grid.rowHeight());
    inMiddle("the program\nits memory", where.x + 10.0F, grid.top(0), grid.left(0) - 4.0F, grid.top(0) + grid.heightOf(0));
    for (const bool forward : {false, true}) {
        if ((forward ? offers.toRedo : offers.toUndo) != 0) {
            const Area box = grid.step(forward);
            outlined(box, GraphColours::place, 1.0F);
            inMiddle(forward ? "redo" : "undo", box.x, box.y, box.x + box.width, box.y + box.height);
        }
    }
    for (std::size_t row = 0; row < graphRows.size(); ++row) {
        inMiddle(std::string{graphRows[row].second}, where.x + 10.0F, grid.top(row + 1), grid.left(0) - 4.0F, grid.top(row + 1) + grid.rowHeight());
    }

    // Places on top of each other in a column of the program; what is joined has its colour, and gives where its box is.
    const auto stacked = [&](std::size_t column, std::span<const GraphOffer> offered, std::uint32_t colour) {
        std::vector<Area> boxes;
        for (std::size_t at = 0; at < offered.size(); ++at) {
            const Area box = grid.part(column, at, offered.size());
            boxes.push_back(box);
            outlined(box, offered[at].joined ? colour : GraphColours::place, offered[at].joined ? 1.8F : 1.0F);
            const bool two = column == 0 && offered[at].joined && box.height >= 30.0F; // the source in force says the size of its frames where there is room for it
            inMiddle(two ? std::format("{}\n{} x {}", offered[at].words, with.stream.geometry.width, with.stream.geometry.height) : offered[at].words, box.x + 3.0F, box.y, box.x + box.width - 3.0F, box.y + box.height);
        }
        return boxes;
    };
    const std::vector<Area> ofSources = stacked(0, sources, GraphColours::source);
    const std::vector<Area> ofOutputs = stacked(4, offers.outputs, GraphColours::given);
    const auto inForce = std::ranges::find(sources, true, &GraphOffer::joined);
    if (inForce == sources.end() || ofOutputs.empty()) {
        return drawing; // no session is without a source, nor gives nothing
    }
    const Area source = ofSources[static_cast<std::size_t>(inForce - sources.begin())];
    const auto line = [&](float x0, float y0, float x1, float y1, std::uint32_t colour) {
        drawing.shapes.push_back({.kind = Shape::Kind::Line, .x0 = x0, .y0 = y0, .x1 = x1, .y1 = y1, .radius = 1.2F, .colour = colour});
    };
    const auto arrow = [&](float x, float y, float back, std::uint32_t colour) {
        line(x - back, y - 3.5F, x, y, colour);
        line(x - back, y + 3.5F, x, y, colour);
    };
    // The frame observed goes over the program to what is given: it is what a prediction is scored against, what is
    // recorded, and what the arm may be guided by.
    const float before = grid.left(4) - 0.5F * GraphGrid::gap;
    const float besideSource = source.x + source.width + 0.5F * GraphGrid::gap;
    const float bottomOfAll = grid.top(0) + grid.heightOf(0);
    const float over = grid.top(0) + 12.0F;
    line(source.x + source.width, source.y + 0.45F * source.height, besideSource + 1.0F, source.y + 0.45F * source.height, GraphColours::source);
    line(besideSource + 1.0F, source.y + 0.45F * source.height, besideSource + 1.0F, over, GraphColours::source);
    line(besideSource + 1.0F, over, before + 5.0F, over, GraphColours::source);
    const auto arm = output("the arm");
    const auto recorder = output("the recorder");
    const auto boxOf = [&](auto one) { return ofOutputs[static_cast<std::size_t>(one - offers.outputs.begin())]; };
    const bool holds = arm != offers.outputs.end() && arm->joined;
    const auto observedTo = [&](Area box) {
        const float y = box.y + 0.3F * box.height;
        line(before + 5.0F, over, before + 5.0F, y, GraphColours::source);
        line(before + 5.0F, y, box.x, y, GraphColours::source);
        arrow(box.x, y, 5.0F, GraphColours::source);
    };
    observedTo(ofOutputs[0]);
    if (recorder != offers.outputs.end() && recorder->joined) {
        observedTo(boxOf(recorder));
    }
    if (holds && offers.guide == GuideKind::Observed) {
        observedTo(boxOf(arm));
    }
    if (holds) {
        // The arm moves the probe: back under everything to the source, which it closes the loop with.
        const Area box = boxOf(arm);
        const float under = bottomOfAll - 5.0F;
        const float back = source.y + 0.85F * source.height;
        line(box.x, box.y + 0.85F * box.height, before - 9.0F, box.y + 0.85F * box.height, GraphColours::given);
        line(before - 9.0F, box.y + 0.85F * box.height, before - 9.0F, under, GraphColours::given);
        line(before - 9.0F, under, besideSource - 9.0F, under, GraphColours::given);
        line(besideSource - 9.0F, under, besideSource - 9.0F, back, GraphColours::given);
        line(besideSource - 9.0F, back, source.x + source.width, back, GraphColours::given);
        arrow(source.x + source.width, back, -5.0F, GraphColours::given);
    }
    if (offers.trainer) {
        // Up to it from the storage, the recordings it learns from; down from it, the weights, once they are written.
        const GraphTrainer& trainer = *offers.trainer;
        const Area box = grid.trainer();
        outlined(box, trainer.runs ? GraphColours::trainer : GraphColours::place, trainer.runs ? 1.8F : 1.0F);
        inMiddle(std::format("the trainer\n{}{}", trainer.said, trainer.recordings != 0 ? std::format("\n{} recording{}", trainer.recordings, trainer.recordings > 1 ? "s" : "") : std::string{}), box.x + 3.0F, box.y, box.x + box.width - 3.0F, box.y + box.height);
        const float low = grid.top(graphStorageRow);
        const float high = box.y + box.height;
        if (trainer.runs) {
            const float x = box.x + 0.3F * box.width;
            // In its own colour: it crosses the line of the weights the session reads, which it does not learn from.
            line(x, low, x, high, GraphColours::trainer);
            line(x - 3.5F, high + 5.0F, x, high, GraphColours::trainer);
            line(x + 3.5F, high + 5.0F, x, high, GraphColours::trainer);
        }
        if (trainer.written) {
            const float x = box.x + 0.7F * box.width;
            line(x, high, x, low, GraphColours::trainer);
            line(x - 3.5F, low - 5.0F, x, low, GraphColours::trainer);
            line(x + 3.5F, low - 5.0F, x, low, GraphColours::trainer);
        }
    }
    // What is read of files: the one of the source, straight up to it, and the weights.
    if (!offers.file.empty()) {
        const Area box = grid.box(graphStorageRow, 0);
        outlined(box, GraphColours::storage, 1.8F);
        inMiddle(offers.file, box.x + 3.0F, box.y, box.x + box.width - 3.0F, box.y + box.height);
        const float middle = box.x + 0.5F * box.width;
        const float to = source.y + source.height;
        line(middle, box.y, middle, to, GraphColours::storage);
        line(middle - 3.5F, to + 5.0F, middle, to, GraphColours::storage);
        line(middle + 3.5F, to + 5.0F, middle, to, GraphColours::storage);
    }
    for (std::size_t at = 0; at < offers.weights.size(); ++at) {
        const Area box = grid.file(at, offers.weights.size());
        outlined(box, offers.weights[at].joined ? GraphColours::storage : GraphColours::place, offers.weights[at].joined ? 1.8F : 1.0F);
        inMiddle(offers.weights[at].words, box.x + 2.0F, box.y, box.x + box.width - 2.0F, box.y + box.height);
    }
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
    // The frame predicted goes to the arm too, when it is what guides it.
    const auto predictedToTheArm = [&](Area predicted, float aside, std::uint32_t colour) {
        if (holds && offers.guide == GuideKind::Predicted) {
            joined(predicted, boxOf(arm), 0.5F, 0.55F, aside, colour);
        }
    };
    // The predictors that learn nothing: a row for the one that predicts, and one for the one it is compared with. They are
    // fed between the two rows; what the first gives goes over everything, and what the second gives under it.
    const auto path = [&](std::initializer_list<std::pair<float, float>> points, std::uint32_t colour) {
        for (auto to = points.begin() + 1; to < points.end(); ++to) {
            line((to - 1)->first, (to - 1)->second, to->first, to->second, colour);
        }
        arrow(points.end()[-1].first, points.end()[-1].second, 5.0F, colour);
    };
    for (const bool beside : {false, true}) {
        for (const GraphOffer& offer : beside ? offers.compared : offers.rules) {
            const Area box = grid.rule(graphRuleColumn(offer), beside);
            const std::uint32_t colour = beside ? GraphColours::compared : GraphColours::predicts;
            outlined(box, offer.joined ? colour : GraphColours::place, offer.joined ? 1.8F : 1.0F);
            inMiddle(offer.words, box.x + 3.0F, box.y, box.x + box.width - 3.0F, box.y + box.height);
            if (!offer.joined) {
                continue;
            }
            const float feed = grid.rule(0, true).y - 0.5F * GraphGrid::feed;
            const float middle = box.y + 0.5F * box.height;
            const float leaves = source.y + 0.6F * source.height;
            const float in = box.x - 0.5F * GraphGrid::gap - 3.0F;
            const float outside = box.x + box.width + 0.5F * GraphGrid::gap;
            path({{source.x + source.width, leaves}, {besideSource - 3.0F, leaves}, {besideSource - 3.0F, feed}, {in, feed}, {in, middle}, {box.x, middle}}, ModelColours::link);
            const auto gives = [&](Area to, float enters) {
                const float at = to.y + enters * to.height;
                if (beside) {
                    const float under = bottomOfAll - 11.0F;
                    path({{box.x + box.width, middle}, {outside + 6.0F, middle}, {outside + 6.0F, under}, {before - 12.0F, under}, {before - 12.0F, at}, {to.x, at}}, colour);
                } else {
                    const float along = grid.top(0) + 5.0F;
                    path({{box.x + box.width, middle}, {outside, middle}, {outside, along}, {before - 3.0F, along}, {before - 3.0F, at}, {to.x, at}}, ModelColours::link);
                }
            };
            gives(ofOutputs[0], beside ? 0.88F : 0.7F);
            if (!beside && holds && offers.guide == GuideKind::Predicted) {
                gives(boxOf(arm), 0.55F);
            }
        }
    }
    const Area lastRule = grid.rule(GraphGrid::rules - 1, true);
    words("press a place to join it", grid.left(1), lastRule.y + lastRule.height + 1.0F, lastRule.x + lastRule.width, bottomOfAll);
    if (!bricks) {
        const Area all = grid.bricks();
        outlined(all, GraphColours::place, 1.0F);
        inMiddle(offers.learned ? "the learned model\npress here to join it: its bricks go where they last were" : "no weights were given:\nthere is no learned model to join", all.x + 3.0F, all.y, all.x + all.width - 3.0F, all.y + all.height);
        return drawing;
    }

    constexpr std::array<std::uint32_t, 3> colours{ModelColours::encoder, ModelColours::predictor, ModelColours::decoder};
    std::array<Area, 5> ends{source, Area{}, Area{}, Area{}, ofOutputs[0]};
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
    if (const auto read = std::ranges::find(offers.weights, true, &GraphOffer::joined); read != offers.weights.end()) {
        // The weights go to each brick, once, when the session is made: along over the files, then up beside each column.
        const Area box = grid.file(static_cast<std::size_t>(read - offers.weights.begin()), offers.weights.size());
        const float along = grid.top(graphStorageRow) - 0.5F * GraphGrid::apart;
        const float middle = box.x + 0.5F * box.width;
        const auto beside = [&](std::size_t brick) { return ends[brick].x - 0.5F * GraphGrid::gap - 9.0F; };
        line(middle, box.y, middle, along, GraphColours::storage);
        line(std::min(middle, beside(1)), along, std::max(middle, beside(3)), along, GraphColours::storage);
        for (std::size_t brick = 1; brick <= graphBricks.size(); ++brick) {
            const float enters = ends[brick].y + 0.85F * ends[brick].height;
            path({{beside(brick), along}, {beside(brick), enters}, {ends[brick].x, enters}}, GraphColours::storage);
        }
    }
    for (const GraphMove& move : moves) {
        const std::uint32_t colour = move.crosses ? ModelColours::crossing : ModelColours::link;
        if (move.from != GraphMove::source || move.to != 3) {
            joined(ends[move.from], ends[move.to], move.from == GraphMove::source ? 0.6F : 0.5F, move.to == GraphMove::given ? 0.7F : 0.5F, -3.0F, colour);
            if (move.to == GraphMove::given) {
                predictedToTheArm(ends[move.from], -3.0F, move.crosses ? ModelColours::crossing : ModelColours::link);
            }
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
    return drawing;
}

} // namespace worldbolt::app
