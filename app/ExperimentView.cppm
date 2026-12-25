// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the experiment a window shows, as what it is made of (ADR-017, point 8; roadmap, A6): a
//       source, a model with what computes it, and what the session gives, each a box with the
//       choice that is in force, joined in the order the frames go; and, under them, the lines an
//       experiment saved now would hold, as the command line takes them. A window changes some of
//       those choices from here: this module says which, and what each choice would make of the
//       options, so that what a window offers is what the command line accepts.
//
// Nothing here is measured: it is what the session was asked to be. What it measured is in the
// panel of the session.

export module worldbolt.app.experimentview;

import std;
import worldbolt.core;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.conductor;
import worldbolt.app.experiment;

export namespace worldbolt::app {

/// The colours of the view of an experiment, as a word reads: opacity, red, green, blue.
struct ExperimentColours {
    static constexpr std::uint32_t source = 0xFF7EE787U;  ///< Where the frames come from: green.
    static constexpr std::uint32_t model = 0xFFF2CC60U;   ///< What predicts: amber.
    static constexpr std::uint32_t outputs = 0xFF58A6FFU; ///< What the session gives: blue.
    static constexpr std::uint32_t link = 0xFF7D8894U;
};

/// The scenes a window offers, by their numbers: the scene of ADR-016 and the first eight.
constexpr std::size_t scenesOffered = 9;
/// The sweep of the probe a window offers: 5 mm to each side and back in 4 s, as the recordings
/// of the trainings were made.
constexpr std::pair<double, double> sweepOffered{0.005, 4.0};

/// What a window can change of an experiment, as the options stand: the name of each choice, its
/// answers and the one in force. A choice that the options do not allow is not offered: the scene
/// of a source that is no simulation, the backend of a model that learned nothing.
struct ExperimentChoice {
    std::string id;    ///< "scene", "second", "probe", "backend".
    std::string label;
    std::vector<std::pair<std::string, std::string>> answers; ///< The value sent back, and its words. Empty: a button.
    std::string value; ///< The answer in force.
};

[[nodiscard]] std::vector<ExperimentChoice> experimentChoices(const Options& options) {
    std::vector<ExperimentChoice> choices;
    if (options.source == SourceKind::Simulated && !options.robot) {
        ExperimentChoice scene{.id = "scene", .label = "Scene", .answers = {}, .value = std::to_string(options.scene)};
        for (std::size_t number = 0; number < scenesOffered; ++number) {
            scene.answers.emplace_back(std::to_string(number), number == 0 ? std::string{"0, the scene of ADR-016"} : std::to_string(number));
        }
        if (options.scene >= scenesOffered) {
            scene.answers.emplace_back(std::to_string(options.scene), std::format("{}, as the command line asked", options.scene));
        }
        choices.push_back(std::move(scene));
        choices.push_back({.id = "second", .label = options.secondCavity ? "Take the second cavity away" : "Add a second cavity", .answers = {}, .value = {}});
        choices.push_back({.id = "probe", .label = options.probeSweep ? "Keep the probe still" : "Sweep the probe", .answers = {}, .value = {}});
    }
    if (options.model == ModelKind::Learned) {
        const auto named = [](BackendKind kind) {
            return kind == BackendKind::Reference ? "reference" : kind == BackendKind::Avx2 ? "avx2" : kind == BackendKind::Vulkan ? "vulkan" : kind == BackendKind::Half ? "half" : "fastest";
        };
        choices.push_back({.id = "backend",
                           .label = "Computed by",
                           .answers = {{"fastest", "the fastest, by measuring a step"},
                                       {"vulkan", "a card (Vulkan)"},
                                       {"avx2", "the processor (AVX2)"},
                                       {"reference", "the processor (reference)"},
                                       {"half", "the processor, in 16-bit floats"}},
                           .value = named(options.backend)});
    }
    return choices;
}

/// The options once a choice is made: `id` and `value` as `experimentChoices` gives them. Fails
/// with the reason for a choice that is not offered or an answer that is none of its own.
[[nodiscard]] Result<Options> chosenIn(Options options, std::string_view id, std::string_view value) {
    const std::vector<ExperimentChoice> offered = experimentChoices(options);
    const auto choice = std::ranges::find(offered, id, &ExperimentChoice::id);
    if (choice == offered.end()) {
        return fail(ErrorCode::InvalidArgument, std::format("this experiment has no choice '{}'", id));
    }
    if (!choice->answers.empty() && !std::ranges::contains(choice->answers, value, [](const auto& answer) { return std::string_view{answer.first}; })) {
        return fail(ErrorCode::InvalidArgument, std::format("'{}' is not an answer of the choice '{}'", value, id));
    }
    if (id == "scene") {
        std::uint64_t number = 0;
        if (std::from_chars(value.data(), value.data() + value.size(), number).ec != std::errc{}) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' is not the number of a scene", value));
        }
        options.scene = number;
        options.pulsation.reset(); // a pulsation given for another scene is not this scene's
    } else if (id == "second") {
        options.secondCavity = !options.secondCavity;
    } else if (id == "probe") {
        options.probeSweep = options.probeSweep ? std::optional<std::pair<double, double>>{} : std::optional{sweepOffered};
        // Shifted persistence is the predictor of a probe that moves: over one that stays still it is plain persistence.
        if (!options.probeSweep && options.model == ModelKind::Shift) {
            options.model = ModelKind::Persistence;
        }
    } else {
        options.backend = value == "reference" ? BackendKind::Reference
                          : value == "avx2"    ? BackendKind::Avx2
                          : value == "vulkan"  ? BackendKind::Vulkan
                          : value == "half"    ? BackendKind::Half
                                               : BackendKind::Fastest;
        if (options.backend != BackendKind::Vulkan) {
            options.adapter.reset(); // an adapter is named for a card only
        }
    }
    return options;
}

/// The view of an experiment in an area of a scene: three boxes in the order the frames go, the
/// source, the model and what the session gives, each with the choice in force; and as its
/// lines, what an experiment saved now would hold.
[[nodiscard]] DeviceDrawing drawExperiment(Area where, const Options& options, const ConductedWith& with, std::string_view model) {
    using Shape = compute::VulkanBackend::Shape;
    DeviceDrawing drawing;
    if (where.width <= 0.0F || where.height <= 0.0F) {
        return drawing;
    }
    const auto words = [&](std::string text, float left, float top, float right, float bottom, CaptionPlace place) {
        drawing.captions.push_back({.text = std::move(text),
                                    .x = static_cast<double>((left - where.x) / where.width),
                                    .y = static_cast<double>((top - where.y) / where.height),
                                    .width = static_cast<double>((right - left) / where.width),
                                    .height = static_cast<double>((bottom - top) / where.height),
                                    .place = place});
    };
    drawing.shapes.push_back({.x0 = where.x, .y0 = where.y, .x1 = where.x + where.width, .y1 = where.y + where.height, .radius = 10.0F, .colour = DeviceColours::backdrop});
    // The lines: the experiment as the command line takes it, an option a line.
    for (const auto& [option, value] : experimentArguments(options)) {
        drawing.rows.emplace_back(option, value.empty() ? std::string{"yes"} : value);
    }
    drawing.rows.emplace_back("What this is", "what the session is made of, as the command line takes it: an experiment saved now holds these lines. Nothing here is measured");
    if (where.width < 480.0F || where.height < 150.0F) {
        words("this view is too small for an experiment: enlarge it", where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F, where.y + where.height - 8.0F,
              CaptionPlace::Inside);
        return drawing;
    }
    const float pad = 14.0F;
    const float gap = 34.0F;
    const float width = (where.width - 2.0F * pad - 2.0F * gap) / 3.0F;
    const float top = where.y + pad;
    const float bottom = where.y + where.height - pad;
    const auto left = [&](std::size_t column) { return where.x + pad + static_cast<float>(column) * (width + gap); };
    const auto box = [&](std::size_t column, std::uint32_t colour, std::string text) {
        drawing.shapes.push_back({.x0 = left(column), .y0 = top, .x1 = left(column) + width, .y1 = bottom, .radius = 6.0F, .outline = 1.6F, .colour = colour});
        words(std::move(text), left(column) + 4.0F, top + 4.0F, left(column) + width - 4.0F, bottom - 4.0F, CaptionPlace::Inside);
    };
    for (std::size_t column = 0; column < 2; ++column) {
        const float y = 0.5F * (top + bottom);
        const float x0 = left(column) + width;
        const float x1 = left(column + 1);
        drawing.shapes.push_back({.kind = Shape::Kind::Line, .x0 = x0, .y0 = y, .x1 = x1, .y1 = y, .radius = 1.1F, .colour = ExperimentColours::link});
        drawing.shapes.push_back({.kind = Shape::Kind::Line, .x0 = x1 - 6.0F, .y0 = y - 4.0F, .x1 = x1, .y1 = y, .radius = 1.1F, .colour = ExperimentColours::link});
        drawing.shapes.push_back({.kind = Shape::Kind::Line, .x0 = x1 - 6.0F, .y0 = y + 4.0F, .x1 = x1, .y1 = y, .radius = 1.1F, .colour = ExperimentColours::link});
    }
    const StreamDescription& stream = with.stream;
    std::string source = std::format("the source\n{}\n\n{} x {}, {} data", stream.name, stream.geometry.width, stream.geometry.height, toString(stream.origin));
    if (options.source == SourceKind::Simulated) {
        source += options.robot           ? "\n\nits probe is held by the simulated arm"
                  : options.probeSweep    ? std::format("\n\nits probe is swept {:g} mm to each side in {:g} s", options.probeSweep->first * 1e3, options.probeSweep->second)
                                          : std::string{"\n\nits probe stays still"};
    }
    box(0, ExperimentColours::source, std::move(source));
    std::string computed;
    for (const auto part : std::views::split(std::string_view{with.engine}, '\n')) {
        if (const std::string_view line{part}; line.starts_with("engine ")) {
            computed = std::string{line.substr(line.find_first_not_of(' ', 6))};
        }
    }
    box(1, ExperimentColours::model,
        std::format("the model\n{}\n\n{}", model,
                    computed.empty() ? std::string{"a rule written in the code: nothing is learned, and no backend computes it"} : std::format("computed by the {}", computed)));
    box(2, ExperimentColours::outputs,
        std::format("what the session gives\nthe error of each prediction, scored before the model observes the frame{}",
                    with.robot.empty() ? std::string{} : std::format("\n\nand the place of the simulated arm, guided by the frames: nothing real is moved ({})", with.robot)));
    return drawing;
}

} // namespace worldbolt::app
