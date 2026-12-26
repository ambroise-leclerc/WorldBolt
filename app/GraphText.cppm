// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the graph of a session as text, for whoever has no window: what is joined, on what it is
//       computed and what is moved, as a Mermaid flowchart, which a page of documentation or of a
//       forge draws. It says what the view of the graph draws, less what could be joined and is not.

export module worldbolt.app.graphtext;

import std;
import worldbolt.core;
import worldbolt.app.options;
import worldbolt.app.run;
import worldbolt.app.modelview;
import worldbolt.app.conductor;
import worldbolt.app.experimentview;
import worldbolt.app.graphview;

export namespace worldbolt::app {

/// The graph of a session as a Mermaid flowchart. `shown` is what the bricks of its model are, when it has some.
[[nodiscard]] std::string graphText(const GraphOffers& offers, const StreamDescription& stream, std::string_view model, const std::optional<BricksShown>& shown) {
    // A word goes between quotes: one of its own would end it, and a mark could be read as one of the page.
    const auto quoted = [](std::string_view words) {
        std::string text;
        for (const char c : words) {
            switch (c) {
            case '"': text += "#quot;"; break;
            case '<': text += "#lt;"; break;
            case '>': text += "#gt;"; break;
            case '#': text += "#35;"; break;
            default: text += c;
            }
        }
        return text;
    };
    const auto joined = [](const std::vector<GraphOffer>& all) { return std::ranges::find(all, true, &GraphOffer::joined); };
    const auto isJoined = [&](std::string_view words) {
        return std::ranges::any_of(offers.outputs, [&](const GraphOffer& one) { return one.joined && one.words == words; });
    };
    const bool bricks = offers.bricks && shown;
    const bool arm = isJoined("the arm");
    const bool recorder = isJoined("the recorder");
    const auto compared = joined(offers.compared);
    const std::array<std::string_view, 5> ends{"source", "encoder", "predictor", "decoder", "error"};

    std::string text = "flowchart LR\n    subgraph program [\"the program, in its memory\"]\n";
    text += std::format("        source[\"{}<br/>{} x {}\"]\n", quoted(stream.name), stream.geometry.width, stream.geometry.height);
    if (!bricks) {
        text += std::format("        model[\"{}\"]\n", quoted(model));
    }
    if (compared != offers.compared.end()) {
        text += std::format("        compared[\"{}, run on the same frames\"]\n", quoted(compared->value));
    }
    text += "        error[\"its error\"]\n";
    if (arm) {
        text += "        arm[\"the simulated arm: nothing real is moved\"]\n";
    }
    if (recorder) {
        text += "        recorder[\"the recorder\"]\n";
    }
    text += "    end\n";
    if (bricks) {
        // Around the bricks of a backend, that backend, in the order of the view.
        for (std::size_t row = 0; row < graphRows.size(); ++row) {
            const auto& [kind, name] = graphRows[row];
            if (!std::ranges::contains(offers.bricks->on, kind)) {
                continue;
            }
            std::string words{name};
            std::ranges::replace(words, '\n', ' ');
            text += std::format("    subgraph on{} [\"{}\"]\n", row, words);
            for (std::size_t brick = 0; brick < graphBricks.size(); ++brick) {
                if (offers.bricks->on[brick] == kind) {
                    text += std::format("        {}[\"{}\"]\n", graphBricks[brick], graphBricks[brick]);
                }
            }
            text += "    end\n";
        }
    }
    const auto weights = joined(offers.weights);
    const bool reads = bricks && weights != offers.weights.end();
    if (reads || !offers.file.empty()) {
        text += "    subgraph storage [\"storage\"]\n";
        if (!offers.file.empty()) {
            text += std::format("        file[(\"{}\")]\n", quoted(offers.file));
        }
        if (reads) {
            text += std::format("        weights[(\"{}\")]\n", quoted(weights->value));
        }
        text += "    end\n";
    }

    const auto line = [&](std::string_view from, std::string_view to, std::string_view what) { text += std::format("    {} -->|\"{}\"| {}\n", from, quoted(what), to); };
    if (!offers.file.empty()) {
        line("file", "source", "read");
    }
    std::string_view predicts = "model";
    if (bricks) {
        for (const GraphMove& move : graphMoves(*offers.bricks, *shown)) {
            line(ends[move.from], ends[move.to], move.what);
        }
        predicts = "decoder";
        if (reads) {
            text += "    weights -.->|\"placed when the session is made\"| encoder & predictor & decoder\n";
        }
    } else {
        line("source", "model", "the last frames");
        line("model", "error", "the frame predicted");
    }
    if (compared != offers.compared.end()) {
        line("source", "compared", "the last frames");
        line("compared", "error", "the frame predicted");
    }
    line("source", "error", "the frame observed");
    if (recorder) {
        line("source", "recorder", "the frame observed");
    }
    if (arm) {
        if (offers.guide != GuideKind::None) {
            const bool observed = offers.guide == GuideKind::Observed;
            line(observed ? "source" : predicts, "arm", observed ? "the frame observed guides it" : "the frame predicted guides it");
        }
        line("arm", "source", "moves the probe");
    }
    return text;
}

/// The text `worldbolt --graph` prints: the graph of the session the command line asks for, made ready on this machine, with no frame run.
[[nodiscard]] Result<std::string> graphReport(const Options& options) {
    const auto run = prepareRun(options, nullptr);
    if (!run) {
        return std::unexpected(run.error());
    }
    const StreamDescription& stream = (*run)->scene.source->description();
    const ChosenModel& chosen = (*run)->chosen;
    std::vector<ModelKind> comparable;
    if (options.compare) {
        comparable.push_back(*options.compare);
    }
    const FilesOffered weights = options.model == ModelKind::Learned ? FilesOffered{.names = {options.weights.filename().string()}, .found = 1} : FilesOffered{};
    const GraphOffers offers = graphOffers(options, bricksPlacedOf(chosen), {}, false, {}, comparable, weights);
    return graphText(offers, stream, chosen.model->name(), chosen.learned != nullptr ? std::optional{bricksShownOf(*chosen.learned, stream.geometry)} : std::nullopt);
}

} // namespace worldbolt::app
