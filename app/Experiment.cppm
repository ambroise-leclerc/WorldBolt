// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: an experiment as data (ADR-017, point 8; roadmap, A6): what a session is made of, its
//       source, its model and what computes it, its arm, its frames, written to a file a later
//       run reads, with what the session measured when it was saved, so that running it again
//       says whether the figures are the same.
//
// The file is text: `WBEXPERIMENT 1`, then lines whose fields a tabulation separates.
//   o  an option of the command line and its value, as the command line takes them
//   p  a line of the plan the learned model is computed by, when the session was given one
//   d  a file the experiment reads, and its SHA-256 when it was saved
//   m  something the session measured when it was saved
//   z  how many lines come before it: a file cut short is not believed
// What defines the experiment is in it. How it is run, in a window or not, with a file of events
// or not, is not: that is said on the command line beside `--experiment`.

export module worldbolt.app.experiment;

import std;
import worldbolt.core;
import worldbolt.robot;
import worldbolt.sinks;
import worldbolt.compute.sha256;
import worldbolt.compute.splitplan;
import worldbolt.app.options;

export namespace worldbolt::app {

/// The options that define an experiment: a command line that reads an experiment gives none of them.
constexpr std::array<std::string_view, 28> experimentOptions{"--source", "--input",  "--modality", "--origin",     "--window", "--model", "--weights",
                                                             "--backend", "--bricks", "--adapter", "--lane",     "--size",       "--probe-sweep", "--pulsation", "--scene", "--second-cavity", "--cavities", "--second-pulsates",
                                                             "--robot",  "--guide",   "--anticipate", "--anticipate-by", "--go-on-unseen", "--command-delay", "--drift", "--out-of-plane",    "--frames", "--seed"};

/// What a session measured when its experiment was saved.
struct ExperimentMeasured {
    std::uint64_t frames{0};
    std::uint64_t scored{0};
    double meanSquaredError{0.0};
    std::string plan; ///< The identity of the plan a learned model was computed with. Empty for the others.

    bool operator==(const ExperimentMeasured&) const = default;
};

/// An experiment as its file holds it.
struct Experiment {
    /// The options and their values, in the order of the file: a flag has an empty value.
    std::vector<std::pair<std::string, std::string>> options;
    /// The files the experiment reads, by what they are ("weights", "input"), with their digests.
    std::map<std::string, std::string, std::less<>> digests;
    std::optional<ExperimentMeasured> measured;
    /// The plan its learned model is computed by, as the text of the file of a plan. Empty when a backend is named, or chosen.
    std::string plan{};
};

/// Millimetres that the command line turns back into exactly these metres, when there are such:
/// metres that came from the command line always have some. Otherwise the nearest, which
/// `givenBack` then refuses.
[[nodiscard]] double millimetresOf(double metres) noexcept {
    const double direct = metres * 1000.0;
    double up = direct;
    double down = direct;
    for (int tried = 0; tried < 8; ++tried) {
        if (up / 1000.0 == metres) {
            return up;
        }
        if (down / 1000.0 == metres) {
            return down;
        }
        up = std::nextafter(up, std::numeric_limits<double>::infinity());
        down = std::nextafter(down, -std::numeric_limits<double>::infinity());
    }
    return direct;
}

/// A drift as `--drift` takes it: `driftNamed` reads it back.
[[nodiscard]] std::string asAsked(const TissueDrift& drift) {
    return std::format("{}:{}{}{}", millimetresOf(drift.amplitudeMetres), drift.periodSeconds, drift.pace == DriftPace::Regular ? "" : ":", drift.pace == DriftPace::Regular ? std::string_view{} : nameOf(drift.pace));
}

/// The options that define the experiment of `options`, as the command line takes them: given
/// back to it, they give the same experiment. A file is named by its whole path.
[[nodiscard]] std::vector<std::pair<std::string, std::string>> experimentArguments(const Options& options) {
    std::vector<std::pair<std::string, std::string>> arguments;
    const auto add = [&](std::string_view option, std::string value = {}) { arguments.emplace_back(std::string{option}, std::move(value)); };
    const auto whole = [](const std::filesystem::path& path) {
        std::error_code ignored;
        const std::filesystem::path absolute = std::filesystem::absolute(path, ignored);
        return (ignored ? path : absolute).lexically_normal().string();
    };
    const bool generated = options.source == SourceKind::Synthetic || options.source == SourceKind::Simulated;
    add("--source", options.source == SourceKind::Synthetic   ? "synthetic"
                    : options.source == SourceKind::Simulated ? "simulated"
                    : options.source == SourceKind::Replay    ? "replay"
                    : options.source == SourceKind::Nifti     ? "nifti"
                    : options.source == SourceKind::Dicom     ? "dicom"
                    : options.source == SourceKind::Png       ? "png"
                    : options.source == SourceKind::Camera    ? "camera"
                                                              : "mha");
    if (!options.input.empty()) {
        add("--input", whole(options.input));
    }
    if (options.modality != Modality::Unknown) {
        add("--modality", options.modality == Modality::Ultrasound ? "ultrasound" : options.modality == Modality::Radiograph ? "radiograph" : options.modality == Modality::ComputedTomography ? "ct" : "mr");
    }
    if (readsImages(options.source) && options.origin != Provenance::Real) {
        add("--origin", options.origin == Provenance::Synthetic ? "synthetic" : "simulated");
    }
    if (options.window) {
        add("--window", std::format("{}:{}", options.window->first, options.window->second));
    }
    if (generated || options.source == SourceKind::Camera) {
        add("--size", std::format("{}x{}", options.geometry.width, options.geometry.height));
    }
    if (generated) {
        add("--seed", std::to_string(options.seed));
    }
    if (options.source == SourceKind::Simulated) {
        if (options.scene != 0) {
            add("--scene", std::to_string(options.scene));
        }
        if (options.cavities == 2) {
            add("--second-cavity", ""); // as versions before --cavities wrote it, and read it
        } else if (options.cavities > 2) {
            add("--cavities", std::to_string(options.cavities));
        }
        if (options.secondPulsates) {
            add("--second-pulsates", "");
        }
        if (options.pulsation) {
            add("--pulsation", std::format("{}", *options.pulsation));
        }
        if (options.probeSweep) {
            add("--probe-sweep", std::format("{}:{}", millimetresOf(options.probeSweep->first), options.probeSweep->second));
        }
        if (options.robot) {
            add("--robot");
            add("--guide", options.guide == GuideKind::Predicted ? "predicted" : options.guide == GuideKind::Observed ? "observed" : "none");
            add("--drift", asAsked(options.drift));
            if (options.outOfPlane) {
                add("--out-of-plane", asAsked(*options.outOfPlane));
            }
            if (options.commandDelay != 0) {
                add("--command-delay", std::to_string(options.commandDelay));
            }
            if (options.anticipate != 0) {
                add("--anticipate", std::to_string(options.anticipate));
                if (options.anticipateBy != Anticipation::GoesOn) {
                    add("--anticipate-by", std::string{nameOf(options.anticipateBy)});
                }
                if (options.goOnUnseen) {
                    add("--go-on-unseen");
                }
            }
        }
    }
    add("--model", options.model == ModelKind::Persistence ? "persistence" : options.model == ModelKind::Linear ? "linear" : options.model == ModelKind::Learned ? "learned" : options.model == ModelKind::Filter ? "filter" : options.model == ModelKind::Recent ? "recent" : "shift");
    // Weights are part of the experiment of a learned model only: a window is given some to offer that model, and a
    // session of another model read none.
    if (options.model == ModelKind::Learned && !options.weights.empty()) {
        add("--weights", whole(options.weights));
        // A plan says who computes: the experiment holds it, and names no backend beside it.
        if (options.backend != BackendKind::Fastest && !options.planned()) {
            add("--backend", std::string{nameOf(options.backend)});
        }
        if (options.bricks) {
            add("--bricks", std::format("{}:{}:{}", nameOf((*options.bricks)[0]), nameOf((*options.bricks)[1]), nameOf((*options.bricks)[2])));
        }
        if (options.adapter && !options.planned()) {
            add("--adapter", std::to_string(*options.adapter));
        }
        if (options.lane != LaneKind::Mapping) {
            add("--lane", "direct");
        }
    }
    add("--frames", std::to_string(options.frames));
    return arguments;
}

/// Whether the experiment of `options` is one the command line gives back: its arguments are a
/// command line, and that command line gives the same source, model and motions, to their last
/// digit. Fails with the reason otherwise: such a session cannot be saved as an experiment.
[[nodiscard]] Result<void> givenBack(const Options& options) {
    const auto arguments = experimentArguments(options);
    std::vector<std::string_view> flat;
    for (const auto& [option, value] : arguments) {
        flat.push_back(option);
        if (!value.empty()) {
            flat.push_back(value);
        }
    }
    const auto back = parseOptions(flat);
    if (!back) {
        return fail(ErrorCode::InvalidArgument, std::format("this session cannot be saved as an experiment: {}", back.error().message));
    }
    if (back->probeSweep != options.probeSweep || (options.robot && (back->drift != options.drift || back->outOfPlane != options.outOfPlane)) || back->pulsation != options.pulsation || back->window != options.window) {
        return fail(ErrorCode::InvalidArgument, "this session cannot be saved as an experiment: one of its motions, its pulsation or its window is a number the command line "
                                                "does not give back to its last digit");
    }
    if (back->source != options.source || back->model != options.model || back->frames != options.frames || back->scene != options.scene || back->cavities != options.cavities || back->secondPulsates != options.secondPulsates || back->robot != options.robot || back->anticipate != options.anticipate || back->anticipateBy != options.anticipateBy || back->commandDelay != options.commandDelay || back->goOnUnseen != options.goOnUnseen) {
        return fail(ErrorCode::InvalidArgument, "this session cannot be saved as an experiment: the command line does not give it back");
    }
    // What computes a learned model is of a session that has one: a window that took another model keeps it for the day the learned one is back.
    if (options.model == ModelKind::Learned && (back->backend != options.backend || back->bricks != options.bricks)) {
        return fail(ErrorCode::InvalidArgument, "this session cannot be saved as an experiment: the command line does not give back what computes its model");
    }
    // The size and the seed are of the sources that make their frames: a file has its own size, and no seed.
    const bool generated = options.source == SourceKind::Synthetic || options.source == SourceKind::Simulated;
    if (generated && (back->seed != options.seed || back->geometry != options.geometry)) {
        return fail(ErrorCode::InvalidArgument, "this session cannot be saved as an experiment: the command line does not give back its size or its seed");
    }
    return {};
}

/// The SHA-256 of what an experiment reads at a path, or nothing when it cannot be read. Of a
/// file: that of its bytes. Of a folder, that of a series of images: that of the names of the
/// files it holds, in their order, each with the SHA-256 of its bytes, so that a file changed,
/// added or taken away changes it. Folders inside it are not looked into: a series has none.
[[nodiscard]] std::optional<std::string> digestOfFile(const std::filesystem::path& path) {
    std::error_code ignored;
    if (path.empty()) {
        return std::nullopt;
    }
    // A file is hashed piece by piece: a recording or a volume can be larger than what it is good to hold whole.
    const auto ofBytes = [](const std::filesystem::path& file) -> std::optional<std::string> {
        std::ifstream opened{file, std::ios::binary};
        if (!opened) {
            return std::nullopt;
        }
        compute::Sha256 hashed;
        std::vector<char> piece(std::size_t{1} << 20);
        while (opened) {
            opened.read(piece.data(), static_cast<std::streamsize>(piece.size()));
            hashed.add(std::span{reinterpret_cast<const std::uint8_t*>(piece.data()), static_cast<std::size_t>(opened.gcount())});
        }
        if (opened.bad()) {
            return std::nullopt;
        }
        return hashed.digest();
    };
    if (std::filesystem::is_regular_file(path, ignored)) {
        return ofBytes(path);
    }
    if (!std::filesystem::is_directory(path, ignored)) {
        return std::nullopt;
    }
    std::vector<std::filesystem::path> files;
    for (std::filesystem::directory_iterator entry{path, ignored}, end; !ignored && entry != end; entry.increment(ignored)) {
        if (entry->is_regular_file(ignored)) {
            files.push_back(entry->path());
        }
    }
    if (ignored) {
        return std::nullopt;
    }
    std::ranges::sort(files);
    std::string listed = "folder\n";
    for (const std::filesystem::path& file : files) {
        const auto digest = ofBytes(file);
        if (!digest) {
            return std::nullopt;
        }
        listed += std::format("{}\t{}\n", file.filename().string(), *digest);
    }
    return compute::sha256(std::span{reinterpret_cast<const std::uint8_t*>(listed.data()), listed.size()});
}

/// The experiment of `options`, with the digests of what it reads as it is now, and what a
/// session of it measured, when one ran. Fails when what it reads can no longer be read, the
/// weights of a learned model or its input: an experiment that could not say what it read would
/// later run on anything found at that path.
[[nodiscard]] Result<Experiment> experimentOf(const Options& options, std::optional<ExperimentMeasured> measured = std::nullopt) {
    Experiment experiment{.options = experimentArguments(options), .digests = {}, .measured = std::move(measured)};
    if (options.model == ModelKind::Learned) {
        experiment.plan = options.modelPlanText;
        if (!options.modelPlan.empty() && experiment.plan.empty()) {
            const auto plan = compute::readPlan(options.modelPlan);
            if (!plan) {
                return std::unexpected(plan.error());
            }
            experiment.plan = compute::fileTextOf(*plan);
        }
        const auto weights = digestOfFile(options.weights);
        if (!weights) {
            return fail(ErrorCode::Io, std::format("the weights of the session, '{}', can no longer be read: its experiment is not saved", options.weights.string()));
        }
        experiment.digests["weights"] = *weights;
    }
    if (!options.input.empty()) {
        const auto input = digestOfFile(options.input);
        if (!input) {
            return fail(ErrorCode::Io, std::format("the input of the session, '{}', can no longer be read: its experiment is not saved", options.input.string()));
        }
        experiment.digests["input"] = *input;
    }
    return experiment;
}

/// The experiment of a session that ran, to be saved: what `options` describe, with what it
/// measured, when what it reads is still what `before` found before it ran. Fails when a file
/// the session reads changed while it ran, or can no longer be read: the figures would then be
/// those of other bytes than the digests name. `weightsRead` is the SHA-256 of the weights the
/// learned model of the session read, or nothing when it has none: the file has to hold those.
[[nodiscard]] Result<Experiment> experimentAfter(const Options& options, const Experiment& before, ExperimentMeasured measured, std::string_view weightsRead = {}) {
    auto after = experimentOf(options, std::move(measured));
    if (!after) {
        return after;
    }
    if (const auto weights = after->digests.find("weights"); !weightsRead.empty() && (weights == after->digests.end() || weights->second != weightsRead)) {
        return fail(ErrorCode::InvalidArgument, "the weights the model of the session read are not those its file holds now: its experiment is not saved");
    }
    if (after->digests != before.digests) {
        return fail(ErrorCode::InvalidArgument, "a file the session reads changed while it ran: its experiment is not saved, since its figures are not those of the bytes "
                                                "found now");
    }
    return after;
}

/// What a session measured, as an experiment keeps it. `engine` is what the session says of how
/// a learned model is computed: the identity of its plan is read from it.
[[nodiscard]] ExperimentMeasured measuredOf(const PredictionStatistics& statistics, std::string_view engine) {
    ExperimentMeasured measured{.frames = statistics.frames, .scored = statistics.scoredFrames, .meanSquaredError = statistics.meanSquaredError, .plan = {}};
    constexpr std::string_view line = "\nplan        ";
    if (const std::size_t at = engine.find(line); at != std::string_view::npos) {
        const std::string_view rest = engine.substr(at + line.size());
        measured.plan = std::string{rest.substr(0, rest.find_first_of(":\n"))};
    }
    return measured;
}

/// The text of an experiment file.
[[nodiscard]] Result<std::string> encodeExperiment(const Experiment& experiment) {
    std::string text = "WBEXPERIMENT 1\n";
    std::size_t lines = 1;
    const auto plain = [](std::string_view field) { return field.find_first_of("\t\n\r") == std::string_view::npos && field.find('\0') == std::string_view::npos; };
    for (const auto& [option, value] : experiment.options) {
        if (!plain(option) || !plain(value)) {
            return fail(ErrorCode::InvalidArgument, std::format("the value of {} holds a tabulation or the end of a line: it cannot be written to an experiment", option));
        }
        text += std::format("o\t{}\t{}\n", option, value);
        ++lines;
    }
    for (const auto& [what, digest] : experiment.digests) {
        text += std::format("d\t{}\t{}\n", what, digest);
        ++lines;
    }
    for (const auto line : std::views::split(std::string_view{experiment.plan}.substr(0, experiment.plan.empty() ? 0 : experiment.plan.size() - 1), '\n')) {
        text += std::format("p\t{}\n", std::string_view{line.begin(), line.end()});
        ++lines;
    }
    if (experiment.measured) {
        const ExperimentMeasured& measured = *experiment.measured;
        // The error with every digit a 64-bit float has: read back, it is the same number.
        text += std::format("m\tframes\t{}\nm\tscored\t{}\nm\tmean_squared_error\t{}\n", measured.frames, measured.scored, measured.meanSquaredError);
        lines += 3;
        if (!measured.plan.empty()) {
            text += std::format("m\tplan\t{}\n", measured.plan);
            ++lines;
        }
    }
    text += std::format("z\t{}\n", lines);
    return text;
}

/// An experiment from the text of its file. Fails with Format, and what is wrong, on anything
/// that is not such a file whole: another first line, a line that is not one of its kinds, an
/// option that does not define an experiment, a count that is not that of its lines.
[[nodiscard]] Result<Experiment> parseExperiment(std::string_view text) {
    constexpr std::size_t limit = 1U << 20;
    if (text.size() > limit) {
        return fail(ErrorCode::Format, "an experiment file is not this long");
    }
    Experiment experiment;
    std::size_t lines = 0;
    bool ended = false;
    std::optional<std::uint64_t> frames;
    std::optional<std::uint64_t> scored;
    std::optional<double> error;
    std::string plan;
    const auto wholeNumber = [](std::string_view field) -> std::optional<std::uint64_t> {
        std::uint64_t number = 0;
        const auto [end, failed] = std::from_chars(field.data(), field.data() + field.size(), number);
        return failed == std::errc{} && end == field.data() + field.size() ? std::optional{number} : std::nullopt;
    };
    while (!text.empty()) {
        const std::size_t end = text.find('\n');
        if (end == std::string_view::npos) {
            return fail(ErrorCode::Format, "the last line of the experiment is cut short");
        }
        const std::string_view line = text.substr(0, end);
        text.remove_prefix(end + 1);
        if (ended) {
            return fail(ErrorCode::Format, "the experiment goes on after its last line");
        }
        if (lines == 0) {
            if (line != "WBEXPERIMENT 1") {
                return fail(ErrorCode::Format, "this is not an experiment file of the workshop, version 1");
            }
            ++lines;
            continue;
        }
        std::vector<std::string_view> fields;
        for (std::size_t at = 0;;) {
            const std::size_t tab = line.find('\t', at);
            fields.push_back(line.substr(at, tab == std::string_view::npos ? tab : tab - at));
            if (tab == std::string_view::npos) {
                break;
            }
            at = tab + 1;
        }
        if (fields[0] == "z" && fields.size() == 2) {
            if (wholeNumber(fields[1]) != lines) {
                return fail(ErrorCode::Format, "the experiment does not hold the lines it says it holds: it was cut short, or changed by hand");
            }
            ended = true;
        } else if (fields[0] == "o" && fields.size() == 3) {
            if (!std::ranges::contains(experimentOptions, fields[1])) {
                return fail(ErrorCode::Format, std::format("'{}' is not an option that defines an experiment", fields[1]));
            }
            experiment.options.emplace_back(std::string{fields[1]}, std::string{fields[2]});
        } else if (fields[0] == "p" && fields.size() >= 2) {
            experiment.plan += std::format("{}\n", line.substr(2));
        } else if (fields[0] == "d" && fields.size() == 3 && (fields[1] == "weights" || fields[1] == "input") && fields[2].size() == 64) {
            experiment.digests[std::string{fields[1]}] = std::string{fields[2]};
        } else if (fields[0] == "m" && fields.size() == 3 && fields[1] == "frames" && wholeNumber(fields[2])) {
            frames = wholeNumber(fields[2]);
        } else if (fields[0] == "m" && fields.size() == 3 && fields[1] == "scored" && wholeNumber(fields[2])) {
            scored = wholeNumber(fields[2]);
        } else if (fields[0] == "m" && fields.size() == 3 && fields[1] == "mean_squared_error") {
            double number = 0.0;
            const auto [last, failed] = std::from_chars(fields[2].data(), fields[2].data() + fields[2].size(), number);
            if (failed != std::errc{} || last != fields[2].data() + fields[2].size() || !(number >= 0.0)) {
                return fail(ErrorCode::Format, "the error the experiment says it measured is not an error");
            }
            error = number;
        } else if (fields[0] == "m" && fields.size() == 3 && fields[1] == "plan") {
            plan = std::string{fields[2]};
        } else {
            return fail(ErrorCode::Format, std::format("line {} of the experiment is not one of its kinds", lines + 1));
        }
        ++lines;
    }
    if (!ended) {
        return fail(ErrorCode::Format, "the experiment has no last line: it was cut short");
    }
    if (experiment.options.empty()) {
        return fail(ErrorCode::Format, "the experiment defines nothing");
    }
    if (!experiment.plan.empty()) {
        const auto held = compute::parsePlan(experiment.plan, "the plan of the experiment");
        if (!held) {
            return std::unexpected(held.error());
        }
        const auto weights = experiment.digests.find("weights");
        if (weights == experiment.digests.end() || weights->second != held->weights) {
            return fail(ErrorCode::Format, "the plan of the experiment is not one for the weights it was saved with");
        }
        if (std::ranges::any_of(experiment.options, [](const auto& option) { return option.first == "--backend" || option.first == "--bricks" || option.first == "--adapter"; })) {
            return fail(ErrorCode::Format, "the experiment names a backend beside its plan, which says who computes");
        }
    }
    if (frames || scored || error) {
        if (!frames || !scored || !error) {
            return fail(ErrorCode::Format, "the experiment says part of what it measured, and not the rest");
        }
        experiment.measured = ExperimentMeasured{.frames = *frames, .scored = *scored, .meanSquaredError = *error, .plan = std::move(plan)};
    }
    return experiment;
}


/// Writes an experiment to a file that is not there yet. Gives false, and writes nothing, when
/// something already has that name: nothing is written over. A file that was created and could
/// not be written whole is taken away again, and is an error.
[[nodiscard]] Result<bool> writeNewExperiment(const std::filesystem::path& path, const Experiment& experiment) {
    if (path.empty()) {
        return fail(ErrorCode::InvalidArgument, "an experiment is saved to a file that has a name");
    }
    const auto text = encodeExperiment(experiment);
    if (!text) {
        return std::unexpected(text.error());
    }
    std::ofstream file{path, std::ios::binary | std::ios::noreplace};
    if (!file) {
        // Created only if it is not there: a name that is taken, by a file, a folder or a link, is not an error of writing.
        std::error_code ignored;
        if (std::filesystem::symlink_status(path, ignored).type() != std::filesystem::file_type::not_found && !ignored) {
            return false;
        }
        return fail(ErrorCode::Io, std::format("cannot create '{}'", path.string()));
    }
    file.write(text->data(), static_cast<std::streamsize>(text->size()));
    file.close();
    if (!file) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored); // what this call created, and could not write whole
        return fail(ErrorCode::Io, std::format("cannot write '{}'", path.string()));
    }
    return true;
}

/// Writes an experiment to a file that does not exist: an experiment that was saved is a record,
/// and is not written over.
[[nodiscard]] Result<void> saveExperiment(const std::filesystem::path& path, const Experiment& experiment) {
    const auto written = writeNewExperiment(path, experiment);
    if (!written) {
        return std::unexpected(written.error());
    }
    if (!*written) {
        return fail(ErrorCode::Io, std::format("cannot create '{}': a file that exists is not written over", path.string()));
    }
    return {};
}

/// Saves an experiment to `path`, or, when a file is already there, to the first of `path` with
/// -2, -3 and so on before its extension that is not: a session saved several times keeps every
/// one. Gives the file that was written. Only a name that is taken makes it try the next: a file
/// that cannot be created or written is an error, said as it is.
[[nodiscard]] Result<std::filesystem::path> saveExperimentNumbered(const std::filesystem::path& path, const Experiment& experiment) {
    if (path.empty()) {
        return fail(ErrorCode::InvalidArgument, "an experiment is saved to a file that has a name");
    }
    for (std::size_t number = 1; number <= 9999; ++number) {
        std::filesystem::path file = path;
        if (number > 1) {
            file.replace_filename(std::format("{}-{}{}", path.stem().string(), number, path.extension().string()));
        }
        const auto written = writeNewExperiment(file, experiment);
        if (!written) {
            return std::unexpected(written.error());
        }
        if (*written) {
            return file;
        }
    }
    return fail(ErrorCode::Io, std::format("'{}' and its 9998 numbered names all exist: the experiment is not saved", path.string()));
}

[[nodiscard]] Result<Experiment> readExperiment(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return fail(ErrorCode::Io, std::format("cannot open '{}'", path.string()));
    }
    std::string text(std::size_t{(1U << 20) + 1}, '\0');
    file.read(text.data(), static_cast<std::streamsize>(text.size()));
    text.resize(static_cast<std::size_t>(file.gcount()));
    auto experiment = parseExperiment(text);
    if (!experiment) {
        return fail(experiment.error().code, std::format("'{}': {}", path.string(), experiment.error().message));
    }
    return experiment;
}

/// An experiment read for a run: its options, joined to those of the command line, and what it holds.
struct ExperimentRead {
    Options options;
    Experiment experiment;
};

/// The experiment of a file, ready to be run: its options, as the command line takes them, joined
/// to `beside`, which says how it is run. Fails when the file is not an experiment, when its
/// options are not ones the command line takes, or when a file it reads is no longer the one it
/// was saved with.
[[nodiscard]] Result<ExperimentRead> openExperiment(const std::filesystem::path& path, std::span<const std::string_view> beside = {}) {
    auto experiment = readExperiment(path);
    if (!experiment) {
        return std::unexpected(experiment.error());
    }
    std::vector<std::string_view> joined;
    for (const auto& [option, value] : experiment->options) {
        joined.push_back(option);
        if (!value.empty()) {
            joined.push_back(value);
        }
    }
    joined.insert(joined.end(), beside.begin(), beside.end());
    auto options = parseOptions(joined);
    if (!options) {
        return fail(options.error().code, std::format("'{}': {}", path.string(), options.error().message));
    }
    if (!experiment->plan.empty()) {
        if (options->model != ModelKind::Learned) {
            return fail(ErrorCode::Format, std::format("'{}': the experiment has a plan and no learned model to compute by it", path.string()));
        }
        if (!options->modelPlan.empty()) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}': the experiment holds the plan its model is computed by: --model-plan is not used beside it", path.string()));
        }
        if (!options->savePlan.empty()) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}': the experiment holds the plan its model is computed by: there is none to take, and --save-plan is not used beside it", path.string()));
        }
        options->modelPlanText = experiment->plan;
    }
    // What it reads has to be said by its digest: an experiment with weights or an input and no digest of them would
    // run on whatever is found at that path.
    if (options->model == ModelKind::Learned && !experiment->digests.contains("weights")) {
        return fail(ErrorCode::Format, std::format("'{}': the experiment has a learned model and no SHA-256 of its weights", path.string()));
    }
    if (!options->input.empty() && !experiment->digests.contains("input")) {
        return fail(ErrorCode::Format, std::format("'{}': the experiment reads an input and holds no SHA-256 of it", path.string()));
    }
    // The files it reads have to be those it was saved with: the same path can hold other bytes.
    for (const auto& [what, saved] : experiment->digests) {
        const std::filesystem::path& file = what == "weights" ? options->weights : options->input;
        const auto now = digestOfFile(file);
        if (!now) {
            return fail(ErrorCode::Io, std::format("'{}': the {} of the experiment, '{}', cannot be read", path.string(), what, file.string()));
        }
        if (*now != saved) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}': '{}' is not the {} the experiment was saved with: its SHA-256 is {}, and was {}", path.string(),
                                                                file.string(), what, *now, saved));
        }
    }
    return ExperimentRead{.options = *std::move(options), .experiment = *std::move(experiment)};
}

/// The options of a command line that names an experiment: those of the file, then those of the
/// command line, which may only say how the experiment is run. Nothing when the command line
/// names none. Fails when the command line gives an option the experiment defines, when the file
/// is not an experiment, when its options are not ones the command line takes, or when a file it
/// reads is no longer the one it was saved with.
[[nodiscard]] Result<std::optional<ExperimentRead>> optionsFromExperiment(std::span<const std::string_view> arguments) {
    std::filesystem::path path;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        if (arguments[i] == "--experiment") {
            if (i + 1 >= arguments.size()) {
                return fail(ErrorCode::InvalidArgument, "--experiment needs a value");
            }
            if (!path.empty()) {
                return fail(ErrorCode::InvalidArgument, "one experiment is run at a time");
            }
            path = arguments[i + 1];
        }
    }
    if (path.empty()) {
        return std::nullopt;
    }
    for (const std::string_view argument : arguments) {
        if (std::ranges::contains(experimentOptions, argument)) {
            return fail(ErrorCode::InvalidArgument,
                        std::format("{} is said by the experiment: beside --experiment the command line says only how it is run", argument));
        }
        if (argument == "--save-experiment") {
            return fail(ErrorCode::InvalidArgument, "--save-experiment is not used with --experiment: the experiment is already a file");
        }
        // What runs no session of the experiment, or one whose figures nothing would compare, is not said beside it.
        if (argument == "--probe" || argument == "--probe-read" || argument == "--weights-info" || argument == "--read-arm" || argument == "--arm-program" || argument == "--arm-record" || argument == "--arm-would-go" || argument == "--measure-card" || argument == "--card-side" || argument == "--card-seconds" || argument == "--encoder-info" || argument == "--encoder-heads" || argument == "--encoder-video" || argument == "--video-ahead" ||
            argument == "--ui" || argument == "--no-browser") {
            return fail(ErrorCode::InvalidArgument, std::format("{} is not used with --experiment: an experiment is run to its end, or shown in the native window", argument));
        }
    }
    auto read = openExperiment(path, arguments);
    if (!read) {
        return std::unexpected(read.error());
    }
    return std::optional<ExperimentRead>{*std::move(read)};
}

/// Whether two sessions of an experiment measured the same: as many frames, as many scored, and
/// the same mean squared error to its last digit. The plan is not among them.
[[nodiscard]] bool sameFigures(const ExperimentMeasured& first, const ExperimentMeasured& second) noexcept {
    return first.frames == second.frames && first.scored == second.scored && first.meanSquaredError == second.meanSquaredError;
}

/// What running an experiment again gave, beside what it held: the lines a run prints.
[[nodiscard]] std::string compareWithSaved(const std::filesystem::path& path, const Experiment& experiment, const ExperimentMeasured& now) {
    if (!experiment.measured) {
        return std::format("experiment  {}: it was saved before any session ran, and holds no figure to compare with\n", path.string());
    }
    const ExperimentMeasured& saved = *experiment.measured;
    std::string text;
    if (sameFigures(now, saved)) {
        text = std::format("experiment  {}: the same figures as when it was saved: {} frames, {} scored, mean squared error {}\n", path.string(), now.frames, now.scored,
                           now.meanSquaredError);
    } else {
        text = std::format("experiment  {}: not the figures it was saved with: {} frames, {} scored, mean squared error {} now; {} frames, {} scored, {} when saved\n",
                           path.string(), now.frames, now.scored, now.meanSquaredError, saved.frames, saved.scored, saved.meanSquaredError);
    }
    if (now.plan != saved.plan) {
        text += std::format("            computed with another plan: {} now, {} when saved\n", now.plan.empty() ? "none" : now.plan, saved.plan.empty() ? "none" : saved.plan);
    } else if (!now.plan.empty()) {
        text += std::format("            computed with the same plan, {}\n", now.plan);
    }
    return text;
}

} // namespace worldbolt::app
