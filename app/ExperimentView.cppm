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
import worldbolt.sources.dicom;
import worldbolt.robot;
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
/// The drifts of the tissue a window offers, as `--drift` takes them: those the guides were judged on (ADR-007).
constexpr std::array<std::string_view, 4> driftsOffered{"4:4", "4:4:resting", "4:4:uneven", "4:2.5:uneven"};
/// How many frames further a window offers the guidance to look, from 1.
constexpr std::uint32_t aheadOffered = 2;
constexpr std::string_view noFurther = "0"; ///< The answer of a guidance that looks at the frame predicted, and no further.

/// What a window can change of an experiment, as the options stand: the name of each choice, its
/// answers and the one in force. A choice that the options do not allow is not offered: the scene
/// of a source that is no simulation, the backend of a model that learned nothing.
struct ExperimentChoice {
    std::string id;    ///< "source", "recording", "scene", "cavities", "second", "probe", "arm", "drift", "out", "guide", "ahead", "unseen", "late", "weights", "backend".
    std::string label;
    std::vector<std::pair<std::string, std::string>> answers; ///< The value sent back, and its words. Empty: a button.
    std::string value; ///< The answer in force.
};

/// How far a guidance looks and by what, as an answer: the frames, then the way as `--anticipate-by` names it.
[[nodiscard]] std::string aheadAnswer(std::uint32_t frames, Anticipation by) { return frames == 0 ? std::string{noFurther} : std::format("{}:{}", frames, nameOf(by)); }
/// The same in words.
[[nodiscard]] std::string aheadInWords(std::uint32_t frames, Anticipation by) {
    return frames == 0 ? std::string{"no further than the frame being acquired"} : std::format("{} frame{} further, {}", frames, frames == 1 ? "" : "s", describe(by));
}

/// The drifts across the plane of the image a window offers, as `--out-of-plane` takes them: the cavity, a sphere of 8 mm of
/// radius that pulsates, is cut nearer to its edge, or left for a part of each cycle.
constexpr std::array<std::string_view, 3> outOfPlaneOffered{"6:5", "10:5", "14:5"};

/// How long a command takes to reach the arm, in words.
[[nodiscard]] std::string lateInWords(std::uint32_t frames) {
    return frames == 0 ? std::string{"at once"} : std::format("{} frame{} later", frames, frames == 1 ? "" : "s");
}
/// Those a window offers.
constexpr std::array<std::uint32_t, 5> delaysOffered{0, 1, 2, 4, 8};

/// A drift in the few words an answer has room for.
[[nodiscard]] std::string driftInBrief(const TissueDrift& drift) {
    return std::format("{:g} mm in {:g} s, {}", drift.amplitudeMetres * 1e3, drift.periodSeconds,
                       drift.pace == DriftPace::Regular ? "a regular cycle" : drift.pace == DriftPace::Resting ? "resting on one side" : "no two cycles alike");
}

/// The most files of a folder a window offers in one choice.
constexpr std::size_t mostFilesOffered = 64;

/// The files of a folder a choice offers, by their names, and how many there are to offer.
struct FilesOffered {
    std::vector<std::string> names{};
    std::size_t found{0};
};

/// The extension of a file as this module compares it: in lower case.
[[nodiscard]] std::string extensionOf(const std::filesystem::path& file) {
    std::string extension = file.extension().string();
    std::ranges::transform(extension, extension.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; });
    return extension;
}

/// The files of `folder` with one of these extensions, in the order of their names, `mostFilesOffered` at
/// most and `current` always among them, when it is given. A name that holds what separates the
/// answers of a choice is left out: it could not be sent back whole. Whether a file is what its
/// extension says is found when it is chosen.
[[nodiscard]] FilesOffered filesOffered(const std::filesystem::path& folder, std::span<const std::string_view> extensions, const std::string& current = {}) {
    FilesOffered files;
    const auto offerable = [](const std::string& name) { return !name.empty() && name.find_first_of("=|\t\n") == std::string::npos; };
    std::error_code ignored;
    for (std::filesystem::directory_iterator entry{folder.empty() ? std::filesystem::path{"."} : folder, ignored}, end; !ignored && entry != end; entry.increment(ignored)) {
        const std::string name = entry->path().filename().string();
        std::error_code unread;
        if (std::ranges::contains(extensions, extensionOf(entry->path())) && entry->is_regular_file(unread) && offerable(name)) {
            files.names.push_back(name);
        }
    }
    std::ranges::sort(files.names);
    files.found = files.names.size();
    if (files.names.size() > mostFilesOffered) {
        files.names.resize(mostFilesOffered);
    }
    if (offerable(current) && !std::ranges::contains(files.names, current)) {
        files.names.push_back(current);
        files.found = std::max(files.found, files.names.size());
    }
    return files;
}

[[nodiscard]] FilesOffered filesOffered(const std::filesystem::path& folder, std::string_view extension, const std::string& current = {}) {
    return filesOffered(folder, std::span{&extension, 1}, current);
}

/// How many entries of a folder are looked at to tell which images it holds, and how many of
/// their files are opened for it: a window asks this twice a second.
constexpr std::size_t mostEntriesLookedAt = 256;
constexpr std::size_t mostFilesLookedInto = 4;

/// The source that reads a folder which looks like that of a series: it holds a file named as a DICOM
/// image, or, since these often have no extension, one without any that starts as a DICOM file does;
/// or else files named as PNG images. Whether its images are those of one series is found when it is
/// chosen.
[[nodiscard]] std::optional<SourceKind> seriesIn(const std::filesystem::path& folder) {
    std::optional<SourceKind> found;
    std::error_code ignored;
    std::size_t looked = 0;
    std::size_t opened = 0;
    for (std::filesystem::directory_iterator entry{folder, ignored}, end; !ignored && entry != end && looked < mostEntriesLookedAt; entry.increment(ignored), ++looked) {
        std::error_code unread;
        if (!entry->is_regular_file(unread)) {
            continue;
        }
        if (extensionOf(entry->path()) == ".dcm" || (!entry->path().has_extension() && opened < mostFilesLookedInto && (++opened, hasDicomMark(entry->path())))) {
            return SourceKind::Dicom;
        }
        if (extensionOf(entry->path()) == ".png") {
            found = SourceKind::Png;
        }
    }
    return found;
}

/// What the name of a folder ends with among the answers of a choice: no file has such a name.
constexpr char folderMark = '/';

/// Adds the folders of `folder` that look like a series, by their names with a mark at the end, after the
/// files, `mostFilesOffered` of both at most. Files that are many leave half of the places to the
/// folders, or as many as there are folders; `current`, a file or a folder, always has its own.
void offerSeries(FilesOffered& files, const std::filesystem::path& folder, const std::string& current = {}) {
    std::vector<std::string> names;
    std::error_code ignored;
    for (std::filesystem::directory_iterator entry{folder, ignored}, end; !ignored && entry != end; entry.increment(ignored)) {
        std::error_code unread;
        const std::string name = entry->path().filename().string();
        if (entry->is_directory(unread) && name.find_first_of("=|\t\n") == std::string::npos && (name + folderMark == current || seriesIn(entry->path()).has_value())) {
            names.push_back(name + folderMark);
        }
    }
    std::ranges::sort(names);
    files.found += names.size();
    const std::size_t forFolders = std::min(names.size(), std::max(mostFilesOffered / 2, mostFilesOffered - std::min(files.names.size(), mostFilesOffered)));
    for (std::size_t at = files.names.size(); at > 0 && files.names.size() + forFolders > mostFilesOffered; --at) {
        if (files.names[at - 1] != current) {
            files.names.erase(files.names.begin() + static_cast<std::ptrdiff_t>(at - 1));
        }
    }
    for (std::size_t at = 0; at < names.size(); ++at) {
        if (at < forFolders || names[at] == current) {
            files.names.push_back(std::move(names[at]));
        }
    }
}

/// The files a source of the workshop reads, by their extension. A folder that holds the images of
/// a series is read too, by the source of these images.
constexpr std::array<std::string_view, 5> sourceExtensions{".wbrec", ".nii", ".mha", ".dcm", ".png"};

[[nodiscard]] std::optional<SourceKind> sourceOf(const std::filesystem::path& file) {
    std::error_code ignored;
    if (std::filesystem::is_directory(file, ignored)) {
        return seriesIn(file).value_or(SourceKind::Dicom); // which refuses a folder that holds no image it knows
    }
    const std::string extension = extensionOf(file);
    return extension == ".wbrec" ? std::optional{SourceKind::Replay}
           : extension == ".nii" ? std::optional{SourceKind::Nifti}
           : extension == ".mha" ? std::optional{SourceKind::MetaImage}
           : extension == ".dcm" ? std::optional{SourceKind::Dicom}
           : extension == ".png" ? std::optional{SourceKind::Png}
                                 : std::nullopt;
}

/// Whether a session makes its frames, and reads no file.
[[nodiscard]] bool makesItsFrames(const Options& options) { return options.source == SourceKind::Synthetic || options.source == SourceKind::Simulated; }

/// The label of a choice among files: it says when some are not offered.
[[nodiscard]] std::string labelledWithCount(std::string_view label, const FilesOffered& files) {
    return files.found > files.names.size() ? std::format("{} ({} of the {} of the folder)", label, files.names.size(), files.found) : std::string{label};
}

/// The weights files a window offers: those of the folder the session's weights are in, the one in
/// force among them. None when the session was given none.
[[nodiscard]] FilesOffered weightsBeside(const std::filesystem::path& weights) {
    return weights.empty() ? FilesOffered{} : filesOffered(weights.parent_path(), ".safetensors", weights.filename().string());
}

/// The answer of the choice of a recording that is the file the window was opened on, when it is
/// not of the folder: no file that is offered has this name, which does not end as they do.
constexpr std::string_view asOpenedOn = "as opened";
/// The answer that stands for the plan an experiment holds, as who computes its model.
constexpr std::string_view byItsPlan = "plan";
/// And the one that stands for the backends its bricks are each computed by.
constexpr std::string_view brickByBrick = "bricks";

/// A path without what a folder can be written with at its end: "series/" is the folder "series".
[[nodiscard]] std::filesystem::path withoutMark(const std::filesystem::path& path) { return path.has_filename() ? path : path.parent_path(); }

/// The name a file, or the folder of a series, has among the answers of the choice of a file.
[[nodiscard]] std::string answerOf(const std::filesystem::path& path) {
    std::error_code ignored;
    std::string name = withoutMark(path).filename().string();
    return std::filesystem::is_directory(path, ignored) ? name + folderMark : name;
}

/// Whether a file is of the folder of recordings the window was given.
[[nodiscard]] bool isOfTheRecordings(const Options& options, const std::filesystem::path& given) {
    const std::filesystem::path file = withoutMark(given);
    if (file.empty() || options.recordings.empty()) {
        return false;
    }
    std::error_code ignored;
    return std::filesystem::equivalent(file.has_parent_path() ? file.parent_path() : std::filesystem::path{"."}, options.recordings, ignored);
}

/// Whether a file read as `source` is one the folder offers: it is in it, and its name says that source.
[[nodiscard]] bool isOffered(const Options& options, const std::filesystem::path& file, SourceKind source) { return isOfTheRecordings(options, file) && sourceOf(file) == source; }

/// Whether the session reads a file the folder it was given offers.
[[nodiscard]] bool readsOneOf(const Options& options) { return !makesItsFrames(options) && isOffered(options, options.input, options.source); }

/// An experiment file a window opened: what it holds, and the options it gave.
struct ExperimentOpened {
    std::filesystem::path file{};
    std::vector<std::pair<std::string, std::string>> arguments{}; ///< The experiment, as the command line takes it.
    std::optional<ExperimentMeasured> saved{};                    ///< What it measured when it was saved.
};

/// What the session says of the experiment it opened: how far it is from the frames the file
/// holds the figures of; there, whether it gives the same; and, once something of the session was
/// changed, that nothing is compared any more. `now` is what the session has measured so far.
[[nodiscard]] std::string describeOpened(const ExperimentOpened& opened, const Options& options, const ExperimentMeasured& now) {
    const std::string name = opened.file.filename().string();
    if (experimentArguments(options) != opened.arguments) {
        return std::format("{}: changed since it was opened, and no longer compared", name);
    }
    if (!opened.saved) {
        return std::format("{}: it holds no figure to compare with", name);
    }
    if (now.frames < opened.saved->frames) {
        return std::format("{}: {} of its {} frames run", name, now.frames, opened.saved->frames);
    }
    if (!sameFigures(now, *opened.saved)) {
        return std::format("{}: not the figures it was saved with: {:.6f} over {} frames, where it had {:.6f} over {}", name, now.meanSquaredError, now.frames, opened.saved->meanSquaredError,
                           opened.saved->frames);
    }
    return std::format("{}: the same figures as when it was saved, over {} frames{}", name, now.frames, now.plan == opened.saved->plan ? "" : ", with another plan");
}

[[nodiscard]] std::vector<ExperimentChoice> experimentChoices(const Options& options) {
    std::vector<ExperimentChoice> choices;
    const std::string inForce = !options.recordings.empty() && readsOneOf(options) ? answerOf(options.input) : std::string{};
    FilesOffered recordings;
    if (!options.recordings.empty()) {
        recordings = filesOffered(options.recordings, sourceExtensions, inForce.ends_with(folderMark) ? std::string{} : inForce);
        offerSeries(recordings, options.recordings, inForce);
    }
    const bool generated = makesItsFrames(options);
    if (generated || !options.recordings.empty()) {
        // The two sources that make their frames; and, given a folder, one of the files it holds. A session on another file
        // stays on it when no folder was given.
        ExperimentChoice source{.id = "source", .label = "Source", .answers = {{"synthetic", "Synthetic test pattern"}, {"simulated", "Simulated ultrasound"}}, .value = {}};
        if (!generated) {
            source.answers.emplace_back("replay", options.source == SourceKind::Camera ? "A camera" : "A file");
        }
        source.value = options.source == SourceKind::Synthetic ? "synthetic" : options.source == SourceKind::Simulated ? "simulated" : "replay";
        choices.push_back(std::move(source));
        const bool apart = !options.openedOn.file.empty() && !isOffered(options, options.openedOn.file, options.openedOn.source);
        if (!options.recordings.empty() && (apart || !recordings.names.empty())) {
            const bool ofTheFolder = readsOneOf(options);
            const bool asOpened = apart && !generated && options.input == options.openedOn.file && options.source == options.openedOn.source;
            ExperimentChoice recording{.id = "recording", .label = labelledWithCount("File", recordings), .answers = {}, .value = ofTheFolder ? inForce : asOpened ? std::string{asOpenedOn} : std::string{}};
            if (!ofTheFolder && !asOpened) {
                recording.answers.emplace_back("", generated ? "none" : "another file");
            }
            if (apart) {
                recording.answers.emplace_back(std::string{asOpenedOn}, "the one the window was opened on");
            }
            for (const std::string& name : recordings.names) {
                recording.answers.emplace_back(name, name.ends_with(folderMark) ? std::format("{} (a series of images)", name) : name);
            }
            choices.push_back(std::move(recording));
        }
    }
    // What a file does not say of itself, its reader has to be told, and the window says what it was told: a volume or an image of PNG says
    // neither what produced it nor whether it is of the world, an image of DICOM only the first.
    if (needsModality(options.source)) {
        choices.push_back({.id = "modality",
                           .label = "Produced by",
                           .answers = {{"unknown", "not said"}, {"ultrasound", "ultrasound"}, {"radiograph", "a radiograph"}, {"ct", "computed tomography"}, {"mr", "magnetic resonance"}},
                           .value = options.modality == Modality::Ultrasound           ? "ultrasound"
                                    : options.modality == Modality::Radiograph         ? "radiograph"
                                    : options.modality == Modality::ComputedTomography ? "ct"
                                    : options.modality == Modality::MagneticResonance  ? "mr"
                                                                                       : "unknown"});
    }
    if (readsImages(options.source)) {
        choices.push_back({.id = "origin",
                           .label = "Its data is",
                           .answers = {{"real", "real"}, {"synthetic", "synthetic"}, {"simulated", "simulated"}},
                           .value = options.origin == Provenance::Synthetic ? "synthetic" : options.origin == Provenance::Simulated ? "simulated" : "real"});
    }
    if (options.source == SourceKind::Simulated && !options.robot) {
        ExperimentChoice scene{.id = "scene", .label = "Scene", .answers = {}, .value = std::to_string(options.scene)};
        for (std::size_t number = 0; number < scenesOffered; ++number) {
            scene.answers.emplace_back(std::to_string(number), number == 0 ? std::string{"0, the scene of ADR-016"} : std::to_string(number));
        }
        if (options.scene >= scenesOffered) {
            scene.answers.emplace_back(std::to_string(options.scene), std::format("{}, as the command line asked", options.scene));
        }
        choices.push_back(std::move(scene));
        choices.push_back({.id = "cavities",
                           .label = "Cavities",
                           .answers = {{"1", "one, which pulsates"}, {"2", "two"}, {"3", "three"}, {"4", "four"}},
                           .value = std::to_string(options.cavities)});
        if (options.cavities > 1) {
            choices.push_back({.id = "second", .label = options.secondPulsates ? "Keep the second cavity from pulsating" : "Let the second cavity pulsate", .answers = {}, .value = {}});
        }
        choices.push_back({.id = "probe", .label = options.probeSweep ? "Keep the probe still" : "Sweep the probe", .answers = {}, .value = {}});
    }
    if (options.source == SourceKind::Simulated) {
        choices.push_back({.id = "arm", .label = options.robot ? "Take the simulated arm away" : "Let the simulated arm hold the probe", .answers = {}, .value = {}});
        if (options.robot) {
            ExperimentChoice drift{.id = "drift", .label = "The tissue drifts", .answers = {}, .value = asAsked(options.drift)};
            for (const std::string_view name : driftsOffered) {
                drift.answers.emplace_back(name, driftInBrief(driftNamed(name).value_or(TissueDrift{})));
            }
            if (!std::ranges::contains(drift.answers, drift.value, [](const auto& answer) { return answer.first; })) {
                drift.answers.emplace_back(drift.value, std::format("{}, as the command line asked", driftInBrief(options.drift)));
            }
            choices.push_back(std::move(drift));
            if (options.cavities == 1) {
                ExperimentChoice out{.id = "out", .label = "Out of the image plane", .answers = {{"none", "it stays in it"}}, .value = options.outOfPlane ? asAsked(*options.outOfPlane) : "none"};
                for (const std::string_view name : outOfPlaneOffered) {
                    out.answers.emplace_back(name, driftInBrief(driftNamed(name).value_or(TissueDrift{})));
                }
                if (!std::ranges::contains(out.answers, out.value, [](const auto& answer) { return answer.first; })) {
                    out.answers.emplace_back(out.value, std::format("{}, as the command line asked", driftInBrief(*options.outOfPlane)));
                }
                choices.push_back(std::move(out));
            }
            choices.push_back({.id = "guide",
                               .label = "Guided by",
                               .answers = {{"predicted", "the frame predicted"}, {"observed", "the frame just acquired"}, {"none", "nothing"}},
                               .value = options.guide == GuideKind::Predicted ? "predicted" : options.guide == GuideKind::Observed ? "observed" : "none"});
            if (options.guide == GuideKind::Predicted) { // only a guide that looks at a prediction looks further
                ExperimentChoice ahead{.id = "ahead", .label = "Looking", .answers = {{std::string{noFurther}, aheadInWords(0, options.anticipateBy)}}, .value = aheadAnswer(options.anticipate, options.anticipateBy)};
                for (std::uint32_t frames = 1; frames <= aheadOffered; ++frames) {
                    for (const Anticipation by : {Anticipation::GoesOn, Anticipation::Stays, Anticipation::Tracks, Anticipation::Learns}) {
                        ahead.answers.emplace_back(aheadAnswer(frames, by), aheadInWords(frames, by));
                    }
                }
                if (!std::ranges::contains(ahead.answers, ahead.value, [](const auto& answer) { return answer.first; })) {
                    ahead.answers.emplace_back(ahead.value, aheadInWords(options.anticipate, options.anticipateBy));
                }
                choices.push_back(std::move(ahead));
            }
            if (options.anticipate != 0 && options.anticipateBy == Anticipation::Learns) { // the only guide that knows how the cavity moves
                choices.push_back({.id = "unseen",
                                   .label = "While no cavity is found",
                                   .answers = {{"waits", "the arm waits"}, {"goes", "it goes on by what was learned"}},
                                   .value = options.goOnUnseen ? "goes" : "waits"});
            }
            if (options.guide != GuideKind::None) { // an arm that is not guided is given no command
                ExperimentChoice late{.id = "late", .label = "A command reaches the arm", .answers = {}, .value = std::to_string(options.commandDelay)};
                for (const std::uint32_t frames : delaysOffered) {
                    late.answers.emplace_back(std::to_string(frames), lateInWords(frames));
                }
                if (!std::ranges::contains(delaysOffered, options.commandDelay)) {
                    late.answers.emplace_back(late.value, std::format("{}, as the command line asked", lateInWords(options.commandDelay)));
                }
                choices.push_back(std::move(late));
            }
        }
    }
    if (const FilesOffered files = weightsBeside(options.weights); !files.names.empty()) {
        ExperimentChoice weights{.id = "weights", .label = labelledWithCount("Weights", files), .answers = {}, .value = options.weights.filename().string()};
        for (const std::string& name : files.names) {
            weights.answers.emplace_back(name, name);
        }
        choices.push_back(std::move(weights));
    }
    if (options.model == ModelKind::Learned) {
        ExperimentChoice backend{.id = "backend",
                           .label = "Computed by",
                           .answers = {{"fastest", "the fastest, by measuring a step"},
                                       {"vulkan", "a card (Vulkan)"},
                                       {"avx2", "the processor (AVX2)"},
                                       {"reference", "the processor (reference)"},
                                       {"half", "the processor, in 16-bit floats"},
                                       {"vulkan-half", "a card, in 16-bit floats (Vulkan)"}},
                           .value = std::string{nameOf(options.backend)}};
        if (options.planned()) {
            backend.answers.emplace(backend.answers.begin(), std::string{byItsPlan}, "the plan it holds");
            backend.value = byItsPlan;
        }
        if (options.bricks) {
            backend.answers.emplace(backend.answers.begin(), std::string{brickByBrick}, "a backend for each brick");
            backend.value = brickByBrick;
        }
        choices.push_back(std::move(backend));
    }
    return choices;
}

/// The words of who computes a brick, in the order they are offered.
constexpr std::array<std::pair<std::string_view, std::string_view>, 5> brickAnswers{{{"vulkan", "a card (Vulkan)"},
                                                                                     {"avx2", "the processor (AVX2)"},
                                                                                     {"reference", "the processor (reference)"},
                                                                                     {"half", "the processor, in 16-bit floats"},
                                                                                     {"vulkan-half", "a card, in 16-bit floats (Vulkan)"}}};

/// What the view of a model offers: a backend for each of its bricks, with the one in force.
[[nodiscard]] std::vector<ExperimentChoice> brickChoices(const BricksPlaced& placed) {
    constexpr std::array<std::pair<std::string_view, std::string_view>, 3> bricks{{{"encoder", "Encoder on"}, {"predictor", "Predictor on"}, {"decoder", "Decoder on"}}};
    std::vector<ExperimentChoice> choices;
    for (std::size_t brick = 0; brick < bricks.size(); ++brick) {
        ExperimentChoice choice{.id = std::string{bricks[brick].first}, .label = std::string{bricks[brick].second}, .answers = {}, .value = std::string{nameOf(placed.on[brick])}};
        for (const auto& [value, words] : brickAnswers) {
            choice.answers.emplace_back(value, words);
        }
        choices.push_back(std::move(choice));
    }
    return choices;
}

/// The options once a brick is put on another backend, the others staying where they are: `id` and
/// `value` as `brickChoices` gives them. A plan does not hold any more and is let go. Bricks that
/// are all on one backend again are a model computed by that backend.
[[nodiscard]] Result<Options> placedIn(Options options, BricksPlaced placed, std::string_view id, std::string_view value) {
    const std::vector<ExperimentChoice> offered = brickChoices(placed);
    const auto brick = std::ranges::find(offered, id, &ExperimentChoice::id);
    const auto on = std::ranges::contains(brickAnswers, value, [](const auto& answer) { return answer.first; }) ? backendNamed(value) : std::nullopt;
    if (options.model != ModelKind::Learned || brick == offered.end()) {
        return fail(ErrorCode::InvalidArgument, std::format("this model has no brick '{}' to place", id));
    }
    if (!on) {
        return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a backend to compute a brick with", value));
    }
    placed.on[static_cast<std::size_t>(brick - offered.begin())] = *on;
    options.withoutPlan();
    const bool byOne = std::ranges::all_of(placed.on, [&](BackendKind kind) { return kind == placed.on[0]; });
    options.backend = byOne ? placed.on[0] : BackendKind::Fastest;
    options.bricks = byOne ? std::nullopt : std::optional{placed.on};
    if (std::ranges::none_of(placed.on, computesOnACard)) {
        options.adapter.reset(); // an adapter is named for a card only
    } else if (placed.accelerator) {
        options.adapter = placed.accelerator; // the bricks that stay on the card stay on that one
    }
    return options;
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
    // What only the simulated source has goes with it.
    const auto withoutSimulation = [&] {
        const Options plain;
        options.scene = plain.scene;
        options.cavities = plain.cavities;
        options.secondPulsates = plain.secondPulsates;
        options.pulsation = plain.pulsation;
        options.probeSweep = plain.probeSweep;
        options.robot = plain.robot;
        options.guide = plain.guide;
        options.anticipate = plain.anticipate;
        options.anticipateBy = plain.anticipateBy;
        options.commandDelay = plain.commandDelay;
        options.drift = plain.drift;
        options.outOfPlane = plain.outOfPlane;
    };
    // What was said of a file is said of that file only.
    const auto withoutFile = [&] {
        const Options plain;
        options.input.clear();
        options.modality = plain.modality;
        options.origin = plain.origin;
        options.window = plain.window;
    };
    if (id == "source") {
        if (value != "replay") { // a recording is chosen by its name; the one in force is started again
            options.source = value == "synthetic" ? SourceKind::Synthetic : SourceKind::Simulated;
            withoutFile();
        }
        if (options.source == SourceKind::Synthetic) {
            withoutSimulation();
        }
        // Shifted persistence is the predictor of a probe that moves: none does over a test pattern, nor over the scene that is just taken.
        if (options.model == ModelKind::Shift && options.source != SourceKind::Replay && !options.probeSweep && !options.robot) {
            options.model = ModelKind::Persistence;
        }
    } else if (id == "recording") {
        if (value.empty()) {
            return fail(ErrorCode::InvalidArgument, "no file was chosen");
        }
        withoutSimulation();
        withoutFile();
        // The file the window was opened on comes back with what was said of it, whether the folder offers it or not.
        if (value == asOpenedOn || (value == answerOf(options.openedOn.file) && isOffered(options, options.openedOn.file, options.openedOn.source))) {
            options.source = options.openedOn.source;
            options.input = options.openedOn.file;
            options.modality = options.openedOn.modality;
            options.origin = options.openedOn.origin;
            options.window = options.openedOn.window;
        } else {
            options.input = options.recordings / (value.ends_with(folderMark) ? value.substr(0, value.size() - 1) : value);
            options.source = sourceOf(options.input).value_or(SourceKind::Replay);
        }
        // A volume and an image say nothing of a probe that moves: shifted persistence is the predictor of a source that does.
        if (options.model == ModelKind::Shift && options.source != SourceKind::Replay) {
            options.model = ModelKind::Persistence;
        }
    } else if (id == "modality") {
        options.modality = value == "ultrasound"   ? Modality::Ultrasound
                           : value == "radiograph" ? Modality::Radiograph
                           : value == "ct"         ? Modality::ComputedTomography
                           : value == "mr"         ? Modality::MagneticResonance
                                                   : Modality::Unknown;
    } else if (id == "origin") {
        options.origin = value == "synthetic" ? Provenance::Synthetic : value == "simulated" ? Provenance::Simulated : Provenance::Real;
    } else if (id == "arm") {
        const Options plain;
        options.robot = !options.robot;
        options.guide = plain.guide;
        options.anticipate = plain.anticipate;
        options.anticipateBy = plain.anticipateBy;
        options.commandDelay = plain.commandDelay;
        options.drift = plain.drift;
        options.outOfPlane = plain.outOfPlane;
        // The arm holds the probe over the scene of ADR-007, with one cavity: it moves the probe itself.
        options.scene = plain.scene;
        options.cavities = plain.cavities;
        options.secondPulsates = plain.secondPulsates;
        options.pulsation = plain.pulsation;
        options.probeSweep = plain.probeSweep;
        if (!options.robot && options.model == ModelKind::Shift) {
            options.model = ModelKind::Persistence;
        }
    } else if (id == "guide") {
        options.guide = value == "predicted" ? GuideKind::Predicted : value == "observed" ? GuideKind::Observed : GuideKind::None;
        if (options.guide != GuideKind::Predicted) {
            options.anticipate = 0; // only a guide that looks at a prediction looks further ahead
            options.anticipateBy = Options{}.anticipateBy;
        }
        if (options.guide == GuideKind::None) {
            options.commandDelay = 0;
        }
    } else if (id == "unseen") {
        options.goOnUnseen = value == "goes";
    } else if (id == "late") {
        options.commandDelay = 0;
        std::from_chars(value.data(), value.data() + value.size(), options.commandDelay); // one of the answers offered, which are numbers
    } else if (id == "drift") {
        const auto drift = driftNamed(value);
        if (!drift) {
            return std::unexpected(drift.error());
        }
        options.drift = *drift;
    } else if (id == "out") {
        options.outOfPlane.reset();
        if (value != "none") {
            const auto drift = outOfPlaneNamed(value);
            if (!drift) {
                return std::unexpected(drift.error());
            }
            options.outOfPlane = *drift;
        }
    } else if (id == "ahead") {
        const std::size_t colon = value.find(':');
        std::uint32_t frames = 0;
        std::from_chars(value.data(), value.data() + std::min(colon, value.size()), frames); // one of the answers offered, which begin with a number
        options.anticipate = frames;
        options.anticipateBy = Options{}.anticipateBy;
        if (colon != std::string_view::npos) {
            const auto by = anticipationNamed(value.substr(colon + 1));
            if (!by) {
                return std::unexpected(by.error());
            }
            options.anticipateBy = *by;
        }
    } else if (id == "weights") {
        const std::filesystem::path before = std::exchange(options.weights, options.weights.has_parent_path() ? options.weights.parent_path() / value : std::filesystem::path{value});
        if (options.weights != before) {
            options.withoutPlan(); // a plan is made for its weights
        }
        options.model = ModelKind::Learned; // weights are chosen to be computed with
    } else if (id == "scene") {
        std::uint64_t number = 0;
        if (std::from_chars(value.data(), value.data() + value.size(), number).ec != std::errc{}) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' is not the number of a scene", value));
        }
        options.scene = number;
        options.pulsation.reset(); // a pulsation given for another scene is not this scene's
    } else if (id == "cavities") {
        options.cavities = static_cast<std::size_t>(value[0] - '0'); // one of the answers offered, which are digits
        options.secondPulsates = options.secondPulsates && options.cavities > 1;
    } else if (id == "second") {
        options.secondPulsates = !options.secondPulsates;
    } else if (id == "probe") {
        options.probeSweep = options.probeSweep ? std::optional<std::pair<double, double>>{} : std::optional{sweepOffered};
        // Shifted persistence is the predictor of a probe that moves: over one that stays still it is plain persistence.
        if (!options.probeSweep && options.model == ModelKind::Shift) {
            options.model = ModelKind::Persistence;
        }
    } else if (value != byItsPlan && value != brickByBrick) {
        options.withoutPlan(); // a backend is asked for in its place
        options.bricks.reset();
        options.backend = backendNamed(value).value_or(BackendKind::Fastest);
        if (!computesOnACard(options.backend)) {
            options.adapter.reset(); // an adapter is named for a card only
        }
    }
    if (options.anticipate == 0 || options.anticipateBy != Anticipation::Learns) {
        options.goOnUnseen = false; // whatever was changed, only a guide that learns goes on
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
        source += options.robot           ? std::format("\n\nits probe is held by the simulated arm; the tissue {}{}{}", describe(options.drift),
                                                        options.outOfPlane ? std::format(", and across the plane of the image it {}", describe(*options.outOfPlane)) : std::string{},
                                                        options.commandDelay == 0 ? std::string{} : std::format("; a command reaches the arm {}", lateInWords(options.commandDelay)))
                  : options.probeSweep    ? std::format("\n\nits probe is swept {:g} mm to each side in {:g} s", options.probeSweep->first * 1e3, options.probeSweep->second)
                                          : std::string{"\n\nits probe stays still"};
    }
    box(0, ExperimentColours::source, std::move(source));
    std::string computed;
    for (const auto part : std::views::split(std::string_view{with.engine}, '\n')) {
        if (const std::string_view line{part}; line.starts_with("engine ")) {
            computed += (computed.empty() ? "" : "; ") + std::string{line.substr(line.find_first_not_of(' ', 6))}; // one line for each brick of a model that is shared out
        }
    }
    box(1, ExperimentColours::model,
        std::format("the model\n{}\n\n{}", model,
                    computed.empty() ? std::string{"a rule written in the code: nothing is learned, and no backend computes it"} : std::format("computed by {}{}", options.bricks ? "" : "the ", computed)));
    box(2, ExperimentColours::outputs,
        std::format("what the session gives\nthe error of each prediction, scored before the model observes the frame{}",
                    with.robot.empty() ? std::string{} : std::format("\n\nand the place of the simulated arm, guided by the frames: nothing real is moved ({})", with.robot)));
    return drawing;
}

} // namespace worldbolt::app
