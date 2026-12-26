// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: a published set of images brought into the workshop as recordings (ADR-020; roadmap,
//       D1). The workshop fetches nothing: someone fetched the files, with whatever tool they
//       trust, and a manifest says which set they are of, at which version, under which licence
//       as its publisher stated it, and the SHA-256 each file must have. The files are checked
//       against it, all of them, before anything is written; then each sequence becomes a
//       recording whose stream names its set, its version and its licence, and an index says, for
//       each recording, what it was made from and what was lost on the way.
//
// Layout of a manifest: text, UTF-8, one line for each thing, its fields separated by tabs.
//
//   WBDATASET 1
//   n  <name>       the name of the set, as its publisher gives it
//   v  <version>    its version: a tag, a commit, a date, as its publisher gives it
//   u  <address>    where it was fetched from
//   l  <licence>    its licence, as its publisher stated it on the day it was read: quoted, not interpreted
//   c  <limits>     what that licence limits, words separated by commas (attribution, non-commercial,
//                   share-alike, research-only) or "none", as whoever writes the manifest read it.
//                   This line may be missing: the licence is then one to read, wherever it is said
//   r  <day>        the day that statement was read
//   o  <origin>     what its data is: real, simulated or synthetic
//   p  <tool>  <delay>  <12 numbers>
//                   the calibration of the probe of a tracked set, as its publisher gives it (ADR-019,
//                   point 9): the tool the tracker follows, how many seconds after a frame its pose was
//                   taken, and three rows of four, where a pixel (column, row, 0, 1) is in the frame of the
//                   tool, in millimetres. This line may be missing: no recording then tells its probe
//   i  <column>  <row>  <width>  <height>
//                   the part of each image that is brought in, in pixels. This line may be missing: the
//                   whole of each is
//   s  png          the PNG images of one folder of the set are the frames of one sequence, in the order
//                   the manifest names them. Without this line it names no PNG image: images that do not
//                   follow each other are not a sequence, and only who writes the manifest knows
//   f  <path>  <sha256>  <modality>
//                   a file of the set, by its path under the folder the set was fetched to, the
//                   SHA-256 it must have, and what kind of image it holds
//   z  <count>      the last line: how many lines come before it
//
// A manifest is treated as untrusted: every line is bounded, a path may not leave the folder, and
// the count of the last line must hold, so that a manifest cut short is not a shorter set.
//
// What is read is what the workshop reads: MetaImage sequences, compressed or not (ADR-019), and
// sequences of PNG images of greys (ADR-023). A
// reader keeps no element about a patient; whoever imports a set of acquired images answers for
// the right to hold it, and no recording is ever committed.

export module worldbolt.app.dataset;

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.metaimage;
import worldbolt.sources.png;
import worldbolt.recording;
import worldbolt.terms;
import worldbolt.compute.sha256;

export namespace worldbolt::app {

/// A file of a set: where it is under the folder of the set, the digest it must have, and what
/// kind of image it holds.
struct DatasetFile {
    std::string path;
    std::string sha256;
    Modality modality{Modality::Unknown};

    bool operator==(const DatasetFile&) const = default;
};

/// A published set, as a manifest states it.
struct Dataset {
    std::string name;
    std::string version;
    std::string address;
    std::string licence; ///< As its publisher stated it: quoted, not interpreted.
    std::string limits{}; ///< What it limits, as whoever wrote the manifest read it. Empty: not stated.
    std::string read;    ///< The day that statement was read.
    Provenance origin{Provenance::Real};
    std::optional<ProbeCalibration> calibration{}; ///< Of the probe of a tracked set. Absent: its recordings do not tell their probe.
    std::optional<ImageRegion> region{}; ///< The part of each image that is brought in. Absent: the whole of each.
    bool pngSeries{false}; ///< The PNG images of one folder are the frames of one sequence, in the order of `files`.
    std::vector<DatasetFile> files;

    bool operator==(const Dataset&) const = default;
};

constexpr std::string_view datasetSignature = "WBDATASET 1";
constexpr std::size_t longestDatasetLine = 1024;
constexpr std::size_t mostDatasetFiles = 100000;
/// The longest a name, a version, a licence and a file name may be, so that a stream can say all
/// four in the 256 bytes a recording keeps of its name.
constexpr std::size_t longestSetWord = 40;

/// The origin of a word of a manifest: real, simulated or synthetic. Nothing for another.
[[nodiscard]] std::optional<Provenance> originOf(std::string_view word) {
    return word == "real"        ? std::optional{Provenance::Real}
           : word == "simulated" ? std::optional{Provenance::Simulated}
           : word == "synthetic" ? std::optional{Provenance::Synthetic}
                                 : std::nullopt;
}

/// The modality of a word of a manifest, as the workshop names it.
[[nodiscard]] std::optional<Modality> modalityOf(std::string_view word) {
    for (const Modality each : {Modality::Unknown, Modality::Ultrasound, Modality::MagneticResonance, Modality::ComputedTomography}) {
        if (toString(each) == word) {
            return each;
        }
    }
    return std::nullopt;
}

/// What one recording is made from: a MetaImage file, or the PNG images of one folder.
struct DatasetSequence {
    std::string path;      ///< Of the file, or of the folder, in the set.
    std::string recording; ///< The name of the recording made of it, without its extension.
    std::vector<DatasetFile> files;
    bool images{false}; ///< PNG images, a frame each.
};

/// The sequences of a set, in the order of its files: each file is one, but the PNG images of one folder, which are one
/// together, named by its path with a dash between the folders. Refused: a PNG image of a set that does not say they
/// are sequences, one that is in no folder of the set, which would give the sequence its name, a name longer than a stream
/// can say, and images of one folder that are not all of one modality.
[[nodiscard]] Result<std::vector<DatasetSequence>> sequencesOf(const Dataset& set) {
    std::vector<DatasetSequence> sequences;
    std::map<std::string, std::size_t> folders;
    for (const DatasetFile& file : set.files) {
        const std::filesystem::path path = std::filesystem::path{file.path}.lexically_normal();
        if (!PngSource::named(path)) {
            sequences.push_back({.path = file.path, .recording = path.stem().string(), .files = {file}, .images = false});
            continue;
        }
        if (!set.pngSeries) {
            return fail(ErrorCode::Format, std::format("'{}' is an image, and the manifest does not say that the PNG images of a folder are the frames of a sequence", file.path));
        }
        const std::string folder = path.parent_path().generic_string();
        std::string name = folder;
        std::ranges::replace(name, '/', '-');
        if (folder.empty() || name.size() > longestSetWord) {
            return fail(ErrorCode::Format, std::format("'{}' is not in a folder of the set whose path, of at most {} bytes, can name its sequence", file.path, longestSetWord));
        }
        const auto [at, first] = folders.emplace(folder, sequences.size());
        if (first) {
            sequences.push_back({.path = folder, .recording = std::move(name), .files = {}, .images = true});
        }
        DatasetSequence& sequence = sequences[at->second];
        if (!sequence.files.empty() && sequence.files.front().modality != file.modality) {
            return fail(ErrorCode::Format, std::format("the images of '{}' are not all of one modality", folder));
        }
        sequence.files.push_back(file);
    }
    return sequences;
}

/// The name the stream of a recording made from a sequence of a set bears.
[[nodiscard]] std::string streamNameOf(const Dataset& set, const DatasetSequence& sequence) {
    return std::format("{} {}, {}; licence as stated: {}; frames as stored (orientation and spacing not applied)", set.name, set.version,
                       sequence.images ? sequence.recording : std::filesystem::path{sequence.path}.filename().string(), set.licence);
}

/// A sequence of a set, opened under the folder `from`. Its MetaImage reader when it is one, which alone knows of a probe.
struct OpenedSequence {
    std::unique_ptr<Source> source;
    const MetaImageSource* tracked{nullptr};
    std::pair<double, double> window{};
};
[[nodiscard]] Result<OpenedSequence> openSequence(const Dataset& set, const DatasetSequence& sequence, const std::filesystem::path& from) {
    if (sequence.images) {
        std::vector<std::filesystem::path> images;
        for (const DatasetFile& file : sequence.files) {
            images.push_back(from / file.path);
        }
        auto source = PngSource::openSeries(std::move(images), "PNG images", {.modality = sequence.files.front().modality, .origin = set.origin, .window = std::nullopt, .region = set.region});
        if (!source) {
            return std::unexpected(source.error());
        }
        const auto window = (*source)->window();
        return OpenedSequence{.source = std::move(*source), .tracked = nullptr, .window = window};
    }
    auto source = MetaImageSource::open(from / sequence.path, {.modality = sequence.files.front().modality, .origin = set.origin, .window = std::nullopt, .calibration = set.calibration, .region = set.region});
    if (!source) {
        return std::unexpected(source.error());
    }
    const MetaImageSource* const tracked = source->get();
    const auto window = tracked->window();
    return OpenedSequence{.source = std::move(*source), .tracked = tracked, .window = window};
}

/// The terms of the data of a set, as each of its recordings states them (ADR-022).
[[nodiscard]] std::map<std::string, std::string, std::less<>> termEntriesOf(const Dataset& set) {
    std::map<std::string, std::string, std::less<>> entries{{"licence", set.licence}, {"licence_from", std::format("{} {}", set.name, set.version)}, {"licence_read", set.read}};
    if (!set.limits.empty()) {
        entries["licence_limits"] = set.limits;
    }
    return entries;
}

/// The calibration of a probe in fourteen fields: the tool, the delay in seconds, and the twelve numbers that place a pixel.
[[nodiscard]] Result<ProbeCalibration> calibrationOf(std::span<const std::string_view> fields) {
    ProbeCalibration calibration;
    const auto number = [](std::string_view text, double& into) {
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), into);
        return error == std::errc{} && end == text.data() + text.size() && std::isfinite(into);
    };
    bool whole = fields.size() == 14 && !fields[0].empty() && fields[0].size() <= longestSetWord && number(fields[1], calibration.delaySeconds);
    for (std::size_t i = 0; whole && i < calibration.pixelToTool.size(); ++i) {
        whole = number(fields[i + 2], calibration.pixelToTool[i]);
    }
    if (!whole) {
        return fail(ErrorCode::Format, "the calibration of a probe is its tool, a delay in seconds and twelve numbers, three rows of four");
    }
    calibration.tool = std::string{fields[0]};
    return calibration;
}

/// A part of an image in four fields: its first column, its first row, its width and its height.
[[nodiscard]] Result<ImageRegion> regionOf(std::span<const std::string_view> fields) {
    std::array<std::uint32_t, 4> numbers{};
    bool whole = fields.size() == numbers.size();
    for (std::size_t i = 0; whole && i < numbers.size(); ++i) {
        const auto [end, error] = std::from_chars(fields[i].data(), fields[i].data() + fields[i].size(), numbers[i]);
        whole = error == std::errc{} && end == fields[i].data() + fields[i].size();
    }
    const ImageRegion region{.column = numbers[0], .row = numbers[1], .geometry = {numbers[2], numbers[3]}};
    if (!whole || !region.geometry.valid()) {
        return fail(ErrorCode::Format, "a part of an image is its first column, its first row, its width and its height, in pixels");
    }
    return region;
}

/// A manifest as text.
[[nodiscard]] std::string encodeDataset(const Dataset& set) {
    std::string text = std::format("{}\nn\t{}\nv\t{}\nu\t{}\nl\t{}\n{}r\t{}\no\t{}\n", datasetSignature, set.name, set.version, set.address, set.licence,
                                   set.limits.empty() ? "" : std::format("c\t{}\n", set.limits), set.read, toString(set.origin));
    if (set.calibration) {
        text += std::format("p\t{}\t{}", set.calibration->tool, set.calibration->delaySeconds);
        for (const double number : set.calibration->pixelToTool) {
            text += std::format("\t{}", number);
        }
        text += '\n';
    }
    if (set.region) {
        text += std::format("i\t{}\t{}\t{}\t{}\n", set.region->column, set.region->row, set.region->geometry.width, set.region->geometry.height);
    }
    if (set.pngSeries) {
        text += "s\tpng\n";
    }
    for (const DatasetFile& file : set.files) {
        text += std::format("f\t{}\t{}\t{}\n", file.path, file.sha256, toString(file.modality));
    }
    text += std::format("z\t{}\n", 7 + (set.limits.empty() ? 0U : 1U) + (set.calibration ? 1U : 0U) + (set.region ? 1U : 0U) + (set.pngSeries ? 1U : 0U) + set.files.size());
    return text;
}

/// The set a manifest states, or why it is not one.
[[nodiscard]] Result<Dataset> parseDataset(std::string_view text) {
    Dataset set;
    std::size_t lines = 0;
    std::set<char> said;
    bool ended = false;
    std::set<std::string> paths;
    while (!text.empty()) {
        const std::size_t end = text.find('\n');
        if (end == std::string_view::npos) {
            return fail(ErrorCode::Format, "the manifest of a set is cut short: its last line has no end");
        }
        const std::string_view line = text.substr(0, end);
        text.remove_prefix(end + 1);
        if (line.size() > longestDatasetLine) {
            return fail(ErrorCode::Format, std::format("line {} of the manifest is longer than {} bytes", lines + 1, longestDatasetLine));
        }
        if (ended) {
            return fail(ErrorCode::Format, "the manifest of a set goes on after its last line");
        }
        if (lines == 0) {
            if (line != datasetSignature) {
                return fail(ErrorCode::Format, "this is not the manifest of a set of the workshop, version 1");
            }
            ++lines;
            continue;
        }
        std::vector<std::string_view> fields;
        for (const auto part : std::views::split(line, '\t')) {
            fields.emplace_back(part);
        }
        const std::string_view kind = fields.empty() ? std::string_view{} : fields[0];
        const auto word = [&](std::string_view what, std::string& into, std::size_t longest) -> Result<void> {
            if (fields.size() != 2 || fields[1].empty() || fields[1].size() > longest) {
                return fail(ErrorCode::Format, std::format("line {} of the manifest: {} is one field of 1 to {} bytes", lines + 1, what, longest));
            }
            if (!said.insert(kind[0]).second) {
                return fail(ErrorCode::Format, std::format("line {} of the manifest says {} a second time", lines + 1, what));
            }
            into = std::string{fields[1]};
            return {};
        };
        Result<void> read{};
        if (kind == "n") {
            read = word("the name of the set", set.name, longestSetWord);
        } else if (kind == "v") {
            read = word("its version", set.version, longestSetWord);
        } else if (kind == "u") {
            read = word("where it was fetched from", set.address, 512);
        } else if (kind == "l") {
            read = word("its licence", set.licence, longestSetWord);
        } else if (kind == "c") {
            read = word("what its licence limits", set.limits, longestTerm);
        } else if (kind == "r") {
            read = word("the day its licence was read", set.read, 32);
        } else if (kind == "o") {
            std::string origin;
            read = word("the origin of its data", origin, 16);
            if (read) {
                const auto known = originOf(origin);
                if (!known) {
                    return fail(ErrorCode::Format, std::format("line {} of the manifest: '{}' is not real, simulated or synthetic", lines + 1, origin));
                }
                set.origin = *known;
            }
        } else if (kind == "p") {
            auto calibration = calibrationOf(std::span{fields}.subspan(1));
            if (!calibration) {
                return fail(ErrorCode::Format, std::format("line {} of the manifest: {}", lines + 1, calibration.error().message));
            }
            if (!said.insert('p').second) {
                return fail(ErrorCode::Format, std::format("line {} of the manifest gives the calibration of the probe a second time", lines + 1));
            }
            set.calibration = std::move(*calibration);
        } else if (kind == "i") {
            const auto region = regionOf(std::span{fields}.subspan(1));
            if (!region) {
                return fail(ErrorCode::Format, std::format("line {} of the manifest: {}", lines + 1, region.error().message));
            }
            if (!said.insert('i').second) {
                return fail(ErrorCode::Format, std::format("line {} of the manifest gives the part of the images a second time", lines + 1));
            }
            set.region = *region;
        } else if (kind == "s") {
            std::string format;
            read = word("the format of its sequences of images", format, 8);
            if (read && format != "png") {
                return fail(ErrorCode::Format, std::format("line {} of the manifest: '{}' is not a format whose images make a sequence here: png", lines + 1, format));
            }
            set.pngSeries = true;
        } else if (kind == "f") {
            if (fields.size() != 4) {
                return fail(ErrorCode::Format, std::format("line {} of the manifest: a file is its path, its SHA-256 and its modality", lines + 1));
            }
            const std::filesystem::path path{fields[1]};
            // A path of the set stays in the folder of the set.
            if (fields[1].empty() || path.is_absolute() || std::ranges::any_of(path, [](const std::filesystem::path& part) { return part == ".."; }) ||
                path.filename().string().size() > longestSetWord) {
                return fail(ErrorCode::Format, std::format("line {} of the manifest: '{}' is not a path inside the folder of the set, with a name of at most {} bytes",
                                                           lines + 1, fields[1], longestSetWord));
            }
            if (fields[2].size() != 64 || !std::ranges::all_of(fields[2], [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); })) {
                return fail(ErrorCode::Format, std::format("line {} of the manifest: the SHA-256 of a file is 64 digits, 0 to 9 and a to f", lines + 1));
            }
            const std::optional<Modality> modality = modalityOf(fields[3]);
            if (!modality) {
                return fail(ErrorCode::Format, std::format("line {} of the manifest: '{}' is not a modality the workshop names", lines + 1, fields[3]));
            }
            if (!paths.insert(path.lexically_normal().string()).second) {
                return fail(ErrorCode::Format, std::format("line {} of the manifest names '{}' a second time", lines + 1, fields[1]));
            }
            if (set.files.size() == mostDatasetFiles) {
                return fail(ErrorCode::Format, std::format("the manifest names more than {} files", mostDatasetFiles));
            }
            set.files.push_back({.path = std::string{fields[1]}, .sha256 = std::string{fields[2]}, .modality = *modality});
        } else if (kind == "z") {
            std::size_t count = 0;
            if (fields.size() != 2 || std::from_chars(fields[1].data(), fields[1].data() + fields[1].size(), count).ec != std::errc{} || count != lines) {
                return fail(ErrorCode::Format, "the manifest of a set does not hold the lines it says it holds");
            }
            ended = true;
        } else {
            return fail(ErrorCode::Format, std::format("line {} of the manifest is not one of its kinds", lines + 1));
        }
        if (!read) {
            return std::unexpected(read.error());
        }
        ++lines;
    }
    if (!ended) {
        return fail(ErrorCode::Format, "the manifest of a set is cut short: it has no last line");
    }
    for (const auto& [letter, what] : {std::pair{'n', "the name of the set"}, std::pair{'v', "its version"}, std::pair{'u', "where it was fetched from"},
                                       std::pair{'l', "its licence"}, std::pair{'r', "the day its licence was read"}, std::pair{'o', "the origin of its data"}}) {
        if (!said.contains(letter)) {
            return fail(ErrorCode::Format, std::format("the manifest of a set does not say {}", what));
        }
    }
    if (const auto terms = termsOf(termEntriesOf(set)); !terms) {
        return fail(ErrorCode::Format, std::format("the manifest of a set: {}", terms.error().message));
    }
    if (set.files.empty()) {
        return fail(ErrorCode::Format, "the manifest of a set names no file");
    }
    if (const auto sequences = sequencesOf(set); !sequences) {
        return fail(ErrorCode::Format, std::format("the manifest of a set: {}", sequences.error().message));
    }
    if (set.origin == Provenance::Replayed) {
        return fail(ErrorCode::Format, "the origin of a set cannot be 'replayed'");
    }
    return set;
}

[[nodiscard]] Result<Dataset> readDataset(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return fail(ErrorCode::Io, std::format("cannot open '{}'", path.string()));
    }
    std::string text;
    std::array<char, 65536> piece{};
    while (file && text.size() <= (mostDatasetFiles + 8) * (longestDatasetLine + 1)) {
        file.read(piece.data(), static_cast<std::streamsize>(piece.size()));
        text.append(piece.data(), static_cast<std::size_t>(file.gcount()));
    }
    auto set = parseDataset(text);
    if (!set) {
        return fail(set.error().code, std::format("'{}': {}", path.string(), set.error().message));
    }
    return set;
}

/// The SHA-256 of a file, hashed a megabyte at a time, or nothing when it cannot be read.
[[nodiscard]] std::optional<std::string> digestOf(const std::filesystem::path& path) {
    std::error_code ignored;
    std::ifstream file{path, std::ios::binary};
    if (!std::filesystem::is_regular_file(path, ignored) || !file) {
        return std::nullopt;
    }
    compute::Sha256 hashed;
    std::vector<char> piece(std::size_t{1} << 20);
    while (file) {
        file.read(piece.data(), static_cast<std::streamsize>(piece.size()));
        hashed.add(std::span{reinterpret_cast<const std::uint8_t*>(piece.data()), static_cast<std::size_t>(file.gcount())});
    }
    return file.bad() ? std::nullopt : std::optional{hashed.digest()};
}

/// A manifest written from the files of a folder: the set it states, and what it left out.
struct Described {
    Dataset set;
    std::vector<std::string> left; ///< Files under the folder that the manifest does not name, by their paths there.
};

/// Writes at `manifest` the manifest of the set `stated`, whose files are the MetaImage sequences under `from`, and the PNG
/// images when it states that those of a folder are a sequence: each with its SHA-256, in the order of their paths, the numbers in them compared as numbers, all of `modality`. What the set is, its version and its licence, is what
/// whoever writes it states: the folder says none of it. A file or a folder whose name begins with a dot is left out, as are
/// links and files of other formats, and each is given back. A sequence the reader cannot read, or two that would
/// make one recording, stop it: the import would refuse them. Nothing is written over.
[[nodiscard]] Result<Described> writeManifest(Dataset stated, Modality modality, const std::filesystem::path& from, const std::filesystem::path& manifest) {
    std::error_code error;
    Described described;
    std::vector<std::string> paths;
    for (auto entry = std::filesystem::recursive_directory_iterator{from, error}; !error && entry != std::filesystem::recursive_directory_iterator{}; entry.increment(error)) {
        const std::string name = entry->path().filename().string();
        const std::string path = entry->path().lexically_relative(from).generic_string();
        std::error_code asked;
        const auto kind = entry->symlink_status(asked).type();
        if (asked) {
            return fail(ErrorCode::Io, std::format("'{}' cannot be read: {}", entry->path().string(), asked.message()));
        }
        if (kind == std::filesystem::file_type::directory) {
            if (name.starts_with('.')) {
                entry.disable_recursion_pending();
                described.left.push_back(path + "/");
            }
        } else if (kind == std::filesystem::file_type::regular && !name.starts_with('.') && (entry->path().extension() == ".mha" || (stated.pngSeries && PngSource::named(entry->path())))) {
            if (paths.size() == mostDatasetFiles) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' holds more than {} files, which is the most a manifest names", from.string(), mostDatasetFiles));
            }
            paths.push_back(path);
        } else {
            described.left.push_back(path);
        }
    }
    if (error) {
        return fail(ErrorCode::Io, std::format("'{}' cannot be read as a folder: {}", from.string(), error.message()));
    }
    if (paths.empty()) {
        return fail(ErrorCode::InvalidArgument, std::format("'{}' holds no MetaImage sequence (.mha){}: there is no set to describe", from.string(), stated.pngSeries ? " and no PNG image" : ""));
    }
    std::ranges::sort(paths, comesBefore);
    std::ranges::sort(described.left);
    // The words first: hashing a set takes minutes, and a word that is refused is known at once.
    stated.files = {{.path = "any.mha", .sha256 = std::string(64, '0'), .modality = modality}};
    if (const auto read = parseDataset(encodeDataset(stated)); !read || *read != stated) {
        return fail(ErrorCode::InvalidArgument, read ? std::string{"a word of the manifest holds what a manifest cannot"} : read.error().message);
    }
    stated.files.clear();
    for (const std::string& path : paths) {
        stated.files.push_back({.path = path, .sha256 = std::string(64, '0'), .modality = modality});
    }
    const auto sequences = sequencesOf(stated);
    if (!sequences) {
        return fail(ErrorCode::InvalidArgument, sequences.error().message);
    }
    std::map<std::string, std::string> recordings;
    for (const DatasetSequence& sequence : *sequences) {
        const auto [other, first] = recordings.emplace(sequence.recording, sequence.path);
        if (!first) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' and '{}' would make one recording: the set cannot be imported as it is", other->second, sequence.path));
        }
    }
    for (const DatasetSequence& sequence : *sequences) {
        const auto opened = openSequence(stated, sequence, from);
        std::optional<Error> refusal = opened ? std::nullopt : std::optional{opened.error()};
        // What the pixels of an image are is known when it is decoded: one of a colour among a hundred stops the import.
        for (std::size_t image = 0; !refusal && sequence.images && image < sequence.files.size(); ++image) {
            if (const auto frame = opened->source->next(); !frame) {
                refusal = frame.error();
            }
        }
        if (refusal) {
            return fail(refusal->code, std::format("{}. No manifest is written: the import would stop there", refusal->message));
        }
    }
    for (DatasetFile& file : stated.files) {
        const auto digest = digestOf(from / file.path);
        if (!digest) {
            return fail(ErrorCode::Io, std::format("'{}' cannot be read", (from / file.path).string()));
        }
        file.sha256 = *digest;
    }
    const std::string text = encodeDataset(stated);
    if (const auto read = parseDataset(text); !read || *read != stated) {
        return fail(ErrorCode::InvalidArgument, read ? std::string{"the path of a file holds what a manifest cannot"} : read.error().message);
    }
    std::ofstream written{manifest, std::ios::binary | std::ios::noreplace};
    if (!written) {
        return fail(ErrorCode::Io, std::format("cannot create '{}': its folder must exist, and a manifest is not written over", manifest.string()));
    }
    written << text;
    written.close();
    if (!written) {
        std::filesystem::remove(manifest, error);
        return fail(ErrorCode::Io, std::format("cannot write '{}'", manifest.string()));
    }
    described.set = std::move(stated);
    return described;
}

/// A recording made from a file of a set.
struct Imported {
    std::filesystem::path recording;
    std::string sha256;         ///< Of the recording.
    std::string source;         ///< The path of the file it was made from, in the set, or of the folder of its images.
    std::string sourceSha256;   ///< Of that file; of the SHA-256 of the images, one a line, when it was made from several.
    std::size_t images{0};      ///< How many images it was made from. 0: it was made from one file.
    std::uint64_t frames{0};
    FrameGeometry geometry{};
    std::pair<double, double> window{}; ///< The values of the file shown as black and as white.
    std::optional<ProbeTravel> travel{}; ///< How far the probe went between two frames. Absent: the recording does not tell its probe.
    std::uint64_t left{0};               ///< Frames of the file the recording does not hold: outside the longest stretch the tracker followed, or whose pose was not taken.
};

/// The name of the index of a set that was imported, in the folder its recordings are in: the
/// name and the version of the set, with whatever is not a letter, a digit, a space, a dot, a
/// dash or an underscore replaced, so that a name is never a path.
[[nodiscard]] std::string indexNameOf(const Dataset& set) {
    std::string name = std::format("{} {}", set.name, set.version);
    for (char& character : name) {
        const bool kept = (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') || (character >= '0' && character <= '9') || character == ' ' ||
                          character == '.' || character == '-' || character == '_';
        if (!kept) {
            character = '_';
        }
    }
    if (name.starts_with('.')) {
        name[0] = '_';
    }
    return name + ".imported";
}

/// Brings a set into the workshop: checks every file of `set` under `from` against its digest,
/// all of them before anything is written; then makes of each sequence a recording in `into`, named as
/// its file or the folder of its images, and writes an index beside them. Nothing is written over: a recording or an index
/// that exists stops the import before it writes anything. What was done is said in `out`.
[[nodiscard]] Result<std::vector<Imported>> importDataset(const Dataset& set, const std::filesystem::path& from, const std::filesystem::path& into, std::ostream& out) {
    std::error_code ignored;
    // 1. Every file is in the folder of the set, links followed, and is the one the manifest states, or nothing is done.
    const std::filesystem::path folder = std::filesystem::canonical(from, ignored);
    if (ignored) {
        return fail(ErrorCode::Io, std::format("'{}' is not a folder that can be read: nothing is imported", from.string()));
    }
    for (const DatasetFile& file : set.files) {
        const std::filesystem::path path = from / file.path;
        const std::filesystem::path resolved = std::filesystem::weakly_canonical(path, ignored);
        const std::filesystem::path inside = resolved.lexically_relative(folder);
        if (ignored || inside.empty() || *inside.begin() == "..") {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' is not in the folder of the set once its links are followed: nothing is imported", path.string()));
        }
        const auto digest = digestOf(path);
        if (!digest) {
            return fail(ErrorCode::Io, std::format("'{}' cannot be read: the set is not whole, and nothing is imported", path.string()));
        }
        if (*digest != file.sha256) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' is not the file the manifest states: its SHA-256 is {}, and the manifest says {}. Nothing is imported",
                                                                path.string(), *digest, file.sha256));
        }
    }
    const auto sequences = sequencesOf(set);
    if (!sequences) {
        return fail(ErrorCode::InvalidArgument, std::format("{}: nothing is imported", sequences.error().message));
    }
    // 2. Nothing that exists is written over, and two sequences of the set do not make one recording.
    const std::filesystem::path index = into / indexNameOf(set);
    std::set<std::filesystem::path> made;
    for (const DatasetSequence& sequence : *sequences) {
        const std::filesystem::path recording = into / (sequence.recording + ".wbrec");
        if (!made.insert(recording).second) {
            return fail(ErrorCode::InvalidArgument, std::format("two sequences of the set would make '{}': nothing is imported", recording.string()));
        }
        if (std::filesystem::exists(recording, ignored)) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' exists: a recording is not written over, and nothing is imported", recording.string()));
        }
    }
    if (std::filesystem::exists(index, ignored)) {
        return fail(ErrorCode::InvalidArgument, std::format("'{}' exists: this set at this version was imported here already", index.string()));
    }
    std::filesystem::create_directories(into, ignored);
    // 3. Each sequence becomes a recording, whose stream names its set.
    std::vector<Imported> imported;
    std::string done;
    const auto undo = [&] {
        for (const Imported& each : imported) {
            std::filesystem::remove(each.recording, ignored);
        }
    };
    for (const DatasetSequence& sequence : *sequences) {
        const std::filesystem::path recording = into / (sequence.recording + ".wbrec");
        // A recording is removed on failure only once this import has created it: what is at its name before that is
        // someone else's.
        bool created = false;
        const auto failed = [&](const Error& error) {
            if (created) {
                std::filesystem::remove(recording, ignored);
            }
            undo();
            return fail(error.code, std::format("'{}': {}. Nothing of the set is kept", (from / sequence.path).string(), error.message));
        };
        const auto opened = openSequence(set, sequence, from);
        if (!opened) {
            return failed(opened.error());
        }
        const MetaImageSource* const tracked = opened->tracked != nullptr && opened->tracked->carriesActions() ? opened->tracked : nullptr;
        StreamDescription described = opened->source->description();
        described.name = streamNameOf(set, sequence);
        described.terms = termEntriesOf(set);
        // The file is created only if nothing has its name, and written through the very file that was created: a file
        // or a link that appeared since the check above is neither written over nor written through.
        auto writer = RecordingWriter::create(recording, described, tracked != nullptr, true);
        if (!writer) {
            return failed(writer.error()); // it created nothing that stays: there is nothing of this file to remove
        }
        created = true;
        std::uint64_t frames = 0;
        while (true) {
            auto frame = opened->source->next();
            if (!frame) {
                if (frame.error().code != ErrorCode::EndOfStream) {
                    return failed(frame.error());
                }
                break;
            }
            const auto action = tracked != nullptr ? tracked->actionOfLast() : std::optional<Action>{};
            if (const auto written = writer->write(*frame, action ? &*action : nullptr); !written) {
                return failed(written.error());
            }
            ++frames;
        }
        if (const auto closed = writer->close(); !closed) {
            return failed(closed.error());
        }
        // Each file is hashed again once it was read: what the recording holds is of the bytes the manifest states only
        // if they were those bytes before and after.
        compute::Sha256 images;
        for (const DatasetFile& file : sequence.files) {
            if (const auto after = digestOf(from / file.path); !after || *after != file.sha256) {
                return failed(Error{ErrorCode::InvalidArgument, "it changed while it was imported: its recording would not be of the file the manifest states"});
            }
            const std::string line = file.sha256 + "\n";
            images.add(std::span{reinterpret_cast<const std::uint8_t*>(line.data()), line.size()});
        }
        const auto digest = digestOf(recording);
        if (!digest) {
            return failed(Error{ErrorCode::Io, "its recording cannot be read back"});
        }
        imported.push_back({.recording = recording,
                            .sha256 = *digest,
                            .source = sequence.path,
                            .sourceSha256 = sequence.images ? images.digest() : sequence.files.front().sha256,
                            .images = sequence.images ? sequence.files.size() : 0,
                            .frames = frames,
                            .geometry = described.geometry,
                            .window = opened->window,
                            .travel = tracked != nullptr ? std::optional{tracked->travel()} : std::nullopt,
                            .left = opened->tracked != nullptr ? opened->tracked->framesWithoutPose() : 0});
        // Said once the whole set is kept, and not before: a later file can still undo this one.
        done += std::format("imported    {}: {} frames of {} x {}, from {}\n", recording.filename().string(), frames, described.geometry.width, described.geometry.height,
                            sequence.path);
    }
    // 4. The index: for each recording, what it was made from and what was lost on the way.
    std::string text = std::format("The set \"{}\", version {}, imported as recordings of the workshop.\n"
                                   "Fetched from: {}\n"
                                   "Licence, as its publisher stated it, read on {}: {}\n"
                                   "What it limits, as the manifest states: {}\n"
                                   "Its data is {}. The workshop quotes the licence and does not interpret it: whoever uses these recordings answers for it.\n"
                                   "A recording is never committed.\n\n"
                                   "What was lost on the way, for every recording: the orientation and the spacing of the images are not applied, and what the\n"
                                   "file says of them is not kept; the values of a file are brought between 0 and 1, over its smallest and its largest value,\n"
                                   "given below, and kept as 32-bit floats; no other element of the file is kept.\n{}{}{}\n",
                                   set.name, set.version, set.address, set.read, set.licence, set.limits.empty() ? "not stated: read the licence" : set.limits, toString(set.origin),
                                   set.pngSeries ? "The PNG images of one folder are the frames of one sequence, as the manifest states, in its order; their values are brought\n"
                                                   "between 0 and 1 over what their format can hold, given below too. When they were taken is not known: the times of the\n"
                                                   "recording are ranks.\n"
                                                 : "",
                                   set.region ? std::format("Of each image, only {} x {} pixels from column {}, row {}, are kept. The smallest and the largest value are still those of the whole file.\n",
                                                            set.region->geometry.width, set.region->geometry.height, set.region->column, set.region->row)
                                              : std::string{},
                                   set.calibration ? std::format("Each frame carries how far the probe went along the rows of its image since the frame before, from the poses of '{}' {} s after\n"
                                                                 "each frame and the calibration of the manifest. What it went in depth and out of the plane of the image, given below as a mean\n"
                                                                 "between two frames, and how it turned are not kept.\n",
                                                                 set.calibration->tool, set.calibration->delaySeconds)
                                                   : std::string{});
    for (const Imported& each : imported) {
        text += std::format("{}\n  sha256 {}\n  {} frames of {} x {}\n  made from {}{}\n  sha256 {}{}\n  values {} to {} shown as black to white\n", each.recording.filename().string(),
                            each.sha256, each.frames, each.geometry.width, each.geometry.height, each.source,
                            each.images != 0 ? std::format(", {} PNG images", each.images) : "", each.sourceSha256, each.images != 0 ? ", of the SHA-256 of these images, one a line" : "", each.window.first, each.window.second);
        if (each.travel) {
            text += std::format("  the probe went {:.3f} mm across, {:.3f} mm in depth and {:.3f} mm out of the plane, on average, between two frames\n", each.travel->across * 1e3,
                                each.travel->inDepth * 1e3, each.travel->outOfPlane * 1e3);
        }
        if (each.left != 0) {
            text += std::format("  {} frames of the file are left out: their pose was not taken at that delay, or the tracker lost the probe there or between them and the others\n", each.left);
        }
    }
    std::ofstream written{index, std::ios::binary | std::ios::noreplace};
    if (!written) {
        // It was not created by this import, which created nothing there: it is left as it is.
        undo();
        return fail(ErrorCode::Io, std::format("cannot create '{}': it may have appeared during the import, and is not written over. Nothing of the set is kept", index.string()));
    }
    written << text;
    written.close();
    if (!written) {
        std::filesystem::remove(index, ignored); // what this import created, and could not write whole
        undo();
        return fail(ErrorCode::Io, std::format("cannot write '{}': nothing of the set is kept", index.string()));
    }
    out << done;
    out << std::format("index       {}: {} recordings of \"{}\" {}, licence as stated: {}\n", index.string(), imported.size(), set.name, set.version, set.licence);
    if (const auto terms = termsOf(termEntriesOf(set)); terms && *terms) {
        out << std::format("limits      {}\n", describeLimits(**terms));
    }
    return imported;
}

constexpr std::string_view dataUsage =
    "Usage: worldbolt-data MANIFEST --from FOLDER --into FOLDER\n"
    "       worldbolt-data --describe MANIFEST --from FOLDER --name NAME --set-version VERSION\n"
    "                      --address URL --licence LICENCE --licence-read DAY --origin ORIGIN\n"
    "                      --modality MODALITY [--limits WORDS] [--probe CALIBRATION]\n"
    "                      [--region REGION] [--series png]\n"
    "\n"
    "Brings a published set of images into the workshop as recordings. The workshop fetches\n"
    "nothing: FOLDER holds the files as they were fetched, and MANIFEST says which set they are of,\n"
    "its version, its licence as its publisher stated it, and the SHA-256 of each file. Every file\n"
    "is checked before anything is written; a file that is not the one the manifest states stops\n"
    "the import. Each sequence becomes a recording whose stream names its set, and an index says\n"
    "what each recording was made from. Nothing is written over. Each recording keeps the licence\n"
    "of the set and what it limits, and weights trained on it state them.\n"
    "\n"
    "  --from FOLDER       where the files of the set are\n"
    "  --into FOLDER       where the recordings and their index go\n"
    "  --describe MANIFEST write the manifest of the MetaImage sequences (.mha) that are under FOLDER, each\n"
    "                      with its SHA-256. What the set is, is what you state: the workshop quotes the\n"
    "                      licence, as its publisher states it, and does not interpret it\n"
    "  --name, --set-version, --address, --licence, --licence-read\n"
    "                      the name of the set, its version, where it was fetched from, its licence, and\n"
    "                      the day that was read, such as 2026-12-26\n"
    "  --origin ORIGIN     what its data is: real, simulated or synthetic\n"
    "  --modality MODALITY what its images are: ultrasound, \"magnetic resonance\",\n"
    "                      \"computed tomography\" or unknown\n"
    "  --limits WORDS      what the licence limits, as you read it: attribution, non-commercial, share-alike,\n"
    "                      research-only, separated by commas, or none. Left out: said to be unread\n"
    "  --probe CALIBRATION the calibration of the probe of a tracked set, as its publisher gives it: the tool\n"
    "                      its tracker follows, the seconds from a frame to its pose, and twelve numbers,\n"
    "                      three rows of four, that take a pixel (column, row, 0, 1) to the frame of the\n"
    "                      tool, in millimetres; in one argument. The recordings then tell their probe\n"
    "  --region REGION     the part of each image to bring in: its first column, its first row, its width\n"
    "                      and its height in pixels, in one argument, such as \"256 200 128 128\"\n"
    "  --series png        the PNG images of each folder are the frames of one sequence, in the order of\n"
    "                      their names, the numbers in them compared as numbers: you state it. Without it\n"
    "                      PNG images are left out. Greys only\n"
    "  --digest FILE...    print the SHA-256 of files, to write a manifest with\n"
    "  --help              print this text\n"
    "\n"
    "A research workshop: not a medical device. Whoever imports acquired images answers for the\n"
    "right to hold them. A recording is never committed.\n";

} // namespace worldbolt::app
