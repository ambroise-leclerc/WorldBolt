// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt-data
// Role: the command line that brings a published set into the workshop (worldbolt.app.dataset).

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.metaimage;
import worldbolt.app.dataset;

int main(int argc, char** argv) {
    using namespace worldbolt;
    const std::vector<std::string_view> arguments{argv + 1, argv + argc};
    const auto refused = [](std::string_view why) {
        std::cerr << "worldbolt-data: " << why << "\n\n" << app::dataUsage;
        return 2;
    };
    if (std::ranges::contains(arguments, std::string_view{"--help"})) {
        std::cout << app::dataUsage;
        return 0;
    }
    if (!arguments.empty() && arguments.front() == "--digest") {
        if (arguments.size() == 1) {
            return refused("--digest takes files");
        }
        for (const std::string_view file : arguments | std::views::drop(1)) {
            const auto digest = app::digestOf(file);
            if (!digest) {
                std::cerr << "worldbolt-data: cannot read '" << file << "'\n";
                return 1;
            }
            std::cout << *digest << "  " << file << '\n';
        }
        return 0;
    }
    std::filesystem::path manifest;
    // Each option, with what was given for it: none is given twice, and none is left without its value.
    std::map<std::string_view, std::string> given;
    static constexpr std::array<std::string_view, 14> known{"--from", "--into", "--describe", "--name", "--set-version", "--address", "--licence", "--licence-read", "--origin", "--modality", "--limits", "--probe", "--region", "--series"};
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        if (std::ranges::contains(known, arguments[i])) {
            if (i + 1 == arguments.size()) {
                return refused(std::format("{} takes a value", arguments[i]));
            }
            if (!given.emplace(arguments[i], arguments[i + 1]).second) {
                return refused(std::format("{} is given twice", arguments[i]));
            }
            ++i;
        } else if (arguments[i].starts_with("--")) {
            return refused(std::format("unknown option '{}'", arguments[i]));
        } else if (manifest.empty()) {
            manifest = arguments[i];
        } else {
            return refused("one manifest at a time");
        }
    }
    if (given.contains("--describe")) {
        if (!manifest.empty() || given.contains("--into")) {
            return refused("--describe writes a manifest and imports nothing: it takes no other manifest, and no --into");
        }
        for (const std::string_view needed : known | std::views::drop(3) | std::views::take(7)) {
            if (!given.contains(needed)) {
                return refused(std::format("--describe needs {}: the files of a set do not say it", needed));
            }
        }
        if (!given.contains("--from")) {
            return refused("--describe needs --from");
        }
        const auto origin = app::originOf(given["--origin"]);
        const auto modality = app::modalityOf(given["--modality"]);
        if (!origin || !modality) {
            return refused(!origin ? std::format("'{}' is not real, simulated or synthetic", given["--origin"]) : std::format("'{}' is not a modality the workshop names", given["--modality"]));
        }
        // The words of an argument that holds several.
        const auto wordsOf = [](std::string_view text) {
            std::vector<std::string_view> words;
            for (const auto word : std::views::split(text, ' ')) {
                if (!word.empty()) {
                    words.emplace_back(word);
                }
            }
            return words;
        };
        if (given.contains("--series") && given["--series"] != "png") {
            return refused(std::format("'{}' is not a format whose images make a sequence here: png", given["--series"]));
        }
        std::optional<ImageRegion> region;
        if (given.contains("--region")) {
            const auto read = app::regionOf(wordsOf(given["--region"]));
            if (!read) {
                return refused(read.error().message);
            }
            region = *read;
        }
        std::optional<ProbeCalibration> calibration;
        if (given.contains("--probe")) {
            auto read = app::calibrationOf(wordsOf(given["--probe"]));
            if (!read) {
                return refused(read.error().message);
            }
            calibration = std::move(*read);
        }
        const auto described = app::writeManifest({.name = given["--name"],
                                                   .version = given["--set-version"],
                                                   .address = given["--address"],
                                                   .licence = given["--licence"],
                                                   .limits = given["--limits"],
                                                   .read = given["--licence-read"],
                                                   .origin = *origin,
                                                   .calibration = calibration,
                                                   .region = region,
                                                   .pngSeries = given.contains("--series"),
                                                   .files = {}},
                                                  *modality, given["--from"], given["--describe"]);
        if (!described) {
            std::cerr << "worldbolt-data: " << toString(described.error().code) << ": " << described.error().message << '\n';
            return 1;
        }
        std::cout << std::format("described   {} files of \"{}\", version {}, in {}\n", described->set.files.size(), described->set.name, described->set.version, given["--describe"]);
        if (!described->left.empty()) {
            std::cout << std::format("left out    {} files or folders: other formats, links, or names that begin with a dot; the first is {}\n", described->left.size(), described->left.front());
        }
        std::cout << "The name, the version, the origin and the licence are what you stated: read them again. The workshop checked none of them.\n";
        return 0;
    }
    if (const auto stray = std::ranges::find_if(given, [](const auto& entry) { return entry.first != "--from" && entry.first != "--into"; }); stray != given.end()) {
        return refused(std::format("{} is only used with --describe", stray->first));
    }
    if (manifest.empty() || !given.contains("--from") || !given.contains("--into")) {
        return refused("a manifest, --from and --into are needed");
    }
    const std::filesystem::path from = given["--from"];
    const std::filesystem::path into = given["--into"];
    const auto set = app::readDataset(manifest);
    if (!set) {
        std::cerr << "worldbolt-data: " << toString(set.error().code) << ": " << set.error().message << '\n';
        return 1;
    }
    std::cout << std::format("set         \"{}\", version {}: {} files, data {}\nlicence     as its publisher stated it, read on {}: {}\n", set->name, set->version,
                             set->files.size(), toString(set->origin), set->read, set->licence);
    if (const auto done = app::importDataset(*set, from, into, std::cout); !done) {
        std::cerr << "worldbolt-data: " << toString(done.error().code) << ": " << done.error().message << '\n';
        return 1;
    }
    std::cout << "A research workshop: not a medical device. A recording is never committed.\n";
    return 0;
}
