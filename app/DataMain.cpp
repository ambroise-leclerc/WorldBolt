// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt-data
// Role: the command line that brings a published set into the workshop (worldbolt.app.dataset).

import std;
import worldbolt.core;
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
    std::filesystem::path from;
    std::filesystem::path into;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        if (arguments[i] == "--from" || arguments[i] == "--into") {
            if (i + 1 == arguments.size()) {
                return refused(std::format("{} takes a folder", arguments[i]));
            }
            (arguments[i] == "--from" ? from : into) = arguments[i + 1];
            ++i;
        } else if (arguments[i].starts_with("--")) {
            return refused(std::format("unknown option '{}'", arguments[i]));
        } else if (manifest.empty()) {
            manifest = arguments[i];
        } else {
            return refused("one manifest at a time");
        }
    }
    if (manifest.empty() || from.empty() || into.empty()) {
        return refused("a manifest, --from and --into are needed");
    }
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
