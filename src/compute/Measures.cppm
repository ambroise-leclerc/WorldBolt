// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.measures
// Role: the measures of the links of a machine, kept from one run to the next (ADR-012; roadmap,
//       E2). A link was measured at every start and forgotten. A measure is now kept with the
//       identity of what was measured: the machine as its system and its drivers show it, the
//       link, and how it was measured. It is used again while that identity is the same, and made
//       again when it is not: another card, another driver, another size or number of passes.
//
// A measure that is kept is still a measure, with its day: whoever shows it says when it was
// made. What was not measured stays unknown; nothing here estimates.
//
// The file is a cache, in the user's cache folder. Layout: text, a line for each thing, its
// fields separated by tabs.
//
//   WBMEASURES 1
//   k  <key>  <when>  <from>  <to>  <parallel>  <verified>   a link: the digest of its identity,
//                                                            the day it was measured, its two
//                                                            ends, the transfers made at once, and
//                                                            whether what arrived was compared
//   l  <threads>                                             the link above was measured while
//                                                            that many other threads computed the
//                                                            load of the workshop (`Busy`).
//                                                            Without this line it was at rest
//   m  <bytes>  <passes>  <median>  <percentile 95>          one size of the link above, its
//                                                            times in seconds
//   z  <links>                                               the last line: how many links the
//                                                            file holds. A file without it was
//                                                            cut short
//
// A file that is not sound is not believed: nothing is taken from it, the reason is kept, and
// the measures are made again.

module;

#include <unistd.h>

export module worldbolt.compute.measures;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.machine;
import worldbolt.compute.sha256;

namespace worldbolt::compute {

constexpr std::string_view measuresSignature = "WBMEASURES 1";
constexpr std::size_t longestMeasuresLine = 4096;
constexpr std::size_t mostKeptLinks = 4096;
constexpr std::size_t mostSizesOfALink = 64;
constexpr std::size_t mostKeptAtRest = 64; ///< Past this many links, those a run did not use are not written again.

[[nodiscard]] std::string onOneMeasuresLine(std::string_view text) {
    std::string result{text.substr(0, 512)};
    for (char& character : result) {
        if (static_cast<unsigned char>(character) < 0x20) {
            character = ' ';
        }
    }
    return result;
}

} // namespace worldbolt::compute

export namespace worldbolt::compute {

/// What tells one start of the system from another, as the system gives it: on Linux, the
/// identifier the kernel draws when it starts. Empty when the system gives none.
[[nodiscard]] std::string startOfTheSystem() {
    std::ifstream file{"/proc/sys/kernel/random/boot_id"};
    std::string identifier;
    std::getline(file, identifier);
    const bool sound = identifier.size() >= 16 && identifier.size() <= 64 &&
                       std::ranges::all_of(identifier, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || c == '-'; });
    return sound ? identifier : std::string{};
}

/// What identifies a machine for the measures made on it: its processor and its memory, each
/// adapter as each driver shows it, with the version the driver states, and the start of the
/// system the measures were made under (`sinceStart`, as `startOfTheSystem` gives it). What the
/// inventory cannot see, memory of the same size in other slots, a card moved, another kernel or
/// firmware, cannot change without the system being started again: a measure is kept until then.
/// A text, so that what changed can be read when a measure is made again.
[[nodiscard]] std::string describeForMeasures(const Machine& machine, std::string_view sinceStart) {
    const Inventory& inventory = machine.inventory;
    std::string text = std::format("system started: {}\n", sinceStart);
    text += std::format("processor: {}, {} logical processors\n", inventory.processor.name, inventory.processor.logicalProcessors);
    for (const VectorUnit& unit : inventory.processor.vectorUnits) {
        text += std::format("vector unit: {}, {} bits\n", unit.name, unit.bits);
    }
    text += std::format("memory: {} bytes\n", inventory.memory.totalBytes);
    for (const AdapterView& view : machine.views) {
        text += std::format("adapter: {} | {} | {} | {:04x}:{:04x} | kind {} | {}\n", view.name, view.driver, view.driverInfo, view.vendorId, view.deviceId,
                            static_cast<int>(view.kind), view.address ? toString(*view.address) : std::string{"no address"});
    }
    return text;
}

/// The key of a measure: the digest of the machine, of the link and of how it is measured. With
/// `busyThreads`, it is measured while that many threads compute the load of the workshop: a
/// measure under a load is none of the link at rest, nor of the link under another.
[[nodiscard]] std::string measureKey(std::string_view machine, std::string_view link, std::span<const std::uint64_t> sizes, std::uint32_t passes,
                                     std::uint32_t parallel = 1, std::uint32_t busyThreads = 0) {
    std::string text = std::format("{}\nlink: {}\npasses: {}, {} at a time\n", machine, link, passes, parallel);
    if (busyThreads != 0) {
        text += std::format("while: {} other threads compute, {}\n", busyThreads, Busy::what);
    }
    for (const std::uint64_t size : sizes) {
        text += std::format("size: {}\n", size);
    }
    return sha256(std::span{reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

/// A measure of a link and the day it was made.
struct KeptMeasure {
    std::string when; ///< "2026-12-24 12:40 UTC"
    Link link;
    bool kept{false}; ///< It was made in an earlier run and is used again; false: it was made now.
};

/// The measures kept in a file.
class MeasureStore {
public:
    /// Reads `file`. A file that does not exist is an empty store; one that is not sound gives an
    /// empty store too, and `note` says why.
    explicit MeasureStore(std::filesystem::path file) : file_{std::move(file)} { read(); }

    /// The file of the user's cache: `worldbolt/link-measures` under XDG_CACHE_HOME, or under
    /// `.cache` of the home folder. Empty when neither is known: nothing is then kept.
    [[nodiscard]] static std::filesystem::path defaultFile(std::string_view cacheHome, std::string_view home) {
        if (!cacheHome.empty()) {
            return std::filesystem::path{cacheHome} / "worldbolt" / "link-measures";
        }
        if (!home.empty()) {
            return std::filesystem::path{home} / ".cache" / "worldbolt" / "link-measures";
        }
        return {};
    }

    /// The measure kept under a key, or nothing.
    [[nodiscard]] std::optional<KeptMeasure> find(const std::string& key) const {
        const auto found = kept_.find(key);
        if (found == kept_.end()) {
            return std::nullopt;
        }
        used_.insert(key);
        KeptMeasure measure = found->second;
        measure.kept = true;
        return measure;
    }

    /// Keeps a measure under a key, in the place of the one that was there.
    void keep(const std::string& key, std::string when, Link link) {
        used_.insert(key);
        kept_[key] = KeptMeasure{.when = std::move(when), .link = std::move(link), .kept = false};
    }

    /// Writes the store to its file, whole: to a file beside it first, which then takes its place.
    [[nodiscard]] Result<void> save() const {
        if (file_.empty()) {
            return fail(ErrorCode::InvalidArgument, "no folder is known to keep measures in");
        }
        std::error_code error;
        std::filesystem::create_directories(file_.parent_path(), error);
        std::string text{measuresSignature};
        text += '\n';
        // A cache: past what it is meant to hold, the measures this run neither used nor made go first. They are
        // those of other starts of the system, which no run will ask for again.
        std::size_t written = 0;
        for (const auto& [key, measure] : kept_) {
            if (kept_.size() > mostKeptAtRest && !used_.contains(key)) {
                continue;
            }
            ++written;
            text += std::format("k\t{}\t{}\t{}\t{}\t{}\t{}\n", key, onOneMeasuresLine(measure.when), onOneMeasuresLine(measure.link.from),
                                onOneMeasuresLine(measure.link.to), measure.link.parallelTransfers, measure.link.verified ? 1 : 0);
            if (measure.link.load == Load::WhileComputing) {
                text += std::format("l\t{}\n", measure.link.busyThreads);
            }
            for (const LinkMeasure& size : measure.link.measures) {
                text += std::format("m\t{}\t{}\t{:.17g}\t{:.17g}\n", size.transferBytes, size.passes, size.medianSeconds, size.percentile95Seconds);
            }
        }
        text += std::format("z\t{}\n", written);
        // A file of this writer alone: two programs that save at once do not write in each other's.
        std::filesystem::path beside = file_;
        beside += std::format(".new-{}-{}", ::getpid(), std::chrono::steady_clock::now().time_since_epoch().count());
        {
            std::ofstream out{beside, std::ios::binary | std::ios::trunc};
            out.write(text.data(), static_cast<std::streamsize>(text.size()));
            out.close();
            if (!out) {
                return fail(ErrorCode::Io, std::format("cannot write '{}'", beside.string()));
            }
        }
        std::filesystem::rename(beside, file_, error);
        if (error) {
            const std::string why = error.message();
            std::filesystem::remove(beside, error);
            return fail(ErrorCode::Io, std::format("cannot put '{}' in its place: {}", file_.string(), why));
        }
        return {};
    }

    [[nodiscard]] std::size_t size() const noexcept { return kept_.size(); }
    /// Why nothing was taken from the file, when it was there and not sound. Empty otherwise.
    [[nodiscard]] const std::string& note() const noexcept { return note_; }
    [[nodiscard]] const std::filesystem::path& file() const noexcept { return file_; }

private:
    void read() {
        std::ifstream in{file_, std::ios::binary};
        if (file_.empty() || !in) {
            return;
        }
        std::map<std::string, KeptMeasure> read;
        std::uint64_t number = 0;
        KeptMeasure* last = nullptr;
        bool ended = false;
        const auto refuse = [&](std::string_view what) {
            note_ = std::format("'{}', line {}: {}: its measures are made again", file_.string(), number, what);
            kept_.clear();
        };
        std::vector<char> buffer(longestMeasuresLine + 2);
        for (;;) {
            in.getline(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            if (in.bad()) {
                return refuse("it could not be read to its end");
            }
            if (in.gcount() == 0 && in.eof()) {
                break;
            }
            ++number;
            if (in.fail() && !in.eof()) {
                return refuse("a line longer than this file has");
            }
            const auto taken = static_cast<std::size_t>(in.gcount());
            const std::string_view text{buffer.data(), in.eof() ? taken : taken - 1};
            if (text.contains('\0')) {
                return refuse("a byte of zero");
            }
            if (number == 1) {
                if (text != measuresSignature) {
                    return refuse("not a file of measures of WorldBolt");
                }
                continue;
            }
            if (ended) {
                return refuse("a line after its last");
            }
            std::vector<std::string_view> fields;
            for (const auto field : std::views::split(text, '\t')) {
                fields.emplace_back(field.begin(), field.end());
            }
            const auto whole = [](std::string_view word) -> std::optional<std::uint64_t> {
                std::uint64_t value = 0;
                const auto [end, error] = std::from_chars(word.data(), word.data() + word.size(), value);
                return error == std::errc{} && end == word.data() + word.size() && !word.empty() ? std::optional{value} : std::nullopt;
            };
            const auto seconds = [](std::string_view word) -> std::optional<double> {
                double value = 0.0;
                const auto [end, error] = std::from_chars(word.data(), word.data() + word.size(), value);
                return error == std::errc{} && end == word.data() + word.size() && std::isfinite(value) && value > 0.0 ? std::optional{value} : std::nullopt;
            };
            if (fields.size() == 7 && fields[0] == "k") {
                const auto parallel = whole(fields[5]);
                const bool isAKey = fields[1].size() == 64 && std::ranges::all_of(fields[1], [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
                if (!isAKey || !parallel || *parallel == 0 || *parallel > 4096 || (fields[6] != "0" && fields[6] != "1") || read.size() >= mostKeptLinks) {
                    return refuse("a link that is not what it should be");
                }
                last = &read[std::string{fields[1]}];
                *last = KeptMeasure{.when = std::string{fields[2]},
                                    .link = {.from = std::string{fields[3]},
                                             .to = std::string{fields[4]},
                                             .load = Load::AtRest,
                                             .parallelTransfers = static_cast<std::uint32_t>(*parallel),
                                             .verified = fields[6] == "1",
                                             .measures = {}},
                                    .kept = true};
            } else if (fields.size() == 2 && fields[0] == "l" && last != nullptr && last->link.load == Load::AtRest && last->link.measures.empty()) {
                const auto threads = whole(fields[1]);
                if (!threads || *threads == 0 || *threads > 65536) {
                    return refuse("a load that is not what it should be");
                }
                last->link.load = Load::WhileComputing;
                last->link.busyThreads = static_cast<std::uint32_t>(*threads);
            } else if (fields.size() == 5 && fields[0] == "m" && last != nullptr) {
                const auto bytes = whole(fields[1]);
                const auto passes = whole(fields[2]);
                const auto median = seconds(fields[3]);
                const auto percentile = seconds(fields[4]);
                if (!bytes || !passes || *passes == 0 || *passes > 1'000'000 || !median || !percentile || *percentile < *median ||
                    last->link.measures.size() >= mostSizesOfALink) {
                    return refuse("a measure that is not what it should be");
                }
                last->link.measures.push_back({.transferBytes = *bytes,
                                               .passes = static_cast<std::uint32_t>(*passes),
                                               .medianSeconds = *median,
                                               .percentile95Seconds = *percentile});
            } else if (fields.size() == 2 && fields[0] == "z") {
                const auto links = whole(fields[1]);
                if (!links || *links != read.size()) {
                    return refuse("a count of links that is not that of the file");
                }
                ended = true;
            } else {
                return refuse("a line that says nothing this file says");
            }
        }
        if (number == 0) {
            return refuse("not a file of measures of WorldBolt");
        }
        if (!ended) {
            return refuse("it was cut short");
        }
        if (std::ranges::any_of(read, [](const auto& entry) { return entry.second.link.measures.empty(); })) {
            return refuse("a link with no measure");
        }
        kept_ = std::move(read);
    }

    std::filesystem::path file_;
    std::map<std::string, KeptMeasure> kept_;
    mutable std::set<std::string> used_; ///< The keys this run found or kept.
    std::string note_;
};

/// The day and time, as the measures carry it: "2026-12-24 12:40 UTC".
[[nodiscard]] std::string nowForMeasures() {
    return std::format("{:%Y-%m-%d %H:%M} UTC", std::chrono::floor<std::chrono::minutes>(std::chrono::system_clock::now()));
}

/// The measure of a link: the one kept under `key`, unless there is none, no store, or `again`
/// asks for a new one; otherwise the one `measure` makes now, which is then kept in the store.
/// `measure` gives a `Result<Link>`. A measure that fails keeps nothing, and what was kept stays.
/// A kept measure is used again only when it has a figure for each of `sizes`, and for nothing
/// else: one that misses a size is not the measure that was asked for.
template <typename Measure>
[[nodiscard]] Result<KeptMeasure> keptOrMeasured(MeasureStore* store, const std::string& key, std::span<const std::uint64_t> sizes, bool again, Measure&& measure) {
    if (store != nullptr && !again) {
        if (auto kept = store->find(key); kept && std::ranges::equal(kept->link.measures, sizes, {}, &LinkMeasure::transferBytes)) {
            return std::move(*kept);
        }
    }
    Result<Link> made = measure();
    if (!made) {
        return std::unexpected(made.error());
    }
    KeptMeasure result{.when = nowForMeasures(), .link = std::move(*made), .kept = false};
    if (store != nullptr) {
        store->keep(key, result.when, result.link);
    }
    return result;
}

} // namespace worldbolt::compute
