// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the machine, as a small view that floats over what a window shows (ADR-017, points 2, 4
//       and 6). Each part has its picture: the source, the processor, host memory, each card, the
//       window, the storage of the weights. Between them, the way of the data of a step: where
//       it enters, where the model is computed, what comes back and what goes to the window; a
//       link as wide as the throughput measured on it; dots while bytes move; and under them the
//       time of a step, part by part, against the time the source allows, with its longest part
//       marked: what limits the speed, when something does.
//
// What is drawn is a fact or says that it is not. A number of the inventory is what the system
// said when the window opened. A throughput is a measure made then, at rest, with the size of
// its transfers and its day; a link that was not measured is drawn thin and says why. What moves,
// where kernels run and what a step takes are what the engine published (worldbolt.events). The
// pictures are pictures, and the dots on a link are drawn for the eye: they are there while
// bytes move, and their speed says nothing.

export module worldbolt.app.machineview;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.host;
import worldbolt.compute.vulkan;
import worldbolt.compute.machine;
import worldbolt.compute.measures;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.shown;

export namespace worldbolt::app {

/// What was found and measured of the machine when a window opened.
struct MachineSurvey {
    compute::Machine machine{};
    /// Copies in host memory, one at a time. Absent: not measured, and `hostCopyNote` says why.
    std::optional<compute::Link> hostCopy{};
    std::string hostCopyNote{};
    /// For each accelerator of the inventory: the two links with host memory, or why there is none.
    std::vector<std::optional<compute::CardLinks>> cards{};
    std::vector<std::string> cardNotes{};
    /// The storage of the weights file, when one was given, and the link from it.
    std::optional<compute::StorageView> storage{};
    std::optional<compute::Link> storageRead{};
    std::string storageNote{};
    std::string when{};    ///< The day and time of the survey: "2026-12-24 12:40 UTC".
    double seconds{0.0}; ///< What the survey took.
    /// When each link was measured, with whether the measure was kept from an earlier run: empty
    /// for a link that has none. A measure that is kept is still a measure, with its day.
    std::string hostCopyWhen{};
    std::vector<std::string> cardWhen{};
    std::size_t measuredNow{0}; ///< Links measured by this survey.
    std::size_t kept{0};        ///< Links whose measure was kept from an earlier run and used again.
    /// The same links between memories, measured while `loadThreads` other threads computed. Absent:
    /// it was not asked, or could not be done, and `loadNote` says why. Kept from one run to the
    /// next as the others are, with its day and the load it was made under.
    std::optional<compute::Link> hostCopyLoaded{};
    std::vector<std::optional<compute::CardLinks>> cardsLoaded{};
    std::uint32_t loadThreads{0};
    std::string loadNote{};
    std::string hostCopyLoadedWhen{};
    std::vector<std::string> cardLoadedWhen{};
    std::size_t loadedNow{0};  ///< Links measured under load by this survey.
    std::size_t loadedKept{0}; ///< Links whose measure under the same load was kept from an earlier run.
};

/// The day of a measure as a view says it.
[[nodiscard]] std::string whenOf(const compute::KeptMeasure& measure) {
    return measure.kept ? std::format("{}, kept from an earlier run", measure.when) : measure.when;
}

/// The two links of a card, which are measured together: both are kept, or both are made again.
/// `measure` gives both, with what the machine was doing already said of them.
struct KeptCardLinks {
    compute::KeptMeasure to;
    compute::KeptMeasure from;
};

[[nodiscard]] Result<KeptCardLinks> keptCardLinks(compute::MeasureStore* store, std::string_view identity, std::string_view card, std::span<const std::uint64_t> sizes, std::uint32_t passes,
                                                  std::uint32_t busyThreads, bool again, const std::function<Result<compute::CardLinks>()>& measure) {
    using namespace worldbolt::compute;
    const std::string toKey = measureKey(identity, std::format("host memory to {}", card), sizes, passes, 1, busyThreads);
    const std::string fromKey = measureKey(identity, std::format("{} to host memory", card), sizes, passes, 1, busyThreads);
    const auto whole = [&](const std::string& key) {
        const auto found = store != nullptr ? store->find(key) : std::nullopt;
        return found && std::ranges::equal(found->link.measures, sizes, {}, &LinkMeasure::transferBytes);
    };
    const bool bothKept = !again && whole(toKey) && whole(fromKey);
    std::optional<Result<CardLinks>> both;
    const auto one = [&](Link CardLinks::*way) -> Result<Link> {
        if (!both) {
            both = measure();
        }
        return *both ? Result<Link>{(**both).*way} : std::unexpected(both->error());
    };
    auto to = keptOrMeasured(store, toKey, sizes, !bothKept, [&] { return one(&CardLinks::toCard); });
    if (!to) {
        return std::unexpected(to.error());
    }
    auto from = keptOrMeasured(store, fromKey, sizes, !bothKept, [&] { return one(&CardLinks::fromCard); });
    if (!from) {
        return std::unexpected(from.error());
    }
    return KeptCardLinks{.to = std::move(*to), .from = std::move(*from)};
}

/// How the measures of a card name it: its number among the accelerators, and its name.
[[nodiscard]] std::string cardOfMeasures(const compute::Machine& machine, std::size_t accelerator) {
    return std::format("accelerator {}, {}", accelerator, machine.inventory.accelerators[accelerator].name);
}

/// Surveys the machine and measures its links, at rest: copies in host memory, transfers between
/// host memory and each card a Vulkan driver shows, and reads of the storage of `weights` when a
/// file is given and a block device is behind it. A link that cannot be measured has its reason.
/// With a store, the measure of a link made on this machine in an earlier run, the same way, is
/// used again instead of being made, unless `again` asks for new ones; what is measured is kept
/// in the store, which is not saved here. Reads of storage are always measured: what a file
/// system keeps in memory changes them from one run to the next.
[[nodiscard]] Result<MachineSurvey> surveyMachineForView(const std::filesystem::path& weights, compute::MeasureStore* kept = nullptr, bool again = false) {
    using namespace worldbolt::compute;
    const auto started = std::chrono::steady_clock::now();
    auto machine = surveyMachine();
    if (!machine) {
        return std::unexpected(machine.error());
    }
    MachineSurvey survey{.machine = std::move(*machine)};
    survey.when = nowForMeasures();
    // A measure is kept until the system is started again. Where the system does not tell one start from another,
    // nothing tells a machine that changed from one that did not: every link is then measured.
    const std::string sinceStart = startOfTheSystem();
    compute::MeasureStore* const store = sinceStart.empty() ? nullptr : kept;
    const std::string identity = describeForMeasures(survey.machine, sinceStart);
    const auto counted = [&](const KeptMeasure& measure) { ++(measure.kept ? survey.kept : survey.measuredNow); };
    const Inventory& inventory = survey.machine.inventory;
    // What a link gives depends on the size of a transfer (ADR-012). The words and the widths of the view are of the largest.
    const std::vector<std::uint64_t> sizes{4ULL << 10, 64ULL << 10, 1ULL << 20, 16ULL << 20};

    HostCopyOptions copies;
    copies.sizes = sizes;
    copies.passes = 5;
    copies.memoryBudget = std::min<std::uint64_t>(inventory.memory.availableBytes.value_or(inventory.memory.totalBytes) / 8, 1ULL << 30);
    if (auto measured = keptOrMeasured(store, measureKey(identity, "copies in host memory", sizes, copies.passes), sizes, again, [&] { return measureHostCopy(copies); });
        measured) {
        counted(*measured);
        survey.hostCopyWhen = whenOf(*measured);
        survey.hostCopy = std::move(measured->link);
    } else {
        survey.hostCopyNote = measured.error().message;
    }

    survey.cards.resize(inventory.accelerators.size());
    survey.cardNotes.resize(inventory.accelerators.size());
    survey.cardWhen.resize(inventory.accelerators.size());
    for (std::size_t i = 0; i < inventory.accelerators.size(); ++i) {
        if (inventory.accelerators[i].kind == AdapterKind::Software) {
            survey.cardNotes[i] = "it computes in host memory: there is no link to measure";
            continue;
        }
        const auto adapter = survey.machine.vulkanAdapterOf(i);
        if (!adapter) {
            survey.cardNotes[i] = "no Vulkan driver shows this card";
            continue;
        }
        CardLinkOptions transfers;
        transfers.sizes = sizes;
        transfers.passes = 5;
        transfers.largestTransfer = sizes.back();
        if (auto links = keptCardLinks(store, identity, cardOfMeasures(survey.machine, i), sizes, transfers.passes, 0, again, [&] { return measureCardLinks(*adapter, transfers); }); links) {
            counted(links->to);
            counted(links->from);
            survey.cardWhen[i] = whenOf(links->to);
            survey.cards[i] = CardLinks{.toCard = std::move(links->to.link), .fromCard = std::move(links->from.link)};
        } else {
            survey.cardNotes[i] = links.error().message;
        }
    }

    if (!weights.empty()) {
        if (auto storage = probeStorage(weights); !storage) {
            survey.storageNote = storage.error().message;
        } else {
            survey.storage = std::move(*storage);
            if (!survey.storage->device) {
                survey.storageNote = "no block device is behind this file, so a read would not measure storage";
            } else {
                StorageReadOptions reads;
                reads.sizes = {4ULL << 10, 64ULL << 10, 1ULL << 20, 4ULL << 20};
                reads.passes = 5;
                if (auto measured = measureStorageRead(weights, reads); measured) {
                    survey.storageRead = std::move(*measured);
                } else {
                    survey.storageNote = measured.error().message;
                }
            }
        }
    }
    survey.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return survey;
}

/// Measures the links between memories of a survey a second time, at the sizes they were measured
/// at rest, while `threads` other threads compute a load of the workshop's own; 0 asks for every
/// logical processor but one. What is not measured has its reason in `loadNote`. With a store, a
/// measure made under the same load in an earlier run is used again, as `surveyMachineForView`
/// does of those at rest; when every one is, nothing computes.
void surveyUnderLoad(MachineSurvey& survey, std::uint32_t threads = 0, compute::MeasureStore* kept = nullptr, bool again = false) {
    using namespace worldbolt::compute;
    const Inventory& inventory = survey.machine.inventory;
    survey.loadNote.clear();
    survey.loadedNow = 0;
    survey.loadedKept = 0;
    survey.hostCopyLoaded.reset();
    if (threads == 0) {
        const std::uint32_t processors = inventory.processor.logicalProcessors;
        if (processors <= 1) {
            survey.loadNote = processors == 1 ? "this machine has one logical processor, and nothing else to compute on"
                                              : "the system does not say how many logical processors this machine has";
            return;
        }
        threads = processors - 1;
    }
    const std::string sinceStart = startOfTheSystem();
    MeasureStore* const store = sinceStart.empty() ? nullptr : kept;
    const std::string identity = describeForMeasures(survey.machine, sinceStart);
    // The load starts with the first link that has to be measured under it, and stays until the last was.
    std::unique_ptr<Busy> busy;
    std::string noLoad;
    const auto loaded = [&]() -> Result<void> {
        if (!busy && noLoad.empty()) {
            if (auto started = Busy::start(threads); started) {
                busy = std::move(*started);
            } else {
                noLoad = started.error().message;
            }
        }
        return busy ? Result<void>{} : fail(ErrorCode::Unsupported, noLoad);
    };
    const auto counted = [&](const KeptMeasure& measure) { ++(measure.kept ? survey.loadedKept : survey.loadedNow); };
    const auto sizesOf = [](const Link& link) {
        std::vector<std::uint64_t> sizes;
        for (const LinkMeasure& measure : link.measures) {
            sizes.push_back(measure.transferBytes);
        }
        return sizes;
    };
    const auto note = [&](std::string_view link, std::string_view why) {
        if (noLoad.empty()) { // without a load no link has a measure: that is said once, below
            survey.loadNote += std::format("{}{}: {}", survey.loadNote.empty() ? "" : "; ", link, why);
        }
    };
    if (survey.hostCopy) {
        HostCopyOptions copies;
        copies.sizes = sizesOf(*survey.hostCopy);
        copies.passes = 5;
        copies.memoryBudget = 1ULL << 30;
        auto measured = keptOrMeasured(store, measureKey(identity, "copies in host memory", copies.sizes, copies.passes, 1, threads), copies.sizes, again, [&]() -> Result<Link> {
            if (const auto computing = loaded(); !computing) {
                return std::unexpected(computing.error());
            }
            auto link = measureHostCopy(copies);
            if (link) {
                busy->mark(*link);
            }
            return link;
        });
        if (measured) {
            counted(*measured);
            survey.hostCopyLoadedWhen = whenOf(*measured);
            survey.hostCopyLoaded = std::move(measured->link);
        } else {
            note("copies in host memory", measured.error().message);
        }
    }
    survey.cardsLoaded.assign(survey.cards.size(), std::nullopt);
    survey.cardLoadedWhen.resize(survey.cards.size());
    for (std::size_t i = 0; i < survey.cards.size(); ++i) {
        const auto adapter = survey.machine.vulkanAdapterOf(i);
        if (!survey.cards[i] || !adapter) {
            continue; // not measured at rest either: its reason is already said
        }
        CardLinkOptions transfers;
        transfers.sizes = sizesOf(survey.cards[i]->toCard);
        transfers.passes = 5;
        transfers.largestTransfer = transfers.sizes.empty() ? 0 : std::ranges::max(transfers.sizes);
        auto links = keptCardLinks(store, identity, cardOfMeasures(survey.machine, i), transfers.sizes, transfers.passes, threads, again, [&]() -> Result<CardLinks> {
            if (const auto computing = loaded(); !computing) {
                return std::unexpected(computing.error());
            }
            auto measured = measureCardLinks(*adapter, transfers);
            if (measured) {
                busy->mark(measured->toCard);
                busy->mark(measured->fromCard);
            }
            return measured;
        });
        if (links) {
            counted(links->to);
            counted(links->from);
            survey.cardLoadedWhen[i] = whenOf(links->to);
            survey.cardsLoaded[i] = CardLinks{.toCard = std::move(links->to.link), .fromCard = std::move(links->from.link)};
        } else {
            note(std::format("accelerator {}", i), links.error().message);
        }
    }
    if (!noLoad.empty()) {
        survey.loadNote += std::format("{}{}", survey.loadNote.empty() ? "" : "; ", noLoad);
    }
    survey.loadThreads = noLoad.empty() || survey.loadedKept != 0 ? threads : 0;
}

/// What is drawn of the machine: shapes for the card, words for the page, each in a rectangle
/// given in fractions of the area of the view, and the lines that say more.
struct MachineInset {
    std::vector<compute::VulkanBackend::Shape> shapes;
    std::vector<Caption> captions;
    std::vector<std::pair<std::string, std::string>> rows;
};

/// "6.6 GiB/s", "64.5 MiB/s"
[[nodiscard]] std::string throughput(double bytesPerSecond) {
    if (bytesPerSecond >= 1024.0 * 1024.0 * 1024.0) {
        return std::format("{:.1f} GiB/s", bytesPerSecond / (1024.0 * 1024.0 * 1024.0));
    }
    if (bytesPerSecond >= 1024.0 * 1024.0) {
        return std::format("{:.1f} MiB/s", bytesPerSecond / (1024.0 * 1024.0));
    }
    if (bytesPerSecond >= 1024.0) {
        return std::format("{:.0f} KiB/s", bytesPerSecond / 1024.0);
    }
    return std::format("{:.0f} B/s", bytesPerSecond);
}

/// "31.9 GiB", "566 KiB"
[[nodiscard]] std::string amount(double bytes) {
    if (std::abs(bytes) >= 1024.0 * 1024.0 * 1024.0) {
        return std::format("{:.1f} GiB", bytes / (1024.0 * 1024.0 * 1024.0));
    }
    if (std::abs(bytes) >= 1024.0 * 1024.0) {
        return std::format("{:.1f} MiB", bytes / (1024.0 * 1024.0));
    }
    if (std::abs(bytes) >= 1024.0) {
        return std::format("{:.0f} KiB", bytes / 1024.0);
    }
    return std::format("{:.0f} B", bytes);
}

/// The parts of a step of a session, in their order.
enum class StepPart : std::uint8_t { Source, Predict, Sinks, Observe };

/// What a step took, on average, over the steps the engine told of.
struct StepTiming {
    std::uint64_t steps{0};          ///< Steps timed. 0: the session did not run.
    std::array<double, 4> seconds{}; ///< The mean time of each part, in the order of StepPart.
    double waitingForCards{0.0};     ///< Of a step, the mean time spent waiting for batches on cards.
    double period{0.0};              ///< The time between two frames of the source. 0: the source does not say.

    [[nodiscard]] double whole() const noexcept { return seconds[0] + seconds[1] + seconds[2] + seconds[3]; }
    [[nodiscard]] StepPart longest() const noexcept {
        return static_cast<StepPart>(std::ranges::max_element(seconds) - seconds.begin());
    }
    /// True when a step takes longer than the source allows: the session runs behind its source.
    [[nodiscard]] bool behind() const noexcept { return steps > 0 && period > 0.0 && whole() > period; }
};

[[nodiscard]] constexpr std::string_view toString(StepPart part) noexcept {
    switch (part) {
    case StepPart::Source: return "the source";
    case StepPart::Predict: return "the model";
    case StepPart::Sinks: return "the sinks";
    case StepPart::Observe: return "the observation";
    }
    return "unknown";
}

/// What a step takes against what the source allows, and its longest part: what limits the
/// speed of the session when it runs behind, and where its time goes when it does not.
[[nodiscard]] std::string describe(const StepTiming& timing) {
    if (timing.steps == 0) {
        return "no step ran in the last second: nothing to time";
    }
    const StepPart longest = timing.longest();
    const std::string part = std::format("{} ({:.1f} ms)", toString(longest), timing.seconds[static_cast<std::size_t>(longest)] * 1e3);
    if (timing.period <= 0.0) {
        return std::format("a step takes {:.1f} ms; its longest part is {}", timing.whole() * 1e3, part);
    }
    if (timing.behind()) {
        return std::format("a step takes {:.1f} ms, more than the {:.1f} ms between two frames: the session runs behind, limited by {}",
                           timing.whole() * 1e3, timing.period * 1e3, part);
    }
    return std::format("a step takes {:.1f} ms of the {:.1f} ms between two frames: nothing limits the session; its longest part is {}",
                       timing.whole() * 1e3, timing.period * 1e3, part);
}

/// The machine of a survey, drawn with what the engine publishes.
/// Whether a name of the stream is that of a card: the card's whole name, alone or followed by
/// what a backend adds in brackets, its driver. A card whose name only begins like another's is
/// not that other.
[[nodiscard]] constexpr bool namesCard(std::string_view name, std::string_view card) noexcept {
    return !card.empty() && name.starts_with(card) && (name.size() == card.size() || name.substr(card.size()).starts_with(" ("));
}

/// What went over a link of a card, to its memory or from it, in the totals of a stream whose memory
/// domains `domainName` names. A card is known by its whole name; cards of one name, by the number of
/// their memory, which the engine takes from the inventory.
[[nodiscard]] LinkTotals wentOver(const Totals& totals, const compute::Inventory& inventory, std::size_t card, bool to, const std::function<std::string(std::uint32_t)>& domainName) {
    constexpr std::string_view memoryOf{"memory of "};
    const compute::Accelerator& accelerator = inventory.accelerators[card];
    const bool alone = std::ranges::count(inventory.accelerators, accelerator.name, &compute::Accelerator::name) == 1;
    for (const auto& [ends, went] : totals.links) {
        if ((to ? ends.from : ends.to) != hostMemory) {
            continue;
        }
        const std::uint32_t domain = to ? ends.to : ends.from;
        const std::string name = domainName(domain);
        if (name.starts_with(memoryOf) && namesCard(std::string_view{name}.substr(memoryOf.size()), accelerator.name) && (alone || domain == accelerator.domain.value)) {
            return went;
        }
    }
    return {};
}

class MachineView {
public:
    // Colours, as a word reads: the opacity, then red, green and blue, which is the low byte.
    static constexpr std::uint32_t backdrop = 0xE410151BU;     ///< Under the view: dark, and a little of what is behind shows.
    static constexpr std::uint32_t stroke = 0xFFC9D4E0U;       ///< The lines of a picture.
    static constexpr std::uint32_t body = 0xFF3C4B5AU;         ///< The filled parts of a picture.
    static constexpr std::uint32_t computing = 0xFFF2CC60U;    ///< Around the picture where the model is computed: amber.
    static constexpr std::uint32_t slowest = 0xFFFF7B72U;      ///< Around the picture of the longest part of a step: red.
    static constexpr std::uint32_t measuredLink = 0xD058A6FFU; ///< A link with a measure: blue.
    static constexpr std::uint32_t loadedLink = 0xFFFFA657U;   ///< With a link: the same link while the processor computes, as wide as that measure. Orange.
    static constexpr std::uint32_t plainLink = 0xFF7D8894U;    ///< A way that is not a measured link, or a link without a measure: grey, thin.
    static constexpr std::uint32_t moving = 0xFFFFFFFFU;       ///< The dots of what moves.
    /// The parts of the time of a step, in the order of StepPart.
    static constexpr std::array<std::uint32_t, 4> partColours{0xFF58A6FFU, 0xFFF2CC60U, 0xFF7EE787U, 0xFFB392F0U};
    static constexpr std::uint32_t barEdge = 0xFF6A7A8AU;
    static constexpr std::uint32_t heldNow = 0xFF3FB9A9U;  ///< In the gauge of a memory: what the engine holds there now. Teal, which nothing else of the view is.
    static constexpr std::uint32_t heldMost = 0x603FB9A9U; ///< The most it held there at once: the same, faint.
    static constexpr std::uint32_t gaugeEdge = 0xFF74828FU; ///< The edge of the gauge of a memory.

    /// `events` is where the engine publishes, or nothing: then nothing is said of what moves,
    /// of where the model is computed or of what a step takes.
    MachineView(MachineSurvey survey, std::shared_ptr<EventStream> events) : survey_{std::move(survey)}, events_{std::move(events)} {}

    [[nodiscard]] const MachineSurvey& survey() const noexcept { return survey_; }

    /// The machine at this instant, in `where` of a scene. `framesPerSecond` is the rate of the
    /// source of the session, or 0. What moved is what the engine published over about the last
    /// second.
    [[nodiscard]] MachineInset draw(Area where, double framesPerSecond) const {
        const auto now = std::chrono::steady_clock::now();
        Totals recent;
        double span = 0.0;
        if (events_) {
            const Totals totals = events_->totals();
            const std::lock_guard lock{mutex_};
            // The sample that is a second old, or the oldest there is.
            while (samples_.size() > 1 && now - samples_[1].first >= std::chrono::seconds{1}) {
                samples_.pop_front();
            }
            if (!samples_.empty()) {
                recent = since(totals, samples_.front().second);
                span = std::chrono::duration<double>(now - samples_.front().first).count();
            }
            if (samples_.empty() || now - samples_.back().first >= std::chrono::milliseconds{100}) {
                samples_.emplace_back(now, totals);
            }
        }
        const Totals whole = events_ ? events_->totals() : Totals{};
        return drawWith(where, std::chrono::duration<double>(now - opened_).count(), recent, span, framesPerSecond, events_ ? &whole : nullptr);
    }

    /// What a step took over `recent`, the last events of the stream.
    [[nodiscard]] StepTiming timingOf(const Totals& recent, double framesPerSecond) const {
        StepTiming timing;
        timing.period = framesPerSecond > 0.0 ? 1.0 / framesPerSecond : 0.0;
        if (!events_) {
            return timing;
        }
        static constexpr std::array<std::string_view, 4> names{"source", "predict", "sinks", "observe"};
        for (std::size_t part = 0; part < names.size(); ++part) {
            const auto found = recent.parts.find(events_->name(names[part]));
            if (found != recent.parts.end() && found->second.times > 0) {
                timing.seconds[part] = std::chrono::duration<double>(found->second.total).count() / static_cast<double>(found->second.times);
                timing.steps = std::max(timing.steps, found->second.times);
            }
        }
        if (timing.steps > 0) {
            std::chrono::nanoseconds waited{0};
            for (const auto& [executor, did] : recent.executors) {
                if (did.batches > 0) {
                    waited += did.computing;
                }
            }
            timing.waitingForCards = std::chrono::duration<double>(waited).count() / static_cast<double>(timing.steps);
        }
        return timing;
    }

    /// The same view, from what is given: `recent` is what the engine published over the last
    /// `span` seconds, and `seconds` moves the dots. `everything` is all the engine published
    /// since it started, from which what each memory holds is taken; nothing: it is not known.
    [[nodiscard]] MachineInset drawWith(Area where, double seconds, const Totals& recent, double span, double framesPerSecond,
                                        const Totals* everything = nullptr) const {
        using Shape = compute::VulkanBackend::Shape;
        using namespace worldbolt::compute;
        MachineInset inset;
        if (where.width < 300.0F || where.height < 170.0F) {
            return inset; // too small for its pictures to be told apart
        }
        const Inventory& inventory = survey_.machine.inventory;
        std::vector<Shape>& shapes = inset.shapes;
        const auto box = [&](float left, float top, float right, float bottom, float radius, std::uint32_t colour) {
            shapes.push_back({.x0 = left, .y0 = top, .x1 = right, .y1 = bottom, .radius = radius, .colour = colour});
        };
        const auto outline = [&](float left, float top, float right, float bottom, float radius, float thick, std::uint32_t colour) {
            shapes.push_back({.x0 = left, .y0 = top, .x1 = right, .y1 = bottom, .radius = radius, .outline = thick, .colour = colour});
        };
        const auto line = [&](float x0, float y0, float x1, float y1, float wide, std::uint32_t colour) {
            shapes.push_back({.kind = Shape::Kind::Line, .x0 = x0, .y0 = y0, .x1 = x1, .y1 = y1, .radius = wide / 2.0F, .colour = colour});
        };
        const auto disc = [&](float x, float y, float radius, std::uint32_t colour) { box(x - radius, y - radius, x + radius, y + radius, radius, colour); };
        const auto ring = [&](float x, float y, float radius, float thick, std::uint32_t colour) {
            outline(x - radius, y - radius, x + radius, y + radius, radius, thick, colour);
        };
        /// Words in a rectangle of the view, given in pixels of the scene.
        const auto words = [&](std::string text, float left, float top, float right, float bottom, CaptionPlace place) {
            inset.captions.push_back({.text = std::move(text),
                                      .x = static_cast<double>((left - where.x) / where.width),
                                      .y = static_cast<double>((top - where.y) / where.height),
                                      .width = static_cast<double>((right - left) / where.width),
                                      .height = static_cast<double>((bottom - top) / where.height),
                                      .place = place});
        };

        // What the engine did lately, by who did it: the processor, or one card.
        const std::size_t accelerators = inventory.accelerators.size();
        ExecutorTotals onProcessor;
        ExecutorTotals onCards;
        std::vector<ExecutorTotals> perCard(accelerators);
        if (events_) {
            for (const auto& [executor, did] : recent.executors) {
                const std::string name = events_->nameOf(executor);
                ExecutorTotals* whom = name.starts_with("processor (") ? &onProcessor : nullptr;
                for (std::size_t i = 0; whom == nullptr && i < accelerators; ++i) {
                    if (namesCard(name, inventory.accelerators[i].name)) {
                        // A software adapter is the processor computing through a Vulkan driver.
                        whom = inventory.accelerators[i].kind == AdapterKind::Software ? &onProcessor : &perCard[i];
                    }
                }
                if (whom != nullptr) {
                    whom->kernels += did.kernels;
                    whom->drawn += did.drawn;
                    whom->bytesPlaced += did.bytesPlaced;
                    whom->bytesFetched += did.bytesFetched;
                    whom->imagesHandedOver += did.imagesHandedOver;
                }
            }
        }
        // One card is in the row of the step: the one that hands images to the window, or else the first the engine uses,
        // or else the first there is. The others have a smaller picture under it, with their own links.
        std::optional<std::size_t> card;
        int usedAs = 0;
        std::vector<std::size_t> cards;
        for (std::size_t i = 0; i < accelerators; ++i) {
            if (inventory.accelerators[i].kind == AdapterKind::Software) {
                continue;
            }
            cards.push_back(i);
            const ExecutorTotals& did = perCard[i];
            const int as = did.imagesHandedOver > 0 ? 3 : did.kernels + did.drawn + did.bytesPlaced > 0 ? 2 : 1;
            if (as > usedAs) {
                card = i;
                usedAs = as;
            }
        }
        std::vector<std::size_t> otherCards;
        std::ranges::copy_if(cards, std::back_inserter(otherCards), [&](std::size_t i) { return i != *card; });
        const bool modelOnOther = std::ranges::any_of(otherCards, [&](std::size_t i) { return perCard[i].kernels > 0; });
        if (card) {
            onCards = perCard[*card];
        }
        const StepTiming timing = timingOf(recent, framesPerSecond);
        const bool modelOnCard = onCards.kernels > 0;
        const bool modelOnProcessor = onProcessor.kernels > 0;

        // The ground of the view, then its five pictures in a row, the way of a step: the source,
        // the processor, host memory, the card, the window; the storage of the weights is under
        // host memory, and the time of a step along the foot.
        box(where.x, where.y, where.x + where.width, where.y + where.height, 10.0F, backdrop);
        const float pad = 0.06F * where.width;
        const float size = std::min((where.width - 2.0F * pad) / 9.0F, 0.26F * where.height);
        const float u = size / 2.0F;
        const float step = (where.width - 2.0F * pad - size) / 4.0F;
        const auto centre = [&](int station) { return where.x + pad + u + static_cast<float>(station) * step; };
        const float row = where.y + 0.115F * where.height + u + 14.0F;
        const float below = row + u + 0.20F * where.height + u;
        const float thin = 1.6F;
        const float widest = std::max(4.0F, 0.20F * size);

        // The widest link is the fastest one measured: every width is against it.
        const auto fastest = [](const std::optional<Link>& link) {
            return link && !link->measures.empty() ? link->measures.back().medianBytesPerSecond() : 0.0;
        };
        /// One way of the links of a card, at rest or under load, when it was measured.
        const auto linkOf = [](const std::vector<std::optional<CardLinks>>& measured, std::optional<std::size_t> of, Link CardLinks::*side) {
            return of && *of < measured.size() && measured[*of] ? std::optional<Link>{(*measured[*of]).*side} : std::nullopt;
        };
        const std::optional<Link> toCard = linkOf(survey_.cards, card, &CardLinks::toCard);
        const std::optional<Link> fromCard = linkOf(survey_.cards, card, &CardLinks::fromCard);
        const std::optional<Link> toCardLoaded = linkOf(survey_.cardsLoaded, card, &CardLinks::toCard);
        const std::optional<Link> fromCardLoaded = linkOf(survey_.cardsLoaded, card, &CardLinks::fromCard);
        // Every measure that is drawn is against the one scale, those under load and those of every card too: a link can
        // measure more under load than at rest, since two measures of a link differ from one minute to the next.
        double scale = std::max({fastest(survey_.hostCopy), fastest(survey_.storageRead), fastest(survey_.hostCopyLoaded)});
        for (const std::size_t i : cards) {
            for (const auto* measured : {&survey_.cards, &survey_.cardsLoaded}) {
                scale = std::max({scale, fastest(linkOf(*measured, i, &CardLinks::toCard)), fastest(linkOf(*measured, i, &CardLinks::fromCard))});
            }
        }
        const auto wideAs = [&](const std::optional<Link>& link) {
            const double rate = fastest(link);
            return rate > 0.0 && scale > 0.0 ? std::max(thin, widest * static_cast<float>(rate / scale)) : thin;
        };
        /// A way from one picture to the next: dots go along it while something moves. A link that
        /// was measured under load too has that measure with it, against the same scale.
        const auto way = [&](float x0, float y0, float x1, float y1, float wide, std::uint32_t colour, bool moves, const std::optional<Link>& loaded = std::nullopt) {
            // The measure under load is drawn over the link, along all of it when enough of the link is left to be seen on
            // both sides, and along its second half only when it is as wide as the link or wider: both are then always seen.
            const float underLoad = fastest(loaded) > 0.0 ? std::max(1.0F, widest * static_cast<float>(fastest(loaded) / scale)) : 0.0F;
            line(x0, y0, x1, y1, wide, colour);
            if (underLoad > 0.0F) {
                const bool inside = underLoad + 1.0F <= wide;
                line(inside ? x0 : (x0 + x1) / 2.0F, inside ? y0 : (y0 + y1) / 2.0F, x1, y1, underLoad, loadedLink);
            }
            if (moves) {
                constexpr int dots = 3;
                const float phase = static_cast<float>(seconds * 0.8 - std::floor(seconds * 0.8));
                for (int dot = 0; dot < dots; ++dot) {
                    const float along = (static_cast<float>(dot) + phase) / static_cast<float>(dots);
                    disc(x0 + (x1 - x0) * along, y0 + (y1 - y0) * along, 2.6F, moving);
                }
            }
        };
        const auto measuredWords = [&](const std::optional<Link>& link) {
            return link && !link->measures.empty() ? throughput(link->measures.back().medianBytesPerSecond()) : std::string{"not measured"};
        };
        const auto measureRow = [&](std::string name, const std::optional<Link>& link, std::string_view whyNot, std::uint64_t moved, std::string_view when,
                                    const std::optional<Link>& loaded = std::nullopt, std::string_view loadedWhen = {}, const LinkTotals& went = {}) {
            std::string text;
            if (link && !link->measures.empty()) {
                const LinkMeasure& measure = link->measures.back();
                text = std::format("{} at {} a transfer (median of {}), measured at rest, {}", throughput(measure.medianBytesPerSecond()),
                                   amount(static_cast<double>(measure.transferBytes)), measure.passes, when.empty() ? std::string_view{survey_.when} : when);
                if (loaded && !loaded->measures.empty()) {
                    const LinkMeasure& busy = loaded->measures.back();
                    text += std::format("; {} while {} other threads compute, measured {}, {:.0f} % of that", throughput(busy.medianBytesPerSecond()),
                                        loaded->busyThreads, loadedWhen.empty() ? std::string_view{"when the window opened"} : loadedWhen, 100.0 * busy.medianBytesPerSecond() / measure.medianBytesPerSecond());
                }
                if (events_ && span > 0.0 && moved > 0) {
                    const double now = static_cast<double>(moved) / span;
                    text += std::format("; now {}, {:.2f} % of that measure", throughput(now), 100.0 * now / measure.medianBytesPerSecond());
                    if (went.transfers != 0) {
                        // A measure is of one size: what goes over the link goes by its own.
                        text += std::format(", most of it {} at a time", amount(static_cast<double>(went.usualBytes())));
                    }
                } else if (events_) {
                    text += "; now nothing moves";
                }
            } else {
                text = std::format("not measured: {}", whyNot.empty() ? std::string_view{"unknown"} : whyNot);
                // What moves is known from the events, whether or not the link was measured: there is only nothing to set it against.
                if (events_ && span > 0.0 && moved > 0) {
                    text += std::format("; now {}{}", throughput(static_cast<double>(moved) / span),
                                        went.transfers != 0 ? std::format(", most of it {} at a time", amount(static_cast<double>(went.usualBytes()))) : std::string{});
                }
            }
            inset.rows.emplace_back(std::move(name), std::move(text));
        };
        /// What went over a link of a card lately: to its memory, or from it, by the name that memory has in the stream.
        const auto overLink = [&](std::size_t of, bool to) {
            return events_ ? wentOver(recent, inventory, of, to, [&](std::uint32_t domain) { return events_->domainName(domain); }) : LinkTotals{};
        };
        const float gapFrom = u + 7.0F;
        const float underRings = row + 1.45F * u + 3.0F;
        const float underPictures = underRings + 9.0F; // under the gauge of a memory, which is under the rings

        // What the engine holds in each memory, as it says it: what it took less what it gave back, by the name the memory
        // has in the stream, the host's or "memory of" a card. Nothing when the stream says nothing of that memory.
        struct Held {
            std::int64_t now{0};
            std::int64_t most{0};
        };
        const auto heldIn = [&](const std::function<bool(std::uint32_t, std::string_view)>& isIt) -> std::optional<Held> {
            if (everything == nullptr || !events_) {
                return std::nullopt;
            }
            std::optional<Held> sum;
            std::size_t domains = 0;
            for (const auto& [domain, bytes] : everything->held) {
                if (isIt(domain, events_->domainName(domain))) {
                    const auto most = everything->mostHeld.find(domain);
                    sum = Held{.now = (sum ? sum->now : 0) + bytes, .most = (sum ? sum->most : 0) + (most != everything->mostHeld.end() ? most->second : bytes)};
                    ++domains;
                }
            }
            if (sum && domains > 1) {
                // The most each of several domains held need not have been at one time: their sum was never measured.
                sum->most = sum->now;
            }
            return sum;
        };
        const std::optional<Held> heldByHost = heldIn([](std::uint32_t, std::string_view name) { return name == "host memory"; });
        // The words under a picture are as wide as the way to the next one, and stay in the view.
        const float halfWords = std::min(0.5F * step, pad + u - 1.0F);
        const float labelTop = where.y + 6.0F;
        const float labelBottom = row - u - 4.0F;

        // The source to the processor: the frames of the session enter here. Not a link that is
        // measured: a source that is computed is the processor's own work.
        way(centre(0) + gapFrom, row, centre(1) - gapFrom, row, thin, plainLink, timing.steps > 0);
        words(timing.steps > 0 && span > 0.0 ? std::format("frames enter\n{:.0f} a second", static_cast<double>(timing.steps) / span)
                                             : std::string{"no frame enters"},
              centre(0) + u, labelTop, centre(1) - u, labelBottom, CaptionPlace::Middle);
        // The processor and host memory.
        way(centre(1) + gapFrom, row, centre(2) - gapFrom, row, wideAs(survey_.hostCopy), fastest(survey_.hostCopy) > 0.0 ? measuredLink : plainLink, false,
            survey_.hostCopyLoaded);
        words(fastest(survey_.hostCopyLoaded) > 0.0 ? std::format("{}\n{} under load", measuredWords(survey_.hostCopy), measuredWords(survey_.hostCopyLoaded))
                                                   : measuredWords(survey_.hostCopy),
              centre(1) + u, labelTop, centre(2) - u, labelBottom, CaptionPlace::Middle);
        measureRow("Copies in host memory", survey_.hostCopy, survey_.hostCopyNote, 0, survey_.hostCopyWhen, survey_.hostCopyLoaded, survey_.hostCopyLoadedWhen);
        // Host memory and the card: one link each way.
        if (card) {
            const float apart = std::max(4.0F, 0.16F * size);
            way(centre(2) + gapFrom, row - apart, centre(3) - gapFrom, row - apart, wideAs(toCard), fastest(toCard) > 0.0 ? measuredLink : plainLink,
                onCards.bytesPlaced > 0, toCardLoaded);
            way(centre(3) - gapFrom, row + apart, centre(2) + gapFrom, row + apart, wideAs(fromCard), fastest(fromCard) > 0.0 ? measuredLink : plainLink,
                onCards.bytesFetched > 0, fromCardLoaded);
            words(std::format("to {}\nback {}", measuredWords(toCard), measuredWords(fromCard)), centre(2) + u, labelTop, centre(3) - u, labelBottom,
                  CaptionPlace::Middle);
            const std::string_view cardWhen = *card < survey_.cardWhen.size() ? std::string_view{survey_.cardWhen[*card]} : std::string_view{};
            const std::string_view loadedWhen = *card < survey_.cardLoadedWhen.size() ? std::string_view{survey_.cardLoadedWhen[*card]} : std::string_view{};
            measureRow("Host memory to the card", toCard, *card < survey_.cardNotes.size() ? std::string_view{survey_.cardNotes[*card]} : std::string_view{}, onCards.bytesPlaced, cardWhen, toCardLoaded, loadedWhen, overLink(*card, true));
            measureRow("The card to host memory", fromCard, *card < survey_.cardNotes.size() ? std::string_view{survey_.cardNotes[*card]} : std::string_view{}, onCards.bytesFetched, cardWhen, fromCardLoaded, loadedWhen, overLink(*card, false));
            // The card to the window: images handed over where they are.
            way(centre(3) + gapFrom, row, centre(4) - gapFrom, row, thin, plainLink, onCards.imagesHandedOver > 0);
            words(onCards.imagesHandedOver > 0 ? std::string{"no copy"} : std::string{"nothing shown"}, centre(3) + u, labelTop, centre(4) - u, labelBottom,
                  CaptionPlace::Middle);
        }
        // The storage of the weights, under host memory.
        std::uint64_t readLately = 0;
        for (const auto& [executor, did] : recent.executors) {
            readLately += did.bytesRead;
        }
        const bool hasStorage = survey_.storage.has_value() || !survey_.storageNote.empty();
        // It is to the left of host memory, so that its link runs beside the words under the pictures.
        const float storageX = centre(2) - 0.60F * step;
        if (hasStorage) {
            way(storageX + 0.40F * u, below - 0.34F * size, centre(2) - 0.80F * u, row + 0.50F * size, wideAs(survey_.storageRead),
                fastest(survey_.storageRead) > 0.0 ? measuredLink : plainLink, readLately > 0);
            measureRow("Reads of the weights file", survey_.storageRead, survey_.storageNote, readLately, {});
            // The weights are read before the session starts, and again when it is started with others: what came since the
            // engine started is said, by the lane it came through.
            if (events_ && everything != nullptr) {
                std::string came;
                for (const auto& [executor, did] : everything->executors) {
                    if (did.bytesRead != 0) {
                        came += std::format("{}{} by the {}", came.empty() ? "" : ", ", amount(static_cast<double>(did.bytesRead)), events_->nameOf(executor));
                    }
                }
                inset.rows.emplace_back("Read by the engine", came.empty() ? std::string{"nothing of a file since it started"}
                                                                           : came + " since it started. The mapping takes what the system still has of a file in memory, and storage is then not read: "
                                                                                    "the measure above goes around that memory");
            }
        }

        // The gauge of a memory, between its picture and its words: as long as what the memory has, filled as far as what
        // the engine holds there now, with the most it held behind, faint. A memory the engine says nothing of has an
        // empty gauge; one whose size the machine does not give has no scale, and its line says so.
        const auto gauge = [&](float x, const std::optional<Held>& held, std::optional<std::uint64_t> has) {
            const float half = 0.62F * halfWords;
            const float left = x - half;
            const float right = x + half;
            const float top = underRings + 1.0F;
            const float bottom = top + 5.0F;
            const auto widthOf = [&](std::int64_t bytes) {
                const double part = std::min(1.0, static_cast<double>(std::max<std::int64_t>(bytes, 0)) / static_cast<double>(*has));
                // What is held and too little to be seen still has two pixels: it is not nothing.
                return bytes > 0 ? std::max(2.0F, static_cast<float>(part) * (right - left)) : 0.0F;
            };
            if (held && has && *has > 0) {
                if (held->most > held->now) {
                    box(left, top, left + widthOf(held->most), bottom, 0.0F, heldMost);
                }
                if (held->now > 0) {
                    box(left, top, left + widthOf(held->now), bottom, 0.0F, heldNow);
                }
            }
            outline(left, top, right, bottom, 0.0F, 1.0F, gaugeEdge);
        };
        /// The line of what a memory holds, for the rows: both figures, the scale of the gauge, and what the figure is.
        const auto heldLine = [&](const std::optional<Held>& held, std::optional<std::uint64_t> has, std::string_view what, std::string_view silent,
                                  std::string_view counted) {
            if (!held) {
                return std::string{silent};
            }
            std::string told = std::format("{} now, {} at most since the engine started", amount(static_cast<double>(held->now)), amount(static_cast<double>(held->most)));
            if (has && *has > 0) {
                const double percent = 100.0 * static_cast<double>(std::max<std::int64_t>(held->now, 0)) / static_cast<double>(*has);
                told += std::format(", of the {} {} announces: {} of it, and the full width of the gauge", amount(static_cast<double>(*has)), what,
                                    percent >= 0.1 || held->now <= 0 ? std::format("{:.1f} %", percent) : std::string{"under 0.1 %"});
            } else {
                told += std::format("; what {} has is unknown, so the gauge has no scale", what);
            }
            return std::format("{}. {}: the engine's own count, what it said it took less what it said it gave back, in the events it publishes, and not a reading of "
                               "the machine",
                               told, counted);
        };

        // The pictures. A ring is around the one where the model is computed, and another around
        // the one of the longest part of a step.
        const auto marks = [&](float x, float y, bool computes, bool longest) {
            if (computes) {
                ring(x, y, 1.26F * u, 2.5F, computing);
            }
            if (longest) {
                ring(x, y, 1.40F * u, 2.5F, slowest);
            }
        };
        const StepPart longestPart = timing.longest();
        const bool timed = timing.steps > 0;
        {
            // The source: something that emits.
            const float x = centre(0);
            marks(x, row, false, timed && longestPart == StepPart::Source);
            ring(x, row, 0.92F * u, 1.6F, (stroke & 0x00FFFFFFU) | 0x55000000U);
            ring(x, row, 0.60F * u, 1.8F, (stroke & 0x00FFFFFFU) | 0xA0000000U);
            disc(x, row, 0.26F * u, stroke);
            words(timed ? std::format("source\n{:.1f} ms a frame", timing.seconds[0] * 1e3) : std::string{"source"}, x - halfWords, underPictures,
                  x + halfWords, underPictures + 36.0F, CaptionPlace::Inside);
        }
        {
            // The processor: a chip with its pins.
            const float x = centre(1);
            marks(x, row, modelOnProcessor, timed && (longestPart == StepPart::Sinks || longestPart == StepPart::Observe ||
                                                      (longestPart == StepPart::Predict && modelOnProcessor && !modelOnCard && !modelOnOther)));
            for (int pin = -1; pin <= 1; ++pin) {
                const float at = static_cast<float>(pin) * 0.34F * u;
                line(x + at, row - 0.62F * u, x + at, row - 0.92F * u, 1.8F, stroke);
                line(x + at, row + 0.62F * u, x + at, row + 0.92F * u, 1.8F, stroke);
                line(x - 0.62F * u, row + at, x - 0.92F * u, row + at, 1.8F, stroke);
                line(x + 0.62F * u, row + at, x + 0.92F * u, row + at, 1.8F, stroke);
            }
            box(x - 0.62F * u, row - 0.62F * u, x + 0.62F * u, row + 0.62F * u, 4.0F, backdrop | 0xFF000000U);
            outline(x - 0.62F * u, row - 0.62F * u, x + 0.62F * u, row + 0.62F * u, 4.0F, 1.8F, stroke);
            box(x - 0.30F * u, row - 0.30F * u, x + 0.30F * u, row + 0.30F * u, 2.0F, modelOnProcessor ? computing : body);
            const Processor& found = inventory.processor;
            const std::string widestUnit = found.vectorUnits.empty() ? std::string{"no vector unit"} : found.vectorUnits.back().name;
            words(std::format("processor\n{} threads, {}{}", found.logicalProcessors, widestUnit, modelOnProcessor ? "\nthe model runs here" : ""),
                  x - halfWords, underPictures, x + halfWords, underPictures + 52.0F, CaptionPlace::Inside);
            // Which vector unit the operations ask for, said by the backend that computes them.
            if (events_ && onProcessor.kernels > 0) {
                for (const auto& [executor, did] : recent.executors) {
                    const std::string name = events_->nameOf(executor);
                    const std::string use = did.kernels > 0 && name.starts_with("processor (") ? events_->executorDescription(executor) : std::string{};
                    if (!use.empty()) {
                        inset.rows.emplace_back("Vector unit", std::format("{}: {}. The widest of this processor is {}; what the compiler makes of an operation that asks for none is not known", name, use,
                                                                           found.vectorUnits.empty() ? std::string{"not known"} : std::format("{}, {} bits", widestUnit, found.vectorUnits.back().bits)));
                    }
                }
            }
            inset.rows.emplace_back("Processor", std::format("{}, {} logical processors{}", found.name, found.logicalProcessors,
                                                             found.cores ? std::format(", {} cores", *found.cores) : std::string{}));
        }
        {
            // Host memory: a module with its chips and its contacts.
            const float x = centre(2);
            outline(x - 0.95F * u, row - 0.40F * u, x + 0.95F * u, row + 0.28F * u, 3.0F, 1.8F, stroke);
            for (const float at : {-0.66F, -0.22F, 0.22F, 0.66F}) {
                box(x + (at - 0.15F) * u, row - 0.24F * u, x + (at + 0.15F) * u, row + 0.10F * u, 1.5F, body);
            }
            line(x - 0.88F * u, row + 0.44F * u, x - 0.12F * u, row + 0.44F * u, 2.6F, stroke);
            line(x + 0.06F * u, row + 0.44F * u, x + 0.88F * u, row + 0.44F * u, 2.6F, stroke);
            gauge(x, heldByHost, inventory.memory.totalBytes);
            // In host memory the backends count what they were given and what they computed, and nothing counts the rest of
            // the program: the words say "counted", and the line says what is.
            words(std::format("host memory\n{}{}", amount(static_cast<double>(inventory.memory.totalBytes)),
                              heldByHost ? std::format("\n{} counted", amount(static_cast<double>(heldByHost->now)))
                              : everything != nullptr ? std::string{"\nheld: not said"} : std::string{}),
                  x - halfWords, underPictures, x + halfWords, underPictures + 52.0F, CaptionPlace::Inside);
            inset.rows.emplace_back("Host memory",
                                    std::format("{}{}, when the window opened", amount(static_cast<double>(inventory.memory.totalBytes)),
                                                inventory.memory.availableBytes
                                                    ? std::format(", {} available", amount(static_cast<double>(*inventory.memory.availableBytes)))
                                                    : std::string{", available unknown"}));
            inset.rows.emplace_back("Held in host memory",
                                    heldLine(heldByHost, inventory.memory.totalBytes, "host memory",
                                             "not published: no backend said what it takes in host memory, so that nothing is known of it and nothing is drawn",
                                             "What the backends take in host memory is counted: for one of the processor, the tensors it was given, weights included, "
                                             "and those it computed, until they are let go; for one that computes through a Vulkan driver, what it needs there to move "
                                             "data to a card, and all it holds when its adapter shares host memory. The weights file as it was read, the frames of the "
                                             "session and the program itself are not counted, so that the workshop takes more here than this"));
        }
        /// A card, `half` as high as half a picture: its board, its fan, its cooling fins, its bracket and its connector.
        const auto board = [&](float x, float y, float half, bool computes) {
            line(x - 0.95F * half, y - 0.74F * half, x - 0.95F * half, y + 0.62F * half, 2.6F, stroke);
            box(x - 0.86F * half, y - 0.50F * half, x + 0.95F * half, y + 0.36F * half, 5.0F, backdrop | 0xFF000000U);
            outline(x - 0.86F * half, y - 0.50F * half, x + 0.95F * half, y + 0.36F * half, 5.0F, 1.8F, stroke);
            for (const float at : {-0.64F, -0.46F, -0.28F}) {
                line(x + at * half, y - 0.30F * half, x + at * half, y + 0.16F * half, 1.8F, body | 0xFF000000U);
            }
            ring(x + 0.38F * half, y - 0.07F * half, 0.32F * half, 1.8F, stroke);
            disc(x + 0.38F * half, y - 0.07F * half, 0.10F * half, computes ? computing : stroke);
            box(x - 0.58F * half, y + 0.36F * half, x + 0.34F * half, y + 0.54F * half, 1.0F, body);
        };
        const auto alikeTo = [&](std::size_t i) { return std::ranges::count(inventory.accelerators, inventory.accelerators[i].name, &Accelerator::name); };
        const auto heldOn = [&](std::size_t i) {
            const Accelerator& accelerator = inventory.accelerators[i];
            return heldIn([&](std::uint32_t domain, std::string_view name) {
                if (!name.starts_with("memory of ") || !namesCard(name.substr(10), accelerator.name)) {
                    return false;
                }
                // Two cards of one model bear one name: each is then known by the number of its memory, which the engine
                // takes from the inventory as this view does. A card alone of its name is known by its name, whatever its number.
                return alikeTo(i) == 1 || domain == accelerator.domain.value;
            });
        };
        /// What a card is, for its row.
        const auto cardLine = [&](std::size_t i) {
            const Accelerator& accelerator = inventory.accelerators[i];
            std::string told = std::format("{}, memory {}, {} when the window opened", accelerator.name,
                                           accelerator.memoryBytes ? amount(static_cast<double>(*accelerator.memoryBytes)) : std::string{"unknown"},
                                           accelerator.availableBytes ? std::format("{} available to this program", amount(static_cast<double>(*accelerator.availableBytes)))
                                                                      : std::string{"available unknown"});
            if (cards.size() > 1) {
                told += std::format("; accelerator {} of this machine", i);
            }
            if (alikeTo(i) > 1) {
                told += "; another bears the same name, and the engine publishes what it does by name: what either does is said of the first of them";
            }
            return told;
        };
        if (card) {
            const float x = centre(3);
            const Accelerator& accelerator = inventory.accelerators[*card];
            marks(x, row, modelOnCard, timed && longestPart == StepPart::Predict && modelOnCard);
            board(x, row, u, modelOnCard);
            const std::optional<Held> heldByCard = heldOn(*card);
            gauge(x, heldByCard, accelerator.memoryBytes);
            words(std::format("{}\n{}{}{}", cards.size() > 1 ? std::format("card {}", *card) : std::string{"card"}, accelerator.memoryBytes ? amount(static_cast<double>(*accelerator.memoryBytes)) : std::string{"memory unknown"},
                              heldByCard ? std::format("\nthe engine holds {}", amount(static_cast<double>(heldByCard->now)))
                              : everything != nullptr ? std::string{"\nheld: not said"} : std::string{},
                              modelOnCard ? "\nthe model runs here" : onCards.drawn > 0 ? "\nit draws, no model" : ""),
                  x - halfWords, underPictures, x + halfWords, underPictures + 66.0F, CaptionPlace::Inside);
            inset.rows.emplace_back("Held on the card", heldLine(heldByCard, accelerator.memoryBytes, "the card",
                                                                 "not published: no backend on this card said what it takes there",
                                                                 "What the backend of this card took of its memory"));
            inset.rows.emplace_back("Card", cardLine(*card));
            // The window: a screen on its stand.
            const float screen = centre(4);
            outline(screen - 0.86F * u, row - 0.62F * u, screen + 0.86F * u, row + 0.32F * u, 4.0F, 1.8F, stroke);
            line(screen, row + 0.32F * u, screen, row + 0.60F * u, 2.6F, stroke);
            line(screen - 0.40F * u, row + 0.62F * u, screen + 0.40F * u, row + 0.62F * u, 2.6F, stroke);
            words(span > 0.0 && onCards.imagesHandedOver > 0
                      ? std::format("window\n{:.0f} images a second", static_cast<double>(onCards.imagesHandedOver) / span)
                      : std::string{"window"},
                  screen - halfWords, underPictures, screen + halfWords, underPictures + 36.0F, CaptionPlace::Inside);
        } else {
            words("no card\na Vulkan driver shows", centre(3) - 0.5F * step, row - u, centre(3) + 0.5F * step, row + u, CaptionPlace::Inside);
        }
        // The other cards, one under the other below the first, as many as there is room for above the time of a step: each
        // with its number, its links with host memory and what the engine does there. Those without room are in the rows.
        {
            const float half = 0.62F * u;
            const float x = centre(3) - 0.08F * step; // its links pass between the words of the storage and those of the first card
            float y = std::max(below, underPictures + 66.0F + half);
            const float lowest = where.y + where.height - 48.0F - 24.0F; // the words of the time of a step are under this
            std::size_t drawn = 0;
            for (const std::size_t i : otherCards) {
                const ExecutorTotals& did = perCard[i];
                const Accelerator& accelerator = inventory.accelerators[i];
                const auto to = linkOf(survey_.cards, i, &CardLinks::toCard);
                const auto from = linkOf(survey_.cards, i, &CardLinks::fromCard);
                const auto toLoaded = linkOf(survey_.cardsLoaded, i, &CardLinks::toCard);
                const auto fromLoaded = linkOf(survey_.cardsLoaded, i, &CardLinks::fromCard);
                const std::optional<Held> held = heldOn(i);
                if (y <= lowest) {
                    const float hostX = centre(2) + 0.84F * u;
                    const float hostY = row + 0.62F * u;
                    const float edge = x - half - 5.0F;
                    way(hostX + 5.0F, hostY - 4.0F, edge, y - 5.0F, wideAs(to), fastest(to) > 0.0 ? measuredLink : plainLink, did.bytesPlaced > 0, toLoaded);
                    way(edge, y + 5.0F, hostX - 5.0F, hostY + 4.0F, wideAs(from), fastest(from) > 0.0 ? measuredLink : plainLink, did.bytesFetched > 0, fromLoaded);
                    if (did.kernels > 0) {
                        ring(x, y, 1.20F * half, 2.0F, computing);
                        if (timed && longestPart == StepPart::Predict) {
                            ring(x, y, 1.36F * half, 2.0F, slowest);
                        }
                    }
                    board(x, y, half, did.kernels > 0);
                    words(std::format("card {}, {}\nto {}\nback {}{}", i, accelerator.memoryBytes ? amount(static_cast<double>(*accelerator.memoryBytes)) : std::string{"memory unknown"},
                                      measuredWords(to), measuredWords(from), did.kernels > 0 ? "\nthe model runs here" : did.drawn > 0 ? "\nit draws, no model" : ""),
                          x + 1.4F * half, y - 24.0F, x + 1.4F * half + 1.05F * step, y + 32.0F, CaptionPlace::Inside);
                    ++drawn;
                    y += 58.0F;
                }
                const auto when = [&](const std::vector<std::string>& days) { return i < days.size() ? std::string_view{days[i]} : std::string_view{}; };
                const std::string_view whyNot = i < survey_.cardNotes.size() ? std::string_view{survey_.cardNotes[i]} : std::string_view{};
                measureRow(std::format("Host memory to card {}", i), to, whyNot, did.bytesPlaced, when(survey_.cardWhen), toLoaded, when(survey_.cardLoadedWhen), overLink(i, true));
                measureRow(std::format("Card {} to host memory", i), from, whyNot, did.bytesFetched, when(survey_.cardWhen), fromLoaded, when(survey_.cardLoadedWhen), overLink(i, false));
                inset.rows.emplace_back(std::format("Held on card {}", i), heldLine(held, accelerator.memoryBytes, "this card", "not published: no backend on this card said what it takes there",
                                                                                    "What the backend of this card took of its memory"));
                // Said in the line too: a card without room has no picture and no words to say it.
                inset.rows.emplace_back(std::format("Card {}", i), std::format("{}{}", did.kernels > 0 ? "the model runs here; " : did.drawn > 0 ? "it draws, no model; " : "", cardLine(i)));
            }
            if (drawn < otherCards.size()) {
                inset.rows.emplace_back("Not drawn", std::format("{} of the {} cards of this machine: the view has no room for them, and a taller one does", otherCards.size() - drawn, cards.size()));
            }
        }
        if (hasStorage) {
            // The storage of the weights: a module with its chips, its screw and its contacts.
            const float x = storageX;
            const float y = below;
            outline(x - 0.95F * u, y - 0.30F * u, x + 0.95F * u, y + 0.30F * u, 4.0F, 1.8F, stroke);
            disc(x - 0.78F * u, y, 0.09F * u, stroke);
            box(x - 0.56F * u, y - 0.16F * u, x - 0.12F * u, y + 0.16F * u, 1.5F, body);
            box(x + 0.02F * u, y - 0.16F * u, x + 0.36F * u, y + 0.16F * u, 1.5F, body);
            for (const float at : {0.58F, 0.70F, 0.82F}) {
                line(x + at * u, y - 0.16F * u, x + at * u, y + 0.16F * u, 1.6F, stroke);
            }
            words(std::format("storage of the weights\n{}", measuredWords(survey_.storageRead)), x + u + 4.0F, y - 0.30F * size, x + u + 4.0F + (otherCards.empty() ? 1.15F : 0.95F) * step,
                  y + 0.5F * size, CaptionPlace::Inside);
            if (survey_.storage) {
                inset.rows.emplace_back("Storage of the weights",
                                        std::format("{}, file system {}, {}, file of {}",
                                                    survey_.storage->device ? *survey_.storage->device : std::string{"no block device"},
                                                    survey_.storage->fileSystem.empty() ? "unknown" : survey_.storage->fileSystem,
                                                    !survey_.storage->rotational ? "rotation unknown" : *survey_.storage->rotational ? "rotational" : "not rotational",
                                                    amount(static_cast<double>(survey_.storage->fileBytes))));
            }
        }

        // The time of a step along the foot: its parts in their order, against the time between
        // two frames of the source, or against itself when it is the longer of the two.
        {
            const float left = where.x + pad;
            const float right = where.x + where.width - pad;
            const float top = where.y + where.height - 18.0F;
            const float bottom = top + 9.0F;
            const double whole = timing.whole();
            const double full = std::max(whole, timing.period);
            float from = left;
            if (timed && full > 0.0) {
                for (std::size_t part = 0; part < timing.seconds.size(); ++part) {
                    const float to = from + (right - left) * static_cast<float>(timing.seconds[part] / full);
                    if (to - from >= 0.5F) {
                        box(from, top, to, bottom, 0.0F, partColours[part]);
                    }
                    from = to;
                }
                if (timing.behind()) {
                    // Where the time the source allows ends.
                    const float allowed = left + (right - left) * static_cast<float>(timing.period / full);
                    line(allowed, top - 4.0F, allowed, bottom + 4.0F, 2.0F, slowest);
                }
            }
            outline(left, top, right, bottom, 0.0F, 1.0F, barEdge);
            words(describe(timing), left, top - 38.0F, right, top - 2.0F, CaptionPlace::Foot);
            if (timed) {
                inset.rows.emplace_back("A step", std::format("source {:.2f} ms, model {:.2f} ms of which {:.2f} ms waiting for a card, sinks {:.2f} ms, "
                                                              "observation {:.2f} ms: the mean over {} steps, in {:.1f} s",
                                                              timing.seconds[0] * 1e3, timing.seconds[1] * 1e3, timing.waitingForCards * 1e3,
                                                              timing.seconds[2] * 1e3, timing.seconds[3] * 1e3, timing.steps, span));
            }
            inset.rows.emplace_back("The bar", "the parts of a step from left to right: the source in blue, the model in amber, the sinks in green, "
                                               "the observation in violet; its whole width is the time between two frames of the source");
        }
        if (survey_.loadThreads != 0 || !survey_.loadNote.empty()) {
            inset.rows.emplace_back("Under load",
                                    survey_.loadThreads != 0
                                        ? std::format("the orange with a link is the same link while {} other threads each add up the products of two arrays of a million "
                                                      "floats: a load of the workshop's own, and not what the session does{}",
                                                      survey_.loadThreads, survey_.loadNote.empty() ? std::string{} : std::format(". Not measured: {}", survey_.loadNote))
                                        : std::format("not measured: {}", survey_.loadNote));
        }
        inset.rows.emplace_back("The rings", "amber around where the model is computed, red around the longest part of a step");
        inset.rows.emplace_back("The dots", "drawn for the eye while bytes move: their speed says nothing");
        return inset;
    }

private:
    MachineSurvey survey_;
    std::shared_ptr<EventStream> events_;
    std::chrono::steady_clock::time_point opened_{std::chrono::steady_clock::now()};
    mutable std::mutex mutex_;
    mutable std::deque<std::pair<std::chrono::steady_clock::time_point, Totals>> samples_;
};

} // namespace worldbolt::app
