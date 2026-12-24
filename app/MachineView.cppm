// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the machine, as a window shows it (ADR-017, points 2 and 6): the processor, host memory,
//       the storage of the weights and each card, as boxes; the links between them, each as wide
//       as the throughput measured on it; what the engine holds in each memory; where the model
//       is computed; and what moves, while it moves.
//
// What is drawn is a fact or says that it is not. A number of the inventory is what the system
// said when the window opened. A throughput is a measure made then, at rest, with the size of
// its transfers and its day; a link that was not measured is drawn thin and says why. What a
// memory holds, what moves and where kernels run are what the engine published (worldbolt.events):
// the memory other programs take, and what moves besides the engine, are not in it. The dots on a
// link are drawn for the eye: they are there while bytes move, and their speed says nothing.

export module worldbolt.app.machineview;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.host;
import worldbolt.compute.vulkan;
import worldbolt.compute.machine;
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
    std::string when{};    ///< The day and time of the measures: "2026-12-24 12:40 UTC".
    double seconds{0.0}; ///< What the measures took.
};

/// Surveys the machine and measures its links, at rest: copies in host memory, transfers between
/// host memory and each card a Vulkan driver shows, and reads of the storage of `weights` when a
/// file is given and a block device is behind it. A link that cannot be measured has its reason.
[[nodiscard]] Result<MachineSurvey> surveyMachineForView(const std::filesystem::path& weights) {
    using namespace worldbolt::compute;
    const auto started = std::chrono::steady_clock::now();
    auto machine = surveyMachine();
    if (!machine) {
        return std::unexpected(machine.error());
    }
    MachineSurvey survey{.machine = std::move(*machine)};
    survey.when = std::format("{:%Y-%m-%d %H:%M} UTC", std::chrono::floor<std::chrono::minutes>(std::chrono::system_clock::now()));
    const Inventory& inventory = survey.machine.inventory;
    const std::vector<std::uint64_t> sizes{256ULL << 10, 16ULL << 20};

    HostCopyOptions copies;
    copies.sizes = sizes;
    copies.passes = 5;
    copies.memoryBudget = std::min<std::uint64_t>(inventory.memory.availableBytes.value_or(inventory.memory.totalBytes) / 8, 1ULL << 30);
    if (auto measured = measureHostCopy(copies); measured) {
        survey.hostCopy = std::move(*measured);
    } else {
        survey.hostCopyNote = measured.error().message;
    }

    survey.cards.resize(inventory.accelerators.size());
    survey.cardNotes.resize(inventory.accelerators.size());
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
        if (auto measured = measureCardLinks(*adapter, transfers); measured) {
            survey.cards[i] = std::move(*measured);
        } else {
            survey.cardNotes[i] = measured.error().message;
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
                reads.sizes = {256ULL << 10, 4ULL << 20};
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

/// What is drawn of the machine: shapes for the card, and words for the page.
struct MachineDrawing {
    std::vector<compute::VulkanBackend::Shape> shapes;
    std::vector<Caption> captions;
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

/// The machine of a survey, drawn with what the engine publishes.
class MachineView {
public:
    // Colours, as a word reads: the opacity, then red, green and blue, which is the low byte.
    static constexpr std::uint32_t boxFill = 0xFF19222BU;
    static constexpr std::uint32_t boxEdge = 0xFF3C4B5AU;
    static constexpr std::uint32_t computing = 0xFFF2CC60U;    ///< The edge of the box where kernels ran: amber.
    static constexpr std::uint32_t measuredLink = 0xC858A6FFU; ///< A link with a measure: blue, translucent.
    static constexpr std::uint32_t unknownLink = 0xFF6E6E6EU;  ///< A link without one: grey, thin.
    static constexpr std::uint32_t moving = 0xFFFFFFFFU;       ///< The dots of what moves.
    static constexpr std::uint32_t barEdge = 0xFF6A7A8AU;
    static constexpr std::uint32_t barFill = 0xFF7EE787U;      ///< What a memory holds: green.
    /// The width of the widest link, and of a link that was not measured, in pixels.
    static constexpr float widestLink = 28.0F;
    static constexpr float unknownWidth = 2.0F;

    /// `events` is where the engine publishes, or nothing: then nothing is said of what it holds,
    /// moves or computes.
    MachineView(MachineSurvey survey, std::shared_ptr<EventStream> events) : survey_{std::move(survey)}, events_{std::move(events)} {}

    [[nodiscard]] const MachineSurvey& survey() const noexcept { return survey_; }

    /// The machine at this instant, for a scene of `width` x `height` pixels. What moved is what
    /// the engine published over about the last second.
    [[nodiscard]] MachineDrawing draw(std::uint32_t width, std::uint32_t height) const {
        const auto now = std::chrono::steady_clock::now();
        Totals totals;
        Totals recent;
        double span = 0.0;
        if (events_) {
            totals = events_->totals();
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
        const double seconds = std::chrono::duration<double>(now - opened_).count();
        return drawWith(width, height, seconds, totals, recent, span);
    }

    /// The same, from totals that are given: `recent` is what happened over the last `span`
    /// seconds, and `seconds` moves the dots.
    [[nodiscard]] MachineDrawing drawWith(std::uint32_t width, std::uint32_t height, double seconds, const Totals& totals, const Totals& recent,
                                          double span) const {
        using Shape = compute::VulkanBackend::Shape;
        using namespace worldbolt::compute;
        MachineDrawing drawing;
        const Inventory& inventory = survey_.machine.inventory;
        const float w = static_cast<float>(width);
        const float h = static_cast<float>(height);
        if (width < 320 || height < 240) {
            return drawing; // too small for a diagram to be read
        }
        struct Box {
            float left, top, right, bottom;
        };
        const auto caption = [&](std::string text, const Box& box, CaptionPlace place) {
            drawing.captions.push_back({.text = std::move(text),
                                        .x = static_cast<double>(box.left / w),
                                        .y = static_cast<double>(box.top / h),
                                        .width = static_cast<double>((box.right - box.left) / w),
                                        .height = static_cast<double>((box.bottom - box.top) / h),
                                        .place = place});
        };
        const auto drawBox = [&](const Box& box, bool computesHere) {
            drawing.shapes.push_back({.x0 = box.left, .y0 = box.top, .x1 = box.right, .y1 = box.bottom, .radius = 10.0F, .colour = boxFill});
            drawing.shapes.push_back({.x0 = box.left,
                                      .y0 = box.top,
                                      .x1 = box.right,
                                      .y1 = box.bottom,
                                      .radius = 10.0F,
                                      .outline = computesHere ? 3.0F : 1.5F,
                                      .colour = computesHere ? computing : boxEdge});
        };
        /// What a memory holds against what it has, along the foot of its box.
        const auto drawHeld = [&](const Box& box, std::int64_t held, std::optional<std::uint64_t> has) {
            const Box bar{box.left + 14.0F, box.bottom - 22.0F, box.right - 14.0F, box.bottom - 12.0F};
            if (has && *has > 0 && held > 0) {
                const float part = std::min(1.0F, static_cast<float>(static_cast<double>(held) / static_cast<double>(*has)));
                drawing.shapes.push_back({.x0 = bar.left, .y0 = bar.top, .x1 = bar.left + (bar.right - bar.left) * part, .y1 = bar.bottom, .colour = barFill});
            }
            drawing.shapes.push_back({.x0 = bar.left, .y0 = bar.top, .x1 = bar.right, .y1 = bar.bottom, .outline = 1.0F, .colour = barEdge});
        };

        // The executors of the stream, by what they are: the processor, or one accelerator.
        const std::size_t accelerators = inventory.accelerators.size();
        std::vector<ExecutorTotals> onCard(accelerators);
        ExecutorTotals onProcessor;
        if (events_) {
            for (const auto& [executor, did] : recent.executors) {
                const std::string name = events_->nameOf(executor);
                ExecutorTotals* where = name.starts_with("processor (") ? &onProcessor : nullptr;
                for (std::size_t i = 0; where == nullptr && i < accelerators; ++i) {
                    if (!inventory.accelerators[i].name.empty() && name.starts_with(inventory.accelerators[i].name)) {
                        // A software adapter is the processor computing through a Vulkan driver.
                        where = inventory.accelerators[i].kind == AdapterKind::Software ? &onProcessor : &onCard[i];
                    }
                }
                if (where != nullptr) {
                    where->kernels += did.kernels;
                    where->drawn += did.drawn;
                    where->bytesPlaced += did.bytesPlaced;
                    where->bytesFetched += did.bytesFetched;
                    where->imagesHandedOver += did.imagesHandedOver;
                }
            }
        }
        const auto computesNow = [&](const ExecutorTotals& did) {
            return did.kernels > 0 ? std::format("\nthe model is computed here: {} kernels in the last {:.1f} s", did.kernels, span) : std::string{};
        };
        const auto heldIn = [&](std::uint32_t domain) {
            const auto found = totals.held.find(domain);
            return found != totals.held.end() ? found->second : std::int64_t{0};
        };
        const auto mostHeldIn = [&](std::uint32_t domain) {
            const auto found = totals.mostHeld.find(domain);
            return found != totals.mostHeld.end() ? found->second : std::int64_t{0};
        };
        const auto heldLine = [&](std::uint32_t domain) {
            return events_ ? std::format("\nheld by the engine: {}, {} at most", amount(static_cast<double>(heldIn(domain))),
                                         amount(static_cast<double>(mostHeldIn(domain))))
                           : std::string{"\nwhat the engine holds here is not told"};
        };

        // Where things are. The top of the scene is left to the panels; three columns below it:
        // the storage, the host with its processor over its memory, the cards.
        std::vector<std::size_t> cards;
        for (std::size_t i = 0; i < accelerators; ++i) {
            if (inventory.accelerators[i].kind != AdapterKind::Software) {
                cards.push_back(i);
            }
        }
        const float margin = 24.0F;
        const float top = std::max(margin, 0.27F * h);
        const float bottom = h - 44.0F;
        const float between = 0.19F * w; // room for the words of a link
        const float column = (w - 2.0F * margin - 2.0F * between) / 3.0F;
        const float middle = margin + column + between;
        const float right = middle + column + between;
        const float tall = bottom - top;
        const Box processor{middle, top, middle + column, top + 0.34F * tall};
        const Box memory{middle, top + 0.50F * tall, middle + column, bottom};
        const Box storage{margin, memory.top, margin + column, bottom};

        // The widest link is the fastest one measured: every width is against it.
        const auto fastest = [](const std::optional<Link>& link) {
            return link && !link->measures.empty() ? link->measures.back().medianBytesPerSecond() : 0.0;
        };
        double scale = std::max(fastest(survey_.hostCopy), fastest(survey_.storageRead));
        for (const std::size_t card : cards) {
            if (survey_.cards[card]) {
                scale = std::max({scale, fastest(survey_.cards[card]->toCard), fastest(survey_.cards[card]->fromCard)});
            }
        }
        /// A link from (x0, y0) to (x1, y1): as wide as its measure, or thin and grey without one;
        /// with dots that go its way while bytes move over it.
        const auto drawLink = [&](float x0, float y0, float x1, float y1, const std::optional<Link>& link, bool bytesMove) {
            const double rate = fastest(link);
            const float wide = rate > 0.0 && scale > 0.0 ? std::max(unknownWidth, widestLink * static_cast<float>(rate / scale)) : unknownWidth;
            drawing.shapes.push_back({.kind = Shape::Kind::Line,
                                      .x0 = x0,
                                      .y0 = y0,
                                      .x1 = x1,
                                      .y1 = y1,
                                      .radius = wide / 2.0F,
                                      .colour = rate > 0.0 ? measuredLink : unknownLink});
            if (bytesMove) {
                constexpr int dots = 5;
                const float phase = static_cast<float>(seconds * 0.7 - std::floor(seconds * 0.7));
                for (int dot = 0; dot < dots; ++dot) {
                    const float along = (static_cast<float>(dot) + phase) / static_cast<float>(dots);
                    const float x = x0 + (x1 - x0) * along;
                    const float y = y0 + (y1 - y0) * along;
                    drawing.shapes.push_back({.x0 = x - 3.5F, .y0 = y - 3.5F, .x1 = x + 3.5F, .y1 = y + 3.5F, .radius = 3.5F, .colour = moving});
                }
            }
        };
        /// The words of a link: its measure with its size, its conditions and its day, or why it
        /// has none; then what the engine moved over it.
        const auto linkWords = [&](std::string_view what, const std::optional<Link>& link, std::string_view whyNot, std::string_view nowLine) {
            std::string text{what};
            if (link && !link->measures.empty()) {
                const LinkMeasure& measure = link->measures.back();
                text += std::format("\n{} at {} a transfer (median of {})\nmeasured at rest, {}", throughput(measure.medianBytesPerSecond()),
                                    amount(static_cast<double>(measure.transferBytes)), measure.passes, survey_.when);
            } else {
                text += std::format("\nnot measured: {}", whyNot.empty() ? std::string_view{"unknown"} : whyNot);
            }
            if (!nowLine.empty()) {
                text += std::format("\n{}", nowLine);
            }
            return text;
        };
        const auto movedLine = [&](std::uint64_t bytes) {
            if (!events_) {
                return std::string{};
            }
            return span > 0.0 && bytes > 0 ? std::format("now: {} over the last {:.1f} s", throughput(static_cast<double>(bytes) / span), span)
                                            : std::string{"now: nothing moves"};
        };

        // Links first, so that the boxes are drawn over their ends.
        {
            // The words of this link are beside it, in the left half of the space between the two boxes.
            const float x = processor.left + 0.78F * (processor.right - processor.left);
            drawLink(x, processor.bottom, x, memory.top, survey_.hostCopy, false);
            caption(linkWords("copies in host memory", survey_.hostCopy, survey_.hostCopyNote, ""),
                    {processor.left, processor.bottom, x - widestLink, memory.top}, CaptionPlace::Middle);
        }
        if (survey_.storage || !survey_.storageNote.empty()) {
            // The link runs low between the two boxes, its words above it.
            const float y = memory.top + 0.78F * (memory.bottom - memory.top);
            drawLink(storage.right, y, memory.left, y, survey_.storageRead, false);
            caption(linkWords("reads of the weights file", survey_.storageRead, survey_.storageNote,
                              "what is read is not published by the engine"),
                    {storage.right, memory.top, memory.left, y - widestLink}, CaptionPlace::Middle);
        }
        // The cards are beside host memory, the first level with it so that its links run straight,
        // the others above. Each has two links with host memory, one each way.
        std::vector<Box> cardBoxes;
        for (std::size_t n = 0; n < cards.size(); ++n) {
            const float each = std::min(memory.bottom - memory.top, (tall - 16.0F * static_cast<float>(cards.size() - 1)) / static_cast<float>(cards.size()));
            const float cardBottom = bottom - static_cast<float>(n) * (each + 16.0F);
            const Box box{right, cardBottom - each, right + column, cardBottom};
            cardBoxes.push_back(box);
            const std::size_t card = cards[n];
            const std::optional<Link> to = survey_.cards[card] ? std::optional<Link>{survey_.cards[card]->toCard} : std::nullopt;
            const std::optional<Link> from = survey_.cards[card] ? std::optional<Link>{survey_.cards[card]->fromCard} : std::nullopt;
            const float y = 0.5F * (box.top + box.bottom);
            const float hostY = std::clamp(y, memory.top + 30.0F, memory.bottom - 30.0F);
            const float apart = widestLink * 0.75F;
            drawLink(memory.right, hostY - apart, box.left, y - apart, to, onCard[card].bytesPlaced > 0);
            drawLink(box.left, y + apart, memory.right, hostY + apart, from, onCard[card].bytesFetched > 0);
            // The words of the link to the card are above the pair, those of the link back below it.
            const float reach = 0.5F * each + 60.0F;
            caption(linkWords("host memory to the card", to, survey_.cardNotes[card], movedLine(onCard[card].bytesPlaced)),
                    {memory.right, y - reach, box.left, y - apart - widestLink}, CaptionPlace::Middle);
            caption(linkWords("the card to host memory", from, survey_.cardNotes[card], movedLine(onCard[card].bytesFetched)),
                    {memory.right, y + apart + widestLink, box.left, y + reach}, CaptionPlace::Middle);
        }

        // The boxes, and what is known of each.
        {
            const Processor& found = inventory.processor;
            std::string units;
            for (const VectorUnit& unit : found.vectorUnits) {
                units += std::format("{}{} {} bits", units.empty() ? "" : ", ", unit.name, unit.bits);
            }
            drawBox(processor, onProcessor.kernels > 0);
            caption(std::format("Processor\n{}\n{} logical processors{}\nvector units: {}{}", found.name, found.logicalProcessors,
                                found.cores ? std::format(", {} cores", *found.cores) : std::string{}, units.empty() ? "none found" : units,
                                computesNow(onProcessor)),
                    processor, CaptionPlace::Inside);
        }
        {
            drawBox(memory, false);
            drawHeld(memory, heldIn(hostDomain.value), inventory.memory.totalBytes);
            caption(std::format("Host memory\n{}{}, when the window opened{}", amount(static_cast<double>(inventory.memory.totalBytes)),
                                inventory.memory.availableBytes
                                    ? std::format(", {} available", amount(static_cast<double>(*inventory.memory.availableBytes)))
                                    : std::string{", available unknown"},
                                heldLine(hostDomain.value)),
                    memory, CaptionPlace::Inside);
        }
        if (survey_.storage) {
            drawBox(storage, false);
            caption(std::format("Storage of the weights\n{}, file system {}\n{}\nfile of {}",
                                survey_.storage->device ? *survey_.storage->device : std::string{"no block device"},
                                survey_.storage->fileSystem.empty() ? "unknown" : survey_.storage->fileSystem,
                                !survey_.storage->rotational ? "rotation unknown" : *survey_.storage->rotational ? "rotational" : "not rotational",
                                amount(static_cast<double>(survey_.storage->fileBytes))),
                    storage, CaptionPlace::Inside);
        }
        for (std::size_t n = 0; n < cards.size(); ++n) {
            const Accelerator& accelerator = inventory.accelerators[cards[n]];
            drawBox(cardBoxes[n], onCard[cards[n]].kernels > 0);
            drawHeld(cardBoxes[n], heldIn(accelerator.domain.value), accelerator.memoryBytes);
            caption(std::format("Card\n{}\nmemory {}, {} when the window opened{}{}{}", accelerator.name,
                                accelerator.memoryBytes ? amount(static_cast<double>(*accelerator.memoryBytes)) : std::string{"unknown"},
                                accelerator.availableBytes
                                    ? std::format("{} available to this program", amount(static_cast<double>(*accelerator.availableBytes)))
                                    : std::string{"available unknown"},
                                accelerator.domain == hostDomain ? std::string{"\nit draws from host memory"} : heldLine(accelerator.domain.value),
                                onCard[cards[n]].imagesHandedOver > 0
                                    ? std::format("\nit draws the windows: {} images handed over in the last {:.1f} s, no byte moved",
                                                  onCard[cards[n]].imagesHandedOver, span)
                                    : std::string{},
                                computesNow(onCard[cards[n]])),
                    cardBoxes[n], CaptionPlace::Inside);
        }
        return drawing;
    }

private:
    MachineSurvey survey_;
    std::shared_ptr<EventStream> events_;
    std::chrono::steady_clock::time_point opened_{std::chrono::steady_clock::now()};
    mutable std::mutex mutex_;
    mutable std::deque<std::pair<std::chrono::steady_clock::time_point, Totals>> samples_;
};

} // namespace worldbolt::app
