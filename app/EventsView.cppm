// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: a run told again in a window, from the file of its events (ADR-017, point 7; roadmap, E1):
//       its steps as bars, as long as they took, and one of them laid out over its own time, what
//       each executor did on a line of its own, whole or played slowly. Nothing is computed again,
//       and nothing of it is of the session the window runs: the file may be of another machine.
//
// Every figure is of the events of the file, read by `worldbolt.app.eventsread`. The words are
// written here; a page only places them.

export module worldbolt.app.eventsview;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.events.file;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.engine;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.eventsread;

export namespace worldbolt::app {

/// A run read from the file of its events, with its whole steps.
struct RunRead {
    std::filesystem::path file{};
    EventsRead read{};
    std::vector<StepRead> steps{}; ///< Never empty.
    std::size_t longest{0};        ///< The step that took the longest, the first of them.
    /// What each memory domain held once each step was over. Empty when the file misses events: a sum would be wrong.
    std::vector<std::map<std::uint32_t, std::int64_t>> heldAfter{};
};

/// Reads a run to be shown. Fails for a file that is not one of events, and for one without a whole step.
[[nodiscard]] Result<RunRead> readRun(const std::filesystem::path& file) {
    auto read = readEvents(file);
    if (!read) {
        return std::unexpected(read.error());
    }
    RunRead run{.file = file, .read = std::move(*read)};
    run.steps = stepsOf(run.read);
    if (run.steps.empty()) {
        return fail(ErrorCode::InvalidArgument, std::format("'{}' holds no whole step: there is no run to show", file.string()));
    }
    run.longest = static_cast<std::size_t>(std::ranges::max_element(run.steps, {}, &StepRead::took) - run.steps.begin());
    if (run.read.lost == 0) {
        Totals totals;
        std::size_t at = 0;
        for (const StepRead& step : run.steps) {
            for (; at <= step.last; ++at) {
                totals.add(run.read.events[at]);
            }
            run.heldAfter.push_back(totals.held);
        }
    }
    return run;
}

/// What is shown of a run: a step, whole or up to a time since it began.
struct RunMoment {
    std::size_t step{0};
    std::optional<std::chrono::nanoseconds> within{}; ///< Nothing: the whole step.

    bool operator==(const RunMoment&) const = default;
};

/// How long a step lasts when it is played, whatever it took: slowed so that it can be followed.
constexpr double secondsAStep = 6.0;

/// What is shown `seconds` after a run was played from step `from`: one step after the other, each over
/// `secondsAStep`, then the last one whole.
[[nodiscard]] RunMoment playedAt(const RunRead& run, std::size_t from, double seconds) {
    const double passed = std::max(seconds, 0.0) / secondsAStep;
    const std::size_t last = run.steps.size() - 1;
    if (passed >= static_cast<double>(run.steps.size() - std::min(from, last))) {
        return {.step = last};
    }
    const std::size_t step = std::min(from, last) + static_cast<std::size_t>(passed);
    const double part = passed - std::floor(passed);
    return {.step = step, .within = std::chrono::nanoseconds{static_cast<std::int64_t>(part * static_cast<double>(run.steps[step].took.count()))}};
}

/// The colours of the view of a run, as a word reads: opacity, red, green, blue.
struct RunColours {
    static constexpr std::uint32_t step = 0xFF4A5B6CU;     ///< The bar of a step.
    static constexpr std::uint32_t shown = 0xFFF2CC60U;    ///< The one that is laid out: amber.
    static constexpr std::uint32_t longest = 0xFFFF7B72U;  ///< The end of the longest: red.
    static constexpr std::uint32_t part = 0xFF7D8894U;     ///< A part of the step.
    static constexpr std::uint32_t computed = 0xFF58A6FFU; ///< A kernel, or a batch waited for: blue.
    static constexpr std::uint32_t placed = 0xFF7EE787U;   ///< Bytes placed where an executor computes: green.
    static constexpr std::uint32_t fetched = 0xFFD2A8FFU;  ///< And brought back: violet.
    static constexpr std::uint32_t recorded = 0xFF4F7CA8U; ///< A kernel recorded, or something drawn: no time of its own.
    static constexpr std::uint32_t line = 0xFF2B3640U;     ///< The line of an executor.
    static constexpr std::uint32_t now = 0xFFFFFFFFU;      ///< Where a step that is played is.
};

/// The least area in which a run is drawn; in a smaller one it says so.
constexpr float runLeastWidth = 460.0F;
constexpr float runLeastHeight = 250.0F;
/// The most executors that have a line of their own in the view; the lines of the view say when there are more.
constexpr std::size_t mostExecutorsDrawn = 4;

/// Where the bars of the steps are, and how many steps each stands for.
struct RunBars {
    Area where{};
    std::size_t each{1}; ///< Steps a bar stands for: as high as the longest of them.
    std::size_t bars{0};
    float pitch{0.0F};
};

[[nodiscard]] RunBars barsOf(Area where, std::size_t steps) {
    const float pad = 14.0F;
    RunBars bars{.where = {where.x + pad, where.y + pad + 18.0F, where.width - 2.0F * pad, std::clamp(0.2F * where.height, 36.0F, 90.0F)}};
    const auto most = static_cast<std::size_t>(std::max(bars.where.width / 4.0F, 1.0F));
    bars.each = (steps + most - 1) / most;
    bars.bars = (steps + bars.each - 1) / bars.each;
    bars.pitch = std::min(bars.where.width / static_cast<float>(bars.bars), 24.0F);
    return bars;
}

/// The step a point of the view stands for: that of the bar it is over, the longest one when a bar stands for several.
[[nodiscard]] std::optional<std::size_t> stepAt(Area where, const RunRead& run, float x, float y) {
    if (where.width < runLeastWidth || where.height < runLeastHeight) {
        return std::nullopt;
    }
    const RunBars bars = barsOf(where, run.steps.size());
    if (x < bars.where.x || y < bars.where.y || y >= bars.where.y + bars.where.height) {
        return std::nullopt;
    }
    const auto bar = static_cast<std::size_t>((x - bars.where.x) / bars.pitch);
    if (bar >= bars.bars) {
        return std::nullopt;
    }
    const auto first = run.steps.begin() + static_cast<std::ptrdiff_t>(bar * bars.each);
    const auto last = run.steps.begin() + static_cast<std::ptrdiff_t>(std::min((bar + 1) * bars.each, run.steps.size()));
    return static_cast<std::size_t>(std::ranges::max_element(first, last, {}, &StepRead::took) - run.steps.begin());
}

/// The view of a run in an area of a scene: a bar for each step along the top, as high as it is long,
/// and under them the step of `moment` over its own time, from the source being asked its frame to the
/// end of the observation. Its parts are the first line, and each executor has a line after them. A
/// step that is played is drawn up to where it is. What the parts are made of, the stages of a
/// prediction and its bricks, is said once they are all over: the events say how long each took and
/// not when, so that it is in the lines and not on the time of the step. The words are asked by the
/// page less often than the shapes are drawn: what they say of a step that is played follows it.
[[nodiscard]] DeviceDrawing drawRun(Area where, const RunRead& run, const RunMoment& moment) {
    using Shape = compute::VulkanBackend::Shape;
    DeviceDrawing drawing;
    if (where.width <= 0.0F || where.height <= 0.0F || run.steps.empty()) {
        return drawing;
    }
    std::vector<Shape>& shapes = drawing.shapes;
    const auto words = [&](std::string text, float left, float top, float right, float bottom, CaptionPlace place) {
        drawing.captions.push_back({.text = std::move(text),
                                    .x = static_cast<double>((left - where.x) / where.width),
                                    .y = static_cast<double>((top - where.y) / where.height),
                                    .width = static_cast<double>((right - left) / where.width),
                                    .height = static_cast<double>((bottom - top) / where.height),
                                    .place = place});
    };
    const auto box = [&](float x0, float y0, float x1, float y1, float radius, std::uint32_t colour) {
        shapes.push_back({.x0 = x0, .y0 = y0, .x1 = x1, .y1 = y1, .radius = radius, .colour = colour});
    };
    const auto ms = [](std::chrono::nanoseconds span) { return milliseconds(std::chrono::duration<double>(span).count()); };
    const std::size_t chosen = std::min(moment.step, run.steps.size() - 1);
    const StepRead& step = run.steps[chosen];
    const std::span<const Event> events = std::span{run.read.events}.subspan(step.first, step.last - step.first + 1);
    const std::chrono::nanoseconds until = std::min(moment.within.value_or(step.took), step.took);

    // The lines, the same whatever is drawn.
    std::string parts;
    for (std::size_t part = 0; part < step.parts.size(); ++part) {
        if (step.parts[part]) {
            parts += std::format("{}{} {}", parts.empty() ? "" : ", ", StepRead::partNames[part], ms(*step.parts[part]));
        }
    }
    drawing.rows.emplace_back("Run", std::format("{} whole steps read from {}: it is over, nothing of it is computed again, and it may be of another machine than this one", run.steps.size(),
                                                 run.file.string()));
    drawing.rows.emplace_back("Step shown", std::format("{} of {}, {}: {}", chosen + 1, run.steps.size(), ms(step.took), parts));
    drawing.rows.emplace_back("Longest", std::format("step {}, {}", run.longest + 1, ms(run.steps[run.longest].took)));
    // Who did something in the step, in the order they first did.
    std::vector<std::uint32_t> executors;
    for (const Event& event : events) {
        if (event.executor != 0 && event.kind != EventKind::Part && !std::ranges::contains(executors, event.executor)) {
            executors.push_back(event.executor);
        }
    }
    const auto nameOf = [&](std::uint32_t number) {
        const auto found = run.read.names.find(number);
        return found != run.read.names.end() && !found->second.empty() ? found->second : std::format("number {}, which the file does not name", number);
    };
    const Totals did = replay(events);
    // What the parts are made of, in the order it was said.
    const auto isOfTheStep = [&](const Event& event) {
        const auto found = run.read.names.find(event.what);
        return found != run.read.names.end() && std::ranges::contains(StepRead::partNames, std::string_view{found->second});
    };
    std::string inside;
    for (const Event& event : events) {
        if (event.kind == EventKind::Part && !isOfTheStep(event)) {
            inside += std::format("{}{} {}", inside.empty() ? "" : ", ", nameOf(event.what), ms(event.took));
        }
    }
    if (!inside.empty()) {
        drawing.rows.emplace_back("Inside the parts", inside + ": how long each took, said when all were over, and not when it was");
    }
    for (const std::uint32_t executor : executors) {
        const ExecutorTotals& of = did.executors.contains(executor) ? did.executors.at(executor) : ExecutorTotals{};
        const auto bytes = [](std::uint64_t count) { return byteCount(static_cast<std::int64_t>(std::min<std::uint64_t>(count, std::numeric_limits<std::int64_t>::max()))); };
        drawing.rows.emplace_back(nameOf(executor), std::format("in this step: {} kernels, {} batches, {} computing or waited for, {} placed, {} fetched{}", of.kernels, of.batches, ms(of.computing),
                                                                bytes(of.bytesPlaced), bytes(of.bytesFetched), of.drawn != 0 ? std::format(", {} things drawn for a window", of.drawn) : ""));
    }
    for (const auto& [ends, link] : did.links) {
        drawing.rows.emplace_back(std::format("{} to {}", run.read.domainName(ends.from), run.read.domainName(ends.to)), std::format("in this step: {}", toldOf(link)));
    }
    if (run.heldAfter.empty()) {
        drawing.rows.emplace_back("Held", std::format("not known: the file says that {} events are missing", run.read.lost));
    } else {
        for (const auto& [domain, held] : run.heldAfter[chosen]) {
            drawing.rows.emplace_back(std::format("Held in {}", run.read.domainName(domain)),
                                      std::format("{} once this step was over", byteCount(held)));
        }
    }

    box(where.x, where.y, where.x + where.width, where.y + where.height, 10.0F, DeviceColours::backdrop);
    if (where.width < runLeastWidth || where.height < runLeastHeight) {
        words("this view is too small for a run: enlarge it", where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F, where.y + where.height - 8.0F, CaptionPlace::Inside);
        return drawing;
    }

    // The steps, each as high as it is long beside the longest.
    const RunBars bars = barsOf(where, run.steps.size());
    const double most = std::max(static_cast<double>(run.steps[run.longest].took.count()), 1.0);
    const float foot = bars.where.y + bars.where.height;
    for (std::size_t bar = 0; bar < bars.bars; ++bar) {
        const std::size_t first = bar * bars.each;
        const std::size_t end = std::min(first + bars.each, run.steps.size());
        std::chrono::nanoseconds longest{0};
        for (std::size_t each = first; each < end; ++each) {
            longest = std::max(longest, run.steps[each].took);
        }
        const float height = std::max(1.0F, bars.where.height * static_cast<float>(static_cast<double>(longest.count()) / most));
        const float left = bars.where.x + static_cast<float>(bar) * bars.pitch;
        const float right = left + std::max(bars.pitch - 1.0F, 1.0F);
        box(left, foot - height, right, foot, 0.0F, chosen >= first && chosen < end ? RunColours::shown : RunColours::step);
        if (run.longest >= first && run.longest < end) {
            box(left, foot - height, right, foot - height + 2.0F, 0.0F, RunColours::longest);
        }
    }
    words(std::format("{} steps{}, the longest {} (red, step {})", run.steps.size(), bars.each > 1 ? std::format(", a bar for {} as high as the longest of them", bars.each) : std::string{},
                      ms(run.steps[run.longest].took), run.longest + 1),
          bars.where.x, where.y + 8.0F, bars.where.x + bars.where.width, bars.where.y - 2.0F, CaptionPlace::Told);

    // The step over its own time.
    const float labels = std::clamp(0.24F * where.width, 110.0F, 190.0F);
    const float left = where.x + 14.0F + labels;
    const float right = where.x + where.width - 16.0F;
    const float top = foot + 26.0F;
    const float bottom = where.y + where.height - 40.0F;
    const std::size_t drawn = std::min(executors.size(), mostExecutorsDrawn);
    const float lane = (bottom - top) / static_cast<float>(1 + drawn);
    const double whole = std::max(static_cast<double>(step.took.count()), 1.0);
    const auto atTime = [&](std::chrono::nanoseconds since) {
        return left + (right - left) * static_cast<float>(std::clamp(static_cast<double>(since.count()) / whole, 0.0, 1.0));
    };
    words(std::format("step {} of {}: {}{}", chosen + 1, run.steps.size(), ms(step.took),
                      moment.within ? std::format("; played {} times slower", std::llround(secondsAStep * 1e9 / whole)) : std::string{}),
          where.x + 14.0F, foot + 6.0F, right, top - 2.0F, CaptionPlace::Told);
    for (std::size_t line = 0; line < 1 + drawn; ++line) {
        const float y = top + (static_cast<float>(line) + 0.5F) * lane;
        shapes.push_back({.kind = Shape::Kind::Line, .x0 = left, .y0 = y, .x1 = right, .y1 = y, .radius = 0.6F, .colour = RunColours::line});
        words(line == 0 ? std::string{"the step"} : nameOf(executors[line - 1]), where.x + 14.0F, y - 0.5F * lane, left - 8.0F, y + 0.5F * lane,
              CaptionPlace::Middle);
    }
    const Event* last = nullptr;
    for (const Event& event : events) {
        const std::chrono::nanoseconds ended = event.at - step.from;
        const std::chrono::nanoseconds began = ended - event.took;
        // What has a time is drawn while it lasts; it was only published once it was over.
        if (began > until || (event.took.count() == 0 && ended > until)) {
            continue;
        }
        if (ended <= until && (event.kind != EventKind::Part || isOfTheStep(event))) {
            last = &event;
        }
        std::size_t line = 0;
        std::uint32_t colour = 0;
        if (event.kind == EventKind::Part) {
            if (!isOfTheStep(event)) {
                continue;
            }
            colour = RunColours::part;
        } else {
            const auto who = std::ranges::find(executors, event.executor);
            if (who == executors.end() || static_cast<std::size_t>(who - executors.begin()) >= drawn || event.kind == EventKind::Reserved || event.kind == EventKind::Released) {
                continue; // memory taken or given back is in the lines, not on the time of the step
            }
            line = 1 + static_cast<std::size_t>(who - executors.begin());
            colour = event.kind == EventKind::Placed || event.kind == EventKind::Read ? RunColours::placed
                     : event.kind == EventKind::Fetched ? RunColours::fetched
                     : event.took.count() != 0          ? RunColours::computed
                                                        : RunColours::recorded;
        }
        const float middle = top + (static_cast<float>(line) + 0.5F) * lane;
        const float x0 = atTime(began);
        const float x1 = atTime(std::min(ended, until));
        if (event.took.count() != 0) {
            // A thin edge is left between one and the next.
            box(x0, middle - 0.28F * lane, std::max(x1 - 0.8F, x0 + 1.2F), middle + 0.28F * lane, 0.0F, colour);
        } else {
            const float reach = event.kind == EventKind::Placed || event.kind == EventKind::Fetched ? 0.4F : 0.18F;
            shapes.push_back({.kind = Shape::Kind::Line, .x0 = x1, .y0 = middle - reach * lane, .x1 = x1, .y1 = middle + reach * lane, .radius = 0.8F, .colour = colour});
        }
    }
    if (moment.within) {
        const float x = atTime(until);
        shapes.push_back({.kind = Shape::Kind::Line, .x0 = x, .y0 = top, .x1 = x, .y1 = bottom, .radius = 0.8F, .colour = RunColours::now});
    }
    const std::string foremost = moment.within ? std::string{"last over: "} + (last != nullptr ? describe(*last, run.read) : std::string{"nothing yet, the source was asked its frame"})
                                               : std::format("{}{}", parts, executors.size() > drawn ? std::format("; {} more executors have no line here", executors.size() - drawn) : "");
    words(std::format("{}\nblue: computed; dark: recorded or drawn; green: placed or read; violet: fetched", foremost), where.x + 14.0F, bottom + 4.0F, right, where.y + where.height - 4.0F, CaptionPlace::Told);
    return drawing;
}

} // namespace worldbolt::app
