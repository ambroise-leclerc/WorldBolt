// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: a run told again from the file of its events (ADR-017, point 7; roadmap, E1): what each
//       executor did, what each memory held, how long its steps took, which was the longest and
//       what it was made of, and one step event by event. Nothing is computed again and no
//       machine is needed: every figure is of the events, by the functions that tell a run as it
//       is made.

export module worldbolt.app.eventsread;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.events.file;
import worldbolt.app.engine;

export namespace worldbolt::app {

/// One step of a session in a file of events.
struct StepRead {
    std::size_t first{0}; ///< The first of its events, by its place among those read.
    std::size_t last{0};  ///< The last: the model observing the frame.
    std::chrono::nanoseconds from{0}; ///< When the source was asked its frame, since the stream was opened.
    std::chrono::nanoseconds took{0}; ///< From there to the end of the observation.
    /// The parts of the step, in the order of the session. Nothing for a prediction that was not made.
    std::array<std::optional<std::chrono::nanoseconds>, 4> parts{};

    static constexpr std::array<std::string_view, 4> partNames{"source", "predict", "sinks", "observe"};
};

/// The steps that are whole in what was read, in their order: from a source asked its frame to the
/// model observing it. A step the file has only a part of, at a gap, or because the session failed
/// in it, is not one of them. What happened between two steps, or before the first, is in none.
[[nodiscard]] std::vector<StepRead> stepsOf(const EventsRead& read) {
    std::array<std::optional<std::uint32_t>, 4> numbers{};
    for (const auto& [number, name] : read.names) {
        for (std::size_t part = 0; part < numbers.size(); ++part) {
            if (name == StepRead::partNames[part]) {
                numbers[part] = number;
            }
        }
    }
    std::vector<StepRead> steps;
    std::optional<StepRead> open;
    for (std::size_t i = 0; i < read.events.size(); ++i) {
        const Event& event = read.events[i];
        if (i > 0 && event.sequence != read.events[i - 1].sequence + 1) {
            open.reset(); // events are missing here, and the step may miss some of its own
        }
        if (event.kind != EventKind::Part) {
            continue;
        }
        const auto part = static_cast<std::size_t>(std::ranges::find(numbers, std::optional{event.what}) - numbers.begin());
        if (part == numbers.size()) {
            continue; // a part of something else than a step: a brick, a stage of a prediction
        }
        if (part == 0) {
            // It is said once the source gave its frame: the step began when it was asked.
            open = StepRead{.first = i, .last = i, .from = event.at - event.took};
            const auto follows = [&](std::size_t at) { return at == 0 ? read.events[at].sequence == 0 : read.events[at].sequence == read.events[at - 1].sequence + 1; };
            while (open->first > 0 && follows(open->first) && read.events[open->first - 1].at >= open->from && (steps.empty() || open->first - 1 > steps.back().last)) {
                --open->first;
            }
            if (!follows(open->first)) {
                open.reset(); // what is missing may have been published while the source gave its frame
            }
        }
        if (!open) {
            continue;
        }
        open->parts[part] = event.took;
        if (part == numbers.size() - 1) {
            open->last = i;
            open->took = event.at - open->from;
            if (open->parts[2]) {
                steps.push_back(*open);
            }
            open.reset();
        }
    }
    return steps;
}

/// What an event says, in words, but for when.
[[nodiscard]] std::string describe(const Event& event, const EventsRead& read) {
    const auto nameOf = [&](std::uint32_t number) {
        const auto found = read.names.find(number);
        return found != read.names.end() && !found->second.empty() ? found->second : std::format("number {}, which the file does not name", number);
    };
    const auto domainOf = [&](std::uint32_t domain) {
        const auto found = read.domains.find(domain);
        return found != read.domains.end() ? found->second : std::format("memory domain {}", domain);
    };
    const auto took = [&] { return milliseconds(std::chrono::duration<double>(event.took).count()); };
    const std::string bytes = byteCount(static_cast<std::int64_t>(std::min<std::uint64_t>(event.bytes, std::numeric_limits<std::int64_t>::max())));
    switch (event.kind) {
    case EventKind::Placed: return std::format("placed      {} in {}", bytes, domainOf(event.domain));
    case EventKind::Fetched: return std::format("fetched     {} from {}", bytes, domainOf(event.domain));
    case EventKind::Kernel:
        return event.took.count() != 0 ? std::format("computed    {}, {} elements, {}", nameOf(event.what), event.count, took())
                                       : std::format("recorded    {}, {} elements", nameOf(event.what), event.count);
    case EventKind::Drawn: return std::format("drawn       {}, up to {} pixels", nameOf(event.what), event.count);
    case EventKind::Batch: return std::format("batch       {} kernels and drawings handed to {}, waited for {}", event.count, nameOf(event.executor), took());
    case EventKind::Reserved: return std::format("reserved    {} in {}", bytes, domainOf(event.domain));
    case EventKind::Released: return std::format("given back  {} in {}", bytes, domainOf(event.domain));
    case EventKind::HandedOver: return std::format("handed over an image in {}, with no byte moved", domainOf(event.domain));
    case EventKind::Part: return std::format("done        {}, which took {}", nameOf(event.what), took());
    }
    return "something this version does not know";
}

/// The lines that tell a run again from its events. With `step`, counted from 1, that step is told
/// event by event instead; fails when the file has no such step.
[[nodiscard]] Result<std::string> eventsReadReport(const std::filesystem::path& path, std::optional<std::uint64_t> step = std::nullopt) {
    const auto read = readEvents(path);
    if (!read) {
        return std::unexpected(read.error());
    }
    const std::vector<StepRead> steps = stepsOf(*read);
    const auto ms = [](std::chrono::nanoseconds span) { return milliseconds(std::chrono::duration<double>(span).count()); };
    const auto partsOf = [&](const StepRead& of) {
        std::string text;
        for (std::size_t part = 0; part < of.parts.size(); ++part) {
            if (of.parts[part]) {
                text += std::format("{}{} {}", text.empty() ? "" : ", ", StepRead::partNames[part], ms(*of.parts[part]));
            }
        }
        return text;
    };
    if (step) {
        if (*step == 0 || *step > steps.size()) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' has {} whole steps: there is no step {}", path.string(), steps.size(), *step));
        }
        const StepRead& of = steps[static_cast<std::size_t>(*step - 1)];
        std::string text = std::format("step        {} of {}, {}: {}\n            began {:.3f} s after the engine was first listened to; each line is said when it was done\n", *step,
                                       steps.size(), ms(of.took), partsOf(of), std::chrono::duration<double>(of.from).count());
        for (std::size_t i = of.first; i <= of.last; ++i) {
            text += std::format("  {:>9.3f} ms  {}\n", std::chrono::duration<double, std::milli>(read->events[i].at - of.from).count(), describe(read->events[i], *read));
        }
        return text;
    }
    const Totals totals = replay(read->events);
    std::string text = std::format("events      {} read from {}", read->events.size(), path.string());
    if (!read->events.empty()) {
        text += std::format(", over {:.2f} s, what prepared the run included", std::chrono::duration<double>(read->events.back().at - read->events.front().at).count());
    }
    text += read->lost == 0 ? "\n" : std::format("; {} more are missing, which the file says: the figures below are without them\n", read->lost);
    text += toldByTheEngine(
        totals, totals,
        [&](std::uint32_t number) {
            const auto found = read->names.find(number);
            return found != read->names.end() ? found->second : std::string{};
        },
        [&](std::uint32_t domain) {
            const auto found = read->domains.find(domain);
            return found != read->domains.end() ? found->second : std::format("memory domain {}", domain);
        });
    if (steps.empty()) {
        return text + "steps       none is whole in this file\n";
    }
    // How long a step takes, from its source to its observation: the middle one, one in twenty, and the longest.
    std::vector<std::chrono::nanoseconds> sorted;
    for (const StepRead& each : steps) {
        sorted.push_back(each.took);
    }
    std::ranges::sort(sorted);
    // The nearest rank: the shortest time that this many steps in a hundred do not exceed.
    const auto at = [&](std::size_t inAHundred) { return sorted[(inAHundred * sorted.size() + 99) / 100 - 1]; };
    text += std::format("steps       {} whole: half take {} or less, 19 in 20 take {} or less\n", steps.size(), ms(at(50)), ms(at(95)));
    const auto longest = std::ranges::max_element(steps, {}, &StepRead::took);
    text += std::format("longest     step {}, {}: {}\n", longest - steps.begin() + 1, ms(longest->took), partsOf(*longest));
    return text;
}

} // namespace worldbolt::app
