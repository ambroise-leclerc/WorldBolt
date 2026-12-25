// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for a run told again from the file of its events: that its figures are those of
//       the run, that its steps are found and the longest is the longest, that a step is told
//       event by event, and that a file with a gap is told as one.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.events.file;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.run;
import worldbolt.app.eventsread;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;
using std::chrono::microseconds;

const speclab::Register runIsToldAgain{"A run is told again from the file of its events, with the same figures", "app,integration", [] {
    return speclab::Test("APP-EVREAD-001")
        .Then("the file of a run gives what each executor did, what was held and the mean of each part of a step as the run itself says them; its steps are as many as it ran, and hold the kernels of their predictions", [] {
            const TempFile file{"run.wbevents"};
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.model = ModelKind::Learned;
            options.weights = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";
            options.backend = BackendKind::Reference;
            options.frames = 9;
            options.eventsFile = file.path();
            auto run = prepareRun(options, nullptr);
            Assertions::require(run.has_value() && drive(**run, options.frames).has_value(), "the run must be driven");
            const std::shared_ptr<EventStream> stream = (*run)->events;
            Assertions::require(takeDown(std::move(*run)).has_value(), "the run must be taken down, and its file closed");
            const auto report = eventsReadReport(file.path());
            Assertions::require(report.has_value(), "the file must be told: {}", report ? "" : report.error().message);
            // The lines are those of the whole stream, said by the same words.
            const std::string live = eventsReport(*stream, Totals{}, stream->totals());
            const std::string lines = live.substr(live.find('\n') + 1);
            Assertions::assertTrue(!lines.empty() && report->contains(lines), std::format("the figures are those of the stream:\n{}\nand not\n{}", lines, *report));
            Assertions::assertTrue(report->contains("steps       9 whole: half take ") && report->contains("longest     step ") && !report->contains("missing"), *report);

            const auto read = readEvents(file.path());
            Assertions::require(read.has_value(), "the file is read");
            const std::vector<StepRead> steps = stepsOf(*read);
            Assertions::assertEqual(9U, steps.size());
            for (std::size_t i = 0; i < steps.size(); ++i) {
                const auto kernels = std::ranges::count(std::span{read->events}.subspan(steps[i].first, steps[i].last - steps[i].first + 1), EventKind::Kernel, &Event::kind);
                Assertions::assertTrue(steps[i].parts[1].has_value() == (i >= 2) && (i >= 2 ? kernels == 20 : kernels == 0),
                                       std::format("a prediction is made from the third frame on, with its kernels: step {} has {}", i + 1, kernels));
                Assertions::assertTrue(*steps[i].parts[0] + *steps[i].parts[2] + *steps[i].parts[3] + steps[i].parts[1].value_or(std::chrono::nanoseconds{0}) <= steps[i].took,
                                       "a step is no shorter than its parts");
                Assertions::assertTrue(i == 0 || steps[i].first > steps[i - 1].last, "no event is of two steps");
            }
            const auto fifth = eventsReadReport(file.path(), 5);
            Assertions::require(fifth.has_value() && fifth->starts_with("step        5 of 9, ") && fifth->contains("  computed    linear, ") && fifth->contains("  done        brick encoder, which took ") &&
                                    fifth->contains("  done        prediction cut, which took "),
                                "a step is told event by event:\n{}", fifth ? *fifth : fifth.error().message);
            Assertions::assertEqual(static_cast<std::ptrdiff_t>(steps[4].last - steps[4].first + 1 + 2), std::ranges::count(*fifth, '\n'));
            for (const std::uint64_t none : {std::uint64_t{0}, std::uint64_t{10}}) {
                const auto refused = eventsReadReport(file.path(), none);
                Assertions::assertTrue(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument && refused.error().message.contains("9 whole steps"), "a step the file does not have is refused");
            }
            Assertions::assertTrue(!eventsReadReport("/nonexistent/none.wbevents").has_value(), "a file that is not there is told as such");
        })
        .Execute();
}};

const speclab::Register stepsAreFound{"The steps of a file of events are the whole ones, and the longest is said with what it is made of", "app,unit", [] {
    return speclab::Test("APP-EVREAD-002")
        .Then("events that were made up give the steps, the times and the words that are known beforehand; a step cut by a gap is no step; what is of no step is in none", [] {
            // Times in microseconds: a step of 100 from 1000, one of 400 from 2000, one the gap cuts, one of 200 from 5000.
            EventsRead read;
            read.names = {{1, "source"}, {2, "predict"}, {3, "sinks"}, {4, "observe"}, {5, "a card"}, {6, "linear"}, {7, "brick encoder"}};
            read.domains = {{0, "host memory"}, {2, "memory of a card"}};
            const auto add = [&](int at, EventKind kind, std::uint32_t what, int took, std::uint64_t bytes = 0) {
                read.events.push_back({.sequence = read.events.empty() ? 0 : read.events.back().sequence + 1,
                                       .at = microseconds{at},
                                       .kind = kind,
                                       .executor = 5,
                                       .what = what,
                                       .domain = 2,
                                       .bytes = bytes,
                                       .count = 8,
                                       .took = microseconds{took}});
            };
            add(500, EventKind::Reserved, 0, 0, 4096); // before the first step
            add(1010, EventKind::Part, 1, 10);
            add(1020, EventKind::Part, 3, 5);
            add(1100, EventKind::Part, 4, 60);
            add(1500, EventKind::Drawn, 6, 0); // between two steps
            add(2005, EventKind::Placed, 0, 0, 2048); // inside the second: the source was asked at 2000
            add(2010, EventKind::Part, 1, 10);
            add(2100, EventKind::Kernel, 6, 0);
            add(2300, EventKind::Batch, 0, 180);
            add(2301, EventKind::Part, 7, 120);
            add(2310, EventKind::Part, 2, 290);
            add(2320, EventKind::Part, 3, 5);
            add(2400, EventKind::Part, 4, 60);
            add(3010, EventKind::Part, 1, 10);
            const auto cut = read.events.back().sequence;
            add(3400, EventKind::Part, 4, 60);
            read.events.back().sequence = cut + 7; // six events are missing before it
            add(5010, EventKind::Part, 1, 10);
            add(5015, EventKind::Part, 3, 1);
            add(5200, EventKind::Part, 4, 60);
            // A step whose source gave its frame while events were lost: every part is there, and it is not whole.
            add(6010, EventKind::Part, 1, 10);
            read.events.back().sequence += 2;
            add(6015, EventKind::Part, 3, 1);
            add(6900, EventKind::Part, 4, 60);
            const std::vector<StepRead> steps = stepsOf(read);
            Assertions::require(steps.size() == 3, "three steps are whole: {}", steps.size());
            Assertions::assertTrue(steps[0].first == 1 && steps[0].last == 3 && steps[0].took == microseconds{100} && !steps[0].parts[1], "the first made no prediction");
            Assertions::assertTrue(steps[1].first == 5 && steps[1].last == 12 && steps[1].from == microseconds{2000} && steps[1].took == microseconds{400} && steps[1].parts[1] == microseconds{290},
                                   "the second holds what was placed while its source gave its frame, and not what was drawn before it");
            Assertions::assertTrue(steps[2].took == microseconds{200} && steps[2].from == microseconds{5000}, "the third is after the gap");

            // Written and told: the words, and the gap.
            const TempFile file{"made-up.wbevents"};
            {
                std::ofstream out{file.path()};
                out << "WBEVENTS 1\n";
                for (const auto& [number, name] : read.names) {
                    out << std::format("n\t{}\t{}\n", number, name);
                }
                for (const auto& [domain, name] : read.domains) {
                    out << std::format("d\t{}\t{}\n", domain, name);
                }
                std::uint64_t next = 0;
                for (const Event& event : read.events) {
                    if (event.sequence != next) {
                        out << std::format("l\t{}\t{}\n", event.sequence, event.sequence - next);
                    }
                    next = event.sequence + 1;
                    out << std::format("e\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", event.sequence, event.at.count(), toString(event.kind), event.executor, event.what, event.domain, event.bytes,
                                       event.count, event.took.count());
                }
            }
            const auto report = eventsReadReport(file.path());
            Assertions::require(report.has_value(), "the file must be told: {}", report ? "" : report.error().message);
            Assertions::assertTrue(report->contains("; 8 more are missing, which the file says") && report->contains("steps       3 whole: half take 0.20 ms or less, 19 in 20 take 0.40 ms or less") &&
                                       report->contains("longest     step 2, 0.40 ms: source 0.01 ms, predict 0.29 ms, sinks 0.01 ms, observe 0.06 ms"),
                                   *report);
            const auto second = eventsReadReport(file.path(), 2);
            Assertions::require(second.has_value(), "the second step must be told");
            Assertions::assertTrue(second->contains("      0.005 ms  placed      2 KiB in memory of a card\n") && second->contains("      0.100 ms  recorded    linear, 8 elements\n") &&
                                       second->contains("      0.300 ms  batch       8 kernels and drawings handed to a card, waited for 0.18 ms\n") && !second->contains("drawn"),
                                   *second);
        })
        .Then("the command that reads a file goes with no other, and a step without a file is refused", [] {
            const auto parse = [](std::initializer_list<std::string_view> arguments) { return parseOptions(std::vector<std::string_view>{arguments}); };
            const auto both = parse({"--events-read", "a.wbevents", "--events-step", "12"});
            Assertions::assertTrue(both.has_value() && both->eventsRead == "a.wbevents" && both->eventsStep == 12U, "the file and the step are read");
            for (const auto& wrong : std::initializer_list<std::initializer_list<std::string_view>>{{"--events-step", "2"},
                                                                                                    {"--events-read"},
                                                                                                    {"--events-read", "a.wbevents", "--events-step", "0"},
                                                                                                    {"--events-read", "a.wbevents", "--events-step", "x"},
                                                                                                    {"--events-read", "a.wbevents", "--frames", "3"},
                                                                                                    {"--view", "--events-read", "a.wbevents", "--events-file", "./a.wbevents"},
                                                                                                    {"--view", "--events-read", "a.wbevents", "--record", "a.wbevents"}}) {
                Assertions::assertTrue(!parse(wrong).has_value(), "a command line that means nothing is refused");
            }
            const auto shown = parse({"--view", "--source", "simulated", "--events-read", "a.wbevents", "--events-step", "3", "--events-file", "b.wbevents"});
            Assertions::assertTrue(shown.has_value() && shown->view && shown->eventsRead == "a.wbevents" && shown->eventsStep == 3U, "in a window, the run is shown beside a session");
        })
        .Execute();
}};

} // namespace
