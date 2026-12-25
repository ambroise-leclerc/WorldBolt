// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the view of a run told again: that a step is as high as it is long, that what
//       happened in it is drawn when it happened, that a step played is drawn up to where it is, and
//       that a file with nothing to show is refused.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.events.file;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.eventsread;
import worldbolt.app.eventsview;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;
using std::chrono::microseconds;
using Shape = compute::VulkanBackend::Shape;

/// The text of a file of events, made up line by line; times in microseconds.
struct MadeUp {
    std::string text{"WBEVENTS 1\nn\t1\tsource\nn\t2\tpredict\nn\t3\tsinks\nn\t4\tobserve\nn\t5\ta card\nn\t6\tlinear\nn\t7\tbrick encoder\nd\t2\tmemory of a card\n"};
    std::uint64_t next{0};

    void add(int at, EventKind kind, std::uint32_t what, int took, std::uint64_t bytes = 0) {
        text += std::format("e\t{}\t{}\t{}\t{}\t{}\t2\t{}\t8\t{}\n", next++, at * 1000, toString(kind), kind == EventKind::Part ? 0 : 5, what, bytes, took * 1000);
    }
    void gap(std::uint64_t missing) {
        next += missing;
        text += std::format("l\t{}\t{}\n", next, missing);
    }
    /// A step of three parts, `took` long from `at`.
    void plain(int at, int took) {
        add(at + 1, EventKind::Part, 1, 1);
        add(at + 2, EventKind::Part, 3, 1);
        add(at + took, EventKind::Part, 4, 1);
    }
    [[nodiscard]] Result<RunRead> read() const {
        const TempFile file{"made-up.wbevents"};
        std::ofstream{file.path()} << text;
        return readRun(file.path());
    }
};

const speclab::Register laysARunOut{"A run told again is laid out by its own times", "app,unit", [] {
    return speclab::Test("APP-EVVIEW-001")
        .Then("the bar of a step is as high as the step is long; what happened in the step shown is where it happened, on the line of who did it; played, it is drawn up to where it is; and what each memory held is said, or said to be unknown", [] {
            MadeUp made;
            made.add(500, EventKind::Reserved, 0, 0, 4096); // before the first step
            made.plain(1000, 100);
            made.add(2005, EventKind::Placed, 0, 0, 2048);
            made.add(2010, EventKind::Part, 1, 10);
            made.add(2100, EventKind::Kernel, 6, 0);
            made.add(2300, EventKind::Batch, 0, 180);
            made.add(2301, EventKind::Part, 7, 120);
            made.add(2305, EventKind::Fetched, 0, 0, 512);
            made.add(2306, EventKind::Reserved, 0, 0, 1024);
            made.add(2310, EventKind::Part, 2, 290);
            made.add(2320, EventKind::Part, 3, 5);
            made.add(2400, EventKind::Part, 4, 60);
            made.plain(5000, 200);
            const auto run = made.read();
            Assertions::require(run.has_value(), "the run must be read: {}", run ? "" : run.error().message);
            Assertions::require(run->steps.size() == 3 && run->longest == 1 && run->heldAfter.size() == 3, "three steps, the second the longest");

            const Area where{10.0F, 20.0F, 800.0F, 400.0F};
            const auto of = [](const DeviceDrawing& drawing, std::uint32_t colour) {
                std::vector<Shape> found;
                std::ranges::copy_if(drawing.shapes, std::back_inserter(found), [&](const Shape& shape) { return shape.colour == colour; });
                return found;
            };
            const auto rowOf = [](const DeviceDrawing& drawing, std::string_view label) {
                const auto found = std::ranges::find(drawing.rows, label, [](const auto& row) { return std::string_view{row.first}; });
                return found != drawing.rows.end() ? found->second : std::string{};
            };
            const DeviceDrawing second = drawRun(where, *run, {.step = 1});
            const auto others = of(second, RunColours::step);
            const auto shown = of(second, RunColours::shown);
            Assertions::require(others.size() == 2 && shown.size() == 1 && of(second, RunColours::longest).size() == 1, "a bar for each step, the one shown apart");
            const float high = shown[0].y1 - shown[0].y0;
            Assertions::assertNear(0.25, static_cast<double>((others[0].y1 - others[0].y0) / high), 1e-5, "a step four times shorter is four times lower");
            Assertions::assertNear(0.5, static_cast<double>((others[1].y1 - others[1].y0) / high), 1e-5, "and one of half the time half as high");

            // The step has 400 microseconds between the two ends of its line.
            const auto lines = of(second, RunColours::line);
            Assertions::require(lines.size() == 2, "the step, and one executor: {}", lines.size());
            const auto at = [&](double microsecond) { return static_cast<double>(lines[0].x0) + microsecond / 400.0 * static_cast<double>(lines[0].x1 - lines[0].x0); };
            const auto isAt = [&](const std::vector<Shape>& found, double began, double ended, std::size_t line, std::string_view what) {
                Assertions::require(found.size() == 1, "{} is drawn once: {}", what, found.size());
                Assertions::assertNear(at(began), static_cast<double>(found[0].x0), 0.01, std::format("{} begins when it did", what));
                Assertions::assertNear(at(ended), static_cast<double>(found[0].x1), 1.0, std::format("{} ends when it did", what));
                Assertions::assertTrue(found[0].y0 < lines[line].y0 && found[0].y1 > lines[line].y0, std::format("{} is on its line", what));
            };
            isAt(of(second, RunColours::computed), 120.0, 300.0, 1, "the batch");
            isAt(of(second, RunColours::placed), 5.0, 5.0, 1, "what was placed");
            isAt(of(second, RunColours::fetched), 305.0, 305.0, 1, "what was fetched");
            isAt(of(second, RunColours::recorded), 100.0, 100.0, 1, "the kernel recorded");
            Assertions::assertTrue(rowOf(second, "Inside the parts") == "brick encoder 0.12 ms: how long each took, said when all were over, and not when it was" && rowOf(drawRun(where, *run, {.step = 0}), "Inside the parts").empty(),
                                   "a brick is said to have taken what it took, and is not put on the time of the step");
            Assertions::assertTrue(of(second, RunColours::part).size() == 4 && of(second, RunColours::now).empty(), "its four parts, and no moment of it");
            Assertions::assertTrue(rowOf(second, "Step shown") == "2 of 3, 0.40 ms: source 0.01 ms, predict 0.29 ms, sinks 0.01 ms, observe 0.06 ms", rowOf(second, "Step shown"));
            Assertions::assertTrue(rowOf(second, "a card").contains("1 kernels, 1 batches, 0.18 ms computing or waited for, 2 KiB placed, 512 B fetched"), rowOf(second, "a card"));
            Assertions::assertTrue(rowOf(second, "host memory to memory of a card") == "in this step: 2 KiB in one transfer" && rowOf(second, "memory of a card to host memory") == "in this step: 512 B in one transfer",
                                   "and over which link");
            Assertions::assertTrue(rowOf(second, "Held in memory of a card").starts_with("5 KiB") && rowOf(drawRun(where, *run, {.step = 0}), "Held in memory of a card").starts_with("4 KiB"), "what was held then");

            // Played: at 200 microseconds the batch is half way through what it had left, and nothing after it is there.
            const DeviceDrawing played = drawRun(where, *run, {.step = 1, .within = microseconds{200}});
            isAt(of(played, RunColours::computed), 120.0, 200.0, 1, "the batch, so far");
            Assertions::assertTrue(of(played, RunColours::fetched).empty() && of(played, RunColours::placed).size() == 1 && of(played, RunColours::part).size() == 2, "what is after is not drawn");
            Assertions::assertNear(at(200.0), static_cast<double>(of(played, RunColours::now)[0].x0), 0.01, "and where it is, is");
            Assertions::assertTrue(std::ranges::any_of(played.captions, [](const Caption& caption) { return caption.text == "step 2 of 3: 0.40 ms; played 15000 times slower"; }) &&
                                       std::ranges::any_of(played.captions, [](const Caption& caption) { return caption.text.starts_with("last over: recorded    linear, 8 elements"); }),
                                   "how much slower is said, and the last thing that was over");
            Assertions::assertTrue(drawRun({0.0F, 0.0F, 300.0F, 400.0F}, *run, {}).shapes.size() == 1 && drawRun({}, *run, {}).shapes.empty(), "too small, it says so");

            // Pointed at, and played one step after the other.
            Assertions::assertTrue(stepAt(where, *run, others[0].x0 + 1.0F, others[0].y0 + 1.0F) == 0U && stepAt(where, *run, others[1].x0 + 1.0F, shown[0].y0 + 1.0F) == 2U &&
                                       !stepAt(where, *run, others[1].x1 + 30.0F, others[1].y0) && !stepAt(where, *run, others[0].x0, shown[0].y1 + 1.0F),
                                   "a bar is its step, over its whole height");
            Assertions::assertTrue(playedAt(*run, 0, 0.0) == RunMoment{.step = 0, .within = microseconds{0}} && playedAt(*run, 0, 1.5 * secondsAStep) == RunMoment{.step = 1, .within = microseconds{200}} &&
                                       playedAt(*run, 1, 1.5 * secondsAStep) == RunMoment{.step = 2, .within = microseconds{100}} && playedAt(*run, 1, 2.0 * secondsAStep) == RunMoment{.step = 2} &&
                                       playedAt(*run, 9, 0.0).step == 2,
                                   "each step over the same time, and the last whole");
        })
        .Then("more steps than there is room for share bars, none is lost, and a bar gives the longest of its steps", [] {
            MadeUp made;
            for (int step = 0; step < 1000; ++step) {
                made.plain(1000 + 1000 * step, step == 617 ? 900 : 100 + step % 7);
            }
            const auto run = made.read();
            Assertions::require(run.has_value() && run->steps.size() == 1000 && run->longest == 617, "the run is read");
            const Area where{0.0F, 0.0F, 800.0F, 400.0F};
            const RunBars bars = barsOf(where, 1000);
            Assertions::assertTrue(bars.each == 6 && bars.bars == 167 && static_cast<float>(bars.bars) * bars.pitch <= bars.where.width + 0.01F, std::format("{} bars of {}", bars.bars, bars.each));
            const DeviceDrawing drawing = drawRun(where, *run, {.step = 999});
            Assertions::assertEqual(166, std::ranges::count(drawing.shapes, RunColours::step, &Shape::colour));
            const float x = bars.where.x + (617.0F / 6.0F) * bars.pitch;
            Assertions::assertTrue(stepAt(where, *run, x, bars.where.y + 1.0F) == 617U, "the longest is found from its bar");
        })
        .Then("a file that misses events says what was held is not known, and one without a whole step is refused", [] {
            MadeUp made;
            made.plain(1000, 100);
            made.gap(3);
            made.add(1900, EventKind::Released, 0, 0, 1024); // or the step after the gap could miss some of its own
            made.plain(2000, 100);
            const auto run = made.read();
            Assertions::require(run.has_value() && run->steps.size() == 2 && run->heldAfter.empty(), "both steps are whole");
            const DeviceDrawing drawing = drawRun({0.0F, 0.0F, 800.0F, 400.0F}, *run, {});
            Assertions::assertTrue(std::ranges::contains(drawing.rows, std::pair<std::string, std::string>{"Held", "not known: the file says that 3 events are missing"}), "it is said");
            MadeUp none;
            none.add(500, EventKind::Reserved, 0, 0, 4096);
            const auto refused = none.read();
            Assertions::assertTrue(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument && refused.error().message.contains("no whole step"), "there is no run to show");
            Assertions::assertTrue(!readRun("/nonexistent/none.wbevents").has_value(), "nor in a file that is not there");
        })
        .Execute();
}};

} // namespace
