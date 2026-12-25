// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the view of the machine that floats over a session. What is drawn is
//       compared with a survey whose every figure is known and with events that were published on
//       purpose: the width of a link against its measure, the words against what was measured and
//       when, the ring around where the model is computed and around the longest part of a step,
//       the dots against what moved, the bar against the time of a step. The survey of the
//       machine the tests run on is checked for what it must always say, whatever the machine.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.host;
import worldbolt.compute.vulkan;
import worldbolt.compute.machine;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.engine;
import worldbolt.app.shown;
import worldbolt.compute.measures;
import worldbolt.app.machineview;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using namespace worldbolt::compute;
using speclab::core::Assertions;
using Shape = VulkanBackend::Shape;

constexpr std::uint64_t gibibyte = 1ULL << 30;
constexpr std::uint64_t mebibyte = 1ULL << 20;

/// A link measured at 16 MiB a transfer, at `gibibytesPerSecond`.
Link measured(double gibibytesPerSecond) {
    Link link;
    const double seconds = static_cast<double>(16 * mebibyte) / (gibibytesPerSecond * static_cast<double>(gibibyte));
    link.measures.push_back({.transferBytes = 16 * mebibyte, .passes = 5, .medianSeconds = seconds, .percentile95Seconds = seconds});
    return link;
}

/// A machine whose every figure is chosen: a processor, 64 GiB of host memory, one card of 16 GiB
/// in a domain of its own, and a software adapter that computes on the processor.
MachineSurvey chosen() {
    MachineSurvey survey;
    Inventory& inventory = survey.machine.inventory;
    inventory.processor.name = "Test Processor";
    inventory.processor.logicalProcessors = 8;
    inventory.processor.cores = 4;
    inventory.processor.vectorUnits.push_back({.name = "AVX2", .bits = 256});
    inventory.memory = {.totalBytes = 64 * gibibyte, .availableBytes = 48 * gibibyte};
    inventory.domains.push_back({.id = hostDomain, .kind = DomainKind::Host, .name = "host", .bytes = 64 * gibibyte});
    inventory.domains.push_back({.id = DomainId{1}, .kind = DomainKind::Card, .name = "Test Card", .bytes = 16 * gibibyte});
    Accelerator card;
    card.name = "Test Card";
    card.kind = AdapterKind::Discrete;
    card.memoryBytes = 16 * gibibyte;
    card.availableBytes = 15 * gibibyte;
    card.domain = DomainId{1};
    Accelerator software;
    software.name = "softpipe";
    software.kind = AdapterKind::Software;
    software.domain = hostDomain;
    inventory.accelerators = {card, software};
    survey.hostCopy = measured(8.0);
    survey.cards = {CardLinks{.toCard = measured(4.0), .fromCard = measured(2.0)}, std::nullopt};
    survey.cardNotes = {"", "it computes in host memory: there is no link to measure"};
    survey.storage = StorageView{.file = "weights.safetensors", .fileBytes = 3 * mebibyte, .fileSystem = "tmpfs"};
    survey.storageNote = "no block device is behind this file, so a read would not measure storage";
    survey.when = "2026-12-24 12:40 UTC";
    return survey;
}

constexpr Area area{0.0F, 0.0F, 620.0F, 330.0F};

std::vector<Shape> coloured(const MachineInset& inset, std::uint32_t colour) {
    std::vector<Shape> found;
    std::ranges::copy_if(inset.shapes, std::back_inserter(found), [&](const Shape& shape) { return shape.colour == colour; });
    return found;
}

/// The rings of a colour: the outlines that are as round as they are wide.
std::vector<Shape> ringsOf(const MachineInset& inset, std::uint32_t colour) {
    std::vector<Shape> found;
    std::ranges::copy_if(inset.shapes, std::back_inserter(found), [&](const Shape& shape) {
        return shape.colour == colour && shape.kind == Shape::Kind::Box && shape.outline > 0.0F && std::abs(shape.radius * 2.0F - (shape.x1 - shape.x0)) < 1e-2F;
    });
    return found;
}

float middleOf(const Shape& shape) { return 0.5F * (shape.x0 + shape.x1); }

/// The words of the caption that starts with `title`, or nothing.
std::string wordsOf(const MachineInset& inset, std::string_view title) {
    const auto found = std::ranges::find_if(inset.captions, [&](const Caption& caption) { return caption.text.starts_with(title); });
    return found != inset.captions.end() ? found->text : std::string{};
}

/// Where the words that start with `title` are, across the view: the middle of their rectangle, in pixels.
float placeOf(const MachineInset& inset, std::string_view title) {
    const auto found = std::ranges::find_if(inset.captions, [&](const Caption& caption) { return caption.text.starts_with(title); });
    Assertions::require(found != inset.captions.end(), "the view has words that start with '{}'", title);
    return static_cast<float>((found->x + found->width / 2.0) * static_cast<double>(area.width));
}

std::string rowOf(const MachineInset& inset, std::string_view label) {
    const auto found = std::ranges::find(inset.rows, label, &std::pair<std::string, std::string>::first);
    return found != inset.rows.end() ? found->second : std::string{};
}

void publishStep(EventStream& events, std::chrono::milliseconds source, std::chrono::milliseconds predict, std::chrono::milliseconds sinks) {
    events.publish({.kind = EventKind::Part, .what = events.name("source"), .took = source});
    events.publish({.kind = EventKind::Part, .what = events.name("predict"), .took = predict});
    events.publish({.kind = EventKind::Part, .what = events.name("sinks"), .took = sinks});
    events.publish({.kind = EventKind::Part, .what = events.name("observe"), .took = std::chrono::milliseconds{0}});
}

const speclab::Register drawsWhatWasMeasured{"The machine is drawn from what was measured and from what the engine published", "app,unit", [] {
    using namespace std::chrono_literals;
    return speclab::Test("APP-MACHINE-001")
        .Then("a link is as wide as its measure against the fastest, the rows give its size, its conditions and its day, and a link without a measure is thin and says why", [] {
            const MachineView view{chosen(), nullptr};
            const MachineInset inset = view.drawWith(area, 0.0, {}, 0.0, 30.0);
            // Copies in host memory at 8 GiB/s, to the card at 4, back at 2: in the order they are drawn.
            const auto links = coloured(inset, MachineView::measuredLink);
            Assertions::require(links.size() == 3, "three links have a measure, not {}", links.size());
            const float widest = links[0].radius * 2.0F;
            Assertions::assertTrue(widest > 4.0F && links[1].radius * 2.0F == widest / 2.0F && links[2].radius * 2.0F == widest / 4.0F,
                                   "4 GiB/s is half as wide as 8 GiB/s, and 2 GiB/s a quarter");
            Assertions::assertTrue(links[1].x0 < links[1].x1 && links[2].x0 > links[2].x1, "to the card goes one way, back the other");
            const auto plain = coloured(inset, MachineView::plainLink);
            Assertions::assertTrue(std::ranges::all_of(plain, [&](const Shape& way) { return way.radius * 2.0F < widest / 4.0F; }),
                                   "what has no measure is thinner than any link that has one");
            Assertions::assertEqual(3U, plain.size()); // the frames that enter, the reads of the weights, the images to the window

            Assertions::assertTrue(wordsOf(inset, "8.0 GiB/s") == "8.0 GiB/s", "the copies in host memory have their measure over their link");
            Assertions::assertTrue(wordsOf(inset, "to ") == "to 4.0 GiB/s\nback 2.0 GiB/s", "the two links with the card have theirs");
            Assertions::assertTrue(wordsOf(inset, "storage of the weights") == "storage of the weights\nnot measured", "a link without a measure says so");
            Assertions::assertTrue(wordsOf(inset, "processor") == "processor\n8 threads, AVX2" && wordsOf(inset, "host memory") == "host memory\n64.0 GiB" &&
                                       wordsOf(inset, "card") == "card\n16.0 GiB" && wordsOf(inset, "window") == "window" && wordsOf(inset, "source") == "source",
                                   "each picture has its name and what the inventory says of it");
            Assertions::require(rowOf(inset, "Host memory to the card") == "4.0 GiB/s at 16.0 MiB a transfer (median of 5), measured at rest, 2026-12-24 12:40 UTC",
                                "a measure has its size, its passes, its conditions and its day: {}", rowOf(inset, "Host memory to the card"));
            Assertions::assertTrue(rowOf(inset, "Reads of the weights file") == "not measured: no block device is behind this file, so a read would not measure storage",
                                   "a link without a measure says why");
            Assertions::assertTrue(rowOf(inset, "Host memory") == "64.0 GiB, 48.0 GiB available, when the window opened" &&
                                       rowOf(inset, "Card").starts_with("Test Card, memory 16.0 GiB, 15.0 GiB available to this program"),
                                   "a figure of the inventory says that it is of when the window opened");
            Assertions::assertTrue(rowOf(inset, "The dots").contains("their speed says nothing") && !rowOf(inset, "The rings").empty(),
                                   "what is drawn for the eye says so");

            // Without a stream nothing is said to compute, to move or to take time.
            Assertions::assertTrue(ringsOf(inset, MachineView::computing).empty() && ringsOf(inset, MachineView::slowest).empty() &&
                                       coloured(inset, MachineView::moving).empty(),
                                   "nothing computes, moves or is slow when nothing was published");
            Assertions::assertTrue(wordsOf(inset, "no step ran") == "no step ran in the last second: nothing to time", "and no step is timed");
            for (const Caption& caption : inset.captions) {
                Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 && caption.y + caption.height <= 1.0 &&
                                           caption.width > 0.0 && caption.height > 0.0,
                                       std::format("the words '{}' are in the view", caption.text.substr(0, 20)));
            }
            Assertions::assertTrue(view.drawWith({0.0F, 0.0F, 200.0F, 120.0F}, 0.0, {}, 0.0, 30.0).shapes.empty(), "a view too small for its pictures is left empty");
            // Elsewhere in the scene the pictures move with the view, and the words stay where they are in it.
            const MachineInset moved = view.drawWith({100.0F, 50.0F, area.width, area.height}, 0.0, {}, 0.0, 30.0);
            Assertions::require(moved.shapes.size() == inset.shapes.size() && moved.captions.size() == inset.captions.size(), "the same view is drawn elsewhere");
            for (std::size_t i = 0; i < inset.shapes.size(); ++i) {
                Assertions::assertTrue(std::abs(moved.shapes[i].x0 - inset.shapes[i].x0 - 100.0F) < 1e-3F && std::abs(moved.shapes[i].y1 - inset.shapes[i].y1 - 50.0F) < 1e-3F,
                                       "a shape moves with the view");
            }
            for (std::size_t i = 0; i < inset.captions.size(); ++i) {
                Assertions::assertTrue(std::abs(moved.captions[i].x - inset.captions[i].x) < 1e-6 && std::abs(moved.captions[i].y - inset.captions[i].y) < 1e-6,
                                       "words are placed in the view, not in the scene");
            }
        })
        .Then("a ring is around where the model is computed and another around the longest part of a step, dots are on a way while something moves over it, and the bar is the time of a step", [] {
            const auto events = std::make_shared<EventStream>();
            const MachineView view{chosen(), events};
            const std::uint32_t cardExecutor = events->name("Test Card (a driver 1.0)");
            const Totals before = events->totals();
            for (int step = 0; step < 3; ++step) {
                publishStep(*events, 10ms, 2ms, 1ms);
                events->publish({.kind = EventKind::Batch, .executor = cardExecutor, .count = 22, .took = 1ms});
            }
            for (int kernel = 0; kernel < 66; ++kernel) {
                events->publish({.kind = EventKind::Kernel, .executor = cardExecutor});
            }
            events->describeDomain(1, "memory of Test Card (a driver 1.0)");
            events->publish({.kind = EventKind::Placed, .executor = cardExecutor, .domain = 1, .bytes = mebibyte});
            events->publish({.kind = EventKind::Placed, .executor = cardExecutor, .domain = 1, .bytes = mebibyte});
            for (int image = 0; image < 6; ++image) {
                events->publish({.kind = EventKind::Drawn, .executor = cardExecutor});
                events->publish({.kind = EventKind::HandedOver, .executor = cardExecutor, .domain = 1, .count = 1});
            }
            const Totals recent = since(events->totals(), before);
            const MachineInset inset = view.drawWith(area, 0.2, recent, 1.0, 30.0);

            // The model on the card, the source the longest part of a step.
            const auto computing = ringsOf(inset, MachineView::computing);
            const auto slowest = ringsOf(inset, MachineView::slowest);
            Assertions::require(computing.size() == 1 && slowest.size() == 1, "one ring of each kind, not {} and {}", computing.size(), slowest.size());
            Assertions::assertTrue(std::abs(middleOf(computing[0]) - placeOf(inset, "card")) < 1.0F, "the ring of the model is around the card");
            Assertions::assertTrue(std::abs(middleOf(slowest[0]) - placeOf(inset, "source")) < 1.0F, "the ring of the longest part is around the source");
            Assertions::assertTrue(wordsOf(inset, "card") == "card\n16.0 GiB\nthe model runs here" && wordsOf(inset, "source") == "source\n10.0 ms a frame" &&
                                       wordsOf(inset, "window") == "window\n6 images a second" && wordsOf(inset, "frames enter") == "frames enter\n3 a second",
                                   "the pictures say what happens at each");
            Assertions::require(wordsOf(inset, "a step takes") ==
                                    "a step takes 13.0 ms of the 33.3 ms between two frames: nothing limits the session; its longest part is the source (10.0 ms)",
                                "the time of a step is said against what the source allows: {}", wordsOf(inset, "a step takes"));
            Assertions::require(rowOf(inset, "A step") == "source 10.00 ms, model 2.00 ms of which 1.00 ms waiting for a card, sinks 1.00 ms, observation 0.00 ms: "
                                                          "the mean over 3 steps, in 1.0 s",
                                "the row says each part of a step: {}", rowOf(inset, "A step"));
            Assertions::assertTrue(rowOf(inset, "Host memory to the card").ends_with("; now 2.0 MiB/s, 0.05 % of that measure, most of it 1.0 MiB at a time") &&
                                       rowOf(inset, "The card to host memory").ends_with("; now nothing moves"),
                                   "what moves is set against what the link was measured at");
            // A link that was not measured has nothing to set it against, and what moves over it is said all the same.
            MachineSurvey unmeasured = chosen();
            unmeasured.cards = {std::nullopt, std::nullopt};
            unmeasured.cardNotes[0] = "the driver refused";
            const MachineInset without = MachineView{unmeasured, events}.drawWith(area, 0.2, recent, 1.0, 30.0);
            Assertions::require(rowOf(without, "Host memory to the card") == "not measured: the driver refused; now 2.0 MiB/s, most of it 1.0 MiB at a time" &&
                                    rowOf(without, "The card to host memory") == "not measured: the driver refused",
                                "{}", rowOf(without, "Host memory to the card"));

            // Dots where something moves: the frames that enter, the bytes to the card, the images to the window; none back from the card.
            const auto links = coloured(inset, MachineView::measuredLink);
            const auto dots = coloured(inset, MachineView::moving);
            Assertions::assertEqual(9U, dots.size());
            const auto onRow = [&](float y) { return std::ranges::count_if(dots, [&](const Shape& dot) { return std::abs(0.5F * (dot.y0 + dot.y1) - y) < 1e-3F; }); };
            Assertions::assertEqual(3, onRow(links[1].y0));
            Assertions::assertEqual(0, onRow(links[2].y0));
            const MachineInset later = view.drawWith(area, 0.5, recent, 1.0, 30.0);
            Assertions::assertTrue(coloured(later, MachineView::moving).front().x0 > dots.front().x0, "later, a dot is further along its way");

            // The bar: the source is 10 ms of the 33.3 ms between two frames, the model 2 ms.
            const Shape bar = coloured(inset, MachineView::barEdge).front();
            const Shape sourcePart = coloured(inset, MachineView::partColours[0]).front();
            Assertions::assertTrue(std::abs((sourcePart.x1 - sourcePart.x0) / (bar.x1 - bar.x0) - 0.3F) < 1e-3F && sourcePart.x0 == bar.x0,
                                   "the source is three tenths of the bar, from its start");
            const auto modelPart = std::ranges::find_if(inset.shapes, [&](const Shape& shape) {
                return shape.colour == MachineView::partColours[1] && shape.outline == 0.0F && shape.y0 == bar.y0;
            });
            Assertions::require(modelPart != inset.shapes.end(), "the model has its part of the bar");
            Assertions::assertTrue(std::abs((modelPart->x1 - modelPart->x0) / (bar.x1 - bar.x0) - 0.06F) < 1e-3F && modelPart->x0 == sourcePart.x1,
                                   "the model is six hundredths of it, after the source");

            // A source asked faster than a step runs: the session is behind, and what limits it is named.
            const MachineInset behind = view.drawWith(area, 0.2, recent, 1.0, 100.0);
            Assertions::require(wordsOf(behind, "a step takes") ==
                                    "a step takes 13.0 ms, more than the 10.0 ms between two frames: the session runs behind, limited by the source (10.0 ms)",
                                "a session that runs behind says what limits it: {}", wordsOf(behind, "a step takes"));
            Assertions::assertTrue(std::ranges::any_of(behind.shapes, [](const Shape& shape) { return shape.kind == Shape::Kind::Line && shape.colour == MachineView::slowest; }),
                                   "and the bar marks where the time the source allows ends");
        })
        .Then("a model computed by the processor is marked there, a software adapter is the processor, and a card that only draws is not marked", [] {
            const auto events = std::make_shared<EventStream>();
            const MachineView view{chosen(), events};
            const std::uint32_t cardExecutor = events->name("Test Card (a driver 1.0)");
            for (const std::string_view computes : {"processor (AVX2 backend)", "softpipe (a driver 2.0)"}) {
                const Totals before = events->totals();
                publishStep(*events, 4ms, 20ms, 1ms);
                events->publish({.kind = EventKind::Kernel, .executor = events->name(computes)});
                events->publish({.kind = EventKind::Drawn, .executor = cardExecutor});
                events->publish({.kind = EventKind::HandedOver, .executor = cardExecutor, .domain = 1, .count = 1});
                const MachineInset inset = view.drawWith(area, 0.0, since(events->totals(), before), 1.0, 30.0);
                const auto computing = ringsOf(inset, MachineView::computing);
                const auto slowest = ringsOf(inset, MachineView::slowest);
                Assertions::require(computing.size() == 1 && slowest.size() == 1, "one ring of each kind for '{}'", computes);
                Assertions::assertTrue(std::abs(middleOf(computing[0]) - placeOf(inset, "processor")) < 1.0F &&
                                           std::abs(middleOf(slowest[0]) - placeOf(inset, "processor")) < 1.0F,
                                       "the model, the longest part of this step, is computed by the processor");
                Assertions::assertTrue(wordsOf(inset, "processor") == "processor\n8 threads, AVX2\nthe model runs here" &&
                                           wordsOf(inset, "card") == "card\n16.0 GiB\nit draws, no model",
                                       "the processor computes the model, and the card only draws");
                Assertions::assertTrue(wordsOf(inset, "a step takes").contains("its longest part is the model (20.0 ms)"), "the model is the longest part");
            }
        })
        .Then("the time of a step is said for what it is", [] {
            StepTiming timing{.steps = 4, .seconds = {0.002, 0.030, 0.001, 0.0005}, .period = 1.0 / 30.0};
            Assertions::assertTrue(timing.longest() == StepPart::Predict && timing.behind(), "33.5 ms is more than 33.3 ms");
            Assertions::assertTrue(describe(timing) ==
                                       "a step takes 33.5 ms, more than the 33.3 ms between two frames: the session runs behind, limited by the model (30.0 ms)",
                                   "behind its source, a session is limited by its longest part");
            timing.period = 0.0;
            Assertions::assertTrue(describe(timing) == "a step takes 33.5 ms; its longest part is the model (30.0 ms)" && !timing.behind(),
                                   "a source that gives no rate allows any time");
            Assertions::assertTrue(describe(StepTiming{}) == "no step ran in the last second: nothing to time", "no step, nothing to time");
        })
        .Execute();
}};

const speclab::Register gaugesWhatIsHeld{"The machine shows what the engine holds in each memory, against what the memory has", "app,unit", [] {
    return speclab::Test("APP-MACHINE-003")
        .Then("between the picture of the card and its words, a gauge as long as its memory is filled as far as what the engine said it holds there, with the most it held behind; the words and a line give both; a memory the engine says nothing of has an empty gauge and says so; a memory of unknown size has no scale and says so; in host memory what is counted is said to be a part; a card is known by its name in the stream, not by a number", [] {
            const auto events = std::make_shared<EventStream>();
            const MachineView view{chosen(), events};
            const auto gaugeOf = [](const MachineInset& inset, std::string_view picture) {
                // The outline of a gauge: a thin box of its own colour, above the words of its picture.
                const float about = placeOf(inset, picture);
                const auto found = std::ranges::find_if(inset.shapes, [&](const Shape& shape) {
                    return shape.colour == MachineView::gaugeEdge && shape.outline > 0.0F && shape.y1 - shape.y0 < 8.0F && std::abs(middleOf(shape) - about) < 1.0F;
                });
                Assertions::require(found != inset.shapes.end(), "a gauge is drawn for '{}'", picture);
                const auto words = std::ranges::find_if(inset.captions, [&](const Caption& caption) { return caption.text.starts_with(picture); });
                Assertions::require(static_cast<double>(found->y1) <= words->y * static_cast<double>(area.height) + 1e-3, "the gauge of '{}' is above its words", picture);
                return *found;
            };
            // No stream is read: both gauges are empty, the words of the pictures say nothing of it, the lines say it is not published.
            const MachineInset silent = view.drawWith(area, 0.0, {}, 0.0, 30.0, nullptr);
            Assertions::assertTrue(coloured(silent, MachineView::heldNow).empty() && coloured(silent, MachineView::heldMost).empty(), "nothing is drawn as held when nothing was said");
            Assertions::assertTrue(wordsOf(silent, "card") == "card\n16.0 GiB" && wordsOf(silent, "host memory") == "host memory\n64.0 GiB", "the pictures say what they said");
            Assertions::assertTrue(rowOf(silent, "Held in host memory").starts_with("not published") && rowOf(silent, "Held on the card").starts_with("not published"),
                                   "and the lines say that it is not published");
            (void)gaugeOf(silent, "card");
            (void)gaugeOf(silent, "host memory");

            // The card's memory is the stream's seventh domain, and is known by its name; another card's is not this one's.
            events->describeDomain(7, "memory of Test Card (a driver 1.0)");
            events->describeDomain(9, "memory of Test Card Pro (a driver 3.0)"); // its name begins like this card's, and it is another
            events->publish({.kind = EventKind::Reserved, .domain = 7, .bytes = 4 * gibibyte});
            events->publish({.kind = EventKind::Reserved, .domain = 7, .bytes = 2 * gibibyte});
            events->publish({.kind = EventKind::Released, .domain = 7, .bytes = 2 * gibibyte});
            events->publish({.kind = EventKind::Reserved, .domain = 9, .bytes = 8 * gibibyte});
            const Totals all = events->totals();
            const MachineInset inset = view.drawWith(area, 0.0, {}, 0.0, 30.0, &all);
            const Shape onCard = gaugeOf(inset, "card");
            const Shape onHost = gaugeOf(inset, "host memory");
            const auto now = coloured(inset, MachineView::heldNow);
            const auto most = coloured(inset, MachineView::heldMost);
            Assertions::require(now.size() == 1 && most.size() == 1, "one memory has something held: what it holds now, and the most it held");
            const float whole = onCard.x1 - onCard.x0;
            Assertions::assertTrue(std::abs(now[0].x0 - onCard.x0) < 1e-3F && std::abs((now[0].x1 - now[0].x0) - 0.25F * whole) < 0.01F,
                                   "4 GiB of 16 GiB: a quarter of the gauge, from its left end");
            Assertions::assertTrue(std::abs((most[0].x1 - most[0].x0) - 0.375F * whole) < 0.01F && most[0].y0 == now[0].y0, "6 GiB at most: three eighths, behind");
            Assertions::assertEqual(std::string{"card\n16.0 GiB\nthe engine holds 4.0 GiB"}, wordsOf(inset, "card"));
            Assertions::require(rowOf(inset, "Held on the card").starts_with("4.0 GiB now, 6.0 GiB at most since the engine started, of the 16.0 GiB the card announces: 25.0 % of it, "
                                                                           "and the full width of the gauge. What the backend of this card took of its memory: the engine's own count") &&
                                    rowOf(inset, "Held on the card").ends_with("not a reading of the machine"),
                                "the line gives both, the scale, and what the figure is: {}", rowOf(inset, "Held on the card"));
            // Host memory: the stream is read and says nothing of it, whatever is held on the card.
            Assertions::assertTrue(wordsOf(inset, "host memory") == "host memory\n64.0 GiB\nheld: not said" && rowOf(inset, "Held in host memory").starts_with("not published") &&
                                       std::abs(middleOf(now[0]) - middleOf(onHost)) > whole,
                                   "the gauge of host memory stays empty, and its words say that nothing was said");
            Assertions::assertTrue(namesCard("Test Card", "Test Card") && namesCard("Test Card (a driver 1.0)", "Test Card") && !namesCard("Test Card Pro", "Test Card") &&
                                       !namesCard("Test Card Pro (a driver 3.0)", "Test Card") && !namesCard("Test", "Test Card") && !namesCard("anything", ""),
                                   "a card is named by its whole name, alone or with what follows in brackets");
            // What a card whose name begins the same computed is not this card's either.
            {
                const auto shared = std::make_shared<EventStream>();
                const MachineView both{chosen(), shared};
                const Totals before = shared->totals();
                shared->publish({.kind = EventKind::Kernel, .executor = shared->name("Test Card Pro (a driver 3.0)")});
                const MachineInset other = both.drawWith(area, 0.0, since(shared->totals(), before), 1.0, 30.0);
                Assertions::assertTrue(ringsOf(other, MachineView::computing).empty() && !wordsOf(other, "card").contains("the model runs here"),
                                       "a kernel of another card does not mark this one");
            }
            for (const Shape& gauge : {onCard, onHost}) {
                Assertions::assertTrue(gauge.x0 >= area.x && gauge.x1 <= area.x + area.width && gauge.y0 > area.y && gauge.y1 < area.y + area.height, "a gauge is in the view");
            }

            // In host memory the backends count what they were given and what they computed, and not the rest of the program: it is said.
            events->publish({.kind = EventKind::Reserved, .domain = 0, .bytes = 32 * mebibyte});
            events->publish({.kind = EventKind::Released, .domain = 0, .bytes = 32 * mebibyte});
            const Totals withHost = events->totals();
            const MachineInset counted = view.drawWith(area, 0.0, {}, 0.0, 30.0, &withHost);
            Assertions::assertEqual(std::string{"host memory\n64.0 GiB\n0 B counted"}, wordsOf(counted, "host memory"));
            Assertions::assertTrue(rowOf(counted, "Held in host memory").starts_with("0 B now, 32.0 MiB at most since the engine started, of the 64.0 GiB host memory announces: 0.0 % of it") &&
                                       rowOf(counted, "Held in host memory").contains("What the backends take in host memory is counted") &&
                                       rowOf(counted, "Held in host memory").contains("weights included") &&
                                       rowOf(counted, "Held in host memory").contains("all it holds when its adapter shares host memory") &&
                                       rowOf(counted, "Held in host memory").contains("The weights file as it was read, the frames of the session and the program itself are not counted"),
                                   rowOf(counted, "Held in host memory"));
            Assertions::assertEqual(std::size_t{2}, coloured(counted, MachineView::heldMost).size());

            // Two cards of one model bear one name: what the second holds is not the first's, which is known by the number of its memory.
            {
                MachineSurvey twins = chosen();
                Accelerator second = twins.machine.inventory.accelerators[0];
                second.domain = DomainId{2};
                twins.machine.inventory.accelerators.push_back(second);
                const auto shared = std::make_shared<EventStream>();
                const MachineView pair{twins, shared};
                shared->describeDomain(1, "memory of Test Card (a driver 1.0)");
                shared->describeDomain(2, "memory of Test Card (a driver 1.0)");
                shared->publish({.kind = EventKind::Reserved, .domain = 1, .bytes = 1 * gibibyte});
                shared->publish({.kind = EventKind::Reserved, .domain = 2, .bytes = 8 * gibibyte});
                const Totals held = shared->totals();
                const MachineInset first = pair.drawWith(area, 0.0, {}, 0.0, 30.0, &held);
                Assertions::assertTrue(wordsOf(first, "card") == "card 0\n16.0 GiB\nthe engine holds 1.0 GiB" && rowOf(first, "Held on the card").starts_with("1.0 GiB now, 1.0 GiB at most"),
                                       rowOf(first, "Held on the card"));
            }

            // So little that it could not be seen: two pixels, and the line says under a tenth of a percent.
            const auto little = std::make_shared<EventStream>();
            const MachineView small{chosen(), little};
            little->describeDomain(1, "memory of Test Card (a driver 1.0)");
            little->publish({.kind = EventKind::Reserved, .domain = 1, .bytes = 3 * mebibyte});
            const Totals few = little->totals();
            const MachineInset faint = small.drawWith(area, 0.0, {}, 0.0, 30.0, &few);
            Assertions::require(coloured(faint, MachineView::heldNow).size() == 1 && std::abs(coloured(faint, MachineView::heldNow)[0].x1 - coloured(faint, MachineView::heldNow)[0].x0 - 2.0F) < 1e-3F,
                                "what is held and too little to be seen has two pixels");
            Assertions::assertTrue(wordsOf(faint, "card") == "card\n16.0 GiB\nthe engine holds 3.0 MiB" && rowOf(faint, "Held on the card").contains("under 0.1 % of it"),
                                   rowOf(faint, "Held on the card"));
            Assertions::assertTrue(coloured(faint, MachineView::heldMost).empty(), "the most held is not drawn when it is what is held");

            // A card that does not say how much memory it has: no scale, and it is said.
            MachineSurvey unknown = chosen();
            unknown.machine.inventory.accelerators[0].memoryBytes.reset();
            const MachineView unsized{unknown, little};
            const MachineInset unscaled = unsized.drawWith(area, 0.0, {}, 0.0, 30.0, &few);
            Assertions::assertTrue(coloured(unscaled, MachineView::heldNow).empty() && wordsOf(unscaled, "card") == "card\nmemory unknown\nthe engine holds 3.0 MiB" &&
                                       rowOf(unscaled, "Held on the card").contains("what the card has is unknown, so the gauge has no scale"),
                                   rowOf(unscaled, "Held on the card"));
        })
        .Execute();
}};

const speclab::Register drawsUnderLoad{"The machine is drawn with its links under load, when they were measured so", "app,integration", [] {
    return speclab::Test("APP-MACHINE-004")
        .Then("inside a link, a line of its own colour is as wide as the measure under load against the one scale of the view; the words and the line give both measures and the threads that computed; without a measure under load nothing is drawn or said of it, and a load that could not be is said with its reason; this machine is measured so with a load of two threads", [] {
            const auto widthOf = [](const Shape& line) { return 2.0F * line.radius; };
            MachineSurvey survey = chosen();
            const MachineView atRest{survey, nullptr};
            const MachineInset plain = atRest.drawWith(area, 0.0, {}, 0.0, 30.0);
            Assertions::assertTrue(coloured(plain, MachineView::loadedLink).empty() && rowOf(plain, "Under load").empty() && !rowOf(plain, "Copies in host memory").contains("other threads"),
                                   "measured at rest only, nothing is said of a load");

            // Copies in host memory fall from 8 to 2 GiB/s, transfers to the card from 4 to 1 and back from 2 to 0.5.
            const auto under = [](double rate) {
                Link link = measured(rate);
                link.load = Load::WhileComputing;
                link.busyThreads = 7;
                return link;
            };
            survey.hostCopyLoaded = under(2.0);
            survey.cardsLoaded = {CardLinks{.toCard = under(1.0), .fromCard = under(0.5)}, std::nullopt};
            survey.loadThreads = 7;
            const MachineView loaded{survey, nullptr};
            const MachineInset inset = loaded.drawWith(area, 0.0, {}, 0.0, 30.0);
            const auto rest = coloured(inset, MachineView::measuredLink);
            const auto busy = coloured(inset, MachineView::loadedLink);
            Assertions::require(rest.size() == 3 && busy.size() == 3, "three links are drawn at rest, and three under load inside them: {} and {}", rest.size(), busy.size());
            for (std::size_t i = 0; i < 3; ++i) {
                Assertions::assertTrue(rest[i].x0 == busy[i].x0 && rest[i].y0 == busy[i].y0 && rest[i].x1 == busy[i].x1, "the one inside the other");
            }
            // The scale is the fastest link at rest, 8 GiB/s: under load a quarter of the widest, an eighth, a sixteenth but never under a pixel.
            Assertions::assertNear(0.25, static_cast<double>(widthOf(busy[0]) / widthOf(rest[0])), 1e-4, "2 of 8 GiB/s is a quarter of the width");
            Assertions::assertTrue(widthOf(busy[1]) < widthOf(rest[1]) && widthOf(busy[2]) < widthOf(rest[2]) && widthOf(busy[2]) >= 1.0F, "each is narrower than its link, and can be seen");
            Assertions::assertTrue(std::ranges::any_of(inset.captions, [](const Caption& caption) { return caption.text == "8.0 GiB/s\n2.0 GiB/s under load"; }), "the words give both");
            Assertions::require(rowOf(inset, "Copies in host memory").contains("8.0 GiB/s at 16.0 MiB a transfer (median of 5), measured at rest") &&
                                    rowOf(inset, "Copies in host memory").contains("2.0 GiB/s while 7 other threads compute, measured when the window opened, 25 % of that"),
                                "the line gives both, with the threads that computed: {}", rowOf(inset, "Copies in host memory"));
            Assertions::assertTrue(rowOf(inset, "Host memory to the card").contains("1.0 GiB/s while 7 other threads compute") && rowOf(inset, "The card to host memory").contains("512.0 MiB/s while 7") &&
                                       rowOf(inset, "Under load").contains("a load of the workshop's own, and not what the session does"),
                                   rowOf(inset, "The card to host memory"));
            // A link that measured as much under load as at rest, or more: the measure under load covers its second half only, and none is wider than the scale lets it be.
            MachineSurvey faster = survey;
            faster.hostCopyLoaded = under(16.0);
            const MachineView quicker{faster, nullptr};
            const MachineInset both = quicker.drawWith(area, 0.0, {}, 0.0, 30.0);
            const auto drawn = [&](std::uint32_t colour) { return std::ranges::find_if(both.shapes, [&](const Shape& shape) { return shape.colour == colour && shape.kind == Shape::Kind::Line; }); };
            const auto first = drawn(MachineView::loadedLink);
            const auto second = drawn(MachineView::measuredLink);
            Assertions::require(first != both.shapes.end() && second != both.shapes.end() && second < first && first->x1 == second->x1, "the measure under load is drawn over the one at rest");
            Assertions::assertNear(static_cast<double>(second->x0 + second->x1) / 2.0, static_cast<double>(first->x0), 1e-3, "along its second half");
            MachineSurvey same = survey;
            same.hostCopyLoaded = under(8.0);
            const MachineView alike{same, nullptr};
            const MachineInset equal = alike.drawWith(area, 0.0, {}, 0.0, 30.0);
            Assertions::assertTrue(coloured(equal, MachineView::loadedLink)[0].x0 > coloured(equal, MachineView::measuredLink)[0].x0 &&
                                       widthOf(coloured(equal, MachineView::loadedLink)[0]) == widthOf(coloured(equal, MachineView::measuredLink)[0]),
                                   "two measures that are the same are both seen");
            Assertions::assertNear(0.5, static_cast<double>(widthOf(*second) / widthOf(*first)), 1e-4, "8 GiB/s at rest is half of 16 under load, both seen");
            Assertions::assertTrue(widthOf(*first) <= widthOf(rest[0]) + 1e-3F && rowOf(both, "Copies in host memory").contains("200 % of that"), "the widest of all is as wide as the widest was");
            // A load that could not be: said, and nothing drawn.
            MachineSurvey failed = chosen();
            failed.loadNote = "the machine has not the memory for a load of 7 threads, 8 MiB each";
            const MachineView without{failed, nullptr};
            const MachineInset said = without.drawWith(area, 0.0, {}, 0.0, 30.0);
            Assertions::assertTrue(coloured(said, MachineView::loadedLink).empty() && rowOf(said, "Under load").starts_with("not measured: the machine has not the memory"), rowOf(said, "Under load"));

            // This machine, with a load of two threads: what was measured at rest is measured again at the same sizes, and says under which load.
            auto here = surveyMachineForView({});
            Assertions::require(here.has_value(), "the machine must be surveyed");
            surveyUnderLoad(*here, 2);
            Assertions::require(here->loadThreads == 2 && here->hostCopyLoaded.has_value() == here->hostCopy.has_value() && here->cardsLoaded.size() == here->cards.size(),
                                "the links measured at rest are measured under load: {}", here->loadNote);
            if (here->hostCopy) {
                Assertions::assertTrue(here->hostCopyLoaded->load == Load::WhileComputing && here->hostCopyLoaded->busyThreads == 2 && here->hostCopy->load == Load::AtRest &&
                                           std::ranges::equal(here->hostCopy->measures, here->hostCopyLoaded->measures, {}, &LinkMeasure::transferBytes, &LinkMeasure::transferBytes),
                                       "at the same sizes, and each says what the machine was doing");
            }
            // With a store, the measures under that load are used again at the next survey, with their day; under another load they are not.
            const worldbolt::test::TempFile file{"link-measures"};
            compute::MeasureStore store{file.path()};
            auto firstRun = surveyMachineForView({}, &store);
            Assertions::require(firstRun.has_value(), "the machine must be surveyed with a store");
            const std::size_t atRestOnly = store.size();
            surveyUnderLoad(*firstRun, 2, &store);
            const std::size_t links = firstRun->loadedNow;
            if (compute::startOfTheSystem().empty()) {
                Assertions::assertTrue(store.size() == 0, "where a start cannot be told from another, nothing is kept");
                return;
            }
            Assertions::require(firstRun->loadedKept == 0 && store.size() == atRestOnly + links && store.save().has_value(), "each measure under load is kept beside the one at rest");
            compute::MeasureStore reopened{file.path()};
            auto secondRun = surveyMachineForView({}, &reopened);
            Assertions::require(secondRun.has_value(), "the machine must be surveyed again");
            surveyUnderLoad(*secondRun, 2, &reopened);
            Assertions::assertTrue(secondRun->loadedKept == links && secondRun->loadedNow == 0 && secondRun->loadThreads == 2, std::format("nothing is measured again: {} kept of {}", secondRun->loadedKept, links));
            if (firstRun->hostCopyLoaded) {
                Assertions::require(secondRun->hostCopyLoaded.has_value() && secondRun->hostCopyLoaded->busyThreads == 2 && secondRun->hostCopyLoaded->load == Load::WhileComputing &&
                                        secondRun->hostCopyLoaded->measures.back().medianSeconds == firstRun->hostCopyLoaded->measures.back().medianSeconds,
                                    "the measure is the one that was made, with its load");
                const MachineView later{*secondRun, nullptr};
                const std::string row = rowOf(later.drawWith(area, 0.0, {}, 0.0, 30.0), "Copies in host memory");
                Assertions::assertTrue(row.contains(std::format("while 2 other threads compute, measured {}, kept from an earlier run, ", firstRun->hostCopyLoadedWhen)), row);
            }
            surveyUnderLoad(*secondRun, 1, &reopened);
            Assertions::assertTrue(secondRun->loadedNow == links, "under another load every link is measured");
            auto thirdRun = surveyMachineForView({}, &reopened);
            Assertions::require(thirdRun.has_value(), "the machine must be surveyed a third time");
            surveyUnderLoad(*thirdRun, 2, &reopened, true);
            Assertions::assertTrue(thirdRun->loadedNow == links && thirdRun->loadedKept == 0, "asked to measure again, every link is measured under load too");
        })
        .Execute();
}};

const speclab::Register drawsEveryCard{"A machine of several cards is drawn with each of them, its links and what the engine does there", "app,unit", [] {
    return speclab::Test("APP-MACHINE-005")
        .Then("the card that hands the images over is in the row of the step, the others under it with their number, their links on the one scale, a ring where the model is computed and lines of their own; the ones a small view has no room for are said not to be drawn; two of one name are told apart by their memory and said to be alike", [] {
            MachineSurvey survey = chosen();
            Inventory& inventory = survey.machine.inventory;
            const auto add = [&](std::string name, std::uint32_t domain, double to, double from) {
                Accelerator card = inventory.accelerators[0];
                card.name = std::move(name);
                card.domain = DomainId{domain};
                card.memoryBytes = 8 * gibibyte;
                inventory.accelerators.push_back(card);
                survey.cards.push_back(CardLinks{.toCard = measured(to), .fromCard = measured(from)});
                survey.cardNotes.emplace_back();
            };
            add("Other Card", 2, 16.0, 1.0); // accelerator 2: its link to it is the fastest of the machine
            const auto stream = std::make_shared<EventStream>();
            // The first card draws and hands over; the second computes the model.
            Totals recent;
            ExecutorTotals& drawing = recent.executors[stream->name("Test Card (a driver)")];
            drawing.drawn = 40;
            drawing.imagesHandedOver = 10;
            ExecutorTotals& computes = recent.executors[stream->name("Other Card (a driver)")];
            computes.kernels = 190;
            computes.bytesPlaced = 4 * mebibyte;
            recent.parts[stream->name("source")] = {.times = 10, .total = std::chrono::milliseconds{10}};
            recent.parts[stream->name("predict")] = {.times = 10, .total = std::chrono::milliseconds{50}};
            stream->describeDomain(2, "memory of Other Card (a driver)");
            Totals everything;
            everything.held[2] = 3 * static_cast<std::int64_t>(mebibyte);
            const MachineView view{survey, stream};
            constexpr Area tall{0.0F, 0.0F, 620.0F, 420.0F};
            const MachineInset inset = view.drawWith(tall, 0.0, recent, 1.0, 30.0, &everything);
            Assertions::assertTrue(wordsOf(inset, "card 0\n16.0 GiB").contains("it draws, no model") && wordsOf(inset, "card 2, 8.0 GiB\nto 16.0 GiB/s\nback 1.0 GiB/s").contains("the model runs here"),
                                   std::format("{} / {}", wordsOf(inset, "card 0"), wordsOf(inset, "card 2")));
            const auto computing = ringsOf(inset, MachineView::computing);
            const auto slowest = ringsOf(inset, MachineView::slowest);
            Assertions::require(computing.size() == 1 && slowest.size() == 1 && std::abs(middleOf(computing[0]) - middleOf(slowest[0])) < 1e-2F, "one card computes, and its part is the longest");
            Assertions::assertTrue(computing[0].y0 > 200.0F && middleOf(computing[0]) > 400.0F, "the ring is around the second card, under the first");
            // Every link is on one scale: 16 GiB/s is the widest, host copies at 8 half of it, the first card at 4 a quarter.
            const auto links = coloured(inset, MachineView::measuredLink);
            Assertions::require(links.size() == 5, "copies in host memory and two ways for each card: {}", links.size());
            const auto width = [&](std::size_t i) { return static_cast<double>(links[i].radius); };
            const double widest = std::ranges::max(links, {}, &Shape::radius).radius;
            Assertions::assertNear(widest, width(3), 1e-6, "the way to the second card is the widest");
            Assertions::assertNear(0.5, width(0) / widest, 1e-4, "copies at half of it");
            Assertions::assertNear(0.25, width(1) / widest, 1e-4, "the way to the first card at a quarter");
            Assertions::assertTrue(rowOf(inset, "Host memory to card 2").contains("16.0 GiB/s") && rowOf(inset, "Host memory to card 2").contains("now 4.0 MiB/s") && rowOf(inset, "Card 2 to host memory").contains("now nothing moves") &&
                                       rowOf(inset, "Held on card 2").starts_with("3.0 MiB now") && rowOf(inset, "Held on the card").starts_with("not published") &&
                                       rowOf(inset, "Card 2").contains("Other Card") && rowOf(inset, "Card 2").contains("accelerator 2 of this machine") && rowOf(inset, "Card").contains("accelerator 0 of this machine"),
                                   rowOf(inset, "Host memory to card 2"));
            Assertions::assertTrue(rowOf(inset, "Not drawn").empty(), "both are drawn");
            for (const Shape& shape : inset.shapes) {
                Assertions::assertTrue(std::min(shape.x0, shape.x1) >= tall.x - 3.0F && std::max(shape.x0, shape.x1) <= tall.x + tall.width + 3.0F && std::max(shape.y0, shape.y1) <= tall.y + tall.height + 3.0F,
                                       "and stay in the view");
            }
            // Nothing done yet: the first card is in the row, the other under it, and no ring is drawn.
            const MachineInset quiet = view.drawWith(tall, 0.0, {}, 0.0, 30.0);
            Assertions::assertTrue(!wordsOf(quiet, "card 0").empty() && !wordsOf(quiet, "card 2").empty() && ringsOf(quiet, MachineView::computing).empty(), "both are there before anything is done");
            // The second hands the images over: it is in the row of the step.
            Totals swapped = recent;
            swapped.executors[stream->name("Test Card (a driver)")] = {};
            swapped.executors[stream->name("Other Card (a driver)")].imagesHandedOver = 10;
            const MachineInset other = view.drawWith(tall, 0.0, swapped, 1.0, 30.0);
            Assertions::assertTrue(wordsOf(other, "card 2\n8.0 GiB").contains("the model runs here") && !wordsOf(other, "card 0, 16.0 GiB").empty() && wordsOf(other, "window").contains("10 images a second"),
                                   wordsOf(other, "card 2"));
            // Four cards in a small view: those without room are counted, and keep their lines.
            add("Third Card", 3, 2.0, 2.0);
            add("Fourth Card", 4, 2.0, 2.0);
            const MachineView many{survey, stream};
            const MachineInset crowded = many.drawWith(area, 0.0, recent, 1.0, 30.0);
            Assertions::assertTrue(rowOf(crowded, "Not drawn").contains(" of the 4 cards of this machine") && !rowOf(crowded, "Host memory to card 4").empty() && !rowOf(crowded, "Card 4").empty(), rowOf(crowded, "Not drawn"));
            // One that computes without room to be drawn says so in its line.
            Totals last = recent;
            last.executors[stream->name("Fourth Card (a driver)")].kernels = 7;
            Assertions::assertTrue(rowOf(many.drawWith(area, 0.0, last, 1.0, 30.0), "Card 4").starts_with("the model runs here; ") && !rowOf(crowded, "Card 4").contains("the model runs here"), "a card that computes says so even when it is not drawn");
            // Two cards of one name: each is known by its memory, and the line says that they are alike.
            MachineSurvey twins = survey;
            twins.machine.inventory.accelerators[2].name = "Test Card";
            const MachineView alike{twins, stream};
            stream->describeDomain(2, "memory of Test Card (a driver)");
            const MachineInset told = alike.drawWith(tall, 0.0, {}, 0.0, 30.0, &everything);
            Assertions::assertTrue(rowOf(told, "Held on card 2").starts_with("3.0 MiB now") && rowOf(told, "Held on the card").starts_with("not published") && rowOf(told, "Card 2").contains("another bears the same name"),
                                   rowOf(told, "Card 2"));
            // With one card, the words are what they were: it has no number.
            const MachineView single{chosen(), nullptr};
            Assertions::assertTrue(!wordsOf(single.drawWith(area, 0.0, {}, 0.0, 30.0), "card\n16.0 GiB").empty(), "one card is the card");
        })
        .Execute();
}};

const speclab::Register surveysThisMachine{"The machine the workshop runs on is surveyed for its view", "app,integration", [] {
    return speclab::Test("APP-MACHINE-002")
        .Then("every link has a measure or the reason it has none, the measures have their day, and the view of the survey can be drawn", [] {
            const std::filesystem::path weights = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v3.safetensors";
            const auto survey = surveyMachineForView(weights);
            Assertions::require(survey.has_value(), "the machine must be surveyed: {}", survey ? "" : survey.error().message);
            Assertions::require(survey->when.size() == std::string_view{"2026-12-24 12:40 UTC"}.size() && survey->when.ends_with(" UTC"),
                                "the measures have their day and time: {}", survey->when);
            Assertions::assertTrue(survey->hostCopy.has_value() != !survey->hostCopyNote.empty(), "copies in host memory are measured, or say why not");
            if (survey->hostCopy) {
                Assertions::assertTrue(!survey->hostCopy->measures.empty() && survey->hostCopy->measures.back().medianBytesPerSecond() > 0.0,
                                       "a measure is a throughput");
            }
            const std::size_t accelerators = survey->machine.inventory.accelerators.size();
            Assertions::assertTrue(survey->cards.size() == accelerators && survey->cardNotes.size() == accelerators, "each accelerator has its answer");
            for (std::size_t i = 0; i < accelerators; ++i) {
                Assertions::assertTrue(survey->cards[i].has_value() != !survey->cardNotes[i].empty(),
                                       std::format("accelerator {} has its links, or the reason it has none", i));
                if (survey->machine.inventory.accelerators[i].kind == AdapterKind::Software) {
                    Assertions::assertTrue(!survey->cards[i].has_value(), "a software adapter has no link with host memory");
                }
            }
            Assertions::assertTrue(survey->storage.has_value() || !survey->storageNote.empty(), "the storage of the weights is described, or says why not");
            Assertions::assertTrue(survey->storageRead.has_value() != !survey->storageNote.empty(), "its link is measured, or says why not");
            const auto missing = surveyMachineForView("/nonexistent/worldbolt/weights.safetensors");
            Assertions::require(missing.has_value(), "a file that is not there does not stop the survey");
            Assertions::assertTrue(!missing->storage.has_value() && !missing->storageRead.has_value() && !missing->storageNote.empty(),
                                   "it only leaves the storage unknown, with the reason");
            const auto none = surveyMachineForView({});
            Assertions::assertTrue(none.has_value() && !none->storage.has_value() && none->storageNote.empty(), "without weights there is no storage to show");

            // With a store, what was measured on this machine is used again at the next survey, with its day.
            const worldbolt::test::TempFile kept{"link-measures"};
            compute::MeasureStore store{kept.path()};
            const auto first = surveyMachineForView({}, &store);
            Assertions::require(first.has_value(), "the machine must be surveyed with a store");
            const std::size_t links = (first->hostCopy ? 1U : 0U) + 2 * static_cast<std::size_t>(std::ranges::count_if(first->cards, [](const auto& card) { return card.has_value(); }));
            if (compute::startOfTheSystem().empty()) {
                // This system does not tell one start from another: nothing is kept, and every survey measures.
                Assertions::assertTrue(first->measuredNow == links && store.size() == 0, "where a start cannot be told from another, nothing is kept");
                return;
            }
            Assertions::assertTrue(first->measuredNow == links && first->kept == 0 && store.size() == links, "the first survey measures every link, and keeps each");
            Assertions::require(store.save().has_value(), "the measures must be saved");
            compute::MeasureStore reopened{kept.path()};
            const auto second = surveyMachineForView({}, &reopened);
            Assertions::require(second.has_value(), "the machine must be surveyed again");
            Assertions::assertTrue(second->kept == links && second->measuredNow == 0, std::format("the second survey measures nothing: {} kept, {} measured", second->kept, second->measuredNow));
            if (first->hostCopy) {
                Assertions::assertTrue(second->hostCopy->measures.back().medianSeconds == first->hostCopy->measures.back().medianSeconds,
                                       "a measure used again is the one that was made, to the last digit");
                Assertions::assertTrue(second->hostCopyWhen == first->hostCopyWhen + ", kept from an earlier run" && !first->hostCopyWhen.contains("kept"),
                                       "and says that it was kept, with its day");
                const MachineView later{*second, nullptr};
                const MachineInset shown = later.draw({0.0F, 0.0F, 620.0F, 330.0F}, 30.0);
                const auto row = std::ranges::find(shown.rows, "Copies in host memory", &std::pair<std::string, std::string>::first);
                Assertions::require(row != shown.rows.end() && row->second.ends_with(", kept from an earlier run"), "the view says of a link that its measure was kept");
            }
            const auto third = surveyMachineForView({}, &reopened, true);
            Assertions::require(third.has_value() && third->measuredNow == links && third->kept == 0, "asked to measure again, the survey measures every link");

            // The view of this machine is one a card can draw, over a scene, where it is put.
            const MachineView view{*survey, nullptr};
            const MachineInset inset = view.draw({300.0F, 200.0F, 620.0F, 330.0F}, 30.0);
            Assertions::assertTrue(!inset.shapes.empty() && inset.captions.size() >= 4, "this machine has a processor, a memory and a source to draw");
            const auto made = makeVulkanBackend(survey->machine, std::nullopt);
            if (!made) {
                return; // no card to draw on
            }
            const auto card = std::dynamic_pointer_cast<const VulkanBackend>(*made);
            const auto pixels = card->drawDrawingToHost({.tiles = {}, .shapes = inset.shapes, .background = ShownSession::ground}, 1280, 800);
            Assertions::require(pixels.has_value(), "the view must be drawn: {}", pixels ? "" : pixels.error().message);
            const auto pixel = [&](std::size_t x, std::size_t y) { return std::span<const std::uint8_t>{*pixels}.subspan((y * 1280 + x) * 4, 4); };
            // Outside the view the scene is its ground; in it, away from the pictures, the ground of the view, a little of the scene showing.
            Assertions::assertTrue(pixel(100, 100)[0] == 0x16 && pixel(100, 100)[1] == 0x11 && pixel(100, 100)[2] == 0x0E, "the scene is untouched around the view");
            Assertions::assertTrue(std::abs(static_cast<int>(pixel(320, 520)[0]) - 0x1A) <= 1 && std::abs(static_cast<int>(pixel(320, 520)[2]) - 0x10) <= 1,
                                   "the view has its ground where it is put");
        })
        .Execute();
}};

const speclab::Register saysReadsAndUnits{"The view of the machine says what was read of files, and which vector unit the operations ask for", "app,unit", [] {
    return speclab::Test("APP-MACHINE-006")
        .Then("reads are said by lane since the engine started, and move on their way while they are recent; the unit is said when the processor computed lately, and not otherwise", [] {
            const auto events = std::make_shared<EventStream>();
            const MachineView view{chosen(), events};
            const Totals nothing = events->totals();
            Assertions::assertTrue(rowOf(view.drawWith(area, 0.0, {}, 1.0, 30.0, &nothing), "Read by the engine") == "nothing of a file since it started", "nothing was read");
            events->publish({.kind = EventKind::Read, .executor = events->name("reads (mapping lane)"), .bytes = 3 * mebibyte, .took = std::chrono::milliseconds{1}});
            const Totals all = events->totals();
            const MachineInset reading = view.drawWith(area, 0.0, all, 1.0, 30.0, &all);
            const MachineInset later = view.drawWith(area, 0.0, {}, 1.0, 30.0, &all);
            Assertions::assertTrue(rowOf(reading, "Read by the engine").starts_with("3.0 MiB by the reads (mapping lane) since it started. The mapping takes"), rowOf(reading, "Read by the engine"));
            Assertions::assertTrue(rowOf(later, "Read by the engine") == rowOf(reading, "Read by the engine"), "it is still said once it is over");
            Assertions::assertTrue(coloured(reading, MachineView::moving).size() == coloured(later, MachineView::moving).size() + 3, "three dots go from the storage while it reads");

            const std::uint32_t processor = events->name("processor (AVX2 backend)");
            events->describeExecutor(processor, "the linear layer asks for AVX2");
            events->publish({.kind = EventKind::Kernel, .executor = processor, .count = 8, .took = std::chrono::milliseconds{1}});
            const Totals computed = since(events->totals(), all);
            Assertions::require(rowOf(view.drawWith(area, 0.0, computed, 1.0, 30.0), "Vector unit").starts_with("processor (AVX2 backend): the linear layer asks for AVX2. The widest of this processor is AVX2, 256 bits"),
                                "{}", rowOf(view.drawWith(area, 0.0, computed, 1.0, 30.0), "Vector unit"));
            Assertions::assertTrue(rowOf(later, "Vector unit").empty(), "nothing is computed on the processor: no unit is said to be used");
        })
        .Execute();
}};

} // namespace
