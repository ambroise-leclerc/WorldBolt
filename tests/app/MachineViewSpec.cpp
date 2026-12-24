// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the view of the machine. What is drawn is compared with a survey whose
//       every figure is known and with events that were published on purpose: the width of a
//       link against its measure, the words against what was measured and when, the box where
//       kernels ran, the dots against what moved. The survey of the machine the tests run on is
//       checked for what it must always say, whatever the machine.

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
import worldbolt.app.machineview;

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

std::vector<Shape> linesOf(const MachineDrawing& drawing) {
    std::vector<Shape> lines;
    std::ranges::copy_if(drawing.shapes, std::back_inserter(lines), [](const Shape& shape) { return shape.kind == Shape::Kind::Line; });
    return lines;
}

/// The words of the caption that starts with `title`, or nothing.
std::string wordsOf(const MachineDrawing& drawing, std::string_view title) {
    const auto found = std::ranges::find_if(drawing.captions, [&](const Caption& caption) { return caption.text.starts_with(title); });
    return found != drawing.captions.end() ? found->text : std::string{};
}

const speclab::Register drawsWhatWasMeasured{"The machine is drawn from what was measured and from what the engine published", "app,unit", [] {
    return speclab::Test("APP-MACHINE-001")
        .Then("a link is as wide as its measure against the fastest, with its size, its conditions and its day, and a link without a measure is thin and says why", [] {
            const MachineView view{chosen(), nullptr};
            const MachineDrawing drawing = view.drawWith(1280, 800, 0.0, {}, {}, 0.0);
            const auto lines = linesOf(drawing);
            // Copies in host memory, the reads of the weights, to the card, from the card: in the order they are drawn.
            Assertions::require(lines.size() == 4, "four links are drawn, not {}", lines.size());
            Assertions::assertTrue(lines[0].radius * 2.0F == MachineView::widestLink && lines[0].colour == MachineView::measuredLink,
                                   "the fastest link, 8 GiB/s, is the widest");
            Assertions::assertTrue(lines[1].radius * 2.0F == MachineView::unknownWidth && lines[1].colour == MachineView::unknownLink,
                                   "a link that was not measured is thin and grey");
            Assertions::assertTrue(lines[2].radius * 2.0F == MachineView::widestLink / 2.0F && lines[3].radius * 2.0F == MachineView::widestLink / 4.0F,
                                   "4 GiB/s is half as wide as 8 GiB/s, and 2 GiB/s a quarter");
            Assertions::assertTrue(lines[2].x0 < lines[2].x1 && lines[3].x0 > lines[3].x1, "to the card goes one way, from it the other");

            const std::string toCard = wordsOf(drawing, "host memory to the card");
            Assertions::require(toCard.contains("4.0 GiB/s at 16.0 MiB a transfer (median of 5)") && toCard.contains("measured at rest, 2026-12-24 12:40 UTC"),
                                "a measure has its size, its passes, its conditions and its day: {}", toCard);
            Assertions::assertTrue(!toCard.contains("now:"), "without a stream nothing is said of what moves");
            const std::string reads = wordsOf(drawing, "reads of the weights file");
            Assertions::require(reads.contains("not measured: no block device is behind this file"), "a link without a measure says why: {}", reads);
            Assertions::assertTrue(wordsOf(drawing, "copies in host memory").contains("8.0 GiB/s"), "the copies have their measure");

            const std::string processor = wordsOf(drawing, "Processor");
            Assertions::require(processor.contains("Test Processor") && processor.contains("8 logical processors, 4 cores") &&
                                    processor.contains("vector units: AVX2 256 bits"),
                                "the processor is what the inventory says: {}", processor);
            const std::string memory = wordsOf(drawing, "Host memory");
            Assertions::require(memory.contains("64.0 GiB, 48.0 GiB available, when the window opened") &&
                                    memory.contains("what the engine holds here is not told"),
                                "host memory is what the inventory says, and nothing is told of what is held: {}", memory);
            const std::string card = wordsOf(drawing, "Card");
            Assertions::require(card.contains("Test Card") && card.contains("memory 16.0 GiB, 15.0 GiB available to this program"),
                                "the card is what the inventory says: {}", card);
            Assertions::assertEqual(1, std::ranges::count_if(drawing.captions, [](const Caption& caption) { return caption.text.starts_with("Card"); }));
            Assertions::assertTrue(std::ranges::none_of(drawing.shapes, [](const Shape& shape) {
                                       return shape.colour == MachineView::computing || shape.colour == MachineView::moving ||
                                              shape.colour == MachineView::barFill;
                                   }),
                                   "nothing computes, moves or is held when nothing was published");
            Assertions::assertTrue(view.drawWith(200, 150, 0.0, {}, {}, 0.0).shapes.empty(), "a scene too small for a diagram is left empty");
            for (const Caption& caption : drawing.captions) {
                Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 && caption.width > 0.0 && caption.height > 0.0,
                                       std::format("the words '{}' are in the scene", caption.text.substr(0, 20)));
            }
        })
        .Then("the box where kernels ran is marked, what a memory holds is drawn against what it has, and dots are on a link while bytes move over it", [] {
            const auto events = std::make_shared<EventStream>();
            const MachineView view{chosen(), events};
            const std::uint32_t cardExecutor = events->name("Test Card (a driver 1.0)");
            const std::uint32_t processorExecutor = events->name("processor (AVX2 backend)");
            const std::uint32_t softwareExecutor = events->name("softpipe (a driver 2.0)");
            events->publish({.kind = EventKind::Reserved, .executor = cardExecutor, .domain = 1, .bytes = 4 * gibibyte});
            const Totals before = events->totals();
            for (int kernel = 0; kernel < 44; ++kernel) {
                events->publish({.kind = EventKind::Kernel, .executor = cardExecutor});
            }
            events->publish({.kind = EventKind::Placed, .executor = cardExecutor, .domain = 1, .bytes = 2 * mebibyte});
            const Totals now = events->totals();
            {
                // A card that only draws the windows computes nothing of the model: it is not marked.
                const Totals earlier = events->totals();
                events->publish({.kind = EventKind::Drawn, .executor = cardExecutor, .count = 100});
                events->publish({.kind = EventKind::HandedOver, .executor = cardExecutor, .domain = 1, .count = 1});
                const Totals after = events->totals();
                const MachineDrawing onlyDraws = view.drawWith(1280, 800, 0.0, after, since(after, earlier), 1.0);
                Assertions::assertTrue(std::ranges::none_of(onlyDraws.shapes, [](const Shape& shape) { return shape.colour == MachineView::computing; }),
                                       "drawing is not computing a model");
                Assertions::assertTrue(wordsOf(onlyDraws, "Card").contains("it draws the windows: 1 images handed over in the last 1.0 s") &&
                                           !wordsOf(onlyDraws, "Card").contains("the model is computed here"),
                                       "and the card says that it draws");
            }
            const MachineDrawing drawing = view.drawWith(1280, 800, 0.3, now, since(now, before), 2.0);

            const auto marked = std::ranges::count_if(drawing.shapes, [](const Shape& shape) { return shape.colour == MachineView::computing; });
            Assertions::assertEqual(1, marked);
            const auto edge = std::ranges::find_if(drawing.shapes, [](const Shape& shape) { return shape.colour == MachineView::computing; });
            const auto lines = linesOf(drawing);
            Assertions::assertTrue(edge->x0 == lines[2].x1, "the box that is marked is the card: the link to the card ends on its side");
            const std::string card = wordsOf(drawing, "Card");
            Assertions::require(card.contains("the model is computed here: 44 kernels in the last 2.0 s") &&
                                    card.contains("held by the engine: 4.0 GiB, 4.0 GiB at most"),
                                "the card says what runs on it and what it holds: {}", card);
            // A quarter of the card's memory is held: a quarter of its bar is filled.
            const auto fill = std::ranges::find_if(drawing.shapes, [](const Shape& shape) { return shape.colour == MachineView::barFill; });
            const auto bar = std::ranges::find_if(drawing.shapes, [&](const Shape& shape) {
                return shape.colour == MachineView::barEdge && shape.x0 == fill->x0 && shape.y0 == fill->y0;
            });
            Assertions::require(fill != drawing.shapes.end() && bar != drawing.shapes.end(), "what the card holds is drawn in a bar");
            Assertions::assertTrue(std::abs((fill->x1 - fill->x0) / (bar->x1 - bar->x0) - 0.25F) < 1e-4F, "a quarter of the bar is filled");

            // Bytes went to the card and none came back: the dots are on the link to the card.
            std::vector<Shape> dots;
            std::ranges::copy_if(drawing.shapes, std::back_inserter(dots), [](const Shape& shape) { return shape.colour == MachineView::moving; });
            Assertions::assertEqual(5U, dots.size());
            for (const Shape& dot : dots) {
                const float y = 0.5F * (dot.y0 + dot.y1);
                Assertions::assertTrue(std::abs(y - lines[2].y0) < 1e-3F && dot.x0 >= lines[2].x0 - 4.0F && dot.x1 <= lines[2].x1 + 4.0F,
                                       "a dot is on the link bytes move over");
            }
            Assertions::assertTrue(wordsOf(drawing, "host memory to the card").contains("now: 1.0 MiB/s over the last 2.0 s"),
                                   "what moves is what was published, over the time it covers");
            Assertions::assertTrue(wordsOf(drawing, "the card to host memory").contains("now: nothing moves"), "and nothing comes back");
            // The dots go along the link with the time.
            const MachineDrawing later = view.drawWith(1280, 800, 0.5, now, since(now, before), 2.0);
            const auto firstDot = [](const MachineDrawing& drawn) {
                return *std::ranges::find_if(drawn.shapes, [](const Shape& shape) { return shape.colour == MachineView::moving; });
            };
            Assertions::assertTrue(firstDot(later).x0 > firstDot(drawing).x0, "later, a dot is further along its link");

            // Kernels of the processor, and of a software adapter, which is the processor computing: the processor is marked.
            for (const std::uint32_t executor : {processorExecutor, softwareExecutor}) {
                const Totals earlier = events->totals();
                events->publish({.kind = EventKind::Kernel, .executor = executor});
                const Totals after = events->totals();
                const MachineDrawing onProcessor = view.drawWith(1280, 800, 0.0, after, since(after, earlier), 1.0);
                Assertions::assertEqual(1, std::ranges::count_if(onProcessor.shapes, [](const Shape& shape) { return shape.colour == MachineView::computing; }));
                Assertions::assertTrue(wordsOf(onProcessor, "Processor").contains("the model is computed here: 1 kernels"), "the processor computes");
                Assertions::assertTrue(!wordsOf(onProcessor, "Card").contains("the model is computed here"), "and the card does not");
            }
        })
        .Execute();
}};

const speclab::Register surveysThisMachine{"The machine the workshop runs on is surveyed for its view", "app,integration", [] {
    return speclab::Test("APP-MACHINE-002")
        .Then("every link has a measure or the reason it has none, the measures have their day, and the drawing of the survey can be drawn", [] {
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

            // The drawing of this machine is one a card can draw.
            const MachineView view{*survey, nullptr};
            const MachineDrawing drawing = view.draw(1280, 800);
            Assertions::assertTrue(!drawing.shapes.empty() && drawing.captions.size() >= 3, "this machine has a processor, a memory and a link to draw");
            const auto made = makeVulkanBackend(survey->machine, std::nullopt);
            if (!made) {
                return; // no card to draw on
            }
            const auto card = std::dynamic_pointer_cast<const VulkanBackend>(*made);
            const auto pixels = card->drawDrawingToHost({.tiles = {}, .shapes = drawing.shapes, .background = ShownSession::ground}, 1280, 800);
            Assertions::require(pixels.has_value(), "the drawing must be drawn: {}", pixels ? "" : pixels.error().message);
            // The middle of the box of the processor is the colour of a box: red 0x19, green 0x22, blue 0x2B.
            const Caption processor = *std::ranges::find_if(drawing.captions, [](const Caption& caption) { return caption.text.starts_with("Processor"); });
            const auto x = static_cast<std::size_t>((processor.x + processor.width / 2.0) * 1280.0);
            const auto y = static_cast<std::size_t>((processor.y + processor.height / 2.0) * 800.0);
            const std::size_t at = (y * 1280 + x) * 4;
            Assertions::assertTrue((*pixels)[at] == 0x2B && (*pixels)[at + 1] == 0x22 && (*pixels)[at + 2] == 0x19, "the processor is a box where its words are");
        })
        .Execute();
}};

} // namespace
