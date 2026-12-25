// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the view of the links: that a measure is drawn at its size and its throughput,
//       that the size a session moves its bytes by is marked where the curve passes, and that what
//       was not measured or not moved is not drawn.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.vulkan;
import worldbolt.compute.machine;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.machineview;
import worldbolt.app.linksview;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using namespace worldbolt::compute;
using speclab::core::Assertions;
using Shape = VulkanBackend::Shape;

constexpr double mebibyte = 1024.0 * 1024.0;

/// A link measured at some sizes, each with its throughput in MiB a second.
Link measured(std::initializer_list<std::pair<std::uint64_t, double>> at) {
    Link link;
    for (const auto& [bytes, rate] : at) {
        const double seconds = static_cast<double>(bytes) / (rate * mebibyte);
        link.measures.push_back({.transferBytes = bytes, .passes = 5, .medianSeconds = seconds, .percentile95Seconds = seconds});
    }
    return link;
}

/// A machine of `cards` cards of one name, each in a domain of its own from 1, whose links are chosen.
MachineSurvey chosen(std::uint32_t cards) {
    MachineSurvey survey;
    survey.when = "2026-12-25 10:00 UTC";
    for (std::uint32_t i = 0; i < cards; ++i) {
        Accelerator card;
        card.name = "Test Card";
        card.kind = AdapterKind::Discrete;
        card.domain = DomainId{i + 1};
        survey.machine.inventory.accelerators.push_back(card);
        survey.cards.push_back(CardLinks{.toCard = measured({{4096, 64.0}, {65536, 1024.0}, {1 << 20, 4096.0}}), .fromCard = measured({{4096, 32.0}, {65536, 256.0}, {1 << 20, 2048.0}})});
        survey.cardNotes.emplace_back();
        survey.cardWhen.emplace_back("2026-12-24 09:00 UTC, kept from an earlier run");
    }
    return survey;
}

std::string named(std::uint32_t domain) { return domain == 0 ? "host memory" : "memory of Test Card (a driver 1.0)"; }

std::string rowOf(const DeviceDrawing& drawing, std::string_view label) {
    const auto found = std::ranges::find(drawing.rows, label, [](const auto& row) { return std::string_view{row.first}; });
    return found != drawing.rows.end() ? found->second : std::string{};
}

/// The dots of a colour: what is as round as it is wide, and filled.
std::vector<Shape> dotsOf(const DeviceDrawing& drawing, std::uint32_t colour, bool rings = false) {
    std::vector<Shape> found;
    std::ranges::copy_if(drawing.shapes, std::back_inserter(found), [&](const Shape& shape) {
        return shape.kind == Shape::Kind::Box && shape.colour == colour && (shape.outline > 0.0F) == rings && std::abs(2.0F * shape.radius - (shape.x1 - shape.x0)) < 1e-2F &&
               std::abs((shape.x1 - shape.x0) - (shape.y1 - shape.y0)) < 1e-2F;
    });
    return found;
}

std::pair<float, float> middle(const Shape& shape) { return {0.5F * (shape.x0 + shape.x1), 0.5F * (shape.y0 + shape.y1)}; }

bool near(std::pair<float, float> a, float x, float y) { return std::abs(a.first - x) < 0.05F && std::abs(a.second - y) < 0.05F; }

const speclab::Register drawsTheLimits{"The links of a machine are drawn by the size of a transfer", "app,unit", [] {
    return speclab::Test("APP-LINKS-001")
        .Then("each measure is a dot at its size and its throughput, both by powers of two; a ring is where the size most bytes went by falls on the curve of its link; what was not moved has no ring, and what was not measured no curve", [] {
            constexpr Area area{20.0F, 30.0F, 700.0F, 340.0F};
            MachineSurvey survey = chosen(1);
            Totals totals;
            // To the card: most of the bytes 64 KiB at a time, and many small transfers. Nothing back.
            for (int i = 0; i < 100; ++i) {
                totals.add({.kind = EventKind::Placed, .executor = 1, .domain = 1, .bytes = 16});
            }
            for (int i = 0; i < 4; ++i) {
                totals.add({.kind = EventKind::Placed, .executor = 1, .domain = 1, .bytes = 65536});
            }
            const auto links = linksShown(survey, totals, named);
            Assertions::require(links.size() == 2 && links[0].name == "to the card" && links[1].name == "back from the card", "the two links measured, and no other: {}", links.size());
            Assertions::assertTrue(links[0].went.transfers == 104 && links[1].went.transfers == 0, "what went over each");

            const DeviceDrawing drawing = drawLinks(area, links);
            const LinksPlot plot = plotOf(area, links);
            const auto there = dotsOf(drawing, LinkColours::toCard);
            const auto back = dotsOf(drawing, LinkColours::fromCard);
            Assertions::require(there.size() == 3 && back.size() == 3, "a dot for each measure, not {} and {}", there.size(), back.size());
            // 4 KiB is at the left edge, 1 MiB at the right one, 64 KiB halfway: 2^12, 2^16, 2^20.
            Assertions::assertTrue(std::abs(middle(there[0]).first - plot.where.x) < 0.05F && std::abs(middle(there[1]).first - (plot.where.x + 0.5F * plot.where.width)) < 0.05F &&
                                       std::abs(middle(there[2]).first - (plot.where.x + plot.where.width)) < 0.05F,
                                   "sizes go by powers of two");
            // From 32 MiB/s, at the foot, to 4 GiB/s, at the top: seven powers of two. 1 GiB/s is two below the top.
            Assertions::assertTrue(std::abs(middle(back[0]).second - (plot.where.y + plot.where.height)) < 0.05F && std::abs(middle(there[2]).second - plot.where.y) < 0.05F &&
                                       std::abs(middle(there[1]).second - (plot.where.y + plot.where.height * 2.0F / 7.0F)) < 0.05F,
                                   "and so do throughputs");
            Assertions::assertTrue(std::ranges::contains(drawing.captions, std::string{"to the card\n4.0 GiB/s at 1.0 MiB"}, &Caption::text), "a curve is named with its largest size");
            const auto rings = dotsOf(drawing, LinkColours::used, true);
            Assertions::assertTrue(rings.size() == 1 && near(middle(rings[0]), middle(there[1]).first, middle(there[1]).second), "one ring, where 64 KiB is on the curve to the card");
            Assertions::require(rowOf(drawing, "To the card").contains("1.0 GiB/s at 64 KiB") && rowOf(drawing, "To the card").contains("measured 2026-12-24 09:00 UTC, kept from an earlier run") &&
                                    rowOf(drawing, "To the card").ends_with("; the session moved 258 KiB in 104 transfers, most of it 64 KiB at a time") && !rowOf(drawing, "Back from the card").contains("moved"),
                                "each line says its measures, their day and what was moved: {}", rowOf(drawing, "To the card"));
            for (const Shape& shape : drawing.shapes) {
                Assertions::assertTrue(std::min(shape.x0, shape.x1) >= area.x - 0.01F && std::max(shape.x0, shape.x1) <= area.x + area.width + 0.01F && std::min(shape.y0, shape.y1) >= area.y - 0.01F &&
                                           std::max(shape.y0, shape.y1) <= area.y + area.height + 0.01F,
                                       "what is drawn is in the view");
            }
            for (const Caption& caption : drawing.captions) {
                Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 + 1e-6 && caption.y + caption.height <= 1.0 + 1e-6, std::format("the words '{}' are in the view", caption.text));
            }

            // Between two measures the curve is a line by powers of two: 16 KiB is halfway from 4 KiB to 64 KiB.
            const auto between = alongTheCurve(links[0].link, 16384.0);
            Assertions::assertTrue(between && std::abs(*between / mebibyte - 256.0) < 0.01, "halfway from 64 to 1024 MiB/s by powers of two is 256");
            Assertions::assertTrue(!alongTheCurve(links[0].link, 1000.0) && !alongTheCurve(links[0].link, 2.0 * mebibyte), "and there is no curve outside what was measured");
            Totals tiny;
            tiny.add({.kind = EventKind::Placed, .executor = 1, .domain = 1, .bytes = 16});
            Assertions::assertTrue(dotsOf(drawLinks(area, linksShown(survey, tiny, named)), LinkColours::used, true).empty(), "nor a ring there");
        })
        .Then("a link measured under load says both; two cards of one name are told apart by their memory; no measure at all is said, and a view too small says it is", [] {
            constexpr Area area{0.0F, 0.0F, 700.0F, 340.0F};
            MachineSurvey survey = chosen(2);
            survey.hostCopy = measured({{4096, 8192.0}, {1 << 20, 16384.0}});
            survey.hostCopyLoaded = measured({{4096, 2048.0}, {1 << 20, 4096.0}});
            survey.hostCopyLoaded->busyThreads = 7;
            Totals totals;
            totals.add({.kind = EventKind::Fetched, .executor = 1, .domain = 2, .bytes = 65536});
            const auto links = linksShown(survey, totals, named);
            Assertions::require(links.size() == 5, "copies in host memory and two links for each card, not {}", links.size());
            Assertions::assertTrue(links[2].name == "back from card 0" && links[2].went.transfers == 0 && links[4].name == "back from card 1" && links[4].went.transfers == 1,
                                   "what left the memory of the second card is not said of the first");
            const DeviceDrawing drawing = drawLinks(area, links);
            Assertions::require(rowOf(drawing, "Copies in host memory").contains("; while 7 other threads compute, 2.0 GiB/s at 4 KiB, 4.0 GiB/s at 1.0 MiB"), "{}", rowOf(drawing, "Copies in host memory"));

            const DeviceDrawing none = drawLinks(area, {});
            Assertions::assertTrue(none.shapes.size() == 1 && none.captions.size() == 1 && none.captions.front().text == "no link of this machine was measured", "nothing measured is said");
            const DeviceDrawing small = drawLinks({0.0F, 0.0F, 300.0F, 150.0F}, links);
            Assertions::assertTrue(small.shapes.size() == 1 && small.captions.size() == 1 && small.rows.size() == drawing.rows.size(), "too small, it says so, and its lines stay");
            Assertions::assertTrue(drawLinks({}, links).shapes.empty(), "and no area is nothing drawn");
        })
        .Then("with more links than there is room for, even in the smallest view, no name leaves the view or lies over another: they lose their figure, then the last are counted", [] {
            constexpr Area smallest{10.0F, 10.0F, linksLeastWidth, linksLeastHeight};
            for (const std::uint32_t cards : {1U, 2U, 3U, 8U}) {
                const auto links = linksShown(chosen(cards), {}, named);
                const DeviceDrawing drawing = drawLinks(smallest, links);
                for (const Shape& shape : drawing.shapes) {
                    Assertions::assertTrue(std::max(shape.y0, shape.y1) <= smallest.y + smallest.height + 0.01F && std::min(shape.y0, shape.y1) >= smallest.y - 0.01F, "what is drawn is in the view");
                }
                std::vector<Caption> names;
                std::ranges::copy_if(drawing.captions, std::back_inserter(names), [](const Caption& caption) { return caption.place == CaptionPlace::Told; });
                std::ranges::sort(names, {}, &Caption::y);
                for (std::size_t i = 0; i < names.size(); ++i) {
                    Assertions::assertTrue(names[i].y >= 0.0 && names[i].y + names[i].height <= 1.0 + 1e-6 && (i == 0 || names[i].y >= names[i - 1].y + names[i - 1].height - 1e-6), "names are in the view, one under the other");
                }
                const std::size_t others = links.size() - (names.back().text.starts_with("and ") ? names.size() - 1 : names.size());
                Assertions::require(others == 0 ? cards != 8 : names.back().text == std::format("and {} more, in the lines", others), "those without room are counted: {}", names.back().text);
                Assertions::assertTrue(names.front().text.contains('\n') == (links.size() * 40 <= 200), "a figure is with each name when there is room");
                Assertions::assertEqual(links.size() + 2, drawing.rows.size()); // each has its line whatever the room
            }
        })
        .Execute();
}};

} // namespace
