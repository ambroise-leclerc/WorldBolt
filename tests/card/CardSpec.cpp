// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/card
// Role: scenarios for worldbolt.card, on images that are computed from cards whose places are known. No camera is used.

import std;
import speclab;
import worldbolt.core;
import worldbolt.card;

#include "PaintedCards.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::painted;
using worldbolt::test::Painting;
using worldbolt::test::StandingCard;

CardsSeen seenIn(const std::vector<StandingCard>& cards, const Painting& by, std::mt19937& random) {
    const auto greys = painted(cards, by, random);
    const auto seen = findCards({.bytes = greys, .geometry = {by.width, by.height}, .bytesPerRow = by.width, .step = 1});
    Assertions::require(seen.has_value(), "the image is looked at");
    return *seen;
}

const speclab::Register measuresAWay{"How far a printed card went is told from two images of it, in the millimetres of the card", "card,unit", [] {
    return speclab::Test("CARD-WAY-001")
        .Then("a card that goes by a known way, seen from in front, a little aside or in a light that is not even, is found to have gone by it within 0.01 mm, while the one that stays is found to stay", [] {
            std::mt19937 random{11};
            struct Seen {
                std::string_view what;
                double turned;
                double aside;
                Painting by;
            };
            const std::vector<Seen> views{{"from in front", 0.0, 0.0, {}},
                                          {"turned", 8.0, 0.0, {}},
                                          {"15 degrees aside", 0.0, 15.0, {}},
                                          {"with noise and an uneven light", 3.0, 5.0, {.noise = 3.0, .slope = 0.35}},
                                          {"half as large", 0.0, 0.0, {.focal = 800.0}}};
            const StandingCard still{.x = 22.0, .y = -8.0, .ring = true};
            for (const Seen& view : views) {
                const StandingCard from{.x = -22.0, .y = -3.0, .turned = view.turned, .aside = view.aside};
                const CardsSeen before = seenIn({from, still}, view.by, random);
                Assertions::require(before.carried && before.still && !before.several, "{}: both cards are found among {} marks", view.what, before.marks);
                const auto plane = CardPlane::of(*before.carried, CardShape::side);
                const auto stillPlane = CardPlane::of(*before.still, CardShape::side);
                Assertions::require(plane && stillPlane, "{}: each has its plane", view.what);
                for (const auto& [across, up] : {std::pair{0.0, 4.0}, std::pair{0.0, -4.0}, std::pair{4.0, 0.0}, std::pair{-2.5, 1.3}}) {
                    // The way is in the plane of the card: along it, and up.
                    StandingCard to = from;
                    to.x += across * std::cos(view.aside * std::numbers::pi / 180.0);
                    to.z += across * std::sin(view.aside * std::numbers::pi / 180.0);
                    to.y += up;
                    const CardsSeen after = seenIn({to, still}, view.by, random);
                    Assertions::require(after.carried && after.still, "{}: they are found again", view.what);
                    const CardWay way = wayOf(*plane, *before.carried, *after.carried);
                    Assertions::require(std::abs(way.far() - std::hypot(across, up)) < 0.01, "{}: {:.3f} mm for {:.3f}", view.what, way.far(), std::hypot(across, up));
                    const double roll = -view.turned * std::numbers::pi / 180.0;
                    Assertions::require(std::hypot(way.right - (across * std::cos(roll) - up * std::sin(roll)), way.up - (across * std::sin(roll) + up * std::cos(roll))) < 0.01,
                                        "{}: to the right and up as the card has them: {:.3f} {:.3f}", view.what, way.right, way.up);
                    Assertions::require(std::abs(way.turned) < 0.2 && std::abs(way.larger - 1.0) < 0.004, "{}: it neither turned nor grew: {} {}", view.what, way.turned, way.larger);
                    Assertions::require(wayOf(*stillPlane, *before.still, *after.still).furthest < 0.01, "{}: the other stayed", view.what);
                }
            }
        })
        .Then("one that turns, and one that comes nearer, are said to: their way is not to be believed as another", [] {
            std::mt19937 random{12};
            const CardsSeen before = seenIn({{}}, {}, random);
            const auto plane = CardPlane::of(*before.carried, CardShape::side);
            Assertions::require(plane.has_value(), "it has its plane");
            const CardWay turned = wayOf(*plane, *before.carried, *seenIn({{.turned = 2.0}}, {}, random).carried);
            Assertions::assertTrue(std::abs(turned.turned - 2.0) < 0.1 && turned.far() < 0.01, std::format("{} degrees", turned.turned));
            const CardWay nearer = wayOf(*plane, *before.carried, *seenIn({{.z = 294.0}}, {}, random).carried);
            Assertions::assertTrue(std::abs(nearer.larger - 300.0 / 294.0) < 0.002, std::format("{} times larger", nearer.larger));
        })
        .Then("the millimetres are those of the side that is given, and one that is no length is refused", [] {
            std::mt19937 random{13};
            const CardsSeen before = seenIn({{}}, {}, random);
            const CardsSeen after = seenIn({{.y = 4.0}}, {}, random);
            const auto plane = CardPlane::of(*before.carried, 19.0);
            Assertions::require(plane.has_value() && std::abs(wayOf(*plane, *before.carried, *after.carried).up - 3.8) < 0.01, "a card printed at 95 % tells 3.8 mm where one of 20 mm tells 4");
            for (const double side : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
                Assertions::require(!CardPlane::of(*before.carried, side), "a side of {}", side);
            }
            CardSeen flat = *before.carried;
            flat.marks = {{{0.0, 0.0}, {1.0, 0.0}, {2.0, 0.0}, {3.0, 0.0}, {1.5, 0.0}}};
            Assertions::assertTrue(!CardPlane::of(flat, 20.0), "marks in a line are no card");
        })
        .Execute();
}};

const speclab::Register findsOnlyCards{"Only whole cards are taken for cards, and two of a kind for none", "card,unit", [] {
    return speclab::Test("CARD-FIND-001")
        .Then("a card that is cut by the edge, too small, too pale or one mark short is not found; a wall of discs is no card; two carried cards are said to be several", [] {
            std::mt19937 random{14};
            const auto none = [](const CardsSeen& seen) { return !seen.carried && !seen.still; };
            Assertions::require(none(seenIn({}, {}, random)), "nothing in an empty image");
            Assertions::require(none(seenIn({{.x = -52.0}}, {}, random)), "one that is cut");
            Assertions::require(none(seenIn({{}}, {.focal = 350.0}, random)), "discs of 7 pixels");
            Assertions::require(none(seenIn({{}}, {.paper = 100.0, .ink = 70.0}, random)), "a print that is too pale");
            Assertions::require(none(seenIn({{.turned = 45.0}}, {}, random)), "one on its corner, which has no upper left");
            Assertions::require(seenIn({{.turned = 30.0}}, {}, random).carried && seenIn({{.turned = -30.0}}, {}, random).carried, "but one turned by 30 degrees is");
            const CardsSeen two = seenIn({{.x = -22.0}, {.x = 22.0}}, {}, random);
            Assertions::require(two.several && !two.carried, "two of a kind");
            const CardsSeen spare = seenIn({{.x = -36.0}, {.x = 0.0}, {.x = 36.0, .ring = true}}, {}, random);
            Assertions::require(spare.several && !spare.carried && spare.still, "which says nothing against the other kind");

            Painting by;
            auto greys = painted({{}}, by, random);
            const auto look = [&] { return findCards({.bytes = greys, .geometry = {by.width, by.height}, .bytesPerRow = by.width, .step = 1}); };
            const auto whole = look();
            Assertions::require(whole && whole->carried && whole->marks == 5, "a whole one has five marks");
            for (std::uint32_t y = 0; y < by.height / 2 - 30; ++y) {
                for (std::uint32_t x = 0; x < by.width / 2 - 30; ++x) {
                    greys[static_cast<std::size_t>(y) * by.width + x] = 205;
                }
            }
            const auto cut = look();
            Assertions::require(cut && cut->marks == 4 && none(*cut), "without one of its discs it is none");
            // Its middle mark 2 mm too far to the right: four discs around a mark are not enough.
            greys = painted({{}}, by, random);
            for (std::uint32_t y = by.height / 2 - 22; y < by.height / 2 + 22; ++y) {
                const auto row = greys.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(y) * by.width + by.width / 2);
                std::shift_right(row - 34, row + 34, 11);
                std::fill(row - 34, row - 23, std::uint8_t{205});
            }
            const auto aside = look();
            Assertions::require(aside && aside->marks == 5 && none(*aside), "nor with its middle mark elsewhere: {} marks", aside->marks);
            for (std::uint32_t y = 0; y < by.height; ++y) {
                for (std::uint32_t x = 0; x < by.width; ++x) {
                    const double dx = x % 60 - 30.0;
                    const double dy = y % 60 - 30.0;
                    greys[static_cast<std::size_t>(y) * by.width + x] = std::hypot(dx, dy) < 16.0 ? 35 : 205;
                }
            }
            const auto wall = look();
            Assertions::require(wall && wall->marks > 50 && none(*wall), "a wall of discs is none: {} marks", wall->marks);
        })
        .Then("an image that has not all its bytes is refused, and one whose greys are apart is read as one whose greys are not", [] {
            std::mt19937 random{15};
            Painting by;
            const auto greys = painted({{}}, by, random);
            std::vector<std::uint8_t> apart((std::size_t{2} * by.width + 6) * by.height, 255);
            for (std::uint32_t y = 0; y < by.height; ++y) {
                for (std::uint32_t x = 0; x < by.width; ++x) {
                    apart[y * (std::size_t{2} * by.width + 6) + std::size_t{2} * x] = greys[static_cast<std::size_t>(y) * by.width + x];
                }
            }
            const auto one = findCards({.bytes = greys, .geometry = {by.width, by.height}, .bytesPerRow = by.width, .step = 1});
            const auto other = findCards({.bytes = apart, .geometry = {by.width, by.height}, .bytesPerRow = std::size_t{2} * by.width + 6, .step = 2});
            Assertions::require(one && other && one->carried && other->carried, "it is found in both");
            for (std::size_t i = 0; i < 5; ++i) {
                Assertions::require(one->carried->marks[i].x == other->carried->marks[i].x && one->carried->marks[i].y == other->carried->marks[i].y, "at the same place");
            }
            Assertions::assertTrue(!findCards({.bytes = std::span{greys}.first(greys.size() - 1), .geometry = {by.width, by.height}, .bytesPerRow = by.width, .step = 1}), "one byte short, it is refused");
        })
        .Execute();
}};

const speclab::Register printedAsLookedFor{"The sheet to print has the cards that are looked for", "card,unit", [] {
    return speclab::Test("CARD-SHEET-001")
        .Then("each card of the sheet has four discs and a mark of the size and at the places the program looks for, in millimetres of the paper", [] {
            std::ifstream in{WORLDBOLT_CARDS_SHEET};
            const std::string sheet{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
            Assertions::require(sheet.contains(R"(width="210mm" height="297mm" viewBox="0 0 210 297")"), "a unit of the drawing is a millimetre");
            const auto count = [&](const std::string& part) {
                std::size_t found = 0;
                for (std::size_t at = sheet.find(part); at != std::string::npos; at = sheet.find(part, at + 1)) {
                    ++found;
                }
                return found;
            };
            const double half = 0.5 * CardShape::side;
            for (const auto& [x, y] : {std::pair{-half, -half}, std::pair{half, -half}, std::pair{half, half}, std::pair{-half, half}}) {
                Assertions::require(count(std::format(R"(<circle cx="{}" cy="{}" r="{}" fill="#000000"/>)", x, y, 0.5 * CardShape::mark)) == 4, "a disc at {},{} of each of the four", x, y);
            }
            Assertions::require(count(std::format(R"(<circle cx="0" cy="0" r="{}" fill="#000000"/>)", 0.5 * CardShape::mark)) == 2, "two carried cards");
            Assertions::require(count(std::format(R"(<circle cx="0" cy="0" r="{}" fill="none" stroke="#000000" stroke-width="{}"/>)", 0.25 * (CardShape::mark + CardShape::hole), 0.5 * (CardShape::mark - CardShape::hole))) == 2, "two still ones");
        })
        .Execute();
}};

} // namespace
