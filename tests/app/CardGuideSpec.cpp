// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for worldbolt.app.cardguide, what leads a real arm to a printed target (ADR-028), on images that are
//       computed and an arm that is a few numbers. They say nothing of a real camera, nor of a real arm.

import std;
import speclab;
import worldbolt.core;
import worldbolt.card;
import worldbolt.app.cardguide;

#include "../card/PaintedCards.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using namespace worldbolt::test;
using speclab::core::Assertions;

/// An arm, a target and a camera in front of them, turned in its plane. The arm is at (X, Z), and its card goes `part` of its way along X.
struct Stage {
    double turned{185.0}; ///< Of what is seen, against the clock: the camera of the bench is nearly upside down.
    double aslant{0.0};   ///< Of the card on the arm, against the clock as it is seen.
    double part{1.0};
    CardPoint arm{0.0, 10.0};
    CardPoint target{0.0, -40.0};
    double targetNearer{0.0};
    bool targetHidden{false};
    std::mt19937 random{28};

    /// From in front, what the arm calls +X is to the left.
    [[nodiscard]] CardPoint seen(const CardPoint& at) const {
        const double angle = turned * std::numbers::pi / 180.0;
        const double right = -at.x;
        const double up = at.y + 15.0; // the middle of the image is between the two
        return {right * std::cos(angle) - up * std::sin(angle), right * std::sin(angle) + up * std::cos(angle)};
    }
    [[nodiscard]] CardPoint carried() const { return {part * arm.x, arm.y}; }
    /// How far the card is from its place above the target, in millimetres, without any image.
    [[nodiscard]] double left() const { return std::hypot(target.x - carried().x, target.y + GuideLimits::above - carried().y); }
    [[nodiscard]] CardsSeen look() {
        const double slant = std::remainder(turned, 90.0); // a card is the same after a quarter of a turn
        std::vector<StandingCard> cards;
        const CardPoint at = seen(carried());
        cards.push_back({.x = at.x, .y = at.y, .turned = slant + aslant});
        if (!targetHidden) {
            const CardPoint to = seen(target);
            cards.push_back({.x = to.x, .y = to.y, .z = 300.0 - targetNearer, .turned = slant, .ring = true});
        }
        const Painting by{.width = 480, .height = 400, .focal = 1050.0, .noise = 2.0};
        const auto greys = painted(cards, by, random);
        const auto found = findCards({.bytes = greys, .geometry = {by.width, by.height}, .bytesPerRow = by.width});
        Assertions::require(found.has_value(), "an image is looked at");
        return *found;
    }
    /// The way that is seen of a move.
    [[nodiscard]] CardPoint goes(const CardPoint& way) {
        const CardsSeen before = look();
        arm = {arm.x + way.x, arm.y + way.y};
        const CardsSeen after = look();
        Assertions::require(before.carried && after.carried, "the card is seen");
        const auto plane = CardPlane::of(*before.carried, CardShape::side);
        Assertions::require(plane.has_value(), "it is a card");
        const CardWay found = wayOf(*plane, *before.carried, *after.carried);
        return {found.right, found.up};
    }
    [[nodiscard]] Result<GuideDirections> learns() {
        const CardPoint up = goes({0.0, 4.0});
        const CardPoint side = goes({4.0, 0.0});
        return GuideDirections::learnt({0.0, 4.0}, up, {4.0, 0.0}, side);
    }
};

const speclab::Register learnsDirections{"Two moves teach how the directions of an arm lie in the image of a camera, or nothing is guided", "app,unit", [] {
    return speclab::Test("APP-GUIDE-001")
        .Then("the ways of the arm are given back, be the camera upright, upside down or a little turned, which changes nothing: what is found is how the card sits on the arm", [] {
            for (const auto& [turned, aslant, down] : {std::tuple{0.0, 0.0, false}, std::tuple{185.0, 0.0, true}, std::tuple{-12.0, 0.0, false}, std::tuple{185.0, 5.0, true}, std::tuple{3.0, -15.0, false}}) {
                Stage stage{.turned = turned, .aslant = aslant, .part = 0.87};
                const auto found = stage.learns();
                Assertions::require(found.has_value(), "{} degrees: {}", turned, found ? "" : found.error().message);
                Assertions::require(std::abs(found->turned() + aslant) < 0.6 && found->upsideDown() == down, "{} degrees, the card {}: {} and {}", turned, aslant, found->turned(), found->upsideDown());
                const CardPoint back = found->armOf(stage.goes({-3.0, 2.0}));
                Assertions::require(std::hypot(back.x + 3.0, back.y - 2.0) < 0.05, "{} degrees: X{} Z{}", turned, back.x, back.y);
            }
        })
        .Then("nothing is learned from a way of another length, from directions that are not square, from a card that is on its side, nor from one direction twice", [] {
            const auto refused = [](CardPoint upAsked, CardPoint up, CardPoint sideAsked, CardPoint side, std::string_view why) {
                const auto found = GuideDirections::learnt(upAsked, up, sideAsked, side);
                Assertions::require(!found && found.error().message.contains(why), "'{}' and not '{}'", why, found ? "learned" : found.error().message);
            };
            const auto turned = [](double far, double degrees) { return CardPoint{far * std::cos(degrees * std::numbers::pi / 180.0), far * std::sin(degrees * std::numbers::pi / 180.0)}; };
            refused({0, 4}, {0, 3.3}, {4, 0}, {-4, 0}, "the move up");
            refused({0, 4}, {0, 4}, {4, 0}, {-4.7, 0}, "the move to the side");
            refused({0, 4}, {0, 4}, {4, 0}, turned(4, 168), "right angle");
            refused({0, 4}, turned(4, 112), {4, 0}, turned(4, 202), "from upright");
            refused({0, 4}, turned(4, 0), {4, 0}, turned(4, 90), "from upright");
            refused({0, 4}, {0, 4}, {0, 4}, {0, 4}, "not one up");
            refused({0, 4}, {0, std::nan("")}, {4, 0}, {-4, 0}, "the move up");
            refused({0, 0}, {0, 0}, {4, 0}, {-4, 0}, "the move up");
            Assertions::assertTrue(GuideDirections::learnt({0, 4}, turned(4, 108), {4, 0}, turned(4, 198)).has_value(), "18 degrees are taken");
        })
        .Execute();
}};

const speclab::Register leadsAboveTheTarget{"From each new image one short move is chosen, until the card of the arm is above the target as near as its moves allow", "app,unit", [] {
    return speclab::Test("APP-GUIDE-002")
        .Then("from each tooth of the rack to another, an arm that misses its end by up to 0.4 mm gets there without coming near the target, each move being one that its program takes", [] {
            Stage stage{.aslant = 4.0, .part = 0.87};
            const auto directions = stage.learns();
            Assertions::require(directions.has_value(), "the directions are learned");
            std::uniform_real_distribution<double> misses{-0.28, 0.28};
            const CardPoint off{-0.6, 0.5}; // the sensors, from the place it plans from
            for (const int tooth : {3, -4, 0, 1, -3, 2}) {
                stage.target.x = 4.0 * tooth;
                GuideJudge judge;
                int moves = 0;
                for (;; ++moves) {
                    Assertions::require(moves < 12, "tooth {}: it does not end, {:.2f} mm are left", tooth, stage.left());
                    const auto left = leftToGo(stage.look(), CardShape::side, *directions);
                    Assertions::require(left.has_value(), "tooth {}: {}", tooth, left ? "" : left.error().message);
                    Assertions::require(std::abs(left->far() - stage.left()) < 0.25, "tooth {}: {:.2f} mm are seen to be left, and {:.2f} are", tooth, left->far(), stage.left());
                    const auto went = judge.looks(*left);
                    Assertions::require(went.has_value(), "tooth {}: {}", tooth, went ? "" : went.error().message);
                    const auto way = nextMove(left->arm, off);
                    if (!way) {
                        break;
                    }
                    const double planned = std::hypot(way->x, way->y);
                    const double sensed = std::hypot(way->x - off.x, way->y - off.y);
                    Assertions::require(planned >= 2.0 && planned <= 5.0 && sensed >= 2.0 && sensed <= 5.0, "a move of {:.2f} mm, {:.2f} by the sensors", planned, sensed);
                    judge.moves(*way, *directions);
                    stage.arm = {stage.arm.x + way->x + misses(stage.random), stage.arm.y + way->y + misses(stage.random)};
                }
                Assertions::require(stage.left() < 2.9, "tooth {}: {:.2f} mm are left after {} moves", tooth, stage.left(), moves);
            }
        })
        .Then("nothing is asked for less than 2 mm, by the place it plans from or by its sensors; what one move would leave too short is made in two", [] {
            Assertions::assertTrue(!nextMove({1.4, 1.4}, {}) && !nextMove({0.0, 0.0}, {}) && !nextMove({std::nan(""), 3.0}, {}), "too little, nothing, or no number");
            Assertions::assertTrue(!nextMove({2.5, 0.0}, {0.9, 0.0}), "1.6 mm by the sensors");
            const auto far = [](const std::optional<CardPoint>& way) { return way ? std::hypot(way->x, way->y) : 0.0; };
            Assertions::assertTrue(std::abs(far(nextMove({3.0, 0.0}, {})) - 3.0) < 1e-9 && std::abs(far(nextMove({30.0, 40.0}, {})) - 4.0) < 1e-9, "whole, or 4 mm");
            Assertions::assertTrue(std::abs(far(nextMove({0.0, 5.0}, {})) - 2.5) < 1e-9, "5 mm in two halves");
            Assertions::assertTrue(std::abs(far(nextMove({0.0, 5.0}, {0.0, 0.9})) - 4.0) < 1e-9, "or not, when a half is too short by the sensors");
            std::mt19937 random{5};
            std::uniform_real_distribution<double> any{-12.0, 12.0};
            std::uniform_real_distribution<double> little{-0.7, 0.7};
            for (int i = 0; i < 20000; ++i) {
                const CardPoint left{any(random), any(random)};
                const CardPoint off{little(random), little(random)};
                if (const auto way = nextMove(left, off)) {
                    const double sensed = std::hypot(way->x - off.x, way->y - off.y);
                    Assertions::require(far(way) >= 2.0 && far(way) <= 5.0 && sensed >= 2.0 && sensed <= 5.0 && std::hypot(left.x - way->x, left.y - way->y) < std::hypot(left.x, left.y), "X{} Z{}", left.x, left.y);
                }
            }
        })
        .Execute();
}};

const speclab::Register saysWhenToStop{"An image that does not show both cards as they should be, or an arm that is not where the last one said, is a reason to stop", "app,unit", [] {
    return speclab::Test("APP-GUIDE-003")
        .Then("a card that is hidden, two of a kind, two that are too near, or not at one distance from the camera", [] {
            Stage stage;
            const auto directions = stage.learns();
            Assertions::require(directions.has_value(), "the directions are learned");
            const auto refused = [&](const CardsSeen& cards, std::string_view why) {
                const auto left = leftToGo(cards, CardShape::side, *directions);
                Assertions::require(!left && left.error().message.contains(why), "'{}' and not '{}'", why, left ? "taken" : left.error().message);
            };
            CardsSeen cards = stage.look();
            Assertions::require(leftToGo(cards, CardShape::side, *directions).has_value(), "both are seen");
            cards.several = true;
            refused(cards, "two cards of one kind");
            cards.several = false;
            cards.carried.reset();
            refused(cards, "the card the arm carries");
            stage.targetHidden = true;
            refused(stage.look(), "the target is not seen");
            stage.targetHidden = false;
            stage.targetNearer = 9.0; // 3 % larger
            refused(stage.look(), "not at one distance");
            stage.targetNearer = 4.0;
            Assertions::assertTrue(leftToGo(stage.look(), CardShape::side, *directions).has_value(), "1.4 % is taken");
            stage.targetNearer = 0.0;
            stage.target = {stage.arm.x, stage.arm.y - 41.0};
            refused(stage.look(), "nearer than 42");
        })
        .Then("a move that ends more than 1.5 mm from where the image said, a target that is moved meanwhile, or what is left that grows twice", [] {
            const auto at = [](double right, double up) { return GuideLeft{.arm = {99.0, 99.0}, .seen = {right, up}}; }; // the millimetres of the arm are not looked at
            // An arm whose card goes 0.86 of its way to the side, as on the bench, and up as it is asked.
            const auto directions = GuideDirections::learnt({0.0, 4.0}, {0.0, 4.0}, {4.0, 0.0}, {3.44, 0.0});
            Assertions::require(directions.has_value(), "the directions are learned");
            GuideJudge judge;
            Assertions::require(judge.looks(at(8.0, 0.0)).has_value(), "the first image");
            judge.moves({4.0 / 0.86, 0.0}, *directions);
            Assertions::require(judge.looks(at(4.9, 1.1)).has_value(), "1.4 mm aside");
            judge.moves({4.0 / 0.86, 0.0}, *directions);
            Assertions::require(!judge.looks(at(2.5, 1.1)).has_value(), "1.6 mm short");
            judge.begins();
            Assertions::require(judge.looks(at(8.0, 0.0)).has_value() && !judge.looks(at(4.0, 0.0)).has_value(), "the target went by a tooth, and no move was asked");
            judge.begins();
            Assertions::require(judge.looks(at(4.0, 0.0)).has_value(), "the control was let go: it begins again");
            judge.moves({-0.5 / 0.86, 0.0}, *directions);
            Assertions::require(judge.looks(at(4.5, 0.0)).has_value(), "it grew once");
            judge.moves({-0.5 / 0.86, 0.0}, *directions);
            const auto twice = judge.looks(at(5.0, 0.0));
            Assertions::require(!twice && twice.error().message.contains("twice"), "and twice");
        })
        .Execute();
}};

} // namespace
