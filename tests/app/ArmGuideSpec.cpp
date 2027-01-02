// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for worldbolt.app.armguide, the loop that leads a real arm to a printed target while a person holds a
//       control down (ADR-028). The program that moves the arm is the real one, on an arm that is imitated; what a camera
//       would see is computed from where that arm says it is. No camera and no port is opened.

#include <cstdio>

import std;
import speclab;
import worldbolt.core;
import worldbolt.card;
import worldbolt.arm;
import worldbolt.app.armed;
import worldbolt.app.cardwatch;
import worldbolt.app.cardguide;
import worldbolt.app.armguide;
import worldbolt.sources.camera;
import worldbolt.app.realarm;

#include "../TempFile.hpp"
#include "../card/PaintedCards.hpp"
#include "../card/WatchedCards.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using namespace std::chrono_literals;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

/// A card seen by a camera that is upside down, as on the bench: +X of the arm is to the right, and up is down. 4 pixels a millimetre.
CardSeen cardAt(double x, double z, CardKind kind) {
    const auto pixel = [&](double right, double up) { return CardPoint{320.0 + 4.0 * (x + right), 240.0 + 4.0 * (z - up)}; };
    return {.kind = kind, .marks = {pixel(-10, 10), pixel(10, 10), pixel(10, -10), pixel(-10, -10), pixel(0, 0)}};
}

template <typename Until>
bool comes(Until until, std::chrono::milliseconds within = 15000ms) {
    for (const auto end = std::chrono::steady_clock::now() + within; !until(); std::this_thread::sleep_for(2ms)) {
        if (std::chrono::steady_clock::now() > end) {
            return false;
        }
    }
    return true;
}

/// An arm with its program, a camera and the page of a window, each on a thread of its own as in the application.
struct Led {
    TempFile record{"arm-guide"};
    ArmedArm arm{record.path(), [] { return startArmProgram(WORLDBOLT_IMITATED_ARM, "/dev/imitated"); }};
    ArmGuide guide;
    std::atomic<double> targetX{0.0}; ///< Where the target is, in the place of the arm.
    std::atomic<double> targetZ{0.0};
    std::atomic<bool> hidden{false};
    std::atomic<bool> shakes{false};  ///< The target trembles by 0.5 mm.
    std::atomic<bool> blind{false};   ///< No image comes any more.
    std::atomic<bool> holding{false};
    std::atomic<bool> gone{false};    ///< The page says nothing of the control any more, and did not say that it was let go.
    std::mutex mutex;
    std::string why;                  ///< Why the guide did not go on. Under the mutex.
    std::jthread camera;
    std::jthread page;

    explicit Led(std::chrono::milliseconds longest = 1000ms) : guide{arm, longest} {
        Assertions::require(arm.declare(ArmDeclared::with(ArmTool::PenHolder)).has_value() && arm.arm().has_value(), "it is asked to arm");
        page = std::jthread{[this](const std::stop_token& stop) {
            const auto directions = GuideDirections::learnt({0.0, 4.0}, {0.0, -4.0}, {4.0, 0.0}, {4.0, 0.0});
            while (!stop.stop_requested()) {
                arm.turned();
                arm.seen();
                if (holding && !gone) {
                    if (const auto held = guide.holds(directions); !held) {
                        const std::lock_guard lock{mutex};
                        why = held.error().message;
                        holding = false;
                    }
                }
                std::this_thread::sleep_for(50ms);
            }
        }};
        Assertions::require(comes([&] { return arm.shown().is == ArmedIs::Armed && !arm.shown().fresh && arm.shown().place && arm.shown().plans; }), "it is armed");
        const ArmPlace at = *arm.shown().place;
        targetX = at.x;
        targetZ = at.z - GuideLimits::above;
        camera = std::jthread{[this, at](const std::stop_token& stop) {
            ArmPlace card = at;
            double trembles = 0.25;
            while (!stop.stop_requested()) {
                card = arm.shown().place.value_or(card);
                CardsSeen cards{.carried = cardAt(card.x, card.z, CardKind::Carried), .still = cardAt(targetX + (shakes ? trembles : 0.0), targetZ, CardKind::Still), .marks = 10};
                trembles = -trembles;
                if (hidden) {
                    cards.still.reset();
                }
                if (!blind) {
                    guide.sees(cards, std::chrono::steady_clock::now(), 20.0);
                }
                std::this_thread::sleep_for(20ms);
            }
        }};
        std::this_thread::sleep_for(100ms);
    }
    [[nodiscard]] std::string kept() const {
        std::ifstream in{record.path()};
        return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
    }
    [[nodiscard]] std::string said() {
        const std::lock_guard lock{mutex};
        return why;
    }
};

const speclab::Register leadsWhileHeld{"While a person holds a control down, a real arm is led above its target, one move from each new image, by the program that moves it", "app,integration", [] {
    return speclab::Test("APP-GUIDE-004")
        .Then("held, it goes there and asks nothing more; let go at rest, it stays armed, and goes to where the target was moved once it is held again", [] {
            Led bench;
            for (const double away : {8.0, -4.0}) { // two teeth to a side, then three back
                bench.targetX = -8.11 + away;
                bench.holding = true;
                Assertions::require(comes([&] { return bench.guide.shown().done || !bench.arm.shown().live(); }), "it ends: {}", bench.kept());
                const GuideShown there = bench.guide.shown();
                Assertions::require(there.held && there.done && there.left && *there.left < GuideLimits::shortest && there.moves >= 2 && there.moves <= 5, "{} mm: {} ({})", away, there.said, bench.said());
                Assertions::require(!bench.arm.go("up").has_value(), "a person asks no move while it is guided");
                const std::size_t made = bench.arm.made().size();
                std::this_thread::sleep_for(500ms);
                Assertions::require(bench.arm.made().size() == made && bench.arm.made().back().guided, "and nothing more is asked");
                bench.holding = false;
                bench.guide.lets();
                Assertions::require(comes([&] { return bench.kept().ends_with("released'\n") || bench.kept().contains("no longer guided"); }) && bench.arm.shown().is == ArmedIs::Armed, "let go, it stays armed");
                std::this_thread::sleep_for(100ms);
            }
            Assertions::require(std::abs(bench.arm.shown().place->x + 12.11) < GuideLimits::shortest + 0.1, "it is where the target was last: X{}", bench.arm.shown().place->x);
            const std::string kept = bench.kept();
            Assertions::require(kept.contains("window: asks 'held'") && kept.contains(" seen ") && kept.contains("window: from an image ") && kept.contains("window: the guide: ") && !kept.contains("refused"), "the record says it: {}", kept);
            bench.arm.stop("a test");
        })
        .Then("it is stopped when no image comes, when the target is hidden or moved, when the control is let go on the way, and when nobody says any more that it is held", [] {
            struct Case {
                std::string_view said;
                std::function<void(Led&)> amiss;
            };
            const std::array<Case, 5> cases{{{"no new image came for 250 ms", [](Led& bench) { bench.blind = true; }},
                                             {"both cards were not seen for 250 ms: the target is not", [](Led& bench) { bench.hidden = true; }},
                                             {"from where the last image said that it would be", [](Led& bench) { bench.targetX = bench.targetX - 4.0; }},
                                             {"the control was released while the arm was sent somewhere", [](Led& bench) { bench.holding = false; bench.guide.lets(); }},
                                             {"it was not said that the control is still held", [](Led& bench) { bench.gone = true; }}}};
            std::vector<std::future<std::string>> found;
            for (const Case& one : cases) {
                found.push_back(std::async(std::launch::async, [&one]() -> std::string {
                    Led bench{ArmGuide::unseen};
                    bench.targetX = bench.targetX + 16.0;
                    bench.holding = true;
                    if (!comes([&] { return bench.arm.shown().is == ArmedIs::Moving; })) {
                        return "it does not go: " + bench.said() + bench.kept();
                    }
                    one.amiss(bench);
                    const auto since = std::chrono::steady_clock::now();
                    if (!comes([&] { return !bench.arm.shown().live(); })) {
                        return "it is not stopped";
                    }
                    if (std::chrono::steady_clock::now() - since > 4s) { // the imitated arm takes a second to answer the stop, and a move has to end before its place is judged
                        return "it is stopped too late";
                    }
                    return bench.kept();
                }));
            }
            for (std::size_t i = 0; i < cases.size(); ++i) {
                const std::string kept = found[i].get();
                Assertions::require(kept.contains(cases[i].said) && kept.contains("M410 was sent and answered"), "'{}' in: {}", cases[i].said, kept);
            }
        })
        .Then("nothing is asked while a card trembles, and it goes once both are at rest", [] {
            Led bench;
            bench.targetX = bench.targetX + 8.0;
            bench.shakes = true;
            bench.holding = true;
            std::this_thread::sleep_for(800ms);
            Assertions::require(bench.guide.shown().held && bench.guide.shown().moves == 0 && bench.arm.made().empty(), "not while it trembles: {}", bench.guide.shown().said);
            bench.shakes = false;
            Assertions::require(comes([&] { return bench.guide.shown().moves > 0; }), "then it goes: {}", bench.said());
            bench.arm.stop("a test");
        })
        .Then("a target that leads out of the box moves nothing, and the arm stays armed", [] {
            Led bench;
            bench.targetZ = bench.targetZ - 11.5; // the arm would be at Z0.55
            bench.holding = true;
            Assertions::require(comes([&] { return bench.guide.shown().done; }) && bench.guide.shown().said.contains("out of the box") && bench.arm.shown().live(), "{}", bench.guide.shown().said);
            Assertions::require(bench.arm.shown().place->z >= 1.0, "it stays in it");
            bench.arm.stop("a test");
        })
        .Execute();
}};

const speclab::Register begins{"A real arm is not guided before two moves of the run taught how it goes in the image, nor before both cards are seen", "app,unit", [] {
    return speclab::Test("APP-GUIDE-005")
        .Then("the last move up or down and the last to a side that the camera measured teach it, and no other", [] {
            const auto move = [](std::uint64_t number, std::string way, double x, double z, bool guided = false) { return ArmMade{.number = number, .way = std::move(way), .from = {0, 300, 10}, .to = {x, 300, 10 + z}, .guided = guided}; };
            const auto saw = [](std::uint64_t number, double right, double up) { return CardMove{.number = number, .way = CardWay{.right = right, .up = up}}; };
            const auto lacks = [](const std::vector<ArmMade>& made, const std::vector<CardMove>& seen, std::string_view what) {
                const auto found = directionsFrom(taughtBy(made, seen));
                Assertions::require(!found && found.error().message.contains(what), "'{}' and not '{}'", what, found ? "learned" : found.error().message);
            };
            lacks({}, {}, "up or down and one to +X");
            lacks({move(1, "up", 0, 4)}, {saw(1, 0, -4)}, "one move to +X or to -X");
            lacks({move(1, "minus", -4, 0), move(2, "away", 0, 0)}, {saw(1, -4, 0), saw(2, 0, 0)}, "one move up or down");
            lacks({move(1, "up", 0, 4), move(2, "plus", 4, 0)}, {saw(1, 0, -4), {.number = 2, .amiss = "hidden"}}, "one move to +X");
            lacks({move(1, "up", 0, 4), move(2, "guided", 4, 0, true)}, {saw(1, 0, -4), saw(2, 4, 0)}, "one move to +X");
            const auto found = directionsFrom(taughtBy({move(3, "up", 0, 4), move(4, "down", 0, -4), move(5, "minus", -4, 0)}, {saw(3, 2, 2), saw(4, 0.2, 4), saw(5, -4, 0.2)}));
            Assertions::require(found.has_value() && found->upsideDown() && std::abs(found->turned()) < 4.0, "a move down and one to -X do as well: {}", found ? "" : found.error().message);
        })
        .Then("what is still to be taught is asked by holding the control: up first, or the other way where the box ends", [] {
            const GuideTaught::Way one{{0, 4}, {0, 4}};
            const auto teaches = [](const GuideTaught& taught, const ArmPlace& at, std::string_view way) { Assertions::require(toTeach(taught, at) == way, "'{}' and not '{}'", way, toTeach(taught, at)); };
            teaches({}, {0, 300, 10}, "up");
            teaches({.up = one}, {0, 300, 10}, "plus");
            teaches({.side = one}, {0, 300, 10}, "up");
            teaches({.up = one, .side = one}, {0, 300, 10}, "");
            teaches({}, {0, 300, 38}, "down");
            teaches({.up = one}, {48, 300, 10}, "minus");
        })
        .Then("held with nothing taught, with no image, or with no arm that is armed, nothing is asked", [] {
            const TempFile record{"arm-guide-not"};
            ArmedArm arm{record.path(), [] { return startArmProgram(WORLDBOLT_IMITATED_ARM, "/dev/imitated"); }};
            ArmGuide guide{arm};
            const Result<GuideDirections> nothing = fail(ErrorCode::InvalidArgument, "ask one move first");
            const auto directions = GuideDirections::learnt({0.0, 4.0}, {0.0, -4.0}, {4.0, 0.0}, {4.0, 0.0});
            Assertions::assertTrue(guide.holds(nothing).error().message == "ask one move first", "nothing taught");
            Assertions::assertTrue(guide.holds(directions).error().message.contains("both cards"), "no image");
            guide.sees({.carried = cardAt(0, 10, CardKind::Carried), .still = cardAt(8, -40, CardKind::Still)}, std::chrono::steady_clock::now(), 20.0);
            Assertions::assertTrue(guide.holds(directions).error().message.contains("once it is armed"), "not armed");
            Assertions::assertTrue(!guide.shown().held && !std::filesystem::exists(record.path()), "and nothing was written");
        })
        .Execute();
}};

const speclab::Register fromTheScreen{"One control of the screen, held down, teaches the guide with two moves and then leads a real arm to its target", "app,integration", [] {
    return speclab::Test("APP-GUIDE-006")
        .Then("held, it goes up, then to a side, then to the target that the camera sees; let go on the way, the first of them is stopped; what comes late of one that was let go does nothing", [] {
            const TempFile record{"arm-guide-screen"};
            ArmedArm arm{record.path(), [] { return startArmProgram(WORLDBOLT_IMITATED_ARM, "/dev/imitated"); }};
            ArmGuide guide{arm, 1000ms};
            const auto stand = std::make_shared<worldbolt::test::CardsStand>();
            stand->first = 20.0;
            stand->firstRight = 0.0;
            stand->stillUp = -30.0;
            stand->stillRight = -8.0; // 8 mm to +X, which a camera in front of the arm sees to the left
            const auto paints = [stand]() -> Result<std::shared_ptr<CameraDevice>> { return std::make_shared<worldbolt::test::LiveCamera>(stand, worldbolt::test::Painting{.width = 480, .height = 480, .focal = 1000.0, .noise = 2.0}); };
            CardWatch watch{"/dev/imitated", 20.0, paints, arm, CardWatch::longestGap, [&guide](const CardsSeen& cards, CardWatch::Clock::time_point at, double side) { guide.sees(cards, at, side); }};
            RealArm real{"/dev/imitated", std::nullopt, []() -> Result<ArmReader> { return fail(ErrorCode::Io, "it is not read here"); }, &arm};
            real.guidedBy(guide);
            real.watchedBy(watch);
            std::atomic<std::uint64_t> press{0}; // the page, which says it every tenth of a second
            std::atomic<bool> refused{false};
            std::optional<ArmPlace> from;
            const std::jthread page{[&](const std::stop_token& stop) {
                while (!stop.stop_requested()) {
                    arm.turned();
                    arm.seen();
                    if (const auto at = arm.shown().place) {
                        from = from.value_or(*at);
                        stand->right = from->x - at->x;
                        stand->up = at->z - from->z;
                    }
                    if (const std::uint64_t now = press; now != 0 && !real.hold(now)) {
                        refused = true;
                    }
                    std::this_thread::sleep_for(30ms);
                }
            }};
            const auto control = [&] {
                const ArmBench bench = armBench(real.shown(), false, false);
                const auto found = std::ranges::find(bench.controls, "realarm:guide", &ArmBenchControl::id);
                return found == bench.controls.end() ? ArmBenchControl{} : *found;
            };
            const auto arms = [&] {
                Assertions::require(arm.declare(ArmDeclared::with(ArmTool::Nothing)).has_value() && arm.arm().has_value(), "it is asked to arm: {}", arm.shown().stopped);
            };
            const auto letsGo = [&](std::uint64_t which) {
                press = 0;
                std::this_thread::sleep_for(60ms);
                real.letGoOfGuide(which);
            };
            arms();
            Assertions::require(comes([&] { return control().enabled; }) && control().held && control().label.contains("teach the guide: Up"), "it teaches first: {}", control().label);
            press = 1;
            Assertions::require(comes([&] { return arm.shown().is == ArmedIs::Moving; }) && control().enabled && control().label.contains("let go to stop"), "held, it goes up: {}", control().label);
            letsGo(1);
            Assertions::require(comes([&] { return !arm.shown().live(); }) && arm.shown().stopped.contains("released while"), "let go on the way, it is stopped: {}", arm.shown().stopped);
            Assertions::require(!real.hold(1).has_value() && !arm.shown().live(), "and nothing of that time is heard any more");

            arms();
            Assertions::require(comes([&] { return control().enabled; }) && !real.hold(1).has_value() && arm.shown().is == ArmedIs::Armed, "nor once it is armed again");
            std::uint64_t which = 2;
            for (const std::string_view way : {"Up", "To +X"}) {
                Assertions::require(comes([&] { return control().enabled && control().label.contains(way); }), "{} is next: {}", way, control().label);
                const std::size_t before = arm.made().size();
                press = which;
                Assertions::require(comes([&] { return arm.made().size() == before + 1; }) && !arm.made().back().guided, "it is a move that a person asked");
                std::this_thread::sleep_for(700ms);
                Assertions::require(arm.made().size() == before + 1 && arm.shown().is == ArmedIs::Armed, "one, though it is still held");
                letsGo(which++);
            }
            Assertions::require(comes([&] { return control().enabled && control().label.contains("guide to the target"); }), "then it guides: {}", control().label);
            press = which;
            Assertions::require(comes([&] { return guide.shown().done; }) && guide.shown().left && *guide.shown().left < 2.1, "{} {}", guide.shown().said, arm.shown().stopped);
            const std::uint64_t late = which++;
            press = which; // pressed again, before it is heard that it was let go
            Assertions::require(comes([&] { return guide.shown().held; }), "it is held again");
            std::this_thread::sleep_for(100ms);
            real.letGoOfGuide(late);
            Assertions::require(guide.shown().held, "a late word of the time before does not let go of this one");
            Assertions::require(comes([&] { return guide.shown().done; }), "{}", guide.shown().said);
            letsGo(which);
            Assertions::require(!guide.shown().held, "its own does");
            const ArmBench bench = armBench(real.shown(), false, false);
            Assertions::require(arm.shown().is == ArmedIs::Armed && !refused && bench.axes.size() == 1 && bench.axes[0].first == "Left to go" && bench.axes[0].second != "-" && bench.moves.front()[0] == "Guided", "what is left stays said once it is let go: {}", bench.place);
            arm.stop("a test");
        })
        .Execute();
}};

} // namespace
