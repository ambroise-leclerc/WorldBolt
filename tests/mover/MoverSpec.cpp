// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/mover
// Role: scenarios for worldbolt.mover, what moves a real arm (ADR-026). No arm is opened: one is
//       imitated, with its time, as the source of its firmware says it behaves; and another is at
//       the other end of a pseudo-terminal. No scenario shows that a real arm stops.

#include <fcntl.h>
#include <sys/ioctl.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <unistd.h>

import std;
import speclab;
import worldbolt.mover;

#include "ImitatedArm.hpp"

namespace {

using namespace worldbolt::mover;
using namespace worldbolt::test;
using namespace std::chrono_literals;
using speclab::core::Assertions;

/// An arm, its gate, and what the gate said.
struct Bench {
    std::shared_ptr<Imitated> arm = std::make_shared<Imitated>();
    std::vector<std::string> said;
    std::optional<std::string> deafTo; ///< Lines that begin so are not taken: who asks is gone.
    Mover::Clock::time_point held{};  ///< When it last said that the control is held.
    bool released{false};             ///< It said that it is not any more, in a line that was not taken yet.
    Mover::Clock::time_point spoke{}; ///< When the program that asks last said something.
    std::string halt; ///< Why nothing more may be sent.
    std::optional<std::pair<std::string, std::function<void()>>> during; ///< What happens when a line that begins so is said.
    std::unique_ptr<Mover> gate;

    explicit Bench(const std::function<void(Imitated&)>& amiss = {}) {
        spoke = held = arm->now += 100s; // an image can then be older than the gate
        if (amiss) {
            amiss(*arm);
        }
        gate = std::make_unique<Mover>(std::make_unique<ImitatedPort>(arm), [this](const std::string& line) { said.push_back(line); if (during && line.starts_with(during->first)) { during->second(); } return !(deafTo && line.starts_with(*deafTo)); }, [this] { return Mover::Asker{.amiss = halt, .last = spoke, .held = held, .released = released}; }, [this] { return arm->now; });
    }
    /// The program that asks says a line.
    void ask(std::string_view line) {
        spoke = arm->now;
        if (line == "held") {
            held = arm->now;
        }
        gate->heard(line);
    }
    /// A move whose image was taken that long ago.
    void guide(std::string_view to, std::chrono::milliseconds ago) {
        ask(std::format("go {} seen {}", to, std::chrono::duration_cast<std::chrono::milliseconds>((arm->now - ago).time_since_epoch()).count()));
    }
    /// Time goes by with the control held.
    void hold(std::chrono::milliseconds time) {
        for (auto gone = 0ms; gone < time && !gate->over(); gone += 50ms) {
            arm->now += 50ms;
            ask("held");
            gate->tick();
        }
    }
    /// Time goes by, the program that asks being there or not.
    void wait(std::chrono::milliseconds time, bool alive = true) {
        for (auto gone = 0ms; gone < time && !gate->over(); gone += 50ms) {
            arm->now += 50ms;
            if (alive) {
                ask("alive");
            }
            gate->tick();
        }
    }
    [[nodiscard]] const std::string& last() const { return said.back(); }
    /// The arm was told to stop, once, and nothing after it, whatever is asked.
    void stopped(std::string_view why, std::string_view what) {
        Assertions::require(gate->over() && last().starts_with("stopped: ") && last().contains(why), "{}: '{}' and not '{}'", what, why, last());
        Assertions::require(arm->sent.back() == "M410" && std::ranges::count(arm->sent, "M410") == 1, "{}: the stop is the last line, and is sent once", what);
        const auto before = arm->sent.size();
        for (const std::string_view line : {"alive", "arm pen", "go 0 312 12", "stop"}) {
            ask(line);
            gate->tick();
        }
        Assertions::require(arm->sent.size() == before, "{}: nothing is sent after it", what);
    }
};

const speclab::Register limitsHold{"Only a move within the limits can be sent to an arm, once it is armed", "mover,unit", [] {
    return speclab::Test("ARM-MOVE-001")
        .Then("between any two places, a move is made only when both are in the box and 2 to 5 mm apart, and its words hold them", [] {
            std::mt19937 random{26};
            std::uniform_real_distribution<double> aside{-36.0, 36.0};
            std::uniform_real_distribution<double> little{-4.0, 4.0};
            int made = 0;
            for (int trial = 0; trial < 20000; ++trial) {
                const Place from{aside(random), 300.0 + aside(random), aside(random)};
                const Place to{from.x + little(random), from.y + little(random), from.z + little(random)};
                const auto step = Step::between(from, to);
                if (!step) {
                    continue;
                }
                ++made;
                double feed = 0.0;
                Place at;
                Assertions::require(std::sscanf(step->words().c_str(), "G1 X%lf Y%lf Z%lf F%lf", &at.x, &at.y, &at.z, &feed) == 4 && feed == 300.0, "its words are a straight line at F300: {}", step->words());
                Assertions::require(std::abs(at.x) <= 30.0 && std::abs(at.y - 300.0) <= 30.0 && at.z >= 0.0 && at.z <= 30.0, "{} is out of the box", step->words());
                Assertions::require(apart(from, at) <= 5.0 + 1e-9 && apart(from, at) >= 2.0 - 1e-9, "{} is too long or too short", step->words());
            }
            Assertions::assertTrue(made > 1000, "and many are made");
            constexpr double nan = std::numeric_limits<double>::quiet_NaN();
            Assertions::assertTrue(!Step::between({0.0, 300.0, 5.0}, {nan, 303.0, 5.0}) && !Step::between({nan, 300.0, 5.0}, {0.0, 303.0, 5.0}), "none from or to what is not a number");
        })
        .Then("an arm is armed when it is the one expected, of the version whose source was read, set to a pen, in the box, and where its sensors say; it was only asked questions", [] {
            Bench bench;
            bench.ask("go -8.11 315 12.05");
            Assertions::assertTrue(bench.last().starts_with("refused: the arm is not armed") && bench.arm->sent.empty(), "before that no move is taken, and nothing is sent");
            bench.ask("arm pen");
            Assertions::require(bench.gate->armed(), "it is armed: {}", bench.last());
            Assertions::assertTrue(bench.arm->sent == std::vector<std::string>{"M114", "M2010", "M2011", "M888", "M895"}, "after five questions");
        })
        .Then("any other is not, and is sent neither a move nor a stop", [] {
            const std::array<std::pair<std::string_view, std::function<void(Imitated&)>>, 9> amiss{{
                {"another machine", [](Imitated& arm) { arm.name = "Count"; }},
                {"another firmware", [](Imitated& arm) { arm.firmware = "Firmware V2.4.5"; }},
                {"set to a laser", [](Imitated& arm) { arm.module = "The current module is LASER"; }},
                {"set to nothing known", [](Imitated& arm) { arm.module = "The current module maybe Custom Module!"; }},
                {"out of the box", [](Imitated& arm) { arm.at = arm.asked = arm.from = {35.09, 291.83, -19.24}; }},
                {"pushed since", [](Imitated& arm) { arm.push = {0.0, 1.5, 0.0}; }},
                {"it has no such question", [](Imitated& arm) { arm.firmware = "echo:Unknown command: \"M2010\""; }},
                {"it says nothing", [](Imitated& arm) { arm.mute = "M114"; }},
                {"it does not say its place", [](Imitated& arm) { arm.mute = "M895"; }},
            }};
            for (const auto& [what, make] : amiss) {
                Bench bench{make};
                bench.ask("arm pen");
                Assertions::require(bench.gate->over() && !bench.gate->armed() && bench.last().contains("no stop was sent"), "{}: {}", what, bench.last());
                Assertions::require(std::ranges::all_of(bench.arm->sent, [](const std::string& line) { return line != "M410" && !line.starts_with("G"); }), "{}: it was only asked", what);
            }
        })
        .Then("a place out of the limits is refused, nothing is sent for it, and the arm stays armed", [] {
            Bench bench;
            bench.ask("arm pen");
            for (const std::string_view place : {"go -8.11 317 12.05", "go -8.11 311.5 12.05", "go 0 300 -1", "go 0 1000 12"}) {
                bench.ask(place);
                Assertions::require(bench.last().starts_with("refused: ") && bench.gate->armed(), "{}: {}", place, bench.last());
            }
            Assertions::assertEqual(std::size_t{0}, bench.arm->moves());
        })
        .Then("an answer that does not count the steps of the three motors, twice, is no proof that they are still", [] {
            const auto made = [](std::string_view planned, std::string_view done) { return stepsMade({std::format("X:0.00 Y:300.00 Z:0.00 E:0.00 {}", planned), std::format(" {}", done)}); };
            Assertions::assertTrue(made("Count A:3308 B:29560 C:-31342", "Count A:3308 B:29560 C:-31342") == true, "as the arm that was read answered");
            Assertions::assertTrue(made("Count A:3308 B:29560 C:-31342", "Count A:3308 B:29560 C:-31341") == false, "one step is missing");
            for (const std::string_view amiss : {"Count A: C:", "Count A:1 B:2", "Count A:1 B:2 C:", "Count A:1 B:x C:3", "Count A:1 B:2 C:3 4", "Count", ""}) {
                Assertions::require(!made(amiss, amiss).has_value(), "'{}', twice, says nothing", amiss);
            }
        })
        .Then("the limits hold from where the firmware believes to be, as well as from where the sensors are", [] {
            for (const auto& [push, place] : {std::pair{0.8, "go -8.11 316.5 12.05"}, std::pair{-0.8, "go -8.11 315.5 12.05"}}) {
                Bench bench{[push](Imitated& arm) { arm.push = {0.0, push, 0.0}; }};
                bench.ask("arm pen");
                bench.ask(place);
                Assertions::require(bench.last().contains("longer than 5 mm") && bench.gate->armed() && bench.arm->moves() == 0, "{} mm apart: {}", push, bench.last());
            }
        })
        .Execute();
}};

const speclab::Register overWhenSensed{"A move is over when the sensors of the arm say so, and not when it says ok", "mover,unit", [] {
    return speclab::Test("ARM-MOVE-002")
        .Then("the next move is refused until the arm is near its end and had the time its speed needs; then it is taken", [] {
            Bench bench;
            bench.ask("arm pen");
            bench.ask("go -8.11 315 12.05");
            Assertions::require(bench.gate->moving() && bench.arm->moves() == 1, "it goes: {}", bench.last());
            bench.wait(600ms);
            bench.ask("go -8.11 318 12.05");
            Assertions::assertTrue(bench.last() == "refused: the last move is not over" && bench.arm->moves() == 1, "none waits behind another");
            bench.wait(500ms);
            Assertions::require(!bench.gate->moving() && !bench.gate->over(), "it arrived: {}", bench.last());
            bench.ask("go -8.11 318 12.05");
            Assertions::assertEqual(std::size_t{2}, bench.arm->moves());
        })
        .Then("an arm slower than it was asked is near its end before its motors made every step: the move is not over until they did, and one that never does is stopped", [] {
            Bench slow{[](Imitated& arm) { arm.speed = Limits::speed * 0.8; }};
            slow.ask("arm pen");
            slow.ask("go -8.11 315 12.05");
            slow.wait(850ms);
            Assertions::assertTrue(apart(slow.arm->sensed(), {-8.11, 315.0, 12.05}) < Limits::near && slow.gate->moving(), "near, had its time, and still moving");
            slow.ask("go -8.11 318 12.05");
            Assertions::assertEqual(std::size_t{1}, slow.arm->moves());
            slow.wait(1s);
            Assertions::require(!slow.gate->moving() && !slow.gate->over(), "then it is over: {}", slow.last());

            Bench never{[](Imitated& arm) { arm.speed = Limits::speed * 0.23; }};
            never.ask("arm pen");
            never.ask("go -8.11 315 12.05");
            never.wait(60s);
            never.stopped("did not end its move in time", "too slow");
        })
        .Then("an arm that goes sixty times as fast, as its manual would have it, is found near its end at once, and its next move still waits", [] {
            Bench bench{[](Imitated& arm) { arm.speed = 60.0 * Limits::speed; }};
            bench.ask("arm pen");
            bench.ask("go -8.11 315 12.05");
            bench.wait(600ms);
            Assertions::assertTrue(bench.gate->moving(), "it is not taken for over");
            bench.wait(1s);
            const auto arrived = std::ranges::find_if(bench.said, [](const std::string& line) { return line.starts_with("arrived"); });
            Assertions::require(arrived != bench.said.end(), "it arrived");
            const auto after = std::stoi(arrived->substr(arrived->find("after ") + 6));
            Assertions::assertTrue(after <= 250, "and the time it took to be near is said, which tells the two speeds apart");
        })
        .Then("an arm whose sensors were a little off its place when it was armed, as the real one, is judged from there: it goes there and back, is stopped when it goes further aside, and the box holds for its sensors", [] {
            const Place off{-0.45, 0.40, 0.56}; // what was read on the bench: 0.82 mm
            const auto settled = [&](Imitated& arm) { arm.push = off; };
            Bench bench{settled};
            bench.ask("arm pen");
            Assertions::require(bench.gate->armed() && bench.last().contains("0.82 mm from the place it plans from"), "it is armed, and that is said: {}", bench.last());
            for (const std::string_view place : {"go -8.11 315 12.05", "go -8.11 311 12.05", "go -12.11 311 12.05"}) {
                bench.ask(place);
                bench.wait(400ms);
                bench.arm->push = {off.x - 0.46, off.y, off.z}; // its sensors turn by one of their steps, further
                bench.wait(2s);
                bench.arm->push = off;
                Assertions::require(!bench.gate->over() && !bench.gate->moving() && std::ranges::any_of(bench.said, [](const std::string& line) { return line.starts_with("arrived"); }), "{}: {}", place, bench.last());
            }
            Assertions::assertEqual(std::size_t{3}, bench.arm->moves());
            bench.ask("go -12.11 315 12.05");
            bench.wait(300ms);
            bench.arm->push = {off.x - 1.2, off.y, off.z};
            bench.wait(1s);
            bench.stopped("aside from its way", "further than 1 mm from there");

            Bench stays{[&](Imitated& arm) { settled(arm); arm.drops = true; }};
            stays.ask("arm pen");
            stays.ask("go -8.11 313.5 12.05");
            Assertions::require(stays.arm->moves() == 1, "it is sent: {}", stays.last());
            stays.wait(60s);
            stays.stopped("did not arrive", "off, and it stays");

            Bench nearly{[](Imitated& arm) { arm.push = {0.0, -0.95, 0.0}; arm.drops = true; }};
            nearly.ask("arm pen");
            nearly.arm->push = {};
            nearly.ask("go -8.11 313.03 12.05");
            Assertions::require(nearly.last().contains("1.07 mm are left to go") && nearly.gate->armed() && nearly.arm->moves() == 0, "a move that an arm that stays could pass for is refused, though 2 mm from both places: {}", nearly.last());

            Bench edge{[&](Imitated& arm) { settled(arm); arm.at = arm.asked = arm.from = {-8.11, 311.01, 26.0}; }};
            edge.ask("arm pen");
            edge.ask("go -8.11 311.01 29.8");
            Assertions::require(edge.last().contains("would end out of the box") && edge.gate->armed() && edge.arm->moves() == 0, "a place in the box where its sensors would not be is refused: {}", edge.last());
        })
        .Then("an arm that says ok and does not move is found out, however short the move", [] {
            for (const std::string_view place : {"go -8.11 313.02 12.05", "go -8.11 316 12.05"}) {
                Bench bench{[](Imitated& arm) { arm.drops = true; }};
                bench.ask("arm pen");
                bench.ask(place);
                bench.wait(60s);
                bench.stopped("did not arrive", place);
            }
        })
        .Then("one that drops a move out of its reach is stopped, though ok follows; so is one that goes aside, or is pushed at rest", [] {
            Bench reach{[](Imitated& arm) { arm.toMove = "XY beyond limit.....\nok"; arm.drops = true; }};
            reach.ask("arm pen");
            reach.ask("go -8.11 315 12.05");
            reach.stopped("beyond limit", "out of reach");

            Bench odd{[](Imitated& arm) { arm.toMove = "echo:busy: processing\nok"; }};
            odd.ask("arm pen");
            odd.ask("go -8.11 315 12.05");
            odd.stopped("'echo:busy: processing' to a move", "anything but ok");

            Bench aside;
            aside.ask("arm pen");
            aside.ask("go -8.11 315 12.05");
            aside.wait(300ms);
            aside.arm->push = {1.5, 0.0, 0.0};
            aside.wait(1s);
            aside.stopped("aside from its way", "aside");

            Bench pushed;
            pushed.ask("arm pen");
            pushed.arm->push = {0.0, 0.0, 1.5};
            pushed.wait(2s);
            pushed.stopped("from where it was left", "pushed");
        })
        .Execute();
}};

const speclab::Register whileItIsGuided{"While a camera guides the arm, what moves it holds that a person holds the control down, how old each image is, and for how long", "mover,unit", [] {
    return speclab::Test("ARM-MOVE-005")
        .Then("held, it takes moves that say when their image was taken, one at a time and within the same limits; released at rest, it stays armed and takes the others again", [] {
            Bench bench;
            bench.ask("arm pen");
            bench.ask("held");
            Assertions::require(bench.gate->guided() && bench.last().starts_with("guided"), "{}", bench.last());
            bench.ask("go -8.11 315 12.05");
            Assertions::require(bench.last().starts_with("refused") && bench.last().contains("does not say when"), "{}", bench.last());
            bench.guide("-8.11 315 12.05", 200ms);
            Assertions::require(bench.gate->moving() && bench.arm->moves() == 1, "an image of 200 ms: {}", bench.last());
            bench.guide("-8.11 311 12.05", 0ms);
            Assertions::require(bench.last().contains("not over") && bench.arm->moves() == 1, "one at a time");
            bench.hold(2s);
            Assertions::require(!bench.gate->moving() && !bench.gate->over(), "it arrived: {}", bench.last());
            for (const std::string_view to : {"-8.11 321 12.05", "-8.11 316 12.05", "-8.11 331 12.05"}) {
                bench.guide(to, 0ms);
                Assertions::require(bench.last().starts_with("refused") && bench.arm->moves() == 1, "{}: no limit is raised: {}", to, bench.last());
            }
            bench.ask("released");
            Assertions::require(!bench.gate->guided() && bench.gate->armed() && bench.last().starts_with("no longer guided"), "{}", bench.last());
            bench.wait(2s);
            bench.guide("-8.11 311 12.05", 0ms);
            Assertions::require(bench.last().starts_with("refused") && bench.last().contains("not held"), "{}", bench.last());
            bench.ask("go -8.11 311 12.05");
            Assertions::require(bench.gate->moving(), "a move a person asks");
            bench.wait(2s);
            bench.ask("held");
            bench.guide("-8.11 315 12.05", 250ms);
            Assertions::require(bench.gate->moving() && bench.arm->moves() == 3, "held again, an image just young enough: {}", bench.last());
        })
        .Then("a move that a person asks by holding the control has no image, and is held as the others are", [] {
            Bench bench;
            bench.ask("arm pen");
            bench.ask("go -8.11 315 12.05 by hand");
            Assertions::require(bench.last().starts_with("refused") && bench.last().contains("not held") && bench.arm->moves() == 0, "not while it is not held: {}", bench.last());
            bench.ask("held");
            bench.ask("go -8.11 321 12.05 by hand");
            Assertions::require(bench.last().starts_with("refused") && bench.arm->moves() == 0, "no limit is raised: {}", bench.last());
            bench.ask("go -8.11 315 12.05 by hand");
            Assertions::require(bench.gate->moving() && bench.arm->moves() == 1, "held, it goes: {}", bench.last());
            bench.ask("released");
            bench.stopped("released", "let go on its way");

            Bench early;
            early.ask("arm pen");
            early.ask("held");
            early.during.emplace("sending M895", [&early] { early.released = true; });
            early.ask("go -8.11 315 12.05 by hand");
            early.stopped("released", "let go while it is prepared");
            Assertions::assertEqual(std::size_t{0}, early.arm->moves());

            Bench both;
            both.ask("arm pen");
            both.ask("held");
            both.ask("go -8.11 315 12.05 seen 1 by hand");
            Assertions::require(both.gate->over() && both.arm->moves() == 0, "one or the other: {}", both.last());
        })
        .Then("an image that is too old, or not taken yet, moves nothing, and neither does one that gets too old while the arm answers", [] {
            for (const std::chrono::milliseconds ago : {251ms, 10000ms, -50ms}) {
                Bench bench;
                bench.ask("arm pen");
                bench.ask("held");
                bench.guide("-8.11 315 12.05", ago);
                Assertions::require(bench.last().starts_with("refused: the image") && bench.arm->moves() == 0 && !bench.gate->over(), "{}: {}", ago, bench.last());
            }
            Bench slow;
            slow.ask("arm pen");
            slow.ask("held");
            slow.during.emplace("sending M895", [&slow] { slow.arm->now += 100ms; });
            slow.guide("-8.11 315 12.05", 200ms);
            Assertions::require(slow.last().starts_with("refused: the image") && slow.arm->moves() == 0, "{}", slow.last());
            Bench nearly; // by less than what is written of it
            nearly.ask("arm pen");
            nearly.ask("held");
            nearly.arm->now += 900us;
            nearly.ask(std::format("go -8.11 315 12.05 seen {}", std::chrono::floor<std::chrono::milliseconds>(nearly.arm->now.time_since_epoch()).count() - 250));
            Assertions::require(nearly.last().starts_with("refused: the image") && nearly.arm->moves() == 0, "250.9 ms: {}", nearly.last());
            Bench late; // while it says what it is about to send
            late.ask("arm pen");
            late.ask("held");
            late.during.emplace("sending G1", [&late] { late.arm->now += 100ms; });
            late.guide("-8.11 315 12.05", 200ms);
            Assertions::require(late.last().starts_with("refused: the image") && late.arm->moves() == 0, "{}", late.last());
            for (const std::string_view line : {"go -8.11 315 12.05 seen", "go -8.11 315 12.05 seen ", "go -8.11 315 12.05 seen now", "go -8.11 315 12.05 seen 12.5", "go -8.11 315 12.05 seen -1", "go -8.11 315 12.05 seen 99999999999999999", "go -8.11 315 12.05 seen 1 seen 1"}) {
                Bench bench;
                bench.ask("arm pen");
                bench.ask("held");
                bench.ask(line);
                bench.stopped("not understood", line);
            }
        })
        .Then("the arm is stopped when the control is let go while it moves or is about to, and when it is not said to be held for 300 ms, moving or not", [] {
            const auto guided = [](Bench& bench) {
                bench.ask("arm pen");
                bench.ask("held");
            };
            Bench moving;
            guided(moving);
            moving.guide("-8.11 315 12.05", 0ms);
            moving.hold(300ms);
            Assertions::require(moving.gate->moving(), "it moves");
            moving.ask("released");
            moving.stopped("released", "let go on its way");

            Bench waits; // the line is there and was not taken: it is seen all the same
            guided(waits);
            waits.during.emplace("sending M895", [&waits] { waits.released = true; });
            waits.guide("-8.11 315 12.05", 0ms);
            waits.stopped("released", "let go just before the move");
            Assertions::assertEqual(std::size_t{0}, waits.arm->moves());

            Bench slow; // the arm does not answer: what is let go meanwhile does not wait for it
            guided(slow);
            slow.guide("-8.11 315 12.05", 0ms);
            slow.arm->mute = "M895";
            slow.during.emplace("sending M895", [&slow] { slow.released = true; });
            slow.hold(300ms);
            slow.stopped("released", "let go while the arm is waited for");

            Bench talks; // more lines than an answer may have, one behind the other
            guided(talks);
            talks.guide("-8.11 315 12.05", 0ms);
            talks.arm->mute = "M895";
            talks.during.emplace("sending M895", [&talks] {
                talks.released = true;
                for (int i = 0; i < 100; ++i) {
                    talks.arm->tell("wait");
                }
            });
            talks.hold(300ms);
            talks.stopped("released", "let go while the arm talks");

            Bench rest;
            guided(rest);
            rest.released = true;
            rest.wait(1s);
            Assertions::require(!rest.gate->over(), "let go at rest, in a line that is not taken yet, it is not stopped: {}", rest.last());

            for (const bool moves : {false, true}) {
                Bench bench;
                guided(bench);
                if (moves) {
                    bench.guide("-8.11 315 12.05", 0ms);
                }
                bench.wait(300ms);
                Assertions::require(!bench.gate->over(), "300 ms are not too long");
                bench.wait(50ms);
                bench.stopped("still held", moves ? "not said while it moves" : "not said at rest, though who asks is alive");
            }
            Bench again; // said again after too long: the gap was one all the same
            guided(again);
            again.arm->now += 400ms;
            again.ask("held");
            again.stopped("still held", "a gap that ended");

            Bench early;
            early.ask("held");
            Assertions::require(early.gate->over() && early.arm->sent.empty(), "held before it is armed, nothing was sent: {}", early.last());
        })
        .Then("it is guided for a minute in a run, all the times together", [] {
            Bench bench;
            bench.ask("arm pen");
            bench.ask("held");
            bench.hold(40s);
            bench.ask("released");
            bench.wait(30s);
            Assertions::require(!bench.gate->over(), "the time it is not held is not counted: {}", bench.last());
            bench.ask("held");
            bench.hold(20s);
            Assertions::require(!bench.gate->over(), "a minute: {}", bench.last());
            bench.hold(100ms);
            bench.stopped("60 s", "more than a minute");
        })
        .Execute();
}};

const speclab::Register stopsUnasked{"What moves an arm stops it when it is asked to, and unasked when anything is amiss", "mover,unit", [] {
    return speclab::Test("ARM-MOVE-003")
        .Then("asked to stop, told what it does not know, asked to arm twice, or no longer told anything for a second, it sends the stop and nothing after it", [] {
            for (const auto& [line, why] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
                     {"stop", "asked to"}, {"G1 X0 Y300 Z0", "not understood"}, {"go 0 300", "not understood"}, {"go 0 300 nan", "not understood"}, {"go 0 300 5 F900", "not understood"}, {"", "not understood"}, {"arm pen", "twice"}}) {
                Bench bench;
                bench.ask("arm pen");
                bench.ask("go -8.11 315 12.05");
                bench.wait(300ms);
                Assertions::require(bench.gate->moving(), "{}: it moves", line);
                bench.ask(line);
                bench.stopped(why, line);
                Assertions::require(bench.last().ends_with("M410 was sent and answered"), "and says so: {}", bench.last());
            }
            Bench silent;
            silent.ask("arm pen");
            silent.ask("go -8.11 315 12.05");
            silent.wait(1s, false);
            Assertions::assertTrue(!silent.gate->over(), "a second is not too long");
            silent.wait(50ms, false);
            silent.stopped("silent for too long", "silence");

            Bench late;
            late.ask("arm pen");
            late.arm->now += 3s;
            late.ask("go -8.11 315 12.05");
            late.stopped("silent for too long", "a move asked before a silence, and read after it");
            Assertions::assertEqual(std::size_t{0}, late.arm->moves());
        })
        .Then("asked to stop while the arm is slow to answer, it does not wait for that answer", [] {
            Bench bench;
            bench.ask("arm pen");
            bench.ask("go -8.11 315 12.05");
            bench.arm->mute = "M895";
            bench.during.emplace("sending M895", [&bench] { bench.halt = "it was asked to"; });
            const auto start = Mover::Clock::now();
            bench.wait(300ms);
            bench.stopped("asked to", "asked while the arm is waited for");
            Assertions::require(Mover::Clock::now() - start < 300ms, "and not half a second later");
        })
        .Then("so it does when an answer is missing, or when the arm says something unasked", [] {
            Bench mute;
            mute.ask("arm pen");
            mute.arm->mute = "G1";
            mute.ask("go -8.11 315 12.05");
            mute.stopped("did not end its answer", "no answer to a move");
            Assertions::require(mute.last().contains("IS NOT KNOWN"), "one ok after it may be that of the move, late: {}", mute.last());

            Bench error{[](Imitated& arm) { arm.toMove = "Error:Printer halted\nok"; }};
            error.ask("arm pen");
            error.ask("go -8.11 315 12.05");
            error.stopped("Printer halted", "an error, then ok");
            Assertions::require(error.last().ends_with("was sent and answered"), "two are the one owed and that of the stop: {}", error.last());

            Bench lost;
            lost.ask("arm pen");
            lost.ask("go -8.11 315 12.05");
            lost.arm->mute = "M895";
            lost.wait(1s);
            lost.stopped("did not end its answer", "no answer while it moves");

            Bench talks;
            talks.ask("arm pen");
            talks.ask("go -8.11 315 12.05");
            talks.arm->tell("wait\nError:Position Sensor");
            talks.wait(1s);
            talks.stopped("unasked", "an error");
        })
        .Then("what goes amiss while the arm says where it is, just before a move, or a silence that gets too long then, is seen before the move is sent", [] {
            for (const bool silent : {false, true}) {
                Bench bench;
                bench.ask("arm pen");
                bench.during.emplace("sending M895", [&bench, silent] {
                    if (silent) {
                        bench.arm->now += 1100ms;
                    } else {
                        bench.halt = "the program was told to end";
                    }
                });
                bench.ask("go -8.11 315 12.05");
                bench.stopped(silent ? "silent for too long" : "told to end", "between the question and the move");
                Assertions::assertEqual(std::size_t{0}, bench.arm->moves());
            }
        })
        .Then("an arm whose sensors say that it is out of the box, by however little, is stopped, at rest and on its way", [] {
            for (const bool moves : {false, true}) {
                Bench bench{[](Imitated& arm) { arm.at = arm.asked = arm.from = {0.0, 300.0, 0.0}; }};
                bench.ask("arm pen");
                Assertions::require(bench.gate->armed(), "it is armed at the edge: {}", bench.last());
                if (moves) {
                    bench.ask("go 0 304 0");
                    Assertions::require(bench.gate->moving(), "and goes along it");
                }
                bench.arm->push = {0.0, 0.0, -0.5};
                bench.wait(2s);
                bench.stopped("out of the box", moves ? "on its way" : "at rest");
            }
        })
        .Then("once a line it says is not taken, no move is sent, be it already asked; an arm that was armed is stopped", [] {
            for (const std::string_view line : {"sending G1", "sending M895", "armed"}) {
                Bench deaf;
                if (line == "armed") {
                    deaf.deafTo = line;
                }
                deaf.ask("arm pen");
                deaf.deafTo = line;
                deaf.ask("go -8.11 315 12.05");
                deaf.stopped("does not listen", line);
                Assertions::require(deaf.last().ends_with("was sent and answered"), "nothing else was owed: {}", deaf.last());
                Assertions::assertEqual(std::size_t{0}, deaf.arm->moves());
            }
        })
        .Then("a stop the arm does not answer is said to be so, with what is left to do", [] {
            Bench deaf;
            deaf.ask("arm pen");
            deaf.arm->mute = "M410";
            deaf.ask("stop");
            deaf.stopped("IS NOT KNOWN, cut the power", "a deaf arm");
        })
        .Then("the second that the firmware keeps its answer to a stop is waited for, and not much more", [] {
            for (const auto& [takes, said] : {std::pair{1000ms, "was sent and answered"}, std::pair{1500ms, "was sent and answered"}, std::pair{2500ms, "IS NOT KNOWN, cut the power"}}) {
                Bench bench{[takes](Imitated& arm) { arm.toStop = takes; }};
                bench.ask("arm pen");
                bench.ask("go -8.11 315 12.05");
                bench.wait(300ms);
                bench.ask("stop");
                bench.stopped(said, std::format("answered after {}", takes));
            }
        })
        .Execute();
}};

/// The other end of a serial port, which answers at once and goes nowhere, and keeps what it received.
class Terminal {
public:
    Terminal() {
        file_ = ::posix_openpt(O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
        Assertions::require(file_ >= 0 && ::grantpt(file_) == 0 && ::unlockpt(file_) == 0, "a pseudo-terminal must open");
        port_ = ::ptsname(file_);
        held_ = ::open(port_.c_str(), O_RDWR | O_NOCTTY | O_CLOEXEC);
        thread_ = std::jthread{[this](const std::stop_token& stop) { run(stop); }};
    }
    ~Terminal() {
        thread_.request_stop();
        thread_.join();
        ::close(held_);
        ::close(file_);
    }
    Terminal(const Terminal&) = delete;
    Terminal& operator=(const Terminal&) = delete;
    [[nodiscard]] const std::string& port() const noexcept { return port_; }
    [[nodiscard]] std::string received() const {
        const std::lock_guard lock{mutex_};
        return received_;
    }
    void say(std::string_view more) const { static_cast<void>(::write(file_, more.data(), more.size())); }
    [[nodiscard]] bool receives(std::string_view what, std::chrono::seconds within = 10s) const {
        for (const auto end = Mover::Clock::now() + within; Mover::Clock::now() < end; std::this_thread::sleep_for(5ms)) {
            if (received().contains(what)) {
                return true;
            }
        }
        return false;
    }

private:
    void run(const std::stop_token& stop) {
        const std::map<std::string, std::string, std::less<>> answers{
            {"M114", "X:0.00 Y:300.00 Z:10.00 E:0.00 Count A:1 B:2 C:-3\r\n Count A:1 B:2 C:-3\r\nDEXARM Theta A:0\r\nok\r\n"}, {"M2010", "Firmware V2.4.4\r\nok\r\n"}, {"M2011", "Hardware V3.2\r\nok\r\n"},
            {"M888", "The current module is PEN\r\nok\r\n"}, {"M895", "X:0.00 Y:300.00 Z:10.00\r\n\r\nok\r\n"}};
        std::string line;
        while (!stop.stop_requested()) {
            pollfd waited{.fd = file_, .events = POLLIN, .revents = 0};
            char byte = 0;
            if (::poll(&waited, 1, 10) <= 0 || ::read(file_, &byte, 1) != 1) {
                continue;
            }
            {
                const std::lock_guard lock{mutex_};
                received_ += byte;
            }
            if (byte != '\n') {
                line += byte;
                continue;
            }
            const auto known = answers.find(line);
            const std::string said = known == answers.end() ? "ok\r\n" : known->second;
            static_cast<void>(::write(file_, said.data(), said.size()));
            line.clear();
        }
    }

    int file_{-1};
    int held_{-1};
    std::string port_;
    mutable std::mutex mutex_;
    std::string received_;
    std::jthread thread_;
};

const speclab::Register throughAPort{"Through a serial port, the program that moves an arm stops it when it is told to end, or the one that asks is gone, silent or deaf", "mover,integration", [] {
    return speclab::Test("ARM-MOVE-004")
        .Then("lines written at once do not make the one that wrote them live longer: the arm is stopped a second after they came", [] {
            const Terminal arm;
            std::array<int, 2> asks{};
            std::array<int, 2> says{};
            Assertions::require(::pipe2(asks.data(), O_CLOEXEC) == 0 && ::pipe2(says.data(), O_CLOEXEC) == 0, "pipes must open");
            auto port = openPort(arm.port());
            Assertions::require(port.has_value(), "the port must open");
            {
                std::jthread program{[&] { serve(std::move(*port), asks[0], says[1]); }};
                std::string lines = "arm pen\n";
                for (int i = 0; i < 160; ++i) {
                    lines += "alive\n";
                }
                const auto start = Mover::Clock::now();
                static_cast<void>(::write(asks[1], lines.data(), lines.size()));
                const bool stopped = arm.receives("M410\n", 3s);
                const auto after = Mover::Clock::now() - start;
                ::close(std::exchange(asks[1], -1)); // it ends whatever is found
                Assertions::require(stopped, "it stops");
                Assertions::require(after > 900ms && after < 1800ms, "after {}", std::chrono::duration_cast<std::chrono::milliseconds>(after));
            }
            for (const int file : {asks[0], says[0], says[1]}) {
                ::close(file);
            }
        })
        .Then("an arm that never stops sending does not keep who listens to it beyond the time given", [] {
            {
                const std::string flood(1024, '\n'); // more than is read at once: the port is never found empty
                const Terminal arm;
                auto port = openPort(arm.port());
                Assertions::require(port.has_value(), "the port must open");
                const std::jthread sends{[&](const std::stop_token& stop) {
                    while (!stop.stop_requested()) {
                        arm.say(flood);
                    }
                }};
                std::this_thread::sleep_for(20ms);
                for (const auto patience : {0ms, 100ms}) {
                    const auto start = Mover::Clock::now();
                    const auto line = (*port)->line(patience);
                    Assertions::assertTrue(!line || !*line, "no line came");
                    Assertions::require(Mover::Clock::now() - start < patience + 200ms, "{} was given", patience);
                }
            }
        })
        .Then("a sign of life that comes while the arm is slow to answer counts from when it came at the latest, and not from when it was read", [] {
            /// Answers as it should, half a second late the first time its sensors are asked.
            class Slow final : public Port {
            public:
                Slow(std::shared_ptr<Imitated> arm, std::function<void()> stopped) : port_{std::move(arm)}, stopped_{std::move(stopped)} {}
                [[nodiscard]] std::expected<void, std::string> ask(Question question) override {
                    if (question == Question::Sensors && std::exchange(first_, false)) {
                        std::this_thread::sleep_for(450ms);
                    }
                    return port_.ask(question);
                }
                [[nodiscard]] std::expected<void, std::string> move(const Step& step) override { return port_.move(step); }
                [[nodiscard]] std::expected<void, std::string> stop() override {
                    stopped_();
                    return port_.stop();
                }
                [[nodiscard]] std::expected<std::optional<std::string>, std::string> line(std::chrono::milliseconds patience) override { return port_.line(patience); }

            private:
                ImitatedPort port_;
                std::function<void()> stopped_;
                bool first_{true};
            };
            std::array<int, 2> asks{};
            std::array<int, 2> says{};
            Assertions::require(::pipe2(asks.data(), O_CLOEXEC) == 0 && ::pipe2(says.data(), O_CLOEXEC) == 0, "pipes must open");
            Mover::Clock::time_point stopped{};
            const auto start = Mover::Clock::now();
            {
                const std::jthread program{[&] { serve(std::make_unique<Slow>(std::make_shared<Imitated>(), [&] { stopped = Mover::Clock::now(); }), asks[0], says[1]); }};
                static_cast<void>(::write(asks[1], "arm pen\n", 8));
                std::this_thread::sleep_for(100ms);
                static_cast<void>(::write(asks[1], "alive\n", 6));
            }
            const auto after = std::chrono::duration_cast<std::chrono::milliseconds>(stopped - start);
            Assertions::require(after > 900ms && after < 1300ms, "it stops a second after the last sign, at 100 ms, and not after {}", after);
            for (const int file : {asks[0], asks[1], says[0], says[1]}) {
                ::close(file);
            }
        })
        .Then("a line that never ends does not keep the one that writes it alive, however long it goes on", [] {
            const Terminal arm;
            std::array<int, 2> asks{};
            std::array<int, 2> says{};
            Assertions::require(::pipe2(asks.data(), O_CLOEXEC) == 0 && ::pipe2(says.data(), O_CLOEXEC) == 0, "pipes must open");
            auto port = openPort(arm.port());
            Assertions::require(port.has_value(), "the port must open");
            bool stopped = false;
            {
                const std::jthread program{[&] { serve(std::move(*port), asks[0], says[1]); }};
                static_cast<void>(::write(asks[1], "arm pen\n", 8));
                {
                    const std::jthread dribbles{[&](const std::stop_token& stop) {
                        while (!stop.stop_requested()) {
                            static_cast<void>(::write(asks[1], "a", 1));
                            std::this_thread::sleep_for(50ms);
                        }
                    }};
                    stopped = arm.receives("M410\n", 2s);
                }
                ::close(asks[1]);
            }
            Assertions::assertTrue(stopped, "it stops");
            for (const int file : {asks[0], says[0], says[1]}) {
                ::close(file);
            }
        })
        .Then("a move the port took a part of is ended as it was checked, and the stop is behind it: no part of a move is a line", [] {
            const int arm = ::posix_openpt(O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
            Assertions::require(arm >= 0 && ::grantpt(arm) == 0 && ::unlockpt(arm) == 0, "a pseudo-terminal must open");
            auto port = openPort(::ptsname(arm));
            Assertions::require(port.has_value(), "the port must open");
            const auto step = Step::between({0.0, 300.0, 10.0}, {0.0, 304.0, 10.0});
            Assertions::require(step.has_value(), "a move");
            // What is written goes on to the side that reads until that side is full, a little later on a busy machine, and leaves room behind it.
            // That side is filled first, so that a port found full stays so.
            constexpr int full = 4000; // of the 4096 bytes it keeps
            int waiting = 0;
            for (int i = 0; i < 250; ++i) {
                Assertions::require((*port)->move(*step).has_value(), "there is room for the first moves");
            }
            for (int i = 0; i < 5000 && waiting < full; ++i) {
                std::this_thread::sleep_for(1ms);
                Assertions::require(::ioctl(arm, FIONREAD, &waiting) == 0, "what waits to be read is known");
            }
            Assertions::require(waiting >= full, "the side that reads is full: {} bytes", waiting);
            std::string why;
            for (int i = 0; i < 100000 && why.empty(); ++i) { // nobody reads: the port fills
                const auto sent = (*port)->move(*step);
                why = sent ? "" : sent.error();
            }
            Assertions::require(why.contains("took a part"), "the last one is cut, and not: {}", why);
            std::string received;
            const auto read = [&] {
                std::array<char, 4096> bytes{};
                for (pollfd waited{.fd = arm, .events = POLLIN, .revents = 0}; ::poll(&waited, 1, 50) == 1;) {
                    const auto count = ::read(arm, bytes.data(), bytes.size());
                    if (count <= 0) {
                        break;
                    }
                    received.append(bytes.data(), static_cast<std::size_t>(count));
                }
            };
            // The arm takes nothing for a while longer than the port is waited for: that is said, and in time.
            const auto start = Mover::Clock::now();
            const auto kept = (*port)->stop();
            const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(Mover::Clock::now() - start);
            Assertions::require(!kept && kept.error().contains("takes nothing more") && Mover::Clock::now() - start < Limits::answer + 200ms, "a stop that could not be sent is said to be so: {} after {} ms, first '{}'", kept ? "SENT" : kept.error(), took.count(), why);
            // It takes what comes again: the stop waits for it.
            {
                const std::jthread later{[&] {
                    std::this_thread::sleep_for(150ms);
                    read();
                }};
                Assertions::assertTrue((*port)->stop().has_value(), "the stop is sent once the port takes it");
            }
            read();
            Assertions::require(received.ends_with("\n" + step->words() + "\nM410\n"), "the move is whole, then the stop: {}", received.substr(received.size() - 60));
            ::close(arm);
        })
        .Then("a stop written right behind a move keeps that move from being sent", [] {
            const Terminal arm;
            std::array<int, 2> asks{};
            std::array<int, 2> says{};
            Assertions::require(::pipe2(asks.data(), O_CLOEXEC) == 0 && ::pipe2(says.data(), O_CLOEXEC) == 0, "pipes must open");
            auto port = openPort(arm.port());
            Assertions::require(port.has_value(), "the port must open");
            {
                std::jthread program{[&] { serve(std::move(*port), asks[0], says[1]); }};
                const auto ask = [&](std::string_view lines) { static_cast<void>(::write(asks[1], lines.data(), lines.size())); };
                ask("arm pen\n");
                Assertions::require(arm.receives("M895\n"), "it is armed");
                std::this_thread::sleep_for(100ms);
                ask("go 0 304 10\nstop\n");
                Assertions::require(arm.receives("M410\n"), "it stops");
            }
            Assertions::assertTrue(!arm.received().contains("G1"), "and never went");
            for (const int file : {asks[0], asks[1], says[0], says[1]}) {
                ::close(file);
            }
        })
        .Then("a control that is no longer said to be held stops it 300 ms after that came, though who asks is alive; one that is let go right behind a move keeps that move from being sent", [] {
            for (const bool released : {false, true}) {
                const Terminal arm;
                std::array<int, 2> asks{};
                std::array<int, 2> says{};
                Assertions::require(::pipe2(asks.data(), O_CLOEXEC) == 0 && ::pipe2(says.data(), O_CLOEXEC) == 0, "pipes must open");
                auto port = openPort(arm.port());
                Assertions::require(port.has_value(), "the port must open");
                {
                    std::jthread program{[&] { serve(std::move(*port), asks[0], says[1]); }};
                    const auto ask = [&](std::string_view lines) { static_cast<void>(::write(asks[1], lines.data(), lines.size())); };
                    ask("arm pen\n");
                    Assertions::require(arm.receives("M895\n"), "it is armed");
                    for (int i = 0; i < 6; ++i) { // for longer than 300 ms, each line in two parts
                        std::this_thread::sleep_for(50ms);
                        ask("alive\nhe");
                        std::this_thread::sleep_for(50ms);
                        ask("ld\n");
                    }
                    Assertions::require(!arm.received().contains("M410"), "held, it is not stopped");
                    const auto last = Mover::Clock::now();
                    if (released) {
                        ask(std::format("go 0 304 10 seen {}\nreleased\n", std::chrono::duration_cast<std::chrono::milliseconds>(last.time_since_epoch()).count()));
                    }
                    while (!arm.received().contains("M410\n") && Mover::Clock::now() - last < 3s) {
                        ask("alive\n");
                        std::this_thread::sleep_for(10ms);
                    }
                    const auto after = std::chrono::duration_cast<std::chrono::milliseconds>(Mover::Clock::now() - last);
                    Assertions::require(arm.received().contains("M410\n") && after < 1s && (released || after > 200ms), "{}: it stops after {}", released ? "let go" : "no longer said", after);
                }
                Assertions::assertTrue(!arm.received().contains("G1"), "and never went");
                for (const int file : {asks[0], asks[1], says[0], says[1]}) {
                    ::close(file);
                }
            }
        })
        .Then("what is said of the control while the arm is slow to answer counts from the last look before it, and not from when it was read", [] {
            /// A quarter of a second late the second time its sensors are asked, which is at rest, once it is armed.
            class Slow final : public Port {
            public:
                Slow(std::shared_ptr<Imitated> arm, std::atomic<Mover::Clock::time_point>& slow, std::atomic<Mover::Clock::time_point>& stopped) : port_{std::move(arm)}, slow_{slow}, stopped_{stopped} {}
                [[nodiscard]] std::expected<void, std::string> ask(Question question) override {
                    if (question == Question::Sensors && ++asked_ == 2) {
                        slow_ = Mover::Clock::now();
                        std::this_thread::sleep_for(250ms);
                    }
                    return port_.ask(question);
                }
                [[nodiscard]] std::expected<void, std::string> move(const Step& step) override { return port_.move(step); }
                [[nodiscard]] std::expected<void, std::string> stop() override {
                    stopped_ = Mover::Clock::now();
                    return port_.stop();
                }
                [[nodiscard]] std::expected<std::optional<std::string>, std::string> line(std::chrono::milliseconds patience) override { return port_.line(patience); }

            private:
                ImitatedPort port_;
                std::atomic<Mover::Clock::time_point>& slow_;
                std::atomic<Mover::Clock::time_point>& stopped_;
                int asked_{0};
            };
            std::array<int, 2> asks{};
            std::array<int, 2> says{};
            Assertions::require(::pipe2(asks.data(), O_CLOEXEC) == 0 && ::pipe2(says.data(), O_CLOEXEC) == 0, "pipes must open");
            std::atomic<Mover::Clock::time_point> slow{};
            std::atomic<Mover::Clock::time_point> stopped{};
            {
                const std::jthread program{[&] { serve(std::make_unique<Slow>(std::make_shared<Imitated>(), slow, stopped), asks[0], says[1]); }};
                const auto never = Mover::Clock::time_point{};
                static_cast<void>(::write(asks[1], "arm pen\n", 8));
                const auto start = Mover::Clock::now();
                for (; slow.load() == never && Mover::Clock::now() - start < 3s; std::this_thread::sleep_for(20ms)) {
                    static_cast<void>(::write(asks[1], "held\n", 5));
                }
                static_cast<void>(::write(asks[1], "held\n", 5)); // the last, while it answers
                for (; stopped.load() == never && Mover::Clock::now() - start < 4s; std::this_thread::sleep_for(20ms)) {
                    static_cast<void>(::write(asks[1], "alive\n", 6));
                }
                const auto after = std::chrono::duration_cast<std::chrono::milliseconds>(stopped.load() - slow.load());
                Assertions::require(stopped.load() != never && after < 450ms, "it stops 300 ms after that look, and not 300 ms after the answer: {}", after);
                ::close(asks[1]);
            }
            std::array<char, 16384> bytes{};
            const auto count = ::read(says[0], bytes.data(), bytes.size());
            Assertions::require(count > 0 && std::string_view{bytes.data(), static_cast<std::size_t>(count)}.contains("still held"), "and says why");
            for (const int file : {asks[0], says[0], says[1]}) {
                ::close(file);
            }
        })
        .Then("the lines that reach the port are the questions, one move and the stop, which is the last; and the port is then free", [] {
            for (const std::string_view how : {"gone", "silent", "deaf", "endless", "ended"}) {
                const Terminal arm;
                std::array<int, 2> asks{};
                std::array<int, 2> says{};
                Assertions::require(::pipe2(asks.data(), O_CLOEXEC) == 0 && ::pipe2(says.data(), O_CLOEXEC) == 0, "pipes must open");
                auto port = openPort(arm.port());
                Assertions::require(port.has_value(), "the port must open: {}", port ? "" : port.error());
                Assertions::assertTrue(!openPort(arm.port()).has_value(), "and is refused to another");
                std::jthread program{[&] { serve(std::move(*port), asks[0], says[1]); }};
                const auto ask = [&](std::string_view lines) { static_cast<void>(::write(asks[1], lines.data(), lines.size())); };
                ask("arm pen\ngo 0 304 10\n");
                Assertions::require(arm.receives("G1 X0.00 Y304.00 Z10.00 F300\n"), "{}: the move is sent, and not '{}'", how, arm.received());
                const auto start = Mover::Clock::now();
                if (how == "gone") {
                    ::close(asks[1]);
                } else if (how == "deaf") {
                    ::close(says[0]);
                } else if (how == "ended") {
                    static_cast<void>(::kill(::getpid(), SIGTERM));
                } else if (how == "endless") {
                    ask(std::string(2000, 'x'));
                }
                // In these two it still says that it is there: its silence is not what stops the arm.
                std::jthread alive{[&](const std::stop_token& stop) {
                    while ((how == "deaf" || how == "ended") && !stop.stop_requested()) {
                        ask("alive\n");
                        std::this_thread::sleep_for(50ms);
                    }
                }};
                Assertions::require(arm.receives("M410\n"), "{}: the stop is sent", how);
                Assertions::require(Mover::Clock::now() - start < 3s, "{}: in time", how);
                alive.request_stop();
                alive.join();
                program.join();
                std::this_thread::sleep_for(30ms);
                const std::string received = arm.received();
                Assertions::require(received.ends_with("M410\n"), "{}: nothing after it", how);
                if (how != "deaf") { // what was said is the record of the run
                    std::array<char, 16384> bytes{};
                    const auto count = ::read(says[0], bytes.data(), bytes.size());
                    Assertions::require(count > 0, "{}: a record is given", how);
                    std::string_view record{bytes.data(), static_cast<std::size_t>(count)};
                    std::string before;
                    std::string all;
                    for (std::size_t end = record.find('\n'); end != std::string_view::npos; end = record.find('\n')) {
                        const std::string_view line = record.substr(0, end);
                        record.remove_prefix(end + 1);
                        // Such as 2026-12-27T10:00:00.123Z, whose order is that of its letters.
                        Assertions::require(line.size() > 25 && line[10] == 'T' && line[19] == '.' && line.substr(23, 2) == "Z ", "{}: '{}' has no time", how, line);
                        Assertions::require(before <= line.substr(0, 24), "{}: '{}' is before the last", how, line);
                        before = line.substr(0, 24);
                        all += std::string{line.substr(25)} + "\n";
                    }
                    for (const std::string_view held : {"sending M895\n", "received X:0.00 Y:300.00 Z:10.00\n", "sending G1 X0.00 Y304.00 Z10.00 F300\nreceived ok\n", "\nstopped: "}) {
                        Assertions::require(all.contains(held), "{}: '{}' is in it: {}", how, held, all);
                    }
                }
                const std::set<std::string_view> known{"M114", "M2010", "M2011", "M888", "M895", "G1 X0.00 Y304.00 Z10.00 F300", "M410", ""};
                for (const auto line : received | std::views::split('\n')) {
                    Assertions::require(known.contains(std::string_view{line}), "{}: '{}' is not in the list", how, std::string_view{line});
                }
                Assertions::assertTrue(openPort(arm.port()).has_value(), "the port is free again");
                ::close(asks[0]);
                ::close(says[1]);
                if (how != "gone") {
                    ::close(asks[1]);
                }
                if (how != "deaf") {
                    ::close(says[0]);
                }
            }
        })
        .Execute();
}};

} // namespace
