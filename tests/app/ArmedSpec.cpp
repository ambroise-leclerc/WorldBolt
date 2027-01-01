// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for worldbolt.app.armed, what the window does with the program that moves a real arm (ADR-026). That
//       program is imitated, then is the real gate on an imitated arm, in a process of its own. No port is opened.

#include <sys/wait.h>

import std;
import speclab;
import worldbolt.core;
import worldbolt.arm;
import worldbolt.app.arm;
import worldbolt.app.armed;
import worldbolt.app.realarm;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using namespace std::chrono_literals;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

/// What an imitated program was told, and what it will say.
struct Script {
    std::mutex mutex;
    std::vector<std::string> told;
    std::deque<std::string> says;
    bool takes{true}; ///< The lines it is given.
    bool ended{false};
    bool left{false};

    void say(std::string_view line, bool dated = true) {
        const std::lock_guard lock{mutex};
        says.push_back((dated ? "2026-12-27T10:00:00.123Z " : "") + std::string{line});
    }
    void end() {
        const std::lock_guard lock{mutex};
        ended = true;
    }
    [[nodiscard]] std::vector<std::string> heard() {
        const std::lock_guard lock{mutex};
        return told;
    }
};

class Scripted final : public ArmProgram {
public:
    explicit Scripted(std::shared_ptr<Script> script) : script_{std::move(script)} {}
    [[nodiscard]] bool tell(std::string_view line) override {
        const std::lock_guard lock{script_->mutex};
        script_->told.emplace_back(line);
        return script_->takes;
    }
    void leave() override {
        const std::lock_guard lock{script_->mutex};
        script_->left = true;
    }
    [[nodiscard]] Said said(std::chrono::milliseconds) override {
        {
            const std::lock_guard lock{script_->mutex};
            if (!script_->says.empty()) {
                Said next{.line = script_->says.front()};
                script_->says.pop_front();
                return next;
            }
            if (script_->ended) {
                return {.ended = true};
            }
        }
        std::this_thread::sleep_for(1ms);
        return {};
    }

private:
    std::shared_ptr<Script> script_;
};

constexpr ArmDeclared everything = ArmDeclared::with(ArmTool::PenHolder);

template <typename Until>
bool comes(Until until, std::chrono::milliseconds within = 5000ms) {
    const auto end = std::chrono::steady_clock::now() + within;
    while (!until()) {
        if (std::chrono::steady_clock::now() > end) {
            return false;
        }
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

std::string textOf(const std::filesystem::path& file) {
    std::ifstream in{file};
    return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
}

/// An arm of the window whose program is imitated.
struct Bench {
    TempFile record{"arm-run"};
    std::shared_ptr<Script> script = std::make_shared<Script>();
    int started{0};
    ArmedArm arm{record.path(), [this]() -> Result<std::unique_ptr<ArmProgram>> {
                     ++started;
                     return std::make_unique<Scripted>(script);
                 }};

    void armed(bool settled = true) {
        Assertions::require(arm.declare(everything).has_value() && arm.arm().has_value(), "it is asked to arm");
        script->say("sending M114");
        script->say("received X:0.00 Y:300.00 Z:10.00 E:0.00 Count A:0 B:0 C:0");
        script->say("sending M895");
        script->say("received X:0.00 Y:300.00 Z:10.00");
        script->say("armed X0.00 Y300.00 Z10.00");
        Assertions::require(comes([&] { return arm.shown().is == ArmedIs::Armed && !(settled && arm.shown().fresh); }), "it is armed");
    }
    void over() {
        Assertions::require(comes([&] { return !arm.shown().live(); }), "the run is over");
    }
};

const speclab::Register armedByAPerson{"An arm is armed in the window by what a person says, for one run, and everything is kept", "app,unit", [] {
    return speclab::Test("APP-ARM-004")
        .Then("it is armed only when what is on it was chosen, and where the card is; that holds for the next run, until its power was cut; nothing starts without a record", [] {
            Bench bench;
            for (const ArmDeclared& part : {ArmDeclared{}, ArmDeclared{.tool = ArmTool::Nothing, .nearer = std::nullopt}}) {
                Assertions::require(bench.arm.declare(part).has_value() && !bench.arm.arm(), "a part of it is not enough");
            }
            Assertions::require(bench.started == 0 && bench.arm.shown().runs == 0, "and starts nothing");
            bench.armed();
            Assertions::assertTrue(!bench.arm.declare(everything) && !bench.arm.arm() && bench.started == 1, "once armed, it is neither armed again nor told otherwise");
            bench.arm.stop("a test");
            bench.script->say("stopped: it was asked to; M410 was sent and answered");
            bench.script->end();
            bench.over();
            Assertions::assertTrue(bench.arm.shown().declared.tool == ArmTool::PenHolder && bench.started == 1, "after a stop, what is on it is still known, and nothing starts by itself");
            const std::string kept = textOf(bench.record.path());
            for (const std::string_view part : {"armed by a person, who chose what is on the arm: a pen holder", "window: asks 'arm pen'", "2026-12-27T10:00:00.123Z sending M895", "2026-12-27T10:00:00.123Z received X:0.00", "window: stops it: a test", "stopped: it was asked to; M410", "window: the run is over"}) {
                Assertions::require(kept.contains(part), "its record holds '{}': {}", part, kept);
            }

            int started = 0;
            ArmedArm without{"/nowhere/at/all.txt", [&]() -> Result<std::unique_ptr<ArmProgram>> { ++started; return fail(ErrorCode::Io, "not reached"); }};
            Assertions::assertTrue(without.declare(everything).has_value() && !without.arm() && started == 0 && !without.shown().live(), "without a record nothing is started");
        })
        .Then("a card that is nearer to the axis than the point the arm speaks of goes less far when the base turns, and as far along the arm and up", [] {
            const ArmMade aside{.from = {0.0, 300.0, 10.0}, .end = {4.0, 300.0, 10.0}, .nearer = 40.0};
            Assertions::assertTrue(std::abs(aside.far() - 4.0) < 1e-9 && std::abs(aside.cardFar() - 4.0 * 260.0 / 300.0) < 0.01, std::format("aside: {:.3f} mm", aside.cardFar()));
            for (const ArmPlace& end : {ArmPlace{0.0, 304.0, 10.0}, ArmPlace{0.0, 300.0, 14.0}}) {
                const ArmMade along{.from = {0.0, 300.0, 10.0}, .end = end, .nearer = 40.0};
                Assertions::assertTrue(std::abs(along.cardFar() - 4.0) < 1e-9, "away or up");
            }
            const ArmMade same{.from = {3.0, 300.0, 10.0}, .end = {-1.0, 298.0, 12.0}};
            Assertions::assertTrue(std::abs(same.cardFar() - same.far()) < 1e-9, "a card at that point goes as it does");
        })
        .Then("one move at a time is asked, of those offered from where the arm is, and none before it is armed or after the stop", [] {
            Bench bench;
            Assertions::assertTrue(!bench.arm.go("up") && bench.started == 0, "none before it is armed");
            bench.armed(false);
            Assertions::require(!bench.arm.go("up") && bench.script->heard().size() == 1, "nor in the second after: a pointer that presses twice moves nothing");
            Assertions::require(comes([&] { return !bench.arm.shown().fresh; }), "which goes by");
            Assertions::assertTrue(!bench.arm.go("sideways"), "none that is not offered");
            Assertions::require(bench.arm.go("up").has_value() && bench.script->heard().back() == "go 0.00 300.00 14.00" && bench.arm.shown().is == ArmedIs::Moving, "a move of 4 mm is asked");
            const auto told = bench.script->heard().size();
            Assertions::assertTrue(!bench.arm.go("up") && !bench.arm.go("down") && bench.script->heard().size() == told, "no other is, until it is over");
            bench.script->say("sending G1 X0.00 Y300.00 Z14.00 F300");
            bench.script->say("sending M895");
            bench.script->say("received X:0.00 Y:300.00 Z:12.00");
            Assertions::require(comes([&] { return bench.arm.shown().place->z == 12.0; }) && bench.arm.shown().is == ArmedIs::Moving, "it is seen to move, and is not there yet");
            bench.script->say("sending M895");
            bench.script->say("received X:0.00 Y:300.00 Z:14.00");
            bench.script->say("arrived X0.00 Y300.00 Z14.00, near its end after 18400 ms");
            Assertions::require(comes([&] { return bench.arm.shown().is == ArmedIs::Armed; }) && bench.arm.shown().last.contains("18400 ms") && !bench.arm.shown().toward, "it arrived, and says after how long");
            Assertions::require(bench.arm.go("up").has_value(), "the next is asked");
            bench.script->say("refused: the place asked for is out of the box");
            Assertions::require(comes([&] { return bench.arm.shown().is == ArmedIs::Armed; }) && bench.arm.shown().last.contains("refused"), "a refusal is said, and it stays armed");
            bench.arm.stop("a test");
            const auto last = bench.script->heard();
            bench.arm.stop("again");
            bench.arm.turned();
            bench.arm.seen();
            Assertions::assertTrue(last.back() == "stop" && !bench.arm.go("up") && bench.script->heard() == last, "nothing is said to it after the stop");
            bench.script->end();
        })
        .Then("each move leaves from the place the arm plans from, so that what its sensors are from it does not add up from one move to the next", [] {
            Bench bench;
            Assertions::require(bench.arm.declare(everything).has_value() && bench.arm.arm().has_value(), "it is asked to arm");
            bench.script->say("sending M895"); // before it says what it plans from
            bench.script->say("received X:0.00 Y:299.79 Z:2.23");
            bench.script->say("armed X0.00 Y299.79 Z2.23, 0.92 mm from the place it plans from");
            Assertions::require(comes([&] { return bench.arm.shown().is == ArmedIs::Armed && !bench.arm.shown().fresh; }) && !bench.arm.go("up"), "nothing is asked of an arm that did not say what it plans from");
            const auto says = [&](double x, double y, double z) { // as on the bench on 2027-01-01: its sensors stay 0.92 mm aside
                bench.script->say("sending M114");
                bench.script->say("received wait");
                bench.script->say(std::format("received X:{:.2f} Y:{:.2f} Z:{:.2f} E:0.00 Count A:85 B:25489 C:-29264", x, y, z));
                bench.script->say("received  Count A:85 B:25489 C:-29264");
                bench.script->say("received Real position X:9.00 Y:309.00 Z:9.00 E:0.00"); // not the place it plans from
                bench.script->say("sending M895");
                bench.script->say(std::format("received X:{:.2f} Y:{:.2f} Z:{:.2f}", x - 0.92, y, z));
            };
            says(0.92, 299.79, 2.23);
            Assertions::require(comes([&] { return bench.arm.shown().plans && bench.arm.shown().place && bench.arm.shown().place->x == 0.0; }), "it says it");
            double x = 0.92;
            double z = 2.23;
            for (const std::string way : {"up", "up", "up", "plus", "plus", "minus", "down"}) {
                x += way == "plus" ? 4.0 : way == "minus" ? -4.0 : 0.0;
                z += way == "up" ? 4.0 : way == "down" ? -4.0 : 0.0;
                Assertions::require(bench.arm.go(way).has_value() && bench.script->heard().back() == std::format("go {:.2f} 299.79 {:.2f}", x, z), "{}: {}", way, bench.script->heard().back());
                Assertions::require(std::abs(bench.arm.shown().toward->x - (x - 0.92)) < 1e-6, "what is shown is where its sensors will be");
                says(x, 299.79, z);
                bench.script->say(std::format("arrived X{:.2f} Y299.79 Z{:.2f}, near its end after 800 ms", x - 0.92, z));
                Assertions::require(comes([&] { return bench.arm.shown().is == ArmedIs::Armed && std::abs(bench.arm.shown().plans->z - z) < 1e-6; }), "it arrives");
                Assertions::require(std::abs(bench.arm.made().back().far() - 4.0) < 1e-6 && std::abs(bench.arm.made().back().wanted() - 4.0) < 1e-6, "and made what was asked, and nothing aside");
            }
            bench.script->end();
        })
        .Then("the moves offered are of 4 mm along one axis, and end 1 mm within the box at least", [] {
            std::mt19937 random{27};
            std::uniform_real_distribution<double> aside{-30.0, 30.0};
            std::uniform_real_distribution<double> high{0.0, 30.0};
            for (int trial = 0; trial < 2000; ++trial) {
                const ArmPlace at{aside(random), 300.0 + aside(random), high(random)};
                for (const ArmWay& way : waysFrom(at)) {
                    const bool within = std::abs(way.to.x) <= 29.0 && std::abs(way.to.y - 300.0) <= 29.0 && way.to.z >= 1.0 && way.to.z <= 29.0;
                    const double far = std::abs(way.to.x - at.x) + std::abs(way.to.y - at.y) + std::abs(way.to.z - at.z);
                    Assertions::require(way.offered == within && std::abs(far - 4.0) < 1e-9, "'{}' from X{} Y{} Z{}", way.words, at.x, at.y, at.z);
                }
            }
        })
        .Then("the program hears that the window is alive only when its page asked and its loop turned, and not from this one by itself", [] {
            Bench bench;
            bench.armed();
            const auto alive = [&] { return std::ranges::count(bench.script->heard(), "alive"); };
            std::this_thread::sleep_for(100ms);
            Assertions::require(alive() == 0, "nothing is said by itself");
            bench.arm.turned();
            bench.arm.seen();
            Assertions::require(alive() == 1, "the page asked, and the loop had turned");
            std::this_thread::sleep_for(ArmedArm::turning + 100ms);
            bench.arm.seen();
            Assertions::require(alive() == 1, "a page that asks in a window that takes no key any more says nothing");
            bench.arm.turned();
            Assertions::require(alive() == 1, "nor does a loop that turns without its page");
            bench.script->say("stopped: the program that asks was silent for too long; M410 was sent and answered");
            bench.script->end();
            bench.over();
            Assertions::require(!bench.arm.shown().cutPower && bench.arm.shown().stopped.contains("silent"), "why it stopped is said: {}", bench.arm.shown().stopped);
        })
        .Then("the person is told to cut the power whenever that the arm stopped is not known", [] {
            const auto ends = [](std::string_view what, bool cut, const std::function<void(Bench&)>& how) {
                Bench bench;
                bench.armed();
                how(bench);
                bench.over();
                Assertions::require(bench.arm.shown().cutPower == cut && !bench.arm.shown().stopped.empty(), "{}: {}", what, bench.arm.shown().stopped);
                Assertions::require(textOf(bench.record.path()).contains("THAT THE ARM STOPPED IS NOT KNOWN") == cut, "{}: its record says so too", what);
                Assertions::require(bench.arm.declare(everything).has_value(), "it can be said to be ready");
                if (cut) {
                    Assertions::require(!bench.arm.arm() && bench.started == 1, "{}: it is not armed again before its power is cut", what);
                    bench.arm.powerCut();
                    Assertions::require(!bench.arm.shown().cutPower && textOf(bench.record.path()).ends_with("window: a person said that they cut its power\n"), "{}: which a person says, and is kept", what);
                    Assertions::require(!bench.arm.arm() && bench.arm.declare(everything).has_value(), "{}: and what is on it is chosen again", what);
                }
                Assertions::require(bench.arm.arm().has_value() && bench.started == 2, "{}: then it can be", what);
                bench.script->end();
            };
            ends("the stop was answered", false, [](Bench& bench) { bench.script->say("stopped: it was asked to; M410 was sent and answered"); bench.script->end(); });
            ends("the stop was not answered", true, [](Bench& bench) { bench.script->say("stopped: it was asked to; M410 WAS SENT, and that it was answered IS NOT KNOWN, cut the power"); bench.script->end(); });
            ends("the program ended without a word", true, [](Bench& bench) { bench.script->end(); });
            {
                Bench bench;
                Assertions::require(bench.arm.declare(everything).has_value() && bench.arm.arm().has_value(), "it is asked to arm");
                bench.script->say("sending M114");
                bench.script->end();
                bench.over();
                Assertions::require(bench.arm.shown().cutPower && !bench.arm.arm(), "a program that ends while it arms may have armed it: {}", bench.arm.shown().stopped);
            }
            ends("the program does not say that it stopped it", true, [](Bench& bench) {
                bench.arm.stop("a test");
                Assertions::require(comes([&] { bench.script->say("sending M895"); return !bench.arm.shown().live(); }), "it is not waited for without end");
            });
            ends("the program says nothing any more", true, [](Bench&) {});
            ends("the program takes no line any more", true, [](Bench& bench) {
                {
                    const std::lock_guard lock{bench.script->mutex};
                    bench.script->takes = false;
                }
                Assertions::require(bench.arm.go("up").has_value() && comes([&] { const std::lock_guard lock{bench.script->mutex}; return bench.script->left; }), "the way to it is let go of, which stops it");
                bench.script->end();
            });
        })
        .Execute();
}};

/// An arm that is only read, whose sensors are where a scenario puts them.
struct Standing {
    std::atomic<double> height{10.0};
    std::atomic<bool> mute{false};
    std::atomic<int> opened{0};
};

class StandingLink final : public ArmLink {
public:
    explicit StandingLink(Standing& arm) : arm_{arm} {}
    [[nodiscard]] Result<void> ask(ArmQuestion question) override {
        switch (question) {
        case ArmQuestion::Position: lines_ = {"X:0.00 Y:300.00 Z:10.00 E:0.00", "DEXARM Theta A:1 B:2 C:3", "ok"}; break;
        case ArmQuestion::Firmware: lines_ = {"Firmware V2.4.4", "ok"}; break;
        case ArmQuestion::Hardware: lines_ = {"Hardware V3.2", "ok"}; break;
        case ArmQuestion::Module: lines_ = {"The current module is PEN", "ok"}; break;
        case ArmQuestion::Sensors: lines_ = arm_.mute ? std::deque<std::string>{} : std::deque<std::string>{std::format("X:0.00 Y:300.00 Z:{:.2f}", arm_.height.load()), "ok"}; break;
        }
        return {};
    }
    [[nodiscard]] Result<std::optional<std::string>> line(std::chrono::milliseconds) override {
        if (lines_.empty()) {
            return std::nullopt;
        }
        std::string next = lines_.front();
        lines_.pop_front();
        return next;
    }
    [[nodiscard]] bool midLine() const noexcept override { return false; }

private:
    Standing& arm_;
    std::deque<std::string> lines_;
};

const speclab::Register lookedAtAfterAStop{"An arm that was stopped is asked where it is by itself, once, and one that went on is said to", "app,unit", [] {
    static constexpr auto wait = 300ms;
    struct Looked {
        Bench bench;
        Standing standing;
        RealArm real{"/dev/imitated", std::nullopt, [this]() -> Result<ArmReader> {
                         ++standing.opened;
                         return ArmReader{std::make_shared<StandingLink>(standing), std::chrono::milliseconds{0}};
                     }, &bench.arm, wait};

        void stopped(std::string_view said = "stopped: it was asked to; M410 was sent and answered", bool moving = false) {
            bench.armed(false);
            real.lookAfterStop();
            Assertions::require(standing.opened == 0, "an arm that is armed is not asked by another");
            if (moving) {
                Assertions::require(comes([&] { return !bench.arm.shown().fresh; }) && bench.arm.go("up").has_value(), "a move is asked");
            }
            bench.arm.stop("a test");
            bench.script->say(std::string{said});
            bench.script->end();
            bench.over();
        }
        /// The page asks, until the reading is over.
        [[nodiscard]] bool looks() {
            return comes([&] {
                real.lookAfterStop();
                return !real.shown().after.empty();
            });
        }
    };
    return speclab::Test("APP-ARM-007")
        .Then("it is asked once, not before its time, and how far it is from where it was just before the stop is said and kept", [] {
            Looked arm;
            arm.stopped();
            const RealArmShown before = arm.real.shown();
            Assertions::require(before.looksIn.has_value() && !before.last && armBench(before, false, false).told.contains("by itself, in"), "that it will be is said: {}", armBench(before, false, false).told);
            arm.real.lookAfterStop();
            Assertions::require(arm.standing.opened == 0, "not before its time");
            std::this_thread::sleep_for(wait + 100ms);
            Assertions::require(arm.standing.opened == 0, "nor unless the page asks");
            arm.standing.height = 10.28;
            Assertions::require(arm.looks(), "then it is");
            const RealArmShown after = arm.real.shown();
            Assertions::require(after.after.contains("0.28 mm from where they were just before it") && !after.armed->cutPower && !after.looksIn && after.last, "{}", after.after);
            Assertions::assertTrue(armBench(after, false, false).told.contains("0.28 mm") && textOf(arm.bench.record.path()).contains("its sensors were 0.28 mm"), "on its screen and in its record");
            for (int again = 0; again < 5; ++again) {
                arm.real.lookAfterStop();
                std::this_thread::sleep_for(20ms);
            }
            Assertions::assertTrue(arm.standing.opened == 1, "and once only");
        })
        .Then("one that is found elsewhere went on: its power is to be cut before it is armed again", [] {
            Looked arm;
            arm.stopped();
            arm.standing.height = 8.33;
            Assertions::require(arm.looks() && arm.real.shown().armed->cutPower && arm.real.shown().armed->stopped.contains("WENT ON"), "it is said: {}", arm.real.shown().armed->stopped);
            Assertions::require(arm.bench.arm.declare(everything).has_value() && !arm.real.arm() && textOf(arm.bench.record.path()).contains("THE ARM WENT ON AFTER THE STOP"), "it is not armed, and that is kept");
            arm.bench.arm.powerCut();
            Assertions::assertTrue(arm.bench.arm.declare(everything).has_value() && arm.real.arm().has_value() && arm.real.shown().after.empty(), "until a person cut it; a new run says nothing of the one before");
            arm.bench.script->end();
        })
        .Then("one that was stopped while it moved went on a little between its last reading and the stop: 1.5 mm more are allowed it, and no more", [] {
            for (const auto& [height, wentOn] : {std::pair{12.3, false}, std::pair{12.7, true}}) {
                Looked arm;
                arm.stopped("stopped: it was asked to; M410 was sent and answered", true);
                arm.standing.height = height;
                Assertions::require(arm.looks() && arm.real.shown().armed->cutPower == wentOn, "Z{}: {}", height, arm.real.shown().after);
            }
        })
        .Then("one that does not say where it is is not said to stand still, and one whose power is to be cut is asked nothing", [] {
            Looked arm;
            arm.stopped();
            arm.standing.mute = true;
            Assertions::require(arm.looks() && arm.real.shown().after.contains("that it stands still is not known") && armBench(arm.real.shown(), false, false).step == 0, "{}", arm.real.shown().after);

            Looked cut;
            cut.stopped("stopped: it was asked to; M410 WAS SENT, and that it was answered IS NOT KNOWN, cut the power");
            std::this_thread::sleep_for(wait + 100ms);
            cut.real.lookAfterStop();
            cut.bench.arm.powerCut();
            cut.real.lookAfterStop();
            Assertions::assertTrue(cut.standing.opened == 0 && !cut.real.shown().looksIn && !cut.real.shown().reading, "neither before nor after its power is cut");
        })
        .Then("pages that ask at the same time have it asked once", [] {
            std::array<Looked, 20> arms;
            for (Looked& arm : arms) {
                arm.stopped();
            }
            std::this_thread::sleep_for(wait);
            for (Looked& arm : arms) {
                std::barrier together{8};
                {
                    std::vector<std::jthread> pages;
                    for (int page = 0; page < 8; ++page) {
                        pages.emplace_back([&] {
                            together.arrive_and_wait();
                            for (int again = 0; again < 200; ++again) {
                                arm.real.lookAfterStop();
                            }
                        });
                    }
                }
                Assertions::require(arm.looks() && arm.standing.opened == 1, "it was asked {} times", arm.standing.opened.load());
            }
        })
        .Then("a reading that a person asks meanwhile does not take its place", [] {
            Looked arm;
            arm.stopped();
            Assertions::require(arm.real.read() && comes([&] { return !arm.real.shown().reading; }) && arm.real.shown().after.empty() && arm.real.shown().looksIn, "it is read, and still will be");
            Assertions::require(armBench(arm.real.shown(), false, false).told.contains("then arm it"), "what the person is to do now is not hidden by it");
            Assertions::assertTrue(arm.looks() && arm.standing.opened == 2, "it is asked again at its time");
        })
        .Execute();
}};

#ifdef WORLDBOLT_IMITATED_ARM

const speclab::Register startsItsProgram{"The window starts the program that moves an arm, which stops it when the window falls silent", "app,integration", [] {
    /// The window, whose page asks and whose loop turns, or not.
    struct Window {
        TempFile record{"arm-run"};
        ArmedArm arm{record.path(), [] { return startArmProgram(WORLDBOLT_IMITATED_ARM, "/dev/null"); }};
        std::atomic<bool> hangs{false};
        std::jthread page{[this](const std::stop_token& stop) {
            while (!stop.stop_requested()) {
                if (!hangs) {
                    arm.turned();
                    arm.seen();
                }
                std::this_thread::sleep_for(200ms);
            }
        }};
        void armed() {
            Assertions::require(arm.declare(everything).has_value() && arm.arm().has_value() && comes([&] { return arm.shown().is == ArmedIs::Armed && !arm.shown().fresh; }), "it is armed: {}", arm.shown().stopped);
        }
    };
    return speclab::Test("APP-ARM-005")
        .Then("in a process of its own, on an imitated arm, it arms it, moves it while the window is alive, and stops it when it is asked", [] {
            Window window;
            window.armed();
            Assertions::require(window.arm.shown().place && std::abs(window.arm.shown().place->z - 12.05) < 0.01, "where it is, is read");
            Assertions::require(window.arm.go("down").has_value(), "a move is asked");
            ArmedShown moving;
            Assertions::require(comes([&] { moving = window.arm.shown(); return moving.place && moving.place->z < 12.05 - 0.2; }) && moving.is == ArmedIs::Moving && moving.place->z > 8.05 + 0.2, "it is seen on its way: Z{:.2f}", moving.place ? moving.place->z : -1.0);
            Assertions::require(comes([&] { return window.arm.shown().is == ArmedIs::Armed; }) && std::abs(window.arm.shown().place->z - 8.05) < 0.05, "it arrives");
            std::this_thread::sleep_for(1500ms);
            Assertions::require(window.arm.shown().is == ArmedIs::Armed, "for longer than the silence it is allowed, it stays armed");
            Assertions::require(window.arm.go("up").has_value(), "another is asked");
            window.arm.stop("a test");
            Assertions::require(comes([&] { return !window.arm.shown().live(); }), "it stops");
            Assertions::assertTrue(!window.arm.shown().cutPower && window.arm.shown().stopped.contains("M410 was sent and answered"), window.arm.shown().stopped);
            const std::string kept = textOf(window.record.path());
            Assertions::assertTrue(kept.contains(" sending G1 X-8.11 Y311.01 Z8.05 F300") && kept.find("sending", kept.find("M410")) == std::string::npos, "nothing is sent after the stop");
        })
        .Then("when the window hangs it is stopped a second later, and when it closes at once", [] {
            Window window;
            window.armed();
            window.hangs = true;
            const auto since = std::chrono::steady_clock::now();
            Assertions::require(comes([&] { return !window.arm.shown().live(); }), "it stops");
            const auto after = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - since);
            constexpr auto answered = 1000ms; // the imitated arm keeps its answer to the stop that long, as the real one: the stop was sent before
            Assertions::require(after >= answered && after - answered < 1700ms && window.arm.shown().stopped.contains("silent for too long") && !window.arm.shown().cutPower, "after {}: {}", after, window.arm.shown().stopped);
            window.hangs = false;
            window.armed();
            window.hangs = true; // so that an end that asks for no stop is over too, a second later, and is seen here
            window.arm.end("the window was closed");
            Assertions::assertTrue(!window.arm.shown().live() && !window.arm.shown().cutPower && window.arm.shown().runs == 2 && textOf(window.record.path()).contains("window: stops it: the window was closed"), window.arm.shown().stopped);
        })
        .Then("a program that is not there, or that ends at once, arms nothing", [] {
            const TempFile record{"arm-run"};
            ArmedArm none{record.path(), [] { return startArmProgram("/nowhere/worldbolt-arm", "/dev/null"); }};
            Assertions::assertTrue(none.declare(everything).has_value() && !none.arm() && !none.shown().live(), "the first is said at once");
            ArmedArm ends{record.path(), [] { return startArmProgram("/bin/false", "/dev/null"); }};
            Assertions::require(ends.declare(everything).has_value(), "it is said to be ready");
            static_cast<void>(ends.arm());
            Assertions::assertTrue(comes([&] { return !ends.shown().live(); }) && ends.shown().runs == 1 && !ends.shown().cutPower && ends.shown().stopped.contains("before anything was sent"), ends.shown().stopped);
        })
        .Then("a program that takes long to end is not waited for, and leaves nothing behind", [] {
            {
                const auto slow = startArmProgram("/bin/sleep", "0.8");
                Assertions::require(slow.has_value(), "it is started");
            }
            ::siginfo_t child{};
            Assertions::require(::waitid(P_ALL, 0, &child, WEXITED | WNOHANG | WNOWAIT) == 0, "it still runs");
            Assertions::require(comes([&] { return ::waitid(P_ALL, 0, &child, WEXITED | WNOHANG | WNOWAIT) == -1; }), "once it ended, nothing of it is left");
        })
        .Execute();
}};

#endif

} // namespace
