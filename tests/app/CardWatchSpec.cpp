// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for worldbolt.app.cardwatch, on an imitated camera and a program that moves no arm.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources.camera;
import worldbolt.card;
import worldbolt.arm;
import worldbolt.app.armed;
import worldbolt.app.card;
import worldbolt.app.cardwatch;
import worldbolt.app.realarm;

#include "../TempFile.hpp"
#include "../card/PaintedCards.hpp"
#include "../card/WatchedCards.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using namespace std::chrono_literals;
using speclab::core::Assertions;
using worldbolt::test::CardsStand;
using worldbolt::test::LiveCamera;
using worldbolt::test::TempFile;

/// Says what it is told to say.
class Saying final : public ArmProgram {
public:
    struct Lines {
        std::mutex mutex;
        std::deque<std::string> says;
        void say(const std::string& line) {
            const std::lock_guard lock{mutex};
            says.push_back("2026-12-28T10:00:00.123Z " + line);
        }
    };
    explicit Saying(std::shared_ptr<Lines> lines) : lines_{std::move(lines)} {}
    [[nodiscard]] bool tell(std::string_view line) override {
        if (line == "stop") {
            lines_->say("stopped: it was asked to; M410 was sent and answered");
            ended_ = true;
        }
        return true;
    }
    void leave() override { ended_ = true; }
    [[nodiscard]] Said said(std::chrono::milliseconds) override {
        {
            const std::lock_guard lock{lines_->mutex};
            if (!lines_->says.empty()) {
                Said next{.line = lines_->says.front()};
                lines_->says.pop_front();
                return next;
            }
            if (ended_) {
                return {.ended = true};
            }
        }
        std::this_thread::sleep_for(1ms);
        return {};
    }

private:
    std::shared_ptr<Lines> lines_;
    std::atomic<bool> ended_{false};
};

template <typename Until>
bool comes(Until until, std::chrono::milliseconds within = 8000ms) {
    for (const auto end = std::chrono::steady_clock::now() + within; !until(); std::this_thread::sleep_for(2ms)) {
        if (std::chrono::steady_clock::now() > end) {
            return false;
        }
    }
    return true;
}

struct Watched {
    TempFile record{"card-watch"};
    std::shared_ptr<Saying::Lines> lines = std::make_shared<Saying::Lines>();
    std::shared_ptr<CardsStand> stand = std::make_shared<CardsStand>();
    ArmedArm arm{record.path(), [this]() -> Result<std::unique_ptr<ArmProgram>> { return std::make_unique<Saying>(lines); }};
    double gap = 1.0;
    CardWatch watch{"/dev/imitated", 20.0, [this]() -> Result<std::shared_ptr<CameraDevice>> {
                        if (stand->unplugged) {
                            return fail(ErrorCode::Io, "the camera is gone");
                        }
                        return std::make_shared<LiveCamera>(stand);
                    }, arm, gap};

    explicit Watched(double longest = 1.0) : gap{longest} {
        Assertions::require(arm.declare(ArmDeclared::with(ArmTool::PenHolder)).has_value() && arm.arm().has_value(), "it is asked to arm");
        lines->say("sending M114");
        lines->say("received X:0.00 Y:300.00 Z:10.00 E:0.00");
        lines->say("sending M895");
        lines->say("received X:0.00 Y:300.00 Z:10.00");
        lines->say("armed X0.00 Y300.00 Z10.00");
        Assertions::require(comes([&] { return arm.shown().is == ArmedIs::Armed && !arm.shown().fresh && watch.shown().both(); }), "it is armed, and both cards are seen");
        std::this_thread::sleep_for(CardWatch::looking);
    }
    /// The arm goes up as its sensors say, while the cards do what `cards` does.
    void moves(double to, const std::function<void(CardsStand&)>& cards) {
        const std::size_t before = arm.made().size();
        Assertions::require(arm.go("up").has_value(), "a move is asked");
        cards(*stand);
        lines->say("sending M895");
        lines->say(std::format("received X:0.00 Y:300.00 Z:{:.2f}", to));
        lines->say(std::format("arrived X0.00 Y300.00 Z{:.2f}, near its end after 800 ms", to));
        Assertions::require(comes([&] { return arm.made().size() == before + 1; }), "it arrives");
    }
    [[nodiscard]] std::string kept() const {
        std::ifstream in{record.path()};
        return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
    }
};

const speclab::Register measuresEachMove{"A camera measures each move of a real arm by itself, and says why when it does not", "app,integration", [] {
    return speclab::Test("APP-CARD-002")
        .Then("the way of the card is that between the second before the move was asked and one after it, beside what the sensors say; the record holds it; no move waits for it", [] {
            Watched bench;
            bench.moves(13.90, [](CardsStand& stand) { stand.up = 3.8; });
            Assertions::require(bench.watch.shown().measuring, "it is measured once it is over");
            Assertions::require(comes([&] { return !bench.watch.shown().measuring; }), "and told");
            const CardWatchShown shown = bench.watch.shown();
            Assertions::require(shown.moves.size() == 1 && shown.moves[0].way && std::abs(shown.moves[0].way->up - 3.8) < 0.03 && std::abs(shown.moves[0].way->right) < 0.03, "3.80 mm up: {}",
                                shown.moves.empty() ? "nothing" : shown.moves[0].way ? wayInWords(*shown.moves[0].way) : shown.moves[0].amiss);
            RealArm window{"/dev/imitated", std::nullopt, []() -> Result<ArmReader> { return fail(ErrorCode::Io, "it is not read here"); }, &bench.arm};
            window.watchedBy(bench.watch);
            const ArmMade made = bench.arm.made().front();
            Assertions::assertTrue(made.way == "up" && std::abs(made.wanted() - 4.0) < 1e-9 && std::abs(made.far() - 3.9) < 1e-9, "the arm says 3.90 of 4");
            Assertions::assertTrue(bench.kept().contains("window: the camera saw the card go ") && bench.kept().contains("the sensors of the arm give 3.90 mm, 3.90 where the card is supposed to be"), bench.kept());
            bench.moves(10.0, [](CardsStand& stand) { stand.up = 0.0; });
            bench.arm.stop("a test");
            Assertions::require(comes([&] { return !bench.arm.shown().live(); }), "it is stopped");
            Assertions::require(bench.arm.declare(ArmDeclared::with(ArmTool::PenHolder)).has_value(), "it is declared again");
            const auto early = window.arm();
            Assertions::assertTrue(!early && early.error().message.contains("still measures"), "a run does not begin over a move that is not measured yet");
            Assertions::require(comes([&] { return !bench.watch.shown().measuring; }) && bench.watch.shown().moves.size() == 2 && bench.watch.shown().moves[1].way, "that move is measured, and what was seen stays after the run");
            Assertions::require(bench.arm.declare(ArmDeclared::with(ArmTool::PenHolder)).has_value() && bench.arm.arm().has_value() && bench.watch.shown().moves.empty(), "until another is begun");
        })
        .Then("nothing is said of a way when the still card moved, when the card came nearer, still moved or was hidden, when images were too far apart, or when the camera was lost, which holds up nobody for more than three seconds", [] {
            struct Case {
                std::string_view said;
                std::function<void(CardsStand&)> cards;
            };
            const std::array<Case, 6> cases{{{"the still card seems to have gone", [](CardsStand& stand) { stand.up = 4.0; stand.stillUp = 0.5; }},
                                             {"larger: it went towards the camera", [](CardsStand& stand) { stand.nearer = 4.0; }},
                                             {"after it, both cards were seen in 0 of", [](CardsStand& stand) { stand.hidden = true; }},
                                             {"still moved in the second after it", [](CardsStand& stand) { stand.swings = 0.5; }},
                                             {"s of the second: the card may have moved unseen", [](CardsStand& stand) { stand.period = 300; }},
                                             {"after it, no image came", [](CardsStand& stand) { stand.unplugged = true; }}}};
            std::vector<std::future<std::string>> found; // three at once: each looks for some seconds, and paints what it sees
            for (const Case& one : cases) {
                if (found.size() == 3) {
                    std::ranges::for_each(found, &std::future<std::string>::wait);
                }
                found.push_back(std::async(std::launch::async, [&one]() -> std::string {
                    Watched bench{one.said.contains("unseen") ? CardWatch::longestGap : 1.0};
                    bench.moves(14.0, one.cards);
                    const auto since = std::chrono::steady_clock::now();
                    if (!comes([&] { return !bench.watch.shown().moves.empty(); })) {
                        return "nothing was said";
                    }
                    const CardWatchShown shown = bench.watch.shown();
                    if (std::chrono::steady_clock::now() - since > 4s || shown.moves[0].way) {
                        return "too late, or a way";
                    }
                    if (one.said.contains("no image came")) { // it is opened again when it is back
                        if (shown.image || !shown.amiss.contains("gone")) {
                            return "its last image stays, or why there is none is not said";
                        }
                        bench.stand->unplugged = false;
                        if (!comes([&] { return bench.watch.shown().both(); })) {
                            return "it is not opened again";
                        }
                    }
                    return bench.kept().contains("the camera does not measure the move 1: ") ? shown.moves[0].amiss : "not in the record: " + bench.kept();
                }));
            }
            for (std::size_t i = 0; i < cases.size(); ++i) {
                const std::string said = found[i].get();
                Assertions::require(said.contains(cases[i].said), "'{}' in '{}'", cases[i].said, said);
            }
        })
        .Then("a camera that hangs holds up nobody after three seconds, and the record still says that the move was not measured", [] {
            Watched bench;
            RealArm window{"/dev/imitated", std::nullopt, []() -> Result<ArmReader> { return fail(ErrorCode::Io, "it is not read here"); }, &bench.arm};
            window.watchedBy(bench.watch);
            bench.moves(14.0, [](CardsStand& stand) { stand.hangs = true; });
            bench.arm.stop("a test");
            Assertions::require(comes([&] { return !bench.arm.shown().live() && !bench.watch.shown().measuring; }), "it is no longer waited for");
            const std::string kept = bench.kept(); // before another run begins
            const bool again = bench.arm.declare(ArmDeclared::with(ArmTool::PenHolder)).has_value() && window.arm().has_value();
            bench.stand->hangs = false; // or its thread would never end
            Assertions::require(again && kept.contains("the camera does not measure the move 1: the camera did not answer in 3 s"), "another run can begin, and the move was not forgotten: {}", kept);
        })
        .Then("a window that is closed just after a move says in the record that it was not measured", [] {
            const TempFile record{"card-closed"};
            const auto lines = std::make_shared<Saying::Lines>();
            const auto stand = std::make_shared<CardsStand>();
            ArmedArm arm{record.path(), [lines]() -> Result<std::unique_ptr<ArmProgram>> { return std::make_unique<Saying>(lines); }};
            {
                const CardWatch watch{"/dev/imitated", 20.0, [stand]() -> Result<std::shared_ptr<CameraDevice>> { return std::make_shared<LiveCamera>(stand); }, arm};
                Assertions::require(arm.declare(ArmDeclared::with(ArmTool::PenHolder)).has_value() && arm.arm().has_value(), "it is asked to arm");
                for (const std::string line : {"sending M114", "received X:0.00 Y:300.00 Z:10.00 E:0.00", "sending M895", "received X:0.00 Y:300.00 Z:10.00", "armed X0.00 Y300.00 Z10.00"}) {
                    lines->say(line);
                }
                Assertions::require(comes([&] { return arm.shown().is == ArmedIs::Armed && !arm.shown().fresh; }) && arm.go("up").has_value(), "a move is asked");
                for (const std::string line : {"sending M895", "received X:0.00 Y:300.00 Z:14.00", "arrived X0.00 Y300.00 Z14.00, near its end after 800 ms"}) {
                    lines->say(line);
                }
                Assertions::require(comes([&] { return arm.made().size() == 1; }), "it arrives");
                arm.end("the window was closed");
            }
            std::ifstream in{record.path()};
            const std::string kept{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
            Assertions::require(kept.contains("the camera does not measure the move 1: the camera was let go of before"), "{}", kept);
        })
        .Execute();
}};

} // namespace
