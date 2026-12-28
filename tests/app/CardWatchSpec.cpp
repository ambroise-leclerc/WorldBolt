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
    CardWatch watch{"/dev/imitated", 20.0, [this]() -> Result<std::shared_ptr<CameraDevice>> {
                        if (stand->unplugged) {
                            return fail(ErrorCode::Io, "the camera is gone");
                        }
                        return std::make_shared<LiveCamera>(stand);
                    }, arm};

    Watched() {
        Assertions::require(arm.declare({.pen = true, .clear = true, .power = true}).has_value() && arm.arm().has_value(), "it is asked to arm");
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
            const ArmMade made = bench.arm.made().front();
            Assertions::assertTrue(made.way == "up" && std::abs(made.wanted() - 4.0) < 1e-9 && std::abs(made.far() - 3.9) < 1e-9, "the arm says 3.90 of 4");
            Assertions::assertTrue(bench.kept().contains("window: the camera saw the card go ") && bench.kept().contains("the sensors of the arm give 3.90 mm"), bench.kept());
            bench.arm.stop("a test");
            Assertions::require(comes([&] { return !bench.arm.shown().live(); }), "it is stopped");
            Assertions::assertTrue(bench.watch.shown().moves.size() == 1, "what was seen stays after the run");
            Assertions::require(bench.arm.declare({.pen = true, .clear = true, .power = true}).has_value() && bench.arm.arm().has_value() && bench.watch.shown().moves.empty(), "until another is begun");
        })
        .Then("nothing is said of a way when the still card moved, when the card came nearer, when it was hidden, or when the camera was lost, which holds up nobody for more than three seconds", [] {
            struct Case {
                std::string_view said;
                std::function<void(CardsStand&)> cards;
            };
            const std::array<Case, 4> cases{{{"the still card seems to have gone", [](CardsStand& stand) { stand.up = 4.0; stand.stillUp = 0.5; }},
                                             {"larger: it went towards the camera", [](CardsStand& stand) { stand.nearer = 4.0; }},
                                             {"after it, both cards were seen in 0 of", [](CardsStand& stand) { stand.hidden = true; }},
                                             {"after it, no image came", [](CardsStand& stand) { stand.unplugged = true; }}}};
            std::vector<std::future<std::string>> found; // side by side: each looks for some seconds
            for (const Case& one : cases) {
                found.push_back(std::async(std::launch::async, [&one]() -> std::string {
                    Watched bench;
                    bench.moves(14.0, one.cards);
                    const auto since = std::chrono::steady_clock::now();
                    if (!comes([&] { return !bench.watch.shown().moves.empty(); })) {
                        return "nothing was said";
                    }
                    const CardWatchShown shown = bench.watch.shown();
                    if (std::chrono::steady_clock::now() - since > 4s || shown.moves[0].way) {
                        return "too late, or a way";
                    }
                    if (one.said.contains("no image")) { // it is opened again when it is back
                        if (shown.image || !shown.amiss.contains("gone")) {
                            return "its last image stays, or why there is none is not said";
                        }
                        bench.stand->unplugged = false;
                        if (!comes([&] { return bench.watch.shown().both(); })) {
                            return "it is not opened again";
                        }
                    }
                    return bench.kept().contains("the camera does not measure the move 1: ") ? shown.moves[0].amiss : "not in the record";
                }));
            }
            for (std::size_t i = 0; i < cases.size(); ++i) {
                const std::string said = found[i].get();
                Assertions::require(said.contains(cases[i].said), "'{}' in '{}'", cases[i].said, said);
            }
        })
        .Execute();
}};

} // namespace
