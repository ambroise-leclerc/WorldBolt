// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for worldbolt.app.arm, on a link that answers from a list: no port is opened.

import std;
import speclab;
import worldbolt.core;
import worldbolt.arm;
import worldbolt.app.arm;

namespace {

using namespace worldbolt;
using speclab::core::Assertions;

/// Gives a list of lines for each question, in turn.
class ListedLink final : public ArmLink {
public:
    explicit ListedLink(std::map<ArmQuestion, std::vector<std::string>> answers) : answers_{std::move(answers)} {}
    [[nodiscard]] Result<void> ask(ArmQuestion question) override {
        for (const std::string& line : answers_[question]) {
            pending_.push_back(line);
        }
        return {};
    }
    [[nodiscard]] Result<std::optional<std::string>> line(std::chrono::milliseconds) override {
        if (pending_.empty()) {
            return std::nullopt;
        }
        std::string next = pending_.front();
        pending_.pop_front();
        return next;
    }

    [[nodiscard]] bool midLine() const noexcept override { return false; }

private:
    std::map<ArmQuestion, std::vector<std::string>> answers_;
    std::deque<std::string> pending_;
};

const speclab::Register theReport{"What an arm said is printed with everything that was sent, and its moves are said not to be sent", "app,unit", [] {
    return speclab::Test("APP-ARM-001")
        .Then("the text says that the arm is real and not moved, gives each answer and each line, and marks each move of the dry run as not sent", [] {
            const std::map<ArmQuestion, std::vector<std::string>> answers{{ArmQuestion::Position, {"X:0.00 Y:300.00 Z:0.00 E:0.00", "DEXARM Theta A:1 B:2 C:3", "ok"}},
                                                                         {ArmQuestion::Firmware, {"V9.9", "ok"}},
                                                                         {ArmQuestion::Hardware, {"ok"}},
                                                                         {ArmQuestion::Module, {"PEN", "ok"}}};
            const auto read = app::armReport("/dev/imitated", ArmReader{std::make_shared<ListedLink>(answers), std::chrono::milliseconds{0}}, ArmPlace{0.0, 308.0, 0.0});
            Assertions::require(!read.stopped, "nothing stops it: {}", read.stopped ? read.stopped->message : "");
            for (const std::string_view said : {"/dev/imitated, a real one, read and not moved", "X0.00 Y300.00 Z0.00 mm, as it says", "firmware    V9.9", "hardware    it says nothing of it", "module      PEN: what it was set to, and not what is mounted. Look at it", "sent        M114",
                                                "DEXARM Theta A:1 B:2 C:3", "nothing below is sent", "not sent    G1 X0.00 Y304.00 Z0.00 F10\n", "not sent    G1 X0.00 Y308.00 Z0.00 F10\n"}) {
                Assertions::require(read.text.contains(said), "'{}' is said in:\n{}", said, read.text);
            }
            Assertions::assertTrue(!read.text.contains("sent        G"), "no move is among what was sent");

            const auto amiss = app::armReport("/dev/imitated", ArmReader{std::make_shared<ListedLink>(std::map<ArmQuestion, std::vector<std::string>>{{ArmQuestion::Position, {"hello", "ok"}}}), std::chrono::milliseconds{0}}, ArmPlace{0.0, 308.0, 0.0});
            Assertions::assertTrue(amiss.stopped.has_value() && amiss.text.contains("stopped") && amiss.text.contains("hello") && !amiss.text.contains("G1"), "what is not the arm is said to be, with what it answered, and no move is given for it");
        })
        .Then("a place is three numbers, and anything else is refused", [] {
            Assertions::assertTrue(app::armPlaceNamed("0,310.5,-5").value_or(ArmPlace{}) == ArmPlace{0.0, 310.5, -5.0}, "it is read");
            for (const std::string_view wrong : {"", "0", "0,1", "0,1,", "0,1,2,3", "0,1,2 ", "a,1,2", "0,,2", "nan,1,2", "inf,1,2"}) {
                Assertions::require(!app::armPlaceNamed(wrong).has_value(), "'{}' is not a place", wrong);
            }
        })
        .Execute();
}};

} // namespace
