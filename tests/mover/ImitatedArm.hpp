// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/mover
// Role: an arm that is imitated, with its time, as the source of its firmware says it behaves (ADR-026). It is
//       included after `import std;` and `import worldbolt.mover;`.

#pragma once

namespace worldbolt::test {

using namespace worldbolt::mover;

/// An arm with its time, that goes where it is sent at the speed it is sent with, unless it is told to be amiss.
struct Imitated {
    Mover::Clock::time_point now{};
    Place at{-8.11, 311.01, 12.05}; ///< Where its sensors say it is.
    Place asked{at};
    Place from{at};
    Mover::Clock::time_point left{};
    double speed{Limits::speed};
    Place push{};                    ///< Added to where it is: it was pushed, goes aside, or moved a little when it was given power.
    std::string firmware{"Firmware V2.4.4"};
    std::string module{"The current module is PEN"};
    std::string name{"DEXARM Theta A:-1.49  Theta B:52.91  Theta C:-54.93"};
    std::string toMove{"ok"};        ///< What it answers to a move, lines apart.
    bool drops{false};               ///< It says so, and stays.
    std::string mute;                ///< The words it does not answer.
    std::vector<std::string> sent;   ///< Every line that reached it.
    std::deque<std::string> says;
    std::chrono::milliseconds toStop{1000}; ///< How long it takes to answer the stop, as the source of its firmware has it.
    bool stopping{false};                   ///< It has the stop, and did not answer it yet.

    /// Where its motors are.
    [[nodiscard]] Place made() const {
        const double far = apart(from, asked);
        const double part = far == 0.0 ? 1.0 : std::min(1.0, std::chrono::duration<double>(now - left).count() * speed / far);
        return {std::lerp(from.x, asked.x, part), std::lerp(from.y, asked.y, part), std::lerp(from.z, asked.z, part)};
    }
    [[nodiscard]] Place sensed() const {
        const Place motors = made();
        return {motors.x + push.x, motors.y + push.y, motors.z + push.z};
    }
    [[nodiscard]] static std::string steps(const Place& place) {
        return std::format("Count A:{} B:{} C:{}", std::lround(place.x * 100.0), std::lround(place.y * 100.0), std::lround(place.z * 100.0));
    }
    void tell(std::string_view lines) {
        for (const auto line : lines | std::views::split('\n')) {
            says.emplace_back(std::string_view{line});
        }
    }
    [[nodiscard]] std::size_t moves() const {
        return static_cast<std::size_t>(std::ranges::count_if(sent, [](const std::string& line) { return line.starts_with("G"); }));
    }
};

class ImitatedPort final : public Port {
public:
    explicit ImitatedPort(std::shared_ptr<Imitated> arm) : arm_{std::move(arm)} {}
    [[nodiscard]] std::expected<void, std::string> ask(Question question) override {
        const std::string words{wordsOf(question)};
        arm_->sent.push_back(words);
        if (words == arm_->mute) {
            return {};
        }
        const Place at = arm_->sensed();
        switch (question) {
        case Question::Place: arm_->tell(std::format("X:{0:.2f} Y:{1:.2f} Z:{2:.2f} E:0.00 {4}\n {5}\nReal position X:{0:.2f} Y:{1:.2f} Z:{2:.2f} E:0.00\n{3}\nok", arm_->asked.x, arm_->asked.y, arm_->asked.z, arm_->name, arm_->steps(arm_->asked), arm_->steps(arm_->made()))); break;
        case Question::Firmware: arm_->tell(arm_->firmware + "\nok"); break;
        case Question::Hardware: arm_->tell("wait\nHardware V3.2\nok"); break;
        case Question::Module: arm_->tell(arm_->module + "\nok"); break;
        case Question::Sensors: arm_->tell(std::format("X:{:.2f} Y:{:.2f} Z:{:.2f}\nok", at.x, at.y, at.z)); break;
        }
        return {};
    }
    [[nodiscard]] std::expected<void, std::string> move(const Step& step) override {
        arm_->sent.push_back(step.words());
        if (arm_->mute != "G1") {
            arm_->tell(arm_->toMove);
        }
        if (!arm_->drops) {
            arm_->from = arm_->made();
            arm_->left = arm_->now;
            arm_->asked = step.to();
        }
        return {};
    }
    [[nodiscard]] std::expected<void, std::string> stop() override {
        arm_->sent.emplace_back(stopWords);
        arm_->stopping = arm_->mute != stopWords;
        return {};
    }
    [[nodiscard]] std::expected<std::optional<std::string>, std::string> line(std::chrono::milliseconds patience) override {
        if (arm_->says.empty() && arm_->stopping && patience >= arm_->toStop) {
            arm_->now += arm_->toStop;
            arm_->stopping = false;
            arm_->tell("ok");
        }
        if (arm_->says.empty()) {
            return std::nullopt;
        }
        std::string next = arm_->says.front();
        arm_->says.pop_front();
        return next;
    }

private:
    std::shared_ptr<Imitated> arm_;
};

} // namespace worldbolt::test
