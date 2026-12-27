// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/mover
// Role: what worldbolt-arm is, on an arm that is imitated: the same gate, asked in the same way, for the scenarios of the
//       window and for looking at it by hand. It opens no port, whatever it is given.

import std;
import worldbolt.mover;

#include "ImitatedArm.hpp"

namespace {

/// The imitated arm, whose time is that of the clock.
class Timed final : public worldbolt::mover::Port {
public:
    [[nodiscard]] std::expected<void, std::string> ask(worldbolt::mover::Question question) override { return now().ask(question); }
    [[nodiscard]] std::expected<void, std::string> move(const worldbolt::mover::Step& step) override { return now().move(step); }
    [[nodiscard]] std::expected<void, std::string> stop() override { return now().stop(); }
    [[nodiscard]] std::expected<std::optional<std::string>, std::string> line(std::chrono::milliseconds patience) override {
        if (arm_->says.empty() && arm_->stopping) { // the window sees the time a stop takes to be answered
            std::this_thread::sleep_for(std::min(patience, arm_->toStop));
        }
        return port_.line(patience);
    }

private:
    worldbolt::test::ImitatedPort& now() {
        arm_->now = worldbolt::mover::Mover::Clock::now();
        return port_;
    }
    std::shared_ptr<worldbolt::test::Imitated> arm_ = std::make_shared<worldbolt::test::Imitated>();
    worldbolt::test::ImitatedPort port_{arm_};
};

} // namespace

int main() {
    worldbolt::mover::serve(std::make_unique<Timed>(), 0, 1);
    return 0;
}
