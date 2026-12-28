// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/card
// Role: a camera that is imitated, with the time of the clock: it sees two printed cards where it is told that they are. It
//       is included after PaintedCards.hpp and after `import worldbolt.sources.camera;`. No camera is opened.

#pragma once

namespace worldbolt::test {

/// Where the cards are, in millimetres: whoever holds it changes it while the camera looks.
struct CardsStand {
    std::atomic<double> right{0.0};   ///< Of the carried card, from where it was first.
    std::atomic<double> up{0.0};
    std::atomic<double> nearer{0.0};  ///< Towards the camera.
    std::atomic<double> stillUp{0.0}; ///< Of the card that should not move.
    std::atomic<double> creeps{0.0};  ///< Millimetres a second, upwards.
    std::atomic<int> period{33};      ///< Milliseconds from one image to the next.
    std::atomic<bool> hidden{false};  ///< Something is before the carried card.
    std::atomic<bool> unplugged{false};
    std::atomic<bool> hangs{false};   ///< It gives no image, and no error.
};

class LiveCamera final : public CameraDevice {
public:
    explicit LiveCamera(std::shared_ptr<const CardsStand> stand) : stand_{std::move(stand)} {}
    [[nodiscard]] const CameraFormat& format() const noexcept override { return format_; }
    [[nodiscard]] Result<CameraImage> newest() override {
        std::this_thread::sleep_until(next_);
        while (stand_->hangs) {
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        next_ = std::max(next_ + std::chrono::milliseconds{stand_->period}, std::chrono::steady_clock::now());
        if (stand_->unplugged) {
            return fail(ErrorCode::Io, "the camera is gone");
        }
        const auto tenth = [](double value) { return static_cast<int>(std::lround(10.0 * value)); };
        const std::array<int, 5> now{tenth(stand_->right), tenth(stand_->up + stand_->creeps * std::chrono::duration<double>(std::chrono::steady_clock::now() - made_).count()), tenth(stand_->nearer), tenth(stand_->stillUp), stand_->hidden ? 1 : 0};
        const auto taken = std::chrono::steady_clock::now();
        auto found = painted_.find(now);
        if (found == painted_.end()) {
            std::vector<StandingCard> cards(now[4] == 0 ? 2 : 1);
            cards.front() = {.x = 22.0, .y = 0.1 * now[3], .ring = true};
            if (now[4] == 0) {
                cards.back() = {.x = -22.0 + 0.1 * now[0], .y = 0.1 * now[1], .z = 300.0 - 0.1 * now[2]};
            }
            const auto greys = painted(cards, by_, random_);
            std::vector<std::uint8_t> bytes(2 * greys.size(), 128);
            for (std::size_t i = 0; i < greys.size(); ++i) {
                bytes[2 * i] = greys[i];
            }
            found = painted_.emplace(now, std::move(bytes)).first;
        }
        return CameraImage{.bytes = found->second, .sequence = ++given_, .time = std::chrono::duration_cast<Timestamp>(taken.time_since_epoch())};
    }

private:
    std::shared_ptr<const CardsStand> stand_;
    std::mt19937 random_{21};
    Painting by_{.width = 480, .height = 320, .focal = 1200.0, .noise = 2.0};
    CameraFormat format_{.name = "a painted camera", .geometry = {480, 320}, .bytesPerRow = 960, .framesPerSecond = 30.0};
    std::map<std::array<int, 5>, std::vector<std::uint8_t>> painted_; ///< Each place is painted once.
    std::chrono::steady_clock::time_point made_{std::chrono::steady_clock::now()};
    std::chrono::steady_clock::time_point next_{};
    std::uint64_t given_{0};
};

} // namespace worldbolt::test
