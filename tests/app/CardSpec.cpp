// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for worldbolt.app.card, on a camera that gives computed images. No camera is opened.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources.camera;
import worldbolt.card;
import worldbolt.app.card;

#include "../card/PaintedCards.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::painted;
using worldbolt::test::Painting;
using worldbolt::test::StandingCard;

/// A camera that sees, at each measure, what a list says: ten images a second.
class PaintedCamera final : public CameraDevice {
public:
    explicit PaintedCamera(std::vector<std::vector<StandingCard>> scenes) {
        std::mt19937 random{21};
        for (const auto& cards : scenes) {
            // Two noises are enough for images that differ, and each is painted once.
            std::array<std::vector<std::uint8_t>, 2> both;
            for (auto& bytes : both) {
                const auto greys = painted(cards, by_, random);
                bytes.assign(2 * greys.size(), 128);
                for (std::size_t i = 0; i < greys.size(); ++i) {
                    bytes[2 * i] = greys[i];
                }
            }
            scenes_.push_back(std::move(both));
        }
    }
    [[nodiscard]] const CameraFormat& format() const noexcept override { return format_; }
    [[nodiscard]] Result<CameraImage> newest() override {
        const std::size_t scene = given_ / each;
        if (scene >= scenes_.size()) {
            return fail(ErrorCode::Io, "unplugged");
        }
        CameraImage image{.bytes = scenes_[scene][given_ % 2], .sequence = given_, .time = std::chrono::milliseconds{100 * given_}};
        ++given_;
        return image;
    }
    static constexpr std::size_t each = 11; ///< Images of a measure of one second.

private:
    Painting by_{.width = 480, .height = 320, .focal = 1200.0, .noise = 2.0};
    CameraFormat format_{.name = "a painted camera", .geometry = {480, 320}, .bytesPerRow = 960, .framesPerSecond = 10.0};
    std::vector<std::array<std::vector<std::uint8_t>, 2>> scenes_;
    std::size_t given_{0};
};

const speclab::Register measuresWhenAsked{"How far a card went is measured when a person asks, and not when the other card moved too", "app,unit", [] {
    return speclab::Test("APP-CARD-001")
        .Then("the first measure is where the others are counted from; each says its way since the first and since the last, how still the cards were, and that no image is kept", [] {
            const StandingCard still{.x = 22.0, .ring = true};
            PaintedCamera camera{{{{.x = -22.0}, still}, {{.x = -22.0, .y = 4.0}, still}, {{.x = -20.0, .y = 4.0}, still}}};
            std::istringstream asks{"\n\nq\n"};
            std::ostringstream said;
            const auto run = app::runCards(camera, 20.0, 1.0, asks, said);
            const std::string text = said.str();
            Assertions::require(run.has_value(), "it ends when it is asked: {}", run ? "" : run.error().message);
            for (const std::string_view part : {"no image is kept, and nothing is sent to an arm", "20.00 mm between two neighbouring discs", "11 of 11 show both cards", "4.00 pixels a millimetre", "what follows is measured from here", "#3"}) {
                Assertions::require(text.contains(part), "'{}' in:\n{}", part, text);
            }
            const auto figures = [&](std::string_view label) {
                std::vector<std::pair<double, double>> found;
                for (std::size_t at = text.find(label); at != std::string::npos; at = text.find(label, at + 1)) {
                    double right = 0.0;
                    double up = 0.0;
                    std::string mm;
                    std::string side;
                    std::istringstream line{text.substr(at + 12, 80)};
                    line >> right >> mm >> side >> up;
                    found.emplace_back(side.starts_with("left") ? -right : right, up);
                }
                return found;
            };
            const auto near = [](std::pair<double, double> a, double right, double up) { return std::abs(a.first - right) < 0.06 && std::abs(a.second - up) < 0.06; };
            const auto first = figures("from first");
            const auto last = figures("from last ");
            Assertions::require(first.size() == 2 && last.size() == 2 && near(first[0], 0.0, 4.0) && near(first[1], 2.0, 4.0) && near(last[0], 0.0, 4.0) && near(last[1], 2.0, 0.0), "4 mm up, then 2 mm to the right:\n{}", text);
        })
        .Then("a drift is said when there are two seconds to compare, and is not said to be nothing when there are not", [] {
            const StandingCard still{.x = 22.0, .ring = true};
            // Two measures of one second in the list of the camera are one of two seconds here: the card goes by 0.5 mm in its middle.
            PaintedCamera camera{{{{.x = -22.0}, still}, {{.x = -22.0, .y = 0.5}, still}}};
            const auto drifted = app::measureCards(camera, 20.0, 2.0);
            Assertions::require(drifted && drifted->drift && *drifted->drift > 0.4 && *drifted->drift < 0.55, "it drifted by {}", drifted && drifted->drift ? *drifted->drift : -1.0);
            PaintedCamera quick{{{{.x = -22.0}, still}}};
            std::istringstream asks;
            std::ostringstream said;
            Assertions::require(app::runCards(quick, 20.0, 1.0, asks, said).has_value() && said.str().contains("a drift is not known") && !said.str().contains("apart at most"), "one second tells none:\n{}", said.str());
        })
        .Then("when the still card moved, or a card is not seen, nothing is said of the way, and the next measure is counted from the last good one", [] {
            const StandingCard still{.x = 22.0, .ring = true};
            PaintedCamera camera{{{{.x = -22.0}, still}, {{.x = -22.0, .y = 4.0}, {.x = 22.0, .y = 0.4, .ring = true}}, {still}, {{.x = -22.0, .y = 2.0}, still}}};
            std::istringstream asks{"\n\n\n"};
            std::ostringstream said;
            Assertions::require(app::runCards(camera, 20.0, 1.0, asks, said).has_value(), "the end of what comes ends it");
            const std::string text = said.str();
            const auto part = [&](int number) {
                const std::size_t at = text.find(std::format("\n#{}", number));
                return text.substr(at, text.find(std::format("\n#{}", number + 1)) - at);
            };
            Assertions::require(part(2).contains("NO MEASURE  the still card seems to have moved") && !part(2).contains("from first"), "{}", part(2));
            Assertions::require(part(3).contains("NO MEASURE  both cards were seen in 0 of 11 images only: no carried card (a disc in its middle) in 11, no still one (a ring) in 0") && !part(3).contains("from first"), "{}", part(3));
            Assertions::require(part(4).contains("2.0") && part(4).contains("from last"), "{}", part(4));
        })
        .Then("a first measure that shows no card is no first measure, and a camera that is gone ends it with its reason", [] {
            PaintedCamera camera{{{}, {{.x = -22.0}, {.x = 22.0, .ring = true}}}};
            std::istringstream asks{"\n\n"};
            std::ostringstream said;
            const auto run = app::runCards(camera, 20.0, 1.0, asks, said);
            Assertions::assertTrue(!run && run.error().message == "unplugged", "it says why");
            Assertions::assertTrue(said.str().find("NO MEASURE") < said.str().find("what follows is measured from here"), "the second one is the first");
        })
        .Execute();
}};

} // namespace
