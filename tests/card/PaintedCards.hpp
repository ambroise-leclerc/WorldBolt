// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/card
// Role: images of printed cards, computed: a camera of one point looks at cards that stand in space, each at
//       a place that is known. It is what the figures of `worldbolt.card` are compared with.

#pragma once

namespace worldbolt::test {

/// A card in space, in millimetres: x to the right, y up, z away from the camera, which is at 0,0,0.
struct StandingCard {
    double x{0.0};
    double y{0.0};
    double z{300.0};
    double turned{0.0};  ///< Degrees in its plane, against the clock.
    double aside{0.0};   ///< Degrees around its upright: 0 when it faces the camera.
    bool ring{false};
};

struct Painting {
    std::uint32_t width{640};
    std::uint32_t height{480};
    double focal{1600.0}; ///< Pixels: 5.33 a millimetre at 300 mm.
    double paper{205.0};
    double ink{35.0};
    double around{120.0}; ///< What is behind the cards.
    double noise{0.0};    ///< The deviation of a grey from one image to another.
    double slope{0.0};    ///< How much darker the right of the image is than its left, of 1.
};

/// Rows of greys, one byte each. Each pixel is the mean of 5 x 5 places of it.
inline std::vector<std::uint8_t> painted(const std::vector<StandingCard>& cards, const Painting& by, std::mt19937& random) {
    std::vector<std::uint8_t> greys(static_cast<std::size_t>(by.width) * by.height);
    std::normal_distribution<double> noise{0.0, 1.0};
    constexpr int parts = 5;
    for (std::uint32_t row = 0; row < by.height; ++row) {
        for (std::uint32_t column = 0; column < by.width; ++column) {
            double sum = 0.0;
            // No card is near most pixels: one place of them is enough.
            const bool near = std::ranges::any_of(cards, [&](const StandingCard& card) {
                return std::hypot((column - 0.5 * (by.width - 1.0)) / by.focal * card.z - card.x, -(row - 0.5 * (by.height - 1.0)) / by.focal * card.z - card.y) < 26.0;
            });
            for (int part = 0; part < (near ? parts * parts : 0); ++part) {
                // The way of the light through this place of the image: (a, b, 1).
                const double a = (column + (part % parts + 0.5) / parts - 0.5 - 0.5 * (by.width - 1.0)) / by.focal;
                const double b = -(row + (part / parts + 0.5) / parts - 0.5 - 0.5 * (by.height - 1.0)) / by.focal;
                double grey = by.around;
                for (const StandingCard& card : cards) {
                    // The plane of the card holds the upright and (cos, 0, sin) of how far it is turned aside.
                    const double angle = card.aside * std::numbers::pi / 180.0;
                    const double t = (card.z * std::cos(angle) - card.x * std::sin(angle)) / (std::cos(angle) - a * std::sin(angle));
                    const double across = (a * t - card.x) * std::cos(angle) + (t - card.z) * std::sin(angle);
                    const double up = b * t - card.y;
                    const double roll = -card.turned * std::numbers::pi / 180.0;
                    const double u = across * std::cos(roll) - up * std::sin(roll);
                    const double v = across * std::sin(roll) + up * std::cos(roll);
                    if (std::abs(u) > 16.0 || std::abs(v) > 16.0) {
                        continue;
                    }
                    const double far = std::hypot(u, v);
                    const bool dark = std::hypot(std::abs(u) - 10.0, std::abs(v) - 10.0) < 3.0 || (far < 3.0 && (!card.ring || far > 1.5));
                    grey = dark ? by.ink : by.paper;
                }
                sum += grey;
            }
            const double grey = (near ? sum / (parts * parts) : by.around) * (1.0 - by.slope * column / by.width) + by.noise * noise(random);
            greys[static_cast<std::size_t>(row) * by.width + column] = static_cast<std::uint8_t>(std::clamp(std::lround(grey), 0L, 255L));
        }
    }
    return greys;
}

} // namespace worldbolt::test
