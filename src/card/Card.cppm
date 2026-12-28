// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.card
// Role: finds printed cards in a grey image, and tells in millimetres how far one went between two
//       images (ADR-027). A card is four black discs at the corners of a square, whose side a person
//       measured, around a mark that says which card it is: a disc on the one that is carried, a
//       ring on the one that stays.
//
// The scale is that of the card itself, where it is: nothing is known of the camera nor asked of it. What
// is told is a way in the plane of the card, as it was in the first of the two images.

export module worldbolt.card;

import std;
import worldbolt.core;

export namespace worldbolt {

/// The card as it is printed (docs/bench/measuring-cards.svg), in millimetres. The side is measured on the paper before it is used: a printer may change it.
struct CardShape {
    static constexpr double side = 20.0; ///< Between the centres of two neighbouring discs.
    static constexpr double mark = 6.0;  ///< Across a disc, and across the ring.
    static constexpr double hole = 3.0;  ///< Across the hole of the ring.
};

enum class CardKind : std::uint8_t { Carried, Still };

/// A place in an image, in pixels from the middle of its first one, or in the plane of a card, in millimetres.
struct CardPoint {
    double x{0.0};
    double y{0.0};
};

/// A row of greys after another. The first byte of each `step` is a grey, so that what a camera gives is read as it is.
struct GreyView {
    std::span<const std::uint8_t> bytes;
    FrameGeometry geometry;
    std::size_t bytesPerRow{0};
    std::size_t step{1};

    [[nodiscard]] bool valid() const noexcept { return geometry.valid() && step > 0 && bytesPerRow >= step * geometry.width && bytes.size() >= bytesPerRow * geometry.height; }
    [[nodiscard]] int at(std::uint32_t x, std::uint32_t y) const noexcept { return bytes[y * bytesPerRow + x * step]; }
};

/// The middles of the marks of a card: upper left, upper right, lower right, lower left as the image shows them, then the one between.
struct CardSeen {
    CardKind kind{CardKind::Carried};
    std::array<CardPoint, 5> marks{};
};

struct CardsSeen {
    std::optional<CardSeen> carried;
    std::optional<CardSeen> still;
    std::size_t marks{0};      ///< Discs and rings that were found, on a card or not.
    bool several{false};       ///< Two cards of one kind were seen: none of them is given.
};

/// Where a place of an image is in the plane of a card, in millimetres from its middle, x to the right and y up.
class CardPlane {
public:
    /// Fails with InvalidArgument when the marks are not those of a square seen from in front of it.
    [[nodiscard]] static Result<CardPlane> of(const CardSeen& seen, double sideMillimetres) {
        if (!(sideMillimetres > 0.0) || !std::isfinite(sideMillimetres)) {
            return fail(ErrorCode::InvalidArgument, "the side of a card is a length above 0");
        }
        const double half = 0.5 * sideMillimetres;
        constexpr std::array<CardPoint, 4> corners{{{-1.0, 1.0}, {1.0, 1.0}, {1.0, -1.0}, {-1.0, -1.0}}};
        // Eight unknowns h: (h0 x + h1 y + h2) / (h6 x + h7 y + 1) and the same for y, at four places. The image is counted from
        // the middle of the card, so that the numbers are of one size.
        CardPlane plane;
        plane.from_ = seen.marks[4];
        std::array<std::array<double, 9>, 8> rows{};
        for (std::size_t i = 0; i < 4; ++i) {
            const double x = seen.marks[i].x - plane.from_.x;
            const double y = seen.marks[i].y - plane.from_.y;
            const double u = corners[i].x * half;
            const double v = corners[i].y * half;
            rows[2 * i] = {x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u};
            rows[2 * i + 1] = {0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v};
        }
        for (std::size_t column = 0; column < 8; ++column) {
            const auto best = std::max_element(rows.begin() + static_cast<std::ptrdiff_t>(column), rows.end(), [&](const auto& a, const auto& b) { return std::abs(a[column]) < std::abs(b[column]); });
            std::iter_swap(rows.begin() + static_cast<std::ptrdiff_t>(column), best);
            if (!(std::abs(rows[column][column]) > 1e-12)) {
                return fail(ErrorCode::InvalidArgument, "these marks are not the corners of a square");
            }
            for (std::size_t row = 0; row < 8; ++row) {
                if (row != column) {
                    const double by = rows[row][column] / rows[column][column];
                    for (std::size_t k = column; k < 9; ++k) {
                        rows[row][k] -= by * rows[column][k];
                    }
                }
            }
        }
        for (std::size_t i = 0; i < 8; ++i) {
            plane.h_[i] = rows[i][8] / rows[i][i];
        }
        return plane;
    }

    [[nodiscard]] CardPoint at(const CardPoint& pixel) const noexcept {
        const double x = pixel.x - from_.x;
        const double y = pixel.y - from_.y;
        const double w = h_[6] * x + h_[7] * y + 1.0;
        return {(h_[0] * x + h_[1] * y + h_[2]) / w, (h_[3] * x + h_[4] * y + h_[5]) / w};
    }

private:
    CardPlane() = default;
    CardPoint from_{};
    std::array<double, 8> h_{};
};

/// What a card did between the image its plane was made from and another: in that plane, x to the right and y up.
struct CardWay {
    double right{0.0};   ///< Millimetres, of the mean of its five marks.
    double up{0.0};
    double turned{0.0};  ///< Degrees, against the clock.
    double larger{1.0};  ///< How many times larger it looks: it came nearer to the camera, or the camera changed.
    double furthest{0.0}; ///< Millimetres its mark that went furthest went.

    [[nodiscard]] double far() const noexcept { return std::hypot(right, up); }
};

[[nodiscard]] CardWay wayOf(const CardPlane& plane, const CardSeen& before, const CardSeen& after) {
    std::array<CardPoint, 5> from{};
    std::array<CardPoint, 5> to{};
    CardPoint fromMean;
    CardPoint toMean;
    CardWay way;
    for (std::size_t i = 0; i < from.size(); ++i) {
        from[i] = plane.at(before.marks[i]);
        to[i] = plane.at(after.marks[i]);
        fromMean = {fromMean.x + from[i].x / 5.0, fromMean.y + from[i].y / 5.0};
        toMean = {toMean.x + to[i].x / 5.0, toMean.y + to[i].y / 5.0};
        way.furthest = std::max(way.furthest, std::hypot(to[i].x - from[i].x, to[i].y - from[i].y));
    }
    way.right = toMean.x - fromMean.x;
    way.up = toMean.y - fromMean.y;
    // The turn and the change of size that lead best from one to the other, by least squares.
    double along = 0.0;
    double across = 0.0;
    double whole = 0.0;
    for (std::size_t i = 0; i < from.size(); ++i) {
        const CardPoint a{from[i].x - fromMean.x, from[i].y - fromMean.y};
        const CardPoint b{to[i].x - toMean.x, to[i].y - toMean.y};
        along += a.x * b.x + a.y * b.y;
        across += a.x * b.y - a.y * b.x;
        whole += a.x * a.x + a.y * a.y;
    }
    way.turned = std::atan2(across, along) * 180.0 / std::numbers::pi;
    way.larger = whole > 0.0 ? std::hypot(along, across) / whole : 1.0;
    return way;
}

/// Finds the cards of an image. They are seen from in front, upright within some 30 degrees, their discs 10 pixels across at least.
[[nodiscard]] Result<CardsSeen> findCards(const GreyView& image);

} // namespace worldbolt

namespace worldbolt {

struct Mark {
    CardPoint middle;
    double halfWidth{0.0};
    double halfHeight{0.0};
    bool ring{false};

    [[nodiscard]] double across() const noexcept { return halfWidth + halfHeight; }
};

/// Places a mark to a part of a pixel: each pixel counts for how dark it is between the black of the mark and the white around it.
/// The hole of a ring is counted as black: its middle is that of the whole disc. Nothing when it is no dark disc on white.
std::optional<Mark> placed(const GreyView& image, Mark mark) {
    std::vector<int> white;
    std::vector<int> black;
    std::vector<int> centre;
    for (int round = 0; round < 6; ++round) {
        white.clear();
        black.clear();
        centre.clear();
        const double reach = 1.5;
        const auto left = static_cast<std::int64_t>(std::floor(mark.middle.x - reach * mark.halfWidth));
        const auto right = static_cast<std::int64_t>(std::ceil(mark.middle.x + reach * mark.halfWidth));
        const auto top = static_cast<std::int64_t>(std::floor(mark.middle.y - reach * mark.halfHeight));
        const auto bottom = static_cast<std::int64_t>(std::ceil(mark.middle.y + reach * mark.halfHeight));
        if (left < 0 || top < 0 || right >= image.geometry.width || bottom >= image.geometry.height) {
            return std::nullopt; // it is cut, or too near the edge for its white to be seen
        }
        const auto each = [&](const auto& what) {
            for (std::int64_t y = top; y <= bottom; ++y) {
                for (std::int64_t x = left; x <= right; ++x) {
                    const double dx = (static_cast<double>(x) - mark.middle.x) / mark.halfWidth;
                    const double dy = (static_cast<double>(y) - mark.middle.y) / mark.halfHeight;
                    what(x, y, std::sqrt(dx * dx + dy * dy), image.at(static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y)));
                }
            }
        };
        each([&](std::int64_t, std::int64_t, double far, int grey) {
            if (far > 1.25 && far < 1.5) {
                white.push_back(grey);
            } else if (far > 0.6 && far < 0.85) {
                black.push_back(grey); // there both a disc and a ring are ink
            } else if (far < 0.3) {
                centre.push_back(grey);
            }
        });
        if (white.size() < 8 || black.size() < 8 || centre.empty()) {
            return std::nullopt;
        }
        const auto middleOf = [](std::vector<int>& greys) {
            const auto at = greys.begin() + static_cast<std::ptrdiff_t>(greys.size() / 2);
            std::nth_element(greys.begin(), at, greys.end());
            return static_cast<double>(*at);
        };
        const double light = middleOf(white);
        const double dark = middleOf(black);
        if (light - dark < 40.0) {
            return std::nullopt;
        }
        // The two cards are told apart by what is in the middle, of many pixels: a grain of light in the ink makes no ring.
        const double inside = (middleOf(centre) - dark) / (light - dark);
        if (inside > 0.3 && inside < 0.6) {
            return std::nullopt;
        }
        mark.ring = inside >= 0.6;
        double sum = 0.0;
        double x1 = 0.0;
        double y1 = 0.0;
        double x2 = 0.0;
        double y2 = 0.0;
        each([&](std::int64_t x, std::int64_t y, double far, int grey) {
            // Between the two, a tenth at each end is taken for the paper and for the ink: their grain moves nothing.
            const double part = far < 0.75 ? 1.0 : far > 1.3 ? 0.0 : std::clamp(((light - grey) / (light - dark) - 0.1) / 0.8, 0.0, 1.0);
            const double dx = static_cast<double>(x) - mark.middle.x;
            const double dy = static_cast<double>(y) - mark.middle.y;
            sum += part;
            x1 += part * dx;
            y1 += part * dy;
            x2 += part * dx * dx;
            y2 += part * dy * dy;
        });
        x1 /= sum;
        y1 /= sum;
        mark.middle = {mark.middle.x + x1, mark.middle.y + y1};
        mark.halfWidth = 2.0 * std::sqrt(std::max(x2 / sum - x1 * x1, 0.25));
        mark.halfHeight = 2.0 * std::sqrt(std::max(y2 / sum - y1 * y1, 0.25));
        if (std::hypot(x1, y1) < 1e-4) {
            break;
        }
    }
    return mark;
}

/// The dark parts of an image under one level that have the shape of a disc or of a ring.
class MarksFound {
public:
    explicit MarksFound(const GreyView& image) : image_{image}, seen_(image.geometry.pixelCount()) {}

    [[nodiscard]] std::vector<Mark> under(int level) {
        std::ranges::fill(seen_, std::uint8_t{0});
        std::vector<Mark> found;
        const std::uint32_t width = image_.geometry.width;
        const std::uint32_t height = image_.geometry.height;
        for (std::uint32_t y = 0; y < height; ++y) {
            for (std::uint32_t x = 0; x < width; ++x) {
                if (seen_[static_cast<std::size_t>(y) * width + x] == 0 && image_.at(x, y) < level) {
                    if (const auto mark = part(x, y, level)) {
                        found.push_back(*mark);
                    }
                }
            }
        }
        return found;
    }

private:
    std::optional<Mark> part(std::uint32_t startX, std::uint32_t startY, int level) {
        const std::uint32_t width = image_.geometry.width;
        const std::uint32_t height = image_.geometry.height;
        std::uint32_t left = startX;
        std::uint32_t right = startX;
        std::uint32_t top = startY;
        std::uint32_t bottom = startY;
        std::size_t area = 0;
        waiting_.assign(1, {startX, startY});
        seen_[static_cast<std::size_t>(startY) * width + startX] = 1;
        while (!waiting_.empty()) {
            const auto [x, y] = waiting_.back();
            waiting_.pop_back();
            ++area;
            left = std::min(left, x);
            right = std::max(right, x);
            top = std::min(top, y);
            bottom = std::max(bottom, y);
            const auto look = [&](std::uint32_t nx, std::uint32_t ny) {
                std::uint8_t& seen = seen_[static_cast<std::size_t>(ny) * width + nx];
                if (seen == 0 && image_.at(nx, ny) < level) {
                    seen = 1;
                    waiting_.emplace_back(nx, ny);
                }
            };
            if (x > 0) { look(x - 1, y); }
            if (x + 1 < width) { look(x + 1, y); }
            if (y > 0) { look(x, y - 1); }
            if (y + 1 < height) { look(x, y + 1); }
        }
        const double across = right - left + 1.0;
        const double down = bottom - top + 1.0;
        if (across < 9.0 || down < 9.0 || across > width / 4.0 || down > height / 3.0 || across > 1.7 * down || down > 1.7 * across) {
            return std::nullopt;
        }
        const double filled = static_cast<double>(area) / (0.25 * std::numbers::pi * across * down);
        const Mark mark{.middle = {0.5 * (left + right), 0.5 * (top + bottom)}, .halfWidth = 0.5 * across, .halfHeight = 0.5 * down};
        // A disc fills it, and a ring some 0.75 of it: which it is, its greys say (`placed`).
        return filled > 0.5 && filled < 1.12 ? std::optional{mark} : std::nullopt;
    }

    GreyView image_;
    std::vector<std::uint8_t> seen_;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> waiting_;
};

/// The card around a mark, when four discs of its size are where those of a card are.
std::optional<CardSeen> around(const Mark& middle, const std::vector<Mark>& marks) {
    // Each corner is looked for in its quarter: of those as far as a corner may be, the opposite ones have the mark in their middle.
    const double expected = std::numbers::sqrt2 * 0.5 * CardShape::side / CardShape::mark * middle.across();
    std::array<std::vector<CardPoint>, 4> quarters;
    for (const Mark& mark : marks) {
        const double x = mark.middle.x - middle.middle.x;
        const double y = mark.middle.y - middle.middle.y;
        const double far = std::hypot(x, y);
        if (mark.ring || far < 0.7 * expected || far > 1.4 * expected || mark.across() < 0.7 * middle.across() || mark.across() > 1.4 * middle.across()) {
            continue;
        }
        quarters[y < 0.0 ? (x < 0.0 ? 0U : 1U) : (x < 0.0 ? 3U : 2U)].push_back(mark.middle);
    }
    std::optional<CardSeen> best;
    double least = 0.03; // of the side: how far the mark in the middle may be from where the four corners put it
    for (const CardPoint& a : quarters[0]) {
        for (const CardPoint& b : quarters[1]) {
            for (const CardPoint& c : quarters[2]) {
                for (const CardPoint& d : quarters[3]) {
                    const CardSeen seen{.kind = middle.ring ? CardKind::Still : CardKind::Carried, .marks = {a, b, c, d, middle.middle}};
                    const std::array<double, 4> sides{std::hypot(b.x - a.x, b.y - a.y), std::hypot(c.x - b.x, c.y - b.y), std::hypot(d.x - c.x, d.y - c.y), std::hypot(a.x - d.x, a.y - d.y)};
                    if (std::ranges::max(sides) > 1.5 * std::ranges::min(sides)) {
                        continue;
                    }
                    const auto plane = CardPlane::of(seen, 1.0);
                    if (!plane) {
                        continue;
                    }
                    const CardPoint found = plane->at(middle.middle);
                    if (const double off = std::hypot(found.x, found.y); off < least) {
                        least = off;
                        best = seen;
                    }
                }
            }
        }
    }
    return best;
}

Result<CardsSeen> findCards(const GreyView& image) {
    if (!image.valid()) {
        return fail(ErrorCode::InvalidArgument, "cards are looked for in an image of a valid size, with all its bytes");
    }
    CardsSeen cards;
    std::vector<Mark> marks; // each once, whatever levels show it
    MarksFound found{image};
    for (int level = 32; level <= 224; level += 16) {
        for (const Mark& rough : found.under(level)) {
            const auto mark = placed(image, rough);
            if (!mark) {
                continue;
            }
            const auto same = std::ranges::find_if(marks, [&](const Mark& known) { return std::hypot(known.middle.x - mark->middle.x, known.middle.y - mark->middle.y) < 0.25 * known.across(); });
            if (same == marks.end()) {
                marks.push_back(*mark);
            }
        }
    }
    cards.marks = marks.size();
    std::array<std::size_t, 2> seen{};
    for (const Mark& middle : marks) {
        if (const auto card = around(middle, marks)) {
            (card->kind == CardKind::Carried ? cards.carried : cards.still) = card;
            ++seen[card->kind == CardKind::Carried ? 0 : 1];
        }
    }
    if (seen[0] > 1 || seen[1] > 1) {
        cards.several = true;
        if (seen[0] > 1) { cards.carried.reset(); }
        if (seen[1] > 1) { cards.still.reset(); }
    }
    return cards;
}

} // namespace worldbolt
