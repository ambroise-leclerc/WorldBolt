// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.cardguide
// Role: what guides a real arm to a printed target (ADR-028): how the directions of the arm lie in the image of a
//       camera, learned from two moves, and which move brings the card it carries above the target. It computes only:
//       it reaches no arm and no camera, and what it finds is held by the limits of the program that moves the arm.

export module worldbolt.app.cardguide;

import std;
import worldbolt.core;
import worldbolt.card;

export namespace worldbolt::app {

/// The figures of ADR-028. Choices, made before any trial, and not measures. Millimetres and degrees.
struct GuideLimits {
    static constexpr double above = 50.0;    ///< Where the arm is led: its card that far above the target, from middle to middle.
    static constexpr double nearest = 42.0;  ///< The two cards nearer than this: the arm is stopped.
    static constexpr double longest = 4.0;   ///< Of a guided move. The program takes 5, counted from the sensors too, which may be 1 mm from where the arm plans.
    static constexpr double shortest = 2.01; ///< It takes none under 2, from either; what is written of a place has two decimals.
    static constexpr double sameSize = 0.02; ///< How much larger one card may look than the other, of 1: beyond, they are not in one plane.
    static constexpr double lengthOff = 0.15; ///< How far from what was asked the way seen of a move that teaches may be, of 1.
    static constexpr double squareOff = 10.0; ///< How far from a right angle the two directions may be.
    static constexpr double turned = 20.0;   ///< How far the up of the arm may be from that of the card it carries, or from its down when the camera is upside down.
    static constexpr double aside = 1.5;     ///< How far from where the image said that it would a move may end.
};

/// How the directions of the arm lie in the image, counted from the card it carries: a camera that is turned turns both, and changes nothing. In the plane of that card, a way of the arm is (X, Z) and one that is seen is (right, up), in millimetres.
class GuideDirections {
public:
    /// From two moves, one up and one to the side: what was asked of the arm, and how its card was seen to go.
    [[nodiscard]] static Result<GuideDirections> learnt(const CardPoint& upAsked, const CardPoint& upSeen, const CardPoint& sideAsked, const CardPoint& sideSeen) {
        for (const auto& [name, asked, seen] : {std::tuple{"up", upAsked, upSeen}, std::tuple{"to the side", sideAsked, sideSeen}}) {
            const double far = std::hypot(asked.x, asked.y);
            const double way = std::hypot(seen.x, seen.y);
            if (!std::isfinite(far) || !std::isfinite(way) || !(far > 0.0) || !(std::abs(way / far - 1.0) <= GuideLimits::lengthOff)) {
                return fail(ErrorCode::InvalidArgument, std::format("the move {} was seen to be of {:.2f} mm, and {:.2f} were asked: more than {:.0f} % apart", name, way, far, 100.0 * GuideLimits::lengthOff));
            }
        }
        const double square = sideAsked.x * upAsked.y - sideAsked.y * upAsked.x;
        if (!(std::abs(square) > 0.5 * std::hypot(upAsked.x, upAsked.y) * std::hypot(sideAsked.x, sideAsked.y))) {
            return fail(ErrorCode::InvalidArgument, "the two moves are not one up and one to the side");
        }
        // seen = m * asked, for both moves.
        GuideDirections found;
        found.m_ = {(sideSeen.x * upAsked.y - upSeen.x * sideAsked.y) / square, (upSeen.x * sideAsked.x - sideSeen.x * upAsked.x) / square,
                    (sideSeen.y * upAsked.y - upSeen.y * sideAsked.y) / square, (upSeen.y * sideAsked.x - sideSeen.y * upAsked.x) / square};
        const CardPoint up = found.seenOf({0.0, 1.0});
        const CardPoint side = found.seenOf({1.0, 0.0});
        constexpr double degrees = 180.0 / std::numbers::pi;
        const double between = std::atan2(std::abs(side.x * up.y - side.y * up.x), side.x * up.x + side.y * up.y) * degrees;
        if (!(std::abs(between - 90.0) <= GuideLimits::squareOff)) {
            return fail(ErrorCode::InvalidArgument, std::format("up and to the side are seen {:.0f} degrees apart, and not at a right angle", between));
        }
        // Against the clock, from the nearest of the up and the down of the card.
        found.upsideDown_ = up.y < 0.0;
        found.turned_ = found.upsideDown_ ? std::atan2(up.x, -up.y) * degrees : std::atan2(-up.x, up.y) * degrees;
        if (!(std::abs(found.turned_) <= GuideLimits::turned)) {
            return fail(ErrorCode::InvalidArgument, std::format("what the arm calls up is seen {:.0f} degrees from upright on its card, or from upside down", std::abs(found.turned_)));
        }
        return found;
    }

    [[nodiscard]] CardPoint seenOf(const CardPoint& arm) const noexcept { return {m_[0] * arm.x + m_[1] * arm.y, m_[2] * arm.x + m_[3] * arm.y}; }
    [[nodiscard]] CardPoint armOf(const CardPoint& seen) const noexcept {
        const double whole = m_[0] * m_[3] - m_[1] * m_[2];
        return {(m_[3] * seen.x - m_[1] * seen.y) / whole, (m_[0] * seen.y - m_[2] * seen.x) / whole};
    }
    [[nodiscard]] double turned() const noexcept { return turned_; }
    [[nodiscard]] bool upsideDown() const noexcept { return upsideDown_; }

private:
    GuideDirections() = default;
    std::array<double, 4> m_{1.0, 0.0, 0.0, 1.0};
    double turned_{0.0};
    bool upsideDown_{false};
};

/// What is left to go, as one image shows it.
struct GuideLeft {
    CardPoint arm{};    ///< (X, Z) of the arm, in millimetres.
    CardPoint seen{};   ///< The same way as it is seen, (right, up) in millimetres of the paper.
    double apart{0.0};  ///< From the middle of one card to that of the other.

    /// How far the card is from its place above the target, in millimetres of the paper: what is judged, since the arm may count others.
    [[nodiscard]] double far() const noexcept { return std::hypot(seen.x, seen.y); }
};

/// Where the carried card has to go to be above the target, which is the card with a ring. Fails, and the arm is to be stopped, when one is not seen or
/// two of a kind are, when they are not in one plane, or when they are too near.
[[nodiscard]] Result<GuideLeft> leftToGo(const CardsSeen& cards, double side, const GuideDirections& directions) {
    if (cards.several) {
        return fail(ErrorCode::InvalidArgument, "two cards of one kind are seen");
    }
    if (!cards.carried || !cards.still) {
        return fail(ErrorCode::InvalidArgument, cards.still ? "the card the arm carries is not seen" : cards.carried ? "the target is not seen" : "neither card is seen");
    }
    const auto plane = CardPlane::of(*cards.carried, side);
    if (!plane) {
        return std::unexpected(plane.error());
    }
    const CardWay between = wayOf(*plane, *cards.carried, *cards.still);
    if (!(std::abs(between.larger - 1.0) <= GuideLimits::sameSize)) {
        return fail(ErrorCode::InvalidArgument, std::format("the target looks {:.1f} % {} than the card of the arm: they are not at one distance from the camera", 100.0 * std::abs(between.larger - 1.0), between.larger > 1.0 ? "larger" : "smaller"));
    }
    GuideLeft left{.apart = between.far()};
    if (!(left.apart >= GuideLimits::nearest)) {
        return fail(ErrorCode::InvalidArgument, std::format("the two cards are {:.1f} mm from each other, nearer than {:.0f}", left.apart, GuideLimits::nearest));
    }
    const CardPoint up = directions.seenOf({0.0, 1.0});
    const double one = std::hypot(up.x, up.y);
    left.seen = {between.right + GuideLimits::above * up.x / one, between.up + GuideLimits::above * up.y / one};
    left.arm = directions.armOf(left.seen);
    return left;
}

/// The next move, as a way of the arm (X, Z), or nothing when what is left is less than can be made. `off` is how far its sensors are from the place it
/// plans from: the program counts the length of a move from both.
[[nodiscard]] std::optional<CardPoint> nextMove(const CardPoint& left, const CardPoint& off) {
    const double far = std::hypot(left.x, left.y);
    const auto made = [&](double length) -> std::optional<CardPoint> {
        const CardPoint way{left.x * length / far, left.y * length / far};
        return length >= GuideLimits::shortest && std::hypot(way.x - off.x, way.y - off.y) >= GuideLimits::shortest ? std::optional{way} : std::nullopt;
    };
    if (!(far >= GuideLimits::shortest)) {
        return std::nullopt;
    }
    // One whole move would leave less than can be made: two halves leave nothing.
    if (far > GuideLimits::longest && far < GuideLimits::longest + GuideLimits::shortest) {
        if (const auto half = made(0.5 * far)) {
            return half;
        }
    }
    return made(std::min(far, GuideLimits::longest));
}

/// Whether the arm does what the images said, from one to the next, the target still. It begins again when the control was let go: the target may have been moved.
class GuideJudge {
public:
    /// A new image, with the arm at rest. Fails, and the arm is to be stopped, when it is not where the last one said.
    [[nodiscard]] Result<void> looks(const GuideLeft& left) {
        if (said_) {
            if (const double aside = std::hypot(left.seen.x - said_->x, left.seen.y - said_->y); !(aside <= GuideLimits::aside)) {
                return fail(ErrorCode::InvalidArgument, std::format("the arm is {:.2f} mm from where the last image said that it would be", aside));
            }
            grew_ = moved_ && left.far() > last_ ? grew_ + 1 : moved_ ? 0 : grew_;
            if (grew_ >= 2) {
                return fail(ErrorCode::InvalidArgument, "what is left grew twice in a row");
            }
        }
        said_ = left.seen;
        last_ = left.far();
        moved_ = false;
        return {};
    }
    /// A move of the arm that is asked from the last image.
    void moves(const CardPoint& way, const GuideDirections& directions) noexcept {
        if (said_) {
            const CardPoint seen = directions.seenOf(way);
            said_ = CardPoint{said_->x - seen.x, said_->y - seen.y};
            moved_ = true;
        }
    }
    void begins() noexcept { *this = GuideJudge{}; }

private:
    std::optional<CardPoint> said_;
    double last_{0.0};
    int grew_{0};
    bool moved_{false};
};

} // namespace worldbolt::app
