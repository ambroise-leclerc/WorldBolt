// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.armguide
// Role: leads a real arm above a printed target, one short move from each new image, while a person holds a control
//       down (ADR-028). It is told of each image by the thread of the camera, and that the control is held by the page;
//       it has no thread and no timer. Each move it chooses goes through the program that moves the arm, which holds the limits.

export module worldbolt.app.armguide;

import std;
import worldbolt.core;
import worldbolt.card;
import worldbolt.arm;
import worldbolt.app.armed;
import worldbolt.app.cardwatch;
import worldbolt.app.cardguide;

export namespace worldbolt::app {

/// What the last move up or down of the run and the last to a side taught, as the camera saw them.
struct GuideTaught {
    struct Way {
        CardPoint asked;
        CardPoint went;
    };
    std::optional<Way> up{};
    std::optional<Way> side{};
};
[[nodiscard]] GuideTaught taughtBy(const std::vector<ArmMade>& made, const std::vector<CardMove>& seen) {
    GuideTaught taught;
    for (const ArmMade& move : made) {
        const auto of = std::ranges::find(seen, move.number, &CardMove::number);
        if (move.guided || of == seen.end() || !of->way) {
            continue;
        }
        const GuideTaught::Way one{{move.to.x - move.from.x, move.to.z - move.from.z}, {of->way->right, of->way->up}};
        if (move.way == "up" || move.way == "down") {
            taught.up = one;
        } else if (move.way == "plus" || move.way == "minus") {
            taught.side = one;
        }
    }
    return taught;
}
/// How the directions of the arm lie in the image, from both.
[[nodiscard]] Result<GuideDirections> directionsFrom(const GuideTaught& taught) {
    const auto& [up, side] = taught;
    if (!up || !side) {
        return fail(ErrorCode::InvalidArgument, up ? "ask one move to +X or to -X" : side ? "ask one move up or down" : "ask one move up or down and one to +X or to -X");
    }
    return GuideDirections::learnt(up->asked, up->went, side->asked, side->went);
}

/// The move that is made by holding the control while something is still to be taught: first up, or down where up is not offered, then to
/// a side. None once both were.
[[nodiscard]] std::string_view toTeach(const GuideTaught& taught, const ArmPlace& at) {
    if (taught.up && taught.side) {
        return {};
    }
    const std::array<std::string_view, 2> ids = taught.up ? std::array<std::string_view, 2>{"plus", "minus"} : std::array<std::string_view, 2>{"up", "down"};
    const auto ways = waysFrom(at);
    const auto first = std::ranges::find(ways, ids[0], &ArmWay::id);
    return first != ways.end() && first->offered ? ids[0] : ids[1];
}

/// What is known of the guide, for the screen.
struct GuideShown {
    bool held{false};              ///< The control is held, and the arm is guided.
    bool teaching{false};          ///< What is held is a move that a person asked, and no camera chose.
    bool done{false};              ///< Nothing more is asked until it is let go.
    std::optional<double> left{};  ///< Millimetres of the paper from the card to its place above the target, by the newest image.
    std::size_t moves{0};          ///< Since it was held.
    std::string said{};            ///< What the last time it was held came to.
};

class ArmGuide {
public:
    using Clock = std::chrono::steady_clock;

    /// The longest without a new image, or without both cards in one, while the control is held (ADR-028, point 13). A choice.
    static constexpr std::chrono::milliseconds unseen{250};
    /// After a move is over, before an image is believed: the arm shakes. And how long both cards have to have been at rest then.
    static constexpr std::chrono::milliseconds settling{200};
    static constexpr std::chrono::milliseconds resting{100};
    /// How far the furthest mark of a card at rest may seem to go meanwhile, in millimetres. A choice.
    static constexpr double still = 0.15;
    /// After so many moves that the program refused one behind the other, no more is asked.
    static constexpr int mostRefused = 3;

    /// `longest` is another `unseen`, for a scenario: a machine that runs many others gives images late.
    explicit ArmGuide(ArmedArm& arm, std::chrono::milliseconds longest = unseen) : arm_{arm}, unseen_{longest} {}
    ArmGuide(const ArmGuide&) = delete;
    ArmGuide& operator=(const ArmGuide&) = delete;

    /// The control begins to be held for one move that a person asks, to teach the guide. It is then said to be held as for a guide.
    [[nodiscard]] Result<void> teaches(std::string_view way) {
        const std::lock_guard lock{mutex_};
        if (auto asked = arm_.goHeld(way); !asked) {
            return asked;
        }
        held_ = teaching_ = true;
        done_ = false;
        said_.clear();
        return {};
    }

    /// The page says that the control is held, several times a second. The first time the guide begins, with what the moves before taught.
    [[nodiscard]] Result<void> holds(const Result<GuideDirections>& directions) {
        const std::lock_guard lock{mutex_};
        const Clock::time_point now = Clock::now();
        if (!held_) {
            if (!directions) {
                return std::unexpected(directions.error());
            }
            if (now - newest_ > unseen_ || now - both_ > unseen_) {
                return fail(ErrorCode::InvalidArgument, "both cards have to be seen first");
            }
            if (auto begun = arm_.hold(); !begun) {
                return begun;
            }
            held_ = true;
            teaching_ = false;
            directions_ = *directions;
            judge_.begins();
            done_ = false;
            moves_ = 0;
            refused_ = 0;
            oldest_ = Clock::duration{0};
            awaits_.reset();
            began_ = now;
            said_.clear();
            arm_.note(arm_.shown().runs, std::format("the guide begins: up is seen {:.1f} degrees from that of the card of the arm{}", directions->turned(), directions->upsideDown() ? ", upside down" : ""));
            return {};
        }
        // Here and not where images come: a camera that hangs says nothing. It guides nothing while a person teaches.
        if (!teaching_ && now - newest_ > unseen_) {
            return stops(std::format("no new image came for {} ms", unseen_.count()));
        }
        if (!teaching_ && now - both_ > unseen_) {
            return stops(std::format("both cards were not seen for {} ms: {}", unseen_.count(), amiss_));
        }
        if (auto told = arm_.hold(); !told) {
            held_ = false;
            return told;
        }
        return {};
    }

    /// The control was let go, or the page that has it was left.
    void lets() {
        const std::lock_guard lock{mutex_};
        if (!std::exchange(held_, false)) {
            return;
        }
        if (!done_ && !teaching_) {
            ends("the control was let go");
        }
        done_ = teaching_ = false;
        arm_.release();
    }

    /// An image, and when it was taken. `side` is that of the cards. Told by the thread of the camera, whether the arm is guided or not.
    void sees(const CardsSeen& cards, Clock::time_point at, double side) {
        const std::lock_guard lock{mutex_};
        if (at <= newest_) {
            return; // the same one again is no new image
        }
        newest_ = at;
        if (!cards.carried || !cards.still || cards.several) {
            amiss_ = cards.several ? "two of one kind are seen" : cards.carried ? "the target is not" : cards.still ? "the one of the arm is not" : "neither is";
            if (held_) {
                left_.reset();
            }
            seen_.clear();
            return; // for how long is looked at when the control is said to be held
        }
        both_ = at;
        seen_.push_back({at, cards});
        while (seen_.front().at < at - std::chrono::seconds{1}) {
            seen_.pop_front();
        }
        if (!held_ || teaching_) {
            return; // what was left the last time stays said
        }
        const auto left = leftToGo(cards, side, *directions_);
        if (!left) {
            static_cast<void>(stops(left.error().message));
            return;
        }
        left_ = left->far();
        const ArmedShown arm = arm_.shown();
        if (arm.is != ArmedIs::Armed || !arm.place || !arm.plans) {
            return;
        }
        const std::vector<ArmMade> made = arm_.made();
        if (awaits_ && (made.empty() || made.back().number == *awaits_)) {
            // It is armed again and no move was made: the program refused it, and said why.
            judge_.begins();
            awaits_.reset();
            if (++refused_ >= mostRefused) {
                finishes(std::format("the program that moves the arm refused {} moves: {}", refused_, arm.last));
            }
        } else if (awaits_) {
            awaits_.reset();
            refused_ = 0;
        }
        if (!rests(at, made.empty() ? began_ : std::max(began_, made.back().over + settling), side)) {
            return;
        }
        if (const auto went = judge_.looks(*left); !went) {
            static_cast<void>(stops(went.error().message));
            return;
        }
        if (done_) {
            return;
        }
        const auto way = nextMove(left->arm, {arm.place->x - arm.plans->x, arm.place->z - arm.plans->z});
        if (!way) {
            finishes("it is there: what is left is less than it can be moved by");
            return;
        }
        awaits_ = made.empty() ? 0 : made.back().number;
        const Clock::duration old = Clock::now() - at;
        if (const auto asked = arm_.goGuided(way->x, way->y, at); !asked) {
            awaits_.reset();
            finishes(asked.error().message);
            return;
        }
        oldest_ = std::max(oldest_, old);
        ++moves_;
        judge_.moves(*way, *directions_);
        arm_.note(arm.runs, std::format("from an image {:.0f} ms old, {:.2f} mm are left: X{:+.2f} Z{:+.2f} by the arm", std::chrono::duration<double, std::milli>(old).count(), left->far(), left->arm.x, left->arm.y));
    }

    [[nodiscard]] GuideShown shown() const {
        const bool live = arm_.shown().live();
        const std::lock_guard lock{mutex_};
        return {.held = held_ && live, .teaching = teaching_, .done = done_, .left = left_, .moves = moves_, .said = said_};
    }

private:
    struct Seen {
        Clock::time_point at;
        CardsSeen cards;
    };

    // What follows is called under the mutex.

    /// Whether both cards were at rest from some time before this image on, all of it after `from`.
    [[nodiscard]] bool rests(Clock::time_point at, Clock::time_point from, double side) const {
        const Seen& last = seen_.back();
        const auto carried = CardPlane::of(*last.cards.carried, side);
        const auto target = CardPlane::of(*last.cards.still, side);
        if (!carried || !target) {
            return false;
        }
        for (const Seen& one : seen_ | std::views::reverse) {
            if (one.at < from || wayOf(*carried, *last.cards.carried, *one.cards.carried).furthest > still || wayOf(*target, *last.cards.still, *one.cards.still).furthest > still) {
                return false;
            }
            if (at - one.at >= resting) {
                return true;
            }
        }
        return false;
    }

    /// Nothing more is asked while it is still held: the arm stays armed.
    void finishes(const std::string& why) {
        done_ = true;
        ends(why);
    }

    void ends(const std::string& why) {
        said_ = std::format("{} after {} move{} and {:.1f} s: {}", left_ ? std::format("{:.2f} mm left", *left_) : std::string{"what is left is not known"}, moves_, moves_ == 1 ? "" : "s", std::chrono::duration<double>(Clock::now() - began_).count(), why);
        arm_.note(arm_.shown().runs, std::format("the guide: {}; the oldest image of a move was {:.0f} ms old", said_, std::chrono::duration<double, std::milli>(oldest_).count()));
    }

    Result<void> stops(const std::string& why) {
        held_ = false;
        ends("stopped: " + why);
        arm_.stop("while a camera guides the arm: " + why);
        return fail(ErrorCode::InvalidArgument, "the arm is stopped: " + why);
    }

    ArmedArm& arm_;
    std::chrono::milliseconds unseen_;
    mutable std::mutex mutex_; ///< Of all that follows. That of the arm is taken after it, never before.
    std::optional<GuideDirections> directions_;
    GuideJudge judge_;
    std::deque<Seen> seen_;    ///< The images of the last second that showed both cards, without one between them that did not.
    Clock::time_point newest_{};
    Clock::time_point both_{}; ///< When the last image that showed both cards was taken.
    std::string amiss_;
    std::optional<double> left_;
    std::optional<std::uint64_t> awaits_; ///< The last move that was made before the one that is asked.
    int refused_{0};
    std::size_t moves_{0};
    Clock::time_point began_{};
    Clock::duration oldest_{0};
    std::string said_;
    bool held_{false};
    bool teaching_{false};
    bool done_{false};
};

} // namespace worldbolt::app
