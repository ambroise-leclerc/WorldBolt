// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.cardwatch
// Role: a camera that watches two printed cards beside a real arm, and tells of each move how far it saw the
//       carried one go (ADR-027). It looks all the time, so that where the card was is known when a person asks
//       for a move: nothing waits for it. It reads what the arm did and commands nothing; no image is kept but
//       the newest, which the window shows. Who guides the arm (ADR-028) is told what each image showed.

export module worldbolt.app.cardwatch;

import std;
import worldbolt.core;
import worldbolt.sources.camera;
import worldbolt.card;
import worldbolt.app.card;
import worldbolt.app.armed;

export namespace worldbolt::app {

/// What the camera saw of one move.
struct CardMove {
    std::uint64_t number{0};     ///< That of the move, `ArmMade::number`.
    std::optional<CardWay> way{}; ///< Nothing when it was not measured, and then `amiss` says why.
    std::string amiss{};
};

/// The newest image, as greys from 0 to 1.
struct CardImage {
    FrameGeometry geometry{};
    std::vector<float> greys{};
    CardsSeen cards{};
    std::uint64_t number{0};
};

struct CardWatchShown {
    std::string camera;       ///< As it names itself, or its device before it is open.
    std::string amiss{};      ///< Why it gives no image, or nothing.
    bool measuring{false};    ///< A move is over, and what the camera saw of it is not told yet.
    std::shared_ptr<const CardImage> image{};
    std::vector<CardMove> moves{}; ///< Those of the run, in their order.

    [[nodiscard]] bool both() const noexcept { return image && image->cards.carried && image->cards.still; }
};

class CardWatch {
public:
    using Clock = std::chrono::steady_clock;
    using Opens = std::function<Result<std::shared_ptr<CameraDevice>>()>;
    /// Told of each image, by the thread of the camera: what it shows, when it was taken, and the side of the cards.
    using Sees = std::function<void(const CardsSeen&, Clock::time_point, double)>;

    /// How long the cards are looked at before a move, and after it.
    static constexpr std::chrono::milliseconds looking{1000};
    /// After a move is said to be over, before they are: the arm shakes. A choice, not a measure.
    static constexpr std::chrono::milliseconds settling{200};
    /// The longest a move that is over is waited for: a camera that gives nothing holds up nobody.
    static constexpr std::chrono::milliseconds longest{3000};
    /// How much of it is left to the thread of the camera, which knows better why nothing came, before another says that it did not answer.
    static constexpr std::chrono::milliseconds answering{500};
    /// How much larger or smaller the card may look after a move: beyond, it came nearer or went further, and its way is not across the image. A choice.
    static constexpr double sameSize = 0.005;

    /// The most the card may spread, in millimetres, in a second it should be at rest in. A choice: 0.014 was measured at rest (ADR-027).
    static constexpr double atRest = 0.05;

    /// The longest without an image, in seconds, in either second, from its beginning to its end: what a card did meanwhile was not seen. A choice.
    static constexpr double longestGap = 0.25;

    /// The fewest images before a move, and after it. A choice: at 30 images a second, a sixth of them.
    static constexpr std::size_t fewest = 5;

    /// `gap` is another `longestGap`, for a scenario: a machine that runs many others gives images late.
    /// `side` is that of the cards, as a person measured it on the paper. The camera is opened at once, and again when it is lost.
    CardWatch(std::string device, double side, Opens opens, ArmedArm& arm, double gap = longestGap, Sees sees = {}) : gap_{gap}, side_{side}, opens_{std::move(opens)}, sees_{std::move(sees)}, arm_{arm} {
        shown_.camera = std::move(device);
        thread_ = std::jthread{[this](const std::stop_token& stop) { watch(stop); }};
    }
    CardWatch(const CardWatch&) = delete;
    CardWatch& operator=(const CardWatch&) = delete;
    /// An image that is waited for comes first: that wait is bounded by the camera. A move that was not measured by then is said to be so.
    ~CardWatch() {
        thread_.request_stop();
        thread_.join();
        for (const ArmMade& move : arm_.made()) {
            tell(move, {.number = move.number, .way = {}, .amiss = "the camera was let go of before"});
        }
    }

    /// What is known now. A camera that hangs holds its thread, which then cannot say so: whoever asks after the longest wait has it said in the record.
    [[nodiscard]] CardWatchShown shown() const {
        const std::vector<ArmMade> made = arm_.made();
        const Clock::time_point asked = Clock::now();
        for (const ArmMade& move : made) {
            if (asked - move.over >= longest) {
                tell(move, {.number = move.number, .way = {}, .amiss = std::format("the camera did not answer in {} s", std::chrono::duration_cast<std::chrono::seconds>(longest).count())});
            }
        }
        const std::lock_guard lock{mutex_};
        CardWatchShown now = shown_;
        std::erase_if(now.moves, [&](const CardMove& move) { return std::ranges::none_of(made, [&](const ArmMade& of) { return of.number == move.number; }); });
        now.measuring = std::ranges::any_of(made, [&](const ArmMade& move) {
            return !move.guided && asked - move.over < longest && std::ranges::none_of(now.moves, [&](const CardMove& of) { return of.number == move.number; });
        });
        return now;
    }

private:
    struct Seen {
        Clock::time_point at;
        CardsSeen cards;
    };

    void watch(const std::stop_token& stop) {
        std::shared_ptr<CameraDevice> camera;
        std::mutex sleeping;
        std::condition_variable_any woken;
        while (!stop.stop_requested()) {
            if (!camera) {
                if (auto opened = opens_(); opened) {
                    camera = *std::move(opened);
                    const std::lock_guard lock{mutex_};
                    shown_.camera = camera->format().name;
                    shown_.amiss.clear();
                } else {
                    lost(opened.error().message);
                    std::unique_lock lock{sleeping};
                    woken.wait_for(lock, stop, std::chrono::milliseconds{500}, [] { return false; });
                }
                measure();
                continue;
            }
            if (const auto taken = look(*camera); !taken) {
                lost(taken.error().message);
                camera.reset();
            }
            measure();
        }
    }

    void lost(const std::string& why) {
        const std::lock_guard lock{mutex_};
        shown_.amiss = why;
        shown_.image.reset();
    }

    [[nodiscard]] Result<void> look(CameraDevice& camera) {
        const auto image = camera.newest();
        if (!image) {
            return std::unexpected(image.error());
        }
        const CameraFormat& format = camera.format();
        const GreyView view{.bytes = image->bytes, .geometry = format.geometry, .bytesPerRow = format.bytesPerRow, .step = 2};
        auto cards = findCards(view);
        if (!cards) {
            return std::unexpected(cards.error());
        }
        auto now = std::make_shared<CardImage>(CardImage{.geometry = format.geometry, .greys = {}, .cards = *cards, .number = ++images_});
        now->greys.reserve(std::size_t{format.geometry.width} * format.geometry.height);
        for (std::uint32_t y = 0; y < format.geometry.height; ++y) {
            for (std::uint32_t x = 0; x < format.geometry.width; ++x) {
                now->greys.push_back(static_cast<float>(view.at(x, y)) / 255.0F);
            }
        }
        const Clock::time_point at{std::chrono::duration_cast<Clock::duration>(image->time)};
        if (sees_) {
            sees_(*cards, at, side_);
        }
        seen_.push_back({at, *std::move(cards)});
        while (seen_.front().at < at - remembered) {
            seen_.pop_front();
        }
        const std::lock_guard lock{mutex_};
        shown_.image = std::move(now);
        return {};
    }

    /// Tells what was seen of each move that is over, once the time after it was looked at, or none came of it.
    void measure() {
        const std::vector<ArmMade> made = arm_.made();
        {
            // What was seen of a run goes when another is begun.
            const std::lock_guard lock{mutex_};
            std::erase_if(shown_.moves, [&](const CardMove& move) { return std::ranges::none_of(made, [&](const ArmMade& of) { return of.number == move.number; }); });
        }
        for (const ArmMade& move : made) {
            if (const std::lock_guard lock{mutex_}; move.number <= told_) {
                continue;
            }
            if (move.guided) {
                tell(move, {.number = move.number});
                continue;
            }
            const Clock::time_point end = move.over + settling + looking;
            if ((seen_.empty() || seen_.back().at < end) && Clock::now() - move.over < longest - answering) {
                return;
            }
            tell(move, wayOfMove(move));
        }
    }

    /// Keeps what was seen of a move, once.
    void tell(const ArmMade& move, CardMove found) const {
        const std::lock_guard lock{mutex_};
        if (move.number <= told_) {
            return;
        }
        told_ = move.number;
        if (move.guided) {
            return; // the next follows too soon for a second of rest on both sides: what it came to is said by who guides
        }
        arm_.note(move.run, found.way ? std::format("the camera saw the card go {} during the move {}, which the sensors of the arm give {:.2f} mm, {:.2f} where the card is {} to be", wayInWords(*found.way), move.number, move.far(), move.cardFar(), move.supposed ? "supposed" : "said")
                                      : std::format("the camera does not measure the move {}: {}", move.number, found.amiss));
        shown_.moves.push_back(std::move(found));
    }

    [[nodiscard]] CardMove wayOfMove(const ArmMade& move) const {
        CardMove found{.number = move.number};
        const auto during = [&](Clock::time_point from, Clock::time_point to) {
            std::vector<CardsAt> cards;
            Clock::time_point last = from;
            Clock::duration gap{0};
            for (const Seen& seen : seen_) {
                if (seen.at >= from && seen.at <= to) {
                    cards.push_back({std::chrono::duration<double>(seen.at - from).count(), seen.cards});
                    gap = std::max(gap, seen.at - last);
                    last = seen.at;
                }
            }
            auto measure = measureOf(cards, side_, std::chrono::duration<double>(to - from).count());
            if (const double unseen = std::chrono::duration<double>(std::max(gap, to - last)).count(); measure && unseen > gap_) {
                measure = fail(ErrorCode::InvalidArgument, std::format("no image came for {:.2f} s of the second: the card may have moved unseen", unseen));
            }
            return measure;
        };
        const auto before = during(move.asked - looking, move.asked);
        const auto after = during(move.over + settling, move.over + settling + looking);
        if (!before || !after) {
            found.amiss = std::format("{} it, {}", before ? "after" : "before", (before ? after : before).error().message);
            return found;
        }
        if (const std::size_t used = std::min(before->used, after->used); used < fewest) {
            found.amiss = std::format("only {} images were taken {} it", used, before->used < after->used ? "before" : "after");
            return found;
        }
        for (const auto& [when, one] : {std::pair{"before", &*before}, std::pair{"after", &*after}}) {
            if (one->spread > atRest) {
                found.amiss = std::format("the card still moved in the second {} it: {:.2f} mm of spread", when, one->spread);
                return found;
            }
        }
        const auto carried = CardPlane::of(before->carried, side_);
        const auto still = CardPlane::of(before->still, side_);
        if (!carried || !still) {
            found.amiss = (carried ? still : carried).error().message;
            return found;
        }
        if (const CardWay stood = wayOf(*still, before->still, after->still); stood.furthest > cardStillMillimetres) {
            found.amiss = std::format("the still card seems to have gone {:.2f} mm: the camera or the table moved", stood.furthest);
            return found;
        }
        const CardWay way = wayOf(*carried, before->carried, after->carried);
        if (std::abs(way.larger - 1.0) > sameSize) {
            found.amiss = std::format("the card looks {:.1f} % {}: it went {} the camera, which does not measure that", 100.0 * std::abs(way.larger - 1.0), way.larger > 1.0 ? "larger" : "smaller",
                                      way.larger > 1.0 ? "towards" : "away from");
            return found;
        }
        found.way = way;
        return found;
    }

    /// More than the longest a move may take, with what is looked at before and after it.
    static constexpr std::chrono::seconds remembered{10};

    double gap_;
    double side_;
    Opens opens_;
    Sees sees_;
    ArmedArm& arm_;
    std::deque<Seen> seen_;   ///< Of the thread alone, as the one that follows.
    std::uint64_t images_{0};
    mutable std::mutex mutex_;
    mutable std::uint64_t told_{0};   ///< The last move that something was said of. Under the mutex.
    mutable CardWatchShown shown_;    ///< Under the mutex.
    std::jthread thread_;     ///< Last: it is joined before what it uses goes.
};

} // namespace worldbolt::app
