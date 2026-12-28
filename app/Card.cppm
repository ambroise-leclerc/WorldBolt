// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.card
// Role: `worldbolt --measure-card DEVICE --card-side MM`: tells how far a printed card went between two
//       moments, seen by a camera, beside a second card that does not move (ADR-027). A person says when,
//       by a line in the terminal. Figures are printed; no image is kept, and nothing reaches an arm.

export module worldbolt.app.card;

import std;
import worldbolt.core;
import worldbolt.sources.camera;
import worldbolt.card;

export namespace worldbolt::app {

/// What one measure gave: the cards at rest, each mark at the mean of where the images showed it.
struct CardMeasure {
    CardSeen carried{};
    CardSeen still{.kind = CardKind::Still};
    std::size_t images{0};
    std::size_t used{0};      ///< Those that showed one card of each kind.
    double seconds{0.0};
    double spread{0.0};       ///< Millimetres: the root mean square of how far the carried card was, in one image, from its mean.
    std::optional<double> drift{}; ///< Millimetres between the two means of one second that are furthest apart; nothing when there are not two to compare.
};

/// How far the still card may seem to go before what is measured of the other is worth nothing. A choice, not a measure (ADR-027).
inline constexpr double cardStillMillimetres = 0.2;

/// What one image showed, and when, in seconds.
struct CardsAt {
    double at{0.0};
    CardsSeen cards;
};

/// What images of cards at rest tell, `seconds` being how long they were looked at. Fails when fewer than four images in five show one of each, and says what was seen instead.
[[nodiscard]] Result<CardMeasure> measureOf(std::span<const CardsAt> images, double side, double seconds) {
    CardMeasure measure;
    if (images.empty()) {
        return fail(ErrorCode::Format, "no image came in that time");
    }
    std::vector<std::pair<double, CardSeen>> carried;
    std::array<CardSeen, 2> means{};
    std::size_t noCarried = 0;
    std::size_t noStill = 0;
    std::size_t several = 0;
    std::size_t marks = 0;
    for (const auto& [at, cards] : images) {
        measure.seconds = at;
        ++measure.images;
        marks += cards.marks;
        several += cards.several ? 1U : 0U;
        noCarried += cards.carried ? 0U : 1U;
        noStill += cards.still ? 0U : 1U;
        if (cards.carried && cards.still) {
            ++measure.used;
            carried.emplace_back(at, *cards.carried);
            for (std::size_t i = 0; i < 5; ++i) {
                for (const auto& [mean, card] : {std::pair{&means[0], &*cards.carried}, std::pair{&means[1], &*cards.still}}) {
                    mean->marks[i].x += card->marks[i].x;
                    mean->marks[i].y += card->marks[i].y;
                }
            }
        }
    }
    if (measure.used * 5 < measure.images * 4) {
        return fail(ErrorCode::Format, std::format("both cards were seen in {} of {} images only: no carried card (a disc in its middle) in {}, no still one (a ring) in {}, two of a kind in {}; {:.0f} marks an image, where the two cards have 10. "
                                                   "Put both whole in the image, upright, facing the camera, in an even light",
                                                   measure.used, measure.images, noCarried, noStill, several, static_cast<double>(marks) / static_cast<double>(measure.images)));
    }
    for (CardSeen& mean : means) {
        for (CardPoint& mark : mean.marks) {
            mark = {mark.x / static_cast<double>(measure.used), mark.y / static_cast<double>(measure.used)};
        }
    }
    measure.carried.marks = means[0].marks;
    measure.still.marks = means[1].marks;
    const auto plane = CardPlane::of(measure.carried, side);
    if (!plane) {
        return std::unexpected(plane.error());
    }
    std::map<int, std::pair<CardPoint, std::size_t>> each; // one second after another
    double squares = 0.0;
    for (const auto& [when, card] : carried) {
        const CardWay way = wayOf(*plane, measure.carried, card);
        squares += way.right * way.right + way.up * way.up;
        if (const int second = static_cast<int>(when); second + 1.0 <= seconds + 1e-9) {
            auto& [sum, count] = each[second];
            sum = {sum.x + way.right, sum.y + way.up};
            ++count;
        }
    }
    measure.spread = std::sqrt(squares / static_cast<double>(measure.used));
    if (each.size() > 1) {
        measure.drift = 0.0;
    }
    for (const auto& [a, one] : each) {
        for (const auto& [b, other] : each) {
            if (a >= b) {
                continue;
            }
            measure.drift = std::max(*measure.drift, std::hypot(one.first.x / static_cast<double>(one.second) - other.first.x / static_cast<double>(other.second),
                                                               one.first.y / static_cast<double>(one.second) - other.first.y / static_cast<double>(other.second)));
        }
    }
    return measure;
}

/// Looks at both cards for a time, and tells what `measureOf` does of it.
[[nodiscard]] Result<CardMeasure> measureCards(CameraDevice& camera, double side, double seconds) {
    const CameraFormat& format = camera.format();
    std::vector<CardsAt> images;
    std::optional<Timestamp> first;
    while (images.empty() || images.back().at < seconds) {
        const auto image = camera.newest();
        if (!image) {
            return std::unexpected(image.error());
        }
        if (!first) {
            first = image->time;
        }
        auto cards = findCards({.bytes = image->bytes, .geometry = format.geometry, .bytesPerRow = format.bytesPerRow, .step = 2});
        if (!cards) {
            return std::unexpected(cards.error());
        }
        images.push_back({std::chrono::duration<double>(image->time - *first).count(), *std::move(cards)});
    }
    return measureOf(images, side, seconds);
}

/// "0.02 mm right, 3.96 mm up: 3.96 mm in all"
[[nodiscard]] std::string wayInWords(const CardWay& way) {
    return std::format("{:.2f} mm {}, {:.2f} mm {}: {:.2f} mm in all", std::abs(way.right), way.right < 0.0 ? "left" : "right", std::abs(way.up), way.up < 0.0 ? "down" : "up", way.far());
}

/// Measures where the cards are, then again each time a line comes, until `q` or the end of what comes. What each measure gave is said against the first and against the one before.
[[nodiscard]] Result<void> runCards(CameraDevice& camera, double side, double seconds, std::istream& in, std::ostream& out) {
    std::println(out, "camera      {}, {}x{}: no image is kept, and nothing is sent to an arm", camera.format().name, camera.format().geometry.width, camera.format().geometry.height);
    std::println(out, "side        {:.2f} mm between two neighbouring discs, as you measured it on the paper: every figure is in proportion to it", side);
    std::println(out, "axes        right and up are those of the carried card at its first measure. Towards the camera or away from it is not measured");
    std::println(out, "each        {:.0f} s of images, the cards at rest", seconds);
    std::optional<CardMeasure> origin;
    std::optional<CardMeasure> before;
    std::optional<CardPlane> carriedPlane;
    std::optional<CardPlane> stillPlane;
    for (int number = 1;; ++number) {
        const auto measure = measureCards(camera, side, seconds);
        std::println(out, "\n#{:<10} {:%FT%TZ}", number, std::chrono::floor<std::chrono::milliseconds>(std::chrono::system_clock::now()));
        if (!measure && measure.error().code != ErrorCode::Format) {
            return std::unexpected(measure.error());
        }
        if (!measure) {
            std::println(out, "NO MEASURE  {}", measure.error().message);
        } else {
            std::println(out, "images      {} of {} show both cards, in {:.1f} s", measure->used, measure->images, measure->seconds);
            std::println(out, "at rest     {:.3f} mm of spread from one image to another; {}", measure->spread,
                         measure->drift ? std::format("means of one second {:.3f} mm apart at most", *measure->drift) : std::string{"a drift is not known: it takes two seconds of images at least"});
            if (!origin) {
                auto carried = CardPlane::of(measure->carried, side);
                auto still = CardPlane::of(measure->still, side);
                if (!carried || !still) {
                    return std::unexpected(!carried ? carried.error() : still.error());
                }
                carriedPlane = *carried;
                stillPlane = *still;
                origin = before = *measure;
                const auto& m = measure->carried.marks;
                std::println(out, "scale       {:.2f} pixels a millimetre on the carried card", std::hypot(m[1].x - m[0].x, m[1].y - m[0].y) / side);
                std::println(out, "first       what follows is measured from here");
            } else {
                const CardWay still = wayOf(*stillPlane, origin->still, measure->still);
                std::println(out, "still card  {}; one of its marks {:.2f} mm", wayInWords(still), still.furthest);
                if (still.furthest > cardStillMillimetres) {
                    std::println(out, "NO MEASURE  the still card seems to have moved by more than {:.1f} mm: the camera, its focus, the table or the card changed. Stop, and start again", cardStillMillimetres);
                } else {
                    const CardWay whole = wayOf(*carriedPlane, origin->carried, measure->carried);
                    std::println(out, "from first  {}", wayInWords(whole));
                    std::println(out, "from last   {}", wayInWords(wayOf(*carriedPlane, before->carried, measure->carried)));
                    std::println(out, "its shape   turned by {:.2f} degrees and {:.2f} % {} than at first: a card that swings, or that goes nearer or further, is not measured well", std::abs(whole.turned), 100.0 * std::abs(whole.larger - 1.0),
                                 whole.larger < 1.0 ? "smaller" : "larger");
                    before = *measure;
                }
            }
        }
        std::print(out, "\nEnter to measure again, q then Enter to stop: ");
        out.flush();
        std::string line;
        if (!std::getline(in, line) || line == "q") {
            std::println(out, "");
            return {};
        }
    }
}

} // namespace worldbolt::app
