// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.models.filter
// Role: a reference predictor that learns as the stream goes: the next pixel as a weighted sum of
//       the pixels around it in the last two frames, the same weights everywhere, fitted by least
//       squares on every frame observed so far. It has no weights file, so nothing to license.
//
//       It is what averaging the noise away gives, and what following a motion of a few pixels
//       gives: a learned model that does not do better on a stream has shown neither that it
//       predicts what the scene does, nor that its training was worth it.

export module worldbolt.models.filter;

import std;
import worldbolt.core;
import worldbolt.models;

namespace worldbolt {

/// The filter: what the pixels around a pixel in the last two frames, and a constant, each weigh in its change.
export struct PixelFilter {
    static constexpr std::size_t reach = 3;              ///< Pixels on each side of the one predicted.
    static constexpr std::size_t side = 2 * reach + 1;
    static constexpr std::size_t numbers = 2 * side * side + 1; ///< Of the last frame, of the one before, and a constant.
    static constexpr std::size_t samples = 4096;         ///< Pixels of a frame it is fitted on, spread over it; all of them in a smaller one.
};

/// A frame with its edge repeated around it, so that every pixel has its neighbours.
struct Padded {
    std::size_t stride{0};
    std::vector<float> pixels;
    explicit Padded(const Frame& frame) : stride{frame.geometry().width + 2 * PixelFilter::reach}, pixels(stride * (frame.geometry().height + 2 * PixelFilter::reach)) {
        const auto [width, height] = frame.geometry();
        const auto from = frame.pixels();
        for (std::size_t y = 0; y < height + 2 * PixelFilter::reach; ++y) {
            const std::size_t row = std::min<std::size_t>(y - std::min(y, PixelFilter::reach), height - 1);
            for (std::size_t x = 0; x < stride; ++x) {
                pixels[y * stride + x] = from[row * width + std::min<std::size_t>(x - std::min(x, PixelFilter::reach), width - 1)];
            }
        }
    }
    /// The first of the neighbours of a pixel: up and to the left of it.
    [[nodiscard]] const float* around(std::size_t x, std::size_t y) const { return pixels.data() + y * stride + x; }
};

/// Part of a frame: columns from `left` to before `right`, rows from `top` to before `bottom`.
export struct FramePart {
    std::size_t left{0};
    std::size_t top{0};
    std::size_t right{0};
    std::size_t bottom{0};
};

/// What the weights make of the pixels around each pixel of a row, from column `left` on: a change for each of `sums`.
template <std::floating_point Real>
void changeOfRow(const Padded& now, const Padded& before, std::span<const Real> weights, std::size_t left, std::size_t y, std::span<float> sums) {
    std::ranges::fill(sums, static_cast<float>(weights[PixelFilter::numbers - 1]));
    for (std::size_t number = 0; number + 1 < PixelFilter::numbers; ++number) {
        const Padded& frame = number < PixelFilter::side * PixelFilter::side ? now : before;
        const std::size_t place = number % (PixelFilter::side * PixelFilter::side);
        const float* const pixels = frame.around(left + place % PixelFilter::side, y + place / PixelFilter::side);
        const auto weight = static_cast<float>(weights[number]);
        for (std::size_t x = 0; x < sums.size(); ++x) {
            sums[x] += weight * pixels[x];
        }
    }
}

/// The frame after `now` as the filter predicts it, bounded to [0, 1]: `now` plus what its weights make of the pixels
/// around each pixel. The weights are those of the pixels of `now`, row by row, then of `before`, then the constant;
/// without them, or when the two frames are not of one size, the frame is `now`.
export template <std::floating_point Real>
[[nodiscard]] Frame filtered(const Frame& now, const Frame& before, std::span<const Real> weights) {
    Frame next = now;
    if (weights.size() != PixelFilter::numbers || before.geometry() != now.geometry()) {
        return next;
    }
    const auto [width, height] = now.geometry();
    const auto out = next.pixels();
    const Padded ofNow{now};
    const Padded ofBefore{before};
    std::vector<float> sums(width);
    for (std::size_t y = 0; y < height; ++y) {
        changeOfRow(ofNow, ofBefore, weights, 0, y, std::span{sums});
        for (std::size_t x = 0; x < width; ++x) {
            float& pixel = out[y * width + x];
            pixel = std::clamp(pixel + sums[x], 0.0F, 1.0F);
        }
    }
    return next;
}

/// The least squares that give the weights of a filter: what the frames said so far.
export class FilterFit {
public:
    /// Adds what a frame says of the two before it. Frames that are not of one size say nothing.
    void learnFrom(const Frame& previous, const Frame& last, const Frame& next, std::size_t samples = PixelFilter::samples) {
        if (previous.geometry() != next.geometry() || last.geometry() != next.geometry()) {
            return;
        }
        learnFrom(Padded{previous}, Padded{last}, last, next, {.right = next.geometry().width, .bottom = next.geometry().height}, samples);
    }

    /// The same of a part of the frames, which are of one size; the first two are given with their edges repeated.
    void learnFrom(const Padded& before, const Padded& now, const Frame& last, const Frame& next, FramePart part, std::size_t samples) {
        const std::size_t across = part.right - part.left;
        const std::size_t all = across * (part.bottom - part.top);
        if (all == 0) {
            return;
        }
        const std::size_t width = next.geometry().width;
        const std::size_t taken = std::min(all, samples);
        // Steps of about a golden part of the frame spread the pixels over it; each frame starts elsewhere.
        std::size_t stride = taken == all ? 1 : static_cast<std::size_t>(static_cast<double>(all) * 0.6180339887498949);
        while (std::gcd(stride, all) != 1) {
            ++stride;
        }
        if (products_.empty()) {
            products_.assign(PixelFilter::numbers * PixelFilter::numbers, 0.0);
            targets_.assign(PixelFilter::numbers, 0.0);
        }
        const auto from = last.pixels();
        const auto to = next.pixels();
        std::array<double, PixelFilter::numbers> row{};
        row[PixelFilter::numbers - 1] = 1.0;
        std::size_t at = static_cast<std::size_t>(frames_ * samples) % all;
        for (std::size_t i = 0; i < taken; ++i, at = (at + stride) % all) {
            const std::size_t x = part.left + at % across;
            const std::size_t y = part.top + at / across;
            std::size_t column = 0;
            for (const Padded* const frame : {&now, &before}) {
                const float* pixels = frame->around(x, y);
                for (std::size_t line = 0; line < PixelFilter::side; ++line, pixels += frame->stride) {
                    for (std::size_t beside = 0; beside < PixelFilter::side; ++beside) {
                        row[column++] = static_cast<double>(pixels[beside]);
                    }
                }
            }
            const double change = static_cast<double>(to[y * width + x]) - static_cast<double>(from[y * width + x]);
            for (std::size_t first = 0; first < PixelFilter::numbers; ++first) {
                const double value = row[first];
                double* const line = products_.data() + first * PixelFilter::numbers;
                for (std::size_t second = 0; second <= first; ++second) {
                    line[second] += value * row[second];
                }
                targets_[first] += value * change;
            }
        }
        ++frames_;
    }

    /// Keeps a part of what it was told: what is added after counts for more than what was before.
    void keep(double part) {
        for (std::vector<double>* const sums : {&products_, &targets_}) {
            std::ranges::transform(*sums, sums->begin(), [&](double sum) { return part * sum; });
        }
    }

    /// Adds what another fit was told. The sums are added in the order they are asked for.
    void add(const FilterFit& other) {
        if (other.products_.empty()) {
            return;
        }
        if (products_.empty()) {
            *this = other;
            return;
        }
        std::ranges::transform(products_, other.products_, products_.begin(), std::plus{});
        std::ranges::transform(targets_, other.targets_, targets_.begin(), std::plus{});
        frames_ += other.frames_;
    }

    /// The weights of the least squares, held towards none by a hair: where the frames do not tell two
    /// weights apart, and before they do, the prediction is nearer the last frame.
    [[nodiscard]] std::optional<std::vector<double>> solved(double least = 1e-5) const {
        if (frames_ == 0) {
            return std::nullopt;
        }
        double diagonal = 0.0;
        for (std::size_t i = 0; i < PixelFilter::numbers; ++i) {
            diagonal += products_[i * PixelFilter::numbers + i];
        }
        const double held = std::max(least * diagonal / static_cast<double>(PixelFilter::numbers), 1e-12);
        // Cholesky: the products as a triangle times itself, then two triangles solved.
        std::vector<double> triangle = products_;
        for (std::size_t i = 0; i < PixelFilter::numbers; ++i) {
            triangle[i * PixelFilter::numbers + i] += held;
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = triangle[i * PixelFilter::numbers + j];
                for (std::size_t k = 0; k < j; ++k) {
                    sum -= triangle[i * PixelFilter::numbers + k] * triangle[j * PixelFilter::numbers + k];
                }
                if (i != j) {
                    triangle[i * PixelFilter::numbers + j] = sum / triangle[j * PixelFilter::numbers + j];
                } else if (sum > 0.0) {
                    triangle[i * PixelFilter::numbers + i] = std::sqrt(sum);
                } else {
                    return std::nullopt; // lost to rounding
                }
            }
        }
        std::vector<double> solved = targets_;
        for (std::size_t i = 0; i < PixelFilter::numbers; ++i) {
            for (std::size_t k = 0; k < i; ++k) {
                solved[i] -= triangle[i * PixelFilter::numbers + k] * solved[k];
            }
            solved[i] /= triangle[i * PixelFilter::numbers + i];
        }
        for (std::size_t i = PixelFilter::numbers; i-- > 0;) {
            for (std::size_t k = i + 1; k < PixelFilter::numbers; ++k) {
                solved[i] -= triangle[k * PixelFilter::numbers + i] * solved[k];
            }
            solved[i] /= triangle[i * PixelFilter::numbers + i];
        }
        return solved;
    }

private:
    std::vector<double> products_; ///< Of each two of the numbers, summed over the pixels seen: the lower triangle.
    std::vector<double> targets_;  ///< Of each number and of the change it goes with.
    std::uint64_t frames_{0};      ///< Fitted on.
};

export /// Predicts the last frame plus a weighted sum of the `side` x `side` pixels around each pixel in
/// the last two frames, and clamps the result to [0, 1]. Needs two observations; it is persistence
/// until a third one gave it something to fit. The pixels outside a frame are those of its edge.
class FittedFilterModel final : public WorldModel {
public:
    static constexpr std::size_t numbers = PixelFilter::numbers;

    [[nodiscard]] std::string_view name() const noexcept override { return "fitted filter"; }

    [[nodiscard]] Result<void> observe(const Frame& frame) override {
        if (last_ && last_->geometry() != frame.geometry()) {
            return fail(ErrorCode::ShapeMismatch, "the geometry changed during the stream");
        }
        if (last_ && previous_) {
            fit_.learnFrom(*previous_, *last_, frame);
            if (auto solved = fit_.solved()) { // or the weights fitted before are kept
                weights_ = std::move(*solved);
            }
        }
        previous_ = std::move(last_);
        last_ = frame;
        return {};
    }

    /// Beyond one step, what is predicted is taken as observed.
    [[nodiscard]] Result<Frame> predict(std::uint32_t horizon) const override {
        if (horizon == 0) {
            return fail(ErrorCode::InvalidArgument, "the horizon of a prediction is at least 1");
        }
        if (!last_ || !previous_) {
            return fail(ErrorCode::NotReady, "a fitted filter needs two observed frames");
        }
        Frame before = *previous_;
        Frame now = *last_;
        for (std::uint32_t step = 0; step < horizon; ++step) {
            Frame next = filtered<double>(now, before, weights_);
            before = std::move(now);
            now = std::move(next);
        }
        now.setSequence(last_->sequence() + horizon);
        now.setTime(last_->time() + (last_->time() - previous_->time()) * horizon);
        return now;
    }

    void reset() noexcept override {
        last_.reset();
        previous_.reset();
        fit_ = {};
        weights_.clear();
    }

    /// What is added to the last frame: the weights of the pixels of the last frame, row by row, then of the one
    /// before, then the constant. Empty until something was fitted.
    [[nodiscard]] std::span<const double> weights() const noexcept { return weights_; }

private:
    std::optional<Frame> last_;
    std::optional<Frame> previous_;
    FilterFit fit_;
    std::vector<double> weights_;
};

/// Predicts as the fitted filter does, but goes by how the frames change now: it is fitted on the last frames, each counting for
/// `kept` of the next one, and place by place, for what moves does not move everywhere alike. The frame is cut in `places` x
/// `places`; each has the weights that fit it, held towards those of the whole frame, and between the middles of two places the
/// prediction goes from what the one gives to what the other does. A stream whose frames change as they always did is better
/// predicted by the fitted filter, which forgets nothing.
export class RecentFilterModel final : public WorldModel {
public:
    /// What a frame counts for when the next one is learned from.
    static constexpr double kept = 0.6;
    static constexpr std::size_t places = 3;
    /// What the whole frame counts for in the fit of a place, beside the place itself.
    static constexpr double held = 0.03;
    /// How far the weights applied to what was predicted are held towards none, as a part of the mean square of a pixel: a
    /// hundred times more than those applied to the last two frames, which a few frames leave free to go astray when they
    /// are applied again and again.
    static constexpr double heldFurther = 1e-3;
    static constexpr std::size_t samples = 1024; ///< Pixels of a place it is fitted on, at each frame.

    [[nodiscard]] std::string_view name() const noexcept override { return "recent filter"; }

    [[nodiscard]] Result<void> observe(const Frame& frame) override {
        if (last_ && last_->geometry() != frame.geometry()) {
            return fail(ErrorCode::ShapeMismatch, "the geometry changed during the stream");
        }
        if (last_ && previous_) {
            learnFrom(frame);
        }
        previous_ = std::move(last_);
        last_ = frame;
        return {};
    }

    /// Beyond one step, what is predicted is taken as observed.
    [[nodiscard]] Result<Frame> predict(std::uint32_t horizon) const override {
        if (horizon == 0) {
            return fail(ErrorCode::InvalidArgument, "the horizon of a prediction is at least 1");
        }
        if (!last_ || !previous_) {
            return fail(ErrorCode::NotReady, "a fitted filter needs two observed frames");
        }
        Frame before = *previous_;
        Frame now = *last_;
        for (std::uint32_t step = 0; step < horizon; ++step) {
            Frame next = filteredByPlaces(now, before, step == 0 ? weights_ : further_);
            before = std::move(now);
            now = std::move(next);
        }
        now.setSequence(last_->sequence() + horizon);
        now.setTime(last_->time() + (last_->time() - previous_->time()) * horizon);
        return now;
    }

    void reset() noexcept override {
        last_.reset();
        previous_.reset();
        fits_ = {};
        weights_ = {};
        further_ = {};
    }

    /// What is added to the last frame in a place, counted row by row, as `FittedFilterModel::weights`. Empty until something was fitted.
    [[nodiscard]] std::span<const double> weights(std::size_t place) const { return weights_.at(place); }

private:
    void learnFrom(const Frame& next) {
        const auto [width, height] = next.geometry();
        const Padded before{*previous_};
        const Padded now{*last_};
        FilterFit whole;
        for (std::size_t place = 0; place < fits_.size(); ++place) {
            const std::size_t column = place % places;
            const std::size_t row = place / places;
            fits_[place].keep(kept);
            fits_[place].learnFrom(before, now, *last_, next,
                                   {.left = column * width / places, .top = row * height / places, .right = (column + 1) * width / places, .bottom = (row + 1) * height / places}, samples);
            whole.add(fits_[place]);
        }
        whole.keep(held);
        for (std::size_t place = 0; place < fits_.size(); ++place) {
            FilterFit both = fits_[place];
            both.add(whole);
            if (auto solved = both.solved()) { // or the weights fitted before are kept
                weights_[place] = std::move(*solved);
            }
            if (auto solved = both.solved(heldFurther)) {
                further_[place] = std::move(*solved);
            }
        }
    }

    /// How much each place counts for at each of `length` pixels along a side: all at its middle, nothing at that of the next.
    [[nodiscard]] static std::array<std::vector<float>, places> sharesAlong(std::size_t length) {
        std::array<std::vector<float>, places> shares;
        shares.fill(std::vector<float>(length, 0.0F));
        for (std::size_t at = 0; at < length; ++at) {
            const double from = std::clamp((static_cast<double>(at) + 0.5) * static_cast<double>(places) / static_cast<double>(length) - 0.5, 0.0, static_cast<double>(places - 1));
            const std::size_t first = std::min(static_cast<std::size_t>(from), places - 2);
            const auto second = static_cast<float>(from - static_cast<double>(first));
            shares[first][at] = 1.0F - second;
            shares[first + 1][at] = second;
        }
        return shares;
    }

    [[nodiscard]] Frame filteredByPlaces(const Frame& now, const Frame& before, const std::array<std::vector<double>, places * places>& weights) const {
        Frame next = now;
        if (weights.front().empty()) {
            return next;
        }
        const auto [width, height] = now.geometry();
        const Padded ofNow{now};
        const Padded ofBefore{before};
        const auto across = sharesAlong(width);
        const auto down = sharesAlong(height);
        std::vector<float> change(width);
        std::vector<float> sums(width);
        const auto out = next.pixels();
        for (std::size_t y = 0; y < height; ++y) {
            std::ranges::fill(change, 0.0F);
            for (std::size_t place = 0; place < weights.size(); ++place) {
                const float ofRow = down[place / places][y];
                if (ofRow == 0.0F) {
                    continue;
                }
                const std::vector<float>& share = across[place % places];
                const auto counts = [](float part) { return part != 0.0F; };
                const auto left = static_cast<std::size_t>(std::ranges::find_if(share, counts) - share.begin());
                const std::size_t right = width - static_cast<std::size_t>(std::ranges::find_if(share | std::views::reverse, counts) - share.rbegin());
                if (left >= right) {
                    continue;
                }
                changeOfRow(ofNow, ofBefore, std::span<const double>{weights[place]}, left, y, std::span{sums}.first(right - left));
                for (std::size_t x = left; x < right; ++x) {
                    change[x] += ofRow * share[x] * sums[x - left];
                }
            }
            for (std::size_t x = 0; x < width; ++x) {
                float& pixel = out[y * width + x];
                pixel = std::clamp(pixel + change[x], 0.0F, 1.0F);
            }
        }
        return next;
    }

    std::optional<Frame> last_;
    std::optional<Frame> previous_;
    std::array<FilterFit, places * places> fits_;
    std::array<std::vector<double>, places * places> weights_; ///< For the frame that follows the last two.
    std::array<std::vector<double>, places * places> further_; ///< For those after it, each from two of which one at least was predicted.
};

} // namespace worldbolt
