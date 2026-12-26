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
    const Padded of[2]{Padded{now}, Padded{before}};
    std::vector<float> sums(width);
    for (std::size_t y = 0; y < height; ++y) {
        std::ranges::fill(sums, static_cast<float>(weights[PixelFilter::numbers - 1]));
        for (std::size_t number = 0; number + 1 < PixelFilter::numbers; ++number) {
            const Padded& frame = of[number / (PixelFilter::side * PixelFilter::side)];
            const std::size_t place = number % (PixelFilter::side * PixelFilter::side);
            const float* const pixels = frame.around(place % PixelFilter::side, y + place / PixelFilter::side);
            const auto weight = static_cast<float>(weights[number]);
            for (std::size_t x = 0; x < width; ++x) {
                sums[x] += weight * pixels[x];
            }
        }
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
        const auto [width, height] = next.geometry();
        const std::size_t all = static_cast<std::size_t>(width) * height;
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
        const Padded now{last};
        const Padded before{previous};
        const auto from = last.pixels();
        const auto to = next.pixels();
        std::array<double, PixelFilter::numbers> row{};
        row[PixelFilter::numbers - 1] = 1.0;
        std::size_t at = static_cast<std::size_t>(frames_ * samples) % all;
        for (std::size_t i = 0; i < taken; ++i, at = (at + stride) % all) {
            const std::size_t x = at % width;
            const std::size_t y = at / width;
            std::size_t column = 0;
            for (const Padded* const frame : {&now, &before}) {
                const float* pixels = frame->around(x, y);
                for (std::size_t line = 0; line < PixelFilter::side; ++line, pixels += frame->stride) {
                    for (std::size_t across = 0; across < PixelFilter::side; ++across) {
                        row[column++] = static_cast<double>(pixels[across]);
                    }
                }
            }
            const double change = static_cast<double>(to[at]) - static_cast<double>(from[at]);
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
    [[nodiscard]] std::optional<std::vector<double>> solved() const {
        if (frames_ == 0) {
            return std::nullopt;
        }
        double diagonal = 0.0;
        for (std::size_t i = 0; i < PixelFilter::numbers; ++i) {
            diagonal += products_[i * PixelFilter::numbers + i];
        }
        const double held = std::max(1e-5 * diagonal / static_cast<double>(PixelFilter::numbers), 1e-12);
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

} // namespace worldbolt
