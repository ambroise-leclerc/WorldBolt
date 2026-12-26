// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the latents of a learned model, as a window shows them (ADR-017; roadmap, A5). A latent is
//       64 numbers: nothing of it can be seen as it is. This module follows the latents of a
//       session step by step, finds the two directions along which the mean latent of a frame
//       varies most, and draws along them: the path over time of what the encoder gives of the
//       last frame and of what the predictor gives for the frame to come, and where each patch
//       of the last frame is along the first direction.
//
// What is drawn is a projection, and says how much it holds: the part of what the mean latents
// vary by that the two directions keep. The directions are fitted once, on the first frames, and
// then kept: a path drawn along directions that moved would show their motion, not the latents'.
// Asking a model for its latents computes them again: the view costs that while it is open, and
// nothing while it is not.

export module worldbolt.app.latentview;

import std;
import worldbolt.core;
import worldbolt.models.learned;
import worldbolt.sinks;
import worldbolt.compute.tensor;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.shown;
import worldbolt.app.devices;

export namespace worldbolt::app {

/// The directions along which rows of numbers vary most, largest first, with what each holds.
struct PrincipalAxes {
    std::vector<double> centre;            ///< The mean of the rows.
    std::vector<std::vector<double>> axes; ///< Each of length one.
    std::vector<double> shares;            ///< The part of the whole variation each holds, between 0 and 1.

    /// Where a row is along each direction, from the centre.
    [[nodiscard]] std::vector<double> project(std::span<const double> row) const {
        std::vector<double> along(axes.size(), 0.0);
        for (std::size_t axis = 0; axis < axes.size(); ++axis) {
            for (std::size_t i = 0; i < centre.size() && i < row.size(); ++i) {
                along[axis] += (row[i] - centre[i]) * axes[axis][i];
            }
        }
        return along;
    }
};

/// The `count` directions along which the rows vary most: the principal components, which are
/// the directions of the covariance of the rows. A direction along which nothing varies is left
/// as zeros, with a share of zero. Fails with InvalidArgument when there
/// are fewer than two rows or when they do not all have the same length.
[[nodiscard]] Result<PrincipalAxes> principalAxes(std::span<const std::vector<double>> rows, std::size_t count = 2) {
    if (rows.size() < 2 || rows.front().empty()) {
        return fail(ErrorCode::InvalidArgument, "directions are found among two rows at least");
    }
    const std::size_t numbers = rows.front().size();
    if (std::ranges::any_of(rows, [&](const std::vector<double>& row) { return row.size() != numbers; })) {
        return fail(ErrorCode::InvalidArgument, "the rows directions are found among have one length");
    }
    PrincipalAxes found;
    found.centre.assign(numbers, 0.0);
    for (const std::vector<double>& row : rows) {
        for (std::size_t i = 0; i < numbers; ++i) {
            found.centre[i] += row[i] / static_cast<double>(rows.size());
        }
    }
    // What is brought to a diagonal: the covariance of the numbers, or, when the rows are fewer than their numbers, the
    // products of the rows with each other. The two have the same directions, which the second gives as sums of rows.
    const bool byRows = rows.size() < numbers;
    const std::size_t size = byRows ? rows.size() : numbers;
    std::vector<double> covariance(size * size, 0.0);
    if (byRows) {
        for (std::size_t i = 0; i < size; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = 0.0;
                for (std::size_t k = 0; k < numbers; ++k) {
                    sum += (rows[i][k] - found.centre[k]) * (rows[j][k] - found.centre[k]);
                }
                covariance[i * size + j] = sum / static_cast<double>(rows.size());
            }
        }
    } else {
        for (const std::vector<double>& row : rows) {
            for (std::size_t i = 0; i < size; ++i) {
                const double a = row[i] - found.centre[i];
                for (std::size_t j = 0; j <= i; ++j) {
                    covariance[i * size + j] += a * (row[j] - found.centre[j]) / static_cast<double>(rows.size());
                }
            }
        }
    }
    double whole = 0.0;
    for (std::size_t i = 0; i < size; ++i) {
        whole += covariance[i * size + i];
        for (std::size_t j = 0; j < i; ++j) {
            covariance[j * size + i] = covariance[i * size + j];
        }
    }
    // Every direction of the covariance and what it holds, by rotations that bring it, two rows at a time, to a
    // diagonal (Jacobi): it misses none, whatever the rows.
    std::vector<double> turned(size * size, 0.0);
    for (std::size_t i = 0; i < size; ++i) {
        turned[i * size + i] = 1.0;
    }
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (std::size_t i = 0; i < size; ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                off += covariance[i * size + j] * covariance[i * size + j];
            }
        }
        if (!(off > 1e-30 * whole * whole)) {
            break;
        }
        for (std::size_t p = 0; p + 1 < size; ++p) {
            for (std::size_t q = p + 1; q < size; ++q) {
                const double pq = covariance[p * size + q];
                if (pq == 0.0) {
                    continue;
                }
                const double theta = (covariance[q * size + q] - covariance[p * size + p]) / (2.0 * pq);
                const double tangent = (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double cosine = 1.0 / std::sqrt(tangent * tangent + 1.0);
                const double sine = tangent * cosine;
                for (std::size_t k = 0; k < size; ++k) {
                    const double kp = covariance[k * size + p];
                    const double kq = covariance[k * size + q];
                    covariance[k * size + p] = cosine * kp - sine * kq;
                    covariance[k * size + q] = sine * kp + cosine * kq;
                }
                for (std::size_t k = 0; k < size; ++k) {
                    const double pk = covariance[p * size + k];
                    const double qk = covariance[q * size + k];
                    covariance[p * size + k] = cosine * pk - sine * qk;
                    covariance[q * size + k] = sine * pk + cosine * qk;
                }
                for (std::size_t k = 0; k < size; ++k) {
                    const double kp = turned[k * size + p];
                    const double kq = turned[k * size + q];
                    turned[k * size + p] = cosine * kp - sine * kq;
                    turned[k * size + q] = sine * kp + cosine * kq;
                }
            }
        }
    }
    std::vector<std::size_t> order(size);
    std::ranges::iota(order, std::size_t{0});
    std::ranges::stable_sort(order, [&](std::size_t first, std::size_t second) { return covariance[first * size + first] > covariance[second * size + second]; });
    for (std::size_t axis = 0; axis < count; ++axis) {
        std::vector<double> direction(numbers, 0.0);
        double held = 0.0;
        // Beyond the numbers of a row there is no direction, and what is left of rounding is none either.
        if (axis < size && covariance[order[axis] * size + order[axis]] > 1e-12 * whole) {
            held = covariance[order[axis] * size + order[axis]];
            if (byRows) {
                for (std::size_t row = 0; row < size; ++row) {
                    for (std::size_t i = 0; i < numbers; ++i) {
                        direction[i] += turned[row * size + order[axis]] * (rows[row][i] - found.centre[i]);
                    }
                }
                const double length = std::sqrt(std::inner_product(direction.begin(), direction.end(), direction.begin(), 0.0));
                for (double& value : direction) {
                    value /= length;
                }
            } else {
                for (std::size_t i = 0; i < size; ++i) {
                    direction[i] = turned[i * size + order[axis]];
                }
            }
            // A direction is kept with its largest component positive, so that it does not turn round from one fit to the next.
            if (const auto largest = std::ranges::max_element(direction, {}, [](double value) { return std::abs(value); }); *largest < 0.0) {
                for (double& value : direction) {
                    value = -value;
                }
            }
        }
        found.axes.push_back(std::move(direction));
        found.shares.push_back(whole > 0.0 ? held / whole : 0.0);
    }
    return found;
}

/// The latents of a session as a window shows them: projected.
struct LatentsShown {
    std::size_t gathered{0}; ///< Steps whose latents were followed so far.
    std::size_t fitAfter{0}; ///< Steps after which the two directions are fitted, once.
    bool fitted{false};
    /// What each direction holds of what the mean latents varied by when they were fitted: those of
    /// the last frame and those predicted, taken together.
    std::array<double, 2> shares{};
    /// The mean latent of the last frame, step after step, along the two directions; the oldest first.
    std::vector<std::array<float, 2>> ofLast;
    /// The same for the latents predicted for the frame to come.
    std::vector<std::array<float, 2>> predicted;
    /// Where the latent of each patch of the last frame is along the first direction, the patches
    /// in the order of the rows of the frame.
    std::vector<float> patches;
    std::size_t across{0}; ///< Patches in a row of the frame.
    std::size_t latent{0}; ///< Numbers in a latent.
    std::size_t patch{0};  ///< Pixels in a side of a patch.
    /// The patch that was picked, if one was, and the path of its own latent of the last frame
    /// since it was picked, along the two directions; the oldest first.
    std::optional<std::size_t> picked;
    std::vector<std::array<float, 2>> pickedPath;
    std::string refused; ///< Why the latents of the last step could not be had. Empty: they were.
};

/// Follows the latents of a session: a sink that, while it is wanted, asks the model at each step
/// for the latents of the step it predicts from, and keeps their projection. It is asked before
/// the model observes the frame of the step, so that what it gets is what the prediction of that
/// frame was made from.
class LatentTrace final : public Sink {
public:
    /// How many steps are kept and drawn, and after how many the directions are fitted: 50 frames
    /// are two cycles of the cavity of the simulated source.
    static constexpr std::size_t stepsKept = 120;
    static constexpr std::size_t fitAfterSteps = 50;

    /// `model` must outlive the trace.
    explicit LatentTrace(const PatchPredictor& model) : model_{&model} {}

    /// Whether the latents are followed. They are not until someone looks. When someone looks
    /// again after a while, the path starts again: the steps nobody followed are a gap, and a path
    /// drawn across it would hide it.
    void want(bool wanted) noexcept {
        if (wanted && !wanted_.exchange(true)) {
            resumed_.store(true);
        } else if (!wanted) {
            wanted_.store(false);
        }
    }
    [[nodiscard]] bool wanted() const noexcept { return wanted_.load(); }

    /// Picks a patch to follow, by its place in the order of the rows of the frame, or none. Its
    /// path starts at the next step.
    void pick(std::optional<std::size_t> patch) {
        const std::lock_guard lock{mutex_};
        if (shown_.picked != patch) {
            shown_.picked = patch;
            shown_.pickedPath.clear();
        }
    }

    [[nodiscard]] Result<void> consume(const Step& step) override {
        if (!wanted_.load()) {
            return {};
        }
        const auto latents = model_->latentsOfPrediction();
        if (!latents) {
            // Before its second frame the model has no latents to give. After it, what a view cannot have is said by the
            // view and does not stop the session; the path starts again after the gap.
            if (latents.error().code != ErrorCode::NotReady) {
                const std::lock_guard lock{mutex_};
                shown_.refused = latents.error().message;
                resumed_.store(true);
            }
            return {};
        }
        const auto meanOf = [](const compute::Tensor& tensor) {
            const auto values = *tensor.floats();
            const std::size_t rows = tensor.shape()[0];
            const std::size_t columns = tensor.shape()[1];
            std::vector<double> mean(columns, 0.0);
            for (std::size_t row = 0; row < rows; ++row) {
                for (std::size_t column = 0; column < columns; ++column) {
                    mean[column] += static_cast<double>(values[row * columns + column]) / static_cast<double>(rows);
                }
            }
            return mean;
        };
        const std::lock_guard lock{mutex_};
        shown_.refused.clear();
        if (resumed_.exchange(false)) {
            means_.clear();
            shown_.ofLast.clear();
            shown_.predicted.clear();
            shown_.pickedPath.clear();
            if (!axes_) {
                shown_.gathered = 0; // the directions are fitted on steps that follow each other
            }
        }
        means_.push_back({meanOf(latents->ofLast), meanOf(latents->predicted)});
        if (means_.size() > stepsKept) {
            means_.pop_front();
        }
        ++shown_.gathered;
        shown_.fitAfter = fitAfterSteps;
        shown_.latent = latents->ofLast.shape()[1];
        shown_.patch = model_->patch();
        shown_.across = step.observed.geometry().width / model_->patch();
        if (!axes_ && means_.size() >= fitAfterSteps) {
            // Both kinds of latents are fitted together, so that their paths are drawn along the same directions.
            std::vector<std::vector<double>> rows;
            for (const auto& [ofLast, predicted] : means_) {
                rows.push_back(ofLast);
                rows.push_back(predicted);
            }
            if (auto axes = principalAxes(rows, 2); axes) {
                shown_.shares = {axes->shares[0], axes->shares[1]};
                axes_ = std::move(*axes);
                shown_.fitted = true;
            }
        }
        if (axes_) {
            shown_.ofLast.clear();
            shown_.predicted.clear();
            for (const auto& [ofLast, predicted] : means_) {
                const std::vector<double> a = axes_->project(ofLast);
                const std::vector<double> b = axes_->project(predicted);
                shown_.ofLast.push_back({static_cast<float>(a[0]), static_cast<float>(a[1])});
                shown_.predicted.push_back({static_cast<float>(b[0]), static_cast<float>(b[1])});
            }
            const auto values = *latents->ofLast.floats();
            const std::size_t rows = latents->ofLast.shape()[0];
            const std::size_t columns = latents->ofLast.shape()[1];
            shown_.patches.assign(rows, 0.0F);
            std::vector<double> row(columns);
            for (std::size_t patch = 0; patch < rows; ++patch) {
                std::ranges::copy(values.subspan(patch * columns, columns), row.begin());
                const std::vector<double> along = axes_->project(row);
                shown_.patches[patch] = static_cast<float>(along[0]);
                if (shown_.picked == patch) {
                    shown_.pickedPath.push_back({static_cast<float>(along[0]), static_cast<float>(along[1])});
                    if (shown_.pickedPath.size() > stepsKept) {
                        shown_.pickedPath.erase(shown_.pickedPath.begin());
                    }
                }
            }
            if (shown_.picked && *shown_.picked >= rows) {
                shown_.picked.reset(); // a patch the frame does not have
                shown_.pickedPath.clear();
            }
        }
        return {};
    }

    [[nodiscard]] Result<void> finish() override { return {}; }

    /// What the trace has to show now.
    [[nodiscard]] LatentsShown shown() const {
        const std::lock_guard lock{mutex_};
        return shown_;
    }

private:
    const PatchPredictor* model_;
    std::atomic<bool> wanted_{false};
    std::atomic<bool> resumed_{false}; ///< Someone looks again: the path starts again at the next step.
    mutable std::mutex mutex_;
    std::deque<std::pair<std::vector<double>, std::vector<double>>> means_; ///< Of the last frame and of the prediction, step after step.
    std::optional<PrincipalAxes> axes_;
    LatentsShown shown_;
};

/// The colours of the view of the latents, as a word reads: opacity, red, green, blue.
struct LatentColours {
    static constexpr std::uint32_t ofLast = 0xFF58A6FFU;    ///< What the encoder gives of the last frame: blue.
    static constexpr std::uint32_t predicted = 0xFFF2CC60U; ///< What the predictor gives for the frame to come: amber.
    static constexpr std::uint32_t frame = 0xFF3C4B5AU;     ///< The frame of a plot, and its two directions.
    static constexpr std::uint32_t newest = 0xFFFFFFFFU;    ///< The last step of a path.
    static constexpr std::uint32_t nothing = 0xFF1B2330U;   ///< A patch at the middle of the first direction.
    static constexpr std::uint32_t picked = 0xFF56D364U;    ///< The patch that was picked, and the path of its latent: green.
};

/// Where the two parts of the view of the latents are in an area: the square of the paths, to the
/// left, and the squares of the patches, to the right. The drawing and the pointer both go by it.
struct LatentLayout {
    bool drawn{false}; ///< The area is large enough and the directions are fitted.
    float plotLeft{0.0F};
    float plotTop{0.0F};
    float side{0.0F};  ///< Of the square of the paths.
    float mapLeft{0.0F};
    float mapTop{0.0F};
    float cell{0.0F};  ///< The side of the square of a patch.
    std::size_t down{0}; ///< Rows of patches.
};

[[nodiscard]] LatentLayout layoutOf(Area where, const LatentsShown& latents) {
    LatentLayout layout;
    if (where.width < 260.0F || where.height < 180.0F || !latents.fitted) {
        return layout;
    }
    layout.drawn = true;
    const float pad = 14.0F;
    const float top = where.y + 30.0F;
    const float bottom = where.y + where.height - 28.0F;
    layout.side = std::min(bottom - top, 0.5F * (where.width - 3.0F * pad));
    layout.plotLeft = where.x + pad;
    layout.plotTop = 0.5F * (top + bottom) - 0.5F * layout.side;
    if (latents.across > 0 && !latents.patches.empty()) {
        layout.down = latents.patches.size() / latents.across;
        layout.mapLeft = layout.plotLeft + layout.side + pad;
        const float mapSide = std::min(layout.side, where.x + where.width - pad - layout.mapLeft);
        layout.cell = mapSide / static_cast<float>(std::max(latents.across, layout.down));
        layout.mapTop = 0.5F * (top + bottom) - 0.5F * layout.cell * static_cast<float>(layout.down);
    }
    return layout;
}

/// The patch whose square is at a point of the view of the latents, or none.
[[nodiscard]] std::optional<std::size_t> patchAt(Area where, const LatentsShown& latents, float x, float y) {
    const LatentLayout layout = layoutOf(where, latents);
    if (!layout.drawn || layout.down == 0 || !(layout.cell > 0.0F) || x < layout.mapLeft || y < layout.mapTop) {
        return std::nullopt;
    }
    const auto column = static_cast<std::size_t>((x - layout.mapLeft) / layout.cell);
    const auto row = static_cast<std::size_t>((y - layout.mapTop) / layout.cell);
    if (column >= latents.across || row >= layout.down) {
        return std::nullopt;
    }
    return row * latents.across + column;
}

/// A colour between two, as a word reads.
[[nodiscard]] constexpr std::uint32_t between(std::uint32_t from, std::uint32_t to, float part) noexcept {
    std::uint32_t mixed = 0;
    for (int shift = 0; shift < 32; shift += 8) {
        const auto a = static_cast<float>((from >> shift) & 0xFFU);
        const auto b = static_cast<float>((to >> shift) & 0xFFU);
        mixed |= static_cast<std::uint32_t>(a + (b - a) * part + 0.5F) << shift;
    }
    return mixed;
}

/// The latents in `where`. To the left, the two paths of the mean latents over the steps kept,
/// along the two directions, the first across and the second up, at one scale: the largest
/// distance from the centre reaches the edge of the plot. To the right, the patches of the last
/// frame as squares, each coloured by where its latent is along the first direction: towards the
/// colour of the prediction on one side, of the last frame on the other, and dark at the middle.
[[nodiscard]] DeviceDrawing drawLatents(Area where, const LatentsShown& latents) {
    using Shape = compute::VulkanBackend::Shape;
    DeviceDrawing drawing;
    if (where.width <= 0.0F || where.height <= 0.0F) {
        return drawing;
    }
    std::vector<Shape>& shapes = drawing.shapes;
    const auto words = [&](std::string text, float left, float top, float right, float bottom, CaptionPlace place) {
        drawing.captions.push_back({.text = std::move(text),
                                    .x = static_cast<double>((left - where.x) / where.width),
                                    .y = static_cast<double>((top - where.y) / where.height),
                                    .width = static_cast<double>((right - left) / where.width),
                                    .height = static_cast<double>((bottom - top) / where.height),
                                    .place = place});
    };
    shapes.push_back({.x0 = where.x, .y0 = where.y, .x1 = where.x + where.width, .y1 = where.y + where.height, .radius = 10.0F, .colour = DeviceColours::backdrop});
    if (where.width < 260.0F || where.height < 180.0F) {
        words("this view is too small for the latents: enlarge it", where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F, where.y + where.height - 8.0F,
              CaptionPlace::Inside);
        return drawing;
    }
    if (!latents.refused.empty()) {
        words(std::format("the latents of the last step could not be had: {}. The session goes on without them", latents.refused), where.x + 8.0F, where.y + 8.0F,
              where.x + where.width - 8.0F, where.y + where.height - 8.0F, CaptionPlace::Inside);
        return drawing;
    }
    if (!latents.fitted) {
        words(latents.gathered == 0 ? std::string{"no latents yet: the model has to observe two frames"}
                                    : std::format("{} of the {} steps after which the two directions are fitted", latents.gathered, latents.fitAfter),
              where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F, where.y + where.height - 8.0F, CaptionPlace::Inside);
        return drawing;
    }
    // The plot of the paths is a square, to the left; the map of the patches a square, to the right.
    const LatentLayout layout = layoutOf(where, latents);
    const float side = layout.side;
    const float plotLeft = layout.plotLeft;
    const float plotTop = layout.plotTop;
    const float centreX = plotLeft + 0.5F * side;
    const float centreY = plotTop + 0.5F * side;
    shapes.push_back({.x0 = plotLeft, .y0 = plotTop, .x1 = plotLeft + side, .y1 = plotTop + side, .radius = 4.0F, .outline = 1.2F, .colour = LatentColours::frame});
    shapes.push_back({.kind = Shape::Kind::Line, .x0 = plotLeft, .y0 = centreY, .x1 = plotLeft + side, .y1 = centreY, .radius = 0.5F, .colour = LatentColours::frame});
    shapes.push_back({.kind = Shape::Kind::Line, .x0 = centreX, .y0 = plotTop, .x1 = centreX, .y1 = plotTop + side, .radius = 0.5F, .colour = LatentColours::frame});
    // The latent of one patch is far from the mean of them all: its path is drawn about its own middle, so that how
    // it moves can be set beside how the mean moves, at one scale.
    std::vector<std::array<float, 2>> pickedPath = latents.pickedPath;
    if (!pickedPath.empty()) {
        std::array<float, 2> middle{};
        for (const auto& point : pickedPath) {
            middle[0] += point[0] / static_cast<float>(pickedPath.size());
            middle[1] += point[1] / static_cast<float>(pickedPath.size());
        }
        for (auto& point : pickedPath) {
            point = {point[0] - middle[0], point[1] - middle[1]};
        }
    }
    float farthest = 0.0F;
    const std::vector<std::array<float, 2>>& aboutItsMiddle = pickedPath;
    for (const auto* path : {&latents.ofLast, &latents.predicted, &aboutItsMiddle}) {
        for (const auto& point : *path) {
            farthest = std::max({farthest, std::abs(point[0]), std::abs(point[1])});
        }
    }
    const float scale = farthest > 0.0F ? 0.46F * side / farthest : 0.0F;
    const auto place = [&](const std::array<float, 2>& point) { return std::array<float, 2>{centreX + point[0] * scale, centreY - point[1] * scale}; };
    const auto path = [&](const std::vector<std::array<float, 2>>& points, std::uint32_t colour) {
        for (std::size_t i = 1; i < points.size(); ++i) {
            // An older step is fainter: the opacity goes from a quarter to the whole.
            const float age = static_cast<float>(i) / static_cast<float>(points.size() - 1);
            const std::uint32_t faded = (colour & 0x00FFFFFFU) | (static_cast<std::uint32_t>(64.0F + 191.0F * age) << 24);
            const auto from = place(points[i - 1]);
            const auto to = place(points[i]);
            shapes.push_back({.kind = Shape::Kind::Line, .x0 = from[0], .y0 = from[1], .x1 = to[0], .y1 = to[1], .radius = 0.9F, .colour = faded});
        }
        if (!points.empty()) {
            const auto last = place(points.back());
            shapes.push_back({.x0 = last[0] - 4.0F, .y0 = last[1] - 4.0F, .x1 = last[0] + 4.0F, .y1 = last[1] + 4.0F, .radius = 4.0F, .colour = colour});
            shapes.push_back({.x0 = last[0] - 1.6F, .y0 = last[1] - 1.6F, .x1 = last[0] + 1.6F, .y1 = last[1] + 1.6F, .radius = 1.6F, .colour = LatentColours::newest});
        }
    };
    path(latents.ofLast, LatentColours::ofLast);
    path(latents.predicted, LatentColours::predicted);
    path(pickedPath, LatentColours::picked);
    words(std::format("the mean latents of each step, of the last frame and predicted, along the two directions that hold {:.0f} % and {:.0f} % of "
                      "what the two together vary by",
                      latents.shares[0] * 100.0, latents.shares[1] * 100.0),
          plotLeft, where.y + 4.0F, plotLeft + side, plotTop - 2.0F, CaptionPlace::Foot);
    words(latents.picked ? "blue: of the last frame · amber: predicted for the next · green: the patch picked, about its own middle"
                         : "blue: of the last frame · amber: predicted for the next",
          plotLeft, plotTop + side + 2.0F, plotLeft + side, where.y + where.height - 4.0F, CaptionPlace::Foot);

    // The patches of the last frame.
    if (layout.down > 0) {
        const std::size_t down = layout.down;
        const float mapLeft = layout.mapLeft;
        const float cell = layout.cell;
        const float mapTop = layout.mapTop;
        const float mapSide = cell * static_cast<float>(latents.across);
        float largest = 0.0F;
        for (const float value : latents.patches) {
            largest = std::max(largest, std::abs(value));
        }
        for (std::size_t row = 0; row < down; ++row) {
            for (std::size_t column = 0; column < latents.across; ++column) {
                const float value = largest > 0.0F ? latents.patches[row * latents.across + column] / largest : 0.0F;
                const std::uint32_t colour = between(LatentColours::nothing, value >= 0.0F ? LatentColours::predicted : LatentColours::ofLast, std::abs(value));
                const float x = mapLeft + static_cast<float>(column) * cell;
                const float y = mapTop + static_cast<float>(row) * cell;
                shapes.push_back({.x0 = x + 0.5F, .y0 = y + 0.5F, .x1 = x + cell - 0.5F, .y1 = y + cell - 0.5F, .radius = 1.0F, .colour = colour});
            }
        }
        if (latents.picked && *latents.picked < latents.patches.size()) {
            const float x = mapLeft + static_cast<float>(*latents.picked % latents.across) * cell;
            const float y = mapTop + static_cast<float>(*latents.picked / latents.across) * cell;
            shapes.push_back({.x0 = x - 1.0F, .y0 = y - 1.0F, .x1 = x + cell + 1.0F, .y1 = y + cell + 1.0F, .radius = 2.0F, .outline = 2.0F, .colour = LatentColours::picked});
        }
        words("each patch of the last frame, by where its latent is along the first direction", mapLeft, where.y + 4.0F, mapLeft + mapSide, mapTop - 2.0F,
              CaptionPlace::Foot);
    }
    drawing.rows.emplace_back("Latents", std::format("{} numbers for each patch of 8 x 8 pixels; what is drawn is their projection on two directions", latents.latent));
    drawing.rows.emplace_back("Directions", std::format("those along which the mean latents of a step, of the last frame and predicted taken together, varied most "
                                                        "over the first {} steps, fitted once and kept: they hold {:.0f} % and {:.0f} % of that variation",
                                                        latents.fitAfter, latents.shares[0] * 100.0, latents.shares[1] * 100.0));
    drawing.rows.emplace_back("Paths", std::format("the last {} steps, the newest marked: blue, what the encoder gives of the last frame; amber, what the "
                                                   "predictor gives for the frame to come; each the mean over the patches",
                                                   latents.ofLast.size()));
    drawing.rows.emplace_back("Patches", "each patch of the last frame, coloured by where its latent is along the first direction: amber on one side, blue on "
                                         "the other, dark at the middle");
    drawing.rows.emplace_back("Picked",
                              latents.picked ? std::format("the patch of column {} and row {} of the frame, counted from 1: green, the path of its own latent of "
                                                           "the last frame since it was picked, {} steps, drawn about its own middle at the scale of "
                                                           "the two others; pick it again to let it go",
                                                           *latents.picked % latents.across + 1, *latents.picked / latents.across + 1, latents.pickedPath.size())
                                             : std::string{"no patch: pick one in an image or among the squares, with the pointer"});
    drawing.rows.emplace_back("Cost", "while this view is open, the latents of each step are computed again and brought back; closed, it costs nothing");
    return drawing;
}

} // namespace worldbolt::app
