// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: what a window shows of a session (ADR-017, points 2 and 3). A sink keeps, on the adapter
//       that draws, the frame just observed and the frame the model had predicted for it, and
//       draws them there with their difference: a scene of three images, handed to a window with
//       no byte brought back. A prediction computed on that adapter is drawn from where it was
//       computed; one computed elsewhere, and every observed frame, is placed on it once.
//
// The difference is a drawing, made brighter to be seen: the figures of a session are the
// workbench's and the metrics sink's, never read from an image.

export module worldbolt.app.shown;

import std;
import worldbolt.core;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.vulkan.backend;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.sinks;

export namespace worldbolt::app {

/// Where the words of a caption go in its rectangle: at its foot, as under an image; inside it
/// from its top, as in a box of a diagram; or around its middle, as on a link.
enum class CaptionPlace : std::uint8_t { Foot, Inside, Middle };

/// What a rectangle of a scene shows, and where it is: fractions of the width and of the height
/// of the scene, so that a page laid over it can write the words where the image is. The lines of
/// a text are separated by a line feed.
struct Caption {
    std::string text;
    double x{0.0};
    double y{0.0};
    double width{0.0};
    double height{0.0};
    CaptionPlace place{CaptionPlace::Foot};
};

/// A rectangle of a scene, in pixels.
struct Area {
    float x{0.0F};
    float y{0.0F};
    float width{0.0F};
    float height{0.0F};
};

/// What is shown: the whole session; its source alone, which is a device of the experiment and
/// has a window of its own when it is detached; the session without the image of its source,
/// which is what the first window keeps then; or no image at all, for a scene made of shapes.
enum class View : std::uint8_t { Session, Source, SessionWithoutSource, Nothing };

class ShownSession final : public Sink {
public:
    /// Pixels between two images, and around them.
    static constexpr std::uint32_t gap = 8;
    /// The ground of a scene: blue, green, red, alpha in the bytes of a little-endian word.
    static constexpr std::uint32_t ground = 0xFF0E1116U;

    /// `backend` holds and draws. `learned` is the model of the session when it is the learned
    /// one, or nothing: its prediction is drawn from where it was computed when that is on
    /// `backend`. `gain` is what the difference is multiplied by to be seen.
    ShownSession(std::shared_ptr<const compute::VulkanBackend> backend, const PatchPredictor* learned, std::string model, float gain = 4.0F)
        : backend_{std::move(backend)}, learned_{learned}, model_{std::move(model)}, gain_{gain} {}

    /// On the thread of the session: the frames of the step replace those of the step before.
    [[nodiscard]] Result<void> consume(const Step& step) override {
        const FrameGeometry geometry = step.observed.geometry();
        const compute::VulkanBackend::ImageLayout rowByRow{.columns = geometry.width, .rows = geometry.height};
        const auto onAdapter = [&](const Frame& frame) -> Result<compute::Tensor> {
            auto readable = compute::Tensor::fromFloats({geometry.height, geometry.width}, frame.pixels());
            if (!readable) {
                return readable;
            }
            return backend_->place(std::move(*readable));
        };
        auto observed = onAdapter(step.observed);
        if (!observed) {
            return std::unexpected(observed.error());
        }
        Shown next{.observed = std::move(*observed), .observedLayout = rowByRow, .predicted = std::nullopt, .predictedLayout = {}};
        if (step.predicted != nullptr) {
            // Computed on this adapter: it is there already, as the model holds it.
            if (learned_ != nullptr && learned_->sharedBackend().get() == static_cast<const compute::Backend*>(backend_.get())) {
                if (const auto& kept = learned_->heldPrediction(); kept && kept->geometry == geometry && step.predicted->geometry() == geometry) {
                    next.predicted = kept->rowsOfPatches;
                    next.predictedLayout = {.columns = geometry.width, .rows = geometry.height, .patch = static_cast<std::uint32_t>(kept->patch)};
                    next.predictionWasThere = true;
                }
            }
            if (!next.predicted && step.predicted->geometry() == geometry) {
                auto placed = onAdapter(*step.predicted);
                if (!placed) {
                    return std::unexpected(placed.error());
                }
                next.predicted = std::move(*placed);
                next.predictedLayout = rowByRow;
            }
        }
        const std::lock_guard lock{mutex_};
        shown_ = std::move(next);
        ++steps_;
        return {};
    }

    /// The scene of `view`, of `width` x `height` pixels, drawn on the adapter and handed over.
    /// `over` are shapes drawn over its images: what floats above the session.
    [[nodiscard]] Result<compute::VulkanBackend::ExportedImage> handOver(View view, std::uint32_t width, std::uint32_t height,
                                                                         compute::VulkanBackend::ImageFormat format,
                                                                         std::span<const compute::VulkanBackend::Shape> over = {}) const {
        const std::optional<Shown> shown = current();
        const auto images = tiles(view, width, height, shown);
        return backend_->exportDrawing({.tiles = images, .shapes = over, .background = ground}, width, height, format);
    }

    /// The same scene as pixels in host memory, for a window that cannot import an image. What it
    /// brings back from the adapter is counted.
    [[nodiscard]] Result<std::vector<std::uint8_t>> pixels(View view, std::uint32_t width, std::uint32_t height,
                                                           std::span<const compute::VulkanBackend::Shape> over = {}) const {
        const std::optional<Shown> shown = current();
        const auto images = tiles(view, width, height, shown);
        auto drawn = backend_->drawDrawingToHost({.tiles = images, .shapes = over, .background = ground}, width, height);
        if (drawn) {
            broughtBack_ += drawn->size();
        }
        return drawn;
    }

    /// What each image of the scene is, and where: the words a page writes over it or beside it.
    [[nodiscard]] std::vector<Caption> captions(View view, std::uint32_t width, std::uint32_t height) const {
        const std::optional<Shown> shown = current();
        std::vector<Caption> result;
        const auto placed = rectangles(view, width, height);
        const std::array<std::string, 3> texts{"observed", std::format("predicted by {}, before it was observed", model_),
                                               std::format("difference, {:g} times brighter", gain_)};
        for (std::size_t i = view == View::SessionWithoutSource ? 1 : 0; i < placed.size(); ++i) {
            result.push_back({.text = texts[i],
                              .x = static_cast<double>(placed[i].x) / width,
                              .y = static_cast<double>(placed[i].y) / height,
                              .width = static_cast<double>(placed[i].width) / width,
                              .height = static_cast<double>(placed[i].height) / height,
                              .place = CaptionPlace::Foot});
        }
        return result;
    }

    /// Where the image of the source is in the scene of the session: where what stands for a
    /// source that was detached is drawn. Nothing when the scene is too small for its images.
    [[nodiscard]] static std::optional<Area> placeOfTheSource(std::uint32_t width, std::uint32_t height) {
        const auto placed = rectangles(View::Session, width, height);
        if (placed.empty()) {
            return std::nullopt;
        }
        return Area{static_cast<float>(placed[0].x), static_cast<float>(placed[0].y), static_cast<float>(placed[0].width),
                    static_cast<float>(placed[0].height)};
    }

    /// Bytes `pixels` brought back from the adapter since the start. `handOver` brings none.
    [[nodiscard]] std::uint64_t bytesBroughtBackToDraw() const noexcept { return broughtBack_.load(); }
    /// Steps consumed so far.
    [[nodiscard]] std::uint64_t steps() const {
        const std::lock_guard lock{mutex_};
        return steps_;
    }
    /// Whether the prediction now shown is drawn from where the model computed it.
    [[nodiscard]] bool predictionWasOnTheAdapter() const {
        const std::lock_guard lock{mutex_};
        return shown_ && shown_->predictionWasThere;
    }
    [[nodiscard]] const compute::VulkanBackend& backend() const noexcept { return *backend_; }

private:
    struct Shown {
        compute::Tensor observed;
        compute::VulkanBackend::ImageLayout observedLayout{};
        std::optional<compute::Tensor> predicted;
        compute::VulkanBackend::ImageLayout predictedLayout{};
        bool predictionWasThere{false};
    };
    struct Rectangle {
        std::uint32_t x{0};
        std::uint32_t y{0};
        std::uint32_t width{0};
        std::uint32_t height{0};
    };

    [[nodiscard]] std::optional<Shown> current() const {
        const std::lock_guard lock{mutex_};
        return shown_;
    }

    /// Where the images of a view go: the source alone fills the scene; the session is three
    /// images side by side, a gap around and between them. Nothing when the scene is too small.
    [[nodiscard]] static std::vector<Rectangle> rectangles(View view, std::uint32_t width, std::uint32_t height) {
        if (view == View::Nothing) {
            return {};
        }
        const std::uint32_t count = view == View::Source ? 1 : 3;
        if (height <= 2 * gap || width <= (count + 1) * gap + count) {
            return {};
        }
        const std::uint32_t each = (width - (count + 1) * gap) / count;
        std::vector<Rectangle> result;
        for (std::uint32_t i = 0; i < count; ++i) {
            result.push_back({.x = gap + i * (each + gap), .y = gap, .width = each, .height = height - 2 * gap});
        }
        return result;
    }

    /// The tiles of a scene. `shown` must outlive them: they point to its tensors.
    [[nodiscard]] std::vector<compute::VulkanBackend::Tile> tiles(View view, std::uint32_t width, std::uint32_t height,
                                                                  const std::optional<Shown>& shown) const {
        std::vector<compute::VulkanBackend::Tile> result;
        const auto placed = rectangles(view, width, height);
        if (!shown || placed.empty()) {
            return result;
        }
        const auto in = [](const Rectangle& where, compute::VulkanBackend::Tile tile) {
            tile.x = where.x;
            tile.y = where.y;
            tile.width = where.width;
            tile.height = where.height;
            return tile;
        };
        if (view != View::SessionWithoutSource) {
            result.push_back(in(placed[0], {.shown = &shown->observed, .layout = shown->observedLayout}));
        }
        if (view != View::Source && shown->predicted) {
            result.push_back(in(placed[1], {.shown = &*shown->predicted, .layout = shown->predictedLayout}));
            result.push_back(in(placed[2], {.shown = &shown->observed,
                                            .layout = shown->observedLayout,
                                            .minus = &*shown->predicted,
                                            .minusPatch = shown->predictedLayout.patch,
                                            .gain = gain_}));
        }
        return result;
    }

    std::shared_ptr<const compute::VulkanBackend> backend_;
    const PatchPredictor* learned_;
    std::string model_;
    float gain_;
    mutable std::mutex mutex_;
    std::optional<Shown> shown_;
    std::uint64_t steps_{0};
    mutable std::atomic<std::uint64_t> broughtBack_{0};
};

} // namespace worldbolt::app
