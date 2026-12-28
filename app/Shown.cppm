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
/// from its top, as in a box of a diagram; around its middle, as on a link; or told from its top
/// and from its left, as a text that is read.
enum class CaptionPlace : std::uint8_t { Foot, Inside, Middle, Told };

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
        Shown next{.observed = std::move(*observed),
                   .observedLayout = rowByRow,
                   .predicted = std::nullopt,
                   .predictedLayout = {},
                   .predictionWasThere = false,
                   .sequence = step.observed.sequence(),
                   .taken = step.late ? std::optional{step.late->taken.at} : std::nullopt};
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

    /// A scene that was drawn, and the number of the observed frame it was drawn from.
    struct Drawn {
        compute::VulkanBackend::ExportedImage image;
        std::optional<std::uint64_t> sequence;
    };

    /// The scene of `view`, of `width` x `height` pixels, drawn on the adapter and handed over.
    /// `over` are shapes drawn over its images: what floats above the session; `beside` are images of something else, held by the same backend.
    [[nodiscard]] Result<Drawn> handOver(View view, std::uint32_t width, std::uint32_t height, compute::VulkanBackend::ImageFormat format,
                                         std::span<const compute::VulkanBackend::Shape> over = {}, std::span<const compute::VulkanBackend::Tile> beside = {}) const {
        const std::optional<Shown> shown = current();
        auto images = tiles(view, width, height, shown);
        const bool ofSession = !images.empty();
        images.insert(images.end(), beside.begin(), beside.end());
        const auto image = backend_->exportDrawing({.tiles = images, .shapes = over, .background = ground}, width, height, format);
        if (!image) {
            return std::unexpected(image.error());
        }
        given(view, ofSession, shown);
        return Drawn{.image = *image, .sequence = shown ? std::optional{shown->sequence} : std::nullopt};
    }

    /// The same scene as pixels in host memory, for a window that cannot import an image. What it
    /// brings back from the adapter is counted.
    [[nodiscard]] Result<std::vector<std::uint8_t>> pixels(View view, std::uint32_t width, std::uint32_t height,
                                                           std::span<const compute::VulkanBackend::Shape> over = {}, std::span<const compute::VulkanBackend::Tile> beside = {}) const {
        const std::optional<Shown> shown = current();
        auto images = tiles(view, width, height, shown);
        const bool ofSession = !images.empty();
        images.insert(images.end(), beside.begin(), beside.end());
        auto drawn = backend_->drawDrawingToHost({.tiles = images, .shapes = over, .background = ground}, width, height);
        if (drawn) {
            broughtBack_ += drawn->size();
            given(view, ofSession, shown);
        }
        return drawn;
    }

    /// What each image of the scene is, and where: the words a page writes over it or beside it.
    /// `still` is whether the session no longer steps, paused or over: the image then drawn is that
    /// of the last frame, and stays so, and its words name it by its number. While the session
    /// runs an image is drawn as its frame comes, many times between two readings of its words, and
    /// its number read then would be that of another image: they name `since`, a frame no image on
    /// the screen is before, when that is known, and no frame when it is not.
    [[nodiscard]] std::vector<Caption> captions(View view, std::uint32_t width, std::uint32_t height, bool still = false,
                                                std::optional<std::uint64_t> since = {}) const {
        const std::optional<Shown> shown = current();
        std::vector<Caption> result;
        const auto placed = rectangles(view, width, height);
        const std::string frame = shown && still ? std::format(", frame {}", shown->sequence) : since ? std::format(", frame {} or later", *since) : std::string{};
        const std::array<std::string, 3> texts{"observed" + frame, std::format("predicted by {}, before it was observed", model_),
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

    /// A pixel of one of the images of a scene: 0 is the observed frame, 1 the prediction, 2
    /// their difference.
    struct Pointed {
        std::size_t image{0};
        std::uint32_t column{0};
        std::uint32_t row{0};
    };

    /// Which pixel of which image of a scene is at a pixel of that scene, the images being of
    /// `geometry`: the inverse of how the kernel of tiles draws an image, as large as its
    /// rectangle lets it be, in the middle of it, its proportions kept. Nothing where no image is.
    [[nodiscard]] static std::optional<Pointed> pointedAt(View view, FrameGeometry geometry, std::uint32_t width, std::uint32_t height, std::uint32_t x,
                                                          std::uint32_t y) {
        const auto placed = rectangles(view, width, height);
        for (std::size_t image = view == View::SessionWithoutSource ? 1 : 0; image < placed.size(); ++image) {
            const Rectangle covered = coveredIn(placed[image], geometry);
            if (x >= covered.x && x < covered.x + covered.width && y >= covered.y && y < covered.y + covered.height) {
                return Pointed{.image = image,
                               .column = static_cast<std::uint32_t>(static_cast<std::uint64_t>(x - covered.x) * geometry.width / covered.width),
                               .row = static_cast<std::uint32_t>(static_cast<std::uint64_t>(y - covered.y) * geometry.height / covered.height)};
            }
        }
        return std::nullopt;
    }

    /// Where a block of pixels of an image of a scene is drawn: the pixels of the scene that fall
    /// in the `columns` x `rows` pixels of the image from (`column`, `row`). Nothing when the view
    /// does not have that image, or when the scene is too small for the block to cover a pixel.
    [[nodiscard]] static std::optional<Area> placeOf(View view, FrameGeometry geometry, std::uint32_t width, std::uint32_t height, std::size_t image,
                                                     std::uint32_t column, std::uint32_t row, std::uint32_t columns, std::uint32_t rows) {
        const auto placed = rectangles(view, width, height);
        if (image >= placed.size() || (view == View::SessionWithoutSource && image == 0) || !geometry.valid() || column + columns > geometry.width ||
            row + rows > geometry.height) {
            return std::nullopt;
        }
        const Rectangle covered = coveredIn(placed[image], geometry);
        // The first pixel of the scene that falls in a pixel of the image is the quotient rounded up.
        const auto first = [](std::uint64_t pixel, std::uint64_t drawn, std::uint64_t of) { return static_cast<std::uint32_t>((pixel * drawn + of - 1) / of); };
        const std::uint32_t left = first(column, covered.width, geometry.width);
        const std::uint32_t right = first(column + columns, covered.width, geometry.width);
        const std::uint32_t top = first(row, covered.height, geometry.height);
        const std::uint32_t bottom = first(row + rows, covered.height, geometry.height);
        if (right <= left || bottom <= top) {
            return std::nullopt;
        }
        return Area{static_cast<float>(covered.x + left), static_cast<float>(covered.y + top), static_cast<float>(right - left), static_cast<float>(bottom - top)};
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
    /// The number the frame now shown carries, or nothing before the first.
    [[nodiscard]] std::optional<std::uint64_t> lastSequence() const {
        const std::lock_guard lock{mutex_};
        return shown_ ? std::optional{shown_->sequence} : std::nullopt;
    }
    /// How old the observed images of a source that does not wait were when they were first given to a window, drawn. What the
    /// window then does with them, and the screen, is not in it. Empty for the other sources.
    [[nodiscard]] Ages ages() const {
        const std::lock_guard lock{mutex_};
        return ages_;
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
        std::uint64_t sequence{0}; ///< The number the observed frame carries.
        std::optional<std::chrono::steady_clock::time_point> taken{}; ///< When it was, for a source that does not wait.
    };
    struct Rectangle {
        std::uint32_t x{0};
        std::uint32_t y{0};
        std::uint32_t width{0};
        std::uint32_t height{0};
    };

    /// The part of a rectangle an image of `geometry` covers, as the kernel of tiles draws it: its
    /// whole width when the rectangle is the narrower of the two, in the middle of it.
    [[nodiscard]] static Rectangle coveredIn(Rectangle where, FrameGeometry geometry) {
        if (!geometry.valid() || where.width == 0 || where.height == 0) {
            return {.x = where.x, .y = where.y, .width = 0, .height = 0};
        }
        std::uint32_t drawnWidth = where.width;
        std::uint32_t drawnHeight = where.height;
        if (static_cast<std::uint64_t>(where.width) * geometry.height <= static_cast<std::uint64_t>(where.height) * geometry.width) {
            drawnHeight = std::max<std::uint32_t>(static_cast<std::uint32_t>(static_cast<std::uint64_t>(where.width) * geometry.height / geometry.width), 1);
        } else {
            drawnWidth = std::max<std::uint32_t>(static_cast<std::uint32_t>(static_cast<std::uint64_t>(where.height) * geometry.width / geometry.height), 1);
        }
        return {.x = where.x + (where.width - drawnWidth) / 2, .y = where.y + (where.height - drawnHeight) / 2, .width = drawnWidth, .height = drawnHeight};
    }

    /// A scene of `shown` was drawn for a window: the age of its observed image is kept, once for an image. A scene too small
    /// for its images has none of them, which `hasImages` says.
    void given(View view, bool hasImages, const std::optional<Shown>& shown) const {
        if (!hasImages || !shown || !shown->taken || view == View::SessionWithoutSource || view == View::Nothing) {
            return;
        }
        const auto age = std::chrono::steady_clock::now() - *shown->taken;
        const std::lock_guard lock{mutex_};
        if (!lastGiven_ || *lastGiven_ < shown->sequence) {
            lastGiven_ = shown->sequence;
            ages_.add(age);
        }
    }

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
    mutable Ages ages_;                               ///< Under the mutex, as what follows.
    mutable std::optional<std::uint64_t> lastGiven_; ///< The number of the last image whose age was kept.
    mutable std::atomic<std::uint64_t> broughtBack_{0};
};

} // namespace worldbolt::app
