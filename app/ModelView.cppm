// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the learned model as its bricks, with what passes between them, as a window shows it
//       (ADR-017; roadmap, A5). A patch predictor is three small perceptrons; what makes it a
//       model is how they are joined: this draws that, with the size of every tensor that goes
//       from one brick to the next for the frames of the session, and the weights of each brick.
//
// Every figure is a size the weights or the stream state, or a product of such sizes, but two: the
// time of a brick, and what passed between the bricks for the last prediction. The view says which.

export module worldbolt.app.modelview;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.models.filter;
import worldbolt.models.learned;
import worldbolt.sinks;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.latentview;

export namespace worldbolt::app {

/// What the view of a model shows: the sizes of its bricks, the frames it is given, and what
/// computes it.
struct BricksShown {
    PatchPredictor::Bricks bricks{};
    FrameGeometry geometry{};
    std::string computedBy; ///< The backend, as it names itself, and its device when it has one.
    /// Whether what computes it computes an operation when it is asked for: only then can the time
    /// of one brick be read around it.
    bool computedAtOnce{true};
    /// Or whether the adapter that computes it writes the time of each brick on its own clock.
    bool timedByAdapter{false};
    /// Of a model whose bricks are not all computed by one backend, who computes each: the encoder, the predictor and the
    /// decoder. Nothing when one computes them all, and the three members above say it.
    struct Computed {
        std::string by;    ///< The name of its backend, short enough for a box: "AVX2".
        std::string where; ///< The backend and its device, as `computedBy` says them.
        bool atOnce{true};
        bool timedByAdapter{false};
        std::size_t backend{0}; ///< The first brick its backend computes: two bricks of one number are on one backend.
    };
    std::optional<std::array<Computed, 3>> sharedOut{};
    /// Whether what `from` gives is brought back and placed again for `to` to compute with.
    [[nodiscard]] bool crosses(std::size_t from, std::size_t to) const noexcept {
        return sharedOut && (*sharedOut)[from].backend != (*sharedOut)[to].backend;
    }
    /// Whether the time of a brick can be told.
    [[nodiscard]] bool timedBrick(std::size_t brick) const noexcept {
        return sharedOut ? (*sharedOut)[brick].atOnce || (*sharedOut)[brick].timedByAdapter : computedAtOnce || timedByAdapter;
    }

    /// The weights of the filter it starts from, as the file of the model holds them (`PixelFilter`). Empty: it starts from none.
    std::vector<float> filter{};

    /// Patches in a frame.
    [[nodiscard]] std::size_t patches() const noexcept {
        return bricks.patch != 0 ? (geometry.width / bricks.patch) * (geometry.height / bricks.patch) : 0;
    }
    /// The weights and biases of a perceptron of two layers.
    [[nodiscard]] static std::size_t weightsOf(std::size_t inputs, std::size_t hidden, std::size_t outputs) noexcept {
        return inputs * hidden + hidden + hidden * outputs + outputs;
    }
    [[nodiscard]] std::size_t encoderWeights() const noexcept { return weightsOf(bricks.seen, bricks.encoderHidden, bricks.latent); }
    [[nodiscard]] std::size_t predictorWeights() const noexcept { return weightsOf(bricks.predictorInputs, bricks.predictorHidden, bricks.latent); }
    [[nodiscard]] std::size_t decoderWeights() const noexcept { return weightsOf(bricks.latent, bricks.decoderHidden, bricks.pixels); }
};

/// What the stages of a prediction are called on a view, in the order of `PatchPredictor::stageNames`,
/// where the operations are computed when they are asked and where they are only written down. Of a model whose bricks are
/// shared out it is some of both, with what passes from one backend to another.
[[nodiscard]] constexpr std::array<std::string_view, 7> stageWords(bool computedAtOnce, bool sharedOut = false) noexcept {
    return {"frames cut", "patches placed", sharedOut ? "asked, brick after brick" : computedAtOnce ? "computed" : "written down", "handed over", "waited for", "brought back", "put back as an image"};
}

/// What the view of a model shows of `learned`, given frames of `geometry`.
[[nodiscard]] BricksShown bricksShownOf(const PatchPredictor& learned, FrameGeometry geometry) {
    const auto told = [](const compute::Backend& backend) {
        return backend.device().empty() ? std::format("the {} backend, on the processor", backend.name()) : std::format("the {} backend, on {}", backend.name(), backend.device());
    };
    const compute::Backend& last = learned.backend();
    BricksShown shown{.bricks = learned.bricks(), .geometry = geometry, .computedBy = told(last), .computedAtOnce = last.computesAtOnce(), .timedByAdapter = last.timesParts(), .filter = {std::from_range, learned.filter()}};
    if (!learned.computedByOne()) {
        const PatchPredictor::Backends& backends = learned.backends();
        shown.sharedOut.emplace();
        for (std::size_t brick = 0; brick < backends.size(); ++brick) {
            const compute::Backend& backend = *backends[brick];
            (*shown.sharedOut)[brick] = {.by = std::string{backend.name()},
                                         .where = told(backend),
                                         .atOnce = backend.computesAtOnce(),
                                         .timedByAdapter = backend.timesParts(),
                                         .backend = static_cast<std::size_t>(std::ranges::find(backends, backends[brick]) - backends.begin())};
        }
        shown.computedBy = std::format("the encoder by {}; the predictor by {}; the decoder by {}", (*shown.sharedOut)[0].where, (*shown.sharedOut)[1].where, (*shown.sharedOut)[2].where);
    }
    return shown;
}

/// What each brick of a model took, as the model said it in the stream of the engine: the mean
/// over the times it ran for a prediction.
struct BrickTimes {
    std::array<double, 3> seconds{}; ///< The encoder for both frames, the predictor with what it is given, the decoder.
    std::uint64_t runs{0};           ///< The runs of each brick they are the mean of. 0: nothing was said.
    /// The predictions the session asked for and timed over the same span, and the mean of their
    /// time. When they are as many as the runs, the bricks are those of these predictions, and
    /// the two can be compared; when something else asked the model to predict, they cannot.
    std::uint64_t predictions{0};
    double wholeSeconds{0.0};
    /// Where the time of a prediction goes, in the order of `PatchPredictor::stageNames`: the mean
    /// over as many predictions as the runs. Nothing when that was not said of each of them.
    std::optional<std::array<double, PatchPredictor::stageNames.size()>> stages{};

    [[nodiscard]] double bricks() const noexcept { return seconds[0] + seconds[1] + seconds[2]; }
    /// The stages follow each other without a gap: together they are the prediction.
    [[nodiscard]] double allStages() const noexcept { return stages ? std::accumulate(stages->begin(), stages->end(), 0.0) : 0.0; }
    [[nodiscard]] bool ofThePredictions() const noexcept { return runs > 0 && predictions == runs; }
};

/// The times of the bricks in what a stream said over a span: `during` is what was published
/// over it. Nothing was said where the model had no stream, where its backend does not compute at
/// once, and before its first step.
[[nodiscard]] BrickTimes brickTimes(const Totals& during, EventStream& events) {
    BrickTimes times;
    std::uint64_t runs = 0;
    for (std::size_t brick = 0; brick < PatchPredictor::brickNames.size(); ++brick) {
        const auto found = during.parts.find(events.name(PatchPredictor::brickNames[brick]));
        // Each brick runs once for each frame predicted: bricks that did not run as many times are not those of the same
        // predictions, and no mean is given rather than one that mixes them.
        if (found == during.parts.end() || found->second.times == 0 || (brick > 0 && found->second.times != runs)) {
            return BrickTimes{};
        }
        runs = found->second.times;
        times.seconds[brick] = std::chrono::duration<double>(found->second.total).count() / static_cast<double>(found->second.times);
    }
    times.runs = runs;
    std::array<double, PatchPredictor::stageNames.size()> stages{};
    const bool staged = std::ranges::all_of(std::views::iota(std::size_t{0}, stages.size()), [&](std::size_t stage) {
        const auto found = during.parts.find(events.name(PatchPredictor::stageNames[stage]));
        if (found == during.parts.end() || found->second.times != runs) {
            return false;
        }
        stages[stage] = std::chrono::duration<double>(found->second.total).count() / static_cast<double>(runs);
        return true;
    });
    if (staged) {
        times.stages = stages;
    }
    if (const auto whole = during.parts.find(events.name("predict")); whole != during.parts.end() && whole->second.times > 0) {
        times.predictions = whole->second.times;
        times.wholeSeconds = std::chrono::duration<double>(whole->second.total).count() / static_cast<double>(whole->second.times);
    }
    return times;
}

/// What passed between the bricks for one prediction, one number for each patch: the tensors have
/// 16 to 64 of them, and a view has no room for all.
struct PassingShown {
    std::uint64_t frame{0};        ///< The frame that was predicted.
    std::size_t across{0};         ///< The patches of a row of the frame.
    std::vector<float> before{};     ///< The latents of the frame before: the root mean square of the numbers of each.
    std::vector<float> ofLast{};     ///< The same of the last frame.
    std::vector<float> predicted{};  ///< And of the latents predicted.
    std::vector<float> change{};     ///< The mean change of the pixels of each patch: below zero it darkens.
    std::string refused{};           ///< Why what passed for this frame could not be had. Empty: it was.

    [[nodiscard]] std::size_t patches() const noexcept { return change.size(); }
    /// The largest of the latents of the three, which their maps share as a scale.
    [[nodiscard]] float mostOfALatent() const noexcept {
        float most = 0.0F;
        for (const auto* latents : {&before, &ofLast, &predicted}) {
            for (const float value : *latents) {
                most = std::max(most, value);
            }
        }
        return most;
    }
    /// The largest change of a patch, whichever its sign.
    [[nodiscard]] float mostOfAChange() const noexcept {
        float most = 0.0F;
        for (const float value : change) {
            most = std::max(most, std::abs(value));
        }
        return most;
    }
};

/// One number for each patch of what passed for the prediction of `frame`.
[[nodiscard]] PassingShown passingOf(const PatchPredictor::StepPasses& passes, std::uint64_t frame, std::size_t across) {
    const auto ofEachRow = [](const compute::Tensor& tensor, auto&& number) {
        const auto values = *tensor.floats();
        const std::size_t columns = tensor.shape()[1];
        std::vector<float> rows(tensor.shape()[0]);
        for (std::size_t row = 0; row < rows.size(); ++row) {
            rows[row] = number(values.subspan(row * columns, columns));
        }
        return rows;
    };
    const auto rootMeanSquare = [](std::span<const float> values) {
        double sum = 0.0;
        for (const float value : values) {
            sum += static_cast<double>(value) * static_cast<double>(value);
        }
        return static_cast<float>(std::sqrt(sum / static_cast<double>(values.size())));
    };
    const auto mean = [](std::span<const float> values) {
        double sum = 0.0;
        for (const float value : values) {
            sum += static_cast<double>(value);
        }
        return static_cast<float>(sum / static_cast<double>(values.size()));
    };
    return {.frame = frame,
            .across = across,
            .before = ofEachRow(passes.latents.before, rootMeanSquare),
            .ofLast = ofEachRow(passes.latents.ofLast, rootMeanSquare),
            .predicted = ofEachRow(passes.latents.predicted, rootMeanSquare),
            .change = ofEachRow(passes.change, mean)};
}

/// Follows what passes between the bricks of the model of a session, step after step, while
/// someone looks: it is computed again for that, and brought back to host memory.
class PassingTrace final : public Sink {
public:
    /// `model` must outlive the trace.
    explicit PassingTrace(const PatchPredictor& model) : model_{&model} {}

    /// Whether it is followed. What was followed before is forgotten when someone looks again: it
    /// is of a frame long gone.
    void want(bool wanted) {
        const std::lock_guard lock{mutex_};
        if (wanted_ != wanted) {
            wanted_ = wanted;
            ++look_;
            shown_.reset();
        }
    }

    [[nodiscard]] Result<void> consume(const Step& step) override {
        std::uint64_t look = 0;
        {
            const std::lock_guard lock{mutex_};
            if (!wanted_ || step.predicted == nullptr) {
                return {};
            }
            look = look_;
        }
        // A session gives a step to its sinks before the model observes the frame: what the model would predict now is
        // what it just predicted.
        const auto passes = model_->passesOfPrediction();
        // What a view cannot have is said by the view: it does not stop the session, which has its prediction.
        PassingShown shown = passes ? passingOf(*passes, step.predicted->sequence(), step.observed.geometry().width / model_->patch())
                                    : PassingShown{.frame = step.predicted->sequence(), .refused = passes.error().message};
        const std::lock_guard lock{mutex_};
        if (wanted_ && look_ == look) {
            shown_ = std::move(shown); // unless whoever looked stopped while it was computed
        }
        return {};
    }

    /// What passed for the last prediction, or nothing when nobody looked or none was made.
    [[nodiscard]] std::optional<PassingShown> shown() const {
        const std::lock_guard lock{mutex_};
        return shown_;
    }

private:
    const PatchPredictor* model_;
    mutable std::mutex mutex_;
    bool wanted_{false};
    std::uint64_t look_{0}; ///< Changes each time someone starts to look, or stops.
    std::optional<PassingShown> shown_;
};

/// The colours of the view of a model, as a word reads: opacity, red, green, blue.
struct ModelColours {
    static constexpr std::uint32_t frame = 0xFF6A7A8AU;     ///< A frame: what goes in, and what comes out.
    static constexpr std::uint32_t encoder = 0xFF58A6FFU;   ///< The encoder: blue, as what it gives is drawn among the latents.
    static constexpr std::uint32_t predictor = 0xFFF2CC60U; ///< The predictor: amber, the same.
    static constexpr std::uint32_t decoder = 0xFF56D364U;   ///< The decoder: green.
    static constexpr std::uint32_t told = 0xFFC9D4E0U;      ///< What the predictor is given besides the latents of a patch.
    static constexpr std::uint32_t link = 0xFF7D8894U;      ///< What passes from one brick to the next.
    static constexpr std::uint32_t crossing = 0xFFFF7B72U;  ///< And what goes from one backend to another on its way: coral.
    static constexpr std::uint32_t nothing = 0xFF1B2430U;   ///< In a map of what passes: a patch of which it is zero.
    static constexpr std::uint32_t darker = 0xFFB392F0U;    ///< In the map of the change: a patch that darkens, violet.
    static constexpr std::uint32_t lighter = 0xFF56D364U;   ///< And one that lightens: green, as the decoder.
    /// The stages of a prediction, in the order of `PatchPredictor::stageNames`.
    static constexpr std::array<std::uint32_t, 7> stages{0xFF6A7A8AU, 0xFF58A6FFU, 0xFFF2CC60U, 0xFFFFA657U, 0xFF56D364U, 0xFFB392F0U, 0xFFC9D4E0U};
};

/// The largest of some weights, whatever its sign.
[[nodiscard]] float largestOf(std::span<const float> weights) noexcept {
    float largest = 0.0F;
    for (const float weight : weights) {
        largest = std::max(largest, std::abs(weight));
    }
    return largest;
}

/// The view of a model in an area of a scene, from left to right: the two frames, each through
/// the encoder; the predictor, given the latents of both and what a patch knows of the rest; the
/// decoder; and the frame predicted. A box for each brick, a line for each tensor that passes,
/// and the words of both for the page.
///
/// With `times`, each brick says what it took each time it ran, and a line gives the three, with
/// what the whole prediction took when the bricks are those of the predictions the session timed. Without, or when nothing was said, a line says why no time is
/// shown: a figure that is not measured is not drawn.
///
/// With `passing`, what passed for the last prediction is under the links that carry it: a map of
/// the patches for the latents of each frame, for those predicted, and for the change.
[[nodiscard]] DeviceDrawing drawModel(Area where, const BricksShown& shown, const BrickTimes* times = nullptr, const PassingShown* passing = nullptr) {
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

    const PatchPredictor::Bricks& b = shown.bricks;
    const std::size_t patches = shown.patches();
    const std::size_t across = b.patch != 0 ? shown.geometry.width / b.patch : 0;
    const std::size_t down = b.patch != 0 ? shown.geometry.height / b.patch : 0;
    drawing.rows.emplace_back("Frames", std::format("{} x {} pixels, cut into {} x {} patches of {} x {}: {} rows of {} numbers each", shown.geometry.width,
                                                    shown.geometry.height, across, down, b.patch, b.patch, patches, b.pixels));
    drawing.rows.emplace_back("Encoder", std::format("{} numbers of a patch{}, {} hidden, {} out: its latent. {} weights, the same for both frames and for every patch", b.seen,
                                                     b.margin != 0 ? std::format(" and of the {} pixels around it on each side", b.margin) : std::string{}, b.encoderHidden, b.latent, shown.encoderWeights()));
    drawing.rows.emplace_back("Predictor",
                              std::format("{} numbers for each patch: its latent in the frame before and in the last, {} each; the mean latent of each of the two "
                                          "frames, {} each, which is what a patch knows of the rest of its frame{}; {} hidden, {} out: the latent of the patch in the "
                                          "frame to come. {} weights",
                                          b.predictorInputs, b.latent, b.latent,
                                          b.toldTheMotion ? std::format("; and {} numbers that say how far the frames were displaced as the probe moved", b.motionFeatures)
                                                          : std::string{},
                                          b.predictorHidden, b.latent, shown.predictorWeights()));
    drawing.rows.emplace_back("Decoder", std::format("{} numbers of a predicted latent, {} hidden, {} out: the change of the patch. {} weights", b.latent, b.decoderHidden,
                                                     b.pixels, shown.decoderWeights()));
    if (b.fromFilter) {
        drawing.rows.emplace_back("Filter", std::format("a weighted sum of the {} x {} pixels around each pixel in the two frames, displaced as the probe moved, and a constant: {} weights, computed by the program",
                                                        PixelFilter::side, PixelFilter::side, PixelFilter::numbers));
        if (shown.filter.size() == PixelFilter::numbers) {
            const std::span<const float> weights{shown.filter};
            const auto sumOf = [](std::span<const float> of) { return std::accumulate(of.begin(), of.end(), 0.0); };
            drawing.rows.emplace_back("Its weights", std::format("what each pixel adds to the last frame. Those around it in the last frame weigh {:+.3f} together, and those in the frame before {:+.3f}: as "
                                                                 "much above zero in the last as below it in the one before would carry on that part of what changed between the two. The program computes "
                                                                 "it, in the time that cuts the frames into patches. In the maps green adds, violet takes away, and the brightest is {:.3f}",
                                                                 sumOf(weights.first(PixelFilter::side * PixelFilter::side)), sumOf(weights.subspan(PixelFilter::side * PixelFilter::side, PixelFilter::side * PixelFilter::side)),
                                                                 static_cast<double>(largestOf(weights.first(PixelFilter::numbers - 1)))));
        }
    }
    drawing.rows.emplace_back("Predicted frame", std::format("{} plus the change, each intensity kept between 0 and 1: {} rows of {} numbers, put back as an image",
                                                             b.fromFilter ? "what the filter predicts" : b.toldTheMotion ? "the last frame, displaced as the probe moved," : "the last frame", patches, b.pixels));
    drawing.rows.emplace_back("Weights", std::format("{} in all, read from the file of the model",
                                                     shown.encoderWeights() + shown.predictorWeights() + shown.decoderWeights() + (b.fromFilter ? PixelFilter::numbers : 0)));
    drawing.rows.emplace_back("Computed by", shown.computedBy);
    if (shown.sharedOut) {
        std::string crossing;
        const auto add = [&](std::string text) { crossing += (crossing.empty() ? "" : "; ") + std::move(text); };
        if (shown.crosses(0, 1)) {
            add(std::format("the latents of the two frames, {} numbers each, from the encoder to the predictor", patches * b.latent));
        }
        if (shown.crosses(1, 2)) {
            add(std::format("the latents predicted, {} numbers, from the predictor to the decoder", patches * b.latent));
        }
        if (shown.crosses(0, 2)) {
            add(b.fromFilter ? std::format("what the filter predicts is placed for the decoder, whose change is added to it, {} numbers", patches * b.pixels)
                             : std::format("the last frame is placed twice, {} numbers for the encoder and {} for the decoder, whose change is added to it", patches * b.seen, patches * b.pixels));
        }
        drawing.rows.emplace_back("What crosses", std::format("{}. What goes from a backend to another is brought back to the memory of the program, which waits for it, and placed where the other computes", crossing));
    }
    const bool timed = times != nullptr && times->runs > 0;
    const auto took = [](double seconds) { return std::format("{:.3f} ms", seconds * 1e3); };
    if (timed) {
        drawing.rows.emplace_back(
            "Time of each brick",
            std::format("encoder {} for both frames, predictor {} with what it is given, decoder {}: the mean over the {} times each ran for a prediction since the "
                        "session was last started, {}{}",
                        took(times->seconds[0]), took(times->seconds[1]), took(times->seconds[2]), times->runs,
                        shown.sharedOut ? "each read by the model on the clock of the machine where its backend computes at once, and written by the card on its own clock where a card computes it"
                        : shown.computedAtOnce ? "read by the model on the clock of the machine around each brick"
                                             : "written by the card on its own clock, when it is done with what was asked before a brick and when it is done with the brick",
                        times->ofThePredictions()
                            ? std::format(". They are the bricks of the {} predictions the session asked for, each of which took {} as the session timed it: the other {} "
                                          "are the frames cut into patches, displaced, placed, summed, bounded and brought back{}",
                                          times->predictions, took(times->wholeSeconds), took(std::max(0.0, times->wholeSeconds - times->bricks())),
                                          shown.sharedOut        ? ", what crosses from one backend to another, and what a card is waited for"
                                          : shown.computedAtOnce ? "" : ", and the kernels recorded, handed to the card and waited for")
                            : std::format(". The session asked for {} predictions and timed them; the bricks ran {} times: something else asked the model to predict, "
                                          "the guidance of the arm looking further ahead for one, and its runs are in these means. They are not compared with the time "
                                          "of a prediction of the session",
                                          times->predictions, times->runs)));
    } else {
        drawing.rows.emplace_back("Time of each brick",
                                  shown.sharedOut && !(shown.timedBrick(0) && shown.timedBrick(1) && shown.timedBrick(2))
                                      ? std::string{"not measured: one of the backends records its kernels and computes them together, and does not write the time of a part on its own clock; no mean is "
                                                    "given of the bricks that are left"}
                                  : !shown.sharedOut && !shown.computedAtOnce && !shown.timedByAdapter
                                      ? std::string{"not measured: what computes this model records its kernels and computes them together, once they are handed over, so that the "
                                                    "time around one brick is not the time it takes; and it does not write the time of a part on its own clock"}
                                      : std::string{"not measured: the model said nothing of its bricks yet, or was given no stream to say it in"});
    }
    if (timed && times->stages) {
        const auto& stage = *times->stages;
        drawing.rows.emplace_back(
            "Where the time goes",
            shown.sharedOut
                ? std::format("a prediction takes {}, read by the model on the clock of the machine: {} to displace the frames and cut them into patches, {} to place them where the encoder and the decoder "
                              "compute, {} to ask its operations, which is computing those of a backend that computes at once, and waiting for what crosses from one backend to another; then, for the "
                              "last backend, {} to hand its operations over, {} to wait until they are done, {} to bring the result back, and {} to put it back as an image",
                              took(times->allStages()), took(stage[0]), took(stage[1]), took(stage[2]), took(stage[3]), took(stage[4]), took(stage[5]), took(stage[6]))
            : shown.computedAtOnce
                ? std::format("a prediction takes {}, read by the model on the clock of the machine: {} to displace the frames and cut them into patches, {} to compute its operations one after the "
                              "other, {} to put the predicted patches back as an image; nothing is moved, since they are computed where the program reads",
                              took(times->allStages()), took(stage[0]), took(stage[2]), took(stage[6]))
                : std::format("a prediction takes {}, read by the model on the clock of the machine: {} to displace the frames and cut them into patches, {} to place them in memory shared with the "
                              "card, {} to write down its operations and reserve the memory of their results, {} until the card has them, {} to wait until it is done, {} to give back that memory and copy the result to "
                              "the program, {} to put it back as an image. "
                              "{}",
                              took(times->allStages()), took(stage[0]), took(stage[1]), took(stage[2]), took(stage[3]), took(stage[4]), took(stage[5]), took(stage[6]),
                              shown.timedByAdapter
                                  ? std::format("While it was waited for, the card spent {} on the three bricks, by its own clock: the rest of the wait is the copies in and out, the sum and its "
                                                "bounds, and what it takes to start and to be told that it is over",
                                                took(times->bricks()))
                                  : std::string{"What the card did meanwhile is not known: it keeps no time of a part"}));
    }
    // What passes is drawn when it is of these patches: a trace may still hold what another geometry gave.
    const bool passes = passing != nullptr && patches != 0 && passing->patches() == patches && passing->across == across;
    if (passes) {
        const auto [least, most] = std::ranges::minmax(passing->change);
        const auto meanOf = [](const std::vector<float>& values) { return std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size()); };
        drawing.rows.emplace_back(
            "What passed", std::format("for frame {}, a number for each patch. Latents, the root mean square of the {} numbers of each: {:.3f} on average for the frame before, {:.3f} for the last "
                                       "one, {:.3f} for those predicted; {:.3f} at most, which is the brightest of the three maps. Change, the mean over the {} pixels of a patch: from {:+.4f} to "
                                       "{:+.4f}; in its map green lightens, violet darkens, and the brightest is {:.4f}",
                                       passing->frame, b.latent, meanOf(passing->before), meanOf(passing->ofLast), meanOf(passing->predicted), static_cast<double>(passing->mostOfALatent()), b.pixels,
                                       static_cast<double>(least), static_cast<double>(most), static_cast<double>(passing->mostOfAChange())));
        drawing.rows.emplace_back("How it is known", "while this view is open the model computes the prediction a second time, and what passes between its bricks is brought back: that is not in the "
                                                     "time of a brick, nor in that of a prediction, and is in what the engine publishes of the session");
    } else if (passing != nullptr && !passing->refused.empty()) {
        drawing.rows.emplace_back("What passed", std::format("not known for frame {}: {}. The prediction of the session was made, and is not touched by it", passing->frame, passing->refused));
    }
    drawing.rows.emplace_back("What this is", "the sizes are those the weights and the stream state, and their products: they are not measured. A time, where one is shown, "
                                              "is a measure, with what measured it; the boxes are as large as their place, not as their time. A map under a link, where one is shown, is "
                                              "of the last prediction, with one number for the 64 or so of a patch: two patches of one colour need not hold the same"
                                              + std::string{shown.filter.empty() ? "" : ". The maps of the filter are of none: they are weights of the file, a square for each pixel around the one predicted"});

    if (where.width < 520.0F || where.height < 220.0F) {
        words("this view is too small for the bricks of a model: enlarge it", where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F, where.y + where.height - 8.0F,
              CaptionPlace::Inside);
        return drawing;
    }
    if (patches == 0 || b.predictorInputs != 4 * b.latent + b.motionFeatures) {
        words("this model is not two frames through one encoder, a predictor and a decoder: its bricks are not drawn", where.x + 8.0F, where.y + 8.0F,
              where.x + where.width - 8.0F, where.y + where.height - 8.0F, CaptionPlace::Inside);
        return drawing;
    }

    // Five columns of boxes, with a link between each and the next; two rows, the frame before above the last one.
    const float pad = 14.0F;
    const float gap = std::max(46.0F, (passes ? 0.09F : 0.07F) * where.width); // room for the words of a link, and for a map
    const float boxWidth = (where.width - 2.0F * pad - 4.0F * gap) / 5.0F;
    const float top = where.y + pad;
    // Under the bricks, when the view has the room, the time of a prediction: a bar as wide as the view, its stages from left to right.
    const bool staged = timed && times->stages && times->allStages() > 0.0 && where.height >= 280.0F;
    const float footRoom = staged ? 44.0F : 0.0F;
    if (staged) {
        const float x0 = where.x + pad;
        const float x1 = where.x + where.width - pad;
        const float y1 = where.y + where.height - pad;
        const float y0 = y1 - 10.0F;
        const auto names = stageWords(shown.computedAtOnce, shown.sharedOut.has_value());
        const double whole = times->allStages();
        std::string said = std::format("a prediction, {}: ", took(whole));
        double before = 0.0;
        bool first = true;
        for (std::size_t stage = 0; stage < names.size(); ++stage) {
            const double seconds = (*times->stages)[stage];
            const float from = x0 + (x1 - x0) * static_cast<float>(before / whole);
            before += seconds;
            const float to = x0 + (x1 - x0) * static_cast<float>(before / whole);
            if (to - from >= 0.5F) {
                shapes.push_back({.x0 = from, .y0 = y0, .x1 = to, .y1 = y1, .radius = 0.0F, .colour = ModelColours::stages[stage]});
            }
            // One that is a hundredth of it or less is in the line below the view, and not among the words of the bar.
            if (seconds > 0.01 * whole) {
                said += std::format("{}{} {:.3f}", first ? "" : ", ", names[stage], seconds * 1e3);
                first = false;
            }
        }
        words(std::move(said), x0, y0 - 24.0F, x1, y0 - 3.0F, CaptionPlace::Foot);
    }
    const float bottom = where.y + where.height - pad - footRoom;
    const float rowGap = 12.0F;
    const float rowHeight = (bottom - top - rowGap) / 2.0F;
    const auto left = [&](std::size_t column) { return where.x + pad + static_cast<float>(column) * (boxWidth + gap); };
    // `foot` is what is kept at the bottom of a box for something other than its words.
    const auto box = [&](std::size_t column, float y0, float y1, std::uint32_t colour, std::string text, float foot = 0.0F) {
        shapes.push_back({.x0 = left(column), .y0 = y0, .x1 = left(column) + boxWidth, .y1 = y1, .radius = 6.0F, .outline = 1.6F, .colour = colour});
        words(std::move(text), left(column) + 4.0F, y0 + 4.0F, left(column) + boxWidth - 4.0F, y1 - 4.0F - foot, CaptionPlace::Inside);
    };
    // A link goes from the right edge of the box of one column to the left edge of the box of the next, at a height.
    // One that goes from a backend to another is drawn in the colour of what crosses, and says it.
    const auto link = [&](std::size_t from, float y, std::string text, bool crosses = false) {
        const std::uint32_t colour = crosses ? ModelColours::crossing : ModelColours::link;
        if (crosses) {
            text += ", crosses";
        }
        const float x0 = left(from) + boxWidth;
        const float x1 = left(from + 1);
        shapes.push_back({.kind = Shape::Kind::Line, .x0 = x0, .y0 = y, .x1 = x1, .y1 = y, .radius = 1.1F, .colour = colour});
        shapes.push_back({.kind = Shape::Kind::Line, .x0 = x1 - 6.0F, .y0 = y - 4.0F, .x1 = x1, .y1 = y, .radius = 1.1F, .colour = colour});
        shapes.push_back({.kind = Shape::Kind::Line, .x0 = x1 - 6.0F, .y0 = y + 4.0F, .x1 = x1, .y1 = y, .radius = 1.1F, .colour = colour});
        words(std::move(text), x0 + 2.0F, y - 30.0F, x1 - 2.0F, y - 3.0F, CaptionPlace::Foot);
    };
    const float firstTop = top;
    const float firstBottom = top + rowHeight;
    const float secondTop = firstBottom + rowGap;
    const float secondBottom = bottom;
    const float firstMiddle = 0.5F * (firstTop + firstBottom);
    const float secondMiddle = 0.5F * (secondTop + secondBottom);
    const std::string patchesSaid = std::format("{} x {}", patches, b.seen);
    const std::string latentsSaid = std::format("{} x {}", patches, b.latent);

    // A model told the motion sees both frames displaced as the probe moved, as from where the next frame is taken.
    const std::string_view displaced = b.toldTheMotion ? "\n\ndisplaced as the probe moved" : "";
    box(0, firstTop, firstBottom, ModelColours::frame, std::format("the frame before\n{} x {}{}", shown.geometry.width, shown.geometry.height, displaced));
    box(0, secondTop, secondBottom, ModelColours::frame, std::format("the last frame\n{} x {}{}", shown.geometry.width, shown.geometry.height, displaced));
    // Who computes a brick is said in its box where they are not all on one backend.
    const auto by = [&](std::size_t brick) { return shown.sharedOut ? std::format("\non {}", (*shown.sharedOut)[brick].by) : std::string{}; };
    box(1, firstTop, firstBottom, ModelColours::encoder, std::format("encoder\n{} > {} > {}{}", b.seen, b.encoderHidden, b.latent, by(0)));
    box(1, secondTop, secondBottom, ModelColours::encoder,
        timed ? std::format("encoder\nthe same weights\n\n{} each time, for both frames", took(times->seconds[0])) : std::string{"encoder\nthe same weights"});
    box(2, firstTop, secondBottom, ModelColours::predictor,
        std::format("predictor\n{} > {} > {}{}\n\nfor each patch: its two latents, the mean latent of each frame{}{}", b.predictorInputs, b.predictorHidden, b.latent, by(1),
                    b.toldTheMotion ? std::format(", and the motion told, {} numbers", b.motionFeatures) : std::string{},
                    timed ? std::format("\n\n{} each time", took(times->seconds[1])) : std::string{}));
    box(3, firstTop, secondBottom, ModelColours::decoder,
        std::format("decoder\n{} > {} > {}{}{}", b.latent, b.decoderHidden, b.pixels, by(2), timed ? std::format("\n\n{} each time", took(times->seconds[2])) : std::string{}));
    const std::string predictedSaid = std::format("the frame predicted\n{} x {}\n\n{} plus the change, kept between 0 and 1", shown.geometry.width, shown.geometry.height,
                                                  b.fromFilter ? "what a filter predicts from the two frames" : b.toldTheMotion ? "the last frame, displaced," : "the last frame");
    // The weights of the filter, at the foot of the box of what they predict: a square for each pixel around the one predicted.
    // They are drawn where the words of the box leave them the room, counted with letters and lines no smaller than those of the page.
    constexpr std::size_t side = PixelFilter::side;
    const float square = std::min(9.0F, (boxWidth - 24.0F) / static_cast<float>(2 * side));
    const float mapSide = square * static_cast<float>(side);
    const float footOfFilter = mapSide + 58.0F; // the maps, and up to three lines that say what they are
    const auto letters = static_cast<std::size_t>(std::max(1.0F, (boxWidth - 22.0F) / 6.5F));
    std::size_t lines = 0;
    for (const auto paragraph : std::views::split(predictedSaid, '\n')) {
        const auto length = static_cast<std::size_t>(std::ranges::distance(paragraph));
        lines += std::max<std::size_t>(1, (length + letters - 1) / letters) + (length > letters ? 1 : 0); // a line more, for words are not cut
    }
    const bool weighed = shown.filter.size() == PixelFilter::numbers && square >= 3.0F && secondBottom - firstTop >= footOfFilter + 14.0F * static_cast<float>(lines) + 12.0F;
    box(4, firstTop, secondBottom, ModelColours::frame, predictedSaid, weighed ? footOfFilter : 0.0F);
    if (weighed) {
        const float mapTop = secondBottom - 10.0F - mapSide;
        const float brightest = largestOf(std::span{shown.filter}.first(2 * side * side));
        for (std::size_t frame = 0; frame < 2; ++frame) { // the frame before on the left, as time goes
            const float mapLeft = left(4) + (frame == 0 ? 8.0F : boxWidth - 8.0F - mapSide);
            const std::size_t first = frame == 0 ? side * side : 0;
            for (std::size_t at = 0; at < side * side; ++at) {
                const float weight = shown.filter[first + at];
                const float x = mapLeft + square * static_cast<float>(at % side);
                const float y = mapTop + square * static_cast<float>(at / side);
                shapes.push_back({.x0 = x, .y0 = y, .x1 = x + square, .y1 = y + square, .radius = 0.0F,
                                  .colour = between(ModelColours::nothing, weight < 0.0F ? ModelColours::darker : ModelColours::lighter, brightest > 0.0F ? std::abs(weight) / brightest : 0.0F)});
            }
        }
        words("the filter, on the frame before and on the last", left(4) + 7.0F, mapTop - 47.0F, left(4) + boxWidth - 4.0F, mapTop - 3.0F, CaptionPlace::Foot);
    }
    link(0, firstMiddle, patchesSaid);
    link(0, secondMiddle, patchesSaid);
    link(1, firstMiddle, latentsSaid, shown.crosses(0, 1));
    link(1, secondMiddle, latentsSaid, shown.crosses(0, 1));
    link(2, 0.5F * (firstMiddle + secondMiddle), latentsSaid, shown.crosses(1, 2));
    link(3, 0.5F * (firstMiddle + secondMiddle), patchesSaid);
    if (passes) {
        // A map under a link: a square for each patch, where the patch is in the frame.
        const auto map = [&](std::size_t from, float y, float room, const std::vector<float>& values, float brightest, std::uint32_t above, std::uint32_t below) {
            const float cell = std::min((gap - 6.0F) / static_cast<float>(across), (room - 12.0F) / static_cast<float>(down));
            if (cell < 1.0F) {
                return;
            }
            const float x0 = left(from) + boxWidth + 0.5F * (gap - cell * static_cast<float>(across));
            for (std::size_t patch = 0; patch < values.size(); ++patch) {
                const float x = x0 + cell * static_cast<float>(patch % across);
                const float top_ = y + 8.0F + cell * static_cast<float>(patch / across);
                const float part = brightest > 0.0F ? std::min(1.0F, std::abs(values[patch]) / brightest) : 0.0F;
                shapes.push_back({.x0 = x, .y0 = top_, .x1 = x + cell, .y1 = top_ + cell, .radius = 0.0F,
                                  .colour = between(ModelColours::nothing, values[patch] < 0.0F ? below : above, part)});
            }
        };
        const float latent = passing->mostOfALatent();
        const float middle = 0.5F * (firstMiddle + secondMiddle);
        map(1, firstMiddle, 0.5F * rowHeight, passing->before, latent, ModelColours::encoder, ModelColours::encoder);
        map(1, secondMiddle, 0.5F * rowHeight, passing->ofLast, latent, ModelColours::encoder, ModelColours::encoder);
        map(2, middle, bottom - middle, passing->predicted, latent, ModelColours::predictor, ModelColours::predictor);
        map(3, middle, bottom - middle, passing->change, passing->mostOfAChange(), ModelColours::lighter, ModelColours::darker);
    }
    return drawing;
}

} // namespace worldbolt::app
