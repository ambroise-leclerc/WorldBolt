// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.models.learned
// Role: the first learned world model of the workshop, assembled from the bricks of the compute
//       engine (ADR-006). The patch predictor is a small latent predictor of the JEPA family with
//       a decoder, so that it is scored in image space like any other model (ADR-005):
//
//         encoder    a patch of pixels                          -> a latent
//         predictor  the latents of a patch at t-1 and t, and
//                    the mean latents of the frame at t-1 and t -> the latent of the patch at t+1
//         decoder    a latent                                   -> the change of the patch from t to t+1
//
//       The predicted frame is the last frame plus the decoded change, clamped to [0, 1].
//
//       A second format of weights is told how the probe moves (ADR-007). Before anything is
//       computed, the two frames are displaced across as the probe moved, so that each is seen as
//       from where the next frame will be taken; the predictor is also given how far each was
//       displaced. What the model learns is then what is left once the known motion is taken out.
//       Told nothing, it displaces nothing.
//
//       A third format also lets the encoder see a margin of pixels around each patch, so that a
//       pixel at the edge of a patch is predicted with what is around it. The decoder still gives
//       the change of the patch alone.
//
//       A fourth starts from a filter instead of the last frame: the weights hold those of a
//       weighted sum of the pixels around each pixel in the two frames (worldbolt.models.filter),
//       and the decoded change is added to the frame that sum predicts. What the model learns is
//       then what such a sum misses.
//
//       Weights are trained by the workshop's own trainer (worldbolt.training); those of the
//       first three versions were trained by tools/train/train_patch_predictor.py.

export module worldbolt.models.learned;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.terms;
import worldbolt.models;
import worldbolt.models.filter;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.bricks;
import worldbolt.compute.safetensors;

export namespace worldbolt {

/// How the probe moved between the frames of a step of a model, in columns of the image, to the
/// right when positive.
struct ImageMotion {
    double toLast{0.0}; ///< Between the frame before and the last one.
    double toNext{0.0}; ///< Between the last frame and the one to predict.
};

class PatchPredictor final : public WorldModel {
public:
    /// What the metadata of a weights file must say its format is: this one, of a model that is
    /// told nothing, or `formatWithActions`.
    static constexpr std::string_view format = "worldbolt.patch-predictor.v1";
    /// The format of a model that is told how the probe moves.
    static constexpr std::string_view formatWithActions = "worldbolt.patch-predictor.v2";
    /// The format of a model that is told how the probe moves and whose encoder sees around each patch: its metadata
    /// also state its `margin`, the pixels seen on each side. Outside a frame, the pixels of its edge are seen again.
    static constexpr std::string_view formatWithMargin = "worldbolt.patch-predictor.v3";
    /// The format of a model that is told how the probe moves and adds its change to the frame a filter predicts from the two
    /// it is given, not to the last one: the weights hold those of the filter, `filter` (`PixelFilter`). It may have a margin.
    static constexpr std::string_view formatWithFilter = "worldbolt.patch-predictor.v4";
    /// What a model told the motion gives its predictor beside the latents: how far the last
    /// frame and the one before were displaced, in columns, and for each the part of a column
    /// left over, which is how much its columns were mixed.
    static constexpr std::size_t motionFeatures = 4;

    using Motion = ImageMotion;

    /// Who computes each brick, in the order they are computed: the encoder, the predictor, the decoder. Several may be one
    /// backend. What passes from a brick to the next is fetched from the one and placed on the other where they differ:
    /// a transfer that is asked for, and that each backend says (ADR-012).
    using Backends = std::array<std::shared_ptr<const compute::Backend>, 3>;

    /// The row a model told the motion gives its predictor for a step, the same for every patch.
    [[nodiscard]] static std::array<float, motionFeatures> featuresOf(Motion motion) noexcept {
        const double last = std::isfinite(motion.toNext) ? motion.toNext : 0.0;
        const double before = std::isfinite(motion.toLast) ? last + motion.toLast : last;
        return {static_cast<float>(last), static_cast<float>(before), static_cast<float>(last - std::floor(last)),
                static_cast<float>(before - std::floor(before))};
    }

    /// Assembles the model from the content of a weights file. Fails with Format when the file is
    /// not of this model, when its layers do not fit each other, or when it states terms of use
    /// that cannot be told. `metresPerColumn` is what one
    /// column of the frames covers across: what turns the motion of the probe a model is told into
    /// a displacement of its frames. With 0, a model told a motion displaces nothing.
    [[nodiscard]] static Result<std::unique_ptr<PatchPredictor>> create(const compute::WeightsFile& weights,
                                                                        std::shared_ptr<const compute::Backend> backend,
                                                                        double metresPerColumn = 0.0) {
        return create(weights, Backends{backend, backend, backend}, metresPerColumn);
    }

    /// The same, each brick on a backend of its own.
    [[nodiscard]] static Result<std::unique_ptr<PatchPredictor>> create(const compute::WeightsFile& weights, Backends backends,
                                                                        double metresPerColumn = 0.0) {
        if (std::ranges::contains(backends, nullptr)) {
            return fail(ErrorCode::InvalidArgument, "a learned model needs a backend to compute with");
        }
        const auto declared = weights.metadata.find("format");
        if (declared == weights.metadata.end() || !std::ranges::contains(std::array{format, formatWithActions, formatWithMargin, formatWithFilter}, declared->second)) {
            return fail(ErrorCode::Format, std::format("the weights are not those of a patch predictor ('{}', '{}', '{}' or '{}' is expected as their format)",
                                                       format, formatWithActions, formatWithMargin, formatWithFilter));
        }
        const bool withMargin = declared->second == formatWithMargin;
        const bool withFilter = declared->second == formatWithFilter;
        const bool withActions = declared->second != format;
        if (!std::isfinite(metresPerColumn) || metresPerColumn < 0.0) {
            return fail(ErrorCode::InvalidArgument, "what a column covers is a finite number of metres, or 0 when it is not known");
        }
        const auto stated = [&](std::string_view name) {
            const auto found = weights.metadata.find(name);
            std::size_t value = 0;
            if (found != weights.metadata.end()) {
                const std::string& text = found->second;
                const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
                if (error != std::errc{} || end != text.data() + text.size()) {
                    value = 0;
                }
            }
            return value;
        };
        const std::size_t patch = stated("patch");
        if (patch == 0 || patch > 256) {
            return fail(ErrorCode::Format, "the weights do not state a usable patch size");
        }
        const std::size_t margin = stated("margin");
        if ((withFilter ? weights.metadata.contains("margin") : withMargin) != (margin != 0) || margin > patch) {
            return fail(ErrorCode::Format, "the weights do not state a usable margin around a patch");
        }
        std::vector<float> filter;
        if (withFilter) {
            const compute::Tensor* const held = weights.find("filter");
            if (held == nullptr) {
                return fail(ErrorCode::Format, "the weights do not hold the filter they start from");
            }
            // The program computes with them, as the backend of the decoder keeps a number: in 16 bits where every tensor is.
            auto kept = backends[2]->place(compute::Tensor{*held});
            if (kept) {
                kept = backends[2]->fetch(std::move(*kept));
            }
            if (!kept) {
                return std::unexpected(kept.error());
            }
            const auto numbers = kept->floats();
            if (!numbers || numbers->size() != PixelFilter::numbers || !std::ranges::all_of(*numbers, [](float number) { return std::isfinite(number); })) {
                return fail(ErrorCode::Format, std::format("the weights do not hold the {} finite numbers of the filter they start from", PixelFilter::numbers));
            }
            filter.assign(numbers->begin(), numbers->end());
        }
        auto terms = termsOf(weights.metadata);
        if (!terms) {
            return std::unexpected(terms.error());
        }
        auto encoder = compute::Mlp::load(weights, "encoder");
        auto predictor = compute::Mlp::load(weights, "predictor");
        auto decoder = compute::Mlp::load(weights, "decoder");
        if (!encoder || !predictor || !decoder) {
            return std::unexpected(!encoder ? encoder.error() : !predictor ? predictor.error() : decoder.error());
        }
        const std::size_t pixels = patch * patch;
        const std::size_t latent = encoder->outputs();
        if (encoder->inputs() != (patch + 2 * margin) * (patch + 2 * margin) || predictor->inputs() != 4 * latent + (withActions ? motionFeatures : 0) ||
            predictor->outputs() != decoder->inputs() || decoder->outputs() != pixels) {
            return fail(ErrorCode::Format, "the layers of the weights do not fit a patch predictor");
        }
        // The weights of a brick go where its backend computes, once.
        auto placedEncoder = std::move(*encoder).placedOn(*backends[0]);
        auto placedPredictor = std::move(*predictor).placedOn(*backends[1]);
        auto placedDecoder = std::move(*decoder).placedOn(*backends[2]);
        if (!placedEncoder || !placedPredictor || !placedDecoder) {
            return std::unexpected(!placedEncoder ? placedEncoder.error()
                                   : !placedPredictor ? placedPredictor.error() : placedDecoder.error());
        }
        std::unique_ptr<PatchPredictor> model{new PatchPredictor{std::move(*placedEncoder), std::move(*placedPredictor), std::move(*placedDecoder), patch, margin,
                                                                 weights.sha256, std::move(backends), withActions, metresPerColumn}};
        model->terms_ = std::move(*terms);
        model->filter_ = std::move(filter);
        return model;
    }

    /// Reads a weights file and assembles the model.
    [[nodiscard]] static Result<std::unique_ptr<PatchPredictor>> load(const std::filesystem::path& file,
                                                                      std::shared_ptr<const compute::Backend> backend,
                                                                      double metresPerColumn = 0.0) {
        const auto weights = compute::readSafetensors(file);
        if (!weights) {
            return std::unexpected(weights.error());
        }
        return create(*weights, std::move(backend), metresPerColumn);
    }

    [[nodiscard]] std::string_view name() const noexcept override {
        return withActions_ ? "patch predictor told the probe's motion" : "patch predictor";
    }

    /// Whether these weights are of the model that is told how the probe moves.
    [[nodiscard]] bool usesActions() const noexcept override { return withActions_; }
    /// What one column covers across, as the model was last told. 0: not known.
    [[nodiscard]] double metresPerColumn() const noexcept { return metresPerColumn_; }
    /// Tells the model what one column of the stream it is given covers across. A number that is
    /// not a positive one means that it is not known: a motion in metres then moves nothing.
    void seesColumnsOf(double metres) noexcept { metresPerColumn_ = std::isfinite(metres) && metres > 0.0 ? metres : 0.0; }

    /// The SHA-256 digest of the weights file: what identifies this model.
    [[nodiscard]] const std::string& weightsDigest() const noexcept { return digest_; }
    /// The terms the weights file states for its use, or nothing when it states none (ADR-022).
    [[nodiscard]] const std::optional<Terms>& terms() const noexcept { return terms_; }
    /// What gives the prediction: the backend of the decoder, and of every brick when they are not told apart.
    [[nodiscard]] const compute::Backend& backend() const noexcept { return *backends_[2]; }
    /// Who computes each brick.
    [[nodiscard]] const Backends& backends() const noexcept { return backends_; }
    /// Whether one backend computes every brick.
    [[nodiscard]] bool computedByOne() const noexcept { return backends_[0] == backends_[1] && backends_[1] == backends_[2]; }
    [[nodiscard]] std::size_t patch() const noexcept { return patch_; }

    [[nodiscard]] Result<void> observe(const Frame& frame) override {
        if (last_ && last_->geometry() != frame.geometry()) {
            return fail(ErrorCode::ShapeMismatch, "the geometry changed during the stream");
        }
        if (frame.geometry().width % patch_ != 0 || frame.geometry().height % patch_ != 0) {
            return fail(ErrorCode::ShapeMismatch,
                        std::format("the patch predictor needs sides that are multiples of {}, not {}x{}", patch_,
                                    frame.geometry().width, frame.geometry().height));
        }
        previous_ = std::move(last_);
        last_ = frame;
        // The action told before this frame was predicted is the one that led to it.
        ledToLast_ = told_;
        told_ = {};
        return {};
    }

    /// What was done since the last frame observed. A model that is not of the format with
    /// actions keeps it and does nothing with it.
    void act(const Action& action) override { told_ = action; }

    /// A horizon beyond 1 is reached by feeding the model its own predictions; the probe is then
    /// taken to keep moving as it was last told.
    [[nodiscard]] Result<Frame> predict(std::uint32_t horizon) const override {
        if (horizon == 0) {
            return fail(ErrorCode::InvalidArgument, "the horizon of a prediction is at least 1");
        }
        if (!last_ || !previous_) {
            return fail(ErrorCode::NotReady, "the patch predictor needs two observed frames");
        }
        Frame before = *previous_;
        Frame current = *last_;
        const double toNext = columnsOf(told_);
        // What an executor holds of a prediction is that of the frame to come: a prediction asked further ahead does
        // not take its place, or whoever shows the prediction from where it was computed would show another frame.
        const std::optional<HeldPrediction> held = held_;
        const auto keep = [&](Result<Frame> result) {
            if (horizon > 1) {
                held_ = held;
            }
            return result;
        };
        for (std::uint32_t h = 0; h < horizon; ++h) {
            auto next = step(before, current, {.toLast = h == 0 ? columnsOf(ledToLast_) : toNext, .toNext = toNext});
            if (!next) {
                return keep(std::move(next));
            }
            before = std::move(current);
            current = std::move(*next);
        }
        current.setSequence(last_->sequence() + horizon);
        current.setTime(last_->time() + (last_->time() - previous_->time()) * horizon);
        return keep(std::move(current));
    }

    /// Carried in the latent space, seen from where the next step leaves the probe (`ahead`).
    [[nodiscard]] Result<Frame> predictHeld(std::uint32_t horizon) const override {
        if (horizon <= 1) {
            return predict(horizon);
        }
        if (!last_ || !previous_) {
            return fail(ErrorCode::NotReady, "the patch predictor needs two observed frames");
        }
        auto frames = ahead(*previous_, *last_, horizon, {.toLast = columnsOf(ledToLast_), .toNext = columnsOf(told_)});
        if (!frames) {
            return std::unexpected(frames.error());
        }
        Frame expected = std::move(frames->back());
        expected.setSequence(last_->sequence() + horizon);
        expected.setTime(last_->time() + (last_->time() - previous_->time()) * horizon);
        return expected;
    }

    void reset() noexcept override {
        last_.reset();
        previous_.reset();
        held_.reset();
        told_ = {};
        ledToLast_ = {};
    }

    /// A frame the model computed, where it was computed: one row for each patch of `patch` by
    /// `patch` pixels, the patches in the order of the rows of the frame.
    struct HeldPrediction {
        compute::Tensor rowsOfPatches;
        std::size_t patch{0};
        FrameGeometry geometry{};
    };

    /// The last frame `step` computed, as the executor of the model's backend holds it. Nothing
    /// when the backend computes in host memory the program reads, where the frame `predict`
    /// gave is all there is, and nothing before the first step or after a reset.
    [[nodiscard]] const std::optional<HeldPrediction>& heldPrediction() const noexcept { return held_; }

    /// The names the bricks of the model have in a stream of events, as parts of a step.
    static constexpr std::array<std::string_view, 3> brickNames{"brick encoder", "brick predictor", "brick decoder"};

    /// Where the time of a prediction goes, on the clock of the machine: spans that follow each
    /// other without a gap, from when the prediction is asked to when it is a frame, so that they
    /// add up to it. The frames are displaced and cut into patches; the patches are placed where
    /// the backend computes; its operations are asked, which on a backend that computes at once is
    /// computing them, and on one that records them is only writing them down; what passes between
    /// two bricks on different backends is waited for and placed there too. Then, where there
    /// is something to bring back (`compute::FetchTook`), the batch is handed over, waited for and
    /// brought back; and the rows of patches are put back as an image.
    static constexpr std::array<std::string_view, 7> stageNames{"prediction cut",  "prediction place",      "prediction ask",     "prediction hand over",
                                                                "prediction wait", "prediction bring back", "prediction put back"};

    /// From now on the model says what each of its bricks took, in `events`, and each stage of a
    /// prediction that was made, all at its end: a prediction that fails says none. A brick is a part for the
    /// encoder, which both frames go through, one for the predictor with what it is given, and one
    /// for the decoder, at each step. On a backend that computes an operation when it is asked for,
    /// the model reads its own clock around each. On one that records its kernels and computes them
    /// together, that would not be the time a brick takes: the backend is told where each starts
    /// and ends, and says what the adapter took, in the stream it was made with, when it can
    /// (`Backend::timesParts`). `events` is then to be that stream. The model never reads it.
    void tellBricks(std::shared_ptr<EventStream> events) {
        bricksTo_ = std::move(events);
        if (bricksTo_) {
            for (std::size_t brick = 0; brick < brickNames.size(); ++brick) {
                brickNumbers_[brick] = bricksTo_->name(brickNames[brick]);
            }
            for (std::size_t stage = 0; stage < stageNames.size(); ++stage) {
                stageNumbers_[stage] = bricksTo_->name(stageNames[stage]);
            }
        }
    }

    /// What gives the prediction, for whoever must keep it: a held prediction is drawn by the
    /// backend that holds it and by no other.
    [[nodiscard]] const std::shared_ptr<const compute::Backend>& sharedBackend() const noexcept { return backends_[2]; }

    /// The frame that follows `previous` and `last`, with the sequence number and time of `last`.
    /// A model told the motion of the probe first displaces both frames by `motion`, as seen from
    /// where the next frame is taken; a model that is not ignores `motion`.
    [[nodiscard]] Result<Frame> step(const Frame& previous, const Frame& last, Motion motion = {}) const {
        using Clock = std::chrono::steady_clock;
        const bool told = bricksTo_ != nullptr;
        const auto asked = told ? Clock::now() : Clock::time_point{};
        auto ahead = lookAhead(previous, last, motion, true);
        if (!ahead) {
            return std::unexpected(ahead.error());
        }
        const compute::Backend& compute = *backends_[2];
        const auto change = timed(2, true, [&] { return decoder_.apply(compute, ahead->toDecode); });
        if (!change) {
            return std::unexpected(change.error());
        }
        const auto sum = compute.add(ahead->current, *change);
        if (!sum) {
            return std::unexpected(sum.error());
        }
        auto bounded = compute.clamp(*sum, 0.0F, 1.0F);
        if (!bounded) {
            return std::unexpected(bounded.error());
        }
        // Where an executor holds the frame, it is kept there for whoever shows it: bringing it
        // back for the session is then the only time it crosses to host memory.
        if (bounded->heldElements() != nullptr) {
            held_ = HeldPrediction{.rowsOfPatches = *bounded, .patch = patch_, .geometry = ahead->geometry};
        } else {
            held_.reset();
        }
        const auto written = told ? Clock::now() : Clock::time_point{};
        compute::FetchTook fetching;
        const auto readable = compute.fetchTimed(std::move(*bounded), fetching);
        if (!readable) {
            return std::unexpected(readable.error());
        }
        const auto back = told ? Clock::now() : Clock::time_point{};
        auto predicted = frame(*readable, last);
        if (told && predicted) {
            const auto in = [](Clock::duration span) { return std::chrono::duration_cast<std::chrono::nanoseconds>(span); };
            // What a fetch took beside its three spans, the call itself, is of its last one: nothing falls between two stages.
            const std::array<std::chrono::nanoseconds, stageNames.size()> took{in(ahead->cutAt - asked),
                                                                               in(ahead->placedAt - ahead->cutAt),
                                                                               in(written - ahead->placedAt),
                                                                               fetching.handingOver,
                                                                               fetching.waiting,
                                                                               in(back - written) - fetching.handingOver - fetching.waiting,
                                                                               in(Clock::now() - back)};
            for (std::size_t stage = 0; stage < took.size(); ++stage) {
                bricksTo_->publish({.kind = EventKind::Part, .what = stageNumbers_[stage], .took = took[stage]});
            }
        }
        return predicted;
    }

    /// The `steps` frames that follow `previous` and `last`, each with the sequence number and time
    /// of `last`. The first is the frame `step` gives. The others are carried in the latent space:
    /// the latent the predictor gave stands for the latent of the frame it predicted, the
    /// predictor is asked again, and the changes the decoder gives are added one after the other
    /// to the last frame; no frame is encoded after the first two. A model that starts from a filter
    /// adds each change to what the filter makes of the two frames before that one, themselves
    /// predicted, for its changes are what is missing from the filter and not from the last frame.
    ///
    /// `after` is how the probe moves after the first of them, in columns: its first value is the
    /// motion between the first frame ahead and the second. Nothing is said to stay in place.
    /// A latent cannot be displaced as a frame is, so everything is predicted as seen from where
    /// the first step left the probe, and only what comes out is displaced: a frame is the last
    /// one displaced by the whole motion, once, with the changes displaced by what came after
    /// the first step. A model told no motion ignores it.
    [[nodiscard]] Result<std::vector<Frame>> ahead(const Frame& previous, const Frame& last, std::size_t steps, Motion motion = {},
                                                   std::span<const double> after = {}) const {
        std::vector<Frame> frames;
        if (steps == 0) {
            return frames;
        }
        // Frames carried ahead in the latent space are not the prediction of a step: the encoder runs once for several
        // frames and the decoder once for each, so that their bricks are not said as those of a prediction.
        auto first = lookAhead(previous, last, motion);
        if (!first) {
            return std::unexpected(first.error());
        }
        const compute::Backend& compute = *backends_[2];
        const std::size_t count = first->current.shape()[0];
        compute::Tensor latentBefore = std::move(first->latentCurrent);
        compute::Tensor latentCurrent = std::move(first->latentNext);
        compute::Tensor toDecode = std::move(first->toDecode);
        compute::Tensor changed = std::move(first->current); // the last frame and every change so far, not clamped
        frames.reserve(steps);
        double movedAfter = 0.0; // how far the probe is from where the first step left it, in columns
        // The two frames a filter is given for the next one, both seen from where the first step leaves the probe.
        std::optional<Frame> seenBefore;
        std::optional<Frame> seenLast;
        if (!filter_.empty()) {
            seenLast = shiftedAcross(last, motion.toNext);
        }
        for (std::size_t step = 0; step < steps; ++step) {
            const auto change = decoder_.apply(compute, toDecode);
            if (!change) {
                return std::unexpected(change.error());
            }
            if (step != 0 && !filter_.empty()) {
                auto filteredNext = patches(filtered<float>(*seenLast, *seenBefore, filter_), 0);
                if (!filteredNext) {
                    return std::unexpected(filteredNext.error());
                }
                auto placed = compute.place(std::move(*filteredNext));
                if (!placed) {
                    return std::unexpected(placed.error());
                }
                changed = std::move(*placed);
            }
            auto sum = compute.add(changed, *change);
            if (!sum) {
                return std::unexpected(sum.error());
            }
            changed = std::move(*sum);
            if (withActions_ && step != 0 && step <= after.size() && std::isfinite(after[step - 1])) {
                movedAfter += after[step - 1];
            }
            if (movedAfter != 0.0) {
                auto seen = seenFurther(changed, last, motion.toNext, movedAfter);
                if (!seen) {
                    return std::unexpected(seen.error());
                }
                frames.push_back(std::move(*seen));
            }
            if (movedAfter == 0.0 || (!filter_.empty() && step + 1 != steps)) {
                auto bounded = compute.clamp(changed, 0.0F, 1.0F);
                if (!bounded) {
                    return std::unexpected(bounded.error());
                }
                const auto readable = compute.fetch(std::move(*bounded));
                if (!readable) {
                    return std::unexpected(readable.error());
                }
                auto predicted = frame(*readable, last);
                if (!predicted) {
                    return std::unexpected(predicted.error());
                }
                if (!filter_.empty()) {
                    seenBefore = std::move(seenLast);
                    seenLast = *predicted;
                }
                if (movedAfter == 0.0) {
                    frames.push_back(std::move(*predicted));
                }
            }
            if (step + 1 == steps) {
                break;
            }
            // At the second step the frame before is the last one, displaced as it was; seen from there, nothing moves after.
            auto next = predictedFrom(latentBefore, latentCurrent, count, step == 0 ? Motion{.toLast = motion.toNext, .toNext = 0.0} : Motion{});
            if (!next) {
                return std::unexpected(next.error());
            }
            latentBefore = std::move(latentCurrent);
            latentCurrent = std::move(*next);
            auto carried = carry(latentCurrent, 1, 2);
            if (!carried) {
                return std::unexpected(carried.error());
            }
            toDecode = std::move(*carried);
        }
        return frames;
    }

    /// The latents of a step, brought to where the program reads them (ADR-006, point 9): one row
    /// for each patch, the patches in the order of the rows of the frame. They are for inspection
    /// and for measures of their own, never the basis of a comparison between two models.
    struct StepLatents {
        compute::Tensor before;    ///< What the encoder gives of the frame before the last.
        compute::Tensor ofLast;    ///< And of the last frame.
        compute::Tensor predicted; ///< What the predictor gives for the frame to come: what the decoder turns into a change.
    };

    /// The latents of the step `step` would compute from the same frames and motion. It computes
    /// them again and brings them back: it is asked by whoever looks, not by a session, and it
    /// leaves the model as it was.
    [[nodiscard]] Result<StepLatents> latents(const Frame& previous, const Frame& last, Motion motion = {}) const {
        auto ahead = lookAhead(previous, last, motion);
        if (!ahead) {
            return std::unexpected(ahead.error());
        }
        const compute::Backend& compute = *backends_[1]; // the latents are where the predictor computes
        auto before = compute.fetch(std::move(ahead->latentBefore));
        auto ofLast = compute.fetch(std::move(ahead->latentCurrent));
        auto predicted = compute.fetch(std::move(ahead->latentNext));
        if (!before || !ofLast || !predicted) {
            return std::unexpected(!before ? before.error() : !ofLast ? ofLast.error() : predicted.error());
        }
        return StepLatents{.before = std::move(*before), .ofLast = std::move(*ofLast), .predicted = std::move(*predicted)};
    }

    /// The latents of the step the model predicts from now: of the two frames it last observed and
    /// of what it was told since. NotReady until it has observed two frames.
    [[nodiscard]] Result<StepLatents> latentsOfPrediction() const {
        if (!last_ || !previous_) {
            return fail(ErrorCode::NotReady, "the patch predictor needs two observed frames");
        }
        return latents(*previous_, *last_, {.toLast = columnsOf(ledToLast_), .toNext = columnsOf(told_)});
    }

    /// What passes between the bricks for one prediction: its latents, and what the decoder made of
    /// the last of them, the change of each patch, before it is added and bounded.
    struct StepPasses {
        StepLatents latents;
        compute::Tensor change; ///< One row for each patch, one number for each of its pixels.
    };

    /// What passed between the bricks for the prediction the model gives now, of the two frames it
    /// last observed and of what it was told since: asked between a prediction and the frame that
    /// follows, it is what that prediction was made of. It is computed again, brought back and said
    /// to no stream as the bricks of a prediction. NotReady until the model has observed two frames.
    [[nodiscard]] Result<StepPasses> passesOfPrediction() const {
        if (!last_ || !previous_) {
            return fail(ErrorCode::NotReady, "the patch predictor needs two observed frames");
        }
        auto ahead = lookAhead(*previous_, *last_, {.toLast = columnsOf(ledToLast_), .toNext = columnsOf(told_)});
        if (!ahead) {
            return std::unexpected(ahead.error());
        }
        const compute::Backend& compute = *backends_[1];
        auto decoded = decoder_.apply(*backends_[2], ahead->toDecode);
        if (!decoded) {
            return std::unexpected(decoded.error());
        }
        auto before = compute.fetch(std::move(ahead->latentBefore));
        auto ofLast = compute.fetch(std::move(ahead->latentCurrent));
        auto predicted = compute.fetch(std::move(ahead->latentNext));
        auto change = backends_[2]->fetch(std::move(*decoded));
        for (const auto* fetched : {&before, &ofLast, &predicted, &change}) {
            if (!*fetched) {
                return std::unexpected(fetched->error());
            }
        }
        return StepPasses{.latents = {.before = std::move(*before), .ofLast = std::move(*ofLast), .predicted = std::move(*predicted)}, .change = std::move(*change)};
    }

    /// The weights of the filter whose frame the change is added to, as `PixelFilter` orders them. Empty when it is added to the last frame.
    [[nodiscard]] std::span<const float> filter() const noexcept { return filter_; }

    /// The size of a latent: what the encoder gives of one patch.
    [[nodiscard]] std::size_t latentSize() const noexcept { return encoder_.outputs(); }

    /// The sizes of the three bricks of the model, as its weights give them: what goes into each
    /// row of a brick, the width of its hidden layer, and what comes out.
    struct Bricks {
        std::size_t patch{0};            ///< The side of a patch, in pixels.
        std::size_t pixels{0};           ///< Of a patch: what the decoder gives.
        std::size_t margin{0};           ///< The pixels the encoder sees on each side of a patch. 0 when it sees the patch alone.
        bool fromFilter{false};          ///< The change is added to the frame a filter predicts, not to the last one.
        std::size_t seen{0};             ///< What the encoder takes: the pixels of a patch and of its margin.
        std::size_t latent{0};           ///< What the encoder gives of a patch, and the predictor for the frame to come.
        std::size_t encoderHidden{0};
        std::size_t predictorInputs{0};  ///< Four latents, and the motion when the model is told one.
        std::size_t predictorHidden{0};
        std::size_t decoderHidden{0};
        bool toldTheMotion{false};
        std::size_t motionFeatures{0};   ///< The numbers the model is told of the motion. 0 when it is told nothing.
    };
    [[nodiscard]] Bricks bricks() const noexcept {
        return {.patch = patch_,
                .pixels = decoder_.outputs(),
                .margin = margin_,
                .fromFilter = !filter_.empty(),
                .seen = encoder_.inputs(),
                .latent = encoder_.outputs(),
                .encoderHidden = encoder_.first.outputs(),
                .predictorInputs = predictor_.inputs(),
                .predictorHidden = predictor_.first.outputs(),
                .decoderHidden = decoder_.first.outputs(),
                .toldTheMotion = withActions_,
                .motionFeatures = withActions_ ? motionFeatures : 0};
    }

private:
    PatchPredictor(compute::Mlp encoder, compute::Mlp predictor, compute::Mlp decoder, std::size_t patch, std::size_t margin, std::string digest,
                   Backends backends, bool withActions, double metresPerColumn)
        : encoder_{std::move(encoder)}, predictor_{std::move(predictor)}, decoder_{std::move(decoder)}, patch_{patch}, margin_{margin},
          digest_{std::move(digest)}, backends_{std::move(backends)}, withActions_{withActions}, metresPerColumn_{metresPerColumn} {}

    /// A step up to the latent of the frame to come. The latents are where the predictor computes, and the last frame and
    /// what the decoder is given where the decoder does.
    struct Ahead {
        FrameGeometry geometry{};
        compute::Tensor current;       ///< What the change is added to: the last frame, displaced when the model is told a motion, or what the filter makes of it.
        compute::Tensor latentBefore;
        compute::Tensor latentCurrent;
        compute::Tensor latentNext;
        compute::Tensor toDecode;      ///< The same, where the decoder computes.
        std::chrono::steady_clock::time_point cutAt{};    ///< When the frames were rows of patches. Read only when the prediction is told.
        std::chrono::steady_clock::time_point placedAt{}; ///< When they were where the backend computes. The same.
    };

    /// The part of a step `step` and `latents` have in common. With `ofAPrediction`, what its bricks
    /// take is said: the latents computed again for a view are not a prediction, and are not
    /// counted as one.
    [[nodiscard]] Result<Ahead> lookAhead(const Frame& previous, const Frame& last, Motion motion, bool ofAPrediction = false) const {
        if (previous.geometry() != last.geometry()) {
            return fail(ErrorCode::ShapeMismatch, "the two frames do not have the same geometry");
        }
        std::optional<Frame> alignedLast;
        if (withActions_) {
            alignedLast = shiftedAcross(last, motion.toNext);
        }
        const Frame& from = alignedLast ? *alignedLast : last;
        const FrameGeometry geometry = from.geometry();
        std::optional<Frame> alignedBefore;
        if (withActions_) {
            alignedBefore = shiftedAcross(previous, motion.toLast + motion.toNext);
        }
        const Frame& before = alignedBefore ? *alignedBefore : previous;
        auto patchesBefore = patches(before, margin_);
        auto patchesCurrent = patches(from, margin_);
        if (!patchesBefore || !patchesCurrent) {
            return std::unexpected(!patchesBefore ? patchesBefore.error() : patchesCurrent.error());
        }
        const compute::Backend& compute = *backends_[0];
        // An encoder that sees a margin is not given the rows the change is added to, nor is one whose model starts from a
        // filter: those are cut too, even where one backend computes both. The filter is computed by the program, as the
        // displacement of the frames is, and both are of the stage that cuts the frames.
        std::optional<compute::Tensor> addedTo;
        if (backends_[2] != backends_[0] || margin_ != 0 || !filter_.empty()) {
            auto alone = !filter_.empty() ? patches(filtered<float>(from, before, filter_), 0)
                         : margin_ != 0   ? patches(from, 0)
                                          : Result<compute::Tensor>{compute::Tensor{*patchesCurrent}};
            if (!alone) {
                return std::unexpected(alone.error());
            }
            addedTo = std::move(*alone);
        }
        const bool told = ofAPrediction && bricksTo_ != nullptr;
        const auto cutAt = told ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // The two frames go where the encoder computes, and the last one where the decoder does too, for the change is
        // added to it there; only the predicted frame comes back.
        std::optional<compute::Tensor> forTheDecoder;
        if (addedTo) {
            auto placed = backends_[2]->place(std::move(*addedTo));
            if (!placed) {
                return std::unexpected(placed.error());
            }
            forTheDecoder = std::move(*placed);
        }
        auto placedBefore = compute.place(std::move(*patchesBefore));
        auto current = compute.place(std::move(*patchesCurrent));
        if (!placedBefore || !current) {
            return std::unexpected(!placedBefore ? placedBefore.error() : current.error());
        }
        const auto placedAt = told ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const std::size_t count = current->shape()[0];
        // Both frames go through the one encoder: its part is the two together.
        Result<compute::Tensor> latentBefore = fail(ErrorCode::NotReady, "not encoded");
        auto latentCurrent = timed(0, ofAPrediction, [&] {
            latentBefore = encoder_.apply(compute, *placedBefore);
            return encoder_.apply(compute, *current);
        });
        if (!latentBefore || !latentCurrent) {
            return std::unexpected(!latentBefore ? latentBefore.error() : latentCurrent.error());
        }
        latentBefore = carry(std::move(*latentBefore), 0, 1);
        latentCurrent = carry(std::move(*latentCurrent), 0, 1);
        if (!latentBefore || !latentCurrent) {
            return std::unexpected(!latentBefore ? latentBefore.error() : latentCurrent.error());
        }
        auto latentNext = timed(1, ofAPrediction, [&] { return predictedFrom(*latentBefore, *latentCurrent, count, motion); });
        if (!latentNext) {
            return std::unexpected(latentNext.error());
        }
        auto toDecode = carry(*latentNext, 1, 2);
        if (!toDecode) {
            return std::unexpected(toDecode.error());
        }
        return Ahead{.geometry = geometry,
                     .current = forTheDecoder ? std::move(*forTheDecoder) : std::move(*current),
                     .latentBefore = std::move(*latentBefore),
                     .latentCurrent = std::move(*latentCurrent),
                     .latentNext = std::move(*latentNext),
                     .toDecode = std::move(*toDecode),
                     .cutAt = cutAt,
                     .placedAt = placedAt};
    }

    /// What a brick gave, where the next one computes: the same tensor when one backend computes both.
    [[nodiscard]] Result<compute::Tensor> carry(compute::Tensor tensor, std::size_t from, std::size_t to) const {
        if (backends_[from] == backends_[to]) {
            return tensor;
        }
        auto fetched = backends_[from]->fetch(std::move(tensor));
        if (!fetched) {
            return fetched;
        }
        return backends_[to]->place(std::move(*fetched));
    }

    /// Computes a brick, and says what it took when it is of a prediction, the model was given a
    /// stream and its backend computes at once. A brick that fails is not said.
    template <typename Brick>
    [[nodiscard]] Result<compute::Tensor> timed(std::size_t brick, bool ofAPrediction, Brick&& compute) const {
        if (!ofAPrediction || !bricksTo_) {
            return std::forward<Brick>(compute)();
        }
        if (!backends_[brick]->computesAtOnce()) {
            // The adapter times it, if it can, and its backend says it.
            backends_[brick]->startPart(brickNames[brick]);
            Result<compute::Tensor> recorded = std::forward<Brick>(compute)();
            if (recorded) {
                backends_[brick]->endPart();
            } else {
                backends_[brick]->dropPart();
            }
            return recorded;
        }
        const auto before = std::chrono::steady_clock::now();
        Result<compute::Tensor> result = std::forward<Brick>(compute)();
        if (result) {
            bricksTo_->publish({.kind = EventKind::Part,
                                .what = brickNumbers_[brick],
                                .took = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - before)});
        }
        return result;
    }

    /// What the predictor gives from the latents of two frames that follow each other, one row
    /// for each of `count` patches: the latent of the frame to come.
    [[nodiscard]] Result<compute::Tensor> predictedFrom(const compute::Tensor& latentBefore, const compute::Tensor& latentCurrent, std::size_t count,
                                                        Motion motion) const {
        const compute::Backend& compute = *backends_[1];
        const auto meanBefore = compute.meanOfRows(latentBefore);
        const auto meanCurrent = compute.meanOfRows(latentCurrent);
        if (!meanBefore || !meanCurrent) {
            return std::unexpected(!meanBefore ? meanBefore.error() : meanCurrent.error());
        }
        const auto contextBefore = compute.repeatRow(*meanBefore, count);
        const auto contextCurrent = compute.repeatRow(*meanCurrent, count);
        if (!contextBefore || !contextCurrent) {
            return std::unexpected(!contextBefore ? contextBefore.error() : contextCurrent.error());
        }
        std::array<const compute::Tensor*, 5> parts{&latentBefore, &latentCurrent, &*contextBefore, &*contextCurrent, nullptr};
        Result<compute::Tensor> told = fail(ErrorCode::NotReady, "no motion is told to this model");
        if (withActions_) {
            // How far the frames were displaced, one row, repeated for every patch.
            auto row = compute::Tensor::create({1, motionFeatures});
            if (!row) {
                return std::unexpected(row.error());
            }
            std::ranges::copy(featuresOf(motion), row->floats()->begin());
            const auto placed = compute.place(std::move(*row));
            if (!placed) {
                return std::unexpected(placed.error());
            }
            told = compute.repeatRow(*placed, count);
            if (!told) {
                return std::unexpected(told.error());
            }
            parts[4] = &*told;
        }
        const auto joined = compute.concatenateColumns(std::span{parts}.first(withActions_ ? 5 : 4));
        if (!joined) {
            return std::unexpected(joined.error());
        }
        return predictor_.apply(compute, *joined);
    }

    /// An action as a displacement of the image, in columns. 0 when the model does not know what a
    /// column covers: a motion in metres then moves nothing.
    [[nodiscard]] double columnsOf(const Action& action) const noexcept {
        return metresPerColumn_ > 0.0 ? action.probeLateralMetres / metresPerColumn_ : 0.0;
    }

    /// A frame ahead for a probe that went `movedAfter` columns further than the first step left it.
    /// `changed` is the last frame displaced by `toNext`, with every change so far added to it.
    [[nodiscard]] Result<Frame> seenFurther(const compute::Tensor& changed, const Frame& last, double toNext, double movedAfter) const {
        const auto readable = backends_[2]->fetch(compute::Tensor{changed});
        if (!readable) {
            return std::unexpected(readable.error());
        }
        auto changes = frame(*readable, last);
        if (!changes) {
            return changes;
        }
        const Frame firstSeen = shiftedAcross(last, toNext);
        std::ranges::transform(changes->pixels(), firstSeen.pixels(), changes->pixels().begin(), std::minus{});
        const Frame moved = shiftedAcross(*changes, movedAfter);
        Frame seen = shiftedAcross(last, toNext + movedAfter);
        std::ranges::transform(seen.pixels(), moved.pixels(), seen.pixels().begin(), [](float pixel, float change) { return std::clamp(pixel + change, 0.0F, 1.0F); });
        return seen;
    }

    /// The frame as one row per patch: patches in row-major order, and the pixels of a patch too, with `margin` more on each
    /// side of it. Outside the frame, those of its edge are seen again.
    [[nodiscard]] Result<compute::Tensor> patches(const Frame& frame, std::size_t margin) const {
        const std::size_t width = frame.geometry().width;
        const std::size_t height = frame.geometry().height;
        if (width % patch_ != 0 || height % patch_ != 0) {
            return fail(ErrorCode::ShapeMismatch,
                        std::format("the patch predictor needs sides that are multiples of {}, not {}x{}", patch_, width, height));
        }
        const std::size_t across = width / patch_;
        const std::size_t down = height / patch_;
        const std::size_t side = patch_ + 2 * margin;
        auto tensor = compute::Tensor::create({across * down, side * side});
        if (!tensor) {
            return tensor;
        }
        const auto rows = *tensor->floats();
        const auto pixels = frame.pixels();
        for (std::size_t py = 0; py < down; ++py) {
            for (std::size_t px = 0; px < across; ++px) {
                for (std::size_t y = 0; y < side; ++y) {
                    const std::size_t row = std::min(std::max(py * patch_ + y, margin) - margin, height - 1);
                    for (std::size_t x = 0; x < side; ++x) {
                        const std::size_t column = std::min(std::max(px * patch_ + x, margin) - margin, width - 1);
                        rows[(py * across + px) * side * side + y * side + x] = pixels[row * width + column];
                    }
                }
            }
        }
        return tensor;
    }

    /// The inverse of `patches`, into a copy of `like`.
    [[nodiscard]] Result<Frame> frame(const compute::Tensor& rowsOfPatches, const Frame& like) const {
        const auto rows = rowsOfPatches.floats();
        if (!rows) {
            return std::unexpected(rows.error());
        }
        Frame result = like;
        const std::size_t width = like.geometry().width;
        const std::size_t across = width / patch_;
        const std::size_t down = like.geometry().height / patch_;
        const auto pixels = result.pixels();
        for (std::size_t py = 0; py < down; ++py) {
            for (std::size_t px = 0; px < across; ++px) {
                for (std::size_t y = 0; y < patch_; ++y) {
                    for (std::size_t x = 0; x < patch_; ++x) {
                        pixels[(py * patch_ + y) * width + px * patch_ + x] = (*rows)[(py * across + px) * patch_ * patch_ + y * patch_ + x];
                    }
                }
            }
        }
        return result;
    }

    compute::Mlp encoder_;
    compute::Mlp predictor_;
    compute::Mlp decoder_;
    std::size_t patch_;
    std::size_t margin_; ///< The pixels the encoder sees on each side of a patch.
    std::vector<float> filter_; ///< Of the frame the change is added to. Empty: the change is added to the last frame.
    std::string digest_;
    std::optional<Terms> terms_{};
    std::shared_ptr<EventStream> bricksTo_;           ///< Where the bricks say what they took. Nothing: nowhere.
    std::array<std::uint32_t, 3> brickNumbers_{};     ///< The numbers of their names there.
    std::array<std::uint32_t, stageNames.size()> stageNumbers_{}; ///< And those of the stages of a prediction.
    Backends backends_; ///< Of the encoder, of the predictor and of the decoder.
    bool withActions_;
    double metresPerColumn_;
    Action told_{};      ///< What was done since the last frame observed: told before the next is predicted.
    Action ledToLast_{}; ///< What was done between the frame before and the last one.
    std::optional<Frame> last_;
    std::optional<Frame> previous_;
    mutable std::optional<HeldPrediction> held_; ///< Of the last step computed; `step` is const, as `predict` is.
};

} // namespace worldbolt
