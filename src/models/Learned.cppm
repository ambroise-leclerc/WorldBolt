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
//       The predicted frame is the last frame plus the decoded change, clamped to [0, 1]. Its
//       weights are trained by tools/train/train_patch_predictor.py.

export module worldbolt.models.learned;

import std;
import worldbolt.core;
import worldbolt.models;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.bricks;
import worldbolt.compute.safetensors;

export namespace worldbolt {

class PatchPredictor final : public WorldModel {
public:
    /// What the metadata of a weights file must say its format is.
    static constexpr std::string_view format = "worldbolt.patch-predictor.v1";

    /// Assembles the model from the content of a weights file. Fails with Format when the file is
    /// not of this model or when its layers do not fit each other.
    [[nodiscard]] static Result<std::unique_ptr<PatchPredictor>> create(const compute::WeightsFile& weights,
                                                                        std::shared_ptr<const compute::Backend> backend) {
        if (backend == nullptr) {
            return fail(ErrorCode::InvalidArgument, "a learned model needs a backend to compute with");
        }
        const auto declared = weights.metadata.find("format");
        if (declared == weights.metadata.end() || declared->second != format) {
            return fail(ErrorCode::Format, std::format("the weights are not those of a patch predictor ('{}' is expected as their format)", format));
        }
        const auto patchText = weights.metadata.find("patch");
        std::size_t patch = 0;
        if (patchText != weights.metadata.end()) {
            const std::string& text = patchText->second;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), patch);
            if (error != std::errc{} || end != text.data() + text.size()) {
                patch = 0;
            }
        }
        if (patch == 0 || patch > 256) {
            return fail(ErrorCode::Format, "the weights do not state a usable patch size");
        }
        auto encoder = compute::Mlp::load(weights, "encoder");
        auto predictor = compute::Mlp::load(weights, "predictor");
        auto decoder = compute::Mlp::load(weights, "decoder");
        if (!encoder || !predictor || !decoder) {
            return std::unexpected(!encoder ? encoder.error() : !predictor ? predictor.error() : decoder.error());
        }
        const std::size_t pixels = patch * patch;
        const std::size_t latent = encoder->outputs();
        if (encoder->inputs() != pixels || predictor->inputs() != 4 * latent || predictor->outputs() != decoder->inputs() ||
            decoder->outputs() != pixels) {
            return fail(ErrorCode::Format, "the layers of the weights do not fit a patch predictor");
        }
        // The weights go where the backend computes, once.
        auto placedEncoder = std::move(*encoder).placedOn(*backend);
        auto placedPredictor = std::move(*predictor).placedOn(*backend);
        auto placedDecoder = std::move(*decoder).placedOn(*backend);
        if (!placedEncoder || !placedPredictor || !placedDecoder) {
            return std::unexpected(!placedEncoder ? placedEncoder.error()
                                   : !placedPredictor ? placedPredictor.error() : placedDecoder.error());
        }
        return std::unique_ptr<PatchPredictor>{new PatchPredictor{std::move(*placedEncoder), std::move(*placedPredictor),
                                                                  std::move(*placedDecoder), patch, weights.sha256,
                                                                  std::move(backend)}};
    }

    /// Reads a weights file and assembles the model.
    [[nodiscard]] static Result<std::unique_ptr<PatchPredictor>> load(const std::filesystem::path& file,
                                                                      std::shared_ptr<const compute::Backend> backend) {
        const auto weights = compute::readSafetensors(file);
        if (!weights) {
            return std::unexpected(weights.error());
        }
        return create(*weights, std::move(backend));
    }

    [[nodiscard]] std::string_view name() const noexcept override { return "patch predictor"; }

    /// The SHA-256 digest of the weights file: what identifies this model.
    [[nodiscard]] const std::string& weightsDigest() const noexcept { return digest_; }
    [[nodiscard]] const compute::Backend& backend() const noexcept { return *backend_; }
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
        return {};
    }

    /// A horizon beyond 1 is reached by feeding the model its own predictions.
    [[nodiscard]] Result<Frame> predict(std::uint32_t horizon) const override {
        if (horizon == 0) {
            return fail(ErrorCode::InvalidArgument, "the horizon of a prediction is at least 1");
        }
        if (!last_ || !previous_) {
            return fail(ErrorCode::NotReady, "the patch predictor needs two observed frames");
        }
        Frame before = *previous_;
        Frame current = *last_;
        for (std::uint32_t h = 0; h < horizon; ++h) {
            auto next = step(before, current);
            if (!next) {
                return next;
            }
            before = std::move(current);
            current = std::move(*next);
        }
        current.setSequence(last_->sequence() + horizon);
        current.setTime(last_->time() + (last_->time() - previous_->time()) * horizon);
        return current;
    }

    void reset() noexcept override {
        last_.reset();
        previous_.reset();
        held_.reset();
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

    /// What computes the model, for whoever must keep it: a held prediction is drawn by the
    /// backend that holds it and by no other.
    [[nodiscard]] const std::shared_ptr<const compute::Backend>& sharedBackend() const noexcept { return backend_; }

    /// The frame that follows `previous` and `last`, with the sequence number and time of `last`.
    [[nodiscard]] Result<Frame> step(const Frame& previous, const Frame& last) const {
        if (previous.geometry() != last.geometry()) {
            return fail(ErrorCode::ShapeMismatch, "the two frames do not have the same geometry");
        }
        auto patchesBefore = patches(previous);
        auto patchesCurrent = patches(last);
        if (!patchesBefore || !patchesCurrent) {
            return std::unexpected(!patchesBefore ? patchesBefore.error() : patchesCurrent.error());
        }
        // The two frames go where the backend computes; only the predicted frame comes back.
        const compute::Backend& compute = *backend_;
        const auto before = compute.place(std::move(*patchesBefore));
        const auto current = compute.place(std::move(*patchesCurrent));
        if (!before || !current) {
            return std::unexpected(!before ? before.error() : current.error());
        }
        const std::size_t count = current->shape()[0];
        const auto latentBefore = encoder_.apply(compute, *before);
        const auto latentCurrent = encoder_.apply(compute, *current);
        if (!latentBefore || !latentCurrent) {
            return std::unexpected(!latentBefore ? latentBefore.error() : latentCurrent.error());
        }
        const auto meanBefore = compute.meanOfRows(*latentBefore);
        const auto meanCurrent = compute.meanOfRows(*latentCurrent);
        if (!meanBefore || !meanCurrent) {
            return std::unexpected(!meanBefore ? meanBefore.error() : meanCurrent.error());
        }
        const auto contextBefore = compute.repeatRow(*meanBefore, count);
        const auto contextCurrent = compute.repeatRow(*meanCurrent, count);
        if (!contextBefore || !contextCurrent) {
            return std::unexpected(!contextBefore ? contextBefore.error() : contextCurrent.error());
        }
        const std::array<const compute::Tensor*, 4> parts{&*latentBefore, &*latentCurrent, &*contextBefore, &*contextCurrent};
        const auto joined = compute.concatenateColumns(parts);
        if (!joined) {
            return std::unexpected(joined.error());
        }
        const auto latentNext = predictor_.apply(compute, *joined);
        if (!latentNext) {
            return std::unexpected(latentNext.error());
        }
        const auto change = decoder_.apply(compute, *latentNext);
        if (!change) {
            return std::unexpected(change.error());
        }
        const auto sum = compute.add(*current, *change);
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
            held_ = HeldPrediction{.rowsOfPatches = *bounded, .patch = patch_, .geometry = last.geometry()};
        } else {
            held_.reset();
        }
        const auto readable = compute.fetch(std::move(*bounded));
        if (!readable) {
            return std::unexpected(readable.error());
        }
        return frame(*readable, last);
    }

private:
    PatchPredictor(compute::Mlp encoder, compute::Mlp predictor, compute::Mlp decoder, std::size_t patch, std::string digest,
                   std::shared_ptr<const compute::Backend> backend)
        : encoder_{std::move(encoder)}, predictor_{std::move(predictor)}, decoder_{std::move(decoder)}, patch_{patch},
          digest_{std::move(digest)}, backend_{std::move(backend)} {}

    /// The frame as one row per patch: patches in row-major order, and the pixels of a patch too.
    [[nodiscard]] Result<compute::Tensor> patches(const Frame& frame) const {
        const std::size_t width = frame.geometry().width;
        const std::size_t height = frame.geometry().height;
        if (width % patch_ != 0 || height % patch_ != 0) {
            return fail(ErrorCode::ShapeMismatch,
                        std::format("the patch predictor needs sides that are multiples of {}, not {}x{}", patch_, width, height));
        }
        const std::size_t across = width / patch_;
        const std::size_t down = height / patch_;
        auto tensor = compute::Tensor::create({across * down, patch_ * patch_});
        if (!tensor) {
            return tensor;
        }
        const auto rows = *tensor->floats();
        const auto pixels = frame.pixels();
        for (std::size_t py = 0; py < down; ++py) {
            for (std::size_t px = 0; px < across; ++px) {
                for (std::size_t y = 0; y < patch_; ++y) {
                    for (std::size_t x = 0; x < patch_; ++x) {
                        rows[(py * across + px) * patch_ * patch_ + y * patch_ + x] = pixels[(py * patch_ + y) * width + px * patch_ + x];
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
    std::string digest_;
    std::shared_ptr<const compute::Backend> backend_;
    std::optional<Frame> last_;
    std::optional<Frame> previous_;
    mutable std::optional<HeldPrediction> held_; ///< Of the last step computed; `step` is const, as `predict` is.
};

} // namespace worldbolt
