// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - models
// Role: a video encoder made of the blocks of a transformer (ADR-006; roadmap, W4). A video is cut
//       into blocks of a few frames and of a square of pixels; each becomes a token; then every
//       token looks at all the others. No position is added to a token: the queries and the keys of
//       each attention are turned by the time, the row and the column of their tokens.
//
// It is the encoder of a world model, and not yet one: it predicts nothing. Its weights are read
// under the names their publisher gave them, those of the models published with the `transformers`
// library under the name V-JEPA 2: nothing here is specific to one set of weights but those names.

export module worldbolt.models.video;

import std;
import worldbolt.core;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.bricks;
import worldbolt.compute.safetensors;
import worldbolt.models.transformer;

export namespace worldbolt {

/// What the weights of a video encoder do not say of it, and its publisher does.
struct VideoEncoderConfig {
    std::size_t heads{16}; ///< Of each attention.
    float epsilon{1e-6F};  ///< Added to the variance of a row where rows are normalised.
};

/// The size of a video: its frames, and the pixels of a frame.
struct VideoShape {
    std::size_t frames{0};
    std::size_t width{0};
    std::size_t height{0};
    bool operator==(const VideoShape&) const = default;
};

class VideoEncoder {
public:
    /// The channels of a frame: red, green and blue.
    static constexpr std::size_t channels = 3;

    /// What a video gives: a row for each block of frames and pixels, the times one after the
    /// other, and for each the rows of its patches.
    struct Encoded {
        compute::Tensor tokens; ///< [times x down x across, width]
        std::size_t times{0};   ///< Blocks of frames in the video.
        std::size_t across{0};  ///< Patches in a row of a frame.
        std::size_t down{0};

        /// The token of a time, a column and a row, each from 0. Empty when there is none.
        [[nodiscard]] std::span<const float> at(std::size_t time, std::size_t column, std::size_t row) const {
            const auto values = tokens.floats();
            const std::size_t width = tokens.shape()[1];
            return values && time < times && column < across && row < down ? values->subspan(((time * down + row) * across + column) * width, width) : std::span<const float>{};
        }
    };

    /// Assembles the encoder of videos of one shape from the content of a weights file. The weights
    /// hold no position: the shape is what the turns of the attentions are made for, once. Fails
    /// with Format when a tensor is missing or when the shapes do not fit each other, and with
    /// InvalidArgument when a token cannot be shared out to the heads or a video of that shape
    /// cannot be cut into blocks.
    ///
    /// The weights are taken part by part, each given back once it is placed.
    [[nodiscard]] static Result<std::unique_ptr<VideoEncoder>> create(compute::WeightsSource weights, VideoEncoderConfig config, VideoShape shape,
                                                                      std::shared_ptr<const compute::Backend> backend) {
        if (backend == nullptr) {
            return fail(ErrorCode::InvalidArgument, "a video encoder needs a backend to compute on");
        }
        const compute::Backend& compute = *backend;
        auto embeddings = weights.part("encoder.embeddings.");
        if (!embeddings) {
            return std::unexpected(embeddings.error());
        }
        constexpr std::string_view projectionName = "encoder.embeddings.patch_embeddings.proj";
        const compute::Tensor* projection = (*embeddings)->find(std::format("{}.weight", projectionName));
        const compute::Tensor* projectionBias = (*embeddings)->find(std::format("{}.bias", projectionName));
        if (projection == nullptr || projectionBias == nullptr) {
            return fail(ErrorCode::Format, std::format("the weights have no layer named '{}'", projectionName));
        }
        if (projection->rank() != 5 || projectionBias->rank() != 1) {
            return fail(ErrorCode::Format, "the layer that turns a block of a video into a token has not five dimensions, or its bias not one");
        }
        const std::size_t width = projection->shape()[0];
        const std::size_t together = projection->shape()[2];
        const std::size_t patch = projection->shape()[3];
        if (width == 0 || together == 0 || patch == 0 || projection->shape()[1] != channels || projection->shape()[4] != patch || projectionBias->shape()[0] != width) {
            return fail(ErrorCode::Format, "the tensors that turn a video into tokens do not fit each other");
        }
        if (config.heads == 0 || width % config.heads != 0) {
            return fail(ErrorCode::InvalidArgument, std::format("tokens of {} numbers cannot be shared out to {} heads", width, config.heads));
        }
        if (shape.frames == 0 || shape.width == 0 || shape.height == 0 || shape.frames % together != 0 || shape.width % patch != 0 || shape.height % patch != 0) {
            return fail(ErrorCode::InvalidArgument, std::format("a video of {} frames of {}x{} cannot be cut into blocks of {} frames of {}x{}", shape.frames, shape.width,
                                                                shape.height, together, patch, patch));
        }
        const auto weight = projection->floats();
        if (!weight) {
            return std::unexpected(weight.error());
        }
        // A block of the video as a row of its numbers, channel after channel, is turned into a token by one layer.
        auto flat = compute::Tensor::fromFloats({width, channels * together * patch * patch}, *weight);
        if (!flat) {
            return std::unexpected(flat.error());
        }
        auto embedding = compute::Linear{std::move(*flat), *projectionBias}.placedOn(compute);
        if (!embedding) {
            return std::unexpected(embedding.error());
        }
        embeddings->reset();

        std::vector<compute::TokenPlace> places;
        for (std::size_t time = 0; time < shape.frames / together; ++time) {
            for (std::size_t row = 0; row < shape.height / patch; ++row) {
                for (std::size_t column = 0; column < shape.width / patch; ++column) {
                    places.push_back({.time = time, .row = row, .column = column});
                }
            }
        }
        auto turns = compute::PlaceTurns::of(places, width / config.heads);
        if (!turns) {
            return std::unexpected(turns.error());
        }
        auto placedTurns = std::move(*turns).placedOn(compute);
        if (!placedTurns) {
            return std::unexpected(placedTurns.error());
        }

        const auto count = countBlocks(weights.names(), "encoder.layer.");
        if (!count) {
            return std::unexpected(count.error());
        }
        if (*count == 0) {
            return fail(ErrorCode::Format, "the weights hold no block of an encoder: no tensor is named 'encoder.layer.0.' and what follows");
        }
        const BlockNames names{.query = "attention.query", .key = "attention.key", .value = "attention.value", .afterAttention = "attention.proj"};
        std::vector<TransformerBlock> blocks;
        for (std::size_t index = 0; index < *count; ++index) {
            const std::string prefix = std::format("encoder.layer.{}", index);
            const auto part = weights.part(prefix + "."); // given back at the end of the turn
            if (!part) {
                return std::unexpected(part.error());
            }
            auto block = TransformerBlock::load(**part, prefix, names, width);
            if (!block) {
                return std::unexpected(block.error());
            }
            auto placed = std::move(*block).placedOn(compute);
            if (!placed) {
                return std::unexpected(placed.error());
            }
            blocks.push_back(std::move(*placed));
        }
        const auto end = weights.part("encoder.layernorm.");
        if (!end) {
            return std::unexpected(end.error());
        }
        auto last = Normalisation::load(**end, "encoder.layernorm", width);
        if (!last) {
            return std::unexpected(last.error());
        }
        auto placedLast = std::move(*last).placedOn(compute);
        if (!placedLast) {
            return std::unexpected(placedLast.error());
        }
        return std::unique_ptr<VideoEncoder>{new VideoEncoder{config, shape, width, together, patch, std::move(*embedding), std::move(*placedTurns), std::move(blocks),
                                                              std::move(*placedLast), std::move(backend)}};
    }

    /// The side of a patch, in pixels.
    [[nodiscard]] std::size_t patch() const noexcept { return patch_; }
    /// The frames a token is made of.
    [[nodiscard]] std::size_t framesTogether() const noexcept { return together_; }
    /// The numbers of a token.
    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] std::size_t blocks() const noexcept { return blocks_.size(); }
    [[nodiscard]] std::size_t heads() const noexcept { return config_.heads; }
    [[nodiscard]] const VideoShape& shape() const noexcept { return shape_; }
    [[nodiscard]] const compute::Backend& backend() const noexcept { return *backend_; }
    /// The tokens a video gives.
    [[nodiscard]] std::size_t tokens() const noexcept { return shape_.frames / together_ * (shape_.height / patch_) * (shape_.width / patch_); }

    /// Encodes a video given frame after frame, each as its three channels one after the other,
    /// each `height` rows of `width` numbers, already brought to the scale its publisher trained
    /// on. Fails with ShapeMismatch when the numbers are not those of a video of the shape the
    /// encoder was made for.
    [[nodiscard]] Result<Encoded> encode(std::span<const float> pixels) const {
        const std::size_t plane = shape_.width * shape_.height;
        if (pixels.size() != shape_.frames * channels * plane) {
            return fail(ErrorCode::ShapeMismatch, std::format("{} numbers are not a video of {} frames of {}x{} in three channels", pixels.size(), shape_.frames, shape_.width,
                                                              shape_.height));
        }
        const std::size_t times = shape_.frames / together_;
        const std::size_t down = shape_.height / patch_;
        const std::size_t across = shape_.width / patch_;
        auto rows = compute::Tensor::create({tokens(), channels * together_ * patch_ * patch_});
        if (!rows) {
            return std::unexpected(rows.error());
        }
        // The numbers of a block in the order of the weights: channel, frame, row, column.
        float* into = rows->floats()->data();
        for (std::size_t time = 0; time < times; ++time) {
            for (std::size_t py = 0; py < down; ++py) {
                for (std::size_t px = 0; px < across; ++px) {
                    for (std::size_t channel = 0; channel < channels; ++channel) {
                        for (std::size_t frame = 0; frame < together_; ++frame) {
                            const float* const from = pixels.data() + ((time * together_ + frame) * channels + channel) * plane;
                            for (std::size_t y = 0; y < patch_; ++y) {
                                into = std::copy_n(from + (py * patch_ + y) * shape_.width + px * patch_, patch_, into);
                            }
                        }
                    }
                }
            }
        }
        const compute::Backend& compute = *backend_;
        auto placed = compute.place(std::move(*rows));
        if (!placed) {
            return std::unexpected(placed.error());
        }
        auto encoded = embedding_.apply(compute, *placed);
        if (!encoded) {
            return std::unexpected(encoded.error());
        }
        for (const TransformerBlock& block : blocks_) {
            auto next = block.apply(compute, *encoded, config_.heads, config_.epsilon, &turns_);
            if (!next) {
                return std::unexpected(next.error());
            }
            encoded = std::move(next);
        }
        auto normalised = last_.apply(compute, *encoded, config_.epsilon);
        if (!normalised) {
            return std::unexpected(normalised.error());
        }
        auto readable = compute.fetch(std::move(*normalised));
        if (!readable) {
            return std::unexpected(readable.error());
        }
        return Encoded{.tokens = std::move(*readable), .times = times, .across = across, .down = down};
    }

private:
    VideoEncoder(VideoEncoderConfig config, VideoShape shape, std::size_t width, std::size_t together, std::size_t patch, compute::Linear embedding, compute::PlaceTurns turns,
                 std::vector<TransformerBlock> blocks, Normalisation last, std::shared_ptr<const compute::Backend> backend)
        : config_{config}, shape_{shape}, width_{width}, together_{together}, patch_{patch}, embedding_{std::move(embedding)}, turns_{std::move(turns)},
          blocks_{std::move(blocks)}, last_{std::move(last)}, backend_{std::move(backend)} {}

    VideoEncoderConfig config_;
    VideoShape shape_;
    std::size_t width_;
    std::size_t together_;
    std::size_t patch_;
    compute::Linear embedding_;
    compute::PlaceTurns turns_;
    std::vector<TransformerBlock> blocks_;
    Normalisation last_;
    std::shared_ptr<const compute::Backend> backend_;
};

} // namespace worldbolt
