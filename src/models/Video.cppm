// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - models
// Role: a video encoder made of the blocks of a transformer (ADR-006; roadmap, W4). A video is cut
//       into blocks of a few frames and of a square of pixels; each becomes a token; then every
//       token looks at all the others. No position is added to a token: the queries and the keys of
//       each attention are turned by the time, the row and the column of their tokens.
//
// With its predictor it is a world model of the latent space: from the tokens of what was seen, the
// tokens of what was not. It is not a `WorldModel` of the workshop, which predicts images and is
// scored on them: what this one gives is no image (ADR-006, point 9). Its weights are read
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

/// The names their publisher gives the layers of an attention in the encoder and in the predictor.
inline constexpr BlockNames videoBlockNames{.query = "attention.query", .key = "attention.key", .value = "attention.value", .afterAttention = "attention.proj"};

/// The places of the tokens of `times` blocks of frames, from `firstTime` on, each of `down` rows of
/// `across` patches: in the order an encoder gives them, the times one after the other and for each
/// its rows.
[[nodiscard]] std::vector<compute::TokenPlace> placesOf(std::size_t times, std::size_t down, std::size_t across, std::size_t firstTime = 0) {
    std::vector<compute::TokenPlace> places;
    places.reserve(times * down * across);
    for (std::size_t time = firstTime; time < firstTime + times; ++time) {
        for (std::size_t row = 0; row < down; ++row) {
            for (std::size_t column = 0; column < across; ++column) {
                places.push_back({.time = time, .row = row, .column = column});
            }
        }
    }
    return places;
}

/// Frames of a stream as a video encoder is given them: each stretched to a square of `side` pixels, its grey in the three
/// channels, brought to the scale the publisher of V-JEPA 2 states: the mean and the spread of each channel over the
/// images it was trained on. A frame is stretched linearly between its pixels, whose centres are kept where they are; the
/// publisher's own preparation makes an image larger than it needs and keeps its middle, which would hide the edges
/// of these. Fails with InvalidArgument without a frame or a side, and with ShapeMismatch when the frames differ in size.
[[nodiscard]] Result<std::vector<float>> videoOf(std::span<const Frame> frames, std::size_t side) {
    constexpr std::array<float, 3> mean{0.485F, 0.456F, 0.406F};
    constexpr std::array<float, 3> spread{0.229F, 0.224F, 0.225F};
    if (frames.empty() || side == 0) {
        return fail(ErrorCode::InvalidArgument, "a video is made of frames, of a side of one pixel at least");
    }
    const FrameGeometry geometry = frames.front().geometry();
    if (std::ranges::any_of(frames, [&](const Frame& frame) { return frame.geometry() != geometry; })) {
        return fail(ErrorCode::ShapeMismatch, "the frames of a video have one size");
    }
    // For each pixel of a side: the pixel before it in the frame, the one after, and how far it is between them.
    struct Between {
        std::size_t before;
        std::size_t after;
        float part;
    };
    const auto along = [side](std::size_t length) {
        std::vector<Between> all(side);
        for (std::size_t i = 0; i < side; ++i) {
            const double at = std::clamp((static_cast<double>(i) + 0.5) * static_cast<double>(length) / static_cast<double>(side) - 0.5, 0.0, static_cast<double>(length - 1));
            const auto before = static_cast<std::size_t>(at);
            all[i] = {.before = before, .after = std::min(before + 1, length - 1), .part = static_cast<float>(at - static_cast<double>(before))};
        }
        return all;
    };
    const std::vector<Between> columns = along(geometry.width);
    const std::vector<Between> rows = along(geometry.height);
    std::vector<float> video(frames.size() * mean.size() * side * side);
    for (std::size_t index = 0; index < frames.size(); ++index) {
        const std::span<const float> pixels = frames[index].pixels();
        const std::size_t first = index * mean.size() * side * side;
        for (std::size_t y = 0; y < side; ++y) {
            const float* const above = pixels.data() + rows[y].before * geometry.width;
            const float* const below = pixels.data() + rows[y].after * geometry.width;
            for (std::size_t x = 0; x < side; ++x) {
                const Between& column = columns[x];
                const float up = std::lerp(above[column.before], above[column.after], column.part);
                const float down = std::lerp(below[column.before], below[column.after], column.part);
                const float grey = std::lerp(up, down, rows[y].part);
                for (std::size_t channel = 0; channel < mean.size(); ++channel) {
                    video[first + (channel * side + y) * side + x] = (grey - mean[channel]) / spread[channel];
                }
            }
        }
    }
    return video;
}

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

    /// An encoder computed by two backends, one after the other, as that of images is: its blocks
    /// from `from` on, and its last normalisation, by `backend`; what comes before by the backend
    /// it is created on. At each encoding the tokens are fetched from the first and placed on the
    /// second. The turns of the attentions are placed on both.
    struct Split {
        std::size_t from{0}; ///< The first block the second backend computes, counted from 0. Between 1 and the last.
        std::shared_ptr<const compute::Backend> backend;
    };

    /// Assembles the encoder of videos of one shape from the content of a weights file. The weights
    /// hold no position: the shape is what the turns of the attentions are made for, once. Fails
    /// with Format when a tensor is missing or when the shapes do not fit each other, and with
    /// InvalidArgument when a token cannot be shared out to the heads or a video of that shape
    /// cannot be cut into blocks.
    ///
    /// The weights are taken part by part, each given back once it is placed.
    [[nodiscard]] static Result<std::unique_ptr<VideoEncoder>> create(compute::WeightsSource weights, VideoEncoderConfig config, VideoShape shape,
                                                                      std::shared_ptr<const compute::Backend> backend, std::optional<Split> split = std::nullopt) {
        if (backend == nullptr) {
            return fail(ErrorCode::InvalidArgument, "a video encoder needs a backend to compute on");
        }
        if (split && split->backend == nullptr) {
            return fail(ErrorCode::InvalidArgument, "a video encoder that is split needs a second backend to compute on");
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

        const compute::Backend& later = split ? *split->backend : compute;
        const std::vector<compute::TokenPlace> places = placesOf(shape.frames / together, shape.height / patch, shape.width / patch);
        auto turns = compute::PlaceTurns::of(places, width / config.heads);
        if (!turns) {
            return std::unexpected(turns.error());
        }
        std::optional<compute::PlaceTurns> laterTurns;
        if (split) {
            auto placed = compute::PlaceTurns{*turns}.placedOn(later);
            if (!placed) {
                return std::unexpected(placed.error());
            }
            laterTurns = std::move(*placed);
        }
        auto placedTurns = std::move(*turns).placedOn(compute);
        if (!placedTurns) {
            return std::unexpected(placedTurns.error());
        }

        auto blocks = placedBlocks(weights, "encoder.layer.", videoBlockNames, width, compute, split ? std::optional{LaterBlocks{.from = split->from, .backend = &later}} : std::nullopt);
        if (!blocks) {
            return std::unexpected(blocks.error());
        }
        const auto end = weights.part("encoder.layernorm.");
        if (!end) {
            return std::unexpected(end.error());
        }
        auto last = Normalisation::load(**end, "encoder.layernorm", width);
        if (!last) {
            return std::unexpected(last.error());
        }
        auto placedLast = std::move(*last).placedOn(later);
        if (!placedLast) {
            return std::unexpected(placedLast.error());
        }
        std::unique_ptr<VideoEncoder> encoder{new VideoEncoder{config, shape, width, together, patch, std::move(*embedding), std::move(*placedTurns), std::move(*blocks),
                                                               std::move(*placedLast), std::move(backend)}};
        if (split) {
            encoder->splitFrom_ = split->from;
            encoder->second_ = std::move(split->backend);
            encoder->laterTurns_ = std::move(laterTurns);
        }
        return encoder;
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

    /// The bytes of the tokens of a video: what goes from the first backend to the second at each
    /// encoding of a split encoder.
    [[nodiscard]] std::uint64_t tokenBytes() const noexcept { return static_cast<std::uint64_t>(tokens()) * width_ * sizeof(float); }
    /// The first block the second backend computes, counted from 0, when the encoder is split.
    [[nodiscard]] std::optional<std::size_t> splitFrom() const noexcept { return second_ ? std::optional{splitFrom_} : std::nullopt; }
    /// The bytes of the weights two backends would hold, the first computing `firstBlocks` blocks
    /// and what comes before them. The turns are no weights, and are not among them.
    [[nodiscard]] std::pair<std::uint64_t, std::uint64_t> weightBytes(std::size_t firstBlocks) const noexcept {
        const auto of = [](const compute::Tensor& tensor) { return static_cast<std::uint64_t>(tensor.elementCount()) * sizeof(float); };
        std::pair<std::uint64_t, std::uint64_t> shared{of(embedding_.weight) + of(embedding_.bias), of(last_.weight) + of(last_.bias)};
        for (std::size_t index = 0; index < blocks_.size(); ++index) {
            (index < firstBlocks ? shared.first : shared.second) += weightBytesOf(blocks_[index]);
        }
        return shared;
    }

    /// Encodes a video given frame after frame, each as its three channels one after the other,
    /// each `height` rows of `width` numbers, already brought to the scale its publisher trained
    /// on. Fails with ShapeMismatch when the numbers are not those of a video of the shape the
    /// encoder was made for.
    ///
    /// With `stop`, an encoding is given up when a block ends and `stop` is set, with NotReady and
    /// how far it went, as that of an image is.
    [[nodiscard]] Result<Encoded> encode(std::span<const float> pixels, const std::atomic<bool>* stop = nullptr) const {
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
        const compute::Backend* computing = &compute;
        const compute::PlaceTurns* turning = &turns_;
        for (std::size_t index = 0; index < blocks_.size(); ++index) {
            if (second_ && index == splitFrom_) {
                // Fetched to be read, then placed where the second computes: neither backend moves them by itself.
                auto fetched = compute.fetch(std::move(*encoded));
                if (!fetched) {
                    return std::unexpected(fetched.error());
                }
                encoded = second_->place(std::move(*fetched));
                if (!encoded) {
                    return std::unexpected(encoded.error());
                }
                computing = second_.get();
                turning = &*laterTurns_;
            }
            auto next = blocks_[index].apply(*computing, *encoded, config_.heads, config_.epsilon, turning);
            if (!next) {
                return std::unexpected(next.error());
            }
            encoded = std::move(next);
            if (stop != nullptr && index + 1 < blocks_.size() && stop->load()) {
                return fail(ErrorCode::NotReady, std::format("given up after {} of {} blocks", index + 1, blocks_.size()));
            }
        }
        auto normalised = last_.apply(*computing, *encoded, config_.epsilon);
        if (!normalised) {
            return std::unexpected(normalised.error());
        }
        auto readable = computing->fetch(std::move(*normalised));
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
    std::size_t splitFrom_{0};
    std::shared_ptr<const compute::Backend> second_{};
    std::optional<compute::PlaceTurns> laterTurns_{};
};

/// What the weights of a video predictor do not say of it, and its publisher does.
struct VideoPredictorConfig {
    std::size_t heads{12};    ///< Of each attention.
    float epsilon{1e-6F};     ///< Added to the variance of a row where rows are normalised.
    std::size_t maskToken{1}; ///< Which of the rows the weights hold stands for a token that is wanted.
};

/// The predictor of a video world model: from the tokens an encoder gave of what was seen, the
/// tokens it would give of places that were not. It predicts in the latent space: what it gives is
/// no image, and nothing here turns it into one.
///
/// Its publisher's code sorts the tokens by their places before the blocks and puts them back
/// after. This does not: an attention gives a token the same thing whatever the order of the
/// others, up to the rounding of its sums, and each token is told its place.
class VideoPredictor {
public:
    /// Assembles the predictor for places that are `seen` and places that are `wanted`, in the order
    /// their tokens are given and will be given. Fails with InvalidArgument when either has none, when
    /// a place is there twice, for that would be to predict what was seen, or when the configuration
    /// does not fit the weights; and with Format when a tensor is missing or does not fit.
    [[nodiscard]] static Result<std::unique_ptr<VideoPredictor>> create(compute::WeightsSource weights, VideoPredictorConfig config, std::span<const compute::TokenPlace> seen,
                                                                        std::span<const compute::TokenPlace> wanted, std::shared_ptr<const compute::Backend> backend) {
        if (backend == nullptr) {
            return fail(ErrorCode::InvalidArgument, "a video predictor needs a backend to compute on");
        }
        if (seen.empty() || wanted.empty()) {
            return fail(ErrorCode::InvalidArgument, "a video predictor needs places that were seen and places that are wanted");
        }
        std::vector<compute::TokenPlace> places(seen.begin(), seen.end());
        places.insert(places.end(), wanted.begin(), wanted.end());
        std::set<std::array<std::size_t, 3>> once;
        for (const compute::TokenPlace& place : places) {
            if (!once.insert({place.time, place.row, place.column}).second) {
                return fail(ErrorCode::InvalidArgument, std::format("the place of time {}, row {} and column {} is given twice", place.time, place.row, place.column));
            }
        }
        const compute::Backend& compute = *backend;
        auto embeddings = weights.part("predictor.embeddings.");
        if (!embeddings) {
            return std::unexpected(embeddings.error());
        }
        auto embedding = compute::Linear::load(**embeddings, "predictor.embeddings.predictor_embeddings");
        if (!embedding) {
            return std::unexpected(embedding.error());
        }
        constexpr std::string_view maskName = "predictor.embeddings.mask_tokens";
        const compute::Tensor* masks = (*embeddings)->find(maskName);
        const std::size_t width = embedding->outputs();
        if (masks == nullptr || masks->rank() != 4 || masks->shape()[1] != 1 || masks->shape()[2] != 1 || masks->shape()[3] != width) {
            return fail(ErrorCode::Format, std::format("the weights have no '{}' of {} numbers each", maskName, width));
        }
        if (config.maskToken >= masks->shape()[0]) {
            return fail(ErrorCode::InvalidArgument, std::format("the weights hold {} rows for a token that is wanted: there is no row {}", masks->shape()[0], config.maskToken));
        }
        if (config.heads == 0 || width % config.heads != 0) {
            return fail(ErrorCode::InvalidArgument, std::format("tokens of {} numbers cannot be shared out to {} heads", width, config.heads));
        }
        const auto held = masks->floats();
        const auto bias = std::as_const(embedding->bias).floats();
        if (!held || !bias) {
            return std::unexpected(!held ? held.error() : bias.error());
        }
        // The layer is given zeros for a token that is wanted, and gives its bias: what is added makes of it the row that
        // stands for such a token. Nothing is added to a token that was seen.
        auto added = compute::Tensor::create({places.size(), width});
        if (!added) {
            return std::unexpected(added.error());
        }
        const auto into = *added->floats();
        std::ranges::fill(into, 0.0F);
        for (std::size_t token = seen.size(); token < places.size(); ++token) {
            for (std::size_t i = 0; i < width; ++i) {
                into[token * width + i] = static_cast<float>(static_cast<double>((*held)[config.maskToken * width + i]) - static_cast<double>((*bias)[i]));
            }
        }
        const std::size_t given = embedding->inputs();
        auto placedEmbedding = std::move(*embedding).placedOn(compute);
        auto placedAdded = compute.place(std::move(*added));
        if (!placedEmbedding || !placedAdded) {
            return std::unexpected(!placedEmbedding ? placedEmbedding.error() : placedAdded.error());
        }
        embeddings->reset();
        auto turns = compute::PlaceTurns::of(places, width / config.heads);
        if (!turns) {
            return std::unexpected(turns.error());
        }
        auto placedTurns = std::move(*turns).placedOn(compute);
        if (!placedTurns) {
            return std::unexpected(placedTurns.error());
        }
        auto blocks = placedBlocks(weights, "predictor.layer.", videoBlockNames, width, compute);
        if (!blocks) {
            return std::unexpected(blocks.error());
        }
        const auto end = weights.part("predictor.layernorm.");
        if (!end) {
            return std::unexpected(end.error());
        }
        auto last = Normalisation::load(**end, "predictor.layernorm", width);
        const auto out = weights.part("predictor.proj.");
        if (!last || !out) {
            return std::unexpected(!last ? last.error() : out.error());
        }
        auto projection = compute::Linear::load(**out, "predictor.proj");
        if (!projection) {
            return std::unexpected(projection.error());
        }
        if (projection->inputs() != width || projection->outputs() != given) {
            return fail(ErrorCode::Format, std::format("the last layer of the predictor does not turn {} numbers into the {} of a token", width, given));
        }
        auto placedLast = std::move(*last).placedOn(compute);
        auto placedProjection = std::move(*projection).placedOn(compute);
        if (!placedLast || !placedProjection) {
            return std::unexpected(!placedLast ? placedLast.error() : placedProjection.error());
        }
        return std::unique_ptr<VideoPredictor>{new VideoPredictor{config, seen.size(), wanted.size(), given, std::move(*placedEmbedding), std::move(*placedAdded), std::move(*placedTurns),
                                                                  std::move(*blocks), std::move(*placedLast), std::move(*placedProjection), std::move(backend)}};
    }

    /// The numbers of a token, as the encoder gives them and as the predictor does.
    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] std::size_t blocks() const noexcept { return blocks_.size(); }
    [[nodiscard]] std::size_t seen() const noexcept { return seen_; }
    [[nodiscard]] std::size_t wanted() const noexcept { return wanted_; }

    /// The tokens of the places that are wanted, [wanted, width], from those of the places that were
    /// seen, [seen, width], in host memory both. Fails with ShapeMismatch when they are not as many.
    [[nodiscard]] Result<compute::Tensor> predict(const compute::Tensor& tokens) const {
        if (tokens.rank() != 2 || tokens.shape()[0] != seen_ || tokens.shape()[1] != width_) {
            return fail(ErrorCode::ShapeMismatch, std::format("the predictor was made for {} tokens of {} numbers", seen_, width_));
        }
        const auto values = tokens.floats();
        if (!values) {
            return std::unexpected(values.error());
        }
        auto rows = compute::Tensor::create({seen_ + wanted_, width_});
        if (!rows) {
            return std::unexpected(rows.error());
        }
        const auto into = *rows->floats();
        std::ranges::fill(std::ranges::copy(*values, into.begin()).out, into.end(), 0.0F);
        const compute::Backend& compute = *backend_;
        auto placed = compute.place(std::move(*rows));
        if (!placed) {
            return std::unexpected(placed.error());
        }
        const auto embedded = embedding_.apply(compute, *placed);
        if (!embedded) {
            return std::unexpected(embedded.error());
        }
        auto hidden = compute.add(*embedded, added_);
        if (!hidden) {
            return std::unexpected(hidden.error());
        }
        for (const TransformerBlock& block : blocks_) {
            auto next = block.apply(compute, *hidden, config_.heads, config_.epsilon, &turns_);
            if (!next) {
                return std::unexpected(next.error());
            }
            hidden = std::move(next);
        }
        const auto normalised = last_.apply(compute, *hidden, config_.epsilon);
        if (!normalised) {
            return std::unexpected(normalised.error());
        }
        auto projected = projection_.apply(compute, *normalised);
        if (!projected) {
            return std::unexpected(projected.error());
        }
        const auto readable = compute.fetch(std::move(*projected));
        if (!readable) {
            return std::unexpected(readable.error());
        }
        const auto all = readable->floats();
        if (!all) {
            return std::unexpected(all.error());
        }
        return compute::Tensor::fromFloats({wanted_, width_}, all->subspan(seen_ * width_));
    }

private:
    VideoPredictor(VideoPredictorConfig config, std::size_t seen, std::size_t wanted, std::size_t width, compute::Linear embedding, compute::Tensor added, compute::PlaceTurns turns,
                   std::vector<TransformerBlock> blocks, Normalisation last, compute::Linear projection, std::shared_ptr<const compute::Backend> backend)
        : config_{config}, seen_{seen}, wanted_{wanted}, width_{width}, embedding_{std::move(embedding)}, added_{std::move(added)}, turns_{std::move(turns)},
          blocks_{std::move(blocks)}, last_{std::move(last)}, projection_{std::move(projection)}, backend_{std::move(backend)} {}

    VideoPredictorConfig config_;
    std::size_t seen_;
    std::size_t wanted_;
    std::size_t width_;
    compute::Linear embedding_;
    compute::Tensor added_;
    compute::PlaceTurns turns_;
    std::vector<TransformerBlock> blocks_;
    Normalisation last_;
    compute::Linear projection_;
    std::shared_ptr<const compute::Backend> backend_;
};

} // namespace worldbolt
