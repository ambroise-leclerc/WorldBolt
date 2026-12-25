// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - models
// Role: an image encoder made of the blocks of a transformer, assembled from the bricks of the
//       engine (ADR-006; roadmap, W2 and W3). An image is cut into patches; each patch becomes a
//       token, a row of numbers; a token of the whole image is put before them; then each block
//       lets every token look at all the others, by attention, and passes it through a
//       perceptron. What comes out is one row for the image and one for each patch.
//
// It is the model the operations of a transformer enter the engine for. It is not a world model:
// it predicts nothing. Its weights are read under the names their publisher gave them, those of
// the vision transformers published with the `transformers` library under the name DINOv2:
// nothing here is specific to one set of weights but those names.
//
// What it does not do, and refuses: an image whose patches are not as many as the positions the
// weights hold. A publisher's code stretches its positions to another size of image; this does
// not, and says so.

export module worldbolt.models.vision;

import std;
import worldbolt.core;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.bricks;
import worldbolt.compute.safetensors;

export namespace worldbolt {

/// What the weights of an image encoder do not say of it, and its publisher does.
struct VisionEncoderConfig {
    std::size_t heads{6};  ///< Of each attention.
    float epsilon{1e-6F};  ///< Added to the variance of a row where rows are normalised.
};

class VisionEncoder {
public:
    /// The channels of an image: red, green and blue.
    static constexpr std::size_t channels = 3;

    /// What an image gives: a row for the image and a row for each patch, in the order of the
    /// rows of the image, where the program reads them.
    struct Encoded {
        compute::Tensor tokens; ///< [1 + patches, width]: the first row is the token of the image.
        std::size_t across{0};  ///< Patches in a row of the image.
        std::size_t down{0};

        /// The token of the whole image.
        [[nodiscard]] std::span<const float> ofTheImage() const {
            const auto values = tokens.floats();
            return values ? values->first(tokens.shape()[1]) : std::span<const float>{};
        }
        /// The token of the patch of a column and a row of the image, both from 0.
        [[nodiscard]] std::span<const float> ofPatch(std::size_t column, std::size_t row) const {
            const auto values = tokens.floats();
            const std::size_t width = tokens.shape()[1];
            return values && column < across && row < down ? values->subspan((1 + row * across + column) * width, width) : std::span<const float>{};
        }
    };

    /// An encoder computed by two backends, one after the other: its blocks from `from` on, and
    /// its last normalisation, are computed by `backend`; what comes before, by the backend the
    /// encoder is created on. Between the two, at each encoding, the tokens are fetched from the
    /// first and placed on the second: a transfer that is asked for, and that each backend says
    /// when it moves bytes (ADR-012).
    struct Split {
        std::size_t from{0}; ///< The first block the second backend computes, counted from 0. Between 1 and the last.
        std::shared_ptr<const compute::Backend> backend;
    };

    /// Assembles the encoder from the content of a weights file. Fails with Format when a tensor
    /// is missing or when the shapes do not fit each other, and with InvalidArgument when the
    /// width of a token cannot be shared out to the heads. With `split`, the encoder is computed
    /// by two backends; a split that leaves one of them no block is refused, not moved.
    ///
    /// The weights are taken part by part: what comes before the blocks, then each block, then the
    /// last normalisation; each is given back once it is placed, before the next is taken.
    [[nodiscard]] static Result<std::unique_ptr<VisionEncoder>> create(compute::WeightsSource weights, VisionEncoderConfig config,
                                                                       std::shared_ptr<const compute::Backend> backend, std::optional<Split> split = std::nullopt) {
        if (backend == nullptr) {
            return fail(ErrorCode::InvalidArgument, "an image encoder needs a backend to compute on");
        }
        if (split && split->backend == nullptr) {
            return fail(ErrorCode::InvalidArgument, "an image encoder that is split needs a second backend to compute on");
        }
        auto embeddings = weights.part("embeddings.");
        if (!embeddings) {
            return std::unexpected(embeddings.error());
        }
        const auto named = [&](std::string_view name, std::size_t rank) -> Result<const compute::Tensor*> {
            const compute::Tensor* tensor = (*embeddings)->find(name);
            if (tensor == nullptr) {
                return fail(ErrorCode::Format, std::format("the weights have no tensor named '{}'", name));
            }
            if (tensor->rank() != rank) {
                return fail(ErrorCode::Format, std::format("the tensor '{}' has {} dimensions, not {}", name, tensor->rank(), rank));
            }
            if (const auto values = tensor->floats(); !values) {
                return std::unexpected(values.error());
            }
            return tensor;
        };
        const auto projection = named("embeddings.patch_embeddings.projection.weight", 4);
        const auto projectionBias = named("embeddings.patch_embeddings.projection.bias", 1);
        const auto ofTheImage = named("embeddings.cls_token", 3);
        const auto positions = named("embeddings.position_embeddings", 3);
        for (const auto* found : {&projection, &projectionBias, &ofTheImage, &positions}) {
            if (!*found) {
                return std::unexpected(found->error());
            }
        }
        const std::size_t width = (*projection)->shape()[0];
        const std::size_t patch = (*projection)->shape()[2];
        if ((*projection)->shape()[1] != channels || (*projection)->shape()[3] != patch || patch == 0 || width == 0 ||
            (*projectionBias)->shape()[0] != width || (*ofTheImage)->elementCount() != width || (*positions)->shape()[0] != 1 ||
            (*positions)->shape()[2] != width || (*positions)->shape()[1] < 2) {
            return fail(ErrorCode::Format, "the tensors that turn an image into tokens do not fit each other");
        }
        if (config.heads == 0 || width % config.heads != 0) {
            return fail(ErrorCode::InvalidArgument, std::format("tokens of {} numbers cannot be shared out to {} heads", width, config.heads));
        }
        const std::size_t positionCount = (*positions)->shape()[1];
        const compute::Backend& compute = *backend;

        // A patch as a row of its numbers, channel after channel, is turned into a token by one layer.
        auto flat = compute::Tensor::fromFloats({width, channels * patch * patch}, *(*projection)->floats());
        if (!flat) {
            return std::unexpected(flat.error());
        }
        auto embedding = compute::Linear{std::move(*flat), **projectionBias}.placedOn(compute);
        if (!embedding) {
            return std::unexpected(embedding.error());
        }
        // What is added to the tokens: to each its position; and to the first, a row that the layer was given as
        // zeros and that came out as its bias, what makes of it the token of the image.
        const auto bias = *(*projectionBias)->floats();
        const auto image = *(*ofTheImage)->floats();
        const auto places = *(*positions)->floats();
        std::vector<float> added(places.begin(), places.end());
        for (std::size_t i = 0; i < width; ++i) {
            added[i] = static_cast<float>(static_cast<double>(places[i]) + static_cast<double>(image[i]) - static_cast<double>(bias[i]));
        }
        auto addedTensor = compute::Tensor::fromFloats({positionCount, width}, added);
        if (!addedTensor) {
            return std::unexpected(addedTensor.error());
        }
        auto placedAdded = compute.place(std::move(*addedTensor));
        if (!placedAdded) {
            return std::unexpected(placedAdded.error());
        }
        embeddings->reset();
        // The blocks: as many as the highest number a tensor of a block bears, and each of them whole. A file with a
        // tensor missing is refused, not read as a shorter encoder.
        constexpr std::string_view ofBlocks = "encoder.layer.";
        std::size_t count = 0;
        for (const std::string& name : weights.names()) {
            if (!name.starts_with(ofBlocks)) {
                continue;
            }
            const std::string_view rest = std::string_view{name}.substr(ofBlocks.size());
            std::size_t number = 0;
            const auto [end, error] = std::from_chars(rest.data(), rest.data() + rest.size(), number);
            if (error != std::errc{} || end == rest.data() + rest.size() || *end != '.' || number >= 4096) {
                return fail(ErrorCode::Format, std::format("the tensor '{}' is of no block of an encoder", name));
            }
            count = std::max(count, number + 1);
        }
        if (split && (split->from == 0 || split->from >= count)) {
            return fail(ErrorCode::InvalidArgument, std::format("an encoder of {} blocks is split before its block 2 to {}: before block {} one of its two backends "
                                                                "would compute none",
                                                                count, count, split->from + 1));
        }
        // Each block is placed where it is computed: the weights of the second backend never go to the first.
        const compute::Backend& later = split ? *split->backend : compute;
        std::vector<Block> blocks;
        for (std::size_t index = 0; index < count; ++index) {
            const std::string prefix = std::format("encoder.layer.{}", index);
            const auto part = weights.part(prefix + "."); // given back at the end of the turn
            if (!part) {
                return std::unexpected(part.error());
            }
            auto block = Block::load(**part, prefix, width);
            if (!block) {
                return std::unexpected(block.error());
            }
            auto placed = std::move(*block).placedOn(split && index >= split->from ? later : compute);
            if (!placed) {
                return std::unexpected(placed.error());
            }
            blocks.push_back(std::move(*placed));
        }
        if (blocks.empty()) {
            return fail(ErrorCode::Format, "the weights hold no block of an encoder: no tensor is named 'encoder.layer.0.' and what follows");
        }
        const auto end = weights.part("layernorm.");
        if (!end) {
            return std::unexpected(end.error());
        }
        auto last = Normalisation::load(**end, "layernorm", width);
        if (!last) {
            return std::unexpected(last.error());
        }
        auto placedLast = std::move(*last).placedOn(later);
        if (!placedLast) {
            return std::unexpected(placedLast.error());
        }
        std::unique_ptr<VisionEncoder> encoder{new VisionEncoder{config, width, patch, positionCount, std::move(*embedding), std::move(*placedAdded),
                                                                 std::move(blocks), std::move(*placedLast), std::move(backend)}};
        if (split) {
            encoder->splitFrom_ = split->from;
            encoder->second_ = std::move(split->backend);
        }
        return encoder;
    }

    /// The side of a patch, in pixels.
    [[nodiscard]] std::size_t patch() const noexcept { return patch_; }
    /// The numbers of a token.
    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] std::size_t blocks() const noexcept { return blocks_.size(); }
    /// The bytes of the weights two backends would hold, the first computing `firstBlocks` blocks
    /// and what comes before them, the second the other blocks and the last normalisation: of the
    /// tensors the encoder places, not of those of its file, which may hold others.
    [[nodiscard]] std::pair<std::uint64_t, std::uint64_t> weightBytes(std::size_t firstBlocks) const noexcept {
        const auto of = [](const auto&... tensors) { return (std::uint64_t{0} + ... + (static_cast<std::uint64_t>(tensors.elementCount()) * sizeof(float))); };
        std::pair<std::uint64_t, std::uint64_t> shared{of(embedding_.weight, embedding_.bias, added_), of(last_.weight, last_.bias)};
        for (std::size_t index = 0; index < blocks_.size(); ++index) {
            const Block& block = blocks_[index];
            (index < firstBlocks ? shared.first : shared.second) +=
                of(block.beforeAttention.weight, block.beforeAttention.bias, block.query.weight, block.query.bias, block.key.weight, block.key.bias, block.value.weight, block.value.bias,
                   block.afterAttention.weight, block.afterAttention.bias, block.beforePerceptron.weight, block.beforePerceptron.bias, block.first.weight, block.first.bias,
                   block.second.weight, block.second.bias);
        }
        return shared;
    }
    /// The patches of an image the weights hold positions for.
    [[nodiscard]] std::size_t patches() const noexcept { return positions_ - 1; }
    [[nodiscard]] std::size_t heads() const noexcept { return config_.heads; }
    [[nodiscard]] const compute::Backend& backend() const noexcept { return *backend_; }
    /// The first block the second backend computes, counted from 0, when the encoder is split.
    [[nodiscard]] std::optional<std::size_t> splitFrom() const noexcept { return second_ ? std::optional{splitFrom_} : std::nullopt; }
    /// The backend that computes from that block on, or nothing.
    [[nodiscard]] const compute::Backend* secondBackend() const noexcept { return second_.get(); }
    /// The bytes of the tokens of an image: what goes from the first backend to the second at
    /// each encoding of a split encoder, a row for the image and one for each patch.
    [[nodiscard]] std::uint64_t tokenBytes() const noexcept { return static_cast<std::uint64_t>(positions_) * width_ * sizeof(float); }

    /// Encodes an image given as its three channels one after the other, each `height` rows of
    /// `width` numbers, already brought to the scale its publisher trained on. Fails with
    /// ShapeMismatch when the sides are not multiples of the patch, or when the image has not as
    /// many patches as the weights hold positions for: positions are not stretched to another
    /// size.
    ///
    /// With `stop`, an encoding is given up when a block ends and `stop` is set, with NotReady and
    /// how far it went: what measures a backend that is far slower than another need not wait
    /// for it. Nothing else differs: until it is given up, it does the work of any encoding. A
    /// block is not interrupted, and a backend that computes only when its result is asked for is
    /// not either.
    [[nodiscard]] Result<Encoded> encode(std::span<const float> pixels, std::size_t width, std::size_t height, const std::atomic<bool>* stop = nullptr) const {
        if (width == 0 || height == 0 || width % patch_ != 0 || height % patch_ != 0 || pixels.size() != channels * width * height) {
            return fail(ErrorCode::ShapeMismatch, std::format("an image of {}x{} given as {} numbers is not three channels whose sides are multiples of {}", width,
                                                              height, pixels.size(), patch_));
        }
        const std::size_t across = width / patch_;
        const std::size_t down = height / patch_;
        if (across * down != patches()) {
            return fail(ErrorCode::ShapeMismatch,
                        std::format("an image of {}x{} has {} patches and the weights hold positions for {}: positions are not stretched to another size of image",
                                    width, height, across * down, patches()));
        }
        // One row for each patch, its numbers channel after channel; before them a row of zeros, for the token of the image.
        const std::size_t each = channels * patch_ * patch_;
        auto rows = compute::Tensor::create({1 + across * down, each});
        if (!rows) {
            return std::unexpected(rows.error());
        }
        const auto into = *rows->floats();
        std::ranges::fill(into.first(each), 0.0F);
        for (std::size_t py = 0; py < down; ++py) {
            for (std::size_t px = 0; px < across; ++px) {
                float* const row = into.data() + (1 + py * across + px) * each;
                for (std::size_t channel = 0; channel < channels; ++channel) {
                    for (std::size_t y = 0; y < patch_; ++y) {
                        std::copy_n(pixels.data() + channel * width * height + (py * patch_ + y) * width + px * patch_, patch_,
                                    row + channel * patch_ * patch_ + y * patch_);
                    }
                }
            }
        }
        const compute::Backend& compute = *backend_;
        auto placed = compute.place(std::move(*rows));
        if (!placed) {
            return std::unexpected(placed.error());
        }
        auto embedded = embedding_.apply(compute, *placed);
        if (!embedded) {
            return std::unexpected(embedded.error());
        }
        auto tokens = compute.add(*embedded, added_);
        if (!tokens) {
            return std::unexpected(tokens.error());
        }
        const compute::Backend* computing = &compute;
        for (std::size_t index = 0; index < blocks_.size(); ++index) {
            if (second_ && index == splitFrom_) {
                // The tokens go from the first backend to the second: fetched to be read, then placed where the
                // second computes. Neither backend moves them by itself.
                auto fetched = compute.fetch(std::move(*tokens));
                if (!fetched) {
                    return std::unexpected(fetched.error());
                }
                tokens = second_->place(std::move(*fetched));
                if (!tokens) {
                    return std::unexpected(tokens.error());
                }
                computing = second_.get();
            }
            auto next = blocks_[index].apply(*computing, *tokens, config_);
            if (!next) {
                return std::unexpected(next.error());
            }
            tokens = std::move(next);
            if (stop != nullptr && index + 1 < blocks_.size() && stop->load()) {
                return fail(ErrorCode::NotReady, std::format("given up after {} of {} blocks", index + 1, blocks_.size()));
            }
        }
        auto normalised = last_.apply(*computing, *tokens, config_.epsilon);
        if (!normalised) {
            return std::unexpected(normalised.error());
        }
        auto readable = computing->fetch(std::move(*normalised));
        if (!readable) {
            return std::unexpected(readable.error());
        }
        return Encoded{.tokens = std::move(*readable), .across = across, .down = down};
    }

private:
    /// The weight and the bias of a normalisation of rows.
    struct Normalisation {
        compute::Tensor weight;
        compute::Tensor bias;

        [[nodiscard]] static Result<Normalisation> load(const compute::WeightsFile& weights, std::string_view prefix, std::size_t width) {
            const compute::Tensor* weight = weights.find(std::format("{}.weight", prefix));
            const compute::Tensor* bias = weights.find(std::format("{}.bias", prefix));
            if (weight == nullptr || bias == nullptr || weight->rank() != 1 || bias->rank() != 1 || weight->shape()[0] != width || bias->shape()[0] != width) {
                return fail(ErrorCode::Format, std::format("the weights have no normalisation of {} numbers named '{}'", width, prefix));
            }
            return Normalisation{*weight, *bias};
        }
        [[nodiscard]] Result<Normalisation> placedOn(const compute::Backend& backend) && {
            auto placedWeight = backend.place(std::move(weight));
            auto placedBias = backend.place(std::move(bias));
            if (!placedWeight || !placedBias) {
                return std::unexpected(!placedWeight ? placedWeight.error() : placedBias.error());
            }
            return Normalisation{std::move(*placedWeight), std::move(*placedBias)};
        }
        [[nodiscard]] Result<compute::Tensor> apply(const compute::Backend& backend, const compute::Tensor& input, float epsilon) const {
            return backend.normaliseRows(input, weight, bias, epsilon);
        }
    };

    /// A block: every token looks at all the tokens, then goes through a perceptron; each of the
    /// two is added to what came in.
    struct Block {
        Normalisation beforeAttention;
        compute::Linear query;
        compute::Linear key;
        compute::Linear value;
        compute::Linear afterAttention; ///< With the scale of the block folded into it, when it has one.
        Normalisation beforePerceptron;
        compute::Linear first;
        compute::Linear second; ///< The same.

        /// A layer whose result is multiplied, column by column, by `<scale>`, when the weights
        /// hold it: the scale is folded into the layer, which computes the same thing.
        [[nodiscard]] static Result<compute::Linear> scaled(const compute::WeightsFile& weights, std::string_view layer, std::string_view scale) {
            auto linear = compute::Linear::load(weights, layer);
            if (!linear) {
                return linear;
            }
            const compute::Tensor* by = weights.find(scale);
            if (by == nullptr) {
                return linear;
            }
            const auto factors = by->floats();
            if (!factors || by->elementCount() != linear->outputs()) {
                return fail(ErrorCode::Format, std::format("the scale '{}' does not fit the layer '{}'", scale, layer));
            }
            const auto weight = *std::as_const(linear->weight).floats();
            const auto bias = *std::as_const(linear->bias).floats();
            std::vector<float> scaledWeight(weight.size());
            std::vector<float> scaledBias(bias.size());
            const std::size_t inputs = linear->inputs();
            for (std::size_t out = 0; out < bias.size(); ++out) {
                for (std::size_t in = 0; in < inputs; ++in) {
                    scaledWeight[out * inputs + in] = static_cast<float>(static_cast<double>(weight[out * inputs + in]) * static_cast<double>((*factors)[out]));
                }
                scaledBias[out] = static_cast<float>(static_cast<double>(bias[out]) * static_cast<double>((*factors)[out]));
            }
            auto newWeight = compute::Tensor::fromFloats({bias.size(), inputs}, scaledWeight);
            auto newBias = compute::Tensor::fromFloats({bias.size()}, scaledBias);
            if (!newWeight || !newBias) {
                return std::unexpected(!newWeight ? newWeight.error() : newBias.error());
            }
            return compute::Linear{std::move(*newWeight), std::move(*newBias)};
        }

        [[nodiscard]] static Result<Block> load(const compute::WeightsFile& weights, std::string_view prefix, std::size_t width) {
            auto beforeAttention = Normalisation::load(weights, std::format("{}.norm1", prefix), width);
            auto query = compute::Linear::load(weights, std::format("{}.attention.attention.query", prefix));
            auto key = compute::Linear::load(weights, std::format("{}.attention.attention.key", prefix));
            auto value = compute::Linear::load(weights, std::format("{}.attention.attention.value", prefix));
            auto afterAttention = scaled(weights, std::format("{}.attention.output.dense", prefix), std::format("{}.layer_scale1.lambda1", prefix));
            auto beforePerceptron = Normalisation::load(weights, std::format("{}.norm2", prefix), width);
            auto first = compute::Linear::load(weights, std::format("{}.mlp.fc1", prefix));
            auto second = scaled(weights, std::format("{}.mlp.fc2", prefix), std::format("{}.layer_scale2.lambda1", prefix));
            if (!beforeAttention || !beforePerceptron) {
                return std::unexpected(!beforeAttention ? beforeAttention.error() : beforePerceptron.error());
            }
            for (const auto* layer : {&query, &key, &value, &afterAttention, &first, &second}) {
                if (!*layer) {
                    return std::unexpected(layer->error());
                }
            }
            if (query->inputs() != width || query->outputs() != width || key->inputs() != width || key->outputs() != width || value->inputs() != width ||
                value->outputs() != width || afterAttention->inputs() != width || afterAttention->outputs() != width || first->inputs() != width ||
                second->inputs() != first->outputs() || second->outputs() != width) {
                return fail(ErrorCode::Format, std::format("the layers of the block '{}' do not fit tokens of {} numbers", prefix, width));
            }
            return Block{std::move(*beforeAttention), std::move(*query),  std::move(*key),   std::move(*value),
                         std::move(*afterAttention),  std::move(*beforePerceptron), std::move(*first), std::move(*second)};
        }

        [[nodiscard]] Result<Block> placedOn(const compute::Backend& backend) && {
            auto a = std::move(beforeAttention).placedOn(backend);
            auto q = std::move(query).placedOn(backend);
            auto k = std::move(key).placedOn(backend);
            auto v = std::move(value).placedOn(backend);
            auto o = std::move(afterAttention).placedOn(backend);
            auto p = std::move(beforePerceptron).placedOn(backend);
            auto f = std::move(first).placedOn(backend);
            auto s = std::move(second).placedOn(backend);
            if (!a || !p) {
                return std::unexpected(!a ? a.error() : p.error());
            }
            for (const auto* layer : {&q, &k, &v, &o, &f, &s}) {
                if (!*layer) {
                    return std::unexpected(layer->error());
                }
            }
            return Block{std::move(*a), std::move(*q), std::move(*k), std::move(*v), std::move(*o), std::move(*p), std::move(*f), std::move(*s)};
        }

        [[nodiscard]] Result<compute::Tensor> apply(const compute::Backend& backend, const compute::Tensor& tokens, const VisionEncoderConfig& config) const {
            const auto normalised = beforeAttention.apply(backend, tokens, config.epsilon);
            if (!normalised) {
                return normalised;
            }
            const auto queries = query.apply(backend, *normalised);
            const auto keys = key.apply(backend, *normalised);
            const auto values = value.apply(backend, *normalised);
            if (!queries || !keys || !values) {
                return std::unexpected(!queries ? queries.error() : !keys ? keys.error() : values.error());
            }
            const auto attended = backend.attention(*queries, *keys, *values, config.heads);
            if (!attended) {
                return attended;
            }
            const auto looked = afterAttention.apply(backend, *attended);
            if (!looked) {
                return looked;
            }
            const auto afterLooking = backend.add(tokens, *looked);
            if (!afterLooking) {
                return afterLooking;
            }
            const auto again = beforePerceptron.apply(backend, *afterLooking, config.epsilon);
            if (!again) {
                return again;
            }
            const auto hidden = first.apply(backend, *again);
            if (!hidden) {
                return hidden;
            }
            const auto activated = backend.gelu(*hidden);
            if (!activated) {
                return activated;
            }
            const auto thought = second.apply(backend, *activated);
            if (!thought) {
                return thought;
            }
            return backend.add(*afterLooking, *thought);
        }
    };

    VisionEncoder(VisionEncoderConfig config, std::size_t width, std::size_t patch, std::size_t positions, compute::Linear embedding, compute::Tensor added,
                  std::vector<Block> blocks, Normalisation last, std::shared_ptr<const compute::Backend> backend)
        : config_{config}, width_{width}, patch_{patch}, positions_{positions}, embedding_{std::move(embedding)}, added_{std::move(added)},
          blocks_{std::move(blocks)}, last_{std::move(last)}, backend_{std::move(backend)} {}

    VisionEncoderConfig config_;
    std::size_t width_;
    std::size_t patch_;
    std::size_t positions_;
    compute::Linear embedding_;
    compute::Tensor added_;
    std::vector<Block> blocks_;
    Normalisation last_;
    std::shared_ptr<const compute::Backend> backend_;
    std::size_t splitFrom_{0};                        ///< The first block of the second backend, when there is one.
    std::shared_ptr<const compute::Backend> second_; ///< What computes from that block on. Nothing: the encoder is not split.
};

} // namespace worldbolt
