// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - models
// Role: the block of a transformer, assembled from the bricks of the engine, which the image
//       encoder and the video encoder are both made of (ADR-006; roadmap, W2 to W4). Every token
//       looks at all the others, by attention, then goes through a perceptron; each of the two is
//       added to what came in.
//
// Nothing here says which model it is of: the names of the layers are given, and so are the turns
// that tell an attention where its tokens are, or the table of what it adds for two places apart,
// when a model has them.

export module worldbolt.models.transformer;

import std;
import worldbolt.core;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.bricks;
import worldbolt.compute.safetensors;

export namespace worldbolt {

/// The names a publisher gives the layers of a block, after the name of the block.
struct BlockNames {
    std::string_view query;
    std::string_view key;
    std::string_view value;
    std::string_view afterAttention;
    std::string_view beforeAttention{"norm1"};
    std::string_view beforePerceptron{"norm2"};
    std::string_view first{"mlp.fc1"};
    std::string_view second{"mlp.fc2"};
    std::string_view scaleOfAttention{"layer_scale1.lambda1"}; ///< What multiplies what an attention gives, when the weights hold it.
    std::string_view scaleOfPerceptron{"layer_scale2.lambda1"};
    bool keysWithoutBias{false};   ///< The layer of the keys has no bias, by the design of the model: it is taken as zeros.
    std::string_view placesApart{}; ///< The table of what an attention adds for two places apart. Empty: the model has none.
};

/// The patches of the images a model whose attentions have such a table is for.
struct PatchGrid {
    std::size_t across{0};
    std::size_t down{0};
};

/// The blocks a file of weights holds under `prefix`: as many as the highest number a tensor bears
/// after it. Fails with Format when a tensor under it bears no number: a file with a block missing
/// is refused when that block is loaded, not read as a shorter model.
[[nodiscard]] Result<std::size_t> countBlocks(std::span<const std::string> names, std::string_view prefix) {
    std::size_t count = 0;
    for (const std::string& name : names) {
        if (!name.starts_with(prefix)) {
            continue;
        }
        const std::string_view rest = std::string_view{name}.substr(prefix.size());
        std::size_t number = 0;
        const auto [end, error] = std::from_chars(rest.data(), rest.data() + rest.size(), number);
        if (error != std::errc{} || end == rest.data() + rest.size() || *end != '.' || number >= 4096) {
            return fail(ErrorCode::Format, std::format("the tensor '{}' is of no block of an encoder", name));
        }
        count = std::max(count, number + 1);
    }
    return count;
}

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
struct TransformerBlock {
    Normalisation beforeAttention;
    compute::Linear query;
    compute::Linear key;
    compute::Linear value;
    compute::Linear afterAttention; ///< With the scale of the block folded into it, when it has one.
    Normalisation beforePerceptron;
    compute::Linear first;
    compute::Linear second; ///< The same.
    std::optional<compute::Tensor> placesApart{}; ///< What its attention adds for each head and each pair of tokens, when the model has a table of it.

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

    /// A layer its publisher gave no bias, taken with a bias of zeros. One that has a bias is not the model the names are of.
    [[nodiscard]] static Result<compute::Linear> withoutBias(const compute::WeightsFile& weights, std::string_view layer) {
        const compute::Tensor* weight = weights.find(std::format("{}.weight", layer));
        if (weight == nullptr || weight->rank() != 2 || weights.find(std::format("{}.bias", layer)) != nullptr) {
            return fail(ErrorCode::Format, std::format("the weights have no layer without a bias named '{}'", layer));
        }
        auto zeros = compute::Tensor::create({weight->shape()[0]});
        if (!zeros) {
            return std::unexpected(zeros.error());
        }
        return compute::Linear{*weight, std::move(*zeros)};
    }

    /// `grid` is that of the patches of an image, for a model whose names have a table of the places apart.
    [[nodiscard]] static Result<TransformerBlock> load(const compute::WeightsFile& weights, std::string_view prefix, const BlockNames& names, std::size_t width, PatchGrid grid = {}) {
        auto beforeAttention = Normalisation::load(weights, std::format("{}.{}", prefix, names.beforeAttention), width);
        auto query = compute::Linear::load(weights, std::format("{}.{}", prefix, names.query));
        const std::string keyName = std::format("{}.{}", prefix, names.key);
        auto key = names.keysWithoutBias ? withoutBias(weights, keyName) : compute::Linear::load(weights, keyName);
        auto value = compute::Linear::load(weights, std::format("{}.{}", prefix, names.value));
        auto afterAttention = scaled(weights, std::format("{}.{}", prefix, names.afterAttention), std::format("{}.{}", prefix, names.scaleOfAttention));
        auto beforePerceptron = Normalisation::load(weights, std::format("{}.{}", prefix, names.beforePerceptron), width);
        auto first = compute::Linear::load(weights, std::format("{}.{}", prefix, names.first));
        auto second = scaled(weights, std::format("{}.{}", prefix, names.second), std::format("{}.{}", prefix, names.scaleOfPerceptron));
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
        std::optional<compute::Tensor> placesApart;
        if (!names.placesApart.empty()) {
            const compute::Tensor* table = weights.find(std::format("{}.{}", prefix, names.placesApart));
            if (table == nullptr) {
                return fail(ErrorCode::Format, std::format("the block '{}' has no table of what its attention adds for two places apart", prefix));
            }
            auto bias = compute::PlacesApart::bias(*table, grid.across, grid.down);
            if (!bias) {
                return fail(ErrorCode::Format, std::format("the block '{}': {}", prefix, bias.error().message));
            }
            placesApart = std::move(*bias);
        }
        return TransformerBlock{std::move(*beforeAttention),  std::move(*query), std::move(*key),    std::move(*value),     std::move(*afterAttention),
                                std::move(*beforePerceptron), std::move(*first), std::move(*second), std::move(placesApart)};
    }

    [[nodiscard]] Result<TransformerBlock> placedOn(const compute::Backend& backend) && {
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
        std::optional<compute::Tensor> apart;
        if (placesApart) {
            auto placed = backend.place(std::move(*placesApart));
            if (!placed) {
                return std::unexpected(placed.error());
            }
            apart = std::move(*placed);
        }
        return TransformerBlock{std::move(*a), std::move(*q), std::move(*k), std::move(*v), std::move(*o), std::move(*p), std::move(*f), std::move(*s), std::move(apart)};
    }

    /// With `turns`, the queries and the keys are turned by the places of their tokens.
    [[nodiscard]] Result<compute::Tensor> apply(const compute::Backend& backend, const compute::Tensor& tokens, std::size_t heads, float epsilon,
                                                const compute::PlaceTurns* turns = nullptr) const {
        const auto normalised = beforeAttention.apply(backend, tokens, epsilon);
        if (!normalised) {
            return normalised;
        }
        auto queries = query.apply(backend, *normalised);
        auto keys = key.apply(backend, *normalised);
        const auto values = value.apply(backend, *normalised);
        if (!queries || !keys || !values) {
            return std::unexpected(!queries ? queries.error() : !keys ? keys.error() : values.error());
        }
        if (turns != nullptr) {
            queries = turns->apply(backend, *queries);
            keys = turns->apply(backend, *keys);
            if (!queries || !keys) {
                return std::unexpected(!queries ? queries.error() : keys.error());
            }
        }
        if (placesApart && placesApart->shape()[0] != heads) {
            return fail(ErrorCode::InvalidArgument, std::format("the weights add to their attentions for {} heads, not {}", placesApart->shape()[0], heads));
        }
        const auto attended = placesApart ? backend.biasedAttention(*queries, *keys, *values, *placesApart) : backend.attention(*queries, *keys, *values, heads);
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
        const auto again = beforePerceptron.apply(backend, *afterLooking, epsilon);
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

/// The bytes of the weights of a block, in 32-bit floats.
[[nodiscard]] std::uint64_t weightBytesOf(const TransformerBlock& block) noexcept {
    const auto of = [](const auto&... tensors) { return (std::uint64_t{0} + ... + (static_cast<std::uint64_t>(tensors.elementCount()) * sizeof(float))); };
    return of(block.beforeAttention.weight, block.beforeAttention.bias, block.query.weight, block.query.bias, block.key.weight, block.key.bias, block.value.weight, block.value.bias,
              block.afterAttention.weight, block.afterAttention.bias, block.beforePerceptron.weight, block.beforePerceptron.bias, block.first.weight, block.first.bias, block.second.weight,
              block.second.bias) +
           (block.placesApart ? of(*block.placesApart) : 0);
}

/// The blocks from `from` on are placed on another backend than those before them.
struct LaterBlocks {
    std::size_t from{0};
    const compute::Backend* backend{nullptr};
};

/// The blocks a file holds under `prefix`, placed where `backend` computes, each given back to its
/// source once it is placed. With `later`, those from its first on are placed on its backend, and never on the other;
/// fails with InvalidArgument when one of the two would compute none. Fails with Format when there is none, or when one is missing or does
/// not fit tokens of `width` numbers.
[[nodiscard]] Result<std::vector<TransformerBlock>> placedBlocks(const compute::WeightsSource& weights, std::string_view prefix, const BlockNames& names, std::size_t width,
                                                                 const compute::Backend& backend, std::optional<LaterBlocks> later = std::nullopt, PatchGrid grid = {}) {
    const auto count = countBlocks(weights.names(), prefix);
    if (!count) {
        return std::unexpected(count.error());
    }
    if (*count == 0) {
        return fail(ErrorCode::Format, std::format("the weights hold no block: no tensor is named '{}0.' and what follows", prefix));
    }
    if (later && (later->from == 0 || later->from >= *count)) {
        return fail(ErrorCode::InvalidArgument, std::format("an encoder of {} blocks is split before its block 2 to {}: before block {} one of its two backends "
                                                            "would compute none",
                                                            *count, *count, later->from + 1));
    }
    std::vector<TransformerBlock> blocks;
    for (std::size_t index = 0; index < *count; ++index) {
        const std::string name = std::format("{}{}", prefix, index);
        const auto part = weights.part(name + "."); // given back at the end of the turn
        if (!part) {
            return std::unexpected(part.error());
        }
        auto block = TransformerBlock::load(**part, name, names, width, grid);
        if (!block) {
            return std::unexpected(block.error());
        }
        auto placed = std::move(*block).placedOn(later && index >= later->from ? *later->backend : backend);
        if (!placed) {
            return std::unexpected(placed.error());
        }
        blocks.push_back(std::move(*placed));
    }
    return blocks;
}

} // namespace worldbolt
