// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.bricks
// Role: the reusable parts models are assembled from (ADR-006). A brick owns its weights, checks
//       their shapes when it is loaded, and computes through the backend its weights were placed
//       on.

export module worldbolt.compute.bricks;

import std;
import worldbolt.core;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;

export namespace worldbolt::compute {

/// y = x W^T + b, with the weight laid out [outputs, inputs] as the training frameworks write it.
struct Linear {
    Tensor weight;
    Tensor bias;

    /// Reads `<prefix>.weight` and `<prefix>.bias`. Fails with Format when one is missing or when
    /// their shapes do not fit each other.
    [[nodiscard]] static Result<Linear> load(const WeightsFile& weights, std::string_view prefix) {
        const Tensor* weight = weights.find(std::format("{}.weight", prefix));
        const Tensor* bias = weights.find(std::format("{}.bias", prefix));
        if (weight == nullptr || bias == nullptr) {
            return fail(ErrorCode::Format, std::format("the weights have no linear layer named '{}'", prefix));
        }
        if (weight->rank() != 2 || bias->rank() != 1 || bias->shape()[0] != weight->shape()[0]) {
            return fail(ErrorCode::Format, std::format("the linear layer '{}' has a weight and a bias that do not fit", prefix));
        }
        return Linear{*weight, *bias};
    }

    /// The same layer with its weights where `backend` computes: they are moved there once, not
    /// at every use.
    [[nodiscard]] Result<Linear> placedOn(const Backend& backend) && {
        auto placedWeight = backend.place(std::move(weight));
        auto placedBias = backend.place(std::move(bias));
        if (!placedWeight || !placedBias) {
            return std::unexpected(!placedWeight ? placedWeight.error() : placedBias.error());
        }
        return Linear{std::move(*placedWeight), std::move(*placedBias)};
    }

    [[nodiscard]] std::size_t inputs() const noexcept { return weight.shape()[1]; }
    [[nodiscard]] std::size_t outputs() const noexcept { return weight.shape()[0]; }

    [[nodiscard]] Result<Tensor> apply(const Backend& backend, const Tensor& input) const {
        return backend.linear(input, weight, bias);
    }
};

/// A linear layer, a Gaussian error linear unit, a linear layer.
struct Mlp {
    Linear first;
    Linear second;

    /// Reads `<prefix>.0` and `<prefix>.2`, the names a sequence of three modules gives its two
    /// linear layers.
    [[nodiscard]] static Result<Mlp> load(const WeightsFile& weights, std::string_view prefix) {
        auto first = Linear::load(weights, std::format("{}.0", prefix));
        auto second = Linear::load(weights, std::format("{}.2", prefix));
        if (!first || !second) {
            return std::unexpected(!first ? first.error() : second.error());
        }
        if (second->inputs() != first->outputs()) {
            return fail(ErrorCode::Format, std::format("the two layers of '{}' do not fit each other", prefix));
        }
        return Mlp{std::move(*first), std::move(*second)};
    }

    /// The same perceptron with its weights where `backend` computes.
    [[nodiscard]] Result<Mlp> placedOn(const Backend& backend) && {
        auto placedFirst = std::move(first).placedOn(backend);
        auto placedSecond = std::move(second).placedOn(backend);
        if (!placedFirst || !placedSecond) {
            return std::unexpected(!placedFirst ? placedFirst.error() : placedSecond.error());
        }
        return Mlp{std::move(*placedFirst), std::move(*placedSecond)};
    }

    [[nodiscard]] std::size_t inputs() const noexcept { return first.inputs(); }
    [[nodiscard]] std::size_t outputs() const noexcept { return second.outputs(); }

    [[nodiscard]] Result<Tensor> apply(const Backend& backend, const Tensor& input) const {
        auto hidden = first.apply(backend, input);
        if (!hidden) {
            return hidden;
        }
        auto activated = backend.gelu(*hidden);
        if (!activated) {
            return activated;
        }
        return second.apply(backend, *activated);
    }
};

/// Where a token is: its frame in time, or its pair of frames; its row; its column.
struct TokenPlace {
    std::size_t time{0};
    std::size_t row{0};
    std::size_t column{0};
    bool operator==(const TokenPlace&) const = default;
};

/// The cosines and the sines that tell an attention where its tokens are, by turning the pairs of
/// its queries and of its keys (`Backend::turnPairs`), as V-JEPA 2 does (roadmap, W4).
///
/// Of the `columns` of a head, a first part turns with the time of the token, a second with its
/// row, a third with its column, D columns each: twice the half, rounded down, of a third of them,
/// rounded down. What is left is not turned. Column j of a part turns by the place times
/// 1 / 10000^(k / (D / 2)), k being j modulo D / 2: the two columns of a pair have two angles, as
/// in the code of its publisher, and not the one a rotation would have.
struct PlaceTurns {
    Tensor cosines; ///< [tokens, columns of a head]
    Tensor sines;

    [[nodiscard]] static Result<PlaceTurns> of(std::span<const TokenPlace> places, std::size_t columns) {
        const std::size_t part = columns / 3 / 2 * 2;
        if (columns % 2 != 0 || part == 0 || places.empty()) {
            return fail(ErrorCode::InvalidArgument, std::format("{} tokens and {} columns of a head leave no pair to turn for the time, the row and the column", places.size(), columns));
        }
        auto cosines = Tensor::create({places.size(), columns});
        auto sines = Tensor::create({places.size(), columns});
        if (!cosines || !sines) {
            return std::unexpected(!cosines ? cosines.error() : sines.error());
        }
        const auto c = *cosines->floats();
        const auto s = *sines->floats();
        std::ranges::fill(c, 1.0F); // sines are zeros: a column of no part is left as it is
        const std::size_t half = part / 2;
        for (std::size_t token = 0; token < places.size(); ++token) {
            const std::array<std::size_t, 3> at{places[token].time, places[token].row, places[token].column};
            for (std::size_t j = 0; j < 3 * part; ++j) {
                const double slowed = std::pow(10000.0, static_cast<double>(j % part % half) / static_cast<double>(half));
                const double angle = static_cast<double>(at[j / part]) / slowed;
                c[token * columns + j] = static_cast<float>(std::cos(angle));
                s[token * columns + j] = static_cast<float>(std::sin(angle));
            }
        }
        return PlaceTurns{std::move(*cosines), std::move(*sines)};
    }

    /// The same where `backend` computes: they are moved there once.
    [[nodiscard]] Result<PlaceTurns> placedOn(const Backend& backend) && {
        auto placedCosines = backend.place(std::move(cosines));
        auto placedSines = backend.place(std::move(sines));
        if (!placedCosines || !placedSines) {
            return std::unexpected(!placedCosines ? placedCosines.error() : placedSines.error());
        }
        return PlaceTurns{std::move(*placedCosines), std::move(*placedSines)};
    }

    /// The queries or the keys of an attention, [tokens, heads x columns], turned.
    [[nodiscard]] Result<Tensor> apply(const Backend& backend, const Tensor& rows) const { return backend.turnPairs(rows, cosines, sines); }
};

/// The numbers an attention adds to its products to say how one place of an image looks at another, which depend on how far
/// apart the two are and on nothing else, as BEiT does (roadmap, W5).
///
/// The tokens are one for the whole image, then the patches of a grid, row after row. `table` has a row for each way two
/// patches can be apart, and a column for each head: (2 down - 1) (2 across - 1) rows, for a patch that asks i rows below
/// and j columns right of the one it looks at the row (i + down - 1) (2 across - 1) + j + across - 1; then three more, for
/// the image looking at a patch, a patch looking at the image, and the image looking at itself.
struct PlacesApart {
    /// The bias of an attention, [heads, tokens, tokens]: the token that asks, then the one it looks at.
    [[nodiscard]] static Result<Tensor> bias(const Tensor& table, std::size_t across, std::size_t down) {
        const auto numbers = table.floats();
        if (!numbers) {
            return std::unexpected(numbers.error());
        }
        if (across == 0 || down == 0 || table.rank() != 2 || table.shape()[1] == 0 || table.shape()[0] != (2 * down - 1) * (2 * across - 1) + 3) {
            return fail(ErrorCode::ShapeMismatch, std::format("a table {} is not that of the places of {}x{} patches apart from each other", table.shape(), across, down));
        }
        const std::size_t heads = table.shape()[1];
        const std::size_t tokens = 1 + across * down;
        const std::size_t apart = table.shape()[0] - 3;
        auto bias = Tensor::create({heads, tokens, tokens});
        if (!bias) {
            return bias;
        }
        const auto into = *bias->floats();
        for (std::size_t asking = 0; asking < tokens; ++asking) {
            for (std::size_t asked = 0; asked < tokens; ++asked) {
                std::size_t row = 0;
                if (asking == 0 || asked == 0) {
                    row = asking != 0 ? apart + 1 : asked != 0 ? apart : apart + 2;
                } else {
                    const std::size_t from = asking - 1;
                    const std::size_t to = asked - 1;
                    row = (from / across + down - 1 - to / across) * (2 * across - 1) + from % across + across - 1 - to % across;
                }
                for (std::size_t head = 0; head < heads; ++head) {
                    into[(head * tokens + asking) * tokens + asked] = (*numbers)[row * heads + head];
                }
            }
        }
        return bias;
    }
};

} // namespace worldbolt::compute
