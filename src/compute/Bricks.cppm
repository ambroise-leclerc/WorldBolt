// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.bricks
// Role: the reusable parts models are assembled from (ADR-006). A brick owns its weights, checks
//       their shapes when it is loaded, and computes through whatever backend it is given.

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

} // namespace worldbolt::compute
