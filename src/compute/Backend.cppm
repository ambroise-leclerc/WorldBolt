// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.backend
// Role: the operations of the compute engine and the backend that defines them (ADR-006). An
//       operation is here because a model of the workshop uses it. The reference backend is
//       scalar, portable and written to be read: it is what every other backend is compared with.

export module worldbolt.compute.backend;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;

namespace worldbolt::compute {

/// The elements of a readable tensor of 32-bit floats with exactly `rank` dimensions.
[[nodiscard]] Result<std::span<const float>> operand(const Tensor& tensor, std::size_t rank, std::string_view what) {
    if (tensor.rank() != rank) {
        return fail(ErrorCode::ShapeMismatch, std::format("{} must have {} dimensions, not {}", what, rank, tensor.rank()));
    }
    return tensor.floats();
}

} // namespace worldbolt::compute

export namespace worldbolt::compute {

/// What a backend computes. Operands and results are tensors of 32-bit floats; a matrix has one
/// row per token and one column per feature.
class Backend {
public:
    Backend() = default;
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;
    virtual ~Backend() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    /// The element type the backend computes in.
    [[nodiscard]] virtual ElementType precision() const noexcept = 0;
    /// The memory domain its operands must be in.
    [[nodiscard]] virtual DomainId domain() const noexcept = 0;
    /// The adapter it computes on, with the driver that reaches it. Empty for the processor.
    [[nodiscard]] virtual std::string device() const { return {}; }

    /// A tensor this backend can compute on, with the values of `tensor`, which the program can
    /// read. Every operand of an operation must have been placed, or produced by this backend. A
    /// backend that computes in host memory the program reads gives the tensor back as it is.
    [[nodiscard]] virtual Result<Tensor> place(Tensor tensor) const {
        if (tensor.heldElements() != nullptr) {
            return fail(ErrorCode::InvalidArgument, "another executor holds this tensor: fetch it through its own backend first");
        }
        return tensor;
    }
    /// The values of a tensor of this backend, where the program can read them.
    [[nodiscard]] virtual Result<Tensor> fetch(Tensor tensor) const {
        if (tensor.heldElements() != nullptr) {
            return fail(ErrorCode::InvalidArgument, "another executor holds this tensor: fetch it through its own backend");
        }
        return tensor;
    }

    /// `input` [rows, in] times the transpose of `weight` [out, in], plus `bias` [out]: [rows, out].
    [[nodiscard]] virtual Result<Tensor> linear(const Tensor& input, const Tensor& weight, const Tensor& bias) const = 0;
    /// The Gaussian error linear unit of every element: x / 2 * (1 + erf(x / sqrt(2))).
    [[nodiscard]] virtual Result<Tensor> gelu(const Tensor& input) const = 0;
    /// The sum, element by element, of two tensors of the same shape.
    [[nodiscard]] virtual Result<Tensor> add(const Tensor& first, const Tensor& second) const = 0;
    /// Matrices with the same number of rows, side by side: [rows, sum of the columns].
    [[nodiscard]] virtual Result<Tensor> concatenateColumns(std::span<const Tensor* const> parts) const = 0;
    /// The mean of the rows of a matrix: [1, columns].
    [[nodiscard]] virtual Result<Tensor> meanOfRows(const Tensor& input) const = 0;
    /// A matrix of one row repeated `rows` times: [rows, columns].
    [[nodiscard]] virtual Result<Tensor> repeatRow(const Tensor& row, std::size_t rows) const = 0;
    /// Every element brought back into [low, high].
    [[nodiscard]] virtual Result<Tensor> clamp(const Tensor& input, float low, float high) const = 0;
};

/// The definition of each operation. Sums are accumulated in 64-bit floats, in the order of the
/// indices, and rounded once: the result is as close to the exact value as a 32-bit float allows,
/// which is what makes it a fair point of comparison for backends that sum in another order.
class ReferenceBackend final : public Backend {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "reference"; }
    [[nodiscard]] ElementType precision() const noexcept override { return ElementType::Float32; }
    [[nodiscard]] DomainId domain() const noexcept override { return hostDomain; }

    [[nodiscard]] Result<Tensor> linear(const Tensor& input, const Tensor& weight, const Tensor& bias) const override {
        const auto x = operand(input, 2, "the input of a linear layer");
        const auto w = operand(weight, 2, "the weight of a linear layer");
        const auto b = operand(bias, 1, "the bias of a linear layer");
        if (!x || !w || !b) {
            return std::unexpected(!x ? x.error() : !w ? w.error() : b.error());
        }
        const std::size_t rows = input.shape()[0];
        const std::size_t in = input.shape()[1];
        const std::size_t out = weight.shape()[0];
        if (weight.shape()[1] != in || bias.shape()[0] != out) {
            return fail(ErrorCode::ShapeMismatch,
                        std::format("a linear layer of weight {}x{} and bias {} cannot take {} features", out,
                                    weight.shape()[1], bias.shape()[0], in));
        }
        auto result = Tensor::create({rows, out});
        if (!result) {
            return result;
        }
        const auto y = *result->floats();
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t o = 0; o < out; ++o) {
                double sum = static_cast<double>((*b)[o]);
                for (std::size_t k = 0; k < in; ++k) {
                    sum += static_cast<double>((*x)[r * in + k]) * static_cast<double>((*w)[o * in + k]);
                }
                y[r * out + o] = static_cast<float>(sum);
            }
        }
        return result;
    }

    [[nodiscard]] Result<Tensor> gelu(const Tensor& input) const override {
        return elementwise(input, [](float value) {
            const auto x = static_cast<double>(value);
            return static_cast<float>(0.5 * x * (1.0 + std::erf(x / std::numbers::sqrt2)));
        });
    }

    [[nodiscard]] Result<Tensor> add(const Tensor& first, const Tensor& second) const override {
        const auto a = first.floats();
        const auto b = second.floats();
        if (!a || !b) {
            return std::unexpected(!a ? a.error() : b.error());
        }
        if (!std::ranges::equal(first.shape(), second.shape())) {
            return fail(ErrorCode::ShapeMismatch, "two tensors of different shapes cannot be added");
        }
        auto result = Tensor::create({first.shape().begin(), first.shape().end()});
        if (!result) {
            return result;
        }
        const auto y = *result->floats();
        for (std::size_t i = 0; i < y.size(); ++i) {
            y[i] = (*a)[i] + (*b)[i];
        }
        return result;
    }

    [[nodiscard]] Result<Tensor> concatenateColumns(std::span<const Tensor* const> parts) const override {
        if (parts.empty()) {
            return fail(ErrorCode::InvalidArgument, "there is nothing to concatenate");
        }
        std::size_t columns = 0;
        for (const Tensor* part : parts) {
            if (const auto elements = operand(*part, 2, "a part of a concatenation"); !elements) {
                return std::unexpected(elements.error());
            }
            if (part->shape()[0] != parts.front()->shape()[0]) {
                return fail(ErrorCode::ShapeMismatch, "matrices with different numbers of rows cannot be put side by side");
            }
            columns += part->shape()[1];
        }
        const std::size_t rows = parts.front()->shape()[0];
        auto result = Tensor::create({rows, columns});
        if (!result) {
            return result;
        }
        const auto y = *result->floats();
        std::size_t offset = 0;
        for (const Tensor* part : parts) {
            const auto elements = *part->floats();
            const std::size_t width = part->shape()[1];
            for (std::size_t r = 0; r < rows; ++r) {
                std::ranges::copy(elements.subspan(r * width, width), y.begin() + static_cast<std::ptrdiff_t>(r * columns + offset));
            }
            offset += width;
        }
        return result;
    }

    [[nodiscard]] Result<Tensor> meanOfRows(const Tensor& input) const override {
        const auto x = operand(input, 2, "the operand of a mean of rows");
        if (!x) {
            return std::unexpected(x.error());
        }
        const std::size_t rows = input.shape()[0];
        const std::size_t columns = input.shape()[1];
        auto result = Tensor::create({1, columns});
        if (!result) {
            return result;
        }
        const auto y = *result->floats();
        for (std::size_t c = 0; c < columns; ++c) {
            double sum = 0.0;
            for (std::size_t r = 0; r < rows; ++r) {
                sum += static_cast<double>((*x)[r * columns + c]);
            }
            y[c] = static_cast<float>(sum / static_cast<double>(rows));
        }
        return result;
    }

    [[nodiscard]] Result<Tensor> repeatRow(const Tensor& row, std::size_t rows) const override {
        const auto x = operand(row, 2, "the row to repeat");
        if (!x) {
            return std::unexpected(x.error());
        }
        if (row.shape()[0] != 1) {
            return fail(ErrorCode::ShapeMismatch, "only a matrix of one row can be repeated");
        }
        auto result = Tensor::create({rows, row.shape()[1]});
        if (!result) {
            return result;
        }
        const auto y = *result->floats();
        for (std::size_t r = 0; r < rows; ++r) {
            std::ranges::copy(*x, y.begin() + static_cast<std::ptrdiff_t>(r * x->size()));
        }
        return result;
    }

    [[nodiscard]] Result<Tensor> clamp(const Tensor& input, float low, float high) const override {
        if (!(low <= high)) {
            return fail(ErrorCode::InvalidArgument, "the bounds of a clamp are not ordered");
        }
        return elementwise(input, [low, high](float value) { return std::clamp(value, low, high); });
    }

private:
    template <typename Function>
    [[nodiscard]] static Result<Tensor> elementwise(const Tensor& input, Function function) {
        const auto x = input.floats();
        if (!x) {
            return std::unexpected(x.error());
        }
        auto result = Tensor::create({input.shape().begin(), input.shape().end()});
        if (!result) {
            return result;
        }
        std::ranges::transform(*x, result->floats()->begin(), function);
        return result;
    }
};

} // namespace worldbolt::compute
