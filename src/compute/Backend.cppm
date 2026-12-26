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

/// Where the time of a fetch went, on the clock of the machine, from when it was asked to when the
/// program could read the values: three spans that follow each other without a gap.
struct FetchTook {
    /// Whether there was anything to say: a backend that computes in host memory the program reads
    /// brings nothing back.
    bool known{false};
    std::chrono::nanoseconds handingOver{0}; ///< Until the adapter has the batch: its turn, the memory to read from, the last commands, the submission.
    std::chrono::nanoseconds waiting{0};     ///< Until the adapter says it is done with the batch.
    std::chrono::nanoseconds bringingBack{0}; ///< Until the values are in the memory of the program, what the batch kept given back before.

    bool operator==(const FetchTook&) const = default;
};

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
    /// Which of its operations ask for a vector unit of the processor, and which unit, in words. Empty
    /// for a backend that does not compute on it. What a compiler makes of the others is not known.
    [[nodiscard]] virtual std::string vectorUse() const { return {}; }
    /// Whether an operation is computed when it is asked for. A backend on an adapter records it
    /// and computes it later, with the others of its batch: the time between asking for an
    /// operation and having it back is then not the time it takes.
    [[nodiscard]] virtual bool computesAtOnce() const noexcept { return true; }

    /// Whether the time of a part of what is asked can be had from the adapter itself: it is then
    /// marked with `startPart` and `endPart`, and said in the stream the backend publishes in, as
    /// a part of that name, once the adapter is done with it. A backend that computes at once says
    /// no: whoever asks reads its own clock around what it asks.
    [[nodiscard]] virtual bool timesParts() const noexcept { return false; }
    /// What is asked from now on is the part `name`, until `endPart`. A part is not inside another:
    /// starting one ends, unsaid, the one that was open.
    virtual void startPart(std::string_view name) const { static_cast<void>(name); }
    /// The part ends with what was asked last. Without one that is open, nothing.
    virtual void endPart() const {}
    /// The part that is open ends, unsaid: something of it failed, and its time would be that of less than the part.
    virtual void dropPart() const {}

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
    /// The same, with where its time went. A backend that brings nothing back says that nothing is known.
    [[nodiscard]] virtual Result<Tensor> fetchTimed(Tensor tensor, FetchTook& took) const {
        took = {};
        return fetch(std::move(tensor));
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

    // The operations of a transformer (roadmap, W2). A backend that does not compute one yet
    // refuses it with Unsupported: it enters each backend with its scenario against the reference.

    /// Each row of `input` [rows, n] normalised over its n elements, then scaled and moved: from
    /// each element the mean of its row is taken, the result is divided by the root of the
    /// variance of the row plus `epsilon`, multiplied by `weight` [n] and added to `bias` [n].
    /// The variance is the mean of the squares of what is left once the mean is taken.
    [[nodiscard]] virtual Result<Tensor> normaliseRows(const Tensor& /*input*/, const Tensor& /*weight*/, const Tensor& /*bias*/, float /*epsilon*/) const {
        return fail(ErrorCode::Unsupported, std::format("the {} backend does not normalise rows", name()));
    }

    /// Attention with several heads. `queries` [t, n], `keys` [s, n] and `values` [s, n], n a
    /// multiple of `heads`: each head has n / heads columns of the three, the same ones. For a
    /// head and a row of the queries, the weight of each row of the keys is the softmax, over
    /// those rows, of the product of the two rows divided by the root of the columns of a head;
    /// the result is the rows of the values of that head added with those weights: [t, n].
    [[nodiscard]] virtual Result<Tensor> attention(const Tensor& /*queries*/, const Tensor& /*keys*/, const Tensor& /*values*/, std::size_t /*heads*/) const {
        return fail(ErrorCode::Unsupported, std::format("the {} backend does not compute attention", name()));
    }

    /// The same attention with a number added to each product before its softmax, once it is divided: `bias` [h, t, s]
    /// has one for each of its h heads, each row of the queries and each row of the keys. It is how a model says that a
    /// token looks more at one place than at another, whatever the two hold (roadmap, W5).
    [[nodiscard]] virtual Result<Tensor> biasedAttention(const Tensor& /*queries*/, const Tensor& /*keys*/, const Tensor& /*values*/, const Tensor& /*bias*/) const {
        return fail(ErrorCode::Unsupported, std::format("the {} backend does not compute an attention with a bias", name()));
    }

    /// The elements of each row of `input` [rows, n] turned two by two, by the `cosines` and the
    /// `sines` of the row, [rows, d] both, d even and n a multiple of it: every d columns of a row
    /// take the same ones. Of a pair a, b at columns j and j + 1, the first becomes
    /// a cos[j] - b sin[j] and the second b cos[j + 1] + a sin[j + 1]. With one angle for the two
    /// it is a rotation; a published model gives them two (roadmap, W4), and nothing here says that
    /// they are equal. It is how a position is told to an attention without adding it to a token.
    [[nodiscard]] virtual Result<Tensor> turnPairs(const Tensor& /*input*/, const Tensor& /*cosines*/, const Tensor& /*sines*/) const {
        return fail(ErrorCode::Unsupported, std::format("the {} backend does not turn pairs", name()));
    }
};

/// Whether pairs of these rows can be turned by these cosines and sines, which every backend asks before it computes.
[[nodiscard]] Result<void> pairsFit(const Tensor& input, const Tensor& cosines, const Tensor& sines) {
    if (input.rank() != 2 || cosines.rank() != 2 || sines.rank() != 2) {
        return fail(ErrorCode::ShapeMismatch, "pairs are turned in a matrix, by a matrix of cosines and a matrix of sines");
    }
    const std::size_t d = cosines.shape()[1];
    if (d % 2 != 0 || input.shape()[1] % d != 0 || cosines.shape()[0] != input.shape()[0] || !std::ranges::equal(cosines.shape(), sines.shape())) {
        return fail(ErrorCode::ShapeMismatch, std::format("rows {}x{} cannot be turned by cosines {}x{} and sines {}x{}", input.shape()[0], input.shape()[1], cosines.shape()[0], d,
                                                          sines.shape()[0], sines.shape()[1]));
    }
    return {};
}

/// Whether these numbers can be added to the products of an attention of these queries and keys, which every backend asks
/// before it computes. That the operands of the attention fit each other is asked apart.
[[nodiscard]] Result<void> biasFits(const Tensor& queries, const Tensor& keys, const Tensor& bias) {
    if (queries.rank() != 2 || keys.rank() != 2 || bias.rank() != 3) {
        return fail(ErrorCode::ShapeMismatch, "a bias of an attention has a number for each head, each query and each key");
    }
    if (bias.shape()[1] != queries.shape()[0] || bias.shape()[2] != keys.shape()[0]) {
        return fail(ErrorCode::ShapeMismatch, std::format("a bias {}x{}x{} is not that of an attention of {} queries and {} keys", bias.shape()[0], bias.shape()[1], bias.shape()[2],
                                                          queries.shape()[0], keys.shape()[0]));
    }
    return {};
}

/// The definition of each operation. Sums are accumulated in 64-bit floats, in the order of the
/// indices, and rounded once: the result is as close to the exact value as a 32-bit float allows,
/// which is what makes it a fair point of comparison for backends that sum in another order.
class ReferenceBackend final : public Backend {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "reference"; }
    [[nodiscard]] std::string vectorUse() const override { return "no operation asks for a vector unit"; }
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

    [[nodiscard]] Result<Tensor> normaliseRows(const Tensor& input, const Tensor& weight, const Tensor& bias, float epsilon) const override {
        const auto x = operand(input, 2, "the operand of a normalisation of rows");
        const auto w = operand(weight, 1, "the weight of a normalisation of rows");
        const auto b = operand(bias, 1, "the bias of a normalisation of rows");
        if (!x || !w || !b) {
            return std::unexpected(!x ? x.error() : !w ? w.error() : b.error());
        }
        const std::size_t rows = input.shape()[0];
        const std::size_t n = input.shape()[1];
        if (n == 0 || weight.shape()[0] != n || bias.shape()[0] != n) {
            return fail(ErrorCode::ShapeMismatch, std::format("a normalisation of weight {} and bias {} cannot take rows of {} elements", weight.shape()[0],
                                                              bias.shape()[0], n));
        }
        if (!(epsilon >= 0.0F)) {
            return fail(ErrorCode::InvalidArgument, "what is added to the variance of a row is not negative");
        }
        auto result = Tensor::create({rows, n});
        if (!result) {
            return result;
        }
        const auto y = *result->floats();
        for (std::size_t r = 0; r < rows; ++r) {
            double mean = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                mean += static_cast<double>((*x)[r * n + i]);
            }
            mean /= static_cast<double>(n);
            double variance = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double apart = static_cast<double>((*x)[r * n + i]) - mean;
                variance += apart * apart;
            }
            variance /= static_cast<double>(n);
            const double deviation = std::sqrt(variance + static_cast<double>(epsilon));
            for (std::size_t i = 0; i < n; ++i) {
                y[r * n + i] = static_cast<float>((static_cast<double>((*x)[r * n + i]) - mean) / deviation * static_cast<double>((*w)[i]) +
                                                  static_cast<double>((*b)[i]));
            }
        }
        return result;
    }

    [[nodiscard]] Result<Tensor> turnPairs(const Tensor& input, const Tensor& cosines, const Tensor& sines) const override {
        const auto x = operand(input, 2, "the rows whose pairs are turned");
        const auto c = operand(cosines, 2, "the cosines pairs are turned by");
        const auto s = operand(sines, 2, "the sines pairs are turned by");
        if (!x || !c || !s) {
            return std::unexpected(!x ? x.error() : !c ? c.error() : s.error());
        }
        if (auto fits = pairsFit(input, cosines, sines); !fits) {
            return std::unexpected(fits.error());
        }
        const std::size_t rows = input.shape()[0];
        const std::size_t n = input.shape()[1];
        const std::size_t d = cosines.shape()[1];
        auto result = Tensor::create({rows, n});
        if (!result) {
            return result;
        }
        const auto y = *result->floats();
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t j = 0; j < n; j += 2) {
                const auto first = static_cast<double>((*x)[r * n + j]);
                const auto second = static_cast<double>((*x)[r * n + j + 1]);
                const std::size_t at = r * d + j % d;
                y[r * n + j] = static_cast<float>(first * static_cast<double>((*c)[at]) - second * static_cast<double>((*s)[at]));
                y[r * n + j + 1] = static_cast<float>(second * static_cast<double>((*c)[at + 1]) + first * static_cast<double>((*s)[at + 1]));
            }
        }
        return result;
    }

    [[nodiscard]] Result<Tensor> attention(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads) const override {
        return attended(queries, keys, values, heads, {});
    }

    [[nodiscard]] Result<Tensor> biasedAttention(const Tensor& queries, const Tensor& keys, const Tensor& values, const Tensor& bias) const override {
        if (const auto fits = biasFits(queries, keys, bias); !fits) {
            return std::unexpected(fits.error());
        }
        const auto b = bias.floats();
        if (!b) {
            return std::unexpected(b.error());
        }
        return attended(queries, keys, values, bias.shape()[0], *b);
    }

private:
    /// Attention with several heads; `bias` is empty, or holds a number for each head, each query and each key.
    [[nodiscard]] static Result<Tensor> attended(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads, std::span<const float> bias) {
        const auto q = operand(queries, 2, "the queries of an attention");
        const auto k = operand(keys, 2, "the keys of an attention");
        const auto v = operand(values, 2, "the values of an attention");
        if (!q || !k || !v) {
            return std::unexpected(!q ? q.error() : !k ? k.error() : v.error());
        }
        const std::size_t asking = queries.shape()[0];
        const std::size_t asked = keys.shape()[0];
        const std::size_t n = queries.shape()[1];
        if (heads == 0 || n == 0 || n % heads != 0) {
            return fail(ErrorCode::InvalidArgument, std::format("{} columns cannot be shared out to {} heads", n, heads));
        }
        if (keys.shape()[1] != n || values.shape()[1] != n || values.shape()[0] != asked || asked == 0) {
            return fail(ErrorCode::ShapeMismatch, std::format("an attention of queries {}x{}, keys {}x{} and values {}x{} cannot be computed", asking, n, asked,
                                                              keys.shape()[1], values.shape()[0], values.shape()[1]));
        }
        auto result = Tensor::create({asking, n});
        if (!result) {
            return result;
        }
        const auto y = *result->floats();
        const std::size_t width = n / heads;
        const double scale = 1.0 / std::sqrt(static_cast<double>(width));
        std::vector<double> weights(asked);
        for (std::size_t head = 0; head < heads; ++head) {
            const std::size_t first = head * width;
            for (std::size_t t = 0; t < asking; ++t) {
                // The products, then their softmax: the largest is taken from each first, so that no exponential overflows.
                double largest = -std::numeric_limits<double>::infinity();
                for (std::size_t s = 0; s < asked; ++s) {
                    double product = 0.0;
                    for (std::size_t c = 0; c < width; ++c) {
                        product += static_cast<double>((*q)[t * n + first + c]) * static_cast<double>((*k)[s * n + first + c]);
                    }
                    weights[s] = product * scale + (bias.empty() ? 0.0 : static_cast<double>(bias[(head * asking + t) * asked + s]));
                    largest = std::max(largest, weights[s]);
                }
                double sum = 0.0;
                for (std::size_t s = 0; s < asked; ++s) {
                    weights[s] = std::exp(weights[s] - largest);
                    sum += weights[s];
                }
                for (std::size_t c = 0; c < width; ++c) {
                    double added = 0.0;
                    for (std::size_t s = 0; s < asked; ++s) {
                        added += weights[s] * static_cast<double>((*v)[s * n + first + c]);
                    }
                    y[t * n + first + c] = static_cast<float>(added / sum);
                }
            }
        }
        return result;
    }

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
