// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.avx2
// Role: a backend that computes the linear layer with 256-bit vector instructions and fused
//       multiply-add (ADR-006). It is not the definition of anything: its results are compared
//       with the reference backend's within a stated tolerance. The operations it does not
//       accelerate are the reference's own. The vector code itself is in Avx2Kernels.cpp.

module;

#if defined(__x86_64__)
#include "Avx2Kernels.hpp"
#endif

export module worldbolt.compute.avx2;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;

export namespace worldbolt::compute {

class Avx2Backend final : public Backend {
public:
    /// The tolerance of the linear layer against the reference backend: an output may differ from
    /// the reference's by this fraction of the sum of the magnitudes of the terms it adds up
    /// (each product of an input and a weight, and the bias). The largest fraction measured when
    /// the backend was written was 8.7e-8.
    static constexpr double linearTolerance = 1e-6;

    /// Fails with Unsupported when the processor has no 256-bit unit with fused multiply-add, or
    /// when the system does not save its registers: `units` is what the inventory found.
    [[nodiscard]] static Result<std::shared_ptr<const Avx2Backend>> create(std::span<const VectorUnit> units) {
        const bool usable = std::ranges::any_of(units, [](const VectorUnit& unit) {
            return unit.name == "AVX2" && unit.fusedMultiplyAdd;
        });
        if (!usable) {
            return fail(ErrorCode::Unsupported, "this processor has no AVX2 unit with fused multiply-add that the system lets programs use");
        }
#if defined(__x86_64__)
        return std::shared_ptr<const Avx2Backend>{new Avx2Backend};
#else
        return fail(ErrorCode::Unsupported, "the AVX2 backend exists on x86-64 only");
#endif
    }

    [[nodiscard]] std::string_view name() const noexcept override { return "AVX2"; }
    [[nodiscard]] std::string vectorUse() const override {
        return "the linear layer, and the products and sums of attention, ask for AVX2 with fused multiply-add, 8 numbers of 32 bits at a time; the other operations ask for no vector unit";
    }
    [[nodiscard]] ElementType precision() const noexcept override { return ElementType::Float32; }
    [[nodiscard]] DomainId domain() const noexcept override { return hostDomain; }

    [[nodiscard]] Result<Tensor> linear(const Tensor& input, const Tensor& weight, const Tensor& bias) const override {
#if defined(__x86_64__)
        if (input.rank() != 2 || weight.rank() != 2 || bias.rank() != 1 || weight.shape()[1] != input.shape()[1] ||
            bias.shape()[0] != weight.shape()[0]) {
            return reference_.linear(input, weight, bias); // the reference says what is wrong with the shapes
        }
        const auto x = input.floats();
        const auto w = weight.floats();
        const auto b = bias.floats();
        if (!x || !w || !b) {
            return std::unexpected(!x ? x.error() : !w ? w.error() : b.error());
        }
        const std::size_t rows = input.shape()[0];
        const std::size_t in = input.shape()[1];
        const std::size_t out = weight.shape()[0];
        auto result = Tensor::create({rows, out});
        if (!result) {
            return result;
        }
        const auto y = *result->floats();
        avx2::linear(x->data(), w->data(), b->data(), y.data(), rows, in, out);
        return result;
#else
        return reference_.linear(input, weight, bias);
#endif
    }

    // Not accelerated: these are the reference's results, bit for bit.
    [[nodiscard]] Result<Tensor> gelu(const Tensor& input) const override { return reference_.gelu(input); }
    [[nodiscard]] Result<Tensor> add(const Tensor& first, const Tensor& second) const override {
        return reference_.add(first, second);
    }
    [[nodiscard]] Result<Tensor> concatenateColumns(std::span<const Tensor* const> parts) const override {
        return reference_.concatenateColumns(parts);
    }
    [[nodiscard]] Result<Tensor> meanOfRows(const Tensor& input) const override { return reference_.meanOfRows(input); }
    [[nodiscard]] Result<Tensor> repeatRow(const Tensor& row, std::size_t rows) const override {
        return reference_.repeatRow(row, rows);
    }
    [[nodiscard]] Result<Tensor> clamp(const Tensor& input, float low, float high) const override {
        return reference_.clamp(input, low, high);
    }
    [[nodiscard]] Result<Tensor> normaliseRows(const Tensor& input, const Tensor& weight, const Tensor& bias, float epsilon) const override {
        return reference_.normaliseRows(input, weight, bias, epsilon);
    }
    [[nodiscard]] Result<Tensor> turnPairs(const Tensor& input, const Tensor& cosines, const Tensor& sines) const override { return reference_.turnPairs(input, cosines, sines); }

    /// The tolerance of attention against the reference backend: an output may differ from the
    /// reference's by this fraction of the largest magnitude among the values of its column that
    /// it weighs. It holds for products of magnitude up to 30 before their softmax. A product too
    /// large for a 32-bit float is computed again in 64-bit floats, as the reference computes it.
    static constexpr double attentionTolerance = 2e-6;

    /// Attention whose products and sums are the kernel of the linear layer: for each head, the
    /// products of its queries and keys are a linear layer whose weights are the keys, and the
    /// values added with their weights a linear layer whose weights are the values turned. The
    /// softmax between them is computed in 64-bit floats, as the reference computes it.
    [[nodiscard]] Result<Tensor> attention(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads) const override {
        return attended(queries, keys, values, heads, nullptr);
    }
    /// The same with a number added to each product before its softmax, in 64-bit floats: the tolerance is the same.
    [[nodiscard]] Result<Tensor> biasedAttention(const Tensor& queries, const Tensor& keys, const Tensor& values, const Tensor& bias) const override {
        if (const auto fits = biasFits(queries, keys, bias); !fits) {
            return std::unexpected(fits.error());
        }
        return attended(queries, keys, values, bias.shape()[0], &bias);
    }

private:
    /// Attention, with `bias` [heads, queries, keys] or with none.
    [[nodiscard]] Result<Tensor> attended(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads, const Tensor* bias) const {
#if defined(__x86_64__)
        if (queries.rank() != 2 || keys.rank() != 2 || values.rank() != 2 || heads == 0 || queries.shape()[1] == 0 || queries.shape()[1] % heads != 0 ||
            keys.shape()[1] != queries.shape()[1] || values.shape()[1] != queries.shape()[1] || values.shape()[0] != keys.shape()[0] || keys.shape()[0] == 0) {
            return byReference(queries, keys, values, heads, bias); // the reference says what is wrong
        }
        const auto q = queries.floats();
        const auto k = keys.floats();
        const auto v = values.floats();
        if (!q || !k || !v) {
            return std::unexpected(!q ? q.error() : !k ? k.error() : v.error());
        }
        std::span<const float> moved;
        if (bias != nullptr) {
            const auto b = bias->floats();
            if (!b) {
                return std::unexpected(b.error());
            }
            moved = *b;
        }
        const std::size_t asking = queries.shape()[0];
        const std::size_t asked = keys.shape()[0];
        const std::size_t n = queries.shape()[1];
        const std::size_t width = n / heads;
        auto result = Tensor::create({asking, n});
        if (!result) {
            return result;
        }
        const auto y = *result->floats();
        const double scale = 1.0 / std::sqrt(static_cast<double>(width));
        // The columns of a head, side by side: the kernel takes rows that follow each other.
        std::vector<float> ofQueries(asking * width);
        std::vector<float> ofKeys(asked * width);
        std::vector<float> turned(width * asked); // the values of the head, a row for each column
        std::vector<float> weights(asking * asked);
        std::vector<float> added(asking * width);
        const std::vector<float> nothing(std::max(asked, width), 0.0F);
        for (std::size_t head = 0; head < heads; ++head) {
            const std::size_t first = head * width;
            for (std::size_t t = 0; t < asking; ++t) {
                std::copy_n(q->data() + t * n + first, width, ofQueries.data() + t * width);
            }
            for (std::size_t s = 0; s < asked; ++s) {
                std::copy_n(k->data() + s * n + first, width, ofKeys.data() + s * width);
                for (std::size_t c = 0; c < width; ++c) {
                    turned[c * asked + s] = (*v)[s * n + first + c];
                }
            }
            avx2::linear(ofQueries.data(), ofKeys.data(), nothing.data(), weights.data(), asking, width, asked);
            std::vector<double> exact(asked);
            for (std::size_t t = 0; t < asking; ++t) {
                float* const row = weights.data() + t * asked;
                // A product too large for a 32-bit float came out of the kernel as no number to compare: the products
                // of that row are computed again in 64-bit floats, as the reference computes them.
                const bool overflowed = std::ranges::any_of(std::span{row, asked}, [](float product) { return !std::isfinite(product); });
                double largest = -std::numeric_limits<double>::infinity();
                for (std::size_t s = 0; s < asked; ++s) {
                    double product = static_cast<double>(row[s]);
                    if (overflowed) {
                        product = 0.0;
                        for (std::size_t c = 0; c < width; ++c) {
                            product += static_cast<double>(ofQueries[t * width + c]) * static_cast<double>(ofKeys[s * width + c]);
                        }
                    }
                    exact[s] = product * scale + (moved.empty() ? 0.0 : static_cast<double>(moved[(head * asking + t) * asked + s]));
                    largest = std::max(largest, exact[s]);
                }
                double sum = 0.0;
                for (std::size_t s = 0; s < asked; ++s) {
                    exact[s] = std::exp(exact[s] - largest);
                    sum += exact[s];
                }
                for (std::size_t s = 0; s < asked; ++s) {
                    row[s] = static_cast<float>(exact[s] / sum);
                }
            }
            avx2::linear(weights.data(), turned.data(), nothing.data(), added.data(), asking, asked, width);
            for (std::size_t t = 0; t < asking; ++t) {
                std::copy_n(added.data() + t * width, width, y.data() + t * n + first);
            }
        }
        return result;
#else
        return byReference(queries, keys, values, heads, bias);
#endif
    }
    [[nodiscard]] Result<Tensor> byReference(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads, const Tensor* bias) const {
        return bias != nullptr ? reference_.biasedAttention(queries, keys, values, *bias) : reference_.attention(queries, keys, values, heads);
    }

    Avx2Backend() = default;

    ReferenceBackend reference_;
};

} // namespace worldbolt::compute
