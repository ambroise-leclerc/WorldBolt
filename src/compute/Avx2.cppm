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

private:
    Avx2Backend() = default;

    ReferenceBackend reference_;
};

} // namespace worldbolt::compute
