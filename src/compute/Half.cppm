// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - compute engine
// Role: a backend that keeps every tensor in 16-bit floats (ADR-006, point 3; roadmap, E4):
//       precision is a parameter of an experiment. What it is given and what each operation
//       gives is rounded to the nearest IEEE half-precision float, and held as the 32-bit float
//       of that value, which every half has exactly.
//
// It is the reference backend with that rounding, and no faster: it is there to measure what the
// precision costs a model, on images and on a task, before any backend is written to gain from
// it. It measures a lower bound of that cost: the sums inside an operation are those of the
// reference, in 64-bit floats, and only their result is rounded; a backend that summed in 16-bit
// floats would lose more.

export module worldbolt.compute.half;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;

export namespace worldbolt::compute {

/// The IEEE half-precision float nearest to a 32-bit float, ties to the even one: a value beyond
/// the largest half is an infinity, one below the smallest is a zero, both with their sign.
[[nodiscard]] constexpr std::uint16_t narrowToHalf(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
    const std::uint32_t exponent = (bits >> 23) & 0xFFU;
    std::uint32_t fraction = bits & 0x7F'FFFFU;
    if (exponent == 0xFFU) {
        // Infinity, or not a number: kept as what it is.
        return static_cast<std::uint16_t>(sign | 0x7C00U | (fraction != 0 ? 0x200U | (fraction >> 13) : 0U));
    }
    // The exponent of a half goes from -14 to 15; that of this float is exponent - 127.
    const int unbiased = static_cast<int>(exponent) - 127;
    if (unbiased > 15) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    if (unbiased >= -14) {
        // A normal half: 10 bits of the fraction are kept, the 13 others decide the rounding.
        std::uint32_t half = (static_cast<std::uint32_t>(unbiased + 15) << 10) | (fraction >> 13);
        const std::uint32_t rest = fraction & 0x1FFFU;
        if (rest > 0x1000U || (rest == 0x1000U && (half & 1U) != 0)) {
            ++half; // may carry into the exponent, up to infinity: both are what rounding gives
        }
        return static_cast<std::uint16_t>(sign | half);
    }
    if (unbiased < -25 || exponent == 0) {
        return sign; // below half of the smallest half, or a 32-bit subnormal, far below it
    }
    // A subnormal half: the leading bit is written, and the whole shifted to the exponent of -14.
    fraction |= 0x80'0000U;
    const auto shift = static_cast<std::uint32_t>(-unbiased - 14 + 13); // from 14 to 24
    std::uint32_t half = fraction >> shift;
    const std::uint32_t rest = fraction & ((1U << shift) - 1U);
    const std::uint32_t middle = 1U << (shift - 1U);
    if (rest > middle || (rest == middle && (half & 1U) != 0)) {
        ++half;
    }
    return static_cast<std::uint16_t>(sign | half);
}

/// The 32-bit float with the value of an IEEE half-precision float: every half is one exactly.
[[nodiscard]] constexpr float widenFromHalf(std::uint16_t half) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(half >> 15) << 31;
    const std::uint32_t exponent = (half >> 10) & 0x1FU;
    std::uint32_t fraction = half & 0x3FFU;
    if (exponent == 0x1FU) {
        return std::bit_cast<float>(sign | 0x7F80'0000U | (fraction << 13));
    }
    if (exponent != 0) {
        return std::bit_cast<float>(sign | ((exponent + 112U) << 23) | (fraction << 13));
    }
    if (fraction == 0) {
        return std::bit_cast<float>(sign);
    }
    std::uint32_t shifted = 113U;
    while ((fraction & 0x400U) == 0) {
        fraction <<= 1;
        --shifted;
    }
    return std::bit_cast<float>(sign | (shifted << 23) | ((fraction & 0x3FFU) << 13));
}

/// A 32-bit float brought to the nearest value a 16-bit float has.
[[nodiscard]] constexpr float keptInHalf(float value) noexcept { return widenFromHalf(narrowToHalf(value)); }

/// The reference backend, with every tensor kept in 16-bit floats: what it is given when it is
/// placed, and what each operation gives.
class HalfBackend final : public Backend {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "half-precision"; }
    [[nodiscard]] std::string vectorUse() const override { return reference_.vectorUse(); }
    [[nodiscard]] ElementType precision() const noexcept override { return ElementType::Float16; }
    [[nodiscard]] DomainId domain() const noexcept override { return hostDomain; }

    /// The tensor with each of its values rounded to a 16-bit float: weights and frames are held
    /// at the precision of the backend, as its results are.
    [[nodiscard]] Result<Tensor> place(Tensor tensor) const override { return kept(Result<Tensor>{std::move(tensor)}); }

    [[nodiscard]] Result<Tensor> linear(const Tensor& input, const Tensor& weight, const Tensor& bias) const override {
        return kept(reference_.linear(input, weight, bias));
    }
    [[nodiscard]] Result<Tensor> gelu(const Tensor& input) const override { return kept(reference_.gelu(input)); }
    [[nodiscard]] Result<Tensor> add(const Tensor& first, const Tensor& second) const override { return kept(reference_.add(first, second)); }
    [[nodiscard]] Result<Tensor> concatenateColumns(std::span<const Tensor* const> parts) const override { return kept(reference_.concatenateColumns(parts)); }
    [[nodiscard]] Result<Tensor> meanOfRows(const Tensor& input) const override { return kept(reference_.meanOfRows(input)); }
    [[nodiscard]] Result<Tensor> repeatRow(const Tensor& row, std::size_t rows) const override { return kept(reference_.repeatRow(row, rows)); }
    [[nodiscard]] Result<Tensor> clamp(const Tensor& input, float low, float high) const override { return kept(reference_.clamp(input, low, high)); }
    [[nodiscard]] Result<Tensor> normaliseRows(const Tensor& input, const Tensor& weight, const Tensor& bias, float epsilon) const override {
        return kept(reference_.normaliseRows(input, weight, bias, epsilon));
    }
    [[nodiscard]] Result<Tensor> turnPairs(const Tensor& input, const Tensor& cosines, const Tensor& sines) const override { return kept(reference_.turnPairs(input, cosines, sines)); }
    [[nodiscard]] Result<Tensor> attention(const Tensor& queries, const Tensor& keys, const Tensor& values, std::size_t heads) const override {
        return kept(reference_.attention(queries, keys, values, heads));
    }
    [[nodiscard]] Result<Tensor> biasedAttention(const Tensor& queries, const Tensor& keys, const Tensor& values, const Tensor& bias) const override {
        return kept(reference_.biasedAttention(queries, keys, values, bias));
    }

private:
    /// The same tensor, each value rounded to a 16-bit float.
    [[nodiscard]] static Result<Tensor> kept(Result<Tensor> tensor) {
        if (!tensor) {
            return tensor;
        }
        const auto values = tensor->floats();
        if (!values) {
            return std::unexpected(values.error());
        }
        for (float& value : *values) {
            value = keptInHalf(value);
        }
        return tensor;
    }

    ReferenceBackend reference_;
};

} // namespace worldbolt::compute
