// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.tensor
// Role: the operand of the compute engine (ADR-006): a block of elements whose shape and element
//       type are known at run time, and which knows the memory domain that holds it (ADR-012).
//       There is no operation yet: an operation enters the engine with the model that needs it.

export module worldbolt.compute.tensor;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;

export namespace worldbolt::compute {

/// 32-bit floats come first. Other precisions are added when an experiment needs them.
enum class ElementType : std::uint8_t { Float32 };

[[nodiscard]] constexpr std::size_t elementSize(ElementType type) noexcept {
    switch (type) {
    case ElementType::Float32: return 4;
    }
    return 0;
}

[[nodiscard]] constexpr std::string_view toString(ElementType type) noexcept {
    switch (type) {
    case ElementType::Float32: return "float32";
    }
    return "unknown";
}

class Tensor {
public:
    /// The largest number of dimensions a tensor may have.
    static constexpr std::size_t maxRank = 8;

    /// A tensor of zeros. An empty shape is a scalar. Fails with InvalidArgument when a dimension is
    /// 0, when there are more than maxRank dimensions or when the size does not fit; and with
    /// Unsupported for a domain other than the host, for which no allocator exists yet.
    [[nodiscard]] static Result<Tensor> create(std::vector<std::size_t> shape, ElementType type = ElementType::Float32,
                                               DomainId domain = hostDomain) {
        if (shape.size() > maxRank) {
            return fail(ErrorCode::InvalidArgument,
                        std::format("a tensor has at most {} dimensions, not {}", maxRank, shape.size()));
        }
        std::size_t count = 1;
        for (const std::size_t extent : shape) {
            if (extent == 0) {
                return fail(ErrorCode::InvalidArgument, "a dimension of a tensor cannot be 0");
            }
            if (count > std::numeric_limits<std::size_t>::max() / elementSize(type) / extent) {
                return fail(ErrorCode::InvalidArgument, "the size of the tensor does not fit in memory addresses");
            }
            count *= extent;
        }
        if (domain != hostDomain) {
            return fail(ErrorCode::Unsupported,
                        std::format("no allocator exists yet for memory domain {}", domain.value));
        }
        return Tensor{std::move(shape), type, domain, count};
    }

    /// A tensor in host memory holding a copy of `values`, in row-major order. Fails as `create` does,
    /// and with ShapeMismatch when the number of values is not that of the shape.
    [[nodiscard]] static Result<Tensor> fromFloats(std::vector<std::size_t> shape, std::span<const float> values) {
        auto tensor = create(std::move(shape));
        if (!tensor) {
            return tensor;
        }
        if (values.size() != tensor->count_) {
            return fail(ErrorCode::ShapeMismatch,
                        std::format("{} values were given for a tensor of {} elements", values.size(), tensor->count_));
        }
        std::ranges::copy(values, tensor->floats_.begin());
        return tensor;
    }

    [[nodiscard]] std::span<const std::size_t> shape() const noexcept { return shape_; }
    [[nodiscard]] std::size_t rank() const noexcept { return shape_.size(); }
    [[nodiscard]] ElementType elementType() const noexcept { return type_; }
    [[nodiscard]] std::size_t elementCount() const noexcept { return count_; }
    [[nodiscard]] std::size_t byteSize() const noexcept { return count_ * elementSize(type_); }

    /// The memory domain that holds the elements. An executor can only compute on operands that are
    /// in its own domain; moving them takes a link.
    [[nodiscard]] DomainId domain() const noexcept { return domain_; }

    /// The elements in row-major order. Fails when the tensor does not hold 32-bit floats or is not
    /// in host memory.
    [[nodiscard]] Result<std::span<float>> floats() {
        if (auto readable = hostFloats(); !readable) {
            return std::unexpected(readable.error());
        }
        return std::span<float>{floats_};
    }
    [[nodiscard]] Result<std::span<const float>> floats() const {
        if (auto readable = hostFloats(); !readable) {
            return std::unexpected(readable.error());
        }
        return std::span<const float>{floats_};
    }

private:
    Tensor(std::vector<std::size_t> shape, ElementType type, DomainId domain, std::size_t count)
        : shape_{std::move(shape)}, type_{type}, domain_{domain}, count_{count}, floats_(count, 0.0F) {}

    [[nodiscard]] Result<void> hostFloats() const {
        if (domain_ != hostDomain) {
            return fail(ErrorCode::Unsupported, "the elements of this tensor are not in host memory");
        }
        if (type_ != ElementType::Float32) {
            return fail(ErrorCode::InvalidArgument,
                        std::format("this tensor holds {} elements, not float32", toString(type_)));
        }
        return {};
    }

    std::vector<std::size_t> shape_;
    ElementType type_;
    DomainId domain_;
    std::size_t count_;
    std::vector<float> floats_; ///< The storage, while float32 in host memory is the only case.
};

} // namespace worldbolt::compute
