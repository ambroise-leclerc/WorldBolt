// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.tensor
// Role: the operand of the compute engine (ADR-006): a block of elements whose shape and element
//       type are known at run time, and which knows the memory domain that holds it (ADR-012).
//       Its elements are either in host memory, where the program reads them, or held by the
//       executor that computes on them, which alone knows how to reach them.

export module worldbolt.compute.tensor;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;

export namespace worldbolt::compute {

/// 32-bit floats come first. Other precisions are added when an experiment needs them. `Float16`
/// is a precision a backend keeps its tensors to, and no tensor is stored in it: the values of
/// such a backend are held as the 32-bit floats they are exactly (`worldbolt.compute.half`).
enum class ElementType : std::uint8_t { Float32, Float16 };

[[nodiscard]] constexpr std::size_t elementSize(ElementType type) noexcept {
    switch (type) {
    case ElementType::Float32: return 4;
    case ElementType::Float16: return 2;
    }
    return 0;
}

[[nodiscard]] constexpr std::string_view toString(ElementType type) noexcept {
    switch (type) {
    case ElementType::Float32: return "float32";
    case ElementType::Float16: return "float16";
    }
    return "unknown";
}

/// Elements an executor keeps in memory of its own: a buffer on a card, for instance. Nothing but
/// the executor that made them can read them; it gives them back with `Backend::fetch`.
class HeldElements {
public:
    HeldElements() = default;
    HeldElements(const HeldElements&) = delete;
    HeldElements& operator=(const HeldElements&) = delete;
    virtual ~HeldElements() = default;

    /// What identifies the executor that holds them: two executors never give the same value.
    [[nodiscard]] virtual const void* holder() const noexcept = 0;
};

class Tensor {
public:
    /// The largest number of dimensions a tensor may have.
    static constexpr std::size_t maxRank = 8;

    /// A tensor of zeros. An empty shape is a scalar. Fails with InvalidArgument when a dimension is
    /// 0, when there are more than maxRank dimensions or when the size does not fit; and with
    /// Unsupported for a domain other than the host: the executor that computes in a domain makes
    /// the tensors that live there.
    [[nodiscard]] static Result<Tensor> create(std::vector<std::size_t> shape, ElementType type = ElementType::Float32,
                                               DomainId domain = hostDomain) {
        if (type != ElementType::Float32) {
            return fail(ErrorCode::Unsupported, std::format("no tensor is stored as {}: a backend that keeps to that precision holds 32-bit floats of those values",
                                                            toString(type)));
        }
        const auto count = elementCountOf(shape, type);
        if (!count) {
            return std::unexpected(count.error());
        }
        if (domain != hostDomain) {
            return fail(ErrorCode::Unsupported,
                        std::format("memory domain {} is reached through the executor that computes in it, not by creating a tensor there",
                                    domain.value));
        }
        return Tensor{std::move(shape), type, domain, *count, nullptr};
    }

    /// A tensor whose elements an executor holds, in the memory domain that executor computes in.
    /// It is never modified once an operation has produced it, so its copies share its elements.
    /// Fails as `create` does for the shape, and with InvalidArgument when no elements are given.
    [[nodiscard]] static Result<Tensor> held(std::vector<std::size_t> shape, ElementType type, DomainId domain,
                                             std::shared_ptr<const HeldElements> elements) {
        const auto count = elementCountOf(shape, type);
        if (!count) {
            return std::unexpected(count.error());
        }
        if (elements == nullptr) {
            return fail(ErrorCode::InvalidArgument, "a held tensor needs the elements an executor holds");
        }
        return Tensor{std::move(shape), type, domain, *count, std::move(elements)};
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

    /// The elements an executor holds, or nothing when they are in host memory for the program to
    /// read. An executor that draws from host memory, an integrated adapter for instance, holds its
    /// tensors too: being in the host domain does not make them readable.
    [[nodiscard]] const std::shared_ptr<const HeldElements>& heldElements() const noexcept { return held_; }

    /// The elements in row-major order. Fails when the tensor does not hold 32-bit floats or when
    /// an executor holds its elements.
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
    Tensor(std::vector<std::size_t> shape, ElementType type, DomainId domain, std::size_t count,
           std::shared_ptr<const HeldElements> held)
        : shape_{std::move(shape)}, type_{type}, domain_{domain}, count_{count}, floats_(held ? 0 : count, 0.0F),
          held_{std::move(held)} {}

    /// The number of elements of a shape, when a tensor may have it.
    [[nodiscard]] static Result<std::size_t> elementCountOf(std::span<const std::size_t> shape, ElementType type) {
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
        return count;
    }

    [[nodiscard]] Result<void> hostFloats() const {
        if (held_ != nullptr) {
            return fail(ErrorCode::Unsupported, "an executor holds the elements of this tensor: fetch them through its backend first");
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
    std::vector<float> floats_; ///< The elements in host memory. Empty when an executor holds them.
    std::shared_ptr<const HeldElements> held_;
};

} // namespace worldbolt::compute
