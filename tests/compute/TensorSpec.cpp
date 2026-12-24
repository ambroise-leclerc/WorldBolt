// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for worldbolt.compute.tensor.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;

namespace {

using namespace worldbolt;
using namespace worldbolt::compute;
using speclab::core::Assertions;

const speclab::Register createsZeros{"A new tensor holds zeros and knows its shape, its element type and its domain", "compute,unit", [] {
    return speclab::Test("CMP-TENSOR-001")
        .Then("a 2 x 3 x 4 tensor has 24 float32 elements in 96 bytes of host memory, all 0, and can be written", [] {
            auto tensor = Tensor::create({2, 3, 4});
            Assertions::require(tensor.has_value(), "a 2 x 3 x 4 tensor must be creatable");
            Assertions::assertEqual(3, tensor->rank());
            Assertions::assertTrue(std::ranges::equal(tensor->shape(), std::array<std::size_t, 3>{2, 3, 4}), "shape");
            Assertions::assertEqual(24, tensor->elementCount());
            Assertions::assertEqual(96, tensor->byteSize());
            Assertions::assertTrue(tensor->elementType() == ElementType::Float32, "float32 by default");
            Assertions::assertTrue(tensor->domain() == hostDomain, "host memory by default");
            const auto elements = tensor->floats();
            Assertions::require(elements.has_value() && elements->size() == 24, "the elements are reachable");
            Assertions::assertTrue(std::ranges::all_of(*elements, [](float e) { return e == 0.0F; }), "zeros");
            (*elements)[23] = 1.5F;
            const Tensor& view = *tensor;
            Assertions::assertEqual(1.5F, (*view.floats())[23]);
        })
        .Execute();
}};

const speclab::Register scalar{"A tensor without dimension is a scalar", "compute,unit", [] {
    return speclab::Test("CMP-TENSOR-002")
        .Then("an empty shape gives rank 0 and one element", [] {
            const auto tensor = Tensor::create({});
            Assertions::require(tensor.has_value(), "a scalar must be creatable");
            Assertions::assertEqual(0, tensor->rank());
            Assertions::assertEqual(1, tensor->elementCount());
        })
        .Execute();
}};

const speclab::Register refusesBadShapes{"A shape that cannot be honoured is refused", "compute,unit", [] {
    return speclab::Test("CMP-TENSOR-003")
        .Then("a dimension of 0, more than 8 dimensions and a size beyond memory addresses give InvalidArgument", [] {
            const std::size_t huge = std::numeric_limits<std::size_t>::max() / 2;
            for (const std::vector<std::size_t>& shape : {std::vector<std::size_t>{4, 0, 2}, std::vector<std::size_t>(9, 1),
                                                          std::vector<std::size_t>{huge, 4}, std::vector<std::size_t>{huge}}) {
                const auto tensor = Tensor::create(shape);
                Assertions::require(!tensor.has_value(), "a shape of {} dimensions must be refused", shape.size());
                Assertions::assertTrue(tensor.error().code == ErrorCode::InvalidArgument, "InvalidArgument");
            }
            Assertions::assertTrue(Tensor::create(std::vector<std::size_t>(8, 1)).has_value(), "8 dimensions are accepted");
        })
        .Execute();
}};

/// Elements held by nothing that computes: enough to make a held tensor.
class HeldForTheTest final : public HeldElements {
public:
    [[nodiscard]] const void* holder() const noexcept override { return this; }
};

const speclab::Register otherDomain{"The tensors of another domain are made by the executor that computes there", "compute,unit", [] {
    return speclab::Test("CMP-TENSOR-004")
        .Then("creating a tensor in a card's domain gives Unsupported, not a tensor that pretends to be there", [] {
            const auto tensor = Tensor::create({4}, ElementType::Float32, DomainId{1});
            Assertions::require(!tensor.has_value(), "nothing creates a tensor in domain 1 but its executor");
            Assertions::assertTrue(tensor.error().code == ErrorCode::Unsupported, "Unsupported");
        })
        .Execute();
}};

const speclab::Register heldTensor{"A tensor an executor holds knows its shape and its domain, and cannot be read directly", "compute,unit", [] {
    return speclab::Test("CMP-TENSOR-005")
        .Then("its elements are refused with a reason, its copies share them, and a shape that cannot be honoured is refused", [] {
            const auto elements = std::make_shared<HeldForTheTest>();
            const auto tensor = Tensor::held({3, 5}, ElementType::Float32, DomainId{2}, elements);
            Assertions::require(tensor.has_value(), "a held tensor must be creatable");
            Assertions::assertTrue(std::ranges::equal(tensor->shape(), std::array<std::size_t, 2>{3, 5}), "three rows of five");
            Assertions::assertEqual(15, tensor->elementCount());
            Assertions::assertEqual(60, tensor->byteSize());
            Assertions::assertTrue(tensor->domain() == DomainId{2}, "in the domain it was given");
            Assertions::assertTrue(tensor->heldElements() == elements, "it names the elements that are held");
            const auto values = tensor->floats();
            Assertions::require(!values.has_value() && values.error().code == ErrorCode::Unsupported && !values.error().message.empty(),
                                "its elements cannot be read directly");
            const Tensor copy = *tensor;
            Assertions::assertTrue(copy.heldElements() == elements, "a copy shares the held elements");

            // An executor that draws from host memory holds its tensors too.
            const auto shared = Tensor::held({2}, ElementType::Float32, hostDomain, elements);
            Assertions::require(shared.has_value() && !shared->floats().has_value(), "the host domain does not make it readable");
            const auto readable = Tensor::create({2});
            Assertions::assertTrue(readable->heldElements() == nullptr, "a tensor in host memory is held by no executor");

            const auto none = Tensor::held({2}, ElementType::Float32, hostDomain, nullptr);
            Assertions::require(!none.has_value() && none.error().code == ErrorCode::InvalidArgument, "elements are required");
            const auto empty = Tensor::held({2, 0}, ElementType::Float32, hostDomain, elements);
            Assertions::require(!empty.has_value() && empty.error().code == ErrorCode::InvalidArgument, "a dimension of 0 is refused");
        })
        .Execute();
}};

} // namespace
