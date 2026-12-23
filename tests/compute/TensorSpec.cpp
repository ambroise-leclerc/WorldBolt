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

const speclab::Register otherDomain{"A tensor cannot be created in a domain that has no allocator", "compute,unit", [] {
    return speclab::Test("CMP-TENSOR-004")
        .Then("asking for a card's domain gives Unsupported, not a tensor that pretends to be there", [] {
            const auto tensor = Tensor::create({4}, ElementType::Float32, DomainId{1});
            Assertions::require(!tensor.has_value(), "no allocator exists for domain 1");
            Assertions::assertTrue(tensor.error().code == ErrorCode::Unsupported, "Unsupported");
        })
        .Execute();
}};

} // namespace
