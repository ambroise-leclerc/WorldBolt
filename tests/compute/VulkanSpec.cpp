// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for worldbolt.compute.vulkan. The rule that turns a driver's facts into a view
//       is tested on recorded values. What the machine's own drivers answer is tested for
//       coherence only: a machine without Vulkan must give a reason, not a failure.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.vulkan;

namespace {

using namespace worldbolt;
using namespace worldbolt::compute;
using speclab::core::Assertions;

constexpr std::uint64_t gibibyte = 1ULL << 30;

const speclab::Register discreteCard{"The memory of a card is what its driver marks as the card's own", "compute,unit", [] {
    return speclab::Test("CMP-VK-001")
        .Then("host memory the driver also shows is not counted, and the budget becomes the available memory", [] {
            VulkanAdapterFacts facts;
            facts.name = "Recorded card";
            facts.driver = "radv";
            facts.driverInfo = "Mesa 26.2.4";
            facts.vendorId = 0x1002;
            facts.deviceId = 0x7551;
            facts.deviceType = 2;
            facts.address = PciAddress{.bus = 0x0b};
            facts.uuid[5] = 0x0b;
            facts.heaps = {{.bytes = 46 * gibibyte, .deviceLocal = false, .budgetBytes = 40 * gibibyte},
                           {.bytes = 32 * gibibyte, .deviceLocal = true, .budgetBytes = 28 * gibibyte}};
            const AdapterView view = viewOf(facts);
            Assertions::assertTrue(view.source == ViewSource::Vulkan && view.kind == AdapterKind::Discrete, "a discrete Vulkan view");
            Assertions::assertEqual("radv", view.driver);
            Assertions::assertEqual("Mesa 26.2.4", view.driverInfo);
            Assertions::assertTrue(view.memoryBytes == 32 * gibibyte, "32 GiB, not 78");
            Assertions::assertTrue(view.availableBytes == 28 * gibibyte, "the budget of the card's own heap");
            Assertions::assertTrue(view.address == facts.address && view.uuid == facts.uuid, "address and identifier are kept");
            Assertions::assertTrue(view.vendorId == 0x1002 && view.deviceId == 0x7551, "vendor and device are kept");

            facts.driver.clear();
            Assertions::assertEqual("vulkan", viewOf(facts).driver);
        })
        .Execute();
}};

const speclab::Register otherKinds{"What a driver does not state stays unknown in its view", "compute,unit", [] {
    return speclab::Test("CMP-VK-002")
        .Then("a software adapter has no memory of its own, a missing budget gives no available memory, an unknown type no kind", [] {
            VulkanAdapterFacts software;
            software.deviceType = 4;
            software.heaps = {{.bytes = 64 * gibibyte, .deviceLocal = true, .budgetBytes = 60 * gibibyte}};
            const AdapterView computed = viewOf(software);
            Assertions::assertTrue(computed.kind == AdapterKind::Software, "computed by the processor");
            Assertions::assertTrue(!computed.memoryBytes && !computed.availableBytes, "it computes in host memory");

            VulkanAdapterFacts integrated;
            integrated.deviceType = 1;
            integrated.heaps = {{.bytes = 8 * gibibyte, .deviceLocal = true, .budgetBytes = 6 * gibibyte},
                                {.bytes = 4 * gibibyte, .deviceLocal = true, .budgetBytes = std::nullopt}};
            const AdapterView shared = viewOf(integrated);
            Assertions::assertTrue(shared.kind == AdapterKind::Integrated, "integrated");
            Assertions::assertTrue(shared.memoryBytes == 12 * gibibyte, "both heaps it calls its own");
            Assertions::assertTrue(!shared.availableBytes, "one heap without a budget: the available memory is unknown");

            VulkanAdapterFacts unusual;
            unusual.deviceType = 3;
            unusual.heaps = {{.bytes = 2 * gibibyte, .deviceLocal = false, .budgetBytes = std::nullopt}};
            const AdapterView unknown = viewOf(unusual);
            Assertions::assertTrue(unknown.kind == AdapterKind::Unknown, "a virtual adapter is of unknown kind");
            Assertions::assertTrue(!unknown.memoryBytes, "no heap of its own, no memory announced");
        })
        .Execute();
}};

const speclab::Register thisMachine{"The drivers of this machine answer, or the reason why not is given", "compute,integration", [] {
    return speclab::Test("CMP-VK-003")
        .Then("each adapter has a name and memory heaps, and transfers with one are measured in both directions and verified", [] {
            const auto adapters = enumerateVulkanAdapters();
            if (!adapters) {
                Assertions::require(adapters.error().code == ErrorCode::Unsupported && !adapters.error().message.empty(),
                                    "without Vulkan the answer is a reason: {}", adapters.error().message);
                const auto links = measureCardLinks(0, {});
                Assertions::assertTrue(!links.has_value() && links.error().code == ErrorCode::Unsupported,
                                       "and no transfer can be measured");
                return;
            }
            for (const VulkanAdapterFacts& facts : *adapters) {
                Assertions::require(!facts.name.empty() && !facts.heaps.empty(), "an adapter has a name and memory");
            }
            const auto beyond = measureCardLinks(adapters->size(), {});
            Assertions::require(!beyond.has_value() && beyond.error().code == ErrorCode::InvalidArgument,
                                "there is no adapter after the last one");
            const auto noPass = measureCardLinks(0, {.sizes = {4096}, .passes = 0});
            Assertions::assertTrue(!noPass.has_value() && noPass.error().code == ErrorCode::InvalidArgument, "no pass is not a measure");
            if (adapters->empty()) {
                return; // a loader with no driver: nothing to transfer with
            }
            const CardLinkOptions options{.sizes = {4096, 65536, 1ULL << 20}, .passes = 2, .largestTransfer = 65536};
            const auto links = measureCardLinks(0, options);
            if (!links) {
                Assertions::require(links.error().code == ErrorCode::Unsupported, "only a refusal is expected: {}",
                                    links.error().message);
                return;
            }
            for (const Link* link : {&links->toCard, &links->fromCard}) {
                Assertions::assertTrue(link->verified, "what came back is what was sent");
                Assertions::require(link->measures.size() == 2, "4 KiB and 64 KiB are measured, 1 MiB is beyond the probe's limit");
                Assertions::assertEqual(4096, link->measures[0].transferBytes);
                Assertions::assertEqual(65536, link->measures[1].transferBytes);
                Assertions::assertEqual(2, link->measures[0].passes);
            }
            Assertions::assertEqual("host", links->toCard.from);
            Assertions::assertEqual("host", links->fromCard.to);
        })
        .Execute();
}};

} // namespace
