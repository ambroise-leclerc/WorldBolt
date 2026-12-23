// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.vulkan
// Role: the views of adapters that Vulkan drivers give (ADR-012). The facts a driver states are
//       kept as plain values, and a pure function turns them into a view of the inventory, so
//       that the rule is tested without a driver. The functions that call Vulkan are defined in
//       VulkanLoader.cpp when the build has the Vulkan headers, in VulkanAbsent.cpp otherwise.
//       The Vulkan loader is opened at run time: the program is not linked to it.

export module worldbolt.compute.vulkan;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.links;

export namespace worldbolt::compute {

/// One memory heap of an adapter, as its driver announces it.
struct VulkanHeap {
    std::uint64_t bytes{0};
    bool deviceLocal{false};                   ///< The heap is the adapter's own memory.
    std::optional<std::uint64_t> budgetBytes{}; ///< What the driver says this program may take. Absent: not given.
};

/// What a Vulkan driver states about one adapter. The numbers are Vulkan's own.
struct VulkanAdapterFacts {
    std::string name{};
    std::string driver{};     ///< The driver's name. Empty when the driver does not give it.
    std::string driverInfo{}; ///< The driver's version text.
    std::uint32_t apiVersion{0};
    std::uint32_t vendorId{0};
    std::uint32_t deviceId{0};
    std::uint32_t deviceType{0}; ///< VkPhysicalDeviceType: 1 integrated, 2 discrete, 3 virtual, 4 processor.
    std::optional<PciAddress> address{};
    std::array<std::uint8_t, 16> uuid{};
    std::vector<VulkanHeap> heaps{};
};

/// The view of the inventory for these facts.
///
/// The memory of an adapter is the sum of the heaps its driver marks as its own. A software
/// adapter announces none: it computes in host memory. The available memory is given only when
/// the driver gives a budget for every such heap; otherwise it is unknown.
[[nodiscard]] AdapterView viewOf(const VulkanAdapterFacts& facts) {
    AdapterView view;
    view.source = ViewSource::Vulkan;
    view.driver = facts.driver.empty() ? std::string{"vulkan"} : facts.driver;
    view.driverInfo = facts.driverInfo;
    view.name = facts.name;
    view.vendorId = facts.vendorId;
    view.deviceId = facts.deviceId;
    switch (facts.deviceType) {
    case 1: view.kind = AdapterKind::Integrated; break;
    case 2: view.kind = AdapterKind::Discrete; break;
    case 4: view.kind = AdapterKind::Software; break;
    default: view.kind = AdapterKind::Unknown; break;
    }
    view.address = facts.address;
    view.uuid = facts.uuid;
    if (view.kind != AdapterKind::Software) {
        std::uint64_t total = 0;
        std::uint64_t budget = 0;
        bool anyLocal = false;
        bool everyBudget = true;
        for (const VulkanHeap& heap : facts.heaps) {
            if (!heap.deviceLocal) {
                continue;
            }
            anyLocal = true;
            total += heap.bytes;
            everyBudget = everyBudget && heap.budgetBytes.has_value();
            budget += heap.budgetBytes.value_or(0);
        }
        if (anyLocal) {
            view.memoryBytes = total;
            if (everyBudget) {
                view.availableBytes = budget;
            }
        }
    }
    return view;
}

/// The adapters every Vulkan driver of this machine shows, in the order the loader gives them.
/// Fails with Unsupported, and the reason, when this build has no Vulkan support, when no Vulkan
/// loader can be opened or when the loader is older than Vulkan 1.1. An empty list is not a
/// failure: a loader with no driver shows no adapter.
[[nodiscard]] Result<std::vector<VulkanAdapterFacts>> enumerateVulkanAdapters();

struct CardLinkOptions {
    std::vector<std::uint64_t> sizes{4ULL << 10, 256ULL << 10, 16ULL << 20, 64ULL << 20};
    std::uint32_t passes{9};
    /// The largest transfer the probe may make. It allocates that much in host memory and as much on
    /// the card. A larger size is not measured.
    std::uint64_t largestTransfer{64ULL << 20};
};

/// The two links between host memory and one adapter, as measured now.
struct CardLinks {
    Link toCard;   ///< From host memory to the adapter's memory.
    Link fromCard; ///< From the adapter's memory to host memory.
};

/// Measures transfers between host memory and the adapter at `adapterIndex` in the order of
/// enumerateVulkanAdapters, which holds for this run of the program only.
///
/// A transfer to the card is timed from the first byte copied out of host memory to the moment
/// the driver reports the copy on the card finished; a transfer from the card likewise, in the
/// other direction. Both links are verified together: what comes back is compared with what was
/// sent. Fails with Unsupported, and the reason, where enumerateVulkanAdapters does, and when the
/// adapter cannot be opened or has no memory this probe can use.
[[nodiscard]] Result<CardLinks> measureCardLinks(std::size_t adapterIndex, const CardLinkOptions& options);

} // namespace worldbolt::compute
