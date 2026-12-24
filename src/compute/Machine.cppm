// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.machine
// Role: the inventory of the machine the program runs on (ADR-012): the views of the system and of
//       the Vulkan drivers, gathered and grouped by the pure rule of worldbolt.compute.inventory.
//       It is what a probe prints and what a backend is chosen from.

export module worldbolt.compute.machine;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.host;
import worldbolt.compute.vulkan;

export namespace worldbolt::compute {

struct Machine {
    Inventory inventory{};
    /// The views the inventory was made from. Vulkan's come first: an accelerator takes the name of
    /// its first view, and a driver names a card better than the bus does.
    std::vector<AdapterView> views{};
    /// views[i], for i below this, is the adapter i of enumerateVulkanAdapters in this run.
    std::size_t vulkanAdapters{0};
    /// Why the Vulkan drivers were not asked. Empty when they were.
    std::string vulkanNote{};

    /// The Vulkan adapter that is a view of this accelerator, when a Vulkan driver shows it.
    [[nodiscard]] std::optional<std::size_t> vulkanAdapterOf(std::size_t accelerator) const {
        if (accelerator >= inventory.accelerators.size()) {
            return std::nullopt;
        }
        for (const std::size_t view : inventory.accelerators[accelerator].views) {
            if (view < vulkanAdapters) {
                return view;
            }
        }
        return std::nullopt;
    }

    /// The accelerator a Vulkan backend takes when none is named: the first one a Vulkan driver
    /// shows that is not computed by the processor, and failing that the first one it shows.
    [[nodiscard]] std::optional<std::size_t> firstVulkanAccelerator() const {
        std::optional<std::size_t> software;
        for (std::size_t i = 0; i < inventory.accelerators.size(); ++i) {
            if (!vulkanAdapterOf(i)) {
                continue;
            }
            if (inventory.accelerators[i].kind != AdapterKind::Software) {
                return i;
            }
            if (!software) {
                software = i;
            }
        }
        return software;
    }
};

/// The machine as its system and its Vulkan drivers show it now. A machine or a build without
/// Vulkan is not a failure: the note says why its drivers were not asked.
[[nodiscard]] Result<Machine> surveyMachine() {
    const auto memory = probeMemory();
    if (!memory) {
        return std::unexpected(memory.error());
    }
    Machine machine;
    if (const auto adapters = enumerateVulkanAdapters()) {
        for (const VulkanAdapterFacts& facts : *adapters) {
            machine.views.push_back(viewOf(facts));
        }
    } else {
        machine.vulkanNote = adapters.error().message;
    }
    machine.vulkanAdapters = machine.views.size();
    std::ranges::move(probeDisplayAdapters(), std::back_inserter(machine.views));
    machine.inventory = catalogue(probeProcessor(), *memory, machine.views);
    return machine;
}

} // namespace worldbolt::compute
