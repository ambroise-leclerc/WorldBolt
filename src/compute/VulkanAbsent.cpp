// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.vulkan
// Role: the Vulkan functions of a build made without Vulkan support: each says why, in the words
//       the build gives (the headers were not found, or the support was switched off).

module worldbolt.compute.vulkan;

import std;
import worldbolt.core;
import worldbolt.compute.links;

namespace worldbolt::compute {

Result<std::vector<VulkanAdapterFacts>> enumerateVulkanAdapters() {
    return fail(ErrorCode::Unsupported, WORLDBOLT_VULKAN_ABSENT);
}

Result<CardLinks> measureCardLinks(std::size_t, const CardLinkOptions&) {
    return fail(ErrorCode::Unsupported, WORLDBOLT_VULKAN_ABSENT);
}

} // namespace worldbolt::compute
