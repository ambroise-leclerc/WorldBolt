// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.vulkan
// Role: the Vulkan functions of a build made without the Vulkan headers: each says so.

module worldbolt.compute.vulkan;

import std;
import worldbolt.core;
import worldbolt.compute.links;

namespace worldbolt::compute {

Result<std::vector<VulkanAdapterFacts>> enumerateVulkanAdapters() {
    return fail(ErrorCode::Unsupported, "this build was made without the Vulkan headers");
}

Result<CardLinks> measureCardLinks(std::size_t, const CardLinkOptions&) {
    return fail(ErrorCode::Unsupported, "this build was made without the Vulkan headers");
}

} // namespace worldbolt::compute
