// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.vulkan.backend
// Role: the Vulkan backend of a build that cannot have one: it cannot be created, and says why.

module worldbolt.compute.vulkan.backend;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;

namespace worldbolt::compute {

namespace {

[[nodiscard]] Error absent() {
    return Error{ErrorCode::Unsupported, WORLDBOLT_VULKAN_BACKEND_ABSENT};
}

} // namespace

class VulkanBackend::Device {};

Result<std::shared_ptr<const VulkanBackend>> VulkanBackend::create(std::size_t, DomainId, std::shared_ptr<EventStream>, ElementType, Pace) {
    return std::unexpected(absent());
}

VulkanBackend::VulkanBackend(std::shared_ptr<Device> device) : device_{std::move(device)} {}
VulkanBackend::~VulkanBackend() = default;

DomainId VulkanBackend::domain() const noexcept { return hostDomain; }
ElementType VulkanBackend::precision() const noexcept { return ElementType::Float32; }
bool VulkanBackend::timesParts() const noexcept { return false; }
void VulkanBackend::startPart(std::string_view) const {}
void VulkanBackend::endPart() const {}
void VulkanBackend::dropPart() const {}
std::string VulkanBackend::device() const { return {}; }
bool VulkanBackend::yields() const noexcept { return false; }
void VulkanBackend::forgetNextBatch() const {}
Result<Tensor> VulkanBackend::place(Tensor) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::fetch(Tensor) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::fetchTimed(Tensor, FetchTook&) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::linear(const Tensor&, const Tensor&, const Tensor&) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::gelu(const Tensor&) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::add(const Tensor&, const Tensor&) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::concatenateColumns(std::span<const Tensor* const>) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::meanOfRows(const Tensor&) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::repeatRow(const Tensor&, std::size_t) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::clamp(const Tensor&, float, float) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::normaliseRows(const Tensor&, const Tensor&, const Tensor&, float) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::turnPairs(const Tensor&, const Tensor&, const Tensor&) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::attention(const Tensor&, const Tensor&, const Tensor&, std::size_t) const { return std::unexpected(absent()); }
Result<Tensor> VulkanBackend::biasedAttention(const Tensor&, const Tensor&, const Tensor&, const Tensor&) const { return std::unexpected(absent()); }
VulkanBackend::Activity VulkanBackend::activity() const { return {}; }
Result<std::vector<VulkanBackend::ImageFormat>> VulkanBackend::exportFormats() const { return std::unexpected(absent()); }
Result<VulkanBackend::ExportedImage> VulkanBackend::exportImage(const Tensor&, std::uint32_t, std::uint32_t, ImageFormat) const {
    return std::unexpected(absent());
}
Result<VulkanBackend::ExportedImage> VulkanBackend::exportScene(std::span<const Tile>, std::uint32_t, std::uint32_t, ImageFormat,
                                                                std::uint32_t) const {
    return std::unexpected(absent());
}
Result<std::vector<std::uint8_t>> VulkanBackend::drawSceneToHost(std::span<const Tile>, std::uint32_t, std::uint32_t, std::uint32_t) const {
    return std::unexpected(absent());
}
Result<VulkanBackend::ExportedImage> VulkanBackend::exportDrawing(const Drawing&, std::uint32_t, std::uint32_t, ImageFormat) const {
    return std::unexpected(absent());
}
Result<std::vector<std::uint8_t>> VulkanBackend::drawDrawingToHost(const Drawing&, std::uint32_t, std::uint32_t) const {
    return std::unexpected(absent());
}
void VulkanBackend::releaseImage(std::uint64_t) const {}
Result<std::vector<std::uint8_t>> VulkanBackend::drawToHost(const Tensor&, std::uint32_t, std::uint32_t) const {
    return std::unexpected(absent());
}
std::uint64_t VulkanBackend::largestTensorBytes() const noexcept { return 0; }

} // namespace worldbolt::compute
