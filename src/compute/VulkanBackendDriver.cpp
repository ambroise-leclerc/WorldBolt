// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.vulkan.backend
// Role: the Vulkan backend where it calls Vulkan. An adapter is opened once; a tensor is one
//       buffer; an operation records one kernel in the batch of commands that is being prepared,
//       and the batch is handed to the adapter when a result is fetched. Vulkan's types do not
//       leave this file. The kernels are the shaders under shaders/, compiled when the project is
//       built.

module;

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>

#include <cstring>
#include <dlfcn.h>

module worldbolt.compute.vulkan.backend;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;

#include "VulkanSession.hpp"

namespace worldbolt::compute {

namespace {

// The functions of a device this backend calls. All of them are in Vulkan 1.0.
#define WORLDBOLT_DEVICE_FUNCTIONS(X)                                                                                  \
    X(DestroyDevice) X(GetDeviceQueue) X(DeviceWaitIdle)                                                               \
    X(CreateCommandPool) X(DestroyCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer)     \
    X(CreateFence) X(DestroyFence) X(ResetFences) X(WaitForFences) X(QueueSubmit)                                      \
    X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) X(FreeMemory)                    \
    X(BindBufferMemory) X(MapMemory) X(InvalidateMappedMemoryRanges)                                                   \
    X(CreateShaderModule) X(DestroyShaderModule) X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout)            \
    X(CreatePipelineLayout) X(DestroyPipelineLayout) X(CreateComputePipelines) X(DestroyPipeline)                      \
    X(CreateDescriptorPool) X(DestroyDescriptorPool) X(ResetDescriptorPool) X(AllocateDescriptorSets)                  \
    X(UpdateDescriptorSets)                                                                                            \
    X(CmdCopyBuffer) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch)                    \
    X(CmdPipelineBarrier)

struct Api {
#define X(name) PFN_vk##name name{nullptr};
    WORLDBOLT_DEVICE_FUNCTIONS(X)
#undef X
};

enum Kernel : std::size_t { LinearKernel, GeluKernel, AddKernel, CopyColumnsKernel, MeanOfRowsKernel, RepeatRowKernel, ClampKernel, kernelCount };

// The kernels, as the 32-bit words the build compiled from shaders/*.comp.
const std::uint32_t linearWords[] = {
#include "linear.spv.inc"
};
const std::uint32_t geluWords[] = {
#include "gelu.spv.inc"
};
const std::uint32_t addWords[] = {
#include "add.spv.inc"
};
const std::uint32_t copyColumnsWords[] = {
#include "copy_columns.spv.inc"
};
const std::uint32_t meanOfRowsWords[] = {
#include "mean_of_rows.spv.inc"
};
const std::uint32_t repeatRowWords[] = {
#include "repeat_row.spv.inc"
};
const std::uint32_t clampWords[] = {
#include "clamp.spv.inc"
};

[[nodiscard]] std::span<const std::uint32_t> wordsOf(std::size_t kernel) {
    switch (kernel) {
    case LinearKernel: return linearWords;
    case GeluKernel: return geluWords;
    case AddKernel: return addWords;
    case CopyColumnsKernel: return copyColumnsWords;
    case MeanOfRowsKernel: return meanOfRowsWords;
    case RepeatRowKernel: return repeatRowWords;
    default: return clampWords;
    }
}

/// The parameters every kernel declares, in the layout the shaders give them.
struct Parameters {
    std::uint32_t count{0};
    std::uint32_t stride{0};
    std::uint32_t a{0};
    std::uint32_t b{0};
    std::uint32_t c{0};
    float low{0.0F};
    float high{0.0F};
};

constexpr std::uint32_t bindingsPerKernel = 4;       ///< The most buffers a kernel is given.
constexpr std::uint32_t kernelsPerBatch = 256;       ///< A batch with this many kernels is handed over before the next.
constexpr std::uint32_t invocationsPerGroup = 64;    ///< local_size_x of every kernel.
constexpr std::uint32_t widestRowOfGroups = 16384;
constexpr std::uint64_t stagedBeforeHandover = 64ULL << 20; ///< Host memory a batch may keep for what it places.
constexpr std::uint64_t patience = 30'000'000'000ULL;       ///< Nanoseconds a batch is waited for.

enum class Memory : std::uint8_t { OnAdapter, Staging, Readback };

class Buffer;

} // namespace

class VulkanBackend::Device : public std::enable_shared_from_this<VulkanBackend::Device> {
public:
    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() {
        if (device == VK_NULL_HANDLE) {
            return;
        }
        if (api.DeviceWaitIdle != nullptr) {
            api.DeviceWaitIdle(device);
        }
        for (const VkPipeline pipeline : pipelines) {
            if (pipeline != VK_NULL_HANDLE && api.DestroyPipeline != nullptr) {
                api.DestroyPipeline(device, pipeline, nullptr);
            }
        }
        if (api.DestroyDescriptorPool != nullptr) {
            api.DestroyDescriptorPool(device, descriptors, nullptr);
        }
        if (api.DestroyPipelineLayout != nullptr) {
            api.DestroyPipelineLayout(device, layout, nullptr);
        }
        if (api.DestroyDescriptorSetLayout != nullptr) {
            api.DestroyDescriptorSetLayout(device, setLayout, nullptr);
        }
        if (api.DestroyFence != nullptr) {
            api.DestroyFence(device, fence, nullptr);
        }
        if (api.DestroyCommandPool != nullptr) {
            api.DestroyCommandPool(device, pool, nullptr);
        }
        if (api.DestroyDevice != nullptr) {
            api.DestroyDevice(device, nullptr);
        }
    }

    [[nodiscard]] Result<std::shared_ptr<Buffer>> allocate(std::uint64_t bytes, Memory kind);
    [[nodiscard]] Result<std::shared_ptr<const Buffer>> own(const Tensor& tensor, std::string_view what) const;
    [[nodiscard]] Result<std::uint64_t> bytesOf(std::span<const std::size_t> shape) const;
    [[nodiscard]] Result<void> begin();
    [[nodiscard]] Result<void> handOver();
    [[nodiscard]] Result<void> run(Kernel kernel, std::initializer_list<const Buffer*> bound, Parameters parameters);
    void separate();
    [[nodiscard]] Result<Tensor> produce(Kernel kernel, std::initializer_list<std::shared_ptr<const Buffer>> operands,
                                         std::vector<std::size_t> shape, Parameters parameters);

    std::unique_ptr<Session> session; ///< The loader and the instance: closed after the device.
    Api api;
    VkDevice device{VK_NULL_HANDLE};
    VkQueue queue{VK_NULL_HANDLE};
    VkCommandPool pool{VK_NULL_HANDLE};
    VkCommandBuffer commands{VK_NULL_HANDLE};
    VkFence fence{VK_NULL_HANDLE};
    VkDescriptorSetLayout setLayout{VK_NULL_HANDLE};
    VkPipelineLayout layout{VK_NULL_HANDLE};
    VkDescriptorPool descriptors{VK_NULL_HANDLE};
    std::array<VkPipeline, kernelCount> pipelines{};
    VkPhysicalDeviceMemoryProperties memory{};
    std::string description;
    DomainId domain{};
    std::uint64_t largestBuffer{0};
    std::uint32_t widestRow{0};
    std::uint32_t mostRows{0};

    // What follows is the batch being prepared, and is touched under the mutex only.
    std::mutex mutex;
    bool recording{false};
    std::uint32_t kernelsRecorded{0};
    std::uint64_t stagedBytes{0};
    std::vector<std::shared_ptr<const HeldElements>> inBatch; ///< The buffers the batch refers to, kept until it is done.
    Activity activity;
};

namespace {

/// One buffer of the adapter and the memory behind it.
class Buffer final : public HeldElements {
public:
    explicit Buffer(std::shared_ptr<VulkanBackend::Device> device) : owner{std::move(device)} {}
    ~Buffer() override {
        if (buffer != VK_NULL_HANDLE) {
            owner->api.DestroyBuffer(owner->device, buffer, nullptr);
        }
        if (backing != VK_NULL_HANDLE) {
            owner->api.FreeMemory(owner->device, backing, nullptr); // unmaps
        }
    }

    [[nodiscard]] const void* holder() const noexcept override { return owner.get(); }

    std::shared_ptr<VulkanBackend::Device> owner; ///< A buffer keeps its adapter open.
    VkBuffer buffer{VK_NULL_HANDLE};
    VkDeviceMemory backing{VK_NULL_HANDLE};
    std::uint64_t bytes{0};
    void* mapped{nullptr};
    bool coherent{true}; ///< False: what the adapter wrote must be asked for before it is read.
};

} // namespace

Result<std::shared_ptr<Buffer>> VulkanBackend::Device::allocate(std::uint64_t bytes, Memory kind) {
    auto result = std::make_shared<Buffer>(shared_from_this());
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = bytes;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (api.CreateBuffer(device, &bufferInfo, nullptr, &result->buffer) != VK_SUCCESS) {
        return fail(ErrorCode::Io, std::format("the adapter refused a buffer of {} bytes", bytes));
    }
    VkMemoryRequirements needed{};
    api.GetBufferMemoryRequirements(device, result->buffer, &needed);
    static constexpr VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    static constexpr VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    static constexpr VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    // What is read back comes through memory the processor caches when the adapter has some
    // (hazard H-12): the preferences are tried in order.
    static constexpr std::array<VkMemoryPropertyFlags, 2> onAdapter{VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
    static constexpr std::array<VkMemoryPropertyFlags, 1> staging{visible | coherent};
    static constexpr std::array<VkMemoryPropertyFlags, 3> readback{visible | cached | coherent, visible | cached, visible | coherent};
    const std::span<const VkMemoryPropertyFlags> preferences =
        kind == Memory::Staging ? std::span<const VkMemoryPropertyFlags>{staging}
        : kind == Memory::Readback ? std::span<const VkMemoryPropertyFlags>{readback}
                                   : std::span<const VkMemoryPropertyFlags>{onAdapter};
    std::optional<std::uint32_t> type;
    for (const VkMemoryPropertyFlags wanted : preferences) {
        if (!type) {
            type = memoryType(memory, needed.memoryTypeBits, wanted);
        }
    }
    if (!type) {
        return fail(ErrorCode::Unsupported, "the adapter has no memory of the kind this backend needs");
    }
    VkMemoryAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocation.allocationSize = needed.size;
    allocation.memoryTypeIndex = *type;
    if (api.AllocateMemory(device, &allocation, nullptr, &result->backing) != VK_SUCCESS ||
        api.BindBufferMemory(device, result->buffer, result->backing, 0) != VK_SUCCESS) {
        return fail(ErrorCode::Io, std::format("the adapter refused {} bytes of memory", needed.size));
    }
    result->bytes = bytes;
    result->coherent = (memory.memoryTypes[*type].propertyFlags & coherent) != 0;
    if (kind != Memory::OnAdapter &&
        api.MapMemory(device, result->backing, 0, VK_WHOLE_SIZE, 0, &result->mapped) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "memory shared with the adapter could not be mapped");
    }
    return result;
}

/// The buffer of a tensor this adapter holds.
Result<std::shared_ptr<const Buffer>> VulkanBackend::Device::own(const Tensor& tensor, std::string_view what) const {
    const auto& held = tensor.heldElements();
    if (held == nullptr) {
        return fail(ErrorCode::InvalidArgument,
                    std::format("{} is in host memory: it must be placed on the adapter before the adapter computes on it", what));
    }
    if (held->holder() != this) {
        return fail(ErrorCode::InvalidArgument, std::format("another executor holds {}", what));
    }
    if (tensor.elementType() != ElementType::Float32) {
        return fail(ErrorCode::InvalidArgument, std::format("{} does not hold float32 elements", what));
    }
    return std::static_pointer_cast<const Buffer>(held);
}

/// The bytes of a tensor of 32-bit floats of this shape, when one buffer of the adapter can hold it.
Result<std::uint64_t> VulkanBackend::Device::bytesOf(std::span<const std::size_t> shape) const {
    std::uint64_t count = 1;
    for (const std::size_t extent : shape) {
        if (extent == 0) {
            return fail(ErrorCode::InvalidArgument, "a dimension of a tensor cannot be 0");
        }
        if (count > largestBuffer / extent) {
            return fail(ErrorCode::Unsupported,
                        std::format("this adapter lets one tensor hold at most {} bytes", largestBuffer));
        }
        count *= extent;
    }
    if (count > largestBuffer / sizeof(float)) {
        return fail(ErrorCode::Unsupported, std::format("this adapter lets one tensor hold at most {} bytes", largestBuffer));
    }
    return count * sizeof(float);
}

Result<void> VulkanBackend::Device::begin() {
    if (recording) {
        return {};
    }
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (api.BeginCommandBuffer(commands, &beginInfo) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the adapter refused to start a batch of commands");
    }
    recording = true;
    return {};
}

/// Hands the batch to the adapter and waits until it is done. The buffers it referred to are
/// released whatever happens.
Result<void> VulkanBackend::Device::handOver() {
    if (!recording) {
        return {};
    }
    recording = false;
    VkSubmitInfo submission{};
    submission.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submission.commandBufferCount = 1;
    submission.pCommandBuffers = &commands;
    const bool done = api.EndCommandBuffer(commands) == VK_SUCCESS && api.ResetFences(device, 1, &fence) == VK_SUCCESS &&
                      api.QueueSubmit(queue, 1, &submission, fence) == VK_SUCCESS &&
                      api.WaitForFences(device, 1, &fence, VK_TRUE, patience) == VK_SUCCESS;
    if (!done) {
        api.DeviceWaitIdle(device); // nothing of the batch may still run when its buffers go
    }
    api.ResetDescriptorPool(device, descriptors, 0);
    kernelsRecorded = 0;
    stagedBytes = 0;
    inBatch.clear();
    ++activity.submissions;
    if (!done) {
        return fail(ErrorCode::Io, "the adapter did not complete a batch of commands");
    }
    return {};
}

/// What one command wrote is visible to the next, whether it copies or computes.
void VulkanBackend::Device::separate() {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    api.CmdPipelineBarrier(commands, stages, stages, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

/// Records one kernel over `parameters.count` elements. `bound` are its buffers in the order of
/// their bindings; the last one is written.
Result<void> VulkanBackend::Device::run(Kernel kernel, std::initializer_list<const Buffer*> bound, Parameters parameters) {
    if (kernelsRecorded == kernelsPerBatch) {
        if (auto handed = handOver(); !handed) {
            return handed;
        }
    }
    if (auto started = begin(); !started) {
        return started;
    }
    const std::uint32_t groups = (parameters.count + invocationsPerGroup - 1) / invocationsPerGroup;
    const std::uint32_t across = std::min(groups, widestRow);
    const std::uint32_t down = (groups + across - 1) / across;
    if (down > mostRows) {
        return fail(ErrorCode::Unsupported, std::format("this adapter cannot compute {} elements in one kernel", parameters.count));
    }
    parameters.stride = across * invocationsPerGroup;

    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo setInfo{};
    setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    setInfo.descriptorPool = descriptors;
    setInfo.descriptorSetCount = 1;
    setInfo.pSetLayouts = &setLayout;
    if (api.AllocateDescriptorSets(device, &setInfo, &set) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the adapter refused the bindings of a kernel");
    }
    std::array<VkDescriptorBufferInfo, bindingsPerKernel> buffers{};
    std::array<VkWriteDescriptorSet, bindingsPerKernel> writes{};
    std::uint32_t binding = 0;
    for (const Buffer* buffer : bound) {
        buffers[binding] = {.buffer = buffer->buffer, .offset = 0, .range = VK_WHOLE_SIZE};
        writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[binding].dstSet = set;
        writes[binding].dstBinding = binding;
        writes[binding].descriptorCount = 1;
        writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[binding].pBufferInfo = &buffers[binding];
        ++binding;
    }
    api.UpdateDescriptorSets(device, binding, writes.data(), 0, nullptr);
    api.CmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[kernel]);
    api.CmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    api.CmdPushConstants(commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Parameters), &parameters);
    api.CmdDispatch(commands, across, down, 1);
    separate();
    ++kernelsRecorded;
    ++activity.dispatches;
    return {};
}

/// A new tensor of `shape` computed by one kernel from `operands`, bound in their order before it.
Result<Tensor> VulkanBackend::Device::produce(Kernel kernel, std::initializer_list<std::shared_ptr<const Buffer>> operands,
                                              std::vector<std::size_t> shape, Parameters parameters) {
    const auto bytes = bytesOf(shape);
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    auto output = allocate(*bytes, Memory::OnAdapter);
    if (!output) {
        return std::unexpected(output.error());
    }
    const Buffer* result = output->get();
    const auto recorded = [&]() -> Result<void> {
        const auto operand = [&](std::size_t i) { return (operands.begin() + i)->get(); };
        switch (operands.size()) {
        case 1: return run(kernel, {operand(0), result}, parameters);
        case 2: return run(kernel, {operand(0), operand(1), result}, parameters);
        default: return run(kernel, {operand(0), operand(1), operand(2), result}, parameters);
        }
    }();
    if (!recorded) {
        return std::unexpected(recorded.error());
    }
    for (const auto& operand : operands) {
        inBatch.push_back(operand);
    }
    inBatch.push_back(*output);
    return Tensor::held(std::move(shape), ElementType::Float32, domain, std::move(*output));
}

Result<std::shared_ptr<const VulkanBackend>> VulkanBackend::create(std::size_t adapterIndex, DomainId domain) {
    auto opened = openSession();
    if (!opened) {
        return std::unexpected(opened.error());
    }
    auto d = std::make_shared<Device>();
    d->session = std::move(*opened);
    d->domain = domain;
    const Session& session = *d->session;
    if (adapterIndex >= session.devices.size()) {
        return fail(ErrorCode::InvalidArgument,
                    std::format("there is no adapter {} among the {} Vulkan shows", adapterIndex, session.devices.size()));
    }
    const VkPhysicalDevice physical = session.devices[adapterIndex];
    const auto properties2 = session.function<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2");
    const auto deviceExtensions =
        session.function<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
    const auto queueFamilies =
        session.function<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
    const auto memoryProperties =
        session.function<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
    const auto createDevice = session.function<PFN_vkCreateDevice>("vkCreateDevice");
    const auto deviceProc = session.function<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
    if (properties2 == nullptr || deviceExtensions == nullptr || queueFamilies == nullptr || memoryProperties == nullptr ||
        createDevice == nullptr || deviceProc == nullptr) {
        return fail(ErrorCode::Unsupported, "the Vulkan loader lacks a function this backend needs");
    }

    // The adapter and its driver, as every result will name them.
    std::uint32_t extensionCount = 0;
    deviceExtensions(physical, nullptr, &extensionCount, nullptr);
    std::vector<VkExtensionProperties> extensions(extensionCount);
    if (extensionCount != 0) {
        deviceExtensions(physical, nullptr, &extensionCount, extensions.data());
        extensions.resize(extensionCount);
    }
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    VkPhysicalDeviceDriverProperties driver{};
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    const bool hasDriver = has(extensions, VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME);
    if (hasDriver) {
        properties.pNext = &driver;
    }
    properties2(physical, &properties);
    d->description = properties.properties.deviceName;
    if (hasDriver) {
        d->description += std::format(" ({} {})", driver.driverName, driver.driverInfo);
    }
    if (properties.properties.apiVersion < VK_API_VERSION_1_1) {
        return fail(ErrorCode::Unsupported, std::format("{} is older than Vulkan 1.1, which the kernels are compiled for", d->description));
    }
    const VkPhysicalDeviceLimits& limits = properties.properties.limits;
    d->largestBuffer = std::min<std::uint64_t>(limits.maxStorageBufferRange, 0xFFFF'FFFCULL) & ~std::uint64_t{3};
    d->widestRow = std::min(widestRowOfGroups, limits.maxComputeWorkGroupCount[0]);
    d->mostRows = limits.maxComputeWorkGroupCount[1];
    if (limits.maxComputeWorkGroupSize[0] < invocationsPerGroup || limits.maxComputeWorkGroupInvocations < invocationsPerGroup ||
        limits.maxPushConstantsSize < sizeof(Parameters) || d->widestRow == 0 || d->mostRows == 0) {
        return fail(ErrorCode::Unsupported, std::format("{} does not accept the kernels of this backend", d->description));
    }

    std::uint32_t familyCount = 0;
    queueFamilies(physical, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    queueFamilies(physical, &familyCount, families.data());
    const auto family = std::ranges::find_if(families, [](const VkQueueFamilyProperties& f) {
        return f.queueCount > 0 && (f.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
    });
    if (family == families.end()) {
        return fail(ErrorCode::Unsupported, std::format("{} has no queue that computes", d->description));
    }
    const auto familyIndex = static_cast<std::uint32_t>(family - families.begin());

    const float priority = 1.0F;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = familyIndex;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    VkDeviceCreateInfo deviceInfo{};
    deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    if (createDevice(physical, &deviceInfo, nullptr, &d->device) != VK_SUCCESS) {
        return fail(ErrorCode::Unsupported, std::format("{} could not be opened", d->description));
    }
    bool complete = true;
#define X(name)                                                                                                        \
    d->api.name = reinterpret_cast<PFN_vk##name>(deviceProc(d->device, "vk" #name));                                   \
    complete = complete && d->api.name != nullptr;
    WORLDBOLT_DEVICE_FUNCTIONS(X)
#undef X
    if (!complete) {
        return fail(ErrorCode::Unsupported, std::format("the driver of {} lacks a function this backend needs", d->description));
    }
    const Api& api = d->api;
    api.GetDeviceQueue(d->device, familyIndex, 0, &d->queue);
    memoryProperties(physical, &d->memory);

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = familyIndex;
    VkCommandBufferAllocateInfo commandInfo{};
    commandInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commandInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandInfo.commandBufferCount = 1;
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (api.CreateCommandPool(d->device, &poolInfo, nullptr, &d->pool) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the adapter refused a command pool");
    }
    commandInfo.commandPool = d->pool;
    if (api.AllocateCommandBuffers(d->device, &commandInfo, &d->commands) != VK_SUCCESS ||
        api.CreateFence(d->device, &fenceInfo, nullptr, &d->fence) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the adapter refused a command buffer or a fence");
    }

    // One layout for every kernel: up to four buffers and the same parameters.
    std::array<VkDescriptorSetLayoutBinding, bindingsPerKernel> bindings{};
    for (std::uint32_t i = 0; i < bindingsPerKernel; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo setLayoutInfo{};
    setLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    setLayoutInfo.bindingCount = bindingsPerKernel;
    setLayoutInfo.pBindings = bindings.data();
    const VkPushConstantRange parametersRange{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(Parameters)};
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &d->setLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &parametersRange;
    const VkDescriptorPoolSize poolSize{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                        .descriptorCount = kernelsPerBatch * bindingsPerKernel};
    VkDescriptorPoolCreateInfo descriptorPoolInfo{};
    descriptorPoolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descriptorPoolInfo.maxSets = kernelsPerBatch;
    descriptorPoolInfo.poolSizeCount = 1;
    descriptorPoolInfo.pPoolSizes = &poolSize;
    if (api.CreateDescriptorSetLayout(d->device, &setLayoutInfo, nullptr, &d->setLayout) != VK_SUCCESS ||
        api.CreatePipelineLayout(d->device, &layoutInfo, nullptr, &d->layout) != VK_SUCCESS ||
        api.CreateDescriptorPool(d->device, &descriptorPoolInfo, nullptr, &d->descriptors) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the adapter refused the layout of the kernels");
    }
    for (std::size_t kernel = 0; kernel < kernelCount; ++kernel) {
        const std::span<const std::uint32_t> words = wordsOf(kernel);
        VkShaderModuleCreateInfo moduleInfo{};
        moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        moduleInfo.codeSize = words.size_bytes();
        moduleInfo.pCode = words.data();
        VkShaderModule code = VK_NULL_HANDLE;
        if (api.CreateShaderModule(d->device, &moduleInfo, nullptr, &code) != VK_SUCCESS) {
            return fail(ErrorCode::Unsupported, std::format("the driver of {} refused a kernel", d->description));
        }
        VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipelineInfo.stage.module = code;
        pipelineInfo.stage.pName = "main";
        pipelineInfo.layout = d->layout;
        const VkResult built = api.CreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &d->pipelines[kernel]);
        api.DestroyShaderModule(d->device, code, nullptr);
        if (built != VK_SUCCESS) {
            return fail(ErrorCode::Unsupported, std::format("the driver of {} could not build a kernel", d->description));
        }
    }
    return std::shared_ptr<const VulkanBackend>{new VulkanBackend{std::move(d)}};
}

VulkanBackend::VulkanBackend(std::shared_ptr<Device> device) : device_{std::move(device)} {}

VulkanBackend::~VulkanBackend() {
    // A batch that was never fetched refers to buffers that keep the adapter open: it is settled
    // here so that the adapter closes when its last tensor goes.
    const std::lock_guard lock{device_->mutex};
    static_cast<void>(device_->handOver());
    device_->inBatch.clear();
}

DomainId VulkanBackend::domain() const noexcept { return device_->domain; }
std::string VulkanBackend::device() const { return device_->description; }
std::uint64_t VulkanBackend::largestTensorBytes() const noexcept { return device_->largestBuffer; }

VulkanBackend::Activity VulkanBackend::activity() const {
    const std::lock_guard lock{device_->mutex};
    return device_->activity;
}

Result<Tensor> VulkanBackend::place(Tensor tensor) const {
    Device& d = *device_;
    if (const auto& held = tensor.heldElements(); held != nullptr) {
        if (held->holder() == &d) {
            return tensor; // already where this backend computes
        }
        return fail(ErrorCode::InvalidArgument, "another executor holds this tensor: fetch it through its own backend first");
    }
    const auto values = tensor.floats();
    if (!values) {
        return std::unexpected(values.error());
    }
    const std::lock_guard lock{d.mutex};
    const auto bytes = d.bytesOf(tensor.shape());
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    auto staging = d.allocate(*bytes, Memory::Staging);
    auto target = d.allocate(*bytes, Memory::OnAdapter);
    if (!staging || !target) {
        return std::unexpected(!staging ? staging.error() : target.error());
    }
    std::memcpy((*staging)->mapped, values->data(), static_cast<std::size_t>(*bytes));
    if (auto started = d.begin(); !started) {
        return std::unexpected(started.error());
    }
    const VkBufferCopy region{.srcOffset = 0, .dstOffset = 0, .size = *bytes};
    d.api.CmdCopyBuffer(d.commands, (*staging)->buffer, (*target)->buffer, 1, &region);
    d.separate();
    d.inBatch.push_back(*staging);
    d.inBatch.push_back(*target);
    d.stagedBytes += *bytes;
    d.activity.bytesPlaced += *bytes;
    auto placed = Tensor::held({tensor.shape().begin(), tensor.shape().end()}, ElementType::Float32, d.domain, std::move(*target));
    if (d.stagedBytes > stagedBeforeHandover) {
        if (auto handed = d.handOver(); !handed) {
            return std::unexpected(handed.error());
        }
    }
    return placed;
}

Result<Tensor> VulkanBackend::fetch(Tensor tensor) const {
    Device& d = *device_;
    if (tensor.heldElements() == nullptr) {
        return tensor; // the program can read it already
    }
    const std::lock_guard lock{d.mutex};
    const auto source = d.own(tensor, "the tensor to fetch");
    if (!source) {
        return std::unexpected(source.error());
    }
    auto readback = d.allocate((*source)->bytes, Memory::Readback);
    if (!readback) {
        return std::unexpected(readback.error());
    }
    if (auto started = d.begin(); !started) {
        return std::unexpected(started.error());
    }
    const VkBufferCopy region{.srcOffset = 0, .dstOffset = 0, .size = (*source)->bytes};
    d.api.CmdCopyBuffer(d.commands, (*source)->buffer, (*readback)->buffer, 1, &region);
    if (auto handed = d.handOver(); !handed) {
        return std::unexpected(handed.error());
    }
    if (!(*readback)->coherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = (*readback)->backing;
        range.size = VK_WHOLE_SIZE;
        if (d.api.InvalidateMappedMemoryRanges(d.device, 1, &range) != VK_SUCCESS) {
            return fail(ErrorCode::Io, "what the adapter computed could not be read back");
        }
    }
    auto result = Tensor::create({tensor.shape().begin(), tensor.shape().end()});
    if (!result) {
        return result;
    }
    std::memcpy(result->floats()->data(), (*readback)->mapped, static_cast<std::size_t>((*source)->bytes));
    d.activity.bytesFetched += (*source)->bytes;
    return result;
}

Result<Tensor> VulkanBackend::linear(const Tensor& input, const Tensor& weight, const Tensor& bias) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto x = d.own(input, "the input of a linear layer");
    const auto w = d.own(weight, "the weight of a linear layer");
    const auto b = d.own(bias, "the bias of a linear layer");
    if (!x || !w || !b) {
        return std::unexpected(!x ? x.error() : !w ? w.error() : b.error());
    }
    if (input.rank() != 2 || weight.rank() != 2 || bias.rank() != 1) {
        return fail(ErrorCode::ShapeMismatch, "a linear layer takes a matrix, a matrix of weights and a vector of biases");
    }
    const std::size_t rows = input.shape()[0];
    const std::size_t in = input.shape()[1];
    const std::size_t out = weight.shape()[0];
    if (weight.shape()[1] != in || bias.shape()[0] != out) {
        return fail(ErrorCode::ShapeMismatch,
                    std::format("a linear layer of weight {}x{} and bias {} cannot take {} features", out, weight.shape()[1],
                                bias.shape()[0], in));
    }
    const auto bytes = d.bytesOf(std::array{rows, out});
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    return d.produce(LinearKernel, {*x, *w, *b}, {rows, out},
                     {.count = static_cast<std::uint32_t>(rows * out),
                      .a = static_cast<std::uint32_t>(in),
                      .b = static_cast<std::uint32_t>(out)});
}

Result<Tensor> VulkanBackend::gelu(const Tensor& input) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto x = d.own(input, "the operand of an activation");
    if (!x) {
        return std::unexpected(x.error());
    }
    return d.produce(GeluKernel, {*x}, {input.shape().begin(), input.shape().end()},
                     {.count = static_cast<std::uint32_t>(input.elementCount())});
}

Result<Tensor> VulkanBackend::add(const Tensor& first, const Tensor& second) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto a = d.own(first, "the first term of a sum");
    const auto b = d.own(second, "the second term of a sum");
    if (!a || !b) {
        return std::unexpected(!a ? a.error() : b.error());
    }
    if (!std::ranges::equal(first.shape(), second.shape())) {
        return fail(ErrorCode::ShapeMismatch, "two tensors of different shapes cannot be added");
    }
    return d.produce(AddKernel, {*a, *b}, {first.shape().begin(), first.shape().end()},
                     {.count = static_cast<std::uint32_t>(first.elementCount())});
}

Result<Tensor> VulkanBackend::concatenateColumns(std::span<const Tensor* const> parts) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    if (parts.empty()) {
        return fail(ErrorCode::InvalidArgument, "there is nothing to concatenate");
    }
    std::vector<std::shared_ptr<const Buffer>> buffers;
    std::size_t columns = 0;
    for (const Tensor* part : parts) {
        auto buffer = d.own(*part, "a part of a concatenation");
        if (!buffer) {
            return std::unexpected(buffer.error());
        }
        if (part->rank() != 2) {
            return fail(ErrorCode::ShapeMismatch, "a part of a concatenation must have 2 dimensions");
        }
        if (part->shape()[0] != parts.front()->shape()[0]) {
            return fail(ErrorCode::ShapeMismatch, "matrices with different numbers of rows cannot be put side by side");
        }
        columns += part->shape()[1];
        buffers.push_back(std::move(*buffer));
    }
    const std::size_t rows = parts.front()->shape()[0];
    const auto bytes = d.bytesOf(std::array{rows, columns});
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    auto output = d.allocate(*bytes, Memory::OnAdapter);
    if (!output) {
        return std::unexpected(output.error());
    }
    std::size_t offset = 0;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const std::size_t width = parts[i]->shape()[1];
        const auto recorded = d.run(CopyColumnsKernel, {buffers[i].get(), output->get()},
                                    {.count = static_cast<std::uint32_t>(rows * width),
                                     .a = static_cast<std::uint32_t>(width),
                                     .b = static_cast<std::uint32_t>(columns),
                                     .c = static_cast<std::uint32_t>(offset)});
        if (!recorded) {
            return std::unexpected(recorded.error());
        }
        // Kept from here: a batch handed over between two parts must not release them.
        d.inBatch.push_back(buffers[i]);
        d.inBatch.push_back(*output);
        offset += width;
    }
    return Tensor::held({rows, columns}, ElementType::Float32, d.domain, std::move(*output));
}

Result<Tensor> VulkanBackend::meanOfRows(const Tensor& input) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto x = d.own(input, "the operand of a mean of rows");
    if (!x) {
        return std::unexpected(x.error());
    }
    if (input.rank() != 2) {
        return fail(ErrorCode::ShapeMismatch, "the operand of a mean of rows must have 2 dimensions");
    }
    const std::size_t rows = input.shape()[0];
    const std::size_t columns = input.shape()[1];
    return d.produce(MeanOfRowsKernel, {*x}, {1, columns},
                     {.count = static_cast<std::uint32_t>(columns),
                      .a = static_cast<std::uint32_t>(rows),
                      .b = static_cast<std::uint32_t>(columns)});
}

Result<Tensor> VulkanBackend::repeatRow(const Tensor& row, std::size_t rows) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    const auto x = d.own(row, "the row to repeat");
    if (!x) {
        return std::unexpected(x.error());
    }
    if (row.rank() != 2 || row.shape()[0] != 1) {
        return fail(ErrorCode::ShapeMismatch, "only a matrix of one row can be repeated");
    }
    const std::size_t columns = row.shape()[1];
    const auto bytes = d.bytesOf(std::array{rows, columns});
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    return d.produce(RepeatRowKernel, {*x}, {rows, columns},
                     {.count = static_cast<std::uint32_t>(rows * columns), .a = static_cast<std::uint32_t>(columns)});
}

Result<Tensor> VulkanBackend::clamp(const Tensor& input, float low, float high) const {
    Device& d = *device_;
    const std::lock_guard lock{d.mutex};
    if (!(low <= high)) {
        return fail(ErrorCode::InvalidArgument, "the bounds of a clamp are not ordered");
    }
    const auto x = d.own(input, "the operand of a clamp");
    if (!x) {
        return std::unexpected(x.error());
    }
    return d.produce(ClampKernel, {*x}, {input.shape().begin(), input.shape().end()},
                     {.count = static_cast<std::uint32_t>(input.elementCount()), .low = low, .high = high});
}

} // namespace worldbolt::compute
