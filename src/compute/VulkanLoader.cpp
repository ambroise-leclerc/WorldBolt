// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.vulkan
// Role: asks the Vulkan drivers of this machine what adapters they show. The loader is opened at
//       run time; nothing here is linked to Vulkan, and only its headers are needed to build.
//       Vulkan's types do not leave this file.

module;

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>

#include <cstring>
#include <dlfcn.h>

module worldbolt.compute.vulkan;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.links;

namespace worldbolt::compute {

namespace {

/// The loader, closed when the enumeration is over.
struct Library {
    void* handle{nullptr};
    Library() = default;
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
    ~Library() {
        if (handle != nullptr) {
            ::dlclose(handle);
        }
    }
};

struct Instance {
    VkInstance handle{VK_NULL_HANDLE};
    PFN_vkDestroyInstance destroy{nullptr};
    Instance() = default;
    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;
    ~Instance() {
        if (handle != VK_NULL_HANDLE && destroy != nullptr) {
            destroy(handle, nullptr);
        }
    }
};

template <typename Function>
[[nodiscard]] Function instanceFunction(PFN_vkGetInstanceProcAddr get, VkInstance instance, const char* name) {
    return reinterpret_cast<Function>(get(instance, name));
}

[[nodiscard]] bool has(std::span<const VkExtensionProperties> extensions, std::string_view name) {
    return std::ranges::any_of(extensions, [name](const VkExtensionProperties& e) { return name == e.extensionName; });
}

/// An instance of the loader with the adapters it shows. Everything is released when it goes.
struct Session {
    Library library;
    Instance instance;
    PFN_vkGetInstanceProcAddr get{nullptr};
    std::vector<VkPhysicalDevice> devices;

    template <typename Function>
    [[nodiscard]] Function function(const char* name) const {
        return instanceFunction<Function>(get, instance.handle, name);
    }
};

[[nodiscard]] Result<std::unique_ptr<Session>> openSession() {
    auto session = std::make_unique<Session>();
    session->library.handle = ::dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (session->library.handle == nullptr) {
        return fail(ErrorCode::Unsupported, "no Vulkan loader (libvulkan.so.1) can be opened on this machine");
    }
    session->get = reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(session->library.handle, "vkGetInstanceProcAddr"));
    if (session->get == nullptr) {
        return fail(ErrorCode::Unsupported, "the Vulkan loader does not give vkGetInstanceProcAddr");
    }
    const auto instanceVersion =
        instanceFunction<PFN_vkEnumerateInstanceVersion>(session->get, VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
    std::uint32_t loaderVersion = VK_API_VERSION_1_0;
    if (instanceVersion != nullptr) {
        instanceVersion(&loaderVersion);
    }
    if (loaderVersion < VK_API_VERSION_1_1) {
        return fail(ErrorCode::Unsupported, "the Vulkan loader is older than Vulkan 1.1");
    }
    const auto createInstance = instanceFunction<PFN_vkCreateInstance>(session->get, VK_NULL_HANDLE, "vkCreateInstance");
    if (createInstance == nullptr) {
        return fail(ErrorCode::Unsupported, "the Vulkan loader does not give vkCreateInstance");
    }
    VkApplicationInfo application{};
    application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application.pApplicationName = "WorldBolt";
    application.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo creation{};
    creation.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    creation.pApplicationInfo = &application;
    if (const VkResult created = createInstance(&creation, nullptr, &session->instance.handle); created != VK_SUCCESS) {
        return fail(ErrorCode::Unsupported,
                    std::format("the Vulkan loader refused to create an instance (VkResult {})", static_cast<int>(created)));
    }
    session->instance.destroy = session->function<PFN_vkDestroyInstance>("vkDestroyInstance");
    const auto enumerate = session->function<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
    if (enumerate == nullptr) {
        return fail(ErrorCode::Unsupported, "the Vulkan loader lacks a function of Vulkan 1.1");
    }
    std::uint32_t count = 0;
    if (enumerate(session->instance.handle, &count, nullptr) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "Vulkan could not count its adapters");
    }
    session->devices.resize(count);
    if (count != 0) {
        const VkResult listed = enumerate(session->instance.handle, &count, session->devices.data());
        if (listed != VK_SUCCESS && listed != VK_INCOMPLETE) {
            return fail(ErrorCode::Io, "Vulkan could not list its adapters");
        }
        session->devices.resize(count);
    }
    return session;
}

/// A logical device with what a transfer needs. Destroyed in the reverse order of creation.
struct Transfer {
    VkDevice device{VK_NULL_HANDLE};
    VkCommandPool pool{VK_NULL_HANDLE};
    VkCommandBuffer commands{VK_NULL_HANDLE};
    VkFence fence{VK_NULL_HANDLE};
    VkBuffer staging{VK_NULL_HANDLE};  ///< Host memory the driver can read: written by the probe.
    VkBuffer readback{VK_NULL_HANDLE}; ///< Host memory the driver can write: read by the probe.
    VkBuffer onCard{VK_NULL_HANDLE};
    VkDeviceMemory stagingMemory{VK_NULL_HANDLE};
    VkDeviceMemory readbackMemory{VK_NULL_HANDLE};
    VkDeviceMemory cardMemory{VK_NULL_HANDLE};
    VkQueue queue{VK_NULL_HANDLE};
    void* mapped{nullptr};
    void* mappedReadback{nullptr};

    PFN_vkDestroyDevice destroyDevice{nullptr};
    PFN_vkDestroyCommandPool destroyCommandPool{nullptr};
    PFN_vkDestroyFence destroyFence{nullptr};
    PFN_vkDestroyBuffer destroyBuffer{nullptr};
    PFN_vkFreeMemory freeMemory{nullptr};
    PFN_vkDeviceWaitIdle waitIdle{nullptr};

    Transfer() = default;
    Transfer(const Transfer&) = delete;
    Transfer& operator=(const Transfer&) = delete;
    ~Transfer() {
        if (device == VK_NULL_HANDLE) {
            return;
        }
        if (waitIdle != nullptr) {
            waitIdle(device);
        }
        if (destroyBuffer != nullptr) {
            destroyBuffer(device, staging, nullptr);
            destroyBuffer(device, readback, nullptr);
            destroyBuffer(device, onCard, nullptr);
        }
        if (freeMemory != nullptr) {
            freeMemory(device, stagingMemory, nullptr); // unmaps
            freeMemory(device, readbackMemory, nullptr);
            freeMemory(device, cardMemory, nullptr);
        }
        if (destroyFence != nullptr) {
            destroyFence(device, fence, nullptr);
        }
        if (destroyCommandPool != nullptr) {
            destroyCommandPool(device, pool, nullptr);
        }
        if (destroyDevice != nullptr) {
            destroyDevice(device, nullptr);
        }
    }
};

[[nodiscard]] std::optional<std::uint32_t> memoryType(const VkPhysicalDeviceMemoryProperties& memory, std::uint32_t allowed,
                                                      VkMemoryPropertyFlags wanted) {
    for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        if ((allowed & (1U << i)) != 0 && (memory.memoryTypes[i].propertyFlags & wanted) == wanted) {
            return i;
        }
    }
    return std::nullopt;
}

} // namespace

Result<std::vector<VulkanAdapterFacts>> enumerateVulkanAdapters() {
    auto opened = openSession();
    if (!opened) {
        return std::unexpected(opened.error());
    }
    const Session& session = **opened;
    const auto properties2 = session.function<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2");
    const auto memory2 =
        session.function<PFN_vkGetPhysicalDeviceMemoryProperties2>("vkGetPhysicalDeviceMemoryProperties2");
    const auto deviceExtensions =
        session.function<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
    if (properties2 == nullptr || memory2 == nullptr || deviceExtensions == nullptr) {
        return fail(ErrorCode::Unsupported, "the Vulkan loader lacks a function of Vulkan 1.1");
    }
    const std::vector<VkPhysicalDevice>& devices = session.devices;

    std::vector<VulkanAdapterFacts> adapters;
    adapters.reserve(devices.size());
    for (const VkPhysicalDevice device : devices) {
        std::uint32_t extensionCount = 0;
        deviceExtensions(device, nullptr, &extensionCount, nullptr);
        std::vector<VkExtensionProperties> extensions(extensionCount);
        if (extensionCount != 0) {
            deviceExtensions(device, nullptr, &extensionCount, extensions.data());
            extensions.resize(extensionCount);
        }

        // Only what the driver supports is asked: an unknown structure in the chain is an error.
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        VkPhysicalDeviceIDProperties identity{};
        identity.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        properties.pNext = &identity;
        void** tail = &identity.pNext;
        VkPhysicalDeviceDriverProperties driver{};
        driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        const bool hasDriver = has(extensions, VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME);
        if (hasDriver) {
            *tail = &driver;
            tail = &driver.pNext;
        }
        VkPhysicalDevicePCIBusInfoPropertiesEXT bus{};
        bus.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
        const bool hasBus = has(extensions, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
        if (hasBus) {
            *tail = &bus;
        }
        properties2(device, &properties);

        VkPhysicalDeviceMemoryProperties2 memory{};
        memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        const bool hasBudget = has(extensions, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        if (hasBudget) {
            memory.pNext = &budget;
        }
        memory2(device, &memory);

        VulkanAdapterFacts facts;
        facts.name = properties.properties.deviceName;
        if (hasDriver) {
            facts.driver = driver.driverName;
            facts.driverInfo = driver.driverInfo;
        }
        facts.apiVersion = properties.properties.apiVersion;
        facts.vendorId = properties.properties.vendorID;
        facts.deviceId = properties.properties.deviceID;
        facts.deviceType = static_cast<std::uint32_t>(properties.properties.deviceType);
        if (hasBus) {
            facts.address = PciAddress{.domain = static_cast<std::uint16_t>(bus.pciDomain),
                                       .bus = static_cast<std::uint8_t>(bus.pciBus),
                                       .device = static_cast<std::uint8_t>(bus.pciDevice),
                                       .function = static_cast<std::uint8_t>(bus.pciFunction)};
        }
        std::ranges::copy(identity.deviceUUID, facts.uuid.begin());
        for (std::uint32_t i = 0; i < memory.memoryProperties.memoryHeapCount; ++i) {
            const VkMemoryHeap& heap = memory.memoryProperties.memoryHeaps[i];
            facts.heaps.push_back({.bytes = heap.size,
                                   .deviceLocal = (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0,
                                   .budgetBytes = hasBudget ? std::optional<std::uint64_t>{budget.heapBudget[i]} : std::nullopt});
        }
        adapters.push_back(std::move(facts));
    }
    return adapters;
}

Result<CardLinks> measureCardLinks(std::size_t adapterIndex, const CardLinkOptions& options) {
    if (options.passes == 0) {
        return fail(ErrorCode::InvalidArgument, "a transfer probe needs at least one pass");
    }
    auto opened = openSession();
    if (!opened) {
        return std::unexpected(opened.error());
    }
    const Session& session = **opened;
    if (adapterIndex >= session.devices.size()) {
        return fail(ErrorCode::InvalidArgument,
                    std::format("there is no adapter {} among the {} Vulkan shows", adapterIndex, session.devices.size()));
    }
    const VkPhysicalDevice physical = session.devices[adapterIndex];
    const auto queueFamilies =
        session.function<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
    const auto memoryProperties =
        session.function<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
    const auto createDevice = session.function<PFN_vkCreateDevice>("vkCreateDevice");
    const auto deviceProc = session.function<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
    if (queueFamilies == nullptr || memoryProperties == nullptr || createDevice == nullptr || deviceProc == nullptr) {
        return fail(ErrorCode::Unsupported, "the Vulkan loader lacks a function this probe needs");
    }

    // Any queue that takes commands can copy buffers: graphics and compute queues imply transfer.
    std::uint32_t familyCount = 0;
    queueFamilies(physical, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    queueFamilies(physical, &familyCount, families.data());
    const VkQueueFlags usable = VK_QUEUE_TRANSFER_BIT | VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    const auto family = std::ranges::find_if(families, [usable](const VkQueueFamilyProperties& f) {
        return f.queueCount > 0 && (f.queueFlags & usable) != 0;
    });
    if (family == families.end()) {
        return fail(ErrorCode::Unsupported, "the adapter has no queue that can copy memory");
    }
    const auto familyIndex = static_cast<std::uint32_t>(family - families.begin());

    Transfer t;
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
    if (createDevice(physical, &deviceInfo, nullptr, &t.device) != VK_SUCCESS) {
        return fail(ErrorCode::Unsupported, "the adapter could not be opened");
    }
    const auto device = [&](const char* name) { return deviceProc(t.device, name); };
#define WORLDBOLT_DEVICE_FUNCTION(variable, name) const auto variable = reinterpret_cast<PFN_##name>(device(#name))
    t.destroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(device("vkDestroyDevice"));
    t.destroyCommandPool = reinterpret_cast<PFN_vkDestroyCommandPool>(device("vkDestroyCommandPool"));
    t.destroyFence = reinterpret_cast<PFN_vkDestroyFence>(device("vkDestroyFence"));
    t.destroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(device("vkDestroyBuffer"));
    t.freeMemory = reinterpret_cast<PFN_vkFreeMemory>(device("vkFreeMemory"));
    t.waitIdle = reinterpret_cast<PFN_vkDeviceWaitIdle>(device("vkDeviceWaitIdle"));
    WORLDBOLT_DEVICE_FUNCTION(getQueue, vkGetDeviceQueue);
    WORLDBOLT_DEVICE_FUNCTION(createPool, vkCreateCommandPool);
    WORLDBOLT_DEVICE_FUNCTION(allocateCommands, vkAllocateCommandBuffers);
    WORLDBOLT_DEVICE_FUNCTION(createFence, vkCreateFence);
    WORLDBOLT_DEVICE_FUNCTION(createBuffer, vkCreateBuffer);
    WORLDBOLT_DEVICE_FUNCTION(requirements, vkGetBufferMemoryRequirements);
    WORLDBOLT_DEVICE_FUNCTION(allocate, vkAllocateMemory);
    WORLDBOLT_DEVICE_FUNCTION(bind, vkBindBufferMemory);
    WORLDBOLT_DEVICE_FUNCTION(map, vkMapMemory);
    WORLDBOLT_DEVICE_FUNCTION(begin, vkBeginCommandBuffer);
    WORLDBOLT_DEVICE_FUNCTION(end, vkEndCommandBuffer);
    WORLDBOLT_DEVICE_FUNCTION(copy, vkCmdCopyBuffer);
    WORLDBOLT_DEVICE_FUNCTION(submit, vkQueueSubmit);
    WORLDBOLT_DEVICE_FUNCTION(wait, vkWaitForFences);
    WORLDBOLT_DEVICE_FUNCTION(resetFences, vkResetFences);
    WORLDBOLT_DEVICE_FUNCTION(invalidate, vkInvalidateMappedMemoryRanges);
#undef WORLDBOLT_DEVICE_FUNCTION
    if (t.destroyDevice == nullptr || t.destroyCommandPool == nullptr || t.destroyFence == nullptr ||
        t.destroyBuffer == nullptr || t.freeMemory == nullptr || t.waitIdle == nullptr || getQueue == nullptr ||
        createPool == nullptr || allocateCommands == nullptr || createFence == nullptr || createBuffer == nullptr ||
        requirements == nullptr || allocate == nullptr || bind == nullptr || map == nullptr || begin == nullptr ||
        end == nullptr || copy == nullptr || submit == nullptr || wait == nullptr || resetFences == nullptr ||
        invalidate == nullptr) {
        return fail(ErrorCode::Unsupported, "the adapter's driver lacks a function this probe needs");
    }
    getQueue(t.device, familyIndex, 0, &t.queue);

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
    if (createPool(t.device, &poolInfo, nullptr, &t.pool) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the adapter refused a command pool");
    }
    commandInfo.commandPool = t.pool;
    if (allocateCommands(t.device, &commandInfo, &t.commands) != VK_SUCCESS ||
        createFence(t.device, &fenceInfo, nullptr, &t.fence) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the adapter refused a command buffer or a fence");
    }

    // One pair of buffers of the largest size serves every size.
    std::uint64_t largest = 0;
    for (const std::uint64_t size : options.sizes) {
        if (size != 0 && size <= options.largestTransfer) {
            largest = std::max(largest, size);
        }
    }
    if (largest == 0) {
        return fail(ErrorCode::InvalidArgument, "no size of the probe fits its largest transfer");
    }
    VkPhysicalDeviceMemoryProperties memory{};
    memoryProperties(physical, &memory);
    // `preferences` are tried in order: the first kind of memory the adapter has is taken.
    const auto makeBuffer = [&](VkBuffer& buffer, VkDeviceMemory& backing,
                                std::initializer_list<VkMemoryPropertyFlags> preferences) -> bool {
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = largest;
        bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (createBuffer(t.device, &bufferInfo, nullptr, &buffer) != VK_SUCCESS) {
            return false;
        }
        VkMemoryRequirements needed{};
        requirements(t.device, buffer, &needed);
        std::optional<std::uint32_t> type;
        for (const VkMemoryPropertyFlags wanted : preferences) {
            if (!type) {
                type = memoryType(memory, needed.memoryTypeBits, wanted);
            }
        }
        if (!type) {
            return false;
        }
        VkMemoryAllocateInfo allocation{};
        allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocation.allocationSize = needed.size;
        allocation.memoryTypeIndex = *type;
        return allocate(t.device, &allocation, nullptr, &backing) == VK_SUCCESS &&
               bind(t.device, buffer, backing, 0) == VK_SUCCESS;
    };
    // What the probe reads back comes through memory the processor caches when the adapter has
    // some: reading memory that is only write-combined is many times slower, and that would be
    // measured as the link.
    const VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    const VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    if (!makeBuffer(t.staging, t.stagingMemory, {visible | coherent}) ||
        !makeBuffer(t.readback, t.readbackMemory, {visible | cached | coherent, visible | cached, visible | coherent}) ||
        !makeBuffer(t.onCard, t.cardMemory, {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT})) {
        return fail(ErrorCode::Unsupported,
                    std::format("the adapter has no memory this probe can use for a transfer of {} bytes", largest));
    }
    if (map(t.device, t.stagingMemory, 0, VK_WHOLE_SIZE, 0, &t.mapped) != VK_SUCCESS ||
        map(t.device, t.readbackMemory, 0, VK_WHOLE_SIZE, 0, &t.mappedReadback) != VK_SUCCESS) {
        return fail(ErrorCode::Io, "the staging memory could not be mapped");
    }

    const auto run = [&](VkBuffer from, VkBuffer to, std::uint64_t bytes) -> bool {
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        const VkBufferCopy region{.srcOffset = 0, .dstOffset = 0, .size = bytes};
        VkSubmitInfo submission{};
        submission.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submission.commandBufferCount = 1;
        submission.pCommandBuffers = &t.commands;
        if (begin(t.commands, &beginInfo) != VK_SUCCESS) {
            return false;
        }
        copy(t.commands, from, to, 1, &region);
        return end(t.commands) == VK_SUCCESS && resetFences(t.device, 1, &t.fence) == VK_SUCCESS &&
               submit(t.queue, 1, &submission, t.fence) == VK_SUCCESS &&
               wait(t.device, 1, &t.fence, VK_TRUE, 10'000'000'000ULL) == VK_SUCCESS;
    };

    CardLinks links{.toCard = {.from = "host", .to = "card", .verified = true, .measures = {}},
                    .fromCard = {.from = "card", .to = "host", .verified = true, .measures = {}}};
    std::vector<std::byte> source(static_cast<std::size_t>(largest));
    std::vector<std::byte> returned(static_cast<std::size_t>(largest));
    for (std::size_t i = 0; i < source.size(); ++i) {
        source[i] = static_cast<std::byte>((i * 167 + 13) & 0xFF);
    }
    for (const std::uint64_t size : options.sizes) {
        if (size == 0 || size > options.largestTransfer) {
            continue; // not measured: unknown
        }
        const auto bytes = static_cast<std::size_t>(size);
        std::vector<double> up;
        std::vector<double> down;
        // One more pass than asked: the first one pays for the pages of the buffers.
        for (std::uint32_t pass = 0; pass <= options.passes; ++pass) {
            std::ranges::fill_n(returned.begin(), static_cast<std::ptrdiff_t>(bytes), std::byte{0});
            auto before = std::chrono::steady_clock::now();
            std::memcpy(t.mapped, source.data(), bytes);
            if (!run(t.staging, t.onCard, size)) {
                return fail(ErrorCode::Io, "a transfer to the adapter failed");
            }
            const std::chrono::duration<double> sent = std::chrono::steady_clock::now() - before;
            before = std::chrono::steady_clock::now();
            VkMappedMemoryRange range{};
            range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            range.memory = t.readbackMemory;
            range.size = VK_WHOLE_SIZE;
            if (!run(t.onCard, t.readback, size) || invalidate(t.device, 1, &range) != VK_SUCCESS) {
                return fail(ErrorCode::Io, "a transfer from the adapter failed");
            }
            std::memcpy(returned.data(), t.mappedReadback, bytes);
            const std::chrono::duration<double> received = std::chrono::steady_clock::now() - before;
            const bool same = std::memcmp(source.data(), returned.data(), bytes) == 0;
            links.toCard.verified = links.toCard.verified && same;
            links.fromCard.verified = links.fromCard.verified && same;
            if (pass != 0) {
                up.push_back(sent.count());
                down.push_back(received.count());
            }
        }
        const auto upMeasure = summarise(size, up);
        const auto downMeasure = summarise(size, down);
        if (!upMeasure || !downMeasure) {
            return std::unexpected(!upMeasure ? upMeasure.error() : downMeasure.error());
        }
        links.toCard.measures.push_back(*upMeasure);
        links.fromCard.measures.push_back(*downMeasure);
    }
    return links;
}

} // namespace worldbolt::compute
