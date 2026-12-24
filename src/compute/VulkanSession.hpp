// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the Vulkan loader, opened at run time
// Role: what the translation units that call Vulkan share: the loader, an instance and the
//       adapters it shows. This is not a header of the usual kind: it is included in the purview
//       of a module implementation unit, after `import std;` and `import worldbolt.core;`, and
//       after <vulkan/vulkan_core.h> and <dlfcn.h> in its global module fragment. Everything in
//       it has internal linkage.

namespace worldbolt::compute {
namespace {

/// The loader, closed when its last user is gone.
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

[[nodiscard, maybe_unused]] bool has(std::span<const VkExtensionProperties> extensions, std::string_view name) {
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

[[nodiscard, maybe_unused]] Result<std::unique_ptr<Session>> openSession() {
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

[[nodiscard, maybe_unused]] std::optional<std::uint32_t> memoryType(const VkPhysicalDeviceMemoryProperties& memory, std::uint32_t allowed,
                                                      VkMemoryPropertyFlags wanted) {
    for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        if ((allowed & (1U << i)) != 0 && (memory.memoryTypes[i].propertyFlags & wanted) == wanted) {
            return i;
        }
    }
    return std::nullopt;
}

} // namespace
} // namespace worldbolt::compute
