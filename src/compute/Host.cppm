// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.host
// Role: what the operating system and the processor say of the host (ADR-012): the processor and
//       its vector units, host memory, and the storage a file is on. Linux only. A value the
//       machine does not give is left absent.

module;

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/vfs.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <cpuid.h>
#endif

export module worldbolt.compute.host;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;

namespace worldbolt::compute {

[[nodiscard]] std::optional<std::string> readText(const std::filesystem::path& path) {
    std::ifstream file{path};
    if (!file) {
        return std::nullopt;
    }
    std::string text{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) {
        text.pop_back();
    }
    return text;
}

[[nodiscard]] std::optional<std::uint64_t> readNumber(const std::filesystem::path& path) {
    const auto text = readText(path);
    if (!text) {
        return std::nullopt;
    }
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(text->data(), text->data() + text->size(), value);
    if (error != std::errc{} || end == text->data()) {
        return std::nullopt;
    }
    return value;
}

/// A size as sysfs writes it: "32K", "512K", "16384K", "1M".
[[nodiscard]] std::optional<std::uint64_t> parseSize(std::string_view text) {
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end == text.data()) {
        return std::nullopt;
    }
    const std::string_view unit{end, static_cast<std::size_t>(text.data() + text.size() - end)};
    if (unit.empty()) {
        return value;
    }
    if (unit == "K") {
        return value << 10;
    }
    if (unit == "M") {
        return value << 20;
    }
    if (unit == "G") {
        return value << 30;
    }
    return std::nullopt;
}

/// Directories named `prefix` followed by digits only, such as cpu0 or node1.
[[nodiscard]] std::vector<std::filesystem::path> numbered(const std::filesystem::path& directory, std::string_view prefix) {
    std::vector<std::filesystem::path> found{};
    std::error_code ignored;
    for (const auto& entry : std::filesystem::directory_iterator{directory, ignored}) {
        const std::string name = entry.path().filename().string();
        if (name.size() > prefix.size() && name.starts_with(prefix) &&
            std::ranges::all_of(name.substr(prefix.size()), [](char c) { return c >= '0' && c <= '9'; })) {
            found.push_back(entry.path());
        }
    }
    return found;
}

#if defined(__x86_64__)
struct Registers {
    unsigned int eax{0};
    unsigned int ebx{0};
    unsigned int ecx{0};
    unsigned int edx{0};
};

[[nodiscard]] Registers cpuid(unsigned int leaf, unsigned int subleaf) {
    Registers r;
    if (__get_cpuid_count(leaf, subleaf, &r.eax, &r.ebx, &r.ecx, &r.edx) == 0) {
        return {};
    }
    return r;
}

[[nodiscard]] constexpr bool bit(unsigned int value, unsigned int index) {
    return ((value >> index) & 1U) != 0;
}

/// The extended control register 0: which register states the system saves.
[[nodiscard]] std::uint64_t extendedControlRegister() {
    unsigned int low = 0;
    unsigned int high = 0;
    __asm__("xgetbv" : "=a"(low), "=d"(high) : "c"(0U));
    return (static_cast<std::uint64_t>(high) << 32) | low;
}
#endif

} // namespace worldbolt::compute

export namespace worldbolt::compute {

#if defined(__x86_64__)
/// The features of this processor and what this system saves of its registers.
[[nodiscard]] X86Features probeX86Features() {
    X86Features features;
    const Registers basic = cpuid(1, 0);
    const Registers extended = cpuid(7, 0);
    const Registers extended1 = cpuid(7, 1);
    features.sse2 = bit(basic.edx, 26);
    features.fma = bit(basic.ecx, 12);
    features.avx = bit(basic.ecx, 28);
    features.f16c = bit(basic.ecx, 29);
    features.avx2 = bit(extended.ebx, 5);
    features.avx512f = bit(extended.ebx, 16);
    features.avx512dq = bit(extended.ebx, 17);
    features.avx512bw = bit(extended.ebx, 30);
    features.avx512vl = bit(extended.ebx, 31);
    features.avx512Vnni = bit(extended.ecx, 11);
    features.avx512Fp16 = bit(extended.edx, 23);
    features.avxVnni = bit(extended1.eax, 4);
    if (bit(basic.ecx, 27)) { // the system lets programs read the extended control register
        const std::uint64_t saved = extendedControlRegister();
        features.systemSaves256 = (saved & 0x6U) == 0x6U;
        features.systemSaves512 = (saved & 0xE0U) == 0xE0U;
    }
    return features;
}
#endif

[[nodiscard]] Processor probeProcessor() {
    Processor processor{};
#if defined(__x86_64__)
    std::string brand{};
    for (unsigned int leaf = 0x80000002U; leaf <= 0x80000004U; ++leaf) {
        const Registers r = cpuid(leaf, 0);
        for (const unsigned int word : {r.eax, r.ebx, r.ecx, r.edx}) {
            for (unsigned int shift = 0; shift < 32; shift += 8) {
                const char c = static_cast<char>((word >> shift) & 0xFFU);
                if (c != '\0') {
                    brand.push_back(c);
                }
            }
        }
    }
    const auto first = brand.find_first_not_of(' ');
    const auto last = brand.find_last_not_of(' ');
    processor.name = first == std::string::npos ? std::string{} : brand.substr(first, last - first + 1);
    processor.vectorUnits = vectorUnits(probeX86Features());
#endif
    processor.logicalProcessors = std::thread::hardware_concurrency();

    const std::filesystem::path cpus{"/sys/devices/system/cpu"};
    std::set<std::pair<std::uint64_t, std::uint64_t>> cores;
    bool topologyComplete = true;
    const auto processors = numbered(cpus, "cpu");
    for (const auto& cpu : processors) {
        const auto package = readNumber(cpu / "topology/physical_package_id");
        const auto core = readNumber(cpu / "topology/core_id");
        if (package && core) {
            cores.emplace(*package, *core);
        } else if (std::filesystem::exists(cpu / "topology")) {
            topologyComplete = false;
        }
    }
    if (!cores.empty() && topologyComplete) {
        processor.cores = static_cast<std::uint32_t>(cores.size());
    }

    for (const auto& index : numbered(cpus / "cpu0/cache", "index")) {
        const auto level = readNumber(index / "level");
        const auto type = readText(index / "type");
        const auto size = readText(index / "size");
        const auto bytes = size ? parseSize(*size) : std::nullopt;
        if (level && type && bytes) {
            processor.caches.push_back({.level = static_cast<std::uint32_t>(*level), .type = *type, .bytes = *bytes});
        }
    }
    std::ranges::sort(processor.caches, [](const Cache& a, const Cache& b) {
        return std::tie(a.level, a.type) < std::tie(b.level, b.type);
    });

    const auto nodes = numbered("/sys/devices/system/node", "node");
    if (!nodes.empty()) {
        processor.memoryNodes = static_cast<std::uint32_t>(nodes.size());
    }
    return processor;
}

/// Total and available host memory. Fails with Unsupported when the system does not say.
[[nodiscard]] Result<HostMemory> probeMemory() {
    std::ifstream file{"/proc/meminfo"};
    HostMemory memory{};
    std::string line{};
    while (std::getline(file, line)) {
        std::istringstream fields{line};
        std::string key;
        std::uint64_t kibibytes = 0;
        if (!(fields >> key >> kibibytes)) {
            continue;
        }
        if (key == "MemTotal:") {
            memory.totalBytes = kibibytes << 10;
        } else if (key == "MemAvailable:") {
            memory.availableBytes = kibibytes << 10;
        }
    }
    if (memory.totalBytes == 0) {
        return fail(ErrorCode::Unsupported, "the system does not say how much memory the host has");
    }
    return memory;
}

/// A PCI address as sysfs writes it: "0000:0b:00.0".
[[nodiscard]] std::optional<PciAddress> parsePciAddress(std::string_view text) {
    if (text.size() != 12 || text[4] != ':' || text[7] != ':' || text[10] != '.') {
        return std::nullopt;
    }
    const auto field = [text](std::size_t from, std::size_t length) -> std::optional<std::uint32_t> {
        std::uint32_t value = 0;
        const char* first = text.data() + from;
        const auto [end, error] = std::from_chars(first, first + length, value, 16);
        if (error != std::errc{} || end != first + length) {
            return std::nullopt;
        }
        return value;
    };
    const auto domain = field(0, 4);
    const auto bus = field(5, 2);
    const auto device = field(8, 2);
    const auto function = field(11, 1);
    if (!domain || !bus || !device || !function) {
        return std::nullopt;
    }
    return PciAddress{.domain = static_cast<std::uint16_t>(*domain),
                      .bus = static_cast<std::uint8_t>(*bus),
                      .device = static_cast<std::uint8_t>(*device),
                      .function = static_cast<std::uint8_t>(*function)};
}

/// The display adapters the kernel shows on the PCI bus, one view each, in address order. The
/// kernel says where a card is and which driver holds it; it does not say whether the card is
/// discrete, and gives its memory only for the drivers that publish it.
[[nodiscard]] std::vector<AdapterView> probeDisplayAdapters() {
    const auto hex = [](const std::filesystem::path& path) -> std::optional<std::uint32_t> {
        const auto text = readText(path);
        if (!text || !text->starts_with("0x")) {
            return std::nullopt;
        }
        std::uint32_t value = 0;
        const auto [end, error] = std::from_chars(text->data() + 2, text->data() + text->size(), value, 16);
        if (error != std::errc{} || end != text->data() + text->size()) {
            return std::nullopt;
        }
        return value;
    };
    std::vector<AdapterView> views;
    std::error_code ignored;
    for (const auto& entry : std::filesystem::directory_iterator{"/sys/bus/pci/devices", ignored}) {
        const auto deviceClass = hex(entry.path() / "class");
        const auto address = parsePciAddress(entry.path().filename().string());
        if (!deviceClass || (*deviceClass >> 16) != 0x03 || !address) {
            continue; // 0x03: display controllers
        }
        AdapterView view;
        view.source = ViewSource::OperatingSystem;
        view.address = address;
        view.vendorId = hex(entry.path() / "vendor").value_or(0);
        view.deviceId = hex(entry.path() / "device").value_or(0);
        std::error_code unbound;
        const auto driver = std::filesystem::read_symlink(entry.path() / "driver", unbound);
        view.driver = unbound ? std::string{"kernel"} : driver.filename().string();
        view.name = std::format("display adapter {:04x}:{:04x}", view.vendorId, view.deviceId);
        view.memoryBytes = readNumber(entry.path() / "mem_info_vram_total");
        views.push_back(std::move(view));
    }
    std::ranges::sort(views, [](const AdapterView& a, const AdapterView& b) {
        return std::tie(a.address->domain, a.address->bus, a.address->device, a.address->function) <
               std::tie(b.address->domain, b.address->bus, b.address->device, b.address->function);
    });
    return views;
}

/// The storage one file is on, as the system shows it.
struct StorageView {
    std::filesystem::path file{};
    std::uint64_t fileBytes{0};
    std::string fileSystem{};          ///< A name when known, otherwise the system's number for it.
    std::optional<std::string> device{}; ///< The block device, such as nvme0n1. Absent on a virtual file system.
    std::vector<std::string> members{}; ///< The devices an assembled device (RAID, mapper) is made of.
    std::optional<bool> rotational{};  ///< True for a disk with platters.
    bool directReads{false};         ///< The file system accepts reads that bypass the page cache.
};

[[nodiscard]] Result<StorageView> probeStorage(const std::filesystem::path& file) {
    struct stat status {};
    if (::stat(file.c_str(), &status) != 0) {
        return fail(ErrorCode::Io, std::format("cannot examine '{}'", file.string()));
    }
    if (!S_ISREG(status.st_mode)) {
        return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a regular file", file.string()));
    }
    StorageView view{.file = file, .fileBytes = static_cast<std::uint64_t>(status.st_size)};

    struct statfs fileSystem {};
    if (::statfs(file.c_str(), &fileSystem) == 0) {
        const auto magic = static_cast<std::uint64_t>(fileSystem.f_type);
        static constexpr std::array<std::pair<std::uint64_t, std::string_view>, 8> names{{
            {0xEF53, "ext4"},     {0x9123683E, "btrfs"},  {0x58465342, "xfs"},   {0x01021994, "tmpfs"},
            {0x2FC12FC1, "zfs"},  {0x794C7630, "overlay"}, {0x6969, "nfs"},      {0xF2F52010, "f2fs"},
        }};
        const auto known = std::ranges::find(names, magic, &std::pair<std::uint64_t, std::string_view>::first);
        view.fileSystem = known != names.end() ? std::string{known->second} : std::format("0x{:X}", magic);
    }

    // The block device behind the file, when the file system has one the system shows.
    const std::filesystem::path node =
        std::format("/sys/dev/block/{}:{}", major(status.st_dev), minor(status.st_dev));
    std::error_code error;
    const std::filesystem::path resolved = std::filesystem::canonical(node, error);
    if (!error) {
        const bool partition = std::filesystem::exists(resolved / "partition");
        const std::filesystem::path disk = partition ? resolved.parent_path() : resolved;
        view.device = disk.filename().string();
        if (const auto rotational = readNumber(disk / "queue/rotational")) {
            view.rotational = *rotational != 0;
        }
        for (const auto& member : std::filesystem::directory_iterator{disk / "slaves", error}) {
            view.members.push_back(member.path().filename().string());
        }
        std::ranges::sort(view.members);
    }

    const int direct = ::open(file.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (direct >= 0) {
        view.directReads = true;
        ::close(direct);
    }
    return view;
}

} // namespace worldbolt::compute
