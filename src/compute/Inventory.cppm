// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.inventory
// Role: what a machine is made of, for the compute engine (ADR-012): the processor and its vector
//       units, host memory, and the accelerators and memory domains obtained by grouping the
//       views each driver gives. Everything here is a pure function of values: nothing probes the
//       machine, so the rules are tested on recorded cases.

export module worldbolt.compute.inventory;

import std;

export namespace worldbolt::compute {

// ---------------------------------------------------------------------------------------------
// Processor
// ---------------------------------------------------------------------------------------------

/// What an x86 processor reports, and what the operating system lets a program use. A vector
/// register the system does not save cannot be used, whatever the processor supports.
struct X86Features {
    bool sse2{false};
    bool avx{false};
    bool avx2{false};
    bool fma{false};
    bool f16c{false};
    bool avxVnni{false};
    bool avx512f{false};
    bool avx512bw{false};
    bool avx512dq{false};
    bool avx512vl{false};
    bool avx512Vnni{false};
    bool avx512Fp16{false};
    bool systemSaves256{false}; ///< The system saves the 256-bit registers.
    bool systemSaves512{false}; ///< The system saves the 512-bit registers and the mask registers.
};

/// One family of vector instructions a program can use on this machine, with its limits.
struct VectorUnit {
    std::string name{};
    std::uint32_t bits{0};                 ///< Width of a register.
    bool fusedMultiplyAdd{false};
    bool halfPrecisionConversion{false};   ///< Converts between 16-bit and 32-bit floats.
    bool halfPrecisionArithmetic{false};   ///< Computes on 16-bit floats directly.
    bool int8DotProduct{false};            ///< Accumulates products of 8-bit integers in one instruction.
    // A member, like the other comparisons of this file: with GCC 16.1, declaring them as defaulted
    // friends stopped the compiler with an internal error in the files that import this module.
    bool operator==(const VectorUnit&) const = default;
};

/// The vector units usable with these features, narrowest first. A unit is listed only when the
/// processor has it and the system saves its registers.
[[nodiscard]] std::vector<VectorUnit> vectorUnits(const X86Features& features) {
    std::vector<VectorUnit> units{};
    if (features.sse2) {
        units.push_back({.name = "SSE2", .bits = 128});
    }
    if (features.avx && features.avx2 && features.systemSaves256) {
        units.push_back({.name = "AVX2",
                         .bits = 256,
                         .fusedMultiplyAdd = features.fma,
                         .halfPrecisionConversion = features.f16c,
                         .int8DotProduct = features.avxVnni});
    }
    if (features.avx512f && features.systemSaves512 && features.systemSaves256) {
        units.push_back({.name = "AVX-512",
                         .bits = 512,
                         .fusedMultiplyAdd = true,
                         .halfPrecisionConversion = true,
                         .halfPrecisionArithmetic = features.avx512Fp16,
                         .int8DotProduct = features.avx512Vnni});
    }
    return units;
}

struct Cache {
    std::uint32_t level{0};
    std::string type{}; ///< "Data", "Instruction" or "Unified", as the system names it.
    std::uint64_t bytes{0};
};

/// A value the machine did not give stays absent: it is never replaced by a guess.
struct Processor {
    std::string name{};
    std::uint32_t logicalProcessors{0};
    std::optional<std::uint32_t> cores{};
    std::optional<std::uint32_t> memoryNodes{};
    std::vector<Cache> caches{}; ///< As seen by the first logical processor.
    std::vector<VectorUnit> vectorUnits{};
};

struct HostMemory {
    std::uint64_t totalBytes{0};
    std::optional<std::uint64_t> availableBytes{};
};

// ---------------------------------------------------------------------------------------------
// Views of adapters
// ---------------------------------------------------------------------------------------------

enum class ViewSource : std::uint8_t { OperatingSystem, Vulkan, VendorRuntime };

enum class AdapterKind : std::uint8_t {
    Unknown,
    Discrete,   ///< A card with memory of its own.
    Integrated, ///< A graphics processor that draws from host memory.
    Software,   ///< An adapter computed by the processor.
};

struct PciAddress {
    std::uint16_t domain{0};
    std::uint8_t bus{0};
    std::uint8_t device{0};
    std::uint8_t function{0};
    bool operator==(const PciAddress&) const = default;
};

/// One adapter as one interface shows it. The same card can be shown by several drivers.
struct AdapterView {
    ViewSource source{ViewSource::Vulkan};
    std::string driver{}; ///< The driver or interface that gives this view.
    std::string driverInfo{}; ///< The driver's version as it states it. Empty: not given.
    std::string name{};
    std::uint32_t vendorId{0}; ///< 0: not given.
    std::uint32_t deviceId{0}; ///< 0: not given.
    AdapterKind kind{AdapterKind::Unknown};
    std::optional<PciAddress> address{};
    std::optional<std::array<std::uint8_t, 16>> uuid{};
    std::optional<std::uint64_t> memoryBytes{};
    std::optional<std::uint64_t> availableBytes{}; ///< What the driver says this program may still take.
};

// ---------------------------------------------------------------------------------------------
// Inventory
// ---------------------------------------------------------------------------------------------

/// A memory domain is a memory in which operands can live. Moving bytes from one domain to
/// another takes a link; executors that share a domain share its budget.
struct DomainId {
    std::uint32_t value{0};
    bool operator==(const DomainId&) const = default;
};

/// Host memory is always domain 0.
constexpr DomainId hostDomain{0};

enum class DomainKind : std::uint8_t { Host, Card };

struct MemoryDomain {
    DomainId id{};
    DomainKind kind{DomainKind::Host};
    std::string name{};
    std::optional<std::uint64_t> bytes{}; ///< Absent: the machine did not say.
};

/// One card or graphics processor, however many views show it.
struct Accelerator {
    std::string name{};
    AdapterKind kind{AdapterKind::Unknown};
    std::vector<std::size_t> views{};        ///< Indices of its views, in the order they were given.
    std::optional<std::uint64_t> memoryBytes{}; ///< The largest its views announce, never their sum.
    std::optional<std::uint64_t> availableBytes{}; ///< The smallest budget its views announce. Absent: unknown.
    DomainId domain{};                       ///< hostDomain when it draws from host memory.
    std::string identity{};                  ///< What lasts across sessions: "pci:..." or "uuid:...", or empty.
    /// Accelerators that may be this same card: nothing merges them and nothing tells them apart.
    /// Two such accelerators must never be used together.
    std::vector<std::size_t> mayBeSameAs{};
};

struct Inventory {
    Processor processor{};
    HostMemory memory{};
    std::vector<MemoryDomain> domains{}; ///< domains[0] is the host.
    std::vector<Accelerator> accelerators{};

    /// True when the two accelerators can take part in one plan.
    [[nodiscard]] bool usableTogether(std::size_t first, std::size_t second) const {
        return first != second && !std::ranges::contains(accelerators[first].mayBeSameAs, second);
    }
};

[[nodiscard]] std::string toString(const PciAddress& address) {
    return std::format("{:04x}:{:02x}:{:02x}.{:x}", address.domain, address.bus, address.device, address.function);
}

} // namespace worldbolt::compute

namespace worldbolt::compute {

enum class Evidence : std::uint8_t { Same, Different, None };

/// What two views say about being one card. The order of the tests is the rule (ADR-012):
/// a bus address decides alone; then what separates; then an identifier shared by two drivers.
[[nodiscard]] Evidence compare(const AdapterView& a, const AdapterView& b) {
    if (a.address && b.address) {
        return *a.address == *b.address ? Evidence::Same : Evidence::Different;
    }
    if (a.vendorId != 0 && b.vendorId != 0 && a.vendorId != b.vendorId) {
        return Evidence::Different;
    }
    if (a.deviceId != 0 && b.deviceId != 0 && a.deviceId != b.deviceId) {
        return Evidence::Different;
    }
    if (a.source == b.source && a.driver == b.driver) {
        return Evidence::Different; // one driver shows each of its adapters once
    }
    if (a.uuid && b.uuid && *a.uuid == *b.uuid) {
        return Evidence::Same;
    }
    return Evidence::None;
}

} // namespace worldbolt::compute

export namespace worldbolt::compute {

/// Groups views into accelerators and memory domains.
///
/// - Two views with the same bus address are one card; with different addresses, two.
/// - Without an address on both sides, a shared identifier merges two views only when they come
///   from two different drivers; two adapters shown by one driver are two adapters.
/// - Views that nothing merges and nothing separates stay two accelerators marked `mayBeSameAs`.
/// - An integrated or software adapter draws from the host domain; any other has its own.
[[nodiscard]] Inventory catalogue(Processor processor, HostMemory memory, std::span<const AdapterView> views) {
    Inventory inventory{.processor = std::move(processor), .memory = memory, .domains = {}, .accelerators = {}};
    inventory.domains.push_back(
        {.id = hostDomain, .kind = DomainKind::Host, .name = "host", .bytes = memory.totalBytes});

    // Merge what the evidence says is one card.
    std::vector<std::size_t> group(views.size());
    std::ranges::iota(group, std::size_t{0});
    const auto root = [&group](std::size_t i) {
        while (group[i] != i) {
            i = group[i];
        }
        return i;
    };
    for (std::size_t i = 0; i < views.size(); ++i) {
        for (std::size_t j = i + 1; j < views.size(); ++j) {
            if (compare(views[i], views[j]) == Evidence::Same) {
                const std::size_t low = std::min(root(i), root(j));
                const std::size_t high = std::max(root(i), root(j));
                group[high] = low;
            }
        }
    }

    std::vector<std::size_t> acceleratorOfView(views.size());
    for (std::size_t i = 0; i < views.size(); ++i) {
        if (root(i) == i) {
            acceleratorOfView[i] = inventory.accelerators.size();
            inventory.accelerators.push_back({.name = views[i].name, .domain = hostDomain});
        }
    }
    for (std::size_t i = 0; i < views.size(); ++i) {
        acceleratorOfView[i] = acceleratorOfView[root(i)];
        Accelerator& accelerator = inventory.accelerators[acceleratorOfView[i]];
        const AdapterView& view = views[i];
        accelerator.views.push_back(i);
        if (accelerator.kind == AdapterKind::Unknown) {
            accelerator.kind = view.kind;
        }
        if (view.memoryBytes) {
            accelerator.memoryBytes = std::max(accelerator.memoryBytes.value_or(0), *view.memoryBytes);
        }
        if (view.availableBytes) {
            accelerator.availableBytes = std::min(accelerator.availableBytes.value_or(*view.availableBytes), *view.availableBytes);
        }
        if (accelerator.name.empty()) {
            accelerator.name = view.name;
        }
        if (view.address) {
            accelerator.identity = "pci:" + toString(*view.address);
        } else if (view.uuid && accelerator.identity.empty()) {
            accelerator.identity = "uuid:";
            for (const std::uint8_t byte : *view.uuid) {
                accelerator.identity += std::format("{:02x}", byte);
            }
        }
    }

    // What is neither merged nor told apart may be the same card.
    for (std::size_t i = 0; i < views.size(); ++i) {
        for (std::size_t j = i + 1; j < views.size(); ++j) {
            const std::size_t first = acceleratorOfView[i];
            const std::size_t second = acceleratorOfView[j];
            if (first == second) {
                continue;
            }
            bool separated = false;
            for (const std::size_t a : inventory.accelerators[first].views) {
                for (const std::size_t b : inventory.accelerators[second].views) {
                    separated = separated || compare(views[a], views[b]) == Evidence::Different;
                }
            }
            if (!separated && !std::ranges::contains(inventory.accelerators[first].mayBeSameAs, second)) {
                inventory.accelerators[first].mayBeSameAs.push_back(second);
                inventory.accelerators[second].mayBeSameAs.push_back(first);
            }
        }
    }

    for (Accelerator& accelerator : inventory.accelerators) {
        if (accelerator.kind == AdapterKind::Integrated || accelerator.kind == AdapterKind::Software) {
            accelerator.domain = hostDomain;
            continue;
        }
        accelerator.domain = DomainId{static_cast<std::uint32_t>(inventory.domains.size())};
        inventory.domains.push_back({.id = accelerator.domain,
                                     .kind = DomainKind::Card,
                                     .name = accelerator.name,
                                     .bytes = accelerator.memoryBytes});
    }
    return inventory;
}

} // namespace worldbolt::compute
