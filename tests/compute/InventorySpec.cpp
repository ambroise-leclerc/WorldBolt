// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for worldbolt.compute.inventory: which vector units a set of features gives,
//       and how the views of adapters are grouped into accelerators and memory domains. Every
//       case is a recorded set of values: no machine is probed.

import std;
import speclab;
import worldbolt.compute.inventory;

namespace {

using namespace worldbolt::compute;
using speclab::core::Assertions;

constexpr std::uint64_t gibibyte = 1ULL << 30;

AdapterView view(std::string driver, std::string name, std::uint32_t vendor, std::uint32_t device, AdapterKind kind,
                 std::optional<std::uint64_t> memory) {
    AdapterView v;
    v.driver = std::move(driver);
    v.name = std::move(name);
    v.vendorId = vendor;
    v.deviceId = device;
    v.kind = kind;
    v.memoryBytes = memory;
    return v;
}

Inventory group(std::initializer_list<AdapterView> views) {
    return catalogue(Processor{}, HostMemory{.totalBytes = 64 * gibibyte, .availableBytes = 48 * gibibyte},
                     std::vector<AdapterView>{views});
}

const speclab::Register baselineUnits{"A processor without wide registers has only its baseline vector unit", "compute,unit", [] {
    return speclab::Test("CMP-VEC-001")
        .Then("SSE2 alone gives one 128-bit unit, and no feature at all gives none", [] {
            const auto units = vectorUnits({.sse2 = true});
            Assertions::assertEqual(1, units.size());
            Assertions::assertTrue(units[0] == VectorUnit{.name = "SSE2", .bits = 128}, "SSE2, 128 bits, no extra");
            Assertions::assertTrue(vectorUnits({}).empty(), "nothing detected, nothing listed");
        })
        .Execute();
}};

const speclab::Register avx2NeedsTheSystem{"AVX2 is usable only when the system saves the 256-bit registers", "compute,unit", [] {
    return speclab::Test("CMP-VEC-002")
        .Then("the unit appears with its limits when saved, and is absent when the system does not save them", [] {
            X86Features features{.sse2 = true, .avx = true, .avx2 = true, .fma = true, .f16c = true};
            Assertions::assertEqual(1, vectorUnits(features).size());
            features.systemSaves256 = true;
            const auto units = vectorUnits(features);
            Assertions::require(units.size() == 2, "SSE2 and AVX2 are expected, got {} units", units.size());
            Assertions::assertTrue(units[1] == VectorUnit{.name = "AVX2", .bits = 256, .fusedMultiplyAdd = true,
                                                          .halfPrecisionConversion = true},
                                   "AVX2 with fused multiply-add and 16-bit conversion, without integer dot product");
            features.avxVnni = true;
            features.fma = false;
            const auto other = vectorUnits(features);
            Assertions::assertTrue(other[1].int8DotProduct && !other[1].fusedMultiplyAdd, "each limit follows its own feature");
            features.avx2 = false;
            Assertions::assertEqual(1, vectorUnits(features).size());
        })
        .Execute();
}};

const speclab::Register avx512NeedsTheSystem{"AVX-512 is usable only when the system saves the 512-bit registers", "compute,unit", [] {
    return speclab::Test("CMP-VEC-003")
        .Then("a processor that has it is listed without it until the system saves its registers", [] {
            X86Features features{.sse2 = true, .avx = true, .avx2 = true, .avx512f = true, .systemSaves256 = true};
            Assertions::assertEqual(2, vectorUnits(features).size());
            features.systemSaves512 = true;
            const auto units = vectorUnits(features);
            Assertions::require(units.size() == 3, "SSE2, AVX2 and AVX-512 are expected, got {} units", units.size());
            Assertions::assertEqual("AVX-512", units[2].name);
            Assertions::assertEqual(512, units[2].bits);
            Assertions::assertTrue(units[2].halfPrecisionConversion && !units[2].halfPrecisionArithmetic &&
                                       !units[2].int8DotProduct,
                                   "conversion comes with the base; arithmetic and dot product do not");
            features.avx512Fp16 = true;
            features.avx512Vnni = true;
            const auto extended = vectorUnits(features);
            Assertions::assertTrue(extended[2].halfPrecisionArithmetic && extended[2].int8DotProduct, "both extensions");
            Assertions::assertTrue(std::ranges::is_sorted(extended, {}, &VectorUnit::bits), "narrowest first");
        })
        .Execute();
}};

const speclab::Register hostAlone{"A machine with no adapter has one memory domain, the host", "compute,unit", [] {
    return speclab::Test("CMP-CAT-001")
        .Then("the host domain is domain 0 with the total memory, and there is no accelerator", [] {
            const Inventory inventory = group({});
            Assertions::assertEqual(1, inventory.domains.size());
            Assertions::assertTrue(inventory.domains[0].id == hostDomain && inventory.domains[0].kind == DomainKind::Host,
                                   "domain 0 is the host");
            Assertions::assertTrue(inventory.domains[0].bytes == 64 * gibibyte, "its size is the total host memory");
            Assertions::assertTrue(inventory.accelerators.empty(), "no accelerator");
        })
        .Execute();
}};

const speclab::Register oneCardTwoDrivers{"A card shown by two drivers is one accelerator, and its memory is not counted twice", "compute,unit", [] {
    return speclab::Test("CMP-CAT-002")
        .Then("the same bus address merges the views; the memory is the largest announced", [] {
            AdapterView open = view("radv", "Radeon (open driver)", 0x1002, 0x7551, AdapterKind::Discrete, 31 * gibibyte);
            AdapterView vendor = view("amdvlk", "Radeon (vendor driver)", 0x1002, 0x7551, AdapterKind::Discrete, 32 * gibibyte);
            open.address = vendor.address = PciAddress{.domain = 0, .bus = 0x0b, .device = 0, .function = 0};
            const Inventory inventory = group({open, vendor});
            Assertions::require(inventory.accelerators.size() == 1, "one card, not {}", inventory.accelerators.size());
            const Accelerator& card = inventory.accelerators[0];
            Assertions::assertTrue(card.views == std::vector<std::size_t>{0, 1}, "both views belong to it");
            Assertions::assertTrue(card.memoryBytes == 32 * gibibyte, "32 GiB, neither 31 nor 63");
            Assertions::assertEqual("pci:0000:0b:00.0", card.identity);
            Assertions::assertEqual(2, inventory.domains.size());
            Assertions::assertTrue(inventory.domains[1].kind == DomainKind::Card && inventory.domains[1].bytes == 32 * gibibyte &&
                                       card.domain == inventory.domains[1].id,
                                   "the card has its own domain of 32 GiB");
        })
        .Execute();
}};

const speclab::Register twoIdenticalCards{"Two identical cards are two accelerators", "compute,unit", [] {
    return speclab::Test("CMP-CAT-003")
        .Then("different bus addresses separate them, and so does one driver showing two adapters", [] {
            AdapterView first = view("radv", "Radeon", 0x1002, 0x7551, AdapterKind::Discrete, 32 * gibibyte);
            AdapterView second = first;
            first.address = PciAddress{.bus = 0x0b};
            second.address = PciAddress{.bus = 0x0c};
            const Inventory addressed = group({first, second});
            Assertions::require(addressed.accelerators.size() == 2, "two cards, not {}", addressed.accelerators.size());
            Assertions::assertTrue(addressed.accelerators[0].domain != addressed.accelerators[1].domain, "two domains");
            Assertions::assertEqual(3, addressed.domains.size());
            Assertions::assertTrue(addressed.usableTogether(0, 1), "two cards can be used together");

            first.address.reset();
            second.address.reset();
            const Inventory unaddressed = group({first, second});
            Assertions::require(unaddressed.accelerators.size() == 2, "one driver shows each adapter once");
            Assertions::assertTrue(unaddressed.usableTogether(0, 1), "they are known to be two");
        })
        .Execute();
}};

const speclab::Register sharedIdentifier{"Without a bus address, an identifier merges views only across two drivers", "compute,unit", [] {
    return speclab::Test("CMP-CAT-004")
        .Then("two drivers giving one identifier show one card; one driver giving it twice shows two", [] {
            std::array<std::uint8_t, 16> identifier{};
            identifier[0] = 0xAB;
            identifier[15] = 0x01;
            AdapterView first = view("driver-a", "Card", 0x10DE, 0x2684, AdapterKind::Discrete, 24 * gibibyte);
            AdapterView second = view("driver-b", "Card", 0x10DE, 0x2684, AdapterKind::Discrete, 24 * gibibyte);
            first.uuid = second.uuid = identifier;
            const Inventory merged = group({first, second});
            Assertions::require(merged.accelerators.size() == 1, "one card, not {}", merged.accelerators.size());
            Assertions::assertEqual("uuid:ab000000000000000000000000000001", merged.accelerators[0].identity);

            second.driver = "driver-a";
            const Inventory separate = group({first, second});
            Assertions::assertEqual(2, separate.accelerators.size());
        })
        .Execute();
}};

const speclab::Register uncertainViews{"Views that nothing merges and nothing separates are never used together", "compute,unit", [] {
    return speclab::Test("CMP-CAT-005")
        .Then("they stay two accelerators marked as maybe the same; another vendor is a different card", [] {
            const AdapterView first = view("driver-a", "Card", 0x1002, 0x7551, AdapterKind::Discrete, 32 * gibibyte);
            const AdapterView second = view("driver-b", "Card", 0x1002, 0x7551, AdapterKind::Discrete, 32 * gibibyte);
            const AdapterView other = view("driver-c", "Other card", 0x10DE, 0x2684, AdapterKind::Discrete, 24 * gibibyte);
            const Inventory inventory = group({first, second, other});
            Assertions::require(inventory.accelerators.size() == 3, "three accelerators, not {}", inventory.accelerators.size());
            Assertions::assertTrue(inventory.accelerators[0].mayBeSameAs == std::vector<std::size_t>{1}, "0 may be 1");
            Assertions::assertTrue(inventory.accelerators[1].mayBeSameAs == std::vector<std::size_t>{0}, "1 may be 0");
            Assertions::assertTrue(inventory.accelerators[2].mayBeSameAs.empty(), "another vendor is another card");
            Assertions::assertTrue(!inventory.usableTogether(0, 1), "never used together");
            Assertions::assertTrue(inventory.usableTogether(0, 2) && inventory.usableTogether(1, 2), "the third is distinct");
            Assertions::assertTrue(!inventory.usableTogether(2, 2), "an accelerator is not used with itself");
        })
        .Execute();
}};

const speclab::Register integratedAndDiscrete{"An integrated adapter draws from host memory, a discrete card does not", "compute,unit", [] {
    return speclab::Test("CMP-CAT-006")
        .Then("the integrated adapter is in the host domain; the card keeps a domain of its own beside it", [] {
            AdapterView integrated = view("radv", "Integrated graphics", 0x1002, 0x1586, AdapterKind::Integrated, 8 * gibibyte);
            AdapterView card = view("radv", "Radeon", 0x1002, 0x7551, AdapterKind::Discrete, 32 * gibibyte);
            integrated.address = PciAddress{.bus = 0x30};
            card.address = PciAddress{.bus = 0x0b};
            const Inventory inventory = group({integrated, card});
            Assertions::require(inventory.accelerators.size() == 2, "two accelerators");
            Assertions::assertTrue(inventory.accelerators[0].domain == hostDomain, "the integrated adapter shares the host domain");
            Assertions::assertTrue(inventory.accelerators[1].domain != hostDomain, "the card does not become unified");
            Assertions::assertEqual(2, inventory.domains.size());
            Assertions::assertTrue(inventory.domains[0].bytes == 64 * gibibyte, "the host domain is not enlarged by the adapter");
        })
        .Execute();
}};

const speclab::Register unifiedMemory{"A unified-memory machine has one domain that its executors share", "compute,unit", [] {
    return speclab::Test("CMP-CAT-007")
        .Then("an integrated adapter and a software adapter add no domain", [] {
            const AdapterView integrated = view("metal", "Integrated graphics", 0x106B, 0, AdapterKind::Integrated, 16 * gibibyte);
            const AdapterView software = view("llvmpipe", "Software rasteriser", 0x10005, 0, AdapterKind::Software, std::nullopt);
            const Inventory inventory = group({integrated, software});
            Assertions::assertEqual(2, inventory.accelerators.size());
            Assertions::assertEqual(1, inventory.domains.size());
            Assertions::assertTrue(std::ranges::all_of(inventory.accelerators, [](const Accelerator& a) { return a.domain == hostDomain; }),
                                   "every executor draws from the host domain");
        })
        .Execute();
}};

const speclab::Register unknownStaysUnknown{"A memory size that no view gives stays unknown", "compute,unit", [] {
    return speclab::Test("CMP-CAT-008")
        .Then("the accelerator and its domain have no size, and one known view is enough to give one", [] {
            AdapterView silent = view("driver-a", "Card", 0x1002, 0x7551, AdapterKind::Discrete, std::nullopt);
            silent.address = PciAddress{.bus = 0x0b};
            const Inventory unknown = group({silent});
            Assertions::assertTrue(!unknown.accelerators[0].memoryBytes.has_value(), "no size is invented");
            Assertions::assertTrue(!unknown.domains[1].bytes.has_value(), "the domain has no size either");

            AdapterView telling = view("driver-b", "Card", 0x1002, 0x7551, AdapterKind::Discrete, 32 * gibibyte);
            telling.address = silent.address;
            const Inventory known = group({silent, telling});
            Assertions::assertTrue(known.accelerators[0].memoryBytes == 32 * gibibyte, "the view that knows is believed");
        })
        .Execute();
}};

const speclab::Register kernelAndDriver{"The kernel's view and a driver's view of one card complete each other", "compute,unit", [] {
    return speclab::Test("CMP-CAT-009")
        .Then("the accelerator takes its name and kind from the driver, its address from both, and the smallest budget", [] {
            AdapterView driver = view("radv", "Radeon (driver's name)", 0x1002, 0x7551, AdapterKind::Discrete, 32 * gibibyte);
            driver.availableBytes = 28 * gibibyte;
            driver.address = PciAddress{.bus = 0x0b};
            AdapterView kernel = view("amdgpu", "display adapter 1002:7551", 0x1002, 0x7551, AdapterKind::Unknown, 32 * gibibyte);
            kernel.source = ViewSource::OperatingSystem;
            kernel.address = driver.address;
            AdapterView second = driver;
            second.driver = "other";
            second.availableBytes = 30 * gibibyte;

            const Inventory inventory = group({driver, kernel, second});
            Assertions::require(inventory.accelerators.size() == 1, "one card, not {}", inventory.accelerators.size());
            const Accelerator& card = inventory.accelerators[0];
            Assertions::assertEqual("Radeon (driver's name)", card.name);
            Assertions::assertTrue(card.kind == AdapterKind::Discrete, "the kernel does not say the kind; the driver does");
            Assertions::assertTrue(card.availableBytes == 28 * gibibyte, "the smallest budget announced");
            Assertions::assertEqual(3, card.views.size());

            const Inventory kernelFirst = group({kernel, driver});
            Assertions::assertTrue(kernelFirst.accelerators[0].kind == AdapterKind::Discrete, "whatever the order of the views");
            Assertions::assertTrue(kernelFirst.accelerators[0].domain != hostDomain, "and the card keeps its own domain");
        })
        .Execute();
}};

} // namespace
