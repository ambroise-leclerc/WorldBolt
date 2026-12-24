// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the text of `worldbolt --probe` and for the choice of what computes a model.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.machine;
import worldbolt.app.probe;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.compute.backend;
import worldbolt.sources;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;

const speclab::Register sizes{"Sizes are written in binary units", "app,unit", [] {
    return speclab::Test("APP-PROBE-001")
        .Then("whole values have no decimal, others one, and values of 100 or more none", [] {
            Assertions::assertEqual("512 B", formatBytes(512.0));
            Assertions::assertEqual("4 KiB", formatBytes(4096.0));
            Assertions::assertEqual("1.5 KiB", formatBytes(1536.0));
            Assertions::assertEqual("64 MiB", formatBytes(64.0 * 1024 * 1024));
            Assertions::assertEqual("11.9 GiB", formatBytes(11.9 * 1024 * 1024 * 1024));
            Assertions::assertEqual("357 GiB", formatBytes(357.4 * 1024 * 1024 * 1024));
        })
        .Execute();
}};

const speclab::Register unknownIsSaid{"A size that was asked and not measured is reported as unknown", "app,unit", [] {
    return speclab::Test("APP-PROBE-002")
        .Then("the link's text lists its measures, names the missing size and warns when bytes differ", [] {
            compute::Link link{.from = "host", .to = "host", .parallelTransfers = 2, .verified = true, .measures = {}};
            link.measures.push_back({.transferBytes = 8ULL << 20, .passes = 3, .medianSeconds = 1.0, .percentile95Seconds = 2.0});
            const std::array<std::uint64_t, 2> asked{4ULL << 20, 64ULL << 20};
            std::string text;
            describeLink(text, link, asked);
            Assertions::require(text.contains("host -> host, 2 transfers at a time, combined throughput, at rest, bytes verified"),
                                "unexpected heading: {}", text);
            Assertions::require(text.contains("4 MiB per transfer") && text.contains("median      8 MiB/s") &&
                                    text.contains("95th percentile      4 MiB/s"),
                                "unexpected measure: {}", text);
            Assertions::require(text.contains("not measured, so unknown: 64 MiB"), "the missing size must be named: {}", text);

            link.verified = false;
            std::string warning;
            describeLink(warning, link, asked);
            Assertions::require(warning.contains("BYTES DIFFER"), "a link whose bytes differ must say so: {}", warning);
        })
        .Execute();
}};

const speclab::Register backendChoice{"The backend asked for is the one that computes, and the fastest falls back to the reference", "app,unit", [] {
    return speclab::Test("APP-ENGINE-001")
        .Then("the reference is always there; AVX2 is given or refused with a reason; the fastest is one of the two", [] {
            const auto reference = makeBackend(BackendKind::Reference);
            Assertions::require(reference.has_value(), "the reference backend always exists");
            Assertions::assertEqual("reference", (*reference)->name());
            Assertions::assertEqual("reference backend, float32, host memory", describeEngine(**reference));

            const auto avx2 = makeBackend(BackendKind::Avx2);
            const auto fastest = makeBackend(BackendKind::Fastest);
            Assertions::require(fastest.has_value(), "there is always a fastest backend");
            if (avx2) {
                Assertions::assertEqual("AVX2", (*avx2)->name());
                Assertions::assertEqual("AVX2", (*fastest)->name());
            } else {
                Assertions::require(avx2.error().code == ErrorCode::Unsupported && !avx2.error().message.empty(),
                                    "a machine without AVX2 says why");
                Assertions::assertEqual("reference", (*fastest)->name());
            }
        })
        .Execute();
}};

const speclab::Register cardChoice{"The Vulkan backend computes on the accelerator named, or on the first card a driver shows", "app,unit", [] {
    return speclab::Test("APP-ENGINE-003")
        .Then("a machine without Vulkan, an accelerator that does not exist and one no Vulkan driver shows are refused with the reason", [] {
            using namespace worldbolt::compute;
            // A recorded machine: a card two drivers show, the processor's own adapter, and a card only the kernel shows.
            Machine machine;
            const AdapterView software{.source = ViewSource::Vulkan, .driver = "llvmpipe", .name = "llvmpipe", .kind = AdapterKind::Software};
            const AdapterView card{.source = ViewSource::Vulkan, .driver = "radv", .name = "Recorded card", .kind = AdapterKind::Discrete,
                                   .address = PciAddress{.bus = 0x0b}};
            const AdapterView cardByKernel{.source = ViewSource::OperatingSystem, .driver = "amdgpu", .name = "0b:00.0", .kind = AdapterKind::Discrete,
                                           .address = PciAddress{.bus = 0x0b}};
            const AdapterView otherCard{.source = ViewSource::OperatingSystem, .driver = "nouveau", .name = "0c:00.0", .kind = AdapterKind::Discrete,
                                        .address = PciAddress{.bus = 0x0c}};
            machine.views = {software, card, cardByKernel, otherCard};
            machine.vulkanAdapters = 2;
            machine.inventory = catalogue({}, {}, machine.views);
            Assertions::require(machine.inventory.accelerators.size() == 3, "three accelerators");
            Assertions::assertTrue(machine.vulkanAdapterOf(0) == std::size_t{0} && machine.vulkanAdapterOf(1) == std::size_t{1},
                                   "each accelerator a Vulkan driver shows knows its adapter");
            Assertions::assertTrue(!machine.vulkanAdapterOf(2) && !machine.vulkanAdapterOf(9), "the others have none");
            Assertions::assertTrue(machine.firstVulkanAccelerator() == std::size_t{1}, "the card comes before the processor's own adapter");

            const auto absent = makeVulkanBackend(machine, 9);
            Assertions::require(!absent.has_value() && absent.error().code == ErrorCode::InvalidArgument, "there is no accelerator 9");
            const auto unseen = makeVulkanBackend(machine, 2);
            Assertions::require(!unseen.has_value() && unseen.error().code == ErrorCode::Unsupported && unseen.error().message.contains("2"),
                                "a card no Vulkan driver shows cannot compute: {}", unseen.error().message);

            Machine softwareOnly;
            softwareOnly.views = {software};
            softwareOnly.vulkanAdapters = 1;
            softwareOnly.inventory = catalogue({}, {}, softwareOnly.views);
            Assertions::assertTrue(softwareOnly.firstVulkanAccelerator() == std::size_t{0}, "without a card, the processor's own adapter");

            Machine without;
            without.vulkanNote = "recorded reason";
            const auto refused = makeVulkanBackend(without, {});
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Unsupported, "no Vulkan, no Vulkan backend");
            Assertions::assertEqual("recorded reason", refused.error().message);
            Assertions::assertTrue(!Machine{}.firstVulkanAccelerator(), "a machine with no accelerator has no first one");

            // On this machine: the backend, or the reason. A card computes in its own memory.
            const auto here = makeBackend(BackendKind::Vulkan);
            if (here) {
                Assertions::assertEqual("Vulkan", (*here)->name());
                const std::string described = describeEngine(**here);
                Assertions::require(described.starts_with("Vulkan backend on ") &&
                                        (described.ends_with(", float32, card memory") || described.ends_with(", float32, host memory")),
                                    "the engine names its adapter, its precision and its memory: {}", described);
            } else {
                Assertions::require(here.error().code == ErrorCode::Unsupported && !here.error().message.empty(),
                                    "a machine that cannot compute with Vulkan says why");
            }
        })
        .Execute();
}};

const speclab::Register sourceChoice{"The source asked for is the one that is opened", "app,integration", [] {
    return speclab::Test("APP-ENGINE-002")
        .Then("the synthetic source is described as synthetic, and a volume or a recording that cannot be opened gives its error", [] {
            Options options;
            options.geometry = {16, 16};
            const auto synthetic = makeSource(options);
            Assertions::require(synthetic.has_value(), "the synthetic source must open");
            Assertions::assertTrue((*synthetic)->description().origin == Provenance::Synthetic, "synthetic data");

            options.source = SourceKind::Nifti;
            options.input = "/nonexistent/worldbolt/volume.nii";
            const auto volume = makeSource(options);
            Assertions::require(!volume.has_value() && volume.error().code == ErrorCode::Io, "a missing volume is an input/output error");
            options.source = SourceKind::Replay;
            const auto recording = makeSource(options);
            Assertions::require(!recording.has_value() && recording.error().code == ErrorCode::Io, "and so is a missing recording");
        })
        .Execute();
}};

const speclab::Register acceleratorsAreDescribed{"Each accelerator is shown with its views and what is not known of it", "app,unit", [] {
    return speclab::Test("APP-PROBE-004")
        .Then("the text names the views of a card, writes unknown for what no view gave, and says which may be the same card", [] {
            using namespace worldbolt::compute;
            AdapterView driver;
            driver.driver = "radv";
            driver.driverInfo = "Mesa 26.2.4";
            driver.name = "Recorded card";
            driver.kind = AdapterKind::Discrete;
            driver.address = PciAddress{.bus = 0x0b};
            driver.memoryBytes = 32ULL << 30;
            driver.availableBytes = 28ULL << 30;
            AdapterView kernel;
            kernel.source = ViewSource::OperatingSystem;
            kernel.driver = "amdgpu";
            kernel.address = driver.address;
            AdapterView first;
            first.driver = "driver-a";
            first.name = "Unidentified";
            AdapterView second = first;
            second.driver = "driver-b";
            const std::vector<AdapterView> views{driver, kernel, first, second};
            const Inventory inventory = catalogue({}, {.totalBytes = 64ULL << 30}, views);

            std::string text;
            describeAccelerators(text, inventory, views);
            Assertions::require(text.contains("0: Recorded card (discrete card)"), "the card is named: {}", text);
            Assertions::require(text.contains("identity pci:0000:0b:00.0, memory 32 GiB, 28 GiB available to this program, domain 1 (its own)"),
                                "its identity, memory and domain are given: {}", text);
            Assertions::require(text.contains("seen by Vulkan driver radv (Mesa 26.2.4)") && text.contains("seen by kernel driver amdgpu"),
                                "both views are listed: {}", text);
            Assertions::require(text.contains("1: Unidentified (kind unknown)") &&
                                    text.contains("identity unknown, memory unknown, available memory unknown"),
                                "what no view gave is unknown: {}", text);
            Assertions::require(text.contains("may be the same card as 2: the two are never used together"),
                                "uncertain views are flagged: {}", text);

            std::string none;
            describeAccelerators(none, catalogue({}, {.totalBytes = 1}, {}), {});
            Assertions::require(none.contains("none shown"), "an empty inventory says so: {}", none);
        })
        .Execute();
}};

const speclab::Register memoryIsNotStorage{"A file held in memory is not measured as storage", "app,integration", [] {
    return speclab::Test("APP-PROBE-003")
        .Then("for a file with no block device behind it, the link from storage is reported unknown, with the reason", [] {
            const std::filesystem::path shared{"/dev/shm"};
            if (!std::filesystem::is_directory(shared)) {
                return; // no memory file system on this machine: nothing to check
            }
            const std::filesystem::path file =
                shared / std::format("worldbolt-probe-{}", std::chrono::steady_clock::now().time_since_epoch().count());
            {
                std::ofstream out{file, std::ios::binary};
                out << std::string(64 * 1024, 'x');
            }
            std::string text;
            const auto described = describeStorage(text, file);
            std::filesystem::remove(file);
            Assertions::require(described.has_value(), "a file in memory must still be described");
            Assertions::require(text.contains("device unknown"), "no device is behind the file: {}", text);
            Assertions::require(text.contains("storage -> host: unknown (no block device is behind this file"),
                                "the link must be unknown and say why: {}", text);
            Assertions::require(!text.contains("per transfer"), "no figure may be given: {}", text);
        })
        .Execute();
}};

} // namespace
