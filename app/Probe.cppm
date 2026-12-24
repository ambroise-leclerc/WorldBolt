// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.probe
// Role: `worldbolt --probe`: the inventory of the machine and the links measured on it (ADR-012),
//       as text. What was not measured is said to be so; nothing is filled in.

export module worldbolt.app.probe;

import std;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.host;
import worldbolt.compute.vulkan;

export namespace worldbolt::app {

/// 1536 -> "1.5 KiB". Binary units, one decimal below 10 and none above 100.
[[nodiscard]] std::string formatBytes(double bytes) {
    static constexpr std::array<std::string_view, 5> units{"B", "KiB", "MiB", "GiB", "TiB"};
    std::size_t unit = 0;
    while (bytes >= 1024.0 && unit + 1 < units.size()) {
        bytes /= 1024.0;
        ++unit;
    }
    if (unit == 0 || bytes >= 100.0 || bytes == std::floor(bytes)) {
        return std::format("{:.0f} {}", bytes, units[unit]);
    }
    return std::format("{:.1f} {}", bytes, units[unit]);
}

/// The lines of one measured link, or of the reason it is unknown.
void describeLink(std::string& out, const compute::Link& link, std::span<const std::uint64_t> asked) {
    out += std::format("  {} -> {}, {}, at rest, {}\n", link.from, link.to,
                       link.parallelTransfers == 1
                           ? std::string{"one transfer at a time"}
                           : std::format("{} transfers at a time, combined throughput", link.parallelTransfers),
                       link.verified ? "bytes verified" : "BYTES DIFFER: do not trust these figures");
    for (const compute::LinkMeasure& measure : link.measures) {
        out += std::format("    {:>9} per transfer   median {:>10}/s   95th percentile {:>10}/s   ({} passes)\n",
                           formatBytes(static_cast<double>(measure.transferBytes) / link.parallelTransfers),
                           formatBytes(measure.medianBytesPerSecond()),
                           formatBytes(measure.percentile95BytesPerSecond()), measure.passes);
    }
    std::string missing;
    for (const std::uint64_t size : asked) {
        const bool measured = std::ranges::any_of(link.measures, [&](const compute::LinkMeasure& m) {
            return m.transferBytes == size * link.parallelTransfers;
        });
        if (!measured) {
            missing += (missing.empty() ? "" : ", ") + formatBytes(static_cast<double>(size));
        }
    }
    if (!missing.empty()) {
        out += std::format("    not measured, so unknown: {}\n", missing);
    }
}

/// The lines that describe the accelerators of an inventory: each with its views, what identifies
/// it, its memory and the memory domain it computes in.
void describeAccelerators(std::string& out, const compute::Inventory& inventory, std::span<const compute::AdapterView> views) {
    using namespace worldbolt::compute;
    if (inventory.accelerators.empty()) {
        out += "  none shown by the system or by a driver\n";
    }
    for (std::size_t i = 0; i < inventory.accelerators.size(); ++i) {
        const Accelerator& accelerator = inventory.accelerators[i];
        const std::string_view kind = accelerator.kind == AdapterKind::Discrete     ? "discrete card"
                                      : accelerator.kind == AdapterKind::Integrated ? "integrated"
                                      : accelerator.kind == AdapterKind::Software   ? "computed by the processor"
                                                                                    : "kind unknown";
        out += std::format("  {}: {} ({})\n", i, accelerator.name, kind);
        out += std::format("    identity {}, memory {}, {}, domain {}\n",
                           accelerator.identity.empty() ? "unknown" : accelerator.identity,
                           accelerator.memoryBytes ? formatBytes(static_cast<double>(*accelerator.memoryBytes)) : "unknown",
                           accelerator.availableBytes
                               ? std::format("{} available to this program", formatBytes(static_cast<double>(*accelerator.availableBytes)))
                               : "available memory unknown",
                           accelerator.domain == hostDomain ? std::string{"host (shared with the processor)"}
                                                            : std::format("{} (its own)", accelerator.domain.value));
        for (const std::size_t index : accelerator.views) {
            const AdapterView& view = views[index];
            out += std::format("    seen by {} {}{}\n",
                               view.source == ViewSource::Vulkan ? "Vulkan driver" : "kernel driver", view.driver,
                               view.driverInfo.empty() ? "" : " (" + view.driverInfo + ")");
        }
        for (const std::size_t other : accelerator.mayBeSameAs) {
            out += std::format("    may be the same card as {}: the two are never used together\n", other);
        }
    }
}

/// The lines that describe the storage of one file and, when it can be measured, the link from it
/// to host memory. The file is only read.
[[nodiscard]] Result<void> describeStorage(std::string& out, const std::filesystem::path& file) {
    using namespace worldbolt::compute;
    const auto storage = probeStorage(file);
    if (!storage) {
        return std::unexpected(storage.error());
    }
    out += std::format("storage of {}\n", storage->file.string());
    out += std::format("  file of {}, file system {}, device {}, {}\n",
                       formatBytes(static_cast<double>(storage->fileBytes)),
                       storage->fileSystem.empty() ? "unknown" : storage->fileSystem,
                       !storage->device ? std::string{"unknown"}
                       : storage->members.empty() ? *storage->device
                       : std::format("{} (made of {:n})", *storage->device, storage->members),
                       !storage->rotational ? "rotation unknown" : *storage->rotational ? "rotational" : "not rotational");
    const StorageReadOptions reads;
    // A file system held in memory accepts direct reads too: reading it would measure memory and
    // call it storage. Without a block device behind the file, the link stays unknown.
    const auto link = storage->device
                          ? measureStorageRead(file, reads)
                          : Result<Link>{fail(ErrorCode::Unsupported,
                                              "no block device is behind this file, so a read would not measure storage")};
    if (link) {
        describeLink(out, *link, reads.sizes);
    } else if (link.error().code == ErrorCode::Unsupported) {
        out += std::format("  storage -> host: unknown ({})\n", link.error().message);
    } else {
        return std::unexpected(link.error());
    }
    return {};
}

/// The text `worldbolt --probe` prints. `readFile`, when given, is a file whose storage is described
/// and read directly; it is only read.
[[nodiscard]] Result<std::string> probeReport(const std::filesystem::path& readFile) {
    using namespace worldbolt::compute;
    const auto memory = probeMemory();
    if (!memory) {
        return std::unexpected(memory.error());
    }
    // Vulkan's views first: an accelerator takes the name of its first view, and a driver names a
    // card better than the bus does.
    std::vector<AdapterView> views;
    std::string vulkanNote;
    if (const auto adapters = enumerateVulkanAdapters()) {
        for (const VulkanAdapterFacts& facts : *adapters) {
            views.push_back(viewOf(facts));
        }
    } else {
        vulkanNote = adapters.error().message;
    }
    const std::size_t vulkanViews = views.size(); // view i < vulkanViews is Vulkan's adapter i
    std::ranges::move(probeDisplayAdapters(), std::back_inserter(views));
    const Inventory inventory = catalogue(probeProcessor(), *memory, views);
    const Processor& processor = inventory.processor;

    std::string out;
    out += std::format("processor\n  {}\n", processor.name.empty() ? "name not given" : processor.name);
    out += std::format("  {} logical processors, {}, {}\n", processor.logicalProcessors,
                       processor.cores ? std::format("{} cores", *processor.cores) : "cores unknown",
                       processor.memoryNodes ? std::format("{} memory node(s)", *processor.memoryNodes)
                                             : "memory nodes unknown");
    if (!processor.caches.empty()) {
        out += "  caches seen by the first logical processor:";
        for (const Cache& cache : processor.caches) {
            out += std::format(" L{} {} {};", cache.level, cache.type, formatBytes(static_cast<double>(cache.bytes)));
        }
        out.back() = '\n';
    }
    out += "vector units\n";
    if (processor.vectorUnits.empty()) {
        out += "  none detected on this architecture\n";
    }
    for (const VectorUnit& unit : processor.vectorUnits) {
        std::string limits;
        const auto add = [&limits](bool present, std::string_view text) {
            if (present) {
                limits += (limits.empty() ? "" : ", ") + std::string{text};
            }
        };
        add(unit.fusedMultiplyAdd, "fused multiply-add");
        add(unit.halfPrecisionConversion, "16-bit float conversion");
        add(unit.halfPrecisionArithmetic, "16-bit float arithmetic");
        add(unit.int8DotProduct, "8-bit integer dot product");
        out += std::format("  {:<8} {} bits{}\n", unit.name, unit.bits, limits.empty() ? "" : ": " + limits);
    }
    out += "memory domains\n";
    for (const MemoryDomain& domain : inventory.domains) {
        out += std::format("  {}: {}", domain.name,
                           domain.bytes ? formatBytes(static_cast<double>(*domain.bytes)) : "size unknown");
        if (domain.id == hostDomain) {
            out += inventory.memory.availableBytes
                       ? std::format(", {} available", formatBytes(static_cast<double>(*inventory.memory.availableBytes)))
                       : ", available memory unknown";
        }
        out += '\n';
    }
    out += "accelerators\n";
    describeAccelerators(out, inventory, views);
    if (!vulkanNote.empty()) {
        out += std::format("  Vulkan drivers were not asked: {}\n", vulkanNote);
    }

    out += "links\n";
    HostCopyOptions one;
    one.memoryBudget = std::min<std::uint64_t>(inventory.memory.availableBytes.value_or(memory->totalBytes) / 8, 1ULL << 30);
    const auto single = measureHostCopy(one);
    if (!single) {
        return std::unexpected(single.error());
    }
    describeLink(out, *single, one.sizes);
    if (processor.logicalProcessors > 1) {
        HostCopyOptions all = one;
        all.threads = processor.logicalProcessors;
        const auto together = measureHostCopy(all);
        if (!together) {
            return std::unexpected(together.error());
        }
        describeLink(out, *together, all.sizes);
    }

    // Between host memory and each card a Vulkan driver shows. A software adapter computes in host
    // memory: there is no link to measure.
    for (std::size_t i = 0; i < inventory.accelerators.size(); ++i) {
        const Accelerator& accelerator = inventory.accelerators[i];
        const auto vulkanView = std::ranges::find_if(accelerator.views, [&](std::size_t v) { return v < vulkanViews; });
        if (accelerator.kind == AdapterKind::Software) {
            continue;
        }
        if (vulkanView == accelerator.views.end()) {
            out += std::format("  host <-> accelerator {}: unknown (no Vulkan driver shows this card)\n", i);
            continue;
        }
        const CardLinkOptions transfers;
        auto links = measureCardLinks(*vulkanView, transfers);
        if (!links) {
            out += std::format("  host <-> accelerator {}: unknown ({})\n", i, links.error().message);
            continue;
        }
        links->toCard.to = links->fromCard.from = std::format("accelerator {}", i);
        describeLink(out, links->toCard, transfers.sizes);
        describeLink(out, links->fromCard, transfers.sizes);
    }

    if (!readFile.empty()) {
        if (const auto described = describeStorage(out, readFile); !described) {
            return std::unexpected(described.error());
        }
    }
    return out;
}

} // namespace worldbolt::app
