// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.probe
// Role: `worldbolt --probe`: the inventory of the machine and the links measured on it (ADR-012),
//       as text. What was not measured is said to be so; nothing is filled in.

export module worldbolt.app.probe;

import std;
import worldbolt.core;
import worldbolt.terms;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.host;
import worldbolt.compute.vulkan;
import worldbolt.compute.machine;
import worldbolt.compute.lanes;
import worldbolt.compute.safetensors;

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
    out += std::format("  {} -> {}, {}, {}, {}\n", link.from, link.to,
                       link.parallelTransfers == 1
                           ? std::string{"one transfer at a time"}
                           : std::format("{} transfers at a time, combined throughput", link.parallelTransfers),
                       link.load == compute::Load::AtRest ? std::string{"at rest"} : std::format("while {} other threads compute", link.busyThreads),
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

/// The lines that compare the read lanes on one file (ADR-012): the start of the file is read once
/// through each, timed, and what the direct lane brings is compared with what the mapping brings.
/// The file is only read. One reading is one moment: the figures are not a property of the disk.
void describeLanes(std::string& out, const std::filesystem::path& file, std::uint64_t limitBytes = 256ULL << 20) {
    using namespace worldbolt::compute;
    struct Reading {
        AlignedBytes bytes;
        double seconds{0.0};
    };
    const auto read = [&](ReadLane& lane, std::size_t inFlight) -> Result<Reading> {
        const auto before = std::chrono::steady_clock::now();
        auto bytes = readThrough(lane, {.chunkBytes = 8ULL << 20, .inFlight = inFlight, .limitBytes = limitBytes});
        if (!bytes) {
            return std::unexpected(bytes.error());
        }
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - before;
        return Reading{.bytes = std::move(*bytes), .seconds = elapsed.count()};
    };
    const auto line = [&](std::string_view label, const Reading& reading, std::string_view note) {
        out += std::format("  {:<44} {:>10}/s   {}\n", label,
                           reading.seconds > 0.0 ? formatBytes(static_cast<double>(reading.bytes.size()) / reading.seconds) : "unknown", note);
    };
    auto mapping = MappedLane::open(file);
    if (!mapping) {
        out += std::format("lanes: unknown ({})\n", mapping.error().message);
        return;
    }
    const std::uint64_t portion = std::min((*mapping)->fileBytes(), limitBytes);
    out += std::format("lanes, each reading {} of the file once\n", (*mapping)->fileBytes() <= limitBytes
                                                                         ? std::string{"the whole"}
                                                                         : "the first " + formatBytes(static_cast<double>(portion)));
    const auto reference = read(**mapping, 1);
    if (!reference) {
        out += std::format("  mapping lane: unknown ({})\n", reference.error().message);
        return;
    }
    line("mapping lane", *reference, "through the page cache: what was read before comes from memory");
    for (const std::uint32_t threads : {1U, 4U}) {
        const std::string label = threads == 1 ? std::string{"direct lane, one read of 8 MiB at a time"}
                                               : std::format("direct lane, {} reads of 8 MiB at a time", threads);
        auto direct = DirectLane::open(file, threads);
        if (!direct) {
            out += std::format("  {}: unknown ({})\n", label, direct.error().message);
            continue;
        }
        const auto reading = read(**direct, threads);
        if (!reading) {
            out += std::format("  {}: unknown ({})\n", label, reading.error().message);
            continue;
        }
        line(label, *reading,
             std::ranges::equal(reading->bytes.bytes(), reference->bytes.bytes()) ? "the bytes of the mapping lane"
                                                                                  : "BYTES DIFFER from the mapping lane's: do not trust this lane");
    }
}

/// The text `worldbolt --weights-info FILE` prints: what a safetensors file says of itself, read
/// from its header alone through the mapping of the file, however large the file is. It says what
/// the engine reads of it; it does not say that a model of the workshop can be assembled from it.
[[nodiscard]] Result<std::string> weightsReport(const std::filesystem::path& file, std::size_t tensorsShown = 24) {
    using namespace worldbolt::compute;
    const auto lane = MappedLane::open(file);
    if (!lane) {
        return std::unexpected(lane.error());
    }
    const auto description = describeSafetensors(**lane);
    if (!description) {
        return fail(description.error().code, std::format("'{}': {}", file.string(), description.error().message));
    }
    struct Total {
        std::uint64_t tensors{0};
        std::uint64_t elements{0};
        std::uint64_t bytes{0};
        bool readable{false};
    };
    std::map<std::string, Total> byType;
    Total readable;
    Total all;
    for (const TensorDescription& tensor : description->tensors) {
        Total& total = byType[tensor.elementType];
        total.readable = tensor.readable;
        for (Total* sum : {&total, &all, tensor.readable ? &readable : nullptr}) {
            if (sum != nullptr) {
                ++sum->tensors;
                sum->elements += tensor.elements;
                sum->bytes += tensor.bytes;
            }
        }
    }
    std::string out = std::format("file        {}\n", file.string());
    out += std::format("size        {}, of which {} of header\n", formatBytes(static_cast<double>(description->fileBytes)),
                       formatBytes(static_cast<double>(description->headerBytes)));
    out += std::format("tensors     {}, holding {} numbers\n", all.tensors, all.elements);
    for (const auto& [type, total] : byType) {
        out += std::format("  {:<5} {:>6} tensors  {:>14} numbers  {:>9}  {}\n", type, total.tensors, total.elements,
                           formatBytes(static_cast<double>(total.bytes)),
                           !total.readable ? "not read by the engine"
                           : type == "F32" ? "read by the engine as they are"
                                           : "read by the engine, widened to 32-bit floats");
    }
    out += std::format("engine      reads {} of {} tensors, {} numbers: {} once in memory as 32-bit floats\n", readable.tensors, all.tensors,
                       readable.elements, formatBytes(static_cast<double>(readable.elements) * 4.0));
    // The terms before the rest of the metadata, and whole. A file whose terms cannot be told is still described: this is how its user finds out.
    const auto terms = termsOf(description->metadata);
    out += terms ? describeTerms(*terms) + "\n" : std::format("licence     {}: no command uses these weights\n", terms.error().message);
    if (!description->metadata.empty()) {
        out += "metadata\n";
        for (const auto& [key, text] : description->metadata) {
            out += std::format("  {}: {}\n", key, text.size() <= 100 ? text : text.substr(0, 97) + "...");
        }
    }
    const std::size_t shown = std::min(tensorsShown, description->tensors.size());
    out += shown < description->tensors.size() ? std::format("first {} tensors, by name\n", shown) : std::string{"tensors, by name\n"};
    for (std::size_t i = 0; i < shown; ++i) {
        const TensorDescription& tensor = description->tensors[i];
        out += std::format("  {:<56} {:<5} {:<22} {:>9}\n", tensor.name, tensor.elementType, std::format("{}", tensor.shape),
                           formatBytes(static_cast<double>(tensor.bytes)));
    }
    return out;
}

/// The text `worldbolt --probe` prints. `readFile`, when given, is a file whose storage is described
/// and read directly; it is only read. With `underLoad`, each link between memories is measured a
/// second time while every other logical processor computes a load of the workshop's own.
[[nodiscard]] Result<std::string> probeReport(const std::filesystem::path& readFile, bool underLoad = false) {
    using namespace worldbolt::compute;
    const auto machine = surveyMachine();
    if (!machine) {
        return std::unexpected(machine.error());
    }
    const Inventory& inventory = machine->inventory;
    const std::vector<AdapterView>& views = machine->views;
    const std::string& vulkanNote = machine->vulkanNote;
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
    one.memoryBudget =
        std::min<std::uint64_t>(inventory.memory.availableBytes.value_or(inventory.memory.totalBytes) / 8, 1ULL << 30);
    const auto single = measureHostCopy(one);
    if (!single) {
        return std::unexpected(single.error());
    }
    describeLink(out, *single, one.sizes);
    // Under load: every logical processor but the one that copies computes.
    const std::uint32_t others = processor.logicalProcessors > 1 ? processor.logicalProcessors - 1 : 0;
    const bool loaded = underLoad && others > 0;
    std::string noLoad; // why the machine could not be loaded, when it could not
    if (loaded) {
        if (const auto busy = Busy::start(others); busy) {
            auto busied = measureHostCopy(one);
            if (!busied) {
                return std::unexpected(busied.error());
            }
            (*busy)->mark(*busied);
            describeLink(out, *busied, one.sizes);
        } else {
            noLoad = busy.error().message;
            out += std::format("  host -> host, while {} other threads compute: unknown ({})\n", others, noLoad);
        }
    }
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
        const auto vulkanView = machine->vulkanAdapterOf(i);
        if (accelerator.kind == AdapterKind::Software) {
            continue;
        }
        if (!vulkanView) {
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
        if (loaded) {
            const auto busy = Busy::start(others);
            if (!busy) {
                out += std::format("  host <-> accelerator {}, while {} other threads compute: unknown ({})\n", i, others, busy.error().message);
                continue;
            }
            auto busied = measureCardLinks(*vulkanView, transfers);
            if (!busied) {
                out += std::format("  host <-> accelerator {}, while {} other threads compute: unknown ({})\n", i, others, busied.error().message);
                continue;
            }
            busied->toCard.to = busied->fromCard.from = std::format("accelerator {}", i);
            (*busy)->mark(busied->toCard);
            (*busy)->mark(busied->fromCard);
            describeLink(out, busied->toCard, transfers.sizes);
            describeLink(out, busied->fromCard, transfers.sizes);
        }
    }
    if (underLoad) {
        out += loaded ? std::format("  the load: {} threads that each add up the products of two arrays of a million floats, over and over. It is the workshop's own, "
                                    "and not what a model does: a link has another figure under another load\n",
                                    others)
                      : processor.logicalProcessors == 1
                            ? std::string{"  under load: not measured, this machine has one logical processor and nothing else to compute on\n"}
                            : std::string{"  under load: not measured, the system does not say how many logical processors this machine has\n"};
    }

    if (!readFile.empty()) {
        if (const auto described = describeStorage(out, readFile); !described) {
            return std::unexpected(described.error());
        }
        describeLanes(out, readFile);
    }
    return out;
}

} // namespace worldbolt::app
