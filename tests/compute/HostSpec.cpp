// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for worldbolt.compute.host. They run on whatever machine builds the project, so
//       they check that what is reported is coherent, not what it is.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.host;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::compute;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

const speclab::Register hostIsCoherent{"What the host reports of itself is coherent", "compute,integration", [] {
    return speclab::Test("CMP-HOST-001")
        .Then("there is at least one processor, cores do not outnumber them, units go from narrow to wide, and memory adds up", [] {
            const Processor processor = probeProcessor();
            Assertions::require(processor.logicalProcessors >= 1, "at least one logical processor");
            if (processor.cores) {
                Assertions::require(*processor.cores >= 1 && *processor.cores <= processor.logicalProcessors,
                                    "{} cores for {} logical processors", *processor.cores, processor.logicalProcessors);
            }
            Assertions::assertTrue(std::ranges::is_sorted(processor.vectorUnits, {}, &VectorUnit::bits), "narrowest unit first");
#if defined(__x86_64__)
            Assertions::require(!processor.vectorUnits.empty() && processor.vectorUnits.front().name == "SSE2",
                                "every x86-64 processor has SSE2");
            Assertions::assertTrue(!processor.name.empty(), "an x86-64 processor gives its name");
#endif
            for (const Cache& cache : processor.caches) {
                Assertions::require(cache.level >= 1 && cache.bytes > 0, "a cache has a level and a size");
            }

            const auto memory = probeMemory();
            Assertions::require(memory.has_value(), "the system must say how much memory it has");
            Assertions::require(memory->totalBytes > 0, "the host has memory");
            if (memory->availableBytes) {
                Assertions::require(*memory->availableBytes <= memory->totalBytes, "available memory is part of the total");
            }
        })
        .Execute();
}};

const speclab::Register storageOfAFile{"The storage of a file is described from the file", "compute,integration", [] {
    return speclab::Test("CMP-HOST-002")
        .Then("a file gives its size and its file system; a directory and a missing file are refused", [] {
            const TempFile file{"storage.bin"};
            {
                std::ofstream out{file.path(), std::ios::binary};
                out << std::string(12345, 'x');
            }
            const auto storage = probeStorage(file.path());
            Assertions::require(storage.has_value(), "an existing file must be described");
            Assertions::assertEqual(12345, storage->fileBytes);
            Assertions::assertTrue(!storage->fileSystem.empty(), "the file system is named or numbered");
            if (!storage->device) {
                Assertions::assertTrue(!storage->rotational.has_value() && storage->members.empty(),
                                       "without a device nothing is said of it");
            }

            const auto directory = probeStorage(std::filesystem::temp_directory_path());
            Assertions::require(!directory.has_value(), "a directory is not a file to read");
            Assertions::assertTrue(directory.error().code == ErrorCode::InvalidArgument, "InvalidArgument");

            std::filesystem::remove(file.path());
            const auto missing = probeStorage(file.path());
            Assertions::require(!missing.has_value(), "a missing file cannot be described");
            Assertions::assertTrue(missing.error().code == ErrorCode::Io, "Io");
        })
        .Execute();
}};

const speclab::Register busAddresses{"A bus address is read as the system writes it", "compute,unit", [] {
    return speclab::Test("CMP-HOST-003")
        .Then("0000:0b:00.0 is read field by field, anything else is refused, and the kernel's views all have one", [] {
            const auto address = parsePciAddress("0000:0b:00.0");
            Assertions::require(address.has_value(), "a well-formed address must be read");
            Assertions::assertTrue(*address == PciAddress{.domain = 0, .bus = 0x0b, .device = 0, .function = 0}, "bus 0x0b");
            const auto other = parsePciAddress("0001:c1:1f.7");
            Assertions::require(other.has_value(), "another well-formed address must be read");
            Assertions::assertTrue(*other == PciAddress{.domain = 1, .bus = 0xc1, .device = 0x1f, .function = 7}, "every field");
            for (const std::string_view text : {"", "0b:00.0", "0000:0b:00:0", "0000:zz:00.0", "0000:0b:00.0 ", "00000:b:00.0"}) {
                Assertions::require(!parsePciAddress(text).has_value(), "'{}' is not a bus address", text);
            }
            for (const AdapterView& view : probeDisplayAdapters()) {
                Assertions::require(view.source == ViewSource::OperatingSystem && view.address.has_value() && !view.driver.empty(),
                                    "a view of the kernel has an address and names a driver");
            }
        })
        .Execute();
}};

} // namespace
