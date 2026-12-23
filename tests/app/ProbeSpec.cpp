// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the text of `worldbolt --probe`.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.links;
import worldbolt.app.probe;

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
