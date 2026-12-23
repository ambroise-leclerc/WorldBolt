// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for worldbolt.compute.links: the statistics kept of a measure, and the two
//       probes of the host. The probes are checked for what they report, not for how fast the
//       machine is.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.links;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::compute;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

const speclab::Register statistics{"A measure keeps the median and the 95th percentile of its passes", "compute,unit", [] {
    return speclab::Test("CMP-LINK-001")
        .Then("the median of 1 to 5 is 3, of four values the mean of the middle two, and the percentile is by nearest rank", [] {
            const std::array<double, 5> odd{0.005, 0.001, 0.003, 0.002, 0.004};
            const auto five = summarise(1000, odd);
            Assertions::require(five.has_value(), "five passes must be summarised");
            Assertions::assertEqual(5, five->passes);
            Assertions::assertNear(0.003, five->medianSeconds, 1e-12, "median of five");
            Assertions::assertNear(0.005, five->percentile95Seconds, 1e-12, "95th percentile of five is the slowest");
            Assertions::assertNear(1000.0 / 0.003, five->medianBytesPerSecond(), 1e-6, "throughput of the median");
            Assertions::assertNear(1000.0 / 0.005, five->percentile95BytesPerSecond(), 1e-6, "throughput of the percentile");

            const std::array<double, 4> even{0.004, 0.001, 0.002, 0.003};
            const auto four = summarise(1000, even);
            Assertions::require(four.has_value(), "four passes must be summarised");
            Assertions::assertNear(0.0025, four->medianSeconds, 1e-12, "median of four");

            std::vector<double> hundred(100);
            for (std::size_t i = 0; i < hundred.size(); ++i) {
                hundred[i] = static_cast<double>(i + 1);
            }
            const auto many = summarise(1, hundred);
            Assertions::require(many.has_value(), "a hundred passes must be summarised");
            Assertions::assertNear(95.0, many->percentile95Seconds, 1e-12, "95th of 1 to 100");
        })
        .Execute();
}};

const speclab::Register refusesBadTimes{"A measure without a pass, or with an impossible time, is refused", "compute,unit", [] {
    return speclab::Test("CMP-LINK-002")
        .Then("no pass, a zero, a negative time and a time that is not a number give InvalidArgument", [] {
            const double notANumber = std::numeric_limits<double>::quiet_NaN();
            for (const std::vector<double>& times : {std::vector<double>{}, std::vector<double>{0.001, 0.0},
                                                     std::vector<double>{-0.001}, std::vector<double>{0.001, notANumber}}) {
                const auto measure = summarise(1000, times);
                Assertions::require(!measure.has_value(), "{} must be refused", times);
                Assertions::assertTrue(measure.error().code == ErrorCode::InvalidArgument, "InvalidArgument");
            }
        })
        .Execute();
}};

const speclab::Register hostCopy{"The copy probe measures what fits its budget and leaves the rest unknown", "compute,integration", [] {
    return speclab::Test("CMP-LINK-003")
        .Then("the sizes that fit are measured and verified, the others are absent, and parallel copies are counted together", [] {
            HostCopyOptions options{.sizes = {4096, 65536, 1ULL << 20}, .passes = 3, .threads = 1, .memoryBudget = 256ULL << 10};
            const auto single = measureHostCopy(options);
            Assertions::require(single.has_value(), "the probe must run");
            Assertions::assertEqual("host", single->from);
            Assertions::assertEqual("host", single->to);
            Assertions::assertTrue(single->verified, "the bytes that arrived are those that left");
            Assertions::require(single->measures.size() == 2, "4 KiB and 64 KiB fit in 256 KiB, 1 MiB does not: got {} measures",
                                single->measures.size());
            Assertions::assertEqual(4096, single->measures[0].transferBytes);
            Assertions::assertEqual(65536, single->measures[1].transferBytes);
            for (const LinkMeasure& measure : single->measures) {
                Assertions::assertEqual(3, measure.passes);
                Assertions::require(measure.medianSeconds > 0.0 && measure.percentile95Seconds >= measure.medianSeconds,
                                    "times must be positive and ordered: {} then {}", measure.medianSeconds,
                                    measure.percentile95Seconds);
            }

            options.threads = 2;
            const auto pair = measureHostCopy(options);
            Assertions::require(pair.has_value(), "the probe must run with two threads");
            Assertions::assertEqual(2, pair->parallelTransfers);
            Assertions::require(pair->measures.size() == 2, "each of two threads gets half the budget");
            Assertions::assertEqual(8192, pair->measures[0].transferBytes);

            options.passes = 0;
            Assertions::assertTrue(!measureHostCopy(options).has_value(), "no pass is not a measure");
        })
        .Execute();
}};

const speclab::Register storageRead{"The read probe measures only what it can read directly, in whole blocks, within the file", "compute,integration", [] {
    return speclab::Test("CMP-LINK-004")
        .Then("on a file of 64 KiB only the 4 KiB size is measured; a file system that refuses direct reads is reported as such", [] {
            const TempFile file{"probe.bin"};
            {
                std::ofstream out{file.path(), std::ios::binary};
                std::string bytes(64 * 1024, '\0');
                for (std::size_t i = 0; i < bytes.size(); ++i) {
                    bytes[i] = static_cast<char>(i * 7 % 251);
                }
                out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            }
            const StorageReadOptions options{.sizes = {4096, 6000, 1ULL << 20}, .passes = 3};
            const auto link = measureStorageRead(file.path(), options);
            if (!link) {
                // The temporary directory may be on a file system without direct reads.
                Assertions::require(link.error().code == ErrorCode::Unsupported, "only a refusal of direct reads is expected: {}",
                                    link.error().message);
                return;
            }
            Assertions::assertEqual("storage", link->from);
            Assertions::assertTrue(link->verified, "a direct read gives the bytes a buffered read gives");
            Assertions::require(link->measures.size() == 1, "6000 is not a whole number of blocks and 1 MiB is beyond the file");
            Assertions::assertEqual(4096, link->measures[0].transferBytes);
            Assertions::assertEqual(3, link->measures[0].passes);
        })
        .Execute();
}};

const speclab::Register storageReadOfMissingFile{"Reading a file that does not exist is an input/output error", "compute,unit", [] {
    return speclab::Test("CMP-LINK-005")
        .Then("the probe gives Io, and refuses to run without a pass", [] {
            const TempFile file{"absent.bin"};
            const auto link = measureStorageRead(file.path(), {});
            Assertions::require(!link.has_value(), "a missing file cannot be read");
            Assertions::assertTrue(link.error().code == ErrorCode::Io, "Io");
            const auto noPass = measureStorageRead(file.path(), {.sizes = {4096}, .passes = 0});
            Assertions::assertTrue(!noPass.has_value() && noPass.error().code == ErrorCode::InvalidArgument, "InvalidArgument");
        })
        .Execute();
}};

} // namespace
