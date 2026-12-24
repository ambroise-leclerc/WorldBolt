// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for worldbolt.compute.lanes. The two lanes are compared with the bytes of a file
//       written by the scenario. What a reader does when completions come late, out of order or
//       with an error is tested with a simulated lane, so that it does not depend on a disk.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.lanes;
import worldbolt.compute.sha256;
import worldbolt.compute.safetensors;

#include "../TempFile.hpp"
#include "SafetensorsBytes.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::compute;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

std::byte patterned(std::uint64_t position) { return static_cast<std::byte>((position * 131 + (position >> 9) * 17 + 5) & 0xFF); }

/// A file of `bytes` bytes whose every byte depends on its position.
std::vector<std::byte> writePatterned(const std::filesystem::path& path, std::size_t bytes) {
    std::vector<std::byte> content(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        content[i] = patterned(i);
    }
    std::ofstream file{path, std::ios::binary};
    file.write(reinterpret_cast<const char*>(content.data()), static_cast<std::streamsize>(content.size()));
    Assertions::require(file.good(), "the file of the scenario must be writable");
    return content;
}

/// Everything a lane has to hand out, however many waits it takes.
std::vector<ReadCompletion> drain(ReadLane& lane) {
    std::vector<ReadCompletion> all;
    while (lane.pending() != 0) {
        for (ReadCompletion& completion : lane.wait()) {
            all.push_back(std::move(completion));
        }
    }
    return all;
}

constexpr std::size_t fileBytes = 3 * (1U << 20) + 123; // not a whole number of blocks

const speclab::Register referenceLane{"The mapping lane gives the bytes of the file and one completion per request", "compute,integration", [] {
    return speclab::Test("CMP-LANE-001")
        .Then("ranges anywhere in the file arrive with their tickets, a range that crosses the end arrives short, and a refused request gets no completion", [] {
            const TempFile file{"lane-mapping.bin"};
            const std::vector<std::byte> content = writePatterned(file.path(), fileBytes);
            auto opened = MappedLane::open(file.path());
            Assertions::require(opened.has_value(), "the file must be mappable");
            MappedLane& lane = **opened;
            Assertions::assertEqual("mapping", lane.name());
            Assertions::assertEqual(fileBytes, lane.fileBytes());
            Assertions::assertEqual(1, lane.alignment());
            Assertions::assertTrue(lane.pending() == 0 && lane.wait().empty(), "nothing is pending at first");

            std::vector<std::byte> first(1000);
            std::vector<std::byte> middle(70'001);
            std::vector<std::byte> last(4096);
            Assertions::require(lane.submit({.offset = 0, .destination = first, .ticket = 11}).has_value(), "the start is accepted");
            Assertions::require(lane.submit({.offset = 1'234'567, .destination = middle, .ticket = 22}).has_value(), "the middle is accepted");
            Assertions::require(lane.submit({.offset = fileBytes - 100, .destination = last, .ticket = 33}).has_value(), "the end is accepted");
            Assertions::assertEqual(3, lane.pending());
            const auto completions = drain(lane);
            Assertions::require(completions.size() == 3, "three requests, three completions");
            std::map<std::uint64_t, std::size_t> arrived;
            for (const ReadCompletion& completion : completions) {
                Assertions::require(completion.bytes.has_value(), "a read of the mapping does not fail");
                arrived.emplace(completion.ticket, *completion.bytes);
            }
            Assertions::assertTrue(arrived == std::map<std::uint64_t, std::size_t>{{11, 1000}, {22, 70'001}, {33, 100}},
                                   "each ticket with its bytes, the last one short");
            Assertions::assertTrue(std::ranges::equal(first, std::span{content}.first(1000)), "the bytes of the start");
            Assertions::assertTrue(std::ranges::equal(middle, std::span{content}.subspan(1'234'567, 70'001)), "the bytes of the middle");
            Assertions::assertTrue(std::ranges::equal(std::span{last}.first(100), std::span{content}.last(100)), "the bytes of the end");
            Assertions::assertTrue(lane.pending() == 0 && lane.wait().empty(), "and nothing more");

            std::vector<std::byte> none;
            Assertions::assertTrue(lane.submit({.offset = 0, .destination = none, .ticket = 1}).error().code == ErrorCode::InvalidArgument,
                                   "no destination");
            Assertions::assertTrue(lane.submit({.offset = fileBytes, .destination = first, .ticket = 2}).error().code == ErrorCode::InvalidArgument,
                                   "a read that starts at the end");
            Assertions::assertTrue(lane.pending() == 0 && lane.wait().empty(), "a refused request gets no completion");

            Assertions::assertTrue(MappedLane::open("/nonexistent/worldbolt/file.bin").error().code == ErrorCode::Io, "a missing file");
            const TempFile empty{"lane-empty.bin"};
            (void)writePatterned(empty.path(), 0);
            auto nothing = MappedLane::open(empty.path());
            Assertions::require(nothing.has_value() && (*nothing)->fileBytes() == 0, "an empty file opens");
            Assertions::assertTrue(!(*nothing)->submit({.offset = 0, .destination = first, .ticket = 3}).has_value(), "and has nothing to read");
        })
        .Execute();
}};

const speclab::Register directLane{"The direct lane gives the bytes of the reference lane", "compute,integration", [] {
    return speclab::Test("CMP-LANE-002")
        .Then("several aligned reads in flight each arrive once with the bytes the mapping gives, and a range that is not aligned is refused", [] {
            const TempFile file{"lane-direct.bin"};
            const std::vector<std::byte> content = writePatterned(file.path(), fileBytes);
            auto opened = DirectLane::open(file.path(), 3);
            if (!opened) {
                Assertions::require(opened.error().code == ErrorCode::Unsupported && !opened.error().message.empty(),
                                    "only a file system that refuses direct reads is accepted as a reason: {}", opened.error().message);
                return;
            }
            DirectLane& lane = **opened;
            Assertions::assertEqual("direct", lane.name());
            Assertions::assertEqual(4096, lane.alignment());
            Assertions::assertEqual(3, lane.threads());
            Assertions::assertEqual(fileBytes, lane.fileBytes());

            // Sixteen reads of 64 KiB spread over the file, and the block that holds its end.
            constexpr std::size_t length = 64 * 1024;
            auto buffer = AlignedBytes::create(17 * length, 4096);
            Assertions::require(buffer.has_value(), "the aligned buffer must be allocatable");
            std::map<std::uint64_t, std::uint64_t> offsets;
            for (std::uint64_t i = 0; i < 16; ++i) {
                const std::uint64_t offset = (i * 37 % 40) * length;
                offsets.emplace(i, offset);
                Assertions::require(lane.submit({.offset = offset, .destination = buffer->padded().subspan(i * length, length), .ticket = i}).has_value(),
                                    "read {} must be accepted", i);
            }
            const std::uint64_t lastBlock = fileBytes / 4096 * 4096;
            offsets.emplace(16, lastBlock);
            Assertions::require(lane.submit({.offset = lastBlock, .destination = buffer->padded().subspan(16 * length, length), .ticket = 16}).has_value(),
                                "the last block must be accepted");
            const auto completions = drain(lane);
            Assertions::require(completions.size() == 17, "seventeen requests, seventeen completions, not {}", completions.size());
            std::set<std::uint64_t> seen;
            for (const ReadCompletion& completion : completions) {
                Assertions::require(completion.bytes.has_value(), "read {} must succeed", completion.ticket);
                Assertions::require(seen.insert(completion.ticket).second, "ticket {} came twice", completion.ticket);
                const std::uint64_t offset = offsets.at(completion.ticket);
                const std::size_t expected = completion.ticket == 16 ? fileBytes - lastBlock : length;
                Assertions::assertEqual(expected, *completion.bytes);
                Assertions::require(std::ranges::equal(buffer->padded().subspan(completion.ticket * length, expected),
                                                       std::span{content}.subspan(offset, expected)),
                                    "read {} must give the bytes of the file at {}", completion.ticket, offset);
            }

            const std::span<std::byte> aligned = buffer->padded().first(8192);
            Assertions::assertTrue(lane.submit({.offset = 100, .destination = aligned, .ticket = 1}).error().code == ErrorCode::InvalidArgument,
                                   "an offset that is not a whole block");
            Assertions::assertTrue(lane.submit({.offset = 0, .destination = aligned.first(5000), .ticket = 2}).error().code == ErrorCode::InvalidArgument,
                                   "a length that is not whole blocks");
            Assertions::assertTrue(lane.submit({.offset = 0, .destination = aligned.subspan(8, 4096), .ticket = 3}).error().code == ErrorCode::InvalidArgument,
                                   "a destination that is not aligned");
            Assertions::assertTrue(lane.pending() == 0, "none of them is pending");
            Assertions::assertTrue(!DirectLane::open(file.path(), 0).has_value() && !DirectLane::open(file.path(), 65).has_value(),
                                   "a lane has 1 to 64 threads");

            // A lane may go away with requests it has not started: nothing is written afterwards.
            auto abandoned = DirectLane::open(file.path(), 1);
            Assertions::require(abandoned.has_value(), "a second lane on the file must open");
            for (std::uint64_t i = 0; i < 16; ++i) {
                (void)(*abandoned)->submit({.offset = i * length, .destination = buffer->padded().subspan(i * length, length), .ticket = i});
            }
            abandoned->reset();
        })
        .Execute();
}};

/// A lane over bytes in memory that completes its requests when and how the scenario says.
class SimulatedLane final : public ReadLane {
public:
    explicit SimulatedLane(std::vector<std::byte> content, std::size_t alignment = 1) : content_{std::move(content)}, alignment_{alignment} {}

    std::size_t perWait{1};                     ///< Completions handed out by one wait.
    bool newestFirst{true};                     ///< The order in which requests complete.
    std::optional<std::uint64_t> failAt{};      ///< The request at this offset fails.
    std::optional<std::uint64_t> shortAt{};     ///< The request at this offset arrives one byte short.
    std::optional<std::uint64_t> refuseAt{};    ///< The request at this offset is refused.
    std::size_t mostPending{0};
    std::size_t accepted{0};
    bool wroteAfterRelease{false};

    [[nodiscard]] std::string_view name() const noexcept override { return "simulated"; }
    [[nodiscard]] std::uint64_t fileBytes() const noexcept override { return content_.size(); }
    [[nodiscard]] std::size_t alignment() const noexcept override { return alignment_; }

    [[nodiscard]] Result<void> submit(const ReadRequest& request) override {
        if (auto checked = check(request); !checked) {
            return checked;
        }
        if (refuseAt == request.offset) {
            return fail(ErrorCode::InvalidArgument, "the recorded refusal");
        }
        waiting_.push_back(request);
        ++accepted;
        mostPending = std::max(mostPending, waiting_.size());
        return {};
    }

    /// The bytes are written when the completion is handed out, not before: a destination released
    /// too early would be seen.
    [[nodiscard]] std::vector<ReadCompletion> wait() override {
        std::vector<ReadCompletion> ready;
        for (std::size_t i = 0; i < perWait && !waiting_.empty(); ++i) {
            const ReadRequest request = newestFirst ? waiting_.back() : waiting_.front();
            waiting_.erase(newestFirst ? waiting_.end() - 1 : waiting_.begin());
            if (failAt == request.offset) {
                ready.push_back({.ticket = request.ticket, .bytes = fail(ErrorCode::Io, "the recorded failure")});
                continue;
            }
            std::size_t count = std::min<std::size_t>(request.destination.size(), content_.size() - request.offset);
            std::ranges::copy(std::span{content_}.subspan(request.offset, count), request.destination.begin());
            if (shortAt == request.offset) {
                --count;
            }
            ready.push_back({.ticket = request.ticket, .bytes = count});
        }
        return ready;
    }

    [[nodiscard]] std::size_t pending() const override { return waiting_.size(); }

private:
    std::vector<std::byte> content_;
    std::size_t alignment_;
    std::vector<ReadRequest> waiting_;
};

std::vector<std::byte> patternedBytes(std::size_t bytes) {
    std::vector<std::byte> content(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        content[i] = patterned(i);
    }
    return content;
}

const speclab::Register readerLifetimes{"A reader waits for every read it asked for, whatever happens to one of them", "compute,unit", [] {
    return speclab::Test("CMP-LANE-003")
        .Then("completions out of order give the file; a failure, a short read and a refusal give an error only once nothing is pending", [] {
            const std::vector<std::byte> content = patternedBytes(10'000);
            const ReadThroughOptions small{.chunkBytes = 1024, .inFlight = 4};

            SimulatedLane backwards{content};
            backwards.perWait = 3;
            const auto whole = readThrough(backwards, small);
            Assertions::require(whole.has_value(), "the file must be read: {}", whole ? "" : whole.error().message);
            Assertions::assertTrue(std::ranges::equal(whole->bytes(), content), "the bytes of the file, in the order of the file");
            Assertions::assertEqual(10, backwards.accepted);
            Assertions::assertEqual(4, backwards.mostPending);
            Assertions::assertEqual(0, backwards.pending());

            // The third read fails while three others are pending: they are waited for, and no other is asked.
            SimulatedLane failing{content};
            failing.failAt = 2048;
            failing.newestFirst = false;
            const auto failed = readThrough(failing, small);
            Assertions::require(!failed.has_value() && failed.error().code == ErrorCode::Io && failed.error().message == "the recorded failure",
                                "the failure of one read is the error");
            Assertions::assertEqual(0, failing.pending());
            Assertions::assertEqual(6, failing.accepted);

            SimulatedLane shortened{content};
            shortened.shortAt = 3072;
            const auto shortRead = readThrough(shortened, small);
            Assertions::require(!shortRead.has_value() && shortRead.error().code == ErrorCode::Io && shortRead.error().message.contains("at 3072"),
                                "a read that arrives short of what the file holds is an error: {}", shortRead ? "" : shortRead.error().message);
            Assertions::assertEqual(0, shortened.pending());

            SimulatedLane refusing{content};
            refusing.refuseAt = 5120;
            const auto refused = readThrough(refusing, small);
            Assertions::require(!refused.has_value() && refused.error().message == "the recorded refusal", "a refusal is the error");
            Assertions::assertEqual(0, refusing.pending());
            Assertions::assertEqual(5, refusing.accepted);

            // The end of the file is not a short read, and a limit reads the start only.
            SimulatedLane blocks{content, 4096};
            const auto aligned = readThrough(blocks, {.chunkBytes = 1000, .inFlight = 2});
            Assertions::require(aligned.has_value(), "a chunk is rounded up to the lane's alignment: {}", aligned ? "" : aligned.error().message);
            Assertions::assertTrue(std::ranges::equal(aligned->bytes(), content), "10000 bytes read as three blocks");
            Assertions::assertEqual(3, blocks.accepted);
            SimulatedLane limited{content};
            const auto start = readThrough(limited, {.chunkBytes = 1024, .inFlight = 4, .limitBytes = 2500});
            Assertions::require(start.has_value() && start->size() == 2500, "only the start is read");
            Assertions::assertTrue(std::ranges::equal(start->bytes(), std::span{content}.first(2500)), "the first 2500 bytes");

            SimulatedLane any{content};
            Assertions::assertTrue(!readThrough(any, {.chunkBytes = 0}).has_value() && !readThrough(any, {.inFlight = 0}).has_value(),
                                   "a reader needs a chunk size and one request at a time");
            SimulatedLane nothing{{}};
            const auto empty = readThrough(nothing, small);
            Assertions::require(empty.has_value() && empty->size() == 0 && nothing.accepted == 0, "an empty file is read without a request");

            Assertions::assertTrue(!AlignedBytes::create(10, 3).has_value(), "an alignment is a power of two");
        })
        .Execute();
}};

const speclab::Register weightsThroughLanes{"A weights file is the same whichever lane brings it", "compute,integration", [] {
    return speclab::Test("CMP-LANE-004")
        .Then("the mapping and the direct lane give the same bytes for a whole file, and the same tensors and digest for weights", [] {
            const TempFile file{"lane-whole.bin"};
            const std::vector<std::byte> content = writePatterned(file.path(), fileBytes);
            auto mapping = MappedLane::open(file.path());
            Assertions::require(mapping.has_value(), "the file must be mappable");
            const auto reference = readThrough(**mapping, {.chunkBytes = 300'000, .inFlight = 3});
            Assertions::require(reference.has_value() && std::ranges::equal(reference->bytes(), content), "the mapping gives the file");

            const TempFile weightsFile{"lane-weights.safetensors"};
            const std::array<float, 6> data{1.0F, 2.0F, 3.0F, 4.0F, -0.5F, 0.25F};
            const auto bytes = worldbolt::test::safetensorsBytes(
                R"({"__metadata__":{"format":"spec"},"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[2],"data_offsets":[16,24]}})",
                data);
            {
                std::ofstream out{weightsFile.path(), std::ios::binary};
                out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            }
            const auto byMapping = readSafetensors(weightsFile.path());
            Assertions::require(byMapping.has_value(), "the weights must be readable through the mapping");
            Assertions::assertEqual(sha256(bytes), byMapping->sha256);
            Assertions::assertEqual(bytes.size(), byMapping->bytes);

            auto direct = DirectLane::open(file.path());
            if (!direct) {
                Assertions::require(direct.error().code == ErrorCode::Unsupported, "only a refusal of direct reads is accepted: {}",
                                    direct.error().message);
                return;
            }
            const auto throughDirect = readThrough(**direct, {.chunkBytes = 256 * 1024, .inFlight = 8});
            Assertions::require(throughDirect.has_value(), "the direct lane must read the file: {}", throughDirect ? "" : throughDirect.error().message);
            Assertions::assertTrue(std::ranges::equal(throughDirect->bytes(), reference->bytes()), "the bytes of the reference lane");

            auto directWeights = DirectLane::open(weightsFile.path());
            Assertions::require(directWeights.has_value(), "the weights must open for direct reads");
            const auto byDirect = readSafetensors(**directWeights);
            Assertions::require(byDirect.has_value(), "the weights must be readable through the direct lane: {}", byDirect ? "" : byDirect.error().message);
            Assertions::assertEqual(byMapping->sha256, byDirect->sha256);
            Assertions::assertTrue(std::ranges::equal(*byDirect->find("a")->floats(), *byMapping->find("a")->floats()) &&
                                       std::ranges::equal(*byDirect->find("b")->floats(), std::array{-0.5F, 0.25F}),
                                   "the same tensors");
            Assertions::assertEqual("spec", byDirect->metadata.at("format"));
        })
        .Execute();
}};

} // namespace
