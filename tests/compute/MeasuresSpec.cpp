// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for the measures of links kept from one run to the next: what identifies a
//       measure, the file that keeps them, and the rule by which one is used again or made anew.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.machine;
import worldbolt.compute.measures;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::compute;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

/// A machine whose every part is chosen: a processor, its memory, and one card as one driver shows it.
Machine chosenMachine() {
    Machine machine;
    machine.inventory.processor = {.name = "a processor", .logicalProcessors = 24, .cores = {}, .memoryNodes = {}, .caches = {}, .vectorUnits = {{.name = "AVX2", .bits = 256}}};
    machine.inventory.memory.totalBytes = 64ULL << 30;
    machine.views.push_back({.source = ViewSource::Vulkan,
                             .driver = "a driver",
                             .driverInfo = "version 1",
                             .name = "a card",
                             .vendorId = 0x1002,
                             .deviceId = 0x7551,
                             .kind = AdapterKind::Discrete,
                             .address = PciAddress{0, 3, 0, 0}});
    return machine;
}

Link chosenLink() {
    return {.from = "host",
            .to = "card",
            .load = Load::AtRest,
            .parallelTransfers = 1,
            .verified = true,
            .measures = {{.transferBytes = 262144, .passes = 5, .medianSeconds = 0.00027975999999999999, .percentile95Seconds = 0.00086288200000000004},
                         {.transferBytes = 16777216, .passes = 5, .medianSeconds = 1.0 / 3.0, .percentile95Seconds = 0.5}}};
}

std::string readText(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    return {std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
}

void writeText(const std::filesystem::path& path, std::string_view text) {
    std::ofstream file{path, std::ios::binary | std::ios::trunc};
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
}

const speclab::Register identifiesAMeasure{"A measure is identified by the machine, the link and how it was measured", "compute,unit", [] {
    return speclab::Test("CMP-MEAS-001")
        .Then("the same three give the same key; another driver, card, link, size or number of passes gives another", [] {
            const Machine machine = chosenMachine();
            const std::string_view start = "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0";
            const std::string identity = describeForMeasures(machine, start);
            Assertions::assertTrue(identity.starts_with("system started: 0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0\n") &&
                                       identity.contains("processor: a processor, 24 logical processors") && identity.contains("vector unit: AVX2, 256 bits") &&
                                       identity.contains("memory: 68719476736 bytes") &&
                                       identity.contains("adapter: a card | a driver | version 1 | 1002:7551 | kind 1 | 0000:03:00.0"),
                                   std::format("what identifies the machine can be read: {}", identity));
            const std::vector<std::uint64_t> sizes{262144, 16777216};
            const std::string key = measureKey(identity, "host memory to accelerator 0", sizes, 5);
            Assertions::assertTrue(key.size() == 64 && key == measureKey(describeForMeasures(chosenMachine(), start), "host memory to accelerator 0", sizes, 5),
                                   "the same machine, link and way give the same key");
            std::set<std::string> keys{key};
            Machine updated = machine;
            updated.views[0].driverInfo = "version 2";
            keys.insert(measureKey(describeForMeasures(updated, start), "host memory to accelerator 0", sizes, 5));
            Machine moved = machine;
            moved.views[0].address = PciAddress{0, 4, 0, 0};
            keys.insert(measureKey(describeForMeasures(moved, start), "host memory to accelerator 0", sizes, 5));
            Machine more = machine;
            more.inventory.memory.totalBytes = 128ULL << 30;
            keys.insert(measureKey(describeForMeasures(more, start), "host memory to accelerator 0", sizes, 5));
            Machine second = machine;
            second.views.push_back(machine.views[0]);
            keys.insert(measureKey(describeForMeasures(second, start), "host memory to accelerator 0", sizes, 5));
            keys.insert(measureKey(identity, "accelerator 0 to host memory", sizes, 5));
            keys.insert(measureKey(identity, "host memory to accelerator 0", std::vector<std::uint64_t>{262144}, 5));
            keys.insert(measureKey(identity, "host memory to accelerator 0", sizes, 9));
            keys.insert(measureKey(identity, "host memory to accelerator 0", sizes, 5, 4));
            // The system started again: what the inventory cannot see may have changed, and the measure is made again.
            keys.insert(measureKey(describeForMeasures(machine, "another start"), "host memory to accelerator 0", sizes, 5));
            Assertions::assertEqual(10U, keys.size());
            // On this machine the system tells one start from another, or says nothing: never something that is not an identifier.
            const std::string now = startOfTheSystem();
            Assertions::assertTrue(now.empty() || (now.size() >= 16 && now == startOfTheSystem()), "the start of the system is the same for as long as it runs");
            // What the machine has free at the moment is not what it is: it does not change the key.
            Machine busy = machine;
            busy.inventory.memory.availableBytes = 1ULL << 30;
            Assertions::assertTrue(measureKey(describeForMeasures(busy, start), "host memory to accelerator 0", sizes, 5) == key, "the memory in use is not part of the machine");
            const std::string text = describeForMeasures(machine, start);
            Assertions::assertTrue(measureKey(text, "host memory to accelerator 0", sizes, 5, 1, 23) != key &&
                                       measureKey(text, "host memory to accelerator 0", sizes, 5, 1, 23) != measureKey(text, "host memory to accelerator 0", sizes, 5, 1, 22) &&
                                       measureKey(text, "host memory to accelerator 0", sizes, 5, 1, 23) == measureKey(text, "host memory to accelerator 0", sizes, 5, 1, 23) &&
                                       measureKey(text, "host memory to accelerator 0", sizes, 5, 1, 0) == key,
                                   "a link under a load is not the link at rest, nor under another load");
        })
        .Execute();
}};

const speclab::Register keepsMeasures{"Measures are kept in a file and found again as they were", "compute,unit", [] {
    return speclab::Test("CMP-MEAS-002")
        .Then("a measure kept is found with its day and its figures, exactly; and a file that is not sound gives nothing, with the reason", [] {
            const TempFile file{"link-measures"};
            const std::string key(64, 'a');
            const std::string other(64, 'b');
            {
                MeasureStore store{file.path()};
                Assertions::assertTrue(store.size() == 0 && store.note().empty() && !store.find(key).has_value(), "a file that is not there is an empty store");
                store.keep(key, "2026-12-24 12:40 UTC", chosenLink());
                Link copies = chosenLink();
                copies.to = "host";
                copies.verified = false;
                copies.parallelTransfers = 4;
                store.keep(other, "2026-12-24 12:41 UTC", copies);
                Assertions::assertTrue(store.find(key).has_value() && store.find(key)->kept, "what is kept is found at once");
                Assertions::require(store.save().has_value(), "the store must be saved");
            }
            MeasureStore again{file.path()};
            Assertions::require(again.size() == 2 && again.note().empty(), "the file is read back: {}", again.note());
            const auto found = again.find(key);
            Assertions::require(found.has_value() && found->kept && found->when == "2026-12-24 12:40 UTC", "a measure is found with its day, as one that was kept");
            const Link expected = chosenLink();
            Assertions::assertTrue(found->link.from == "host" && found->link.to == "card" && found->link.verified && found->link.parallelTransfers == 1, "its link is the same");
            Assertions::require(found->link.measures.size() == 2, "both sizes are there");
            for (std::size_t size = 0; size < 2; ++size) {
                Assertions::assertTrue(found->link.measures[size].transferBytes == expected.measures[size].transferBytes &&
                                           found->link.measures[size].passes == expected.measures[size].passes &&
                                           found->link.measures[size].medianSeconds == expected.measures[size].medianSeconds &&
                                           found->link.measures[size].percentile95Seconds == expected.measures[size].percentile95Seconds,
                                       "its figures are the same, to the last digit");
            }
            Assertions::assertTrue(again.find(other)->link.parallelTransfers == 4 && !again.find(other)->link.verified, "the other measure is its own");
            Assertions::assertTrue(!again.find(std::string(64, 'c')).has_value(), "a key that was not kept is not found");
            // A measure kept under a key that has one takes its place.
            Link newer = chosenLink();
            newer.measures.resize(1);
            again.keep(key, "2026-12-25 09:00 UTC", newer);
            Assertions::require(again.save().has_value(), "the store must be saved again");
            MeasureStore third{file.path()};
            Assertions::assertTrue(third.size() == 2 && third.find(key)->when == "2026-12-25 09:00 UTC" && third.find(key)->link.measures.size() == 1,
                                   "the newer measure is the one kept");
            const std::string text = readText(file.path());
            Assertions::assertTrue(text.starts_with("WBMEASURES 1\nk\t" + key + "\t2026-12-25 09:00 UTC\thost\tcard\t1\t1\nm\t262144\t5\t") && text.ends_with("\nz\t2\n"),
                                   "the layout is the documented one, to its last line");
            // Saved, the file is alone in its folder: what it was written through is gone.
            std::size_t beside = 0;
            for (const auto& entry : std::filesystem::directory_iterator{file.path().parent_path()}) {
                beside += entry.path().filename().string().starts_with(file.path().filename().string() + ".new") ? 1U : 0U;
            }
            Assertions::assertEqual(0U, beside);
            // A measure under load comes back with the load it was made under, beside the one at rest.
            Link busy = chosenLink();
            busy.load = Load::WhileComputing;
            busy.busyThreads = 23;
            third.keep(other, "2026-12-25 09:05 UTC", busy);
            Assertions::require(third.save().has_value() && readText(file.path()).contains("\thost\tcard\t1\t1\nl\t23\nm\t262144\t"), "the load is a line of its own");
            const MeasureStore loaded{file.path()};
            Assertions::require(loaded.find(other).has_value() && loaded.find(key).has_value(), "both are read back: {}", loaded.note());
            Assertions::assertTrue(loaded.find(other)->link.load == Load::WhileComputing && loaded.find(other)->link.busyThreads == 23 && loaded.find(key)->link.load == Load::AtRest &&
                                       loaded.find(key)->link.busyThreads == 0,
                                   "each says what the machine was doing");

            // A file that is not sound is not believed: nothing is taken from it, and the reason is kept.
            const std::string sound = "WBMEASURES 1\nk\t" + key + "\tday\thost\tcard\t1\t1\nm\t1024\t5\t0.001\t0.002\n";
            writeText(file.path(), sound + "z\t1\n");
            Assertions::require(MeasureStore{file.path()}.size() == 1, "the sound file must be read");
            using namespace std::string_literals;
            for (const auto& [broken, what] : std::initializer_list<std::pair<std::string, std::string_view>>{
                     {"WBMEASURES 2\n", "another version"},
                     {"", "an empty file"},
                     {sound, "a file cut short, without its last line"},
                     {sound + "z\t2\n", "a count of links that is not that of the file"},
                     {sound + "z\t1\nk\t" + other + "\tday\thost\tcard\t1\t1\n", "a line after the last"},
                     {"WBMEASURES 1\nk\t" + key + "\tday\thost\tcard\t1\t1\nz\t1\n", "a link with no measure"},
                     {sound + "m\t1024\t5\t0.002\t0.001\n", "a percentile below its median"},
                     {sound + "m\t1024\t0\t0.001\t0.002\n", "a measure of no pass"},
                     {sound + "m\t1024\t5\t-0.001\t0.002\n", "a negative time"},
                     {sound + "m\t1024\t5\tnan\t0.002\n", "a time that is not a number"},
                     {"WBMEASURES 1\nm\t1024\t5\t0.001\t0.002\n", "a measure of no link"},
                     {"WBMEASURES 1\nk\tshort\tday\thost\tcard\t1\t1\n", "a key that is not a digest"},
                     {"WBMEASURES 1\nk\t" + key + "\tday\thost\tcard\t0\t1\n", "no transfer at a time"},
                     {"WBMEASURES 1\nk\t" + key + "\tday\thost\tcard\t1\tyes\n", "a word where a 0 or a 1 is expected"},
                     {"WBMEASURES 1\nl\t23\n", "a load of no link"},
                     {sound + "l\t23\nz\t1\n", "a load said after the measures it is of"},
                     {"WBMEASURES 1\nk\t" + key + "\tday\thost\tcard\t1\t1\nl\t0\nm\t1024\t5\t0.001\t0.002\nz\t1\n", "a load of no thread"},
                     {"WBMEASURES 1\nk\t" + key + "\tday\thost\tcard\t1\t1\nl\t2\nl\t3\nm\t1024\t5\t0.001\t0.002\nz\t1\n", "two loads"},
                     {sound + "x\tsomething\n", "a line of another kind"},
                     {sound + "m\t1024\t5\t0.001\t0.002\0more\n"s, "a byte of zero"},
                     {sound + std::string(9000, 'x') + "\n", "a line too long"}}) {
                writeText(file.path(), broken);
                const MeasureStore refused{file.path()};
                Assertions::require(refused.size() == 0 && !refused.note().empty() && !refused.find(key).has_value(), "{} gives nothing, and says why", what);
            }
            Assertions::assertTrue(MeasureStore::defaultFile("/cache", "/home/someone") == "/cache/worldbolt/link-measures" &&
                                       MeasureStore::defaultFile("", "/home/someone") == "/home/someone/.cache/worldbolt/link-measures" &&
                                       MeasureStore::defaultFile("", "").empty(),
                                   "the file is in the user's cache, or nowhere");
            Assertions::assertTrue(!MeasureStore{std::filesystem::path{}}.save().has_value(), "a store with no file is not saved");
        })
        .Execute();
}};

const speclab::Register usedAgainOrMadeAgain{"A measure is used again while what it measured is the same, and made again when it is not", "compute,unit", [] {
    return speclab::Test("CMP-MEAS-003")
        .Then("the first time it is measured and kept, the next it is used again without measuring, and another key or a request for a new one measures again", [] {
            const TempFile file{"link-measures"};
            MeasureStore store{file.path()};
            int measured = 0;
            const auto measure = [&]() -> Result<Link> {
                ++measured;
                Link link = chosenLink();
                link.measures[0].medianSeconds = 0.001 * measured;
                link.measures[0].percentile95Seconds = 0.002 * measured;
                return link;
            };
            const std::string_view start = "a start";
            const std::vector<std::uint64_t> sizes{262144, 16777216};
            const std::string key = measureKey(describeForMeasures(chosenMachine(), start), "host memory to accelerator 0", sizes, 5);
            const auto first = keptOrMeasured(&store, key, sizes, false, measure);
            Assertions::require(first.has_value() && !first->kept && measured == 1, "the first time, the link is measured");
            const auto second = keptOrMeasured(&store, key, sizes, false, measure);
            Assertions::require(second.has_value() && second->kept && measured == 1, "the second time, the measure is used again: nothing is measured");
            Assertions::assertTrue(second->when == first->when && second->link.measures[0].medianSeconds == 0.001, "with its day and its figures");
            // The machine changed: another key, and a new measure, which does not replace the other.
            Machine updated = chosenMachine();
            updated.views[0].driverInfo = "version 2";
            const std::string changed = measureKey(describeForMeasures(updated, start), "host memory to accelerator 0", sizes, 5);
            const auto third = keptOrMeasured(&store, changed, sizes, false, measure);
            Assertions::require(third.has_value() && !third->kept && measured == 2 && third->link.measures[0].medianSeconds == 0.002, "a machine that changed is measured again");
            Assertions::assertTrue(store.size() == 2 && store.find(key)->link.measures[0].medianSeconds == 0.001, "and the measure of the machine as it was is still there");
            // Asked for a new measure, it measures, and the new one takes the place of the old.
            const auto fourth = keptOrMeasured(&store, key, sizes, true, measure);
            Assertions::require(fourth.has_value() && !fourth->kept && measured == 3, "asked again, the link is measured");
            Assertions::assertTrue(store.find(key)->link.measures[0].medianSeconds == 0.003, "and the new measure is the one kept");
            // A measure that fails keeps nothing, and what was kept stays.
            const auto failed = keptOrMeasured(&store, key, sizes, true, []() -> Result<Link> { return fail(ErrorCode::Io, "the card is gone"); });
            Assertions::require(!failed.has_value() && failed.error().code == ErrorCode::Io && store.find(key)->link.measures[0].medianSeconds == 0.003,
                                "a measure that fails leaves the one that was kept");
            // Without a store every measure is made, and kept nowhere.
            const auto unkept = keptOrMeasured(nullptr, key, sizes, false, measure);
            Assertions::require(unkept.has_value() && !unkept->kept && measured == 4, "without a store the link is measured each time");
            // A kept measure that misses one of the sizes asked for is not the measure asked for: it is made again.
            Link partial = chosenLink();
            partial.measures.resize(1);
            store.keep(key, "2026-12-24 12:40 UTC", partial);
            const auto whole = keptOrMeasured(&store, key, sizes, false, measure);
            Assertions::require(whole.has_value() && !whole->kept && measured == 5 && whole->link.measures.size() == 2, "a kept measure that misses a size is made again");
            Assertions::assertTrue(first->when.size() == std::string_view{"2026-12-24 12:40 UTC"}.size() && first->when.ends_with(" UTC"), "a measure has its day and time");
        })
        .Execute();
}};

} // namespace
