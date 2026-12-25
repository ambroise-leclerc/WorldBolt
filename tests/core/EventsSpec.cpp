// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/core
// Role: scenarios for worldbolt.events: the stream the engine publishes in, and the replay that
//       turns events back into counts.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.events.file;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace std::chrono_literals;
using speclab::core::Assertions;

const speclab::Register numbersAndKeeps{"A stream numbers what is published and keeps the latest", "core,unit", [] {
    return speclab::Test("CORE-EVT-001")
        .Then("names have one number each, events a sequence without a gap and a time that does not go back, and only the latest are kept", [] {
            EventStream stream{4};
            const std::uint32_t card = stream.name("a card");
            const std::uint32_t kernel = stream.name("linear");
            Assertions::assertTrue(card != 0 && kernel != 0 && card != kernel, "two names have two numbers, and neither is the empty name's");
            Assertions::assertEqual(card, stream.name("a card"));
            Assertions::assertEqual(0U, stream.name(""));
            Assertions::assertTrue(stream.nameOf(kernel) == "linear" && stream.nameOf(999).empty(), "a number gives its name back");
            Assertions::assertTrue(stream.domainName(0) == "host memory" && stream.domainName(7) == "memory domain 7",
                                   "a domain nobody described is named by its number");
            stream.describeDomain(7, "memory of a card");
            Assertions::assertTrue(stream.domainName(7) == "memory of a card", "a described domain has its description");

            Assertions::assertEqual(0U, stream.published());
            Assertions::assertTrue(stream.from(0).empty(), "nothing was published yet");
            for (std::uint64_t i = 0; i < 6; ++i) {
                // Whoever publishes does not choose the place of an event in the stream.
                stream.publish({.sequence = 99, .kind = EventKind::Placed, .executor = card, .bytes = 10 + i});
            }
            Assertions::assertEqual(6U, stream.published());
            const auto kept = stream.from(0);
            Assertions::assertEqual(4U, kept.size());
            for (std::size_t i = 0; i < kept.size(); ++i) {
                Assertions::assertEqual(2 + i, kept[i].sequence);
                Assertions::assertEqual(12 + i, kept[i].bytes);
                Assertions::assertTrue(i == 0 || kept[i].at >= kept[i - 1].at, "time does not go back");
            }
            Assertions::assertEqual(1U, stream.from(5).size());
            Assertions::assertEqual(5U, stream.from(5).front().sequence);
            Assertions::assertTrue(stream.from(6).empty() && stream.from(1000).empty(), "there is nothing after the last event");
            // The totals are of every event, the dropped ones too.
            Assertions::assertEqual(6U, stream.totals().events);
            Assertions::assertEqual(10 + 11 + 12 + 13 + 14 + 15, stream.totals().executors.at(card).bytesPlaced);
        })
        .Execute();
}};

const speclab::Register replays{"A sequence of events is replayed into what it amounts to", "core,unit", [] {
    return speclab::Test("CORE-EVT-002")
        .Then("each kind of event adds to its count, what is held is what was taken less what was given back, and two totals give what happened between them", [] {
            EventStream stream;
            const std::uint32_t card = stream.name("a card");
            const std::uint32_t host = stream.name("the processor");
            const std::uint32_t predict = stream.name("predict");
            stream.publish({.kind = EventKind::Reserved, .executor = card, .domain = 1, .bytes = 4096});
            stream.publish({.kind = EventKind::Placed, .executor = card, .domain = 1, .bytes = 1000});
            stream.publish({.kind = EventKind::Kernel, .executor = card, .count = 250});
            stream.publish({.kind = EventKind::Kernel, .executor = card, .count = 250});
            stream.publish({.kind = EventKind::Batch, .executor = card, .count = 2, .took = 3ms});
            const Totals middle = stream.totals();
            stream.publish({.kind = EventKind::Fetched, .executor = card, .domain = 1, .bytes = 600});
            stream.publish({.kind = EventKind::Kernel, .executor = host, .count = 10, .took = 2ms});
            stream.publish({.kind = EventKind::Reserved, .executor = card, .domain = 1, .bytes = 1024});
            stream.publish({.kind = EventKind::Released, .executor = card, .domain = 1, .bytes = 4096});
            stream.publish({.kind = EventKind::HandedOver, .executor = card, .domain = 1, .count = 1});
            stream.publish({.kind = EventKind::Drawn, .executor = card, .count = 64});
            stream.publish({.kind = EventKind::Part, .what = predict, .took = 5ms});
            stream.publish({.kind = EventKind::Part, .what = predict, .took = 7ms});

            const auto events = stream.from(0);
            const Totals replayed = replay(events);
            Assertions::assertTrue(replayed == stream.totals(), "the replay of the events is the totals of the stream");
            Assertions::assertEqual(13U, replayed.events);
            const ExecutorTotals expectedCard{.bytesPlaced = 1000, .bytesFetched = 600, .kernels = 2, .drawn = 1, .batches = 1, .imagesHandedOver = 1, .computing = 3ms, .longest = 3ms};
            Assertions::assertTrue(replayed.executors.at(card) == expectedCard, "the card's counts are those of its events");
            const ExecutorTotals expectedHost{.kernels = 1, .computing = 2ms, .longest = 2ms};
            Assertions::assertTrue(replayed.executors.at(host) == expectedHost, "the processor's counts are those of its events");
            Assertions::assertEqual(1024, replayed.held.at(1));
            Assertions::assertEqual(4096 + 1024, replayed.mostHeld.at(1));
            const PartTotals expectedPart{.times = 2, .total = 12ms, .longest = 7ms};
            Assertions::assertTrue(replayed.parts.at(predict) == expectedPart, "a part has its number of times, its total and its longest time");

            // A replay of the first events only is the totals as they were then.
            Assertions::assertTrue(replay(std::span{events}.first(5)) == middle, "a replay up to an event is the state at that event");

            const Totals after = since(stream.totals(), middle);
            Assertions::assertEqual(8U, after.events);
            // The longest wait is the stream's: a peak is not taken apart.
            const ExecutorTotals laterCard{.bytesFetched = 600, .drawn = 1, .imagesHandedOver = 1, .longest = 3ms};
            Assertions::assertTrue(after.executors.at(card) == laterCard, "between the two, the card fetched and handed over");
            Assertions::assertEqual(1024 - 4096, after.held.at(1));
            Assertions::assertEqual(2U, after.parts.at(predict).times);
        })
        .Execute();
}};

const speclab::Register saysTheLink{"The link a transfer went over is said by its event, and transfers are counted by link and by size", "core,unit", [] {
    return speclab::Test("CORE-EVT-006")
        .Then("placed goes from host memory and fetched back to it; nothing else goes over a link; each link has its transfers by powers of two, and the size most of its bytes went by", [] {
            Assertions::assertTrue(linkOf({.kind = EventKind::Placed, .domain = 3}) == LinkEnds{.from = 0, .to = 3} && linkOf({.kind = EventKind::Fetched, .domain = 3}) == LinkEnds{.from = 3, .to = 0},
                                   "a link has a direction");
            for (const EventKind other : {EventKind::Kernel, EventKind::Drawn, EventKind::Batch, EventKind::Reserved, EventKind::Released, EventKind::HandedOver, EventKind::Part}) {
                Assertions::assertTrue(!linkOf({.kind = other, .domain = 3}), std::format("'{}' moves nothing from one memory to another", toString(other)));
            }
            Assertions::assertTrue(!linkOf({.kind = EventKind::Placed, .domain = 0}), "nor does what is placed where it is");
            Assertions::assertTrue(linkOf({.kind = EventKind::Read, .domain = 0}) == LinkEnds{.from = fileEnd, .to = hostMemory} && EventStream{}.domainName(fileEnd) == "a file", "what is read comes from a file");

            EventStream stream;
            const auto moves = [&](EventKind kind, std::uint32_t domain, std::uint64_t bytes) { stream.publish({.kind = kind, .executor = 1, .domain = domain, .bytes = bytes}); };
            for (int time = 0; time < 100; ++time) {
                moves(EventKind::Placed, 1, 16);
            }
            moves(EventKind::Placed, 1, 1024);
            moves(EventKind::Placed, 1, 2047);
            moves(EventKind::Placed, 1, 2048);
            const Totals before = stream.totals();
            moves(EventKind::Placed, 1, 1024);
            moves(EventKind::Placed, 2, 1 << 20);
            moves(EventKind::Fetched, 1, 700);
            const Totals all = stream.totals();
            Assertions::assertEqual(3U, all.links.size());
            const LinkTotals& toFirst = all.links.at({.from = 0, .to = 1});
            Assertions::assertTrue(toFirst.transfers == 104 && toFirst.bytes == 1600 + 1024 + 2047 + 2048 + 1024 && toFirst.largest == 2048 && toFirst.bySize.size() == 3 &&
                                       toFirst.bySize.at(4) == LinkTotals::Size{.transfers = 100, .bytes = 1600} && toFirst.bySize.at(10) == LinkTotals::Size{.transfers = 3, .bytes = 4095} &&
                                       toFirst.bySize.at(11) == LinkTotals::Size{.transfers = 1, .bytes = 2048},
                                   "its transfers, by size");
            Assertions::assertEqual(4095U / 3U, toFirst.usualBytes()); // most transfers are of 16 bytes, and most bytes are not
            Assertions::assertTrue(LinkTotals{}.usualBytes() == 0, "nothing moved by no size");
            std::uint64_t over = 0;
            for (const auto& [ends, link] : all.links) {
                over += link.bytes;
            }
            Assertions::assertEqual(all.executors.at(1).bytesPlaced + all.executors.at(1).bytesFetched, over);

            const Totals after = since(all, before);
            const LinkTotals& since = after.links.at({.from = 0, .to = 1});
            Assertions::assertTrue(since.transfers == 1 && since.bytes == 1024 && since.usualBytes() == 1024 && since.bySize.size() == 1 && since.largest == 2048,
                                   "between two totals, what went over it in between; the largest is that of the stream");
            Assertions::assertTrue(replay(stream.from(0)) == all, "and a replay gives the same");
        })
        .Execute();
}};

using worldbolt::test::TempFile;

std::string readText(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    return {std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
}

void writeText(const std::filesystem::path& path, std::string_view text) {
    std::ofstream file{path, std::ios::binary | std::ios::trunc};
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
}

const speclab::Register writtenAndReadBack{"The events of a stream are written to a file and read back as they were", "core,unit", [] {
    return speclab::Test("CORE-EVT-003")
        .Then("written a part at a time, every event is read back with its numbers and their names, and replays to the totals of the stream", [] {
            const TempFile file{"events.wbevents"};
            EventStream stream;
            const std::uint32_t card = stream.name("a card\twith a tab in its name");
            const std::uint32_t linear = stream.name("linear");
            const std::uint32_t predict = stream.name("predict");
            stream.describeDomain(3, "the memory of a card");
            auto writer = EventsWriter::create(file.path());
            Assertions::require(writer.has_value(), "the file must be creatable");
            Assertions::require(writer->drain(stream).has_value() && writer->written() == 0, "a stream with no event writes none");
            stream.publish({.kind = EventKind::Reserved, .executor = card, .domain = 3, .bytes = 4096});
            stream.publish({.kind = EventKind::Placed, .executor = card, .domain = 3, .bytes = 4096});
            Assertions::require(writer->drain(stream).has_value(), "the first part must be written");
            Assertions::assertEqual(2U, writer->written());
            stream.publish({.kind = EventKind::Kernel, .executor = card, .what = linear, .count = 1024});
            stream.publish({.kind = EventKind::Batch, .executor = card, .count = 1, .took = 1500us});
            stream.publish({.kind = EventKind::Fetched, .executor = card, .domain = 3, .bytes = 512});
            stream.publish({.kind = EventKind::Part, .what = predict, .took = 2ms});
            stream.publish({.kind = EventKind::Released, .executor = card, .domain = 3, .bytes = 4096});
            Assertions::require(writer->drain(stream).has_value() && writer->drain(stream).has_value(), "the rest must be written, and nothing twice");
            Assertions::assertTrue(writer->written() == 7 && writer->lost() == 0, "seven events, none lost");
            Assertions::require(writer->close().has_value(), "the file must close");

            const auto read = readEvents(file.path());
            Assertions::require(read.has_value(), "the file must be read: {}", read ? "" : read.error().message);
            const std::vector<Event> published = stream.from(0);
            Assertions::assertTrue(read->events == published, "every event is read back as it was published: its sequence, its time and its fields");
            Assertions::assertTrue(read->lost == 0, "nothing is said to be lost");
            Assertions::assertTrue(replay(read->events) == stream.totals(), "replayed, the file gives the totals of the stream");
            Assertions::assertEqual("a card with a tab in its name", read->names.at(card));
            Assertions::assertTrue(read->names.at(linear) == "linear" && read->names.at(predict) == "predict" && read->names.size() == 3, "the names the numbers stand for");
            Assertions::assertTrue(read->domains.size() == 1 && read->domains.at(3) == "the memory of a card", "and what the memory domain is");

            // The documented layout: the signature, then a name or a domain before the first event that carries it.
            const std::string text = readText(file.path());
            Assertions::assertTrue(text.starts_with("WBEVENTS 1\nn\t1\ta card with a tab in its name\nd\t3\tthe memory of a card\ne\t0\t"), std::format("the first lines: {}", text.substr(0, 90)));
            Assertions::assertTrue(text.contains("\treserved\t1\t0\t3\t4096\t0\t0\n") && text.contains("\tbatch\t1\t0\t0\t0\t1\t1500000\n") &&
                                       text.contains("\tpart\t0\t3\t0\t0\t0\t2000000\n"),
                                   "an event is its nine fields, its kind as a word and its times in nanoseconds");
            Assertions::assertEqual(1 + 3 + 1 + 7, std::ranges::count(text, '\n'));
            for (const EventKind kind : {EventKind::Placed, EventKind::Fetched, EventKind::Kernel, EventKind::Drawn, EventKind::Batch, EventKind::Reserved,
                                         EventKind::Released, EventKind::HandedOver, EventKind::Part}) {
                Assertions::assertTrue(eventKindOf(toString(kind)) == kind, "every kind has a word that reads back as it");
            }
            Assertions::assertTrue(!eventKindOf("moved").has_value(), "and a word that is none reads as none");
        })
        .Execute();
}};

const speclab::Register saysWhatItLost{"A file of events says what the stream no longer kept", "core,unit", [] {
    return speclab::Test("CORE-EVT-004")
        .Then("events dropped by the stream before they were written are a gap in the file, counted by the writer and by the reader", [] {
            const TempFile file{"gap.wbevents"};
            EventStream stream{4}; // keeps the last four
            const std::uint32_t kernel = stream.name("k");
            auto writer = EventsWriter::create(file.path());
            Assertions::require(writer.has_value(), "the file must be creatable");
            stream.publish({.kind = EventKind::Kernel, .what = kernel, .count = 1});
            Assertions::require(writer->drain(stream).has_value(), "the first event must be written");
            for (std::uint64_t count = 2; count <= 10; ++count) {
                stream.publish({.kind = EventKind::Kernel, .what = kernel, .count = count});
            }
            Assertions::require(writer->drain(stream).has_value() && writer->close().has_value(), "what is left must be written");
            // Ten were published; the first was written, then the stream kept only the last four of the nine others.
            Assertions::assertTrue(writer->written() == 5 && writer->lost() == 5, std::format("five written and five lost, not {} and {}", writer->written(), writer->lost()));
            const auto read = readEvents(file.path());
            Assertions::require(read.has_value(), "the file must be read");
            Assertions::assertTrue(read->events.size() == 5 && read->lost == 5, "the reader counts the same");
            Assertions::assertTrue(read->events[0].sequence == 0 && read->events[1].sequence == 6 && read->events[4].count == 10, "what is there is what was kept");
            Assertions::assertTrue(readText(file.path()).contains("\nl\t6\t5\n"), "the gap is a line of its own: five events before the seventh");
            // The totals of such a file are of what it holds: fewer kernels than the stream counted.
            Assertions::assertTrue(replay(read->events).events == 5 && stream.totals().events == 10, "the file does not pass for the whole stream");
        })
        .Execute();
}};

const speclab::Register refusesBadEvents{"A file that is not a sound events file is refused", "core,robustness", [] {
    return speclab::Test("CORE-EVT-005")
        .Then("another signature, a line that says nothing, a field that is not what it should be, events out of order and a line too long are Format errors", [] {
            const TempFile file{"bad.wbevents"};
            const std::string sound = "WBEVENTS 1\nn\t1\tcard\nd\t0\thost memory\ne\t0\t10\tplaced\t1\t0\t0\t64\t0\t0\ne\t1\t20\tkernel\t1\t0\t0\t0\t8\t5\n";
            writeText(file.path(), sound);
            const auto read = readEvents(file.path());
            Assertions::require(read.has_value() && read->events.size() == 2, "the sound file must be read");
            const auto refused = [&](std::string text, std::string_view what) {
                writeText(file.path(), text);
                const auto bad = readEvents(file.path());
                Assertions::require(!bad.has_value() && bad.error().code == ErrorCode::Format, "{} must be a Format error", what);
            };
            refused("", "an empty file");
            refused("WBEVENTS 2\n", "another version");
            refused("WBREC002\n", "another kind of file");
            refused(sound + "x\t1\t2\n", "a line of a kind the file does not have");
            refused(sound + "e\t2\t30\tkernel\t1\t0\t0\t0\t8\n", "an event with a field missing");
            refused(sound + "e\t2\t30\tmoved\t1\t0\t0\t0\t8\t5\n", "a kind that is none");
            refused(sound + "e\t2\t30\tkernel\t1\t0\t0\t-4\t8\t5\n", "a negative number of bytes");
            refused(sound + "e\t2\t30\tkernel\t99999999999\t0\t0\t0\t8\t5\n", "an executor past the largest number of a name");
            refused(sound + "e\t1\t30\tkernel\t1\t0\t0\t0\t8\t5\n", "an event with the sequence of the one before");
            refused(sound + "n\tcard\n", "a name without its number");
            // A file that misses events says so exactly, or is refused: it cannot pass for the whole stream.
            const std::string fifth = "e\t5\t30\tkernel\t1\t0\t0\t0\t8\t5\n";
            refused(sound + fifth, "events that skip three with no gap");
            refused(sound + "l\t5\t0\n" + fifth, "a gap of no event");
            refused(sound + "l\t1\t1\n" + fifth, "a gap before an event already read");
            refused(sound + "l\t5\t2\n" + fifth, "a gap that accounts for two events of the three missing");
            refused(sound + "l\t6\t4\n" + fifth, "a gap that does not end at the event that follows it");
            refused(sound + "l\t5\t3\n", "a gap with no event after it");
            refused(sound + "l\t5\t3\nl\t8\t3\n" + fifth, "two gaps in a row");
            refused("WBEVENTS 1\n" + fifth, "a first event that is not the first, with no gap");
            writeText(file.path(), sound + "l\t5\t3\n" + fifth);
            const auto gapped = readEvents(file.path());
            Assertions::require(gapped.has_value() && gapped->lost == 3 && gapped->events.size() == 3 && gapped->events.back().sequence == 5,
                                "a gap that accounts for exactly what is missing is read");
            refused(sound + std::string(100000, 'x'), "a last line too long, with no end");
            // A byte of zero does not end a line: what follows it is read, and refused.
            using namespace std::string_literals;
            refused(sound + "e\t2\t30\tkernel\t1\t0\t0\t0\t8\t5\0\tmore\n"s, "an event followed by a byte of zero and more");
            refused(sound + "n\t2\ta\0name\n"s, "a name with a byte of zero in it");
            refused(sound + "n\t2\t" + std::string(5000, 'x') + "\n", "a line longer than an events file has");
            Assertions::assertTrue(readEvents("/nonexistent/events").error().code == ErrorCode::Io, "a file that cannot be opened is an Io error");
        })
        .Execute();
}};

} // namespace
