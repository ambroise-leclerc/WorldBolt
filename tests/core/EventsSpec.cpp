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

} // namespace
