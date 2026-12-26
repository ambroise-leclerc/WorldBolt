// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for what the backends publish (ADR-017, point 7). What a backend on an adapter
//       says it did is compared with the counters it keeps, which other scenarios check, and
//       with sizes that are known; a backend in host memory is watched, and what the watching
//       publishes is compared with what was asked. A machine or a build without Vulkan has
//       nothing to publish from an adapter: the refusal has its own scenario.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.watched;
import worldbolt.compute.avx2;
import worldbolt.compute.host;
import worldbolt.compute.lanes;
import worldbolt.compute.vulkan;
import worldbolt.compute.vulkan.backend;

namespace {

using namespace worldbolt;
using namespace worldbolt::compute;
using speclab::core::Assertions;

Tensor ramp(std::vector<std::size_t> shape, float step) {
    auto tensor = Tensor::create(std::move(shape));
    Assertions::require(tensor.has_value(), "the tensor must be creatable");
    const auto values = *tensor->floats();
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(i % 17) * step - 0.5F;
    }
    return *tensor;
}

const speclab::Register adapterTellsWhatItDoes{"What an adapter publishes agrees with its counters, and its memory comes back", "compute,integration", [] {
    return speclab::Test("CMP-EVT-001")
        .Then("the replay of its events gives its counters, what it holds is at least what was placed, and nothing is held once its tensors are gone", [] {
            const auto adapters = enumerateVulkanAdapters();
            if (!adapters) {
                return; // no adapter publishes on this machine: CMP-VKB-001 checks the refusal
            }
            constexpr std::uint32_t domainOfTheTest = 5; // not the host's: what is taken on the adapter is told apart
            for (std::size_t index = 0; index < adapters->size(); ++index) {
                const auto events = std::make_shared<EventStream>();
                auto created = VulkanBackend::create(index, DomainId{domainOfTheTest}, events);
                if (!created) {
                    continue;
                }
                Assertions::assertEqual(0U, events->published());
                {
                    const VulkanBackend& vulkan = **created;
                    const std::uint32_t executor = events->name(vulkan.device());
                    Assertions::assertTrue(events->domainName(domainOfTheTest).contains("memory of"), "the adapter described its memory");
                    const Tensor input = ramp({16, 8}, 0.05F);
                    const Tensor weight = ramp({4, 8}, 0.03F);
                    const Tensor bias = ramp({4}, 0.1F);
                    const auto placedInput = vulkan.place(input);
                    const auto placedWeight = vulkan.place(weight);
                    const auto placedBias = vulkan.place(bias);
                    Assertions::require(placedInput && placedWeight && placedBias, "the operands must be placed");
                    const std::int64_t placedBytes = (16 * 8 + 4 * 8 + 4) * 4;
                    Assertions::assertTrue(events->totals().held[domainOfTheTest] >= placedBytes,
                                           "the adapter holds at least what was placed on it");
                    const auto hidden = vulkan.linear(*placedInput, *placedWeight, *placedBias);
                    Assertions::require(hidden.has_value(), "the layer must be accepted");
                    const auto activated = vulkan.gelu(*hidden);
                    Assertions::require(activated.has_value(), "the activation must be accepted");
                    Assertions::assertEqual(0U, events->totals().executors[executor].batches);
                    const auto fetched = vulkan.fetch(*activated);
                    Assertions::require(fetched.has_value(), "the result must be fetched");
                    if (const auto formats = vulkan.exportFormats(); formats) {
                        const auto image = vulkan.exportImage(*activated, 8, 8, formats->front());
                        Assertions::require(image.has_value(), "the result must be handed over as an image");
                        vulkan.releaseImage(image->ticket);
                    }
                    const auto pixels = vulkan.drawToHost(*activated, 4, 4);
                    Assertions::require(pixels.has_value(), "the result must be drawn");

                    // The replay of what was published is what the backend counted.
                    const auto published = events->from(0);
                    Assertions::assertEqual(events->published(), published.size());
                    const Totals totals = replay(published);
                    const VulkanBackend::Activity activity = vulkan.activity();
                    const ExecutorTotals& told = totals.executors.at(executor);
                    Assertions::assertEqual(activity.bytesPlaced, told.bytesPlaced);
                    Assertions::assertEqual(activity.bytesFetched, told.bytesFetched);
                    // A dispatch is an operation or a drawing: the linear layer and its activation, then two scenes of a ground and an image.
                    Assertions::assertEqual(activity.dispatches, told.kernels + told.drawn);
                    Assertions::assertEqual(2U, told.kernels);
                    Assertions::assertEqual(activity.submissions, told.batches);
                    Assertions::assertEqual(activity.imagesExported, told.imagesHandedOver);
                    Assertions::assertEqual(static_cast<std::uint64_t>(placedBytes), told.bytesPlaced);
                    Assertions::assertEqual(16 * 4 * 4 + 4 * 4 * 4, told.bytesFetched);
                    // By link: three operands one way, a result and a drawing the other, between host memory and that of the adapter.
                    Assertions::assertEqual(2U, totals.links.size());
                    const LinkTotals& there = totals.links.at({.from = hostMemory, .to = domainOfTheTest});
                    const LinkTotals& back = totals.links.at({.from = domainOfTheTest, .to = hostMemory});
                    Assertions::assertTrue(there.transfers == 3 && there.bytes == activity.bytesPlaced && there.largest == 16 * 8 * 4 && back.transfers == 2 && back.bytes == activity.bytesFetched,
                                           "each transfer is over the link of its direction");
                    Assertions::assertTrue(told.computing > std::chrono::nanoseconds{0}, "waiting for a batch took time");
                    Assertions::assertEqual(1U, totals.executors.size());

                    // Each kernel is named, and a batch counts the kernels handed over with it.
                    std::uint64_t kernelsInBatches = 0;
                    std::vector<std::string> kernels;
                    for (const Event& event : published) {
                        if (event.kind == EventKind::Kernel || event.kind == EventKind::Drawn) {
                            Assertions::assertTrue((event.kind == EventKind::Drawn) == (events->nameOf(event.what) == "fill" || events->nameOf(event.what) == "tile"),
                                                   "what draws is told apart from what computes");
                            kernels.push_back(events->nameOf(event.what));
                        } else if (event.kind == EventKind::Batch) {
                            kernelsInBatches += event.count;
                        }
                    }
                    Assertions::assertEqual(told.kernels + told.drawn, kernelsInBatches);
                    Assertions::assertTrue(kernels.size() >= 3 && kernels[0] == "linear" && kernels[1] == "gelu" && kernels.back() == "tile",
                                           "the kernels are published by name, in the order they were asked");
                }
                // The backend and every tensor are gone: what was taken was given back, in both memories.
                created->reset();
                const Totals atTheEnd = events->totals();
                for (const auto& [domain, held] : atTheEnd.held) {
                    Assertions::assertEqual(0, held);
                    Assertions::assertTrue(atTheEnd.mostHeld.at(domain) > 0, "what is given back had been taken");
                }
                Assertions::assertTrue(atTheEnd.held.contains(domainOfTheTest) && atTheEnd.held.contains(hostDomain.value),
                                       "memory was taken on the adapter, and in host memory to move bytes through");
            }
        })
        .Execute();
}};

const speclab::Register adapterTimesParts{"An adapter writes the time of a part of what it is asked, on its own clock", "compute,integration", [] {
    return speclab::Test("CMP-EVT-004")
        .Then("a part is said once, when its batch is done, with no more time than the batch was waited for; one cut by the end of a batch is said once, whole; one left open is not said; and what is computed is the same", [] {
            Assertions::assertTrue(!ReferenceBackend{}.timesParts(), "a backend that computes at once leaves the clock to whoever asks");
            ReferenceBackend{}.startPart("nothing");
            ReferenceBackend{}.endPart();
            const auto adapters = enumerateVulkanAdapters();
            if (!adapters) {
                return; // no adapter keeps time on this machine: CMP-VKB-001 checks the refusal
            }
            for (std::size_t index = 0; index < adapters->size(); ++index) {
                const auto silent = VulkanBackend::create(index, DomainId{5});
                const auto events = std::make_shared<EventStream>();
                const auto created = VulkanBackend::create(index, DomainId{5}, events);
                if (!silent || !created) {
                    continue;
                }
                Assertions::assertTrue(!(*silent)->timesParts(), "without a stream there is nowhere to say it");
                const VulkanBackend& vulkan = **created;
                if (!vulkan.timesParts()) {
                    std::println("{} keeps no time for its queue: nothing is said of a part", vulkan.device());
                    continue;
                }
                const auto large = vulkan.place(ramp({1024, 1024}, 0.01F));
                const auto bias = vulkan.place(ramp({1024}, 0.1F));
                const auto small = vulkan.place(ramp({4, 4}, 0.2F));
                Assertions::require(large.has_value() && bias.has_value() && small.has_value(), "the operands must be placed");
                const auto partsSince = [&](const Totals& before) {
                    const Totals during = since(events->totals(), before);
                    std::map<std::string, PartTotals> named;
                    for (const auto& [part, took] : during.parts) {
                        if (took.times > 0) {
                            named[events->nameOf(part)] = took;
                        }
                    }
                    return std::pair{named, during};
                };
                const auto waited = [&](std::uint64_t from) {
                    std::chrono::nanoseconds whole{0};
                    std::size_t batches = 0;
                    for (const Event& event : events->from(from)) {
                        if (event.kind == EventKind::Batch) {
                            whole += event.took;
                            ++batches;
                        }
                    }
                    return std::pair{whole, batches};
                };
                Assertions::require(vulkan.fetch(*small).has_value(), "what was placed is on the adapter before anything is timed");

                // Two parts of one batch, one with a thousand million products, one with sixteen numbers.
                {
                    const Totals before = events->totals();
                    const std::uint64_t from = events->published();
                    vulkan.startPart("heavy");
                    const auto product = vulkan.linear(*large, *large, *bias);
                    vulkan.endPart();
                    vulkan.startPart("light");
                    const auto unit = vulkan.gelu(*small);
                    vulkan.endPart();
                    vulkan.endPart(); // nothing is open: nothing happens
                    Assertions::assertTrue(partsSince(before).first.empty(), "nothing is known before the adapter is done");
                    const auto read = vulkan.fetch(*unit);
                    Assertions::require(product.has_value() && read.has_value(), "the adapter must compute");
                    const auto [parts, during] = partsSince(before);
                    const auto [whole, batches] = waited(from);
                    Assertions::require(parts.size() == 2 && parts.at("heavy").times == 1 && parts.at("light").times == 1, "each part is said once: {}", parts.size());
                    const auto heavy = parts.at("heavy").total;
                    const auto light = parts.at("light").total;
                    std::println("{}: a product of matrices of 1024 took {:.3f} ms and a unit of 16 numbers {:.4f} ms on its clock, in {} batch waited for {:.3f} ms", vulkan.device(),
                                 std::chrono::duration<double, std::milli>(heavy).count(), std::chrono::duration<double, std::milli>(light).count(), batches,
                                 std::chrono::duration<double, std::milli>(whole).count());
                    Assertions::assertTrue(heavy + light <= whole, "the parts of a batch take no more than the batch was waited for");
                    Assertions::assertTrue(heavy > 2 * light && heavy > std::chrono::nanoseconds{0}, "and the heavy one takes longer than the light one");
                    const auto expected = ReferenceBackend{}.gelu(ramp({4, 4}, 0.2F));
                    Assertions::require(expected.has_value(), "the reference must compute");
                    for (std::size_t i = 0; i < 16; ++i) {
                        Assertions::assertNear((*expected->floats())[i], (*read->floats())[i], 1e-5F, "timing a part changes nothing of what is computed");
                    }
                }
                // A part of 600 kernels is cut twice: a batch holds 256. The part that follows it starts in the batch that has its end.
                {
                    const Totals before = events->totals();
                    const std::uint64_t from = events->published();
                    const auto lap = [&](std::string_view name, int kernels) {
                        vulkan.startPart(name);
                        Tensor carried = *large;
                        for (int kernel = 0; kernel < kernels; ++kernel) {
                            auto next = vulkan.clamp(carried, -1.0F, 1.0F);
                            Assertions::require(next.has_value(), "the adapter must compute");
                            carried = std::move(*next);
                        }
                        vulkan.endPart();
                        return carried;
                    };
                    static_cast<void>(lap("long", 600));
                    const Tensor last = lap("short", 10);
                    Assertions::require(vulkan.fetch(last).has_value(), "the adapter must finish");
                    const auto parts = partsSince(before).first;
                    const auto [whole, batches] = waited(from);
                    Assertions::require(parts.size() == 2 && parts.at("long").times == 1 && parts.at("short").times == 1 && batches == 3, "each is said once, over three batches: {}", batches);
                    std::println("{}: 600 kernels took {:.3f} ms over {} batches, and the 10 that follow {:.3f} ms", vulkan.device(),
                                 std::chrono::duration<double, std::milli>(parts.at("long").total).count(), batches,
                                 std::chrono::duration<double, std::milli>(parts.at("short").total).count());
                    Assertions::assertTrue(parts.at("long").total + parts.at("short").total <= whole, "the pieces are within the batches");
                    // Sixty times the kernels: were a piece lost, or given to the part that follows, this would not hold.
                    Assertions::assertTrue(parts.at("long").total > 20 * parts.at("short").total, "the pieces of the part are added, and none goes to the next");
                }
                // A window draws on the same adapter from a thread of its own: a drawing asked in the middle of a part is not in its time.
                {
                    const std::uint64_t from = events->published();
                    const Totals before = events->totals();
                    vulkan.startPart("around a drawing");
                    const auto one = vulkan.gelu(*small);
                    const std::vector<VulkanBackend::Shape> shapes(60, {.x0 = 0.0F, .y0 = 0.0F, .x1 = 1024.0F, .y1 = 1024.0F, .radius = 4.0F, .colour = 0x40FFFFFFU});
                    const auto drawn = vulkan.drawDrawingToHost({.shapes = shapes}, 1024, 1024);
                    Assertions::require(one.has_value() && drawn.has_value(), "the adapter must draw: {}", drawn ? "" : drawn.error().message);
                    const auto two = vulkan.gelu(*one);
                    vulkan.endPart();
                    Assertions::require(two.has_value() && vulkan.fetch(*two).has_value(), "the adapter must compute");
                    const auto parts = partsSince(before).first;
                    const auto whole = waited(from).first;
                    Assertions::require(parts.size() == 1 && parts.at("around a drawing").times == 1, "the part is said once");
                    std::println("{}: two units of 16 numbers with a drawing between them took {:.4f} ms, in batches waited for {:.3f} ms", vulkan.device(),
                                 std::chrono::duration<double, std::milli>(parts.at("around a drawing").total).count(), std::chrono::duration<double, std::milli>(whole).count());
                    Assertions::assertTrue(4 * parts.at("around a drawing").total < whole, "the drawing is not in the time of the part");
                }
                // A part left open by another is not said, nor is what it had taken given to the other.
                {
                    const std::uint64_t from = events->published();
                    const Totals before = events->totals();
                    vulkan.startPart("left");
                    const auto one = vulkan.linear(*large, *large, *bias);
                    vulkan.startPart("kept");
                    const auto two = vulkan.gelu(*small);
                    vulkan.endPart();
                    Assertions::require(one.has_value() && two.has_value() && vulkan.fetch(*two).has_value(), "the adapter must compute");
                    vulkan.startPart("never ended");
                    const auto three = vulkan.gelu(*small);
                    Assertions::require(three.has_value() && vulkan.fetch(*three).has_value(), "the adapter must compute");
                    // One that failed is dropped, in the batch it started in and once that batch is done.
                    vulkan.startPart("dropped");
                    const auto five = vulkan.gelu(*small);
                    vulkan.dropPart();
                    vulkan.dropPart(); // nothing is open: nothing happens
                    vulkan.startPart("dropped later");
                    const auto six = vulkan.linear(*large, *large, *bias);
                    Assertions::require(five.has_value() && six.has_value() && vulkan.fetch(*six).has_value(), "the adapter must compute");
                    vulkan.dropPart();
                    vulkan.startPart("after it");
                    const auto four = vulkan.gelu(*small);
                    vulkan.endPart();
                    Assertions::require(four.has_value() && vulkan.fetch(*four).has_value(), "the adapter must compute");
                    const auto parts = partsSince(before).first;
                    Assertions::assertTrue(parts.size() == 2 && parts.contains("kept") && parts.contains("after it"), "a part that was not ended, or that was dropped, is not said");
                    Assertions::assertTrue(4 * parts.at("after it").total < waited(from).first, "and what it had taken, two products of large matrices, is given to no other");
                }
                // More parts than a batch times: the first are said, the others are not, and nothing fails.
                {
                    const Totals before = events->totals();
                    std::optional<Tensor> last;
                    for (int part = 0; part < 70; ++part) {
                        vulkan.startPart("many");
                        auto made = vulkan.gelu(*small);
                        vulkan.endPart();
                        Assertions::require(made.has_value(), "the adapter must compute");
                        last = std::move(*made);
                    }
                    Assertions::require(vulkan.fetch(*last).has_value(), "the adapter must finish");
                    Assertions::assertEqual(64U, partsSince(before).first.at("many").times);
                }
            }
        })
        .Execute();
}};

const speclab::Register processorIsWatched{"A backend in host memory is told of without knowing it", "compute,unit", [] {
    return speclab::Test("CMP-EVT-002")
        .Then("a watched backend gives what the backend gives, publishes each operation that succeeded with the size of its result, and nothing for a refusal; the memory of its results is said as it is taken and given back", [] {
            const auto events = std::make_shared<EventStream>();
            const auto reference = std::make_shared<const ReferenceBackend>();
            const WatchedBackend watched{reference, events};
            Assertions::assertTrue(watched.name() == "reference" && watched.domain() == hostDomain && watched.device().empty(),
                                   "it is the backend it watches, for whoever asks");
            Assertions::assertTrue(events->nameOf(watched.executor()) == "processor (reference backend)", "it names who computes");

            const Tensor input = ramp({6, 8}, 0.05F);
            const Tensor weight = ramp({4, 8}, 0.03F);
            const Tensor bias = ramp({4}, 0.1F);
            const auto same = [](const Result<Tensor>& first, const Result<Tensor>& second) {
                return first && second && std::ranges::equal(*first->floats(), *second->floats()) &&
                       std::ranges::equal(first->shape(), second->shape());
            };
            // What is placed stays where it is: no transfer is said, only the memory of the copy that was given, 6 x 8 floats, and its return.
            Assertions::assertTrue(watched.place(input).has_value() && watched.fetch(input).has_value(), "what is in host memory stays there");
            Assertions::assertTrue(events->published() == 2 && events->from(0)[0].kind == EventKind::Reserved && events->from(0)[0].bytes == 6 * 8 * 4 &&
                                       events->from(0)[1].kind == EventKind::Released && events->from(0)[1].bytes == 6 * 8 * 4,
                                   "a tensor given and let go is memory taken and given back");

            const auto hidden = watched.linear(input, weight, bias);
            Assertions::assertTrue(same(hidden, reference->linear(input, weight, bias)), "the layer is the reference's");
            Assertions::assertTrue(same(watched.gelu(*hidden), reference->gelu(*hidden)), "the activation is the reference's");
            Assertions::assertTrue(same(watched.add(*hidden, *hidden), reference->add(*hidden, *hidden)), "the sum is the reference's");
            const std::array<const Tensor*, 2> parts{&*hidden, &*hidden};
            Assertions::assertTrue(same(watched.concatenateColumns(parts), reference->concatenateColumns(parts)), "the concatenation is the reference's");
            const auto mean = watched.meanOfRows(*hidden);
            Assertions::assertTrue(same(mean, reference->meanOfRows(*hidden)), "the mean is the reference's");
            Assertions::assertTrue(same(watched.repeatRow(*mean, 3), reference->repeatRow(*mean, 3)), "the repetition is the reference's");
            Assertions::assertTrue(same(watched.clamp(*hidden, 0.0F, 1.0F), reference->clamp(*hidden, 0.0F, 1.0F)), "the clamp is the reference's");
            // The operations of a transformer are published as the others are.
            Assertions::assertTrue(same(watched.normaliseRows(*hidden, bias, bias, 1e-6F), reference->normaliseRows(*hidden, bias, bias, 1e-6F)),
                                   "the normalisation of rows is the reference's");
            Assertions::assertTrue(same(watched.attention(*hidden, *hidden, *hidden, 2), reference->attention(*hidden, *hidden, *hidden, 2)), "the attention is the reference's");
            Assertions::assertTrue(same(watched.turnPairs(*hidden, *hidden, *hidden), reference->turnPairs(*hidden, *hidden, *hidden)), "the turned pairs are the reference's");
            const Tensor apart = *Tensor::create({2, 6, 6});
            Assertions::assertTrue(same(watched.biasedAttention(*hidden, *hidden, *hidden, apart), reference->biasedAttention(*hidden, *hidden, *hidden, apart)), "the attention with a bias is the reference's");
            Assertions::assertTrue(!watched.attention(*hidden, *hidden, *hidden, 3).has_value(), "and what it refuses is refused");
            // Refused: not an operation, and not published.
            Assertions::assertTrue(!watched.add(input, weight).has_value() && !watched.clamp(input, 1.0F, 0.0F).has_value(),
                                   "what the backend refuses is refused");

            std::vector<Event> published = events->from(0);
            std::erase_if(published, [](const Event& event) { return event.kind != EventKind::Kernel; });
            const std::vector<std::pair<std::string, std::uint64_t>> expected{
                {"linear", 24},      {"gelu", 24},       {"add", 24},  {"concatenate_columns", 48}, {"mean_of_rows", 4},
                {"repeat_row", 12},  {"clamp", 24},      {"normalise_rows", 24}, {"attention", 24},   {"turn_pairs", 24}, {"biased_attention", 24}};
            Assertions::assertEqual(expected.size(), published.size());
            for (std::size_t i = 0; i < published.size(); ++i) {
                Assertions::assertTrue(published[i].kind == EventKind::Kernel && published[i].executor == watched.executor(),
                                       "each operation is a kernel of the watched backend");
                Assertions::assertTrue(events->nameOf(published[i].what) == expected[i].first, std::format("operation {} is {}", i, expected[i].first));
                Assertions::assertEqual(expected[i].second, published[i].count);
            }
            const Totals totals = events->totals();
            Assertions::assertEqual(11U, totals.executors.at(watched.executor()).kernels);
            // What is still held is what the scenario still holds: the layer, 6 x 4 floats, and the mean, 1 x 4.
            Assertions::assertEqual(std::int64_t{(24 + 4) * 4}, totals.held.at(hostDomain.value));
        })
        .Execute();
}};

/// A lane over bytes in memory, whose read of ticket 9 fails.
class SomeBytes final : public ReadLane {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "made-up"; }
    [[nodiscard]] std::uint64_t fileBytes() const noexcept override { return 1000; }
    [[nodiscard]] std::size_t alignment() const noexcept override { return 1; }
    [[nodiscard]] Result<void> submit(const ReadRequest& request) override {
        if (auto checked = check(request); !checked) {
            return checked;
        }
        if (request.ticket == 9) {
            ready_.push_back({.ticket = 9, .bytes = fail(ErrorCode::Io, "no")});
        } else {
            ready_.push_back({.ticket = request.ticket, .bytes = std::min<std::size_t>(request.destination.size(), 1000 - static_cast<std::size_t>(request.offset))});
        }
        return {};
    }
    [[nodiscard]] std::vector<ReadCompletion> wait() override { return std::exchange(ready_, {}); }
    [[nodiscard]] std::size_t pending() const override { return ready_.size(); }

private:
    std::vector<ReadCompletion> ready_;
};

const speclab::Register readsAreTold{"What a read lane brings is published, and which vector unit a backend asks for is said", "compute,unit", [] {
    return speclab::Test("CMP-EVT-006")
        .Then("each read that brought bytes is an event with those that arrived, over the link from a file; one refused or failed is none; the lane that is watched gives the same", [] {
            const auto events = std::make_shared<EventStream>();
            WatchedLane lane{std::make_unique<SomeBytes>(), events};
            Assertions::assertTrue(lane.name() == "made-up" && lane.fileBytes() == 1000 && lane.alignment() == 1 && lane.pending() == 0, "it is the lane it watches");
            std::vector<std::byte> room(400);
            Assertions::assertTrue(lane.submit({.offset = 0, .destination = room, .ticket = 1}).has_value() && lane.submit({.offset = 900, .destination = room, .ticket = 1}).has_value() &&
                                       lane.submit({.offset = 0, .destination = room, .ticket = 9}).has_value() && !lane.submit({.offset = 2000, .destination = room, .ticket = 4}).has_value(),
                                   "three are accepted and one is refused, as the lane does");
            Assertions::assertTrue(lane.pending() == 3 && events->published() == 0, "nothing arrived yet");
            const auto completions = lane.wait();
            Assertions::assertTrue(completions.size() == 3 && completions[1].bytes.value() == 100 && !completions[2].bytes.has_value(), "every completion is handed out");
            const auto published = events->from(0);
            Assertions::assertTrue(published.size() == 2 && published[0].kind == EventKind::Read && published[0].bytes == 400 && published[1].bytes == 100 && published[0].took.count() > 0 &&
                                       events->nameOf(published[0].executor) == "reads (made-up lane)",
                                   "two reads brought bytes");
            const Totals totals = events->totals();
            Assertions::assertTrue(totals.executors.at(lane.executor()).bytesRead == 500 && totals.links.size() == 1 && totals.links.at({.from = fileEnd, .to = hostMemory}).bytes == 500 &&
                                       totals.links.at({.from = fileEnd, .to = hostMemory}).transfers == 2,
                                   "they are counted over the link from a file");
        })
        .Then("a watched backend says in the stream what its operations ask of the processor; a backend on an adapter says nothing of it", [] {
            const auto events = std::make_shared<EventStream>();
            const WatchedBackend reference{std::make_shared<const ReferenceBackend>(), events};
            Assertions::assertTrue(events->executorDescription(reference.executor()) == "no operation asks for a vector unit" && events->executorDescription(999).empty(), "the reference asks for none");
            if (auto avx2 = Avx2Backend::create(probeProcessor().vectorUnits); avx2) {
                const WatchedBackend watched{std::move(*avx2), events};
                Assertions::assertTrue(events->executorDescription(watched.executor()).starts_with("the linear layer, and the products and sums of attention, ask for AVX2"), "and AVX2 says for which");
            }
        })
        .Execute();
}};

const speclab::Register processorMemoryIsCounted{"The host memory of a watched backend's tensors is counted from when it is taken until it is given back", "compute,unit", [] {
    return speclab::Test("CMP-EVT-003")
        .Then("a tensor given or computed is counted once, a copy of it as another, one that is moved is still one, and each is given back once; a tensor nobody counts is not said, and a counted tensor placed again is not counted twice", [] {
            const auto events = std::make_shared<EventStream>();
            const WatchedBackend watched{std::make_shared<const ReferenceBackend>(), events};
            const auto held = [&] {
                const Totals totals = events->totals();
                const auto found = totals.held.find(hostDomain.value);
                return found != totals.held.end() ? found->second : std::int64_t{0};
            };
            Tensor plain = ramp({16, 16}, 0.01F);
            const Tensor copyOfPlain = plain;
            Assertions::assertTrue(events->published() == 0 && copyOfPlain.elementCount() == 256, "a tensor no watched backend was given is nobody's to count");
            {
                auto placed = watched.place(std::move(plain));
                Assertions::require(placed.has_value(), "the tensor must be placed");
                Assertions::assertEqual(std::int64_t{1024}, held());
                {
                    const Tensor copied = *placed; // its elements are copied: they take as much again
                    Assertions::assertTrue(held() == 2048 && copied.elementCount() == 256, "a copy is counted as another");
                }
                Assertions::assertEqual(std::int64_t{1024}, held());
                Tensor moved = std::move(*placed); // its elements are handed on
                Assertions::assertEqual(std::int64_t{1024}, held());
                auto again = watched.place(std::move(moved));
                Assertions::require(again.has_value() && held() == 1024, "a tensor that is counted, placed again, is still one");
                Tensor other = ramp({2, 2}, 0.1F);
                other = std::move(*again); // assigned over a tensor nobody counted
                Assertions::assertEqual(std::int64_t{1024}, held());
                auto small = watched.place(ramp({2, 2}, 0.1F));
                Assertions::require(small.has_value() && held() == 1024 + 16, "a second tensor is counted beside the first");
                other = std::move(*small); // assigned over a counted one: that one is given back
                Assertions::assertEqual(std::int64_t{16}, held());
                const auto sum = watched.add(other, other);
                Assertions::require(sum.has_value() && held() == 32, "a result is counted as what was given is");
            }
            Assertions::assertEqual(std::int64_t{0}, held());
            const Totals totals = events->totals();
            Assertions::assertEqual(std::int64_t{2048}, totals.mostHeld.at(hostDomain.value));
            Assertions::assertTrue(totals.executors.at(watched.executor()).bytesPlaced == 0 && totals.executors.at(watched.executor()).bytesFetched == 0,
                                   "nothing is said to have moved: it is memory, not a transfer");
        })
        .Execute();
}};

const speclab::Register fetchesAreTimed{"A fetch says how long it was handed over, waited for and brought back", "compute,integration", [] {
    return speclab::Test("CMP-EVT-005")
        .Then("on an adapter the three spans are known, take no more than the fetch and hold the batch it waited for, and the values are those of a fetch that is not timed; where nothing is brought back, nothing is known; a fetch that is refused says nothing either", [] {
            const Tensor input = ramp({64, 32}, 0.05F);
            const Tensor other = ramp({64, 32}, 0.02F);
            const auto events = std::make_shared<EventStream>();
            const WatchedBackend watched{std::make_shared<const ReferenceBackend>(), events};
            {
                FetchTook took{.known = true, .handingOver = std::chrono::nanoseconds{1}};
                const auto back = watched.fetchTimed(input, took);
                Assertions::assertTrue(back.has_value() && took == FetchTook{}, "a backend in the memory of the program brings nothing back, and says so");
            }
            const auto adapters = enumerateVulkanAdapters();
            if (!adapters) {
                return; // no adapter brings anything back on this machine: CMP-VKB-001 checks the refusal
            }
            for (std::size_t index = 0; index < adapters->size(); ++index) {
                const auto cardEvents = std::make_shared<EventStream>();
                const auto created = VulkanBackend::create(index, DomainId{5}, cardEvents);
                if (!created) {
                    continue;
                }
                const VulkanBackend& vulkan = **created;
                const auto placed = vulkan.place(input);
                const auto placedOther = vulkan.place(other);
                Assertions::require(placed.has_value() && placedOther.has_value(), "the operands must be placed");
                const auto sum = vulkan.add(*placed, *placedOther);
                Assertions::require(sum.has_value(), "the sum must be asked");
                const Totals before = cardEvents->totals();
                FetchTook took;
                const auto began = std::chrono::steady_clock::now();
                const auto timed = vulkan.fetchTimed(*sum, took);
                const auto whole = std::chrono::steady_clock::now() - began;
                Assertions::require(timed.has_value() && took.known, "the fetch says where its time went");
                const Totals during = since(cardEvents->totals(), before);
                const auto batch = during.executors.at(cardEvents->name(vulkan.device())).computing;
                Assertions::assertTrue(took.handingOver.count() > 0 && took.waiting.count() > 0 && took.bringingBack.count() > 0 &&
                                           took.handingOver + took.waiting + took.bringingBack <= whole && batch <= took.handingOver + took.waiting && took.waiting <= batch,
                                       std::format("{}: {} + {} + {} ns of {} ns; its batch, {} ns", vulkan.device(), took.handingOver.count(), took.waiting.count(), took.bringingBack.count(),
                                                   std::chrono::duration_cast<std::chrono::nanoseconds>(whole).count(), batch.count()));
                const auto plain = vulkan.fetch(*sum);
                Assertions::assertTrue(plain.has_value() && std::ranges::equal(*plain->floats(), *timed->floats()), "timing a fetch changes nothing of what it gives");
                // A tensor of another executor is refused, and nothing is said of it.
                const auto elsewhere = VulkanBackend::create(index, DomainId{5});
                if (elsewhere) {
                    FetchTook ofRefusal{.known = true};
                    Assertions::assertTrue(!(*elsewhere)->fetchTimed(*sum, ofRefusal).has_value() && ofRefusal == FetchTook{}, "a refusal has no time");
                }
            }
        })
        .Execute();
}};

} // namespace
