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
            Assertions::assertTrue(!watched.attention(*hidden, *hidden, *hidden, 3).has_value(), "and what it refuses is refused");
            // Refused: not an operation, and not published.
            Assertions::assertTrue(!watched.add(input, weight).has_value() && !watched.clamp(input, 1.0F, 0.0F).has_value(),
                                   "what the backend refuses is refused");

            std::vector<Event> published = events->from(0);
            std::erase_if(published, [](const Event& event) { return event.kind != EventKind::Kernel; });
            const std::vector<std::pair<std::string, std::uint64_t>> expected{
                {"linear", 24},      {"gelu", 24},       {"add", 24},  {"concatenate_columns", 48}, {"mean_of_rows", 4},
                {"repeat_row", 12},  {"clamp", 24},      {"normalise_rows", 24}, {"attention", 24}};
            Assertions::assertEqual(expected.size(), published.size());
            for (std::size_t i = 0; i < published.size(); ++i) {
                Assertions::assertTrue(published[i].kind == EventKind::Kernel && published[i].executor == watched.executor(),
                                       "each operation is a kernel of the watched backend");
                Assertions::assertTrue(events->nameOf(published[i].what) == expected[i].first, std::format("operation {} is {}", i, expected[i].first));
                Assertions::assertEqual(expected[i].second, published[i].count);
            }
            const Totals totals = events->totals();
            Assertions::assertEqual(9U, totals.executors.at(watched.executor()).kernels);
            // What is still held is what the scenario still holds: the layer, 6 x 4 floats, and the mean, 1 x 4.
            Assertions::assertEqual(std::int64_t{(24 + 4) * 4}, totals.held.at(hostDomain.value));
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

} // namespace
