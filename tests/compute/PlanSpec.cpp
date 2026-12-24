// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/compute
// Role: scenarios for worldbolt.compute.plan. A program is traced from operations asked by hand;
//       plans are made on recorded machines and recorded links, so that what a plan keeps, what it
//       moves and why it is refused are tested without a card.

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.plan;

namespace {

using namespace worldbolt;
using namespace worldbolt::compute;
using speclab::core::Assertions;

constexpr std::uint64_t kibibyte = 1ULL << 10;
constexpr std::uint64_t mebibyte = 1ULL << 20;
constexpr std::uint64_t gibibyte = 1ULL << 30;

Tensor zeros(std::vector<std::size_t> shape) {
    auto tensor = Tensor::create(std::move(shape));
    Assertions::require(tensor.has_value(), "the tensor must be creatable");
    return *tensor;
}

Tensor placed(const Backend& backend, std::vector<std::size_t> shape) {
    auto tensor = backend.place(zeros(std::move(shape)));
    Assertions::require(tensor.has_value(), "the tensor must be placeable");
    return *tensor;
}

/// A machine with 16 GiB of host memory available, a card with 8 GiB available in its own memory
/// domain, and an adapter that draws from host memory.
Inventory recordedMachine(std::optional<std::uint64_t> cardAvailable = 8 * gibibyte) {
    const AdapterView card{.source = ViewSource::Vulkan, .driver = "radv", .name = "Recorded card", .kind = AdapterKind::Discrete,
                           .address = PciAddress{.bus = 0x0b}, .memoryBytes = 16 * gibibyte, .availableBytes = cardAvailable};
    const AdapterView shared{.source = ViewSource::Vulkan, .driver = "llvmpipe", .name = "Recorded software adapter",
                             .kind = AdapterKind::Software};
    const std::array views{card, shared};
    return catalogue({}, {.totalBytes = 32 * gibibyte, .availableBytes = 16 * gibibyte}, views);
}

Link measuredAt(std::string from, std::string to, std::initializer_list<std::pair<std::uint64_t, double>> measures) {
    Link link{.from = std::move(from), .to = std::move(to), .verified = true, .measures = {}};
    for (const auto& [bytes, seconds] : measures) {
        link.measures.push_back({.transferBytes = bytes, .passes = 5, .medianSeconds = seconds, .percentile95Seconds = seconds * 2});
    }
    return link;
}

/// A program that keeps 1 MiB of weights, moves 256 KiB in and 64 KiB out at each step, and
/// produces 4 MiB of results.
Program recordedProgram() {
    return {.weightBytes = mebibyte,
            .placedBytesPerStep = 256 * kibibyte,
            .fetchedBytesPerStep = 64 * kibibyte,
            .resultBytesPerStep = 4 * mebibyte,
            .largestTensorBytes = mebibyte,
            .operations = {{.name = "linear", .operands = {{8, 4}, {2, 4}, {2}}, .result = {8, 2}},
                           {.name = "gelu", .operands = {{8, 2}}, .result = {8, 2}}}};
}

const Executor onProcessor{.name = "reference"};
const Executor onCard{.name = "Vulkan", .device = "Recorded card (radv)", .accelerator = 0, .domain = DomainId{1},
                      .holdsItsTensors = true, .largestTensorBytes = 2 * gibibyte};
const Executor onSharedAdapter{.name = "Vulkan", .device = "Recorded software adapter", .accelerator = 1, .domain = hostDomain,
                               .holdsItsTensors = true};

MeasuredLinks recordedLinks() {
    MeasuredLinks links;
    links.hostToHost = measuredAt("host", "host", {{4 * kibibyte, 1e-6}, {256 * kibibyte, 2e-5}});
    links.toAccelerator.emplace(0, measuredAt("host", "card", {{4 * kibibyte, 1e-4}, {256 * kibibyte, 2e-4}, {64 * mebibyte, 1e-2}}));
    links.fromAccelerator.emplace(0, measuredAt("card", "host", {{64 * kibibyte, 1e-4}, {64 * mebibyte, 2e-2}}));
    return links;
}

const speclab::Register tracesAProgram{"A program is what a model asks of a backend, recorded without computing", "compute,unit", [] {
    return speclab::Test("CMP-PLAN-001")
        .Then("the tracing backend records each operation with its shapes, counts what is placed and fetched, and refuses what the reference refuses", [] {
            const TracingBackend tracing;
            Assertions::assertEqual("tracing", tracing.name());
            const Tensor weight = placed(tracing, {4, 3});
            const Tensor bias = placed(tracing, {4});
            Assertions::assertEqual((12 + 4) * 4, tracing.program().weightBytes);
            Assertions::assertEqual(0, tracing.program().placedBytesPerStep);

            tracing.beginStep();
            const Tensor input = placed(tracing, {2, 3});
            const auto hidden = tracing.linear(input, weight, bias);
            Assertions::require(hidden.has_value(), "the layer must be recorded");
            const auto activated = tracing.gelu(*hidden);
            const auto mean = tracing.meanOfRows(*activated);
            const auto repeated = tracing.repeatRow(*mean, 2);
            const std::array<const Tensor*, 2> parts{&*activated, &*repeated};
            const auto joined = tracing.concatenateColumns(parts);
            const auto doubled = tracing.add(*joined, *joined);
            const auto bounded = tracing.clamp(*doubled, 0.0F, 1.0F);
            Assertions::require(bounded.has_value(), "the chain must be recorded");
            Assertions::assertTrue(bounded->heldElements() != nullptr && !bounded->floats().has_value(), "a traced tensor has no elements");
            const auto fetched = tracing.fetch(*bounded);
            Assertions::require(fetched.has_value() && fetched->floats().has_value(), "what is fetched can be read");
            Assertions::assertTrue(std::ranges::all_of(*fetched->floats(), [](float v) { return v == 0.0F; }), "and is zeros: nothing was computed");

            const Program program = tracing.program();
            Assertions::assertEqual(64, program.weightBytes);
            Assertions::assertEqual(2 * 3 * 4, program.placedBytesPerStep);
            Assertions::assertEqual(2 * 8 * 4, program.fetchedBytesPerStep);
            // linear 2x4, gelu 2x4, mean 1x4, repeat 2x4, concatenation 2x8, sum 2x8, clamp 2x8: 76 elements.
            Assertions::assertEqual(76 * 4, program.resultBytesPerStep);
            Assertions::assertEqual(2 * 8 * 4, program.largestTensorBytes);
            Assertions::require(program.operations.size() == 7, "seven operations, not {}", program.operations.size());
            const OperationRecord layer{.name = "linear", .operands = {{2, 3}, {4, 3}, {4}}, .result = {2, 4}};
            Assertions::assertTrue(program.operations[0] == layer, "the layer with the shapes of its operands and of its result");
            Assertions::assertEqual("concatenateColumns", program.operations[4].name);
            Assertions::assertTrue(program.operations[4].result == std::vector<std::size_t>{2, 8}, "two rows of eight");
            Assertions::assertEqual("clamp", program.operations[6].name);

            // What does not fit is refused as by the reference, and is not recorded.
            Assertions::assertTrue(tracing.linear(input, bias, bias).error().code == ErrorCode::ShapeMismatch, "a weight that is a vector");
            Assertions::assertTrue(tracing.add(input, weight).error().code == ErrorCode::ShapeMismatch, "a sum of different shapes");
            Assertions::assertTrue(tracing.repeatRow(input, 2).error().code == ErrorCode::ShapeMismatch, "repeating two rows");
            Assertions::assertTrue(tracing.meanOfRows(bias).error().code == ErrorCode::ShapeMismatch, "the mean of a vector");
            Assertions::assertTrue(tracing.concatenateColumns({}).error().code == ErrorCode::InvalidArgument, "nothing to concatenate");
            Assertions::assertTrue(tracing.clamp(input, 1.0F, 0.0F).error().code == ErrorCode::InvalidArgument, "bounds in the wrong order");
            Assertions::assertTrue(tracing.gelu(zeros({2, 2})).error().code == ErrorCode::InvalidArgument, "an operand that was not placed");
            const TracingBackend other;
            Assertions::assertTrue(tracing.gelu(placed(other, {2, 2})).error().code == ErrorCode::InvalidArgument,
                                   "an operand placed on another backend");
            Assertions::assertEqual(7, tracing.program().operations.size());

            // The digest is that of what is asked.
            Program same = program;
            Assertions::assertEqual(digestOf(program), digestOf(same));
            same.operations[1].name = "clamp";
            Assertions::assertTrue(digestOf(program) != digestOf(same), "another operation, another digest");
            same = program;
            same.placedBytesPerStep += 4;
            Assertions::assertTrue(digestOf(program) != digestOf(same), "another size moved, another digest");
        })
        .Execute();
}};

const speclab::Register placesAProgram{"A plan says what each memory keeps and what moves at each step", "compute,unit", [] {
    return speclab::Test("CMP-PLAN-002")
        .Then("on the processor everything is in host memory and nothing moves; on a card the weights and results are in its memory and two transfers rely on its measured links", [] {
            const Inventory machine = recordedMachine();
            const Program program = recordedProgram();

            const auto host = planOn(program, onProcessor, machine, {});
            Assertions::require(host.has_value(), "a plan on the processor needs no link: {}", host ? "" : host.error().message);
            Assertions::assertEqual(2, host->operations);
            Assertions::assertEqual(digestOf(program), host->programDigest);
            Assertions::assertTrue(host->transfersPerStep.empty() && host->estimatedTransferSeconds() == 0.0, "nothing moves");
            Assertions::require(host->domains.size() == 1 && host->domains[0].domain == hostDomain, "only host memory is used");
            Assertions::assertEqual(mebibyte + 256 * kibibyte + 4 * mebibyte, host->domains[0].bytes);
            Assertions::assertTrue(host->domains[0].availableBytes == 16 * gibibyte, "against what the host has available");

            const auto card = planOn(program, onCard, machine, recordedLinks());
            Assertions::require(card.has_value(), "the plan on the card must hold: {}", card ? "" : card.error().message);
            Assertions::require(card->domains.size() == 2, "host memory and the card's");
            // In host memory: what is on its way there, what is on its way back, and what was fetched.
            Assertions::assertEqual(256 * kibibyte + 2 * 64 * kibibyte, card->domains[0].bytes);
            Assertions::assertTrue(card->domains[1].domain == DomainId{1} && card->domains[1].name == "Recorded card", "the card's memory");
            Assertions::assertEqual(mebibyte + 256 * kibibyte + 4 * mebibyte, card->domains[1].bytes);
            Assertions::assertTrue(card->domains[1].availableBytes == 8 * gibibyte, "against what its driver says may be taken");
            std::uint64_t counted = 0;
            for (const Holding& holding : card->holdings) {
                counted += holding.bytes;
            }
            Assertions::assertEqual(card->domains[0].bytes + card->domains[1].bytes, counted);

            Assertions::require(card->transfersPerStep.size() == 2, "one transfer each way");
            const PlannedTransfer& up = card->transfersPerStep[0];
            const PlannedTransfer& down = card->transfersPerStep[1];
            Assertions::assertTrue(up.from == "host" && up.to == "accelerator 0" && up.bytes == 256 * kibibyte, "256 KiB to the card");
            Assertions::assertEqual(256 * kibibyte, up.reliedOn.transferBytes);
            Assertions::assertTrue(down.from == "accelerator 0" && down.to == "host" && down.bytes == 64 * kibibyte, "64 KiB back");
            Assertions::assertEqual(64 * kibibyte, down.reliedOn.transferBytes);
            Assertions::assertNear(2e-4 + 1e-4, card->estimatedTransferSeconds(), 1e-12, "the times of the two measures");

            // A size that was not measured relies on the nearest measure, on a logarithmic scale.
            Program larger = program;
            larger.placedBytesPerStep = 8 * mebibyte; // nearer to 64 MiB than to 256 KiB
            const auto far = planOn(larger, onCard, machine, recordedLinks());
            Assertions::require(far.has_value(), "the larger plan must hold");
            Assertions::assertEqual(64 * mebibyte, far->transfersPerStep[0].reliedOn.transferBytes);
            Assertions::assertNear(1e-2 / 8.0, far->transfersPerStep[0].estimatedSeconds(), 1e-12, "an eighth of the time of 64 MiB");

            // An adapter that draws from host memory keeps everything there and is reached by copies in host memory.
            const auto shared = planOn(program, onSharedAdapter, machine, recordedLinks());
            Assertions::require(shared.has_value(), "the plan on the shared adapter must hold: {}", shared ? "" : shared.error().message);
            Assertions::require(shared->domains.size() == 1 && shared->domains[0].domain == hostDomain, "only host memory");
            Assertions::assertEqual(mebibyte + 2 * 256 * kibibyte + 4 * mebibyte + 2 * 64 * kibibyte, shared->domains[0].bytes);
            Assertions::assertEqual(256 * kibibyte, shared->transfersPerStep[0].reliedOn.transferBytes);
            Assertions::assertNear(2e-5, shared->transfersPerStep[0].estimatedSeconds(), 1e-15, "at the throughput of a copy in host memory");
        })
        .Execute();
}};

const speclab::Register refusesAPlan{"A plan that exceeds a memory or relies on a link that was not measured is refused", "compute,unit", [] {
    return speclab::Test("CMP-PLAN-003")
        .Then("each refusal gives its reason; a memory whose available size is unknown is not assumed either way", [] {
            const Program program = recordedProgram();
            const auto refused = [](const Result<ExecutionPlan>& plan, ErrorCode code, std::string_view mention, std::string_view what) {
                Assertions::require(!plan.has_value(), "{} must be refused", what);
                Assertions::require(plan.error().code == code && plan.error().message.contains(mention),
                                    "{} must give '{}' and mention '{}': {}", what, toString(code), mention, plan.error().message);
            };

            // More than the card may give, then more than the host has.
            refused(planOn(program, onCard, recordedMachine(4 * mebibyte), recordedLinks()), ErrorCode::Unsupported, "Recorded card",
                    "a plan that keeps 5.25 MiB on a card with 4 MiB available");
            Inventory smallHost = recordedMachine();
            smallHost.memory.availableBytes = 2 * mebibyte;
            refused(planOn(program, onProcessor, smallHost, {}), ErrorCode::Unsupported, "host", "a plan larger than the host's available memory");
            refused(planOn(program, onSharedAdapter, smallHost, recordedLinks()), ErrorCode::Unsupported, "host",
                    "a plan on a shared adapter larger than the host's available memory");

            // A budget the driver does not give is unknown: the plan is made, and says so.
            const auto unknown = planOn(program, onCard, recordedMachine(std::nullopt), recordedLinks());
            Assertions::require(unknown.has_value(), "an unknown budget does not refuse a plan");
            Assertions::assertTrue(!unknown->domains[1].availableBytes, "and is not replaced by a figure");
            Assertions::require(describe(*unknown).contains("available memory unknown: holds only if the allocations are obtained"),
                                "the text of the plan says it: {}", describe(*unknown));

            // Links: none, one that has no measure, and only the other direction.
            refused(planOn(program, onCard, recordedMachine(), {}), ErrorCode::Unsupported, "was not measured", "a plan without links");
            MeasuredLinks empty = recordedLinks();
            empty.toAccelerator.at(0).measures.clear();
            refused(planOn(program, onCard, recordedMachine(), empty), ErrorCode::Unsupported, "from host to accelerator 0",
                    "a link with no measure");
            MeasuredLinks oneWay = recordedLinks();
            oneWay.fromAccelerator.clear();
            refused(planOn(program, onCard, recordedMachine(), oneWay), ErrorCode::Unsupported, "from accelerator 0 to host",
                    "a link measured in the other direction only");
            MeasuredLinks otherCard;
            otherCard.toAccelerator.emplace(1, recordedLinks().toAccelerator.at(0));
            otherCard.fromAccelerator.emplace(1, recordedLinks().fromAccelerator.at(0));
            refused(planOn(program, onCard, recordedMachine(), otherCard), ErrorCode::Unsupported, "was not measured",
                    "the links of another accelerator");
            MeasuredLinks noCopy = recordedLinks();
            noCopy.hostToHost.reset();
            refused(planOn(program, onSharedAdapter, recordedMachine(), noCopy), ErrorCode::Unsupported, "was not measured",
                    "a shared adapter without a measure of copies in host memory");

            // A tensor larger than the executor holds, and an executor the machine does not have.
            Executor narrow = onCard;
            narrow.largestTensorBytes = 512 * kibibyte;
            refused(planOn(program, narrow, recordedMachine(), recordedLinks()), ErrorCode::Unsupported, "at most 512 KiB",
                    "a tensor of 1 MiB on an executor that holds 512 KiB");
            Executor absent = onCard;
            absent.accelerator = 7;
            refused(planOn(program, absent, recordedMachine(), recordedLinks()), ErrorCode::InvalidArgument, "no accelerator 7",
                    "an accelerator the machine does not have");
            Executor misplaced = onCard;
            misplaced.domain = hostDomain;
            refused(planOn(program, misplaced, recordedMachine(), recordedLinks()), ErrorCode::InvalidArgument, "does not compute in",
                    "a card said to compute in host memory");
        })
        .Execute();
}};

const speclab::Register namesAPlan{"A plan has a text and an identity that do not change from one run to the next", "compute,unit", [] {
    return speclab::Test("CMP-PLAN-004")
        .Then("the same program on the same executor gives the same identity whatever memory is available, and another executor another one", [] {
            const Program program = recordedProgram();
            const auto first = planOn(program, onCard, recordedMachine(), recordedLinks());
            const auto later = planOn(program, onCard, recordedMachine(6 * gibibyte), recordedLinks());
            const auto host = planOn(program, onProcessor, recordedMachine(), {});
            Assertions::require(first.has_value() && later.has_value() && host.has_value(), "the plans must hold");
            Assertions::assertEqual(12, identityOf(*first).size());
            Assertions::assertEqual(identityOf(*first), identityOf(*later));
            Assertions::assertTrue(describe(*first) != describe(*later), "though their texts say what was available");
            Assertions::assertEqual(describe(*first, false), describe(*later, false));
            Assertions::assertTrue(identityOf(*first) != identityOf(*host), "another executor, another plan");
            Program other = program;
            other.operations.pop_back();
            const auto shorter = planOn(other, onCard, recordedMachine(), recordedLinks());
            Assertions::require(shorter.has_value(), "the shorter plan must hold");
            Assertions::assertTrue(identityOf(*first) != identityOf(*shorter), "another program, another plan");

            const std::string text = describe(*first);
            for (const std::string_view expected :
                 {"one segment of 2 operations on the Vulkan backend, float32, on accelerator 0 (Recorded card (radv))",
                  "host: 384 KiB of 16 GiB available", "Recorded card: 5.2 MiB of 8 GiB available", "1 MiB of weights, placed once",
                  "each step 256 KiB from host to accelerator 0, on the link measured at 256 KiB per transfer",
                  "each step 64 KiB from accelerator 0 to host, on the link measured at 64 KiB per transfer"}) {
                Assertions::require(text.contains(expected), "the text of the plan must contain '{}':\n{}", expected, text);
            }
            Assertions::assertEqual(identityOf(*first) + ": one segment of 2 operations on accelerator 0, 256 KiB to it per step, 64 KiB back per step",
                                    summarise(*first));
            Assertions::assertEqual(identityOf(*host) + ": one segment of 2 operations on the processor, no transfer", summarise(*host));
            Assertions::require(describe(*host).contains("no transfer: the executor computes on what the program reads"),
                                "a plan without transfer says so");
        })
        .Execute();
}};

const speclab::Register choosesByMeasure{"A plan is preferred on the measured time of a whole step, never on an estimate", "compute,unit", [] {
    return speclab::Test("CMP-PLAN-005")
        .Then("the lowest median wins; a plan that was refused or not measured is never chosen; with none, every reason is given", [] {
            const auto plan = planOn(recordedProgram(), onProcessor, recordedMachine(), {});
            Assertions::require(plan.has_value(), "the plan must hold");
            const auto timed = [](double median) {
                return LinkMeasure{.transferBytes = 0, .passes = 3, .medianSeconds = median, .percentile95Seconds = median};
            };
            std::vector<Candidate> candidates{
                {.label = "slow", .plan = *plan, .step = timed(0.020), .reason = {}},
                {.label = "refused", .plan = {}, .step = timed(0.001), .reason = "it keeps more than the card has"},
                {.label = "fast", .plan = *plan, .step = timed(0.002), .reason = {}},
                {.label = "untried", .plan = *plan, .step = {}, .reason = {}},
            };
            const auto chosen = chooseByMeasure(candidates);
            Assertions::require(chosen.has_value(), "one candidate can be chosen");
            Assertions::assertEqual(2, *chosen);

            candidates[0].step.reset();
            candidates[2].plan.reset();
            candidates[2].reason = "its link was not measured";
            const auto none = chooseByMeasure(candidates);
            Assertions::require(!none.has_value() && none.error().code == ErrorCode::Unsupported, "nothing can be chosen");
            for (const std::string_view expected : {"slow: not measured", "refused: it keeps more than the card has",
                                                    "fast: its link was not measured", "untried: not measured"}) {
                Assertions::require(none.error().message.contains(expected), "the refusal must say '{}': {}", expected, none.error().message);
            }
            Assertions::assertTrue(!chooseByMeasure({}).has_value(), "no candidate, no choice");
        })
        .Execute();
}};

} // namespace
