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

const speclab::Register countsHalves{"A plan counts two bytes for each element an executor holds in 16-bit floats", "compute,unit", [] {
    return speclab::Test("CMP-PLAN-009")
        .Then("on the adapter and on the link everything takes half; what the program reads in host memory does not; an executor that keeps to 16-bit floats in host memory holds 32-bit ones", [] {
            const Program program = recordedProgram();
            Executor half = onCard;
            half.precision = ElementType::Float16;
            const auto wide = planOn(program, onCard, recordedMachine(), recordedLinks());
            const auto narrow = planOn(program, half, recordedMachine(), recordedLinks());
            Assertions::require(wide && narrow, "both plans hold");
            Assertions::assertEqual(wide->domains[1].bytes / 2, narrow->domains[1].bytes);
            Assertions::assertTrue(narrow->transfersPerStep[0].bytes == 128 * kibibyte && narrow->transfersPerStep[1].bytes == 32 * kibibyte, "half as much moves, each way");
            // On their way there and back, half; what is fetched is 32-bit floats again.
            Assertions::assertEqual(128 * kibibyte + 32 * kibibyte + 64 * kibibyte, narrow->domains[0].bytes);
            Assertions::assertTrue(narrow->programDigest == wide->programDigest && identityOf(*narrow) != identityOf(*wide) && describe(*narrow).contains("float16"), "the same program, another plan, which says why");
            // A card with room for half of it only.
            Assertions::assertTrue(!planOn(program, onCard, recordedMachine(4 * mebibyte), recordedLinks()) && planOn(program, half, recordedMachine(4 * mebibyte), recordedLinks()).has_value(),
                                   "a model that does not fit in 32-bit floats can fit in 16-bit ones");
            Executor kept = onProcessor;
            kept.precision = ElementType::Float16;
            Assertions::assertEqual(planOn(program, onProcessor, recordedMachine(), {})->domains[0].bytes, planOn(program, kept, recordedMachine(), {})->domains[0].bytes);
        })
        .Execute();
}};

const speclab::Register countsTheTables{"A plan counts what an attention keeps between its kernels on an adapter", "compute,unit", [] {
    return speclab::Test("CMP-PLAN-010")
        .Then("the tracing backend counts the table of each attention; an adapter keeps its products in 32-bit floats and its weights in its own precision, a processor neither; products larger than a tensor may be are refused before anything computes", [] {
            const TracingBackend tracing;
            const Tensor tokens = placed(tracing, {10, 12});
            const Tensor few = placed(tracing, {4, 12});
            tracing.beginStep();
            Assertions::require(tracing.attention(few, tokens, tokens, 3).has_value() && tracing.attention(tokens, tokens, tokens, 2).has_value() && !tracing.attention(tokens, tokens, tokens, 5).has_value(),
                                "two attentions are recorded, and one that does not fit is not");
            const Program asked = tracing.program();
            Assertions::assertTrue(asked.attentions.size() == 2 && asked.attentions[0].numbers == 3 * 4 * 10 && asked.attentions[0].multiplications == 3 * 4 * 10 * 4 && asked.attentions[1].numbers == 2 * 10 * 10 &&
                                       asked.attentions[1].multiplications == 2 * 10 * 10 * 6,
                                   "one number for each head, query and key, each the sum of as many products as a head has columns");

            Program program = recordedProgram();
            const auto without = planOn(program, onCard, recordedMachine(), recordedLinks());
            program.attentions = {{.numbers = 256 * kibibyte, .multiplications = 1000}};
            const auto with = planOn(program, onCard, recordedMachine(), recordedLinks());
            Assertions::require(without && with, "both plans hold");
            Assertions::assertEqual(without->domains[1].bytes + 2 * mebibyte, with->domains[1].bytes);
            Assertions::assertTrue(with->programDigest == without->programDigest && describe(*with).contains("2 MiB between the kernels of attentions, at most together"), "the same program; what is kept is said");
            Executor half = onCard;
            half.precision = ElementType::Float16;
            Assertions::assertEqual(without->domains[1].bytes / 2 + mebibyte + mebibyte / 2, planOn(program, half, recordedMachine(), recordedLinks())->domains[1].bytes);
            Assertions::assertEqual(planOn(recordedProgram(), onProcessor, recordedMachine(), {})->domains[0].bytes, planOn(program, onProcessor, recordedMachine(), {})->domains[0].bytes);

            // Small attentions wait for one that is computed at once: what they keep is together until then.
            Program several = program;
            several.attentions = {{.numbers = 100, .multiplications = 10}, {.numbers = 200, .multiplications = 20}, {.numbers = 250, .multiplications = 10}, {.numbers = 60, .multiplications = 10}};
            Executor atOnce = onCard;
            Assertions::assertEqual(610, tablesTogether(several, atOnce));
            atOnce.attentionAtOnce = 20;
            Assertions::assertEqual(310, tablesTogether(several, atOnce));
            atOnce.attentionAtOnce = 10;
            Assertions::assertEqual(250, tablesTogether(several, atOnce));

            Executor narrow = onCard;
            narrow.largestTensorBytes = mebibyte;
            Assertions::assertTrue(planOn(program, narrow, recordedMachine(), recordedLinks()).has_value(), "products that just fit in one tensor");
            program.attentions[0].numbers += 1;
            const auto refused = planOn(program, narrow, recordedMachine(), recordedLinks());
            Assertions::assertTrue(!refused && refused.error().code == ErrorCode::Unsupported && refused.error().message.contains("an attention whose products take"), "one number more, and there is no plan");
        })
        .Execute();
}};

const speclab::Register countsTheReading{"A plan counts what reading the weights takes of host memory", "compute,unit", [] {
    return speclab::Test("CMP-PLAN-008")
        .Then("read whole, the weights are kept there beside those placed, and were taken before the plan was made; read by parts, what they take at most is still to be found; either can refuse a plan, and tells two plans apart", [] {
            const Program program = recordedProgram();
            const std::uint64_t without = 256 * kibibyte + 2 * 64 * kibibyte; // what is on its way at each step
            const auto plain = planOn(program, onCard, recordedMachine(), recordedLinks());
            const auto whole = planOn(program, onCard, recordedMachine(), recordedLinks(), WeightsInHost{.bytes = 3 * mebibyte, .byParts = false});
            const auto parts = planOn(program, onCard, recordedMachine(), recordedLinks(), WeightsInHost{.bytes = 512 * kibibyte, .byParts = true});
            Assertions::require(plain && whole && parts, "the three plans hold");
            Assertions::assertEqual(without, plain->domains[0].bytes);
            Assertions::assertEqual(without + 3 * mebibyte, whole->domains[0].bytes);
            Assertions::assertEqual(without + 512 * kibibyte, parts->domains[0].bytes);
            Assertions::assertEqual(plain->domains[1].bytes, whole->domains[1].bytes); // the card keeps what it kept
            Assertions::assertTrue(whole->domains[0].availableBytes == 16 * gibibyte + 3 * mebibyte && parts->domains[0].availableBytes == 16 * gibibyte, "what was read already is given against what there was before");
            Assertions::assertTrue(describe(*whole).contains("  3 MiB of the weights as they were read from the file, kept\n") &&
                                       describe(*parts).contains("  512 KiB of parts of the weights on their way from the file, at most together, given back once placed\n"),
                                   describe(*parts));
            Assertions::assertTrue(identityOf(*plain) != identityOf(*whole) && identityOf(*whole) != identityOf(*parts), "they are not one plan");

            Inventory small = recordedMachine();
            small.memory.availableBytes = mebibyte;
            Assertions::assertTrue(planOn(program, onCard, small, recordedLinks(), WeightsInHost{.bytes = 3 * mebibyte, .byParts = false}).has_value(), "3 MiB that were read already do not have to be found again");
            const auto refused = planOn(program, onCard, small, recordedLinks(), WeightsInHost{.bytes = mebibyte, .byParts = true});
            Assertions::assertTrue(!refused && refused.error().code == ErrorCode::Unsupported && refused.error().message == "the plan keeps 1.4 MiB in the memory of host, which has 1 MiB available", "parts for which there is no room");
            small.memory.availableBytes = 64 * kibibyte;
            const auto beside = planOn(program, onCard, small, recordedLinks(), WeightsInHost{.bytes = 3 * mebibyte, .byParts = false});
            Assertions::assertTrue(!beside && beside.error().message.contains("384 KiB in the memory of host beside the 3 MiB already read"), "nor for what is on its way, beside them");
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

const speclab::Register tracesATransformer{"The tracing backend records the operations of a transformer", "compute,unit", [] {
    return speclab::Test("CMP-PLAN-006")
        .Then("a normalisation of rows and an attention are recorded with the shapes of their operands and of their result, the heads of an attention in its name; what does not fit is refused as the reference refuses it, and nothing is recorded of it", [] {
            const TracingBackend tracing;
            const auto placed = [&](std::vector<std::size_t> shape) {
                auto tensor = Tensor::create(std::move(shape));
                Assertions::require(tensor.has_value(), "the tensor must be creatable");
                auto on = tracing.place(std::move(*tensor));
                Assertions::require(on.has_value(), "the tensor must be placeable");
                return *on;
            };
            const Tensor rows = placed({5, 8});
            const Tensor weight = placed({8});
            const Tensor bias = placed({8});
            tracing.beginStep();
            const auto normalised = tracing.normaliseRows(rows, weight, bias, 1e-6F);
            Assertions::require(normalised.has_value() && std::ranges::equal(normalised->shape(), std::vector<std::size_t>{5, 8}), "a normalisation gives rows of the same shape");
            const Tensor keys = placed({7, 8});
            const auto attended = tracing.attention(*normalised, keys, keys, 4);
            Assertions::require(attended.has_value() && std::ranges::equal(attended->shape(), std::vector<std::size_t>{5, 8}), "an attention gives a row for each query");
            const Program program = tracing.program();
            Assertions::require(program.operations.size() == 2, "two operations were recorded");
            Assertions::assertTrue(program.operations[0] == OperationRecord{.name = "normalise_rows", .operands = {{5, 8}, {8}, {8}}, .result = {5, 8}}, "the normalisation, with its shapes");
            Assertions::assertTrue(program.operations[1] == OperationRecord{.name = "attention of 4 heads", .operands = {{5, 8}, {7, 8}, {7, 8}}, .result = {5, 8}},
                                   "the attention, with its shapes and its heads");
            Assertions::assertEqual(std::uint64_t{2 * 5 * 8 * 4}, program.resultBytesPerStep);
            // Other heads are another program.
            const TracingBackend other;
            const auto on = [&](std::vector<std::size_t> shape) { return *other.place(*Tensor::create(std::move(shape))); };
            other.beginStep();
            Assertions::require(other.normaliseRows(on({5, 8}), on({8}), on({8}), 1e-6F).has_value(), "the same normalisation");
            Assertions::require(other.attention(on({5, 8}), on({7, 8}), on({7, 8}), 2).has_value(), "the same attention with two heads");
            Assertions::assertTrue(digestOf(other.program()) != digestOf(program), "an attention of other heads is not the same program");

            const auto refused = [&](const Result<Tensor>& result, ErrorCode code) { return !result.has_value() && result.error().code == code; };
            Assertions::assertTrue(refused(tracing.attention(rows, keys, keys, 3), ErrorCode::InvalidArgument) && refused(tracing.attention(rows, keys, keys, 0), ErrorCode::InvalidArgument),
                                   "heads that do not divide the columns, and no head");
            Assertions::assertTrue(refused(tracing.attention(rows, placed({7, 6}), keys, 2), ErrorCode::ShapeMismatch) &&
                                       refused(tracing.attention(rows, keys, placed({6, 8}), 2), ErrorCode::ShapeMismatch),
                                   "keys of another width, and values that are not as many as the keys");
            Assertions::assertTrue(refused(tracing.normaliseRows(rows, placed({7}), bias, 0.0F), ErrorCode::ShapeMismatch) &&
                                       refused(tracing.normaliseRows(rows, weight, bias, -1.0F), ErrorCode::InvalidArgument),
                                   "a weight of another size, and something negative added to a variance");
            Assertions::assertTrue(refused(tracing.turnPairs(rows, placed({5, 6}), placed({5, 6})), ErrorCode::ShapeMismatch), "cosines that do not fit the rows");
            // With a bias, another operation, which names it among its operands and keeps the same table.
            const auto before = tracing.program();
            Assertions::require(tracing.biasedAttention(rows, keys, keys, placed({4, 5, 7})).has_value(), "an attention with a bias is recorded");
            const Program biased = tracing.program();
            Assertions::assertTrue(biased.operations.back() == OperationRecord{.name = "biased attention of 4 heads", .operands = {{5, 8}, {7, 8}, {7, 8}, {4, 5, 7}}, .result = {5, 8}} &&
                                       biased.attentions.size() == before.attentions.size() + 1 && biased.attentions.back().numbers == 4 * 5 * 7,
                                   "by its name, with its bias and its table");
            Assertions::assertTrue(refused(tracing.biasedAttention(rows, keys, keys, placed({4, 7, 5})), ErrorCode::ShapeMismatch), "a bias that does not fit");
            const auto unplaced = Tensor::create({5, 8});
            Assertions::assertTrue(refused(tracing.normaliseRows(*unplaced, weight, bias, 0.0F), ErrorCode::InvalidArgument), "an operand that was not placed");
            Assertions::assertEqual(std::size_t{3}, tracing.program().operations.size());
            Assertions::require(tracing.turnPairs(rows, placed({5, 4}), placed({5, 4})).has_value(), "pairs turned by groups of four columns");
            Assertions::assertTrue(tracing.program().operations.back() == OperationRecord{.name = "turn_pairs", .operands = {{5, 8}, {5, 4}, {5, 4}}, .result = {5, 8}}, "are recorded with their shapes");
        })
        .Execute();
}};

} // namespace
