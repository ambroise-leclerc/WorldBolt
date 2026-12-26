// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the text of `worldbolt --probe` and for the choice of what computes a model.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.session;
import worldbolt.sinks;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.machine;
import worldbolt.app.probe;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.run;
import worldbolt.compute.backend;
import worldbolt.compute.plan;
import worldbolt.compute.splitplan;
import worldbolt.compute.vulkan.backend;
import worldbolt.compute.safetensors;
import worldbolt.models;
import worldbolt.sources;
import worldbolt.robot;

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

const speclab::Register backendChoice{"The backend asked for is the one that computes, and the fastest falls back to the reference", "app,unit", [] {
    return speclab::Test("APP-ENGINE-001")
        .Then("the reference is always there; AVX2 is given or refused with a reason; the fastest is one of the two", [] {
            const auto reference = makeBackend(BackendKind::Reference);
            Assertions::require(reference.has_value(), "the reference backend always exists");
            Assertions::assertEqual("reference", (*reference)->name());
            Assertions::assertEqual("reference backend, float32, host memory", describeEngine(**reference));

            const auto avx2 = makeBackend(BackendKind::Avx2);
            const auto fastest = makeBackend(BackendKind::Fastest);
            Assertions::require(fastest.has_value(), "there is always a fastest backend");
            if (avx2) {
                Assertions::assertEqual("AVX2", (*avx2)->name());
                Assertions::assertEqual("AVX2", (*fastest)->name());
            } else {
                Assertions::require(avx2.error().code == ErrorCode::Unsupported && !avx2.error().message.empty(),
                                    "a machine without AVX2 says why");
                Assertions::assertEqual("reference", (*fastest)->name());
            }
        })
        .Execute();
}};

const speclab::Register cardChoice{"The Vulkan backend computes on the accelerator named, or on the first card a driver shows", "app,unit", [] {
    return speclab::Test("APP-ENGINE-003")
        .Then("a machine without Vulkan, an accelerator that does not exist and one no Vulkan driver shows are refused with the reason", [] {
            using namespace worldbolt::compute;
            // A recorded machine: a card two drivers show, the processor's own adapter, and a card only the kernel shows.
            Machine machine;
            const AdapterView software{.source = ViewSource::Vulkan, .driver = "llvmpipe", .name = "llvmpipe", .kind = AdapterKind::Software};
            const AdapterView card{.source = ViewSource::Vulkan, .driver = "radv", .name = "Recorded card", .kind = AdapterKind::Discrete,
                                   .address = PciAddress{.bus = 0x0b}};
            const AdapterView cardByKernel{.source = ViewSource::OperatingSystem, .driver = "amdgpu", .name = "0b:00.0", .kind = AdapterKind::Discrete,
                                           .address = PciAddress{.bus = 0x0b}};
            const AdapterView otherCard{.source = ViewSource::OperatingSystem, .driver = "nouveau", .name = "0c:00.0", .kind = AdapterKind::Discrete,
                                        .address = PciAddress{.bus = 0x0c}};
            machine.views = {software, card, cardByKernel, otherCard};
            machine.vulkanAdapters = 2;
            machine.inventory = catalogue({}, {}, machine.views);
            Assertions::require(machine.inventory.accelerators.size() == 3, "three accelerators");
            Assertions::assertTrue(machine.vulkanAdapterOf(0) == std::size_t{0} && machine.vulkanAdapterOf(1) == std::size_t{1},
                                   "each accelerator a Vulkan driver shows knows its adapter");
            Assertions::assertTrue(!machine.vulkanAdapterOf(2) && !machine.vulkanAdapterOf(9), "the others have none");
            Assertions::assertTrue(machine.firstVulkanAccelerator() == std::size_t{1}, "the card comes before the processor's own adapter");

            const auto absent = makeVulkanBackend(machine, 9);
            Assertions::require(!absent.has_value() && absent.error().code == ErrorCode::InvalidArgument, "there is no accelerator 9");
            const auto unseen = makeVulkanBackend(machine, 2);
            Assertions::require(!unseen.has_value() && unseen.error().code == ErrorCode::Unsupported && unseen.error().message.contains("2"),
                                "a card no Vulkan driver shows cannot compute: {}", unseen.error().message);

            Machine softwareOnly;
            softwareOnly.views = {software};
            softwareOnly.vulkanAdapters = 1;
            softwareOnly.inventory = catalogue({}, {}, softwareOnly.views);
            Assertions::assertTrue(softwareOnly.firstVulkanAccelerator() == std::size_t{0}, "without a card, the processor's own adapter");

            Machine without;
            without.vulkanNote = "recorded reason";
            const auto refused = makeVulkanBackend(without, {});
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Unsupported, "no Vulkan, no Vulkan backend");
            Assertions::assertEqual("recorded reason", refused.error().message);
            Assertions::assertTrue(!Machine{}.firstVulkanAccelerator(), "a machine with no accelerator has no first one");

            // On this machine: the backend, or the reason. A card computes in its own memory.
            const auto here = makeBackend(BackendKind::Vulkan);
            if (here) {
                Assertions::assertEqual("Vulkan", (*here)->name());
                const std::string described = describeEngine(**here);
                Assertions::require(described.starts_with("Vulkan backend on ") &&
                                        (described.ends_with(", float32, card memory") || described.ends_with(", float32, host memory")),
                                    "the engine names its adapter, its precision and its memory: {}", described);
            } else {
                Assertions::require(here.error().code == ErrorCode::Unsupported && !here.error().message.empty(),
                                    "a machine that cannot compute with Vulkan says why");
            }
        })
        .Execute();
}};

const std::filesystem::path committedWeights = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v1.safetensors";

const speclab::Register programOfTheModel{"The program of the patch predictor is traced without computing it", "app,integration", [] {
    return speclab::Test("APP-ENGINE-004")
        .Then("for a frame of 128 x 128 it has 19 operations, keeps its weights, places two frames and fetches one; another geometry is another program", [] {
            const auto weights = compute::readSafetensors(committedWeights);
            Assertions::require(weights.has_value(), "the committed weights must be readable");
            std::uint64_t layers = 0;
            for (const auto& [name, tensor] : weights->tensors) {
                layers += name.starts_with("golden.") ? 0 : tensor.byteSize();
            }
            const auto program = traceProgram(*weights, {128, 128});
            Assertions::require(program.has_value(), "the program must be traceable: {}", program ? "" : program.error().message);
            Assertions::assertEqual(19, program->operations.size());
            Assertions::assertEqual(layers, program->weightBytes);
            Assertions::assertEqual(2 * 128 * 128 * 4, program->placedBytesPerStep);
            Assertions::assertEqual(128 * 128 * 4, program->fetchedBytesPerStep);
            Assertions::assertEqual("linear", program->operations.front().name);
            Assertions::assertTrue(program->operations.front().operands.front() == std::vector<std::size_t>{256, 64},
                                   "256 patches of 64 pixels enter the encoder");
            Assertions::assertEqual("clamp", program->operations.back().name);
            Assertions::assertTrue(program->resultBytesPerStep > program->placedBytesPerStep, "the results of a step outweigh its frames");

            const auto wider = traceProgram(*weights, {256, 128});
            Assertions::require(wider.has_value(), "a wider frame has a program too");
            Assertions::assertEqual(2 * program->placedBytesPerStep, wider->placedBytesPerStep);
            Assertions::assertEqual(program->weightBytes, wider->weightBytes);
            Assertions::assertTrue(compute::digestOf(*program) != compute::digestOf(*wider), "and it is another program");
            const auto odd = traceProgram(*weights, {100, 128});
            Assertions::require(!odd.has_value() && odd.error().code == ErrorCode::ShapeMismatch, "a frame the model cannot take has none");
        })
        .Execute();
}};

/// A model that counts its predictions, takes a chosen time for each and can be made to fail.
class TimedModel final : public WorldModel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "timed"; }
    [[nodiscard]] Result<void> observe(const Frame& frame) override {
        last = frame;
        ++observed;
        return {};
    }
    [[nodiscard]] Result<Frame> predict(std::uint32_t) const override {
        ++predicted;
        if (failAt != 0 && predicted == failAt) {
            return fail(ErrorCode::Io, "the recorded failure");
        }
        std::this_thread::sleep_for(predicted == 1 ? firstStep : nextSteps);
        return *last;
    }
    void reset() noexcept override {
        last.reset();
        ++resets;
    }

    std::optional<Frame> last;
    int observed{0};
    mutable int predicted{0};
    int resets{0};
    int failAt{0};
    std::chrono::milliseconds firstStep{1};
    std::chrono::milliseconds nextSteps{1};
};

const speclab::Register stepIsMeasured{"The time of a step is measured on the model itself, after a first step that is not counted", "app,unit", [] {
    return speclab::Test("APP-ENGINE-006")
        .Then("the passes asked are timed, a slow first step ends the measure when a bound says so, and a failure is reported", [] {
            TimedModel model;
            const auto measure = measureStep(model, {16, 16}, {.passes = 4, .budgetSeconds = 10.0});
            Assertions::require(measure.has_value(), "the step must be measurable");
            Assertions::assertEqual(2, model.observed);
            Assertions::assertEqual(5, model.predicted);
            Assertions::assertEqual(4, measure->time.passes);
            Assertions::assertTrue(!measure->firstStepOnly, "four steps after the first");
            Assertions::assertTrue(measure->time.medianSeconds >= 0.001 && measure->time.percentile95Seconds >= measure->time.medianSeconds,
                                   "each took a millisecond at least");
            Assertions::assertEqual(2, model.resets);

            // The budget ends a measure once three steps are timed.
            TimedModel bounded;
            bounded.nextSteps = std::chrono::milliseconds{5};
            const auto within = measureStep(bounded, {16, 16}, {.passes = 50, .budgetSeconds = 0.0});
            Assertions::require(within.has_value(), "the bounded measure must succeed");
            Assertions::assertEqual(3, within->time.passes);

            // A first step beyond the bound is all that is measured.
            TimedModel slow;
            slow.firstStep = std::chrono::milliseconds{20};
            const auto gaveUp = measureStep(slow, {16, 16}, {.passes = 4, .budgetSeconds = 10.0, .giveUpAboveSeconds = 0.005});
            Assertions::require(gaveUp.has_value(), "giving up is still a measure");
            Assertions::assertTrue(gaveUp->firstStepOnly && gaveUp->time.passes == 1 && slow.predicted == 1, "one step and no more");
            Assertions::assertTrue(gaveUp->time.medianSeconds >= 0.020, "the time of that step");
            TimedModel quick;
            const auto under = measureStep(quick, {16, 16}, {.passes = 2, .budgetSeconds = 10.0, .giveUpAboveSeconds = 5.0});
            Assertions::require(under.has_value() && !under->firstStepOnly && quick.predicted == 3, "a first step under the bound goes on");

            TimedModel failing;
            failing.failAt = 2;
            const auto failed = measureStep(failing, {16, 16});
            Assertions::require(!failed.has_value() && failed.error().code == ErrorCode::Io, "a step that fails is not a measure");
            Assertions::assertTrue(!measureStep(model, {16, 16}, {.passes = 0}).has_value(), "no step is not a measure");
        })
        .Execute();
}};

const speclab::Register preparesWithAPlan{"A learned model comes with the plan it is computed with and how it was chosen", "app,integration", [] {
    return speclab::Test("APP-ENGINE-005")
        .Then("a backend named on the command line gives its plan; left to the workshop, a step is measured on every candidate and the fastest is taken", [] {
            Options options;
            options.model = ModelKind::Learned;
            options.weights = committedWeights;
            options.backend = BackendKind::Reference;
            const auto named = prepareLearnedModel(options, {64, 64});
            Assertions::require(named.has_value(), "the reference always gives a plan: {}", named ? "" : named.error().message);
            Assertions::assertEqual("by the command line", named->choice);
            Assertions::assertEqual("reference", named->plan.executor.name);
            Assertions::assertTrue(!named->plan.executor.accelerator && named->plan.transfersPerStep.empty(), "on the processor, without transfer");
            Assertions::assertEqual(19, named->plan.operations);
            Assertions::assertEqual("reference", named->backend->name());
            Assertions::assertTrue(&named->model->backend() == named->backend.get(), "the model is on the backend of its plan");

            options.backend = BackendKind::Fastest;
            const auto measured = prepareLearnedModel(options, {64, 64});
            Assertions::require(measured.has_value(), "a machine always has a fastest plan: {}", measured ? "" : measured.error().message);
            Assertions::require(measured->choice.starts_with("by measuring a step: ") && measured->choice.contains("reference") &&
                                    measured->choice.contains(" ms"),
                                "the choice names every candidate and its time: {}", measured->choice);
            Assertions::assertTrue(measured->choice.substr(21).starts_with(
                                       measured->plan.executor.accelerator
                                           ? std::format("Vulkan on accelerator {}", *measured->plan.executor.accelerator)
                                           : measured->plan.executor.name),
                                   "and the one taken comes first");
            Assertions::assertEqual(named->plan.programDigest, measured->plan.programDigest);
            // The model that was measured is handed over ready for a stream: it has observed nothing.
            Assertions::assertTrue(measured->model->predict(1).error().code == ErrorCode::NotReady, "not ready before its first frames");

            options.backend = BackendKind::Vulkan;
            options.adapter = 99;
            const auto absent = prepareLearnedModel(options, {64, 64});
            Assertions::require(!absent.has_value() &&
                                    (absent.error().code == ErrorCode::InvalidArgument || absent.error().code == ErrorCode::Unsupported),
                                "an accelerator the machine does not have is refused with its own error");
            options = {};
            options.weights = "/nonexistent/worldbolt/weights.safetensors";
            Assertions::assertTrue(!prepareLearnedModel(options, {64, 64}).has_value(), "weights that cannot be read give no plan");
        })
        .Execute();
}};

const speclab::Register keepsThePlanOfASession{"The plan of a learned model is kept in a file and computes it again, or is refused with the reason", "app,integration", [] {
    return speclab::Test("APP-ENGINE-010")
        .Then("a session writes the plan it took; another computes by it and measures the same, choosing nothing; other frames, weights or devices, and a plan of blocks, are refused", [] {
            const std::filesystem::path folder = std::filesystem::temp_directory_path() / std::format("worldbolt-session-plan-{}", std::random_device{}());
            std::filesystem::create_directory(folder);
            const auto file = folder / "taken.wbplan";
            Options options;
            options.source = SourceKind::Synthetic;
            options.geometry = {64, 64};
            options.frames = 12;
            options.model = ModelKind::Learned;
            options.weights = committedWeights;
            options.savePlan = file;
            const auto run = [](const Options& asked) -> Result<std::string> {
                auto made = prepareRun(asked, nullptr);
                if (!made) {
                    return std::unexpected(made.error());
                }
                if (const auto steps = drive(**made, asked.frames); !steps) {
                    return std::unexpected(steps.error());
                }
                return summary(**made, asked);
            };
            const auto wrote = run(options);
            Assertions::require(wrote.has_value() && wrote->contains("is written to") && wrote->contains("by measuring a step"), "the plan that was measured is written: {}", wrote ? *wrote : wrote.error().message);
            const auto kept = compute::readPlan(file);
            Assertions::require(kept.has_value() && kept->blocks == 1 && kept->segments.size() == 1 && wrote->contains(compute::identityOf(*kept)), "it is a plan, of one block on one executor, by the name that was said");
            Assertions::assertTrue(!run(options).has_value(), "a plan that is there is not written over");

            Options again = options;
            again.savePlan.clear();
            again.modelPlan = file;
            const auto second = run(again);
            Assertions::require(second.has_value() && second->contains(std::format("by the plan {}", compute::identityOf(*kept))) && !second->contains("by measuring"), "computed by it, and nothing is chosen: {}",
                                second ? *second : second.error().message);
            const auto errorOf = [](const std::string& text) { const auto at = text.find("mean MSE"); return text.substr(at, text.find('\n', at) - at); };
            Assertions::assertEqual(errorOf(*wrote), errorOf(*second));

            const auto prepared = prepareLearnedModel(again, {64, 64});
            Assertions::require(prepared.has_value() && prepared->kept == *kept, "the plan of the model is the one that was read");
            std::uint64_t moved = 0;
            for (const compute::StepTransfer& transfer : kept->transfers) {
                moved += transfer.bytes;
            }
            std::uint64_t planned = 0;
            for (const auto& transfer : prepared->plan.transfersPerStep) {
                planned += transfer.bytes;
            }
            Assertions::assertEqual(planned, moved);

            const auto refusal = [&](const Options& asked, FrameGeometry geometry, std::string_view why) {
                const auto refused = prepareLearnedModel(asked, geometry);
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Unsupported && refused.error().message.contains(why), "refused, for '{}': {}", why, refused ? "computed" : refused.error().message);
            };
            refusal(again, {128, 128}, "frames of another size than 128x128");
            const auto changed = [&](std::string_view name, auto change) {
                compute::SplitPlan plan = *kept;
                change(plan);
                const auto path = folder / name;
                Assertions::require(compute::writePlan(path, plan).has_value(), "a plan is written");
                Options with = again;
                with.modelPlan = path;
                return with;
            };
            refusal(changed("weights", [](compute::SplitPlan& plan) { plan.weights = std::string(64, 'a'); }), {64, 64}, "it was made for the weights aaaaaaaaaaaa");
            refusal(changed("blocks", [](compute::SplitPlan& plan) { plan.blocks = 2; plan.segments[0].lastBlock = 2; }), {64, 64}, "it shares out a model of 2 blocks");
            refusal(changed("backend", [](compute::SplitPlan& plan) { plan.segments[0].backend = "abacus"; }), {64, 64}, "this version has no abacus backend");
            refusal(changed("device", [](compute::SplitPlan& plan) { plan.segments[0] = {.firstBlock = 1, .lastBlock = 1, .backend = "reference", .precision = plan.segments[0].precision, .weightBytes = plan.segments[0].weightBytes, .device = "another driver"}; }),
                    {64, 64}, "it was made for the reference backend");
            Options absent = again;
            absent.modelPlan = folder / "absent.wbplan";
            Assertions::assertTrue(prepareLearnedModel(absent, {64, 64}).error().code == ErrorCode::Io, "a plan that cannot be read is said as it is");
            std::filesystem::remove_all(folder);
        })
        .Execute();
}};

const speclab::Register keepsThePlanOfASharedSession{"The plan of a learned model shared between two backends is kept in a file and computes it again, or is refused with the reason", "app,integration", [] {
    return speclab::Test("APP-ENGINE-011")
        .Then("a session whose bricks are shared between two backends writes who computes which, the weights each is given and what moves; another computes by it and measures the same; the backends say they moved the bytes it states; three parts, other frames or weights and an unknown backend are refused", [] {
            const std::filesystem::path folder = std::filesystem::temp_directory_path() / std::format("worldbolt-shared-plan-{}", std::random_device{}());
            std::filesystem::create_directory(folder);
            Options options;
            options.source = SourceKind::Synthetic;
            options.geometry = {64, 64};
            options.frames = 12;
            options.model = ModelKind::Learned;
            options.weights = committedWeights;
            const auto run = [](const Options& asked) -> Result<std::string> {
                auto made = prepareRun(asked, nullptr);
                if (!made) {
                    return std::unexpected(made.error());
                }
                if (const auto steps = drive(**made, asked.frames); !steps) {
                    return std::unexpected(steps.error());
                }
                return summary(**made, asked);
            };
            const auto errorOf = [](const std::string& text) { const auto at = text.find("mean MSE"); return text.substr(at, text.find('\n', at) - at); };
            const auto machine = compute::surveyMachine();
            Assertions::require(machine.has_value(), "the machine must be surveyed");
            // Every way to share the model in two; with a card where a driver shows one, in 16-bit floats too.
            using enum BackendKind;
            std::vector<std::array<BackendKind, 3>> ways{{Reference, Half, Half}, {Half, Half, Reference}};
            if (machine->firstVulkanAccelerator() && makeBackend(Vulkan, {})) {
                ways.insert(ways.end(), {{Vulkan, Reference, Reference}, {Vulkan, Vulkan, Reference}, {Reference, Vulkan, Vulkan}, {Reference, Reference, Vulkan}});
                if (makeBackend(VulkanHalf, {})) {
                    ways.push_back({Reference, VulkanHalf, VulkanHalf});
                }
            }
            std::set<std::string> names;
            for (std::size_t way = 0; way < ways.size(); ++way) {
                Options asked = options;
                asked.bricks = ways[way];
                asked.savePlan = folder / std::format("{}.wbplan", way);
                const auto wrote = run(asked);
                Assertions::require(wrote.has_value(), "the bricks are shared and the plan is written: {}", wrote ? "" : wrote.error().message);
                const auto kept = compute::readPlan(asked.savePlan);
                Assertions::require(kept.has_value() && kept->blocks == 3 && kept->segments.size() == 2 && wrote->contains(compute::identityOf(*kept)) && wrote->contains("is written to") && !wrote->contains("it is no plan"),
                                    "it is a plan of three blocks on two executors, by the name that was said: {}", *wrote);
                names.insert(compute::identityOf(*kept));
                Options again = options;
                again.modelPlan = asked.savePlan;
                const auto second = run(again);
                Assertions::require(second.has_value() && second->contains(std::format("by the plan {}", compute::identityOf(*kept))), "computed by it: {}", second ? *second : second.error().message);
                Assertions::assertEqual(errorOf(*wrote), errorOf(*second));

                // What moves, as the backends on a card count it, and what the plan states.
                auto shared = prepareSharedOut(again, {64, 64});
                Assertions::require(shared.has_value() && shared->kept == *kept && shared->on == ways[way], "the plan of the model is the one that was read");
                const auto frame = Frame::create({64, 64}, 0, Timestamp{});
                std::pair<std::uint64_t, std::uint64_t> moved{0, 0};
                const auto counted = [&](auto add) {
                    std::set<const compute::Backend*> seen;
                    for (const auto& backend : shared->model->backends()) {
                        if (const auto* card = dynamic_cast<const compute::VulkanBackend*>(backend.get()); card != nullptr && seen.insert(card).second) {
                            add(card->activity());
                        }
                    }
                };
                counted([&](const auto& activity) { moved.first -= activity.bytesPlaced; moved.second -= activity.bytesFetched; });
                Assertions::require(frame.has_value() && shared->model->step(*frame, *frame).has_value(), "a step must be computed");
                counted([&](const auto& activity) { moved.first += activity.bytesPlaced; moved.second += activity.bytesFetched; });
                std::println("{}: {} bytes to a card and {} back at a step", compute::segmentsInWords(*kept), moved.first, moved.second);
                Assertions::assertTrue(moved == kept->movedPerStep(), std::format("the plan states {} and {} bytes", kept->movedPerStep().first, kept->movedPerStep().second));
            }
            Assertions::assertEqual(ways.size(), names.size());

            Options three = options;
            three.bricks = std::array{Reference, Half, Reference};
            three.savePlan = folder / "three.wbplan";
            const auto apart = run(three);
            Assertions::require(!apart.has_value() && apart.error().message.contains("two backends at most") && !std::filesystem::exists(three.savePlan), "bricks that do not follow each other have no plan, and nothing is written");
            const auto kept = compute::readPlan(folder / "0.wbplan");
            Assertions::require(kept.has_value(), "the first plan is there");
            const auto refusal = [&](std::string_view name, auto change, FrameGeometry geometry, std::string_view why) {
                compute::SplitPlan plan = *kept;
                change(plan);
                Options with = options;
                with.geometry = geometry;
                with.modelPlan = folder / name;
                Assertions::require(compute::writePlan(with.modelPlan, plan).has_value(), "a plan is written");
                const auto refused = run(with);
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Unsupported && refused.error().message.contains(why), "refused, for '{}': {}", why, refused ? "computed" : refused.error().message);
            };
            refusal("frames", [](compute::SplitPlan&) {}, {128, 128}, "frames of another size than 128x128");
            refusal("weights", [](compute::SplitPlan& plan) { plan.weights = std::string(64, 'a'); }, {64, 64}, "it was made for the weights aaaaaaaaaaaa");
            refusal("backend", [](compute::SplitPlan& plan) { plan.segments[1].backend = "abacus"; }, {64, 64}, "this version has no abacus backend");
            refusal("bytes", [](compute::SplitPlan& plan) { plan.segments[1].weightBytes += 4; }, {64, 64}, "its blocks, its weights or its transfers");
            refusal("blocks", [](compute::SplitPlan& plan) { plan.blocks = 4; plan.segments[1].lastBlock = 4; }, {64, 64}, "it shares out a model of 4 blocks");
            std::filesystem::remove_all(folder);
        })
        .Execute();
}};

const speclab::Register weightsThroughALane{"The weights come through the lane the command line names", "app,integration", [] {
    return speclab::Test("APP-ENGINE-007")
        .Then("both lanes give the same weights, the summary names the lane, and a lane the file system refuses is not replaced silently", [] {
            Options options;
            options.weights = committedWeights;
            const auto mapped = readWeights(options);
            Assertions::require(mapped.has_value(), "the committed weights must be readable through the mapping");
            Assertions::assertEqual("mapping", mapped->lane);
            Assertions::assertTrue(mapped->seconds > 0.0, "the reading is timed");
            Assertions::assertEqual(std::filesystem::file_size(committedWeights), mapped->weights.bytes);

            options.lane = LaneKind::Direct;
            const auto direct = readWeights(options);
            if (direct) {
                Assertions::assertEqual("direct", direct->lane);
                Assertions::assertEqual(mapped->weights.sha256, direct->weights.sha256);
                Assertions::assertEqual(mapped->weights.tensors.size(), direct->weights.tensors.size());
            } else {
                Assertions::require(direct.error().code == ErrorCode::Unsupported, "only a refusal of direct reads is accepted: {}",
                                    direct.error().message);
            }

            options.lane = LaneKind::Mapping;
            options.model = ModelKind::Learned;
            options.backend = BackendKind::Reference;
            const auto prepared = prepareLearnedModel(options, {64, 64});
            Assertions::require(prepared.has_value(), "the model must be preparable");
            Assertions::require(prepared->weightsRead.starts_with("565 KiB through the mapping lane in ") && prepared->weightsRead.ends_with(" ms"),
                                "what the reading took is said: {}", prepared->weightsRead);
            Assertions::assertEqual(mapped->weights.sha256, prepared->weights->sha256);

            options.weights = "/nonexistent/worldbolt/weights.safetensors";
            Assertions::assertTrue(readWeights(options).error().code == ErrorCode::Io, "a missing file through the mapping");
            options.lane = LaneKind::Direct;
            Assertions::assertTrue(readWeights(options).error().code == ErrorCode::Io, "and through direct reads");
        })
        .Execute();
}};

const speclab::Register lanesAreCompared{"The probe compares the read lanes on the file it is given", "app,integration", [] {
    return speclab::Test("APP-PROBE-005")
        .Then("each lane has its line with a throughput or the reason it is unknown, and the direct lane is checked against the mapping", [] {
            std::string text;
            describeLanes(text, committedWeights);
            Assertions::require(text.starts_with("lanes, each reading the whole of the file once\n"), "the whole of a small file is read: {}", text);
            Assertions::require(text.contains("  mapping lane ") && text.contains("through the page cache"), "the mapping lane and its caveat: {}", text);
            Assertions::require(text.contains("direct lane, one read of 8 MiB at a time") && text.contains("direct lane, 4 reads of 8 MiB at a time"),
                                "the direct lane alone and four at a time: {}", text);
            Assertions::require(text.contains("the bytes of the mapping lane") || text.contains("refuses direct reads"),
                                "the direct lane is checked, or said to be refused: {}", text);
            Assertions::assertTrue(!text.contains("BYTES DIFFER"), "and its bytes are those of the mapping");

            std::string limited;
            describeLanes(limited, committedWeights, 8192);
            Assertions::require(limited.starts_with("lanes, each reading the first 8 KiB of the file once\n"), "a limit reads the start only: {}", limited);
            std::string missing;
            describeLanes(missing, "/nonexistent/worldbolt/file.bin");
            Assertions::require(missing.starts_with("lanes: unknown ("), "a file that cannot be opened is said so: {}", missing);
        })
        .Execute();
}};

const speclab::Register sceneOfTheSession{"A scene is a source with what moves its probe and tells the session how", "app,integration", [] {
    return speclab::Test("APP-ENGINE-008")
        .Then("a source alone has no action; a swept probe has those of its sweep; the arm, where the build has MuJoCo, has its own", [] {
            Options options;
            options.geometry = {32, 32};
            const auto synthetic = makeScene(options);
            Assertions::require(synthetic.has_value(), "the synthetic scene must be made");
            Assertions::assertTrue(synthetic->actions() == nullptr && synthetic->held == nullptr && synthetic->metresPerColumn == 0.0,
                                   "a source that has no probe to move has no action");

            options.source = SourceKind::Simulated;
            const auto still = makeScene(options);
            Assertions::require(still.has_value(), "the simulated scene must be made");
            Assertions::assertTrue(still->actions() == nullptr, "a probe that stays has no action either");
            Assertions::assertNear(0.040 / 32.0, still->metresPerColumn, 1e-15, "a column of the simulated image covers 1.25 mm here");

            options.probeSweep = std::pair{0.004, 2.0};
            const auto swept = makeScene(options);
            Assertions::require(swept.has_value() && swept->actions() != nullptr && swept->held == nullptr, "a swept probe has actions and no arm");
            Assertions::assertTrue(swept->actions()->actionBefore(0) == Action{} && swept->actions()->actionBefore(1).probeLateralMetres > 0.0,
                                   "those of its sweep: none before the first frame, then to the right");
            options.probeSweep.reset();

            options.robot = true;
            options.drift = {0.002, 3.0};
            const auto held = makeScene(options);
            if (!held) {
                Assertions::require(held.error().code == ErrorCode::Unsupported && !held.error().message.empty(),
                                    "a build without MuJoCo says why it has no arm: {}", held.error().message);
                return;
            }
            Assertions::require(held->held != nullptr && held->actions() == held->held.get(), "the arm holds the probe and gives the actions");
            Assertions::assertNear(0.002, held->held->drift().amplitudeMetres, 1e-15, "over tissue that drifts as asked");
            Assertions::assertTrue(held->source->next().has_value(), "and the source renders what the probe sees from the arm");
        })
        .Execute();
}};

const speclab::Register weightsAreDescribed{"A weights file is described from the command line without being loaded", "app,integration", [] {
    return speclab::Test("APP-PROBE-006")
        .Then("the text gives its size, its tensors by element type, what the engine reads of them, its metadata and its first tensors", [] {
            const auto report = weightsReport(committedWeights, 3);
            Assertions::require(report.has_value(), "the committed weights must be describable");
            for (const std::string_view expected :
                 {"size        565 KiB, of which ", "tensors     15, holding 144000 numbers",
                  "  F32       15 tensors          144000 numbers    562 KiB  read by the engine as they are",
                  "engine      reads 15 of 15 tensors, 144000 numbers: 562 KiB once in memory as 32-bit floats",
                  "  format: worldbolt.patch-predictor.v1", "first 3 tensors, by name", "  decoder.0.weight", "[128, 64]"}) {
                Assertions::require(report->contains(expected), "the text must contain '{}':\n{}", expected, *report);
            }
            Assertions::assertTrue(!report->contains("encoder.2.weight"), "and no more tensors than asked");
            Assertions::assertTrue(weightsReport(committedWeights)->contains("tensors, by name\n  decoder.0.bias"), "all of them when they are few");
            const auto missing = weightsReport("/nonexistent/worldbolt/weights.safetensors");
            Assertions::require(!missing.has_value() && missing.error().code == ErrorCode::Io, "a missing file is an input/output error");
            const auto notWeights = weightsReport(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "README.md");
            Assertions::require(!notWeights.has_value() && notWeights.error().code == ErrorCode::Format && notWeights.error().message.contains("README.md"),
                                "a file that is not weights is a format error that names it");
        })
        .Execute();
}};

const speclab::Register sourceChoice{"The source asked for is the one that is opened", "app,integration", [] {
    return speclab::Test("APP-ENGINE-002")
        .Then("the synthetic source is described as synthetic, and a volume or a recording that cannot be opened gives its error", [] {
            Options options;
            options.geometry = {16, 16};
            const auto synthetic = makeSource(options);
            Assertions::require(synthetic.has_value(), "the synthetic source must open");
            Assertions::assertTrue((*synthetic)->description().origin == Provenance::Synthetic, "synthetic data");

            options.source = SourceKind::Simulated;
            const auto simulated = makeSource(options);
            Assertions::require(simulated.has_value(), "the simulated source must open");
            Assertions::assertTrue((*simulated)->description().origin == Provenance::Simulated &&
                                       (*simulated)->description().geometry == FrameGeometry{16, 16},
                                   "simulated data, of the size asked");
            options.probeSweep = std::pair{0.004, 2.0};
            const auto still = (*simulated)->next();
            auto swept = makeSource(options);
            Assertions::require(swept.has_value() && still.has_value(), "a swept probe must open too");
            const auto first = (*swept)->next();
            const auto second = (*swept)->next();
            const auto unmoved = (*simulated)->next();
            Assertions::require(first.has_value() && second.has_value() && unmoved.has_value(), "frames must be computed");
            Assertions::assertTrue(std::ranges::equal(first->pixels(), still->pixels()), "the sweep starts over the cavity");
            Assertions::assertTrue(!std::ranges::equal(second->pixels(), unmoved->pixels()), "and then the probe has moved");
            options.probeSweep.reset();

            options.source = SourceKind::Nifti;
            options.input = "/nonexistent/worldbolt/volume.nii";
            const auto volume = makeSource(options);
            Assertions::require(!volume.has_value() && volume.error().code == ErrorCode::Io, "a missing volume is an input/output error");
            options.source = SourceKind::Dicom;
            const auto image = makeSource(options);
            Assertions::require(!image.has_value() && image.error().code == ErrorCode::Io, "and so is a missing DICOM image");
            options.source = SourceKind::Png;
            const auto picture = makeSource(options);
            Assertions::require(!picture.has_value() && picture.error().code == ErrorCode::Io, "and so is a missing PNG image");
            options.source = SourceKind::Replay;
            const auto recording = makeSource(options);
            Assertions::require(!recording.has_value() && recording.error().code == ErrorCode::Io, "and so is a missing recording");
        })
        .Execute();
}};

const speclab::Register acceleratorsAreDescribed{"Each accelerator is shown with its views and what is not known of it", "app,unit", [] {
    return speclab::Test("APP-PROBE-004")
        .Then("the text names the views of a card, writes unknown for what no view gave, and says which may be the same card", [] {
            using namespace worldbolt::compute;
            AdapterView driver;
            driver.driver = "radv";
            driver.driverInfo = "Mesa 26.2.4";
            driver.name = "Recorded card";
            driver.kind = AdapterKind::Discrete;
            driver.address = PciAddress{.bus = 0x0b};
            driver.memoryBytes = 32ULL << 30;
            driver.availableBytes = 28ULL << 30;
            AdapterView kernel;
            kernel.source = ViewSource::OperatingSystem;
            kernel.driver = "amdgpu";
            kernel.address = driver.address;
            AdapterView first;
            first.driver = "driver-a";
            first.name = "Unidentified";
            AdapterView second = first;
            second.driver = "driver-b";
            const std::vector<AdapterView> views{driver, kernel, first, second};
            const Inventory inventory = catalogue({}, {.totalBytes = 64ULL << 30}, views);

            std::string text;
            describeAccelerators(text, inventory, views);
            Assertions::require(text.contains("0: Recorded card (discrete card)"), "the card is named: {}", text);
            Assertions::require(text.contains("identity pci:0000:0b:00.0, memory 32 GiB, 28 GiB available to this program, domain 1 (its own)"),
                                "its identity, memory and domain are given: {}", text);
            Assertions::require(text.contains("seen by Vulkan driver radv (Mesa 26.2.4)") && text.contains("seen by kernel driver amdgpu"),
                                "both views are listed: {}", text);
            Assertions::require(text.contains("1: Unidentified (kind unknown)") &&
                                    text.contains("identity unknown, memory unknown, available memory unknown"),
                                "what no view gave is unknown: {}", text);
            Assertions::require(text.contains("may be the same card as 2: the two are never used together"),
                                "uncertain views are flagged: {}", text);

            std::string none;
            describeAccelerators(none, catalogue({}, {.totalBytes = 1}, {}), {});
            Assertions::require(none.contains("none shown"), "an empty inventory says so: {}", none);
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

const speclab::Register runIsToldOf{"The summary of a run says what the engine published of it", "app,integration", [] {
    return speclab::Test("APP-ENGINE-009")
        .Then("the kernels, what moved, the parts of a step and the memory held are those of the run, and what prepared it is not counted", [] {
            Options options;
            options.model = ModelKind::Learned;
            options.weights = committedWeights;
            options.frames = 5;
            for (const BackendKind kind : {BackendKind::Reference, BackendKind::Vulkan}) {
                options.backend = kind;
                auto source = makeSource(options);
                Assertions::require(source.has_value(), "the source must be made");
                const auto events = std::make_shared<EventStream>();
                auto prepared = prepareLearnedModel(options, (*source)->description().geometry, events);
                if (!prepared) {
                    Assertions::require(kind == BackendKind::Vulkan && prepared.error().code == ErrorCode::Unsupported,
                                        "only a machine without Vulkan refuses: {}", prepared.error().message);
                    continue;
                }
                MetricsSink metrics;
                Session session{**source, *prepared->model};
                session.attach(metrics);
                session.publishTo(events);
                const Totals before = events->totals();
                Assertions::require(session.run(options.frames).has_value(), "the session must run");
                const std::string text = eventsReport(*events, before, events->totals());
                // Five frames: the model predicts from the third on, 19 operations a step.
                Assertions::require(text.starts_with("events      "), "the report has its heading: {}", text);
                Assertions::require(text.contains("    source    ") && text.contains(" over 5 times\n"), "the source gave five frames: {}", text);
                Assertions::require(text.contains("    predict   ") && text.contains(" over 3 times\n"), "three predictions: {}", text);
                if (kind == BackendKind::Reference) {
                    Assertions::require(text.contains("  processor (reference backend)\n    computed  57 kernels in "),
                                        "19 operations for each of three predictions: {}", text);
                    // The weights were placed before the run and are held at its end, in host memory: nothing moved.
                    Assertions::require(text.contains("  host memory: ") && text.contains(" held by the engine at the end, ") && !text.contains("    moved     "),
                                        "what the tensors of the backend take of host memory: {}", text);
                    Assertions::assertTrue(before.held.at(compute::hostDomain.value) > 0 && events->totals().held.at(compute::hostDomain.value) == before.held.at(compute::hostDomain.value),
                                           "the run gives back what it took, and the weights stay");
                } else {
                    // 128x128 frames: two placed and one fetched for each prediction; concatenating four parts is four kernels.
                    Assertions::require(text.contains("    moved     384 KiB placed, 192 KiB fetched\n"), "what a step moves, three times: {}", text);
                    Assertions::require(text.contains("    computed  66 kernels in 3 batches, "), "a step is one batch of 22 kernels: {}", text);
                    Assertions::require(text.contains("  host memory: ") && text.contains("held by the engine at the end, "),
                                        "what each memory holds: {}", text);
                    // The weights were placed before the run: they are held, and not counted as moved by it.
                    std::uint64_t placed = 0;
                    std::uint64_t cameFromFiles = 0;
                    for (const auto& [executor, did] : before.executors) {
                        placed += did.bytesPlaced;
                        cameFromFiles += did.bytesRead;
                    }
                    Assertions::assertTrue(placed > 0, "the weights were placed while the model was prepared");
                    Assertions::assertEqual(static_cast<std::uint64_t>(std::filesystem::file_size(options.weights)), cameFromFiles); // and read before that, once
                }
            }
        })
        .Execute();
}};

} // namespace
