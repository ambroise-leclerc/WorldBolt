// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.engine
// Role: prepares a learned model for the machine it runs on (ADR-012): traces its program, makes
//       the plan of each backend the command line allows, measures a step on each when the choice
//       is left to the workshop, and gives the model with the plan it is computed with. A plan
//       has one executor: one backend computes the whole model, in host memory or on one adapter.

export module worldbolt.app.engine;

import std;
import worldbolt.core;
import worldbolt.models.learned;
import worldbolt.sources;
import worldbolt.sources.nifti;
import worldbolt.sources.metaimage;
import worldbolt.sources.dicom;
import worldbolt.sources.png;
import worldbolt.sources.simulated;
import worldbolt.sources.camera;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.host;
import worldbolt.compute.backend;
import worldbolt.compute.avx2;
import worldbolt.compute.half;
import worldbolt.compute.machine;
import worldbolt.compute.vulkan;
import worldbolt.compute.vulkan.backend;
import worldbolt.compute.links;
import worldbolt.compute.safetensors;
import worldbolt.compute.lanes;
import worldbolt.compute.plan;
import worldbolt.compute.splitplan;
import worldbolt.compute.watched;
import worldbolt.events;
import worldbolt.models;
import worldbolt.robot;
import worldbolt.app.options;

export namespace worldbolt::app {

/// The Vulkan backend on an accelerator of `machine`: the one numbered `accelerator`, or the first
/// card a Vulkan driver shows. Fails with the reason when there is none, or when it cannot compute.
[[nodiscard]] Result<std::shared_ptr<const compute::Backend>> makeVulkanBackend(const compute::Machine& machine,
                                                                               std::optional<std::size_t> accelerator,
                                                                               std::shared_ptr<EventStream> events = nullptr,
                                                                               compute::ElementType precision = compute::ElementType::Float32,
                                                                               compute::VulkanBackend::Pace pace = compute::VulkanBackend::Pace::Whole) {
    if (machine.vulkanAdapters == 0) {
        return fail(ErrorCode::Unsupported,
                    machine.vulkanNote.empty() ? std::string{"no Vulkan driver shows an adapter on this machine"} : machine.vulkanNote);
    }
    const auto chosen = accelerator ? accelerator : machine.firstVulkanAccelerator();
    if (!chosen || *chosen >= machine.inventory.accelerators.size()) {
        return fail(ErrorCode::InvalidArgument,
                    std::format("there is no accelerator {} on this machine: --probe lists {}", accelerator.value_or(0),
                                machine.inventory.accelerators.size()));
    }
    const auto adapter = machine.vulkanAdapterOf(*chosen);
    if (!adapter) {
        return fail(ErrorCode::Unsupported, std::format("no Vulkan driver shows accelerator {}", *chosen));
    }
    auto backend = compute::VulkanBackend::create(*adapter, machine.inventory.accelerators[*chosen].domain, std::move(events), precision, pace);
    if (!backend) {
        return std::unexpected(backend.error());
    }
    return std::shared_ptr<const compute::Backend>{std::move(*backend)};
}

/// What a kind of backend that computes on a card holds its tensors in there.
[[nodiscard]] constexpr compute::ElementType precisionOf(BackendKind kind) noexcept {
    return kind == BackendKind::VulkanHalf ? compute::ElementType::Float16 : compute::ElementType::Float32;
}

/// The backend asked for, without a plan and without a measurement. Here `Fastest` is what can be
/// said without measuring: AVX2 when the machine has it, the reference otherwise. The choice by
/// measurement, which may take a card, is `prepareLearnedModel`'s. Asking for a backend the
/// machine cannot run fails with the reason. `accelerator` is used by the Vulkan backend only.
/// With `events`, what the backend does is published there: a backend in host memory is watched,
/// a backend on an adapter publishes by itself.
[[nodiscard]] Result<std::shared_ptr<const compute::Backend>> makeBackend(BackendKind kind,
                                                                         std::optional<std::size_t> accelerator = {},
                                                                         std::shared_ptr<EventStream> events = nullptr,
                                                                         compute::VulkanBackend::Pace pace = compute::VulkanBackend::Pace::Whole) {
    const auto inHostMemory = [&](std::shared_ptr<const compute::Backend> backend) -> std::shared_ptr<const compute::Backend> {
        if (!events) {
            return backend;
        }
        return std::make_shared<const compute::WatchedBackend>(std::move(backend), events);
    };
    if (kind == BackendKind::Reference) {
        return inHostMemory(std::make_shared<const compute::ReferenceBackend>());
    }
    if (kind == BackendKind::Half) {
        return inHostMemory(std::make_shared<const compute::HalfBackend>());
    }
    if (computesOnACard(kind)) {
        const auto machine = compute::surveyMachine();
        if (!machine) {
            return std::unexpected(machine.error());
        }
        return makeVulkanBackend(*machine, accelerator, events, precisionOf(kind), pace);
    }
    const compute::Processor processor = compute::probeProcessor();
    auto avx2 = compute::Avx2Backend::create(processor.vectorUnits);
    if (avx2) {
        return inHostMemory(std::move(*avx2));
    }
    if (kind == BackendKind::Avx2) {
        return std::unexpected(avx2.error());
    }
    return inHostMemory(std::make_shared<const compute::ReferenceBackend>());
}

/// "1.93 ms"
[[nodiscard]] std::string milliseconds(double seconds) { return std::format("{:.2f} ms", seconds * 1e3); }

/// "12.3 MiB", "565 KiB", "96 B"
[[nodiscard]] std::string byteCount(std::int64_t bytes) {
    const double size = static_cast<double>(bytes);
    if (std::abs(size) >= 1024.0 * 1024.0 * 1024.0) {
        return std::format("{:.2f} GiB", size / (1024.0 * 1024.0 * 1024.0));
    }
    if (std::abs(size) >= 1024.0 * 1024.0) {
        return std::format("{:.1f} MiB", size / (1024.0 * 1024.0));
    }
    if (std::abs(size) >= 1024.0) {
        return std::format("{:.0f} KiB", size / 1024.0);
    }
    return std::format("{} B", bytes);
}

/// What went over a link, in words: "23.1 MiB in 354 transfers, most of it 64 KiB at a time".
[[nodiscard]] std::string toldOf(const LinkTotals& link) {
    const auto bytes = [](std::uint64_t count) { return byteCount(static_cast<std::int64_t>(std::min<std::uint64_t>(count, std::numeric_limits<std::int64_t>::max()))); };
    return link.transfers == 1 ? std::format("{} in one transfer", bytes(link.bytes))
                               : std::format("{} in {} transfers, most of it {} at a time", bytes(link.bytes), link.transfers, bytes(link.usualBytes()));
}

/// What the engine published over a span, as lines: each executor that did something, what went over
/// each link between two memories (ADR-012), the mean time of each part of a step, and what each memory domain holds at the end, with the most it held
/// since the stream was opened. `during` is the totals of the span, `after` those at its end;
/// `nameOf` and `domainName` say what the numbers stand for, from a stream or from a file.
[[nodiscard]] std::string toldByTheEngine(const Totals& during, const Totals& after, const std::function<std::string(std::uint32_t)>& nameOf,
                                          const std::function<std::string(std::uint32_t)>& domainName) {
    std::string text;
    for (const auto& [executor, did] : during.executors) {
        // The longest time is the stream's: an executor that only prepared the run has one and did nothing in it.
        if (did.kernels == 0 && did.drawn == 0 && did.batches == 0 && did.bytesPlaced == 0 && did.bytesFetched == 0 && did.imagesHandedOver == 0) {
            // A read lane computes nothing: what it read is said of the link from a file, below.
            continue;
        }
        text += std::format("  {}\n", nameOf(executor));
        if (did.bytesPlaced != 0 || did.bytesFetched != 0 || did.batches != 0) {
            text += std::format("    moved     {} placed, {} fetched\n", byteCount(static_cast<std::int64_t>(did.bytesPlaced)),
                                byteCount(static_cast<std::int64_t>(did.bytesFetched)));
            text += std::format("    computed  {} kernels in {} batches, {} waiting for them, {} for the longest since the engine started\n",
                                did.kernels, did.batches, milliseconds(std::chrono::duration<double>(did.computing).count()),
                                milliseconds(std::chrono::duration<double>(did.longest).count()));
        } else {
            text += std::format("    computed  {} kernels in {}, {} for the longest since the engine started\n", did.kernels,
                                milliseconds(std::chrono::duration<double>(did.computing).count()),
                                milliseconds(std::chrono::duration<double>(did.longest).count()));
        }
        if (did.imagesHandedOver != 0 || did.drawn != 0) {
            text += std::format("    shown     {} images handed over, made of {} images and shapes drawn\n", did.imagesHandedOver, did.drawn);
        }
    }
    for (const auto& [ends, link] : during.links) {
        if (link.transfers != 0) {
            text += std::format("  {} to {}: {}\n", domainName(ends.from), domainName(ends.to), toldOf(link));
        }
    }
    if (!during.parts.empty()) {
        text += "  a step, the mean of each part\n";
        std::size_t widest = 9;
        for (const auto& [part, took] : during.parts) {
            widest = std::max(widest, took.times != 0 ? nameOf(part).size() : 0);
        }
        for (const auto& [part, took] : during.parts) {
            if (took.times != 0) {
                text += std::format("    {:<{}} {} over {} times\n", nameOf(part), widest,
                                    milliseconds(std::chrono::duration<double>(took.total).count() / static_cast<double>(took.times)),
                                    took.times);
            }
        }
    }
    for (const auto& [domain, held] : after.held) {
        const auto most = after.mostHeld.find(domain);
        text += std::format("  {}: {} held by the engine at the end, {} at most\n", domainName(domain), byteCount(held),
                            byteCount(most != after.mostHeld.end() ? most->second : held));
    }
    return text;
}

/// What the engine published between two totals of `stream`, as lines for the summary of a run.
/// `before` is the totals when the run started: what was done to prepare it, a step measured to
/// choose a backend, is not the run's.
[[nodiscard]] std::string eventsReport(const EventStream& stream, const Totals& before, const Totals& after) {
    const Totals run = since(after, before);
    return std::format("events      {} published by the engine during the run\n", run.events) +
           toldByTheEngine(run, after, [&](std::uint32_t number) { return stream.nameOf(number); }, [&](std::uint32_t domain) { return stream.domainName(domain); });
}

/// "AVX2 backend, float32, host memory", or "Vulkan backend on <adapter> (<driver>), float32,
/// card memory": what a result was computed with.
[[nodiscard]] std::string describeEngine(const compute::Backend& backend) {
    const std::string device = backend.device();
    return std::format("{} backend{}, {}, {}", backend.name(), device.empty() ? std::string{} : " on " + device,
                       compute::toString(backend.precision()),
                       backend.domain() == compute::hostDomain ? "host memory" : "card memory");
}

/// What the simulated source renders for the options: the scene of their number, with their
/// geometry and seed, and their pulsation when one was given.
[[nodiscard]] Result<SimulatedUltrasoundConfig> simulatedConfig(const Options& options) {
    SimulatedUltrasoundConfig config = sceneOf(options.scene, {.geometry = options.geometry, .seed = options.seed});
    if (options.pulsation) {
        // A scene is drawn so that its cavity is whole with the pulsation it has: another can take it out of the image.
        config.cavityPulsation = *options.pulsation;
        if (!keepsItsCavityWhole(config)) {
            return fail(ErrorCode::InvalidArgument,
                        std::format("with a pulsation of {:g} the cavity of scene {} leaves the image at its largest: it was drawn for {:g}",
                                    *options.pulsation, options.scene, sceneOf(options.scene).cavityPulsation));
        }
    }
    static_assert(mostCavitiesAsked == mostCavities);
    if (options.cavities > 1) {
        // Drawn once the pulsation is known: the others are clear of the first at its largest.
        config = withCavities(config, options.cavities);
        if (config.others.empty()) {
            return fail(ErrorCode::InvalidArgument, std::format("scene {} has no room for a second cavity clear of its first: take another scene", options.scene));
        }
        if (config.others.size() + 1 < options.cavities) {
            return fail(ErrorCode::InvalidArgument, std::format("scene {} has room for {} cavities clear of each other, not {}: take another scene, or fewer", options.scene, config.others.size() + 1,
                                                                options.cavities));
        }
        if (options.secondPulsates) {
            config = withSecondPulsating(config);
        }
    }
    return config;
}

/// The source the command line asks for, opened at its first frame.
[[nodiscard]] Result<std::unique_ptr<Source>> makeSource(const Options& options) {
    switch (options.source) {
    case SourceKind::Replay: return ReplaySource::open(options.input);
    case SourceKind::Nifti:
        return NiftiSource::open(options.input, {.modality = options.modality, .origin = options.origin, .window = options.window});
    case SourceKind::MetaImage:
        return MetaImageSource::open(options.input, {.modality = options.modality, .origin = options.origin, .window = options.window});
    case SourceKind::Png: return PngSource::open(options.input, {.modality = options.modality, .origin = options.origin, .window = options.window});
    case SourceKind::Camera: {
        auto camera = openCamera(options.input);
        if (!camera) {
            return std::unexpected(camera.error());
        }
        return CameraSource::create(std::move(*camera), options.geometry);
    }
    case SourceKind::Dicom: return DicomSource::open(options.input, {.origin = options.origin, .window = options.window});
    case SourceKind::Simulated: {
        std::shared_ptr<const ProbeMotion> motion;
        if (options.probeSweep) {
            motion = std::make_shared<SweepingProbe>(options.probeSweep->first, options.probeSweep->second);
        }
        const auto config = simulatedConfig(options);
        if (!config) {
            return std::unexpected(config.error());
        }
        return SimulatedUltrasoundSource::create(*config, std::move(motion));
    }
    case SourceKind::Synthetic: break;
    }
    return SyntheticUltrasoundSource::create({.geometry = options.geometry, .seed = options.seed});
}

/// The actions a recording carries, for the session that replays it: the session asks for the
/// action of a frame just after the source gave that frame.
class ReplayedActions final : public ActionSource {
public:
    /// `source` must outlive these actions.
    explicit ReplayedActions(const ReplaySource& source) noexcept : source_{&source} {}

    [[nodiscard]] Action actionBefore(std::uint64_t frame) override {
        static_cast<void>(frame);
        return source_->actionOfLast().value_or(Action{});
    }

private:
    const ReplaySource* source_;
};

/// What a session runs on: a source, and what tells the session how its probe was moved: the
/// simulated arm, a script, or the recording that is replayed.
struct Scene {
    std::unique_ptr<Source> source;
    std::shared_ptr<HeldProbe> held;           ///< The probe as the simulated arm holds it. Absent without `--robot`.
    std::unique_ptr<ScriptedActions> scripted; ///< The actions of a swept probe. Absent without a sweep.
    std::unique_ptr<ReplayedActions> replayed; ///< The actions of a recording that carries them. Absent otherwise.
    double metresPerColumn{0.0};               ///< What a column of the stream covers. 0 when the stream does not say.
    std::optional<SimulatedUltrasoundConfig> simulated; ///< What the simulated source renders, when it is the source.

    /// Where the actions of the session come from, or nothing.
    [[nodiscard]] ActionSource* actions() const noexcept {
        return held != nullptr ? static_cast<ActionSource*>(held.get()) : scripted != nullptr ? static_cast<ActionSource*>(scripted.get()) : replayed.get();
    }
};

/// The scene the command line asks for. With `--robot`, the simulated arm holds the probe of the
/// simulated source over tissue that drifts; a build without MuJoCo refuses it with the reason.
[[nodiscard]] Result<Scene> makeScene(const Options& options) {
    if (options.source == SourceKind::Replay) {
        // A recording that carries the actions of its frames tells them again, and says what a column covers.
        auto replay = ReplaySource::open(options.input);
        if (!replay) {
            return std::unexpected(replay.error());
        }
        Scene scene;
        scene.metresPerColumn = (*replay)->description().metresPerColumn;
        if ((*replay)->carriesActions() && !options.untold) {
            scene.replayed = std::make_unique<ReplayedActions>(**replay);
        }
        scene.source = std::move(*replay);
        return scene;
    }
    if (options.source != SourceKind::Simulated) {
        auto source = makeSource(options);
        if (!source) {
            return std::unexpected(source.error());
        }
        Scene scene;
        scene.metresPerColumn = (*source)->description().metresPerColumn;
        scene.source = std::move(*source);
        return scene;
    }
    const auto chosen = simulatedConfig(options);
    if (!chosen) {
        return std::unexpected(chosen.error());
    }
    const SimulatedUltrasoundConfig config = *chosen;
    Scene scene;
    scene.simulated = config;
    scene.metresPerColumn = config.widthMetres / config.geometry.width;
    std::shared_ptr<const ProbeMotion> motion;
    if (options.robot) {
        auto arm = ProbeHolder::create();
        if (!arm) {
            return std::unexpected(arm.error());
        }
        TissueDrift drift = options.drift;
        drift.seed = options.seed;
        scene.held = std::make_shared<HeldProbe>(std::move(*arm), drift, config.framesPerSecond, outOfPlaneOf(options.outOfPlane, options.seed));
        motion = scene.held;
    } else if (options.probeSweep) {
        const auto sweep = std::make_shared<SweepingProbe>(options.probeSweep->first, options.probeSweep->second);
        scene.scripted = std::make_unique<ScriptedActions>(sweep, config.framesPerSecond);
        motion = sweep;
    }
    auto source = SimulatedUltrasoundSource::create(config, std::move(motion));
    if (!source) {
        return std::unexpected(source.error());
    }
    scene.source = std::move(*source);
    return scene;
}

/// The program of the patch predictor of these weights on frames of this geometry: what it asks
/// of a backend when it is assembled and at each step. Nothing is computed to find it.
[[nodiscard]] Result<compute::Program> traceProgram(const compute::WeightsFile& weights, FrameGeometry geometry) {
    const auto tracing = std::make_shared<const compute::TracingBackend>();
    const auto model = PatchPredictor::create(weights, tracing);
    if (!model) {
        return std::unexpected(model.error());
    }
    const auto frame = Frame::create(geometry, 0, Timestamp{});
    if (!frame) {
        return std::unexpected(frame.error());
    }
    tracing->beginStep();
    if (const auto step = (*model)->step(*frame, *frame); !step) {
        return std::unexpected(step.error());
    }
    return tracing->program();
}

struct StepMeasureOptions {
    std::uint32_t passes{9};    ///< Steps timed, after one that is not.
    double budgetSeconds{0.5};  ///< Once this much time is spent and three steps are timed, no more are.
    /// When the first step alone takes longer than this, the measure stops there: that one time is
    /// all that is known, and it is enough to say the model is not faster than this.
    std::optional<double> giveUpAboveSeconds{};
};

/// The time of a step, and whether it is the time of a first step only.
struct StepMeasure {
    compute::LinkMeasure time{};
    bool firstStepOnly{false};
};

/// The time `model` takes to predict a frame of this geometry, as the median and the 95th
/// percentile of several steps. One step is run first and not counted: it pays for what a backend
/// prepares at its first use. The model is reset before and after.
[[nodiscard]] Result<StepMeasure> measureStep(WorldModel& model, FrameGeometry geometry, const StepMeasureOptions& options = {}) {
    if (options.passes == 0) {
        return fail(ErrorCode::InvalidArgument, "a measure needs at least one step");
    }
    model.reset();
    for (std::uint64_t sequence = 0; sequence < 2; ++sequence) {
        auto frame = Frame::create(geometry, sequence, Timestamp{std::chrono::milliseconds{33} * sequence});
        if (!frame) {
            return std::unexpected(frame.error());
        }
        // Values in [0, 1] that differ from pixel to pixel and from one frame to the next.
        std::size_t i = sequence * 7919;
        for (float& pixel : frame->pixels()) {
            pixel = static_cast<float>((i++ * 2654435761ULL) % 1000) / 999.0F;
        }
        if (auto observed = model.observe(*frame); !observed) {
            return std::unexpected(observed.error());
        }
    }
    std::vector<double> seconds;
    const auto started = std::chrono::steady_clock::now();
    for (std::uint32_t pass = 0; pass <= options.passes; ++pass) {
        const auto before = std::chrono::steady_clock::now();
        if (const auto predicted = model.predict(1); !predicted) {
            model.reset();
            return std::unexpected(predicted.error());
        }
        const auto after = std::chrono::steady_clock::now();
        const double taken = std::chrono::duration<double>(after - before).count();
        if (pass == 0 && options.giveUpAboveSeconds && taken > *options.giveUpAboveSeconds) {
            model.reset();
            const std::array<double, 1> first{taken};
            const auto only = compute::summarise(0, first);
            if (!only) {
                return std::unexpected(only.error());
            }
            return StepMeasure{.time = *only, .firstStepOnly = true};
        }
        if (pass != 0) {
            seconds.push_back(taken);
        }
        if (seconds.size() >= 3 && std::chrono::duration<double>(after - started).count() > options.budgetSeconds) {
            break;
        }
    }
    model.reset();
    const auto time = compute::summarise(0, seconds);
    if (!time) {
        return std::unexpected(time.error());
    }
    return StepMeasure{.time = *time, .firstStepOnly = false};
}

/// The links a plan of `program` on `executor` would rely on, measured now at the sizes the
/// program moves. An executor that computes on what the program reads relies on none. A link that
/// cannot be measured is left out: the plan will say that it is unknown.
[[nodiscard]] compute::MeasuredLinks measureLinksFor(const compute::Program& program, const compute::Executor& executor,
                                                     const compute::Machine& machine) {
    compute::MeasuredLinks links;
    if (!executor.holdsItsTensors || !executor.accelerator) {
        return links;
    }
    // The probes allocate what they move: a very large transfer is measured at this size instead.
    constexpr std::uint64_t largestProbe = 64ULL << 20;
    std::vector<std::uint64_t> sizes;
    for (const std::uint64_t bytes : {program.placedBytesPerStep, program.fetchedBytesPerStep}) {
        const std::uint64_t size = std::min(bytes, largestProbe);
        if (size != 0 && !std::ranges::contains(sizes, size)) {
            sizes.push_back(size);
        }
    }
    if (sizes.empty()) {
        return links;
    }
    if (executor.domain == compute::hostDomain) {
        if (auto copies = compute::measureHostCopy({.sizes = sizes, .passes = 5, .threads = 1, .memoryBudget = 4 * largestProbe})) {
            links.hostToHost = std::move(*copies);
        }
        return links;
    }
    const auto adapter = machine.vulkanAdapterOf(*executor.accelerator);
    if (!adapter) {
        return links;
    }
    if (auto card = compute::measureCardLinks(*adapter, {.sizes = sizes, .passes = 5, .largestTransfer = largestProbe})) {
        links.toAccelerator.emplace(*executor.accelerator, std::move(card->toCard));
        links.fromAccelerator.emplace(*executor.accelerator, std::move(card->fromCard));
    }
    return links;
}

/// A weights file as a read lane brought it, and what the reading took.
struct WeightsRead {
    compute::WeightsFile weights{};
    std::string lane{};  ///< The name of the lane.
    double seconds{0.0}; ///< From opening the lane to the last byte arriving. The parsing is not counted.
};

/// The lane of that kind on a file. Fails with Unsupported when the file system refuses the direct
/// lane: the mapping is not taken in its place silently. With `events`, what it reads is published there.
[[nodiscard]] Result<std::unique_ptr<compute::ReadLane>> openLane(const std::filesystem::path& file, LaneKind kind, const std::shared_ptr<EventStream>& events = nullptr) {
    const auto told = [&](std::unique_ptr<compute::ReadLane> lane) -> std::unique_ptr<compute::ReadLane> {
        return events ? std::make_unique<compute::WatchedLane>(std::move(lane), events) : std::move(lane);
    };
    if (kind == LaneKind::Direct) {
        auto direct = compute::DirectLane::open(file);
        if (!direct) {
            return std::unexpected(direct.error());
        }
        return told(std::move(*direct));
    }
    auto mapping = compute::MappedLane::open(file);
    if (!mapping) {
        return std::unexpected(mapping.error());
    }
    return told(std::move(*mapping));
}

/// Reads the weights file the command line names through the lane it names (ADR-012). The whole
/// file arrives as one range, by requests of 8 MiB, four at a time. Fails with Unsupported when
/// the file system refuses the direct lane: the mapping is not taken in its place silently.
/// With `events`, what the lane reads is published there.
[[nodiscard]] Result<WeightsRead> readWeights(const Options& options, const std::shared_ptr<EventStream>& events = nullptr) {
    using namespace worldbolt::compute;
    const auto before = std::chrono::steady_clock::now();
    const auto opened = openLane(options.weights, options.lane, events);
    if (!opened) {
        return std::unexpected(opened.error());
    }
    const std::unique_ptr<ReadLane>& lane = *opened;
    const auto file = readThrough(*lane);
    if (!file) {
        return fail(file.error().code, std::format("'{}': {}", options.weights.string(), file.error().message));
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - before;
    const std::span<const std::byte> bytes = file->bytes();
    auto weights = parseSafetensors(std::span<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
    if (!weights) {
        return fail(weights.error().code, std::format("'{}': {}", options.weights.string(), weights.error().message));
    }
    return WeightsRead{.weights = std::move(*weights), .lane = std::string{lane->name()}, .seconds = elapsed.count()};
}

/// The backend a plan names, among those that can be asked for.
[[nodiscard]] std::optional<BackendKind> kindOf(const compute::PlanSegment& segment) {
    return segment.backend == "reference"        ? std::optional{BackendKind::Reference}
           : segment.backend == "AVX2"           ? std::optional{BackendKind::Avx2}
           : segment.backend == "half-precision" ? std::optional{BackendKind::Half}
           : segment.backend == "Vulkan"         ? std::optional{segment.precision == compute::toString(compute::ElementType::Float16) ? BackendKind::VulkanHalf : BackendKind::Vulkan}
                                                 : std::nullopt;
}

/// A learned model ready to run, with the plan it is computed with and how the plan was chosen.
struct PreparedModel {
    std::unique_ptr<PatchPredictor> model;
    std::shared_ptr<const compute::Backend> backend; ///< What computes it: a new model of the same weights can reuse it.
    std::shared_ptr<const compute::WeightsFile> weights; ///< As they were read, for another model on the same backend.
    std::string weightsRead{}; ///< "565 KiB through the mapping lane in 0.21 ms"
    compute::ExecutionPlan plan{};
    compute::SplitPlan kept{}; ///< The same plan as a file keeps it: one block, computed whole by one executor.
    std::string choice{}; ///< "by the command line", "by the plan ...", or "by measuring a step: ..." with every candidate's time.
};

/// The bricks of the learned model, in the order they are computed: the blocks of a plan that shares it out.
constexpr std::size_t bricksOfTheModel = 3;

/// What names where the plan the options ask for is from.
[[nodiscard]] std::string whereThePlanIs(const Options& options) { return options.modelPlanText.empty() ? std::format("'{}'", options.modelPlan.string()) : std::string{"the experiment"}; }

/// The plan the options ask the learned model to be computed by, or nothing when they ask for none.
[[nodiscard]] Result<std::optional<compute::SplitPlan>> planAsked(const Options& options) {
    if (!options.planned()) {
        return std::optional<compute::SplitPlan>{};
    }
    auto kept = options.modelPlanText.empty() ? compute::readPlan(options.modelPlan) : compute::parsePlan(options.modelPlanText, whereThePlanIs(options));
    if (!kept) {
        return std::unexpected(kept.error());
    }
    return std::optional{std::move(*kept)};
}

[[nodiscard]] std::unexpected<Error> planDoesNotHold(const compute::SplitPlan& asked, const Options& options, std::string_view why) {
    return fail(ErrorCode::Unsupported, std::format("the plan {} of {} does not hold here: {}", compute::identityOf(asked), whereThePlanIs(options), why));
}

/// A learned model whose bricks are each computed by a backend that was named, on the command line or by a plan.
struct SharedOutModel {
    std::unique_ptr<PatchPredictor> model;
    std::shared_ptr<const compute::WeightsFile> weights;
    std::string weightsRead{};
    std::array<BackendKind, bricksOfTheModel> on{}; ///< Who computes each brick.
    std::optional<std::size_t> accelerator{}; ///< The card, when one computes a brick.
    /// The plan of it, a brick for a block: only where one was asked for, to be kept or to compute by.
    std::optional<compute::SplitPlan> kept{};
};

/// The plan of the learned model whose bricks these backends compute: which bricks each has, the weights it is given and what goes to it and comes
/// back at each step, found by assembling the model on backends that compute nothing. Refused when a memory
/// cannot hold its part, and when a backend has bricks that do not follow each other: a plan is of one or two parts.
[[nodiscard]] Result<compute::SplitPlan> planOfBricks(const compute::WeightsFile& weights, FrameGeometry geometry, const PatchPredictor::Backends& backends,
                                                      const std::array<std::optional<std::size_t>, bricksOfTheModel>& accelerators, const compute::Machine& machine) {
    using namespace worldbolt::compute;
    const auto program = traceProgram(weights, geometry);
    if (!program) {
        return std::unexpected(program.error());
    }
    // The parts: bricks that follow each other on one backend. One traced backend stands for each.
    std::vector<std::pair<std::size_t, std::size_t>> parts; // the first brick and the last
    PatchPredictor::Backends traced;
    std::vector<std::shared_ptr<const TracingBackend>> traces;
    for (std::size_t brick = 0; brick < backends.size(); ++brick) {
        if (brick != 0 && backends[brick] == backends[brick - 1]) {
            parts.back().second = brick;
        } else {
            parts.emplace_back(brick, brick);
            traces.push_back(std::make_shared<const TracingBackend>());
        }
        traced[brick] = traces.back();
    }
    if (parts.size() > 2) {
        return fail(ErrorCode::Unsupported, "a plan shares a model between two backends at most, each with bricks that follow each other: the encoder, the predictor, then the decoder");
    }
    const auto model = PatchPredictor::create(weights, traced);
    const auto frame = Frame::create(geometry, 0, Timestamp{});
    if (!model || !frame) {
        return std::unexpected(!model ? model.error() : frame.error());
    }
    for (const auto& trace : traces) {
        trace->beginStep();
    }
    if (const auto step = (*model)->step(*frame, *frame); !step) {
        return std::unexpected(step.error());
    }
    SplitPlan plan{.weights = weights.sha256, .program = digestOf(*program), .blocks = bricksOfTheModel, .heads = 1};
    for (std::size_t part = 0; part < parts.size(); ++part) {
        const auto [first, last] = parts[part];
        const Backend& backend = *backends[first];
        const auto* const vulkan = dynamic_cast<const VulkanBackend*>(&backend);
        const Executor executor = executorOf(backend, accelerators[first], vulkan != nullptr ? std::optional{vulkan->largestTensorBytes()} : std::nullopt,
                                             vulkan != nullptr ? std::optional{VulkanBackend::largeAttention} : std::nullopt);
        const Program asks = traces[part]->program();
        if (const auto held = planOn(asks, executor, machine.inventory, measureLinksFor(asks, executor, machine), WeightsInHost{.bytes = WeightsSource{weights}.hostBytes(), .byParts = false}); !held) {
            return std::unexpected(held.error());
        }
        const auto kept = [&](std::uint64_t bytes) { return backend.precision() == ElementType::Float16 ? bytes / sizeof(float) * elementSize(ElementType::Float16) : bytes; };
        plan.segments.push_back(segmentOn(backend, accelerators[first], first + 1, last + 1, kept(asks.weightBytes)));
        if (accelerators[first]) { // a part on the processor computes where its operands are
            const std::string there = std::format("accelerator {}", *accelerators[first]);
            plan.transfers.push_back({.from = "host", .to = there, .bytes = kept(asks.placedBytesPerStep)});
            plan.transfers.push_back({.from = there, .to = "host", .bytes = kept(asks.fetchedBytesPerStep)});
        }
    }
    return plan;
}

/// The learned model of the weights the options name, its bricks on the backends `--bricks` names, or on those of a plan
/// that shares them out. Nothing measured that it is worth what crosses from one backend to another. Its plan is made
/// when one is to be kept, or when it is computed by one, which is refused with the reason where it does not hold.
[[nodiscard]] Result<SharedOutModel> prepareSharedOut(const Options& options, FrameGeometry geometry, std::shared_ptr<EventStream> events = nullptr) {
    const auto plan = planAsked(options);
    if (!plan) {
        return std::unexpected(plan.error());
    }
    const std::optional<compute::SplitPlan>& asked = *plan;
    if (!options.bricks && !asked) {
        return fail(ErrorCode::InvalidArgument, "no backend is named for the bricks of the model");
    }
    auto read = readWeights(options, events);
    if (!read) {
        return std::unexpected(read.error());
    }
    SharedOutModel shared{.model = nullptr, .weights = std::make_shared<const compute::WeightsFile>(std::move(read->weights))};
    shared.weightsRead = std::format("{} through the {} lane in {}", compute::planBytes(shared.weights->bytes), read->lane, milliseconds(read->seconds));
    std::array<std::optional<std::size_t>, bricksOfTheModel> accelerators{};
    if (asked) {
        // What can be said before a backend is made is said first.
        if (asked->blocks != bricksOfTheModel) {
            return planDoesNotHold(*asked, options, std::format("it shares out a model of {} blocks, and this one has {} bricks", asked->blocks, bricksOfTheModel));
        }
        compute::SplitPlan now = *asked;
        now.weights = shared.weights->sha256;
        if (const auto why = compute::whyNotHeld(*asked, now)) {
            return planDoesNotHold(*asked, options, *why);
        }
        const auto program = traceProgram(*shared.weights, geometry);
        if (!program) {
            return std::unexpected(program.error());
        }
        if (asked->program != compute::digestOf(*program)) {
            return planDoesNotHold(*asked, options, std::format("it was made for frames of another size than {}x{}, or by a version that computed this model otherwise", geometry.width, geometry.height));
        }
        for (const compute::PlanSegment& segment : asked->segments) {
            const auto kind = kindOf(segment);
            if (!kind || computesOnACard(*kind) != segment.accelerator.has_value()) {
                return planDoesNotHold(*asked, options, std::format("this version has no {} backend {}", segment.backend, segment.accelerator ? "on an accelerator" : "on the processor"));
            }
            for (std::size_t block = segment.firstBlock; block <= segment.lastBlock; ++block) {
                shared.on[block - 1] = *kind;
                accelerators[block - 1] = segment.accelerator;
            }
        }
    } else {
        shared.on = *options.bricks;
    }
    std::optional<compute::Machine> machine;
    if (asked || !options.savePlan.empty() || std::ranges::any_of(shared.on, computesOnACard)) {
        auto surveyed = compute::surveyMachine();
        if (!surveyed) {
            return std::unexpected(surveyed.error());
        }
        machine = std::move(*surveyed);
    }
    PatchPredictor::Backends backends;
    for (std::size_t brick = 0; brick < backends.size(); ++brick) {
        const BackendKind kind = shared.on[brick];
        if (computesOnACard(kind) && !accelerators[brick]) {
            accelerators[brick] = options.adapter ? options.adapter : machine->firstVulkanAccelerator();
        }
        // Two bricks of one kind, on one device, are on one backend: nothing crosses between them.
        std::size_t before = 0;
        while (before < brick && (shared.on[before] != kind || accelerators[before] != accelerators[brick])) {
            ++before;
        }
        if (before < brick) {
            backends[brick] = backends[before];
            continue;
        }
        auto made = computesOnACard(kind) ? makeVulkanBackend(*machine, accelerators[brick], events, precisionOf(kind)) : makeBackend(kind, {}, events);
        if (!made) {
            return std::unexpected(made.error());
        }
        backends[brick] = std::move(*made);
        if (!shared.accelerator) {
            shared.accelerator = accelerators[brick];
        }
    }
    if (asked || !options.savePlan.empty()) {
        auto kept = planOfBricks(*shared.weights, geometry, backends, accelerators, *machine);
        if (!kept) {
            return std::unexpected(kept.error());
        }
        if (asked) {
            if (const auto why = compute::whyNotHeld(*asked, *kept)) {
                return planDoesNotHold(*asked, options, *why);
            }
        }
        shared.kept = std::move(*kept);
    }
    auto model = PatchPredictor::create(*shared.weights, std::move(backends));
    if (!model) {
        return std::unexpected(model.error());
    }
    shared.model = std::move(*model);
    shared.model->tellBricks(events);
    return shared;
}

/// The learned model of the weights the command line names, for frames of `geometry`, with its
/// plan (ADR-012).
///
/// With a backend named on the command line, the plan is the one on that backend, and it is
/// refused with the reason when it cannot hold. With `fastest`, every backend the machine can run
/// is a candidate: the reference, AVX2, and Vulkan on each accelerator a Vulkan driver shows. A
/// step of the model is measured on each candidate whose plan holds, and the fastest is taken.
/// What was measured of the others is kept in the text of the choice.
///
/// With a plan that was kept in a file, nothing is chosen: the plan says who computes, and is refused with the reason
/// when it was made for other weights, another size of frames, another device or driver.
[[nodiscard]] Result<PreparedModel> prepareLearnedModel(const Options& options, FrameGeometry geometry,
                                                        std::shared_ptr<EventStream> events = nullptr) {
    using namespace worldbolt::compute;
    auto read = readWeights(options, events);
    if (!read) {
        return std::unexpected(read.error());
    }
    const auto weights = std::make_shared<const WeightsFile>(std::move(read->weights));
    const auto program = traceProgram(*weights, geometry);
    if (!program) {
        return std::unexpected(program.error());
    }
    const std::string digest = digestOf(*program);
    BackendKind kind = options.backend;
    std::optional<std::size_t> adapter = options.adapter;
    const auto toFollow = planAsked(options);
    if (!toFollow) {
        return std::unexpected(toFollow.error());
    }
    const std::optional<SplitPlan>& asked = *toFollow;
    const auto refused = [&](std::string_view why) { return planDoesNotHold(*asked, options, why); };
    if (asked) {
        // What can be said before a backend is made is said first.
        if (asked->blocks != 1 || asked->segments.size() != 1) {
            return refused(std::format("it shares out a model of {} blocks, and this one is computed whole", asked->blocks));
        }
        SplitPlan now = *asked;
        now.weights = weights->sha256;
        if (const auto why = whyNotHeld(*asked, now)) {
            return refused(*why);
        }
        if (asked->program != digest) {
            return refused(std::format("it was made for frames of another size than {}x{}, or by a version that computed this model otherwise", geometry.width, geometry.height));
        }
        const auto named = kindOf(asked->segments.front());
        if (!named) {
            return refused(std::format("this version has no {} backend", asked->segments.front().backend));
        }
        kind = *named;
        adapter = asked->segments.front().accelerator;
    }
    const auto machine = surveyMachine();
    if (!machine) {
        return std::unexpected(machine.error());
    }

    const WeightsInHost reading{.bytes = WeightsSource{*weights}.hostBytes(), .byParts = false}; // kept: another model can be made of them
    struct Offer {
        Candidate candidate;
        std::shared_ptr<const Backend> backend;
        std::unique_ptr<PatchPredictor> model;
        std::optional<Error> error; ///< Why there is no plan, with its own error code.
        bool firstStepOnly{false};  ///< Its measure is the time of one first step: it was not tried further.
    };
    std::vector<Offer> offers;
    const bool measured = kind == BackendKind::Fastest;
    const auto offer = [&](std::string label, Result<std::shared_ptr<const Backend>> backend, std::optional<std::size_t> accelerator) {
        Offer made{.candidate = {.label = std::move(label), .plan = {}, .step = {}, .reason = {}}, .backend = {}, .model = {}, .error = {}, .firstStepOnly = false};
        const auto refuse = [&](const Error& error) {
            made.candidate.plan.reset();
            made.candidate.reason = error.message;
            made.error = error;
            offers.push_back(std::move(made));
        };
        if (!backend) {
            refuse(backend.error());
            return;
        }
        made.backend = std::move(*backend);
        const auto vulkan = std::dynamic_pointer_cast<const VulkanBackend>(made.backend);
        const Executor executor =
            executorOf(*made.backend, accelerator, vulkan ? std::optional{vulkan->largestTensorBytes()} : std::nullopt,
                                             vulkan ? std::optional{VulkanBackend::largeAttention} : std::nullopt);
        auto plan = planOn(*program, executor, machine->inventory, measureLinksFor(*program, executor, *machine), reading);
        if (!plan) {
            refuse(plan.error());
            return;
        }
        made.candidate.plan = std::move(*plan);
        auto model = PatchPredictor::create(*weights, made.backend);
        if (!model) {
            refuse(model.error());
            return;
        }
        made.model = std::move(*model);
        made.model->tellBricks(events); // with a stream, its bricks say what each took
        if (measured) {
            // A candidate whose first step alone is twenty times slower than the best so far is
            // not tried further: it cannot be chosen, and its other steps would only cost time.
            StepMeasureOptions measure;
            for (const Offer& other : offers) {
                if (other.candidate.step && !other.firstStepOnly) {
                    const double bound = 20.0 * other.candidate.step->medianSeconds;
                    measure.giveUpAboveSeconds = std::min(measure.giveUpAboveSeconds.value_or(bound), bound);
                }
            }
            if (auto step = measureStep(*made.model, geometry, measure)) {
                made.candidate.step = step->time;
                made.firstStepOnly = step->firstStepOnly;
            } else {
                made.candidate.reason = step.error().message;
            }
        }
        offers.push_back(std::move(made));
    };

    if (computesOnACard(kind)) {
        const auto accelerator = adapter ? adapter : machine->firstVulkanAccelerator();
        offer(kind == BackendKind::VulkanHalf ? "Vulkan in 16-bit floats" : "Vulkan", makeVulkanBackend(*machine, adapter, events, precisionOf(kind)), accelerator);
    } else if (kind != BackendKind::Fastest) {
        offer(kind == BackendKind::Avx2 ? "AVX2" : kind == BackendKind::Half ? "half-precision" : "reference",
              makeBackend(kind, {}, events), std::nullopt);
    } else {
        // The order decides nothing but the time the choice takes: see the bound above.
        for (std::size_t accelerator = 0; accelerator < machine->inventory.accelerators.size(); ++accelerator) {
            if (machine->vulkanAdapterOf(accelerator)) {
                offer(std::format("Vulkan on accelerator {}", accelerator), makeVulkanBackend(*machine, accelerator, events), accelerator);
            }
        }
        if (auto avx2 = makeBackend(BackendKind::Avx2, {}, events)) {
            offer("AVX2", std::move(avx2), std::nullopt);
        }
        offer("reference", makeBackend(BackendKind::Reference, {}, events), std::nullopt);
    }

    std::size_t chosen = 0;
    std::string choice = "by the command line";
    if (measured) {
        std::vector<Candidate> candidates;
        for (const Offer& made : offers) {
            candidates.push_back(made.candidate);
        }
        const auto best = chooseByMeasure(candidates);
        if (!best) {
            return std::unexpected(best.error());
        }
        chosen = *best;
        choice = "by measuring a step: ";
        // The chosen one first, then the others as they were tried.
        std::vector<std::size_t> order{chosen};
        for (std::size_t i = 0; i < offers.size(); ++i) {
            if (i != chosen) {
                order.push_back(i);
            }
        }
        for (const std::size_t i : order) {
            const Candidate& candidate = offers[i].candidate;
            choice += std::format("{}{} {}", i == chosen ? "" : ", ", candidate.label,
                                  !candidate.step ? std::format("not tried ({})", candidate.reason)
                                  : offers[i].firstStepOnly
                                      ? std::format("over {} (its first step, not tried further)", milliseconds(candidate.step->medianSeconds))
                                      : milliseconds(candidate.step->medianSeconds));
        }
    } else if (!offers.front().candidate.plan) {
        return std::unexpected(*offers.front().error);
    }
    Offer& taken = offers[chosen];
    SplitPlan kept{.weights = weights->sha256, .program = digest, .blocks = 1, .heads = 1};
    const Executor& executor = taken.candidate.plan->executor;
    kept.segments.push_back(segmentOn(*taken.backend, executor.accelerator, 1, 1,
                                      executor.precision == ElementType::Float16 ? program->weightBytes / sizeof(float) * elementSize(ElementType::Float16) : program->weightBytes));
    kept.transfers = transfersOf(kept.segments, program->placedBytesPerStep, 0, program->fetchedBytesPerStep);
    if (asked) {
        if (const auto why = whyNotHeld(*asked, kept)) {
            return refused(*why);
        }
        choice = std::format("by the plan {} of {}", identityOf(*asked), whereThePlanIs(options));
    }
    return PreparedModel{.model = std::move(taken.model),
                         .backend = std::move(taken.backend),
                         .weights = weights,
                         .weightsRead = std::format("{} through the {} lane in {}", planBytes(weights->bytes), read->lane,
                                                    milliseconds(read->seconds)),
                         .plan = std::move(*taken.candidate.plan),
                         .kept = std::move(kept),
                         .choice = std::move(choice)};
}

} // namespace worldbolt::app
