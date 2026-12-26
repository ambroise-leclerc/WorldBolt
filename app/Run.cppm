// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: what a run of the command line is made of, a source, a model, a session and its sinks,
//       and the summary printed when it is over. The same run is driven to its end at once, or
//       step by step while a window shows it.

export module worldbolt.app.run;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.terms;
import worldbolt.events.file;
import worldbolt.sources;
import worldbolt.sources.camera;
import worldbolt.models;
import worldbolt.models.filter;
import worldbolt.models.learned;
import worldbolt.compute.backend;
import worldbolt.compute.tensor;
import worldbolt.compute.plan;
import worldbolt.compute.splitplan;
import worldbolt.compute.safetensors;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.robot;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.compared;

export namespace worldbolt::app {

/// The file the events of a run are written to, and the stream they are read from. Whoever
/// drives the run adds to it between two steps, outside what the session measures: the session
/// does not know its events are written down, and measures the same with the file as without.
/// It is the first thing a run holds and so the last it lets go of.
class EventsFile {
public:
    [[nodiscard]] static Result<std::shared_ptr<EventsFile>> create(const std::filesystem::path& path, std::shared_ptr<const EventStream> events) {
        auto writer = EventsWriter::create(path);
        if (!writer) {
            return std::unexpected(writer.error());
        }
        return std::shared_ptr<EventsFile>{new EventsFile{std::move(*writer), std::move(events)}};
    }

    EventsFile(const EventsFile&) = delete;
    EventsFile& operator=(const EventsFile&) = delete;
    ~EventsFile() {
        // A file nobody closed: nobody is left to tell of a failure, and it then misses its last events.
        if (!closed_) {
            static_cast<void>(close());
        }
    }

    /// Adds to the file what the stream published since the last time, and lets it be read.
    [[nodiscard]] Result<void> drain() {
        if (const auto drained = writer_.drain(*events_); !drained) {
            return drained;
        }
        return writer_.flush();
    }

    /// Adds what is left and closes the file. What the stream publishes after that is not written.
    [[nodiscard]] Result<void> close() {
        closed_ = true;
        if (const auto drained = writer_.drain(*events_); !drained) {
            return drained;
        }
        return writer_.close();
    }

    [[nodiscard]] const EventsWriter& writer() const noexcept { return writer_; }

private:
    EventsFile(EventsWriter writer, std::shared_ptr<const EventStream> events) : writer_{std::move(writer)}, events_{std::move(events)} {}

    EventsWriter writer_;
    std::shared_ptr<const EventStream> events_;
    bool closed_{false};
};


/// A learned model once prepared: what another model of the same weights is made from, without
/// reading the weights or choosing a backend again.
struct LearnedKept {
    PatchPredictor::Backends backends; ///< Of each brick.
    std::shared_ptr<const compute::WeightsFile> weights;
    FrameGeometry geometry{}; ///< What the plan was made for.
    std::string engine;       ///< The lines that say what it is computed with.
    /// What computes it, as the command line would ask for it: the backend that was taken, by the
    /// command line or by measuring, and the accelerator when it is a card.
    BackendKind computedOn{BackendKind::Reference};
    std::optional<std::size_t> accelerator{};
    compute::SplitPlan plan{}; ///< The plan as a file keeps it. Of a model whose bricks were shared out, only when it was asked for.
    std::optional<std::array<BackendKind, bricksOfTheModel>> bricks{}; ///< Who computes each, when they were shared out.
};

/// The model, and for a learned one the lines that say what it was computed with.
struct ChosenModel {
    std::unique_ptr<WorldModel> model;
    std::string engine;
    PatchPredictor* learned{nullptr}; ///< `model`, when it is the learned one.
    std::optional<LearnedKept> kept{}; ///< Of a learned model: what the next one of the same weights can be made from.
};

/// The model the options ask for. `kept`, when given and made for this geometry, is what a
/// learned model is made from; otherwise the learned model is prepared, which reads the weights
/// and, left to choose, measures a step on each backend.
[[nodiscard]] Result<ChosenModel> makeModel(const Options& options, FrameGeometry geometry, double metresPerColumn,
                                            const std::shared_ptr<EventStream>& events, const LearnedKept* kept = nullptr) {
    if (options.model == ModelKind::Shift) {
        if (options.source == SourceKind::Replay && !(metresPerColumn > 0.0)) {
            return fail(ErrorCode::Unsupported, "this recording does not say what a column covers: a motion of the probe in metres cannot move its image");
        }
        auto shifted = ProbeShiftModel::create(metresPerColumn);
        if (!shifted) {
            return std::unexpected(shifted.error());
        }
        return ChosenModel{std::move(*shifted), {}, nullptr, std::nullopt};
    }
    if (options.model == ModelKind::Learned && kept != nullptr && kept->geometry == geometry) {
        auto again = PatchPredictor::create(*kept->weights, kept->backends);
        if (!again) {
            return std::unexpected(again.error());
        }
        PatchPredictor* const learned = again->get();
        learned->seesColumnsOf(metresPerColumn);
        learned->tellBricks(events);
        return ChosenModel{std::move(*again), kept->engine, learned, *kept};
    }
    // Two ways to be told who computes the bricks of the model: one by one, or by a plan that shares them out.
    bool byBricks = options.model == ModelKind::Learned && options.bricks.has_value();
    std::string planName;
    if (options.model == ModelKind::Learned && options.planned()) {
        const auto asked = planAsked(options);
        if (!asked) {
            return std::unexpected(asked.error());
        }
        byBricks = (*asked)->blocks == bricksOfTheModel;
        planName = compute::identityOf(**asked);
    }
    if (std::error_code ignored; options.model == ModelKind::Learned && !options.savePlan.empty() && std::filesystem::exists(std::filesystem::symlink_status(options.savePlan, ignored))) {
        return fail(ErrorCode::Io, std::format("cannot create '{}': a file that exists is not written over", options.savePlan.string())); // said before the choice, not after
    }
    if (byBricks) {
        auto shared = prepareSharedOut(options, geometry, events);
        if (!shared) {
            return std::unexpected(shared.error());
        }
        PatchPredictor* const learned = shared->model.get();
        const PatchPredictor::Backends& backends = learned->backends();
        std::string engine = std::format("weights sha256 {}\n{}\nread        {}\nengine      encoder on the {}\nengine      predictor on the {}\nengine      decoder on the {}\n",
                                         learned->weightsDigest(), describeTerms(learned->terms()), shared->weightsRead, describeEngine(*backends[0]), describeEngine(*backends[1]), describeEngine(*backends[2]));
        if (shared->kept) {
            const compute::SplitPlan& plan = *shared->kept;
            engine += std::format("plan        {}: the encoder, the predictor and the decoder are its blocks 1 to 3; {}", compute::identityOf(plan), compute::segmentsInWords(plan));
            for (const compute::StepTransfer& transfer : plan.transfers) {
                engine += std::format("\n            at each step, {} from {} to {}", compute::planBytes(transfer.bytes), transfer.from, transfer.to);
            }
            engine += "\n";
        }
        engine += options.planned() ? std::format("chosen      by the plan {} of {}: nothing measured that it is worth what crosses", planName, whereThePlanIs(options))
                  : shared->kept    ? std::string{"chosen      brick by brick, as asked: nothing measured that it is worth what crosses"}
                                    : std::string{"chosen      brick by brick, as asked: it is no plan, and nothing measured that it is worth what crosses"};
        if (!options.savePlan.empty()) {
            if (const auto written = compute::writePlan(options.savePlan, *shared->kept); !written) {
                return std::unexpected(written.error());
            }
            engine += std::format("\nkept        the plan {} is written to {}: --model-plan runs it again, and chooses nothing", compute::identityOf(*shared->kept), options.savePlan.string());
        }
        learned->seesColumnsOf(metresPerColumn);
        LearnedKept keep{.backends = backends, .weights = shared->weights, .geometry = geometry, .engine = engine, .accelerator = shared->accelerator, .bricks = shared->on};
        if (shared->kept) {
            keep.plan = *shared->kept;
        }
        return ChosenModel{std::move(shared->model), std::move(engine), learned, std::move(keep)};
    }
    if (options.model == ModelKind::Learned) {
        auto prepared = prepareLearnedModel(options, geometry, events);
        if (!prepared) {
            return std::unexpected(prepared.error());
        }
        std::string engine = std::format("weights sha256 {}\n{}\nread        {}\nengine      {}\nplan        {}\nchosen      {}",
                                         prepared->model->weightsDigest(), describeTerms(prepared->model->terms()), prepared->weightsRead,
                                         describeEngine(*prepared->backend), compute::summarise(prepared->plan),
                                         prepared->choice);
        if (!options.savePlan.empty()) {
            if (const auto written = compute::writePlan(options.savePlan, prepared->kept); !written) {
                return std::unexpected(written.error());
            }
            engine += std::format("\nkept        the plan {} is written to {}: --model-plan runs it again, and chooses nothing", compute::identityOf(prepared->kept), options.savePlan.string());
        }
        if (options.plan) {
            // The whole plan, and what its links say of the time of its transfers.
            std::string text = compute::describe(prepared->plan);
            if (!prepared->plan.transfersPerStep.empty()) {
                text += std::format("transfers of a step estimated at {} from the measures of the links\n",
                                    milliseconds(prepared->plan.estimatedTransferSeconds()));
            }
            for (const auto line : std::views::split(std::string_view{text}.substr(0, text.size() - 1), '\n')) {
                engine += std::format("\n            {}", std::string_view{line});
            }
        }
        PatchPredictor* const learned = prepared->model.get();
        learned->seesColumnsOf(metresPerColumn);
        const std::string& executor = prepared->plan.executor.name;
        LearnedKept keep{.backends = {prepared->backend, prepared->backend, prepared->backend},
                         .weights = prepared->weights,
                         .geometry = geometry,
                         .engine = engine,
                         .computedOn = executor == "Vulkan" ? (prepared->plan.executor.precision == compute::ElementType::Float16 ? BackendKind::VulkanHalf : BackendKind::Vulkan) : executor == "AVX2" ? BackendKind::Avx2 : executor == "half-precision" ? BackendKind::Half : BackendKind::Reference,
                         .accelerator = executor == "Vulkan" ? prepared->plan.executor.accelerator : std::nullopt,
                         .plan = prepared->kept};
        return ChosenModel{std::move(prepared->model), std::move(engine), learned, std::move(keep)};
    }
    if (options.model == ModelKind::Filter) {
        return ChosenModel{std::make_unique<FittedFilterModel>(), {}, nullptr, std::nullopt};
    }
    if (options.model == ModelKind::Recent) {
        return ChosenModel{std::make_unique<RecentFilterModel>(), {}, nullptr, std::nullopt};
    }
    if (options.model == ModelKind::Linear) {
        return ChosenModel{std::make_unique<LinearExtrapolationModel>(), {}, nullptr, std::nullopt};
    }
    return ChosenModel{std::make_unique<PersistenceModel>(), {}, nullptr, std::nullopt};
}

/// A run: built once, and not moved, since the session keeps the addresses of its parts.
struct Run {
    Run() = default;
    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;

    /// The file of the events of the run, when one was asked for. Declared first: destroyed last,
    /// after the model and its backend gave back what they held, which is then written too.
    std::shared_ptr<EventsFile> eventsFile;
    Scene scene;
    ChosenModel chosen;
    std::optional<Session> session;
    MetricsSink metrics;
    LatenessSink lateness; ///< Of a source that does not wait. Empty for the others.
    std::unique_ptr<GuidanceSink> guidance;
    std::unique_ptr<ComparedModel> compared; ///< The second predictor run on the same frames, when one was asked for.
    std::unique_ptr<RecordingSink> recording;
    std::filesystem::path recordingFile; ///< What it writes, when there is one.
    std::shared_ptr<EventStream> events; ///< Where the engine tells what it does. Null: nowhere.
    Totals beforeRun;                    ///< What the stream counted when the run was ready to start.
};

/// The run the command line asks for, ready for its first step. With `events`, the engine and the
/// session tell there what they do. With `kept`, a learned model is made from what an earlier run
/// prepared.
[[nodiscard]] Result<std::unique_ptr<Run>> prepareRun(const Options& options, std::shared_ptr<EventStream> events,
                                                      const LearnedKept* kept = nullptr) {
    auto run = std::make_unique<Run>();
    auto scene = makeScene(options);
    if (!scene) {
        return std::unexpected(scene.error());
    }
    run->scene = std::move(*scene);
    // A file of events needs a stream for the engine to tell what it does in, asked for otherwise or not.
    run->events = !events && !options.eventsFile.empty() ? std::make_shared<EventStream>() : std::move(events);
    if (options.model == ModelKind::Shift && options.source == SourceKind::Replay && run->scene.actions() == nullptr) {
        // Told nothing, shifted persistence is persistence: on a recording it would be measured under a name it does not earn.
        return fail(ErrorCode::Unsupported, "this recording does not tell how the probe moved: --model shift would be persistence");
    }
    const StreamDescription& stream = run->scene.source->description();
    auto chosen = makeModel(options, stream.geometry, run->scene.metresPerColumn, run->events, kept);
    if (!chosen) {
        return std::unexpected(chosen.error());
    }
    run->chosen = std::move(*chosen);

    Session& session = run->session.emplace(*run->scene.source, *run->chosen.model);
    session.publishTo(run->events);
    if (ActionSource* actions = run->scene.actions(); actions != nullptr) {
        session.setActions(*actions);
    }
    session.attach(run->metrics);
    session.attach(run->lateness);
    if (options.compare) {
        // A second predictor on the same frames: a sink, so that the session measures what it would have alone.
        if (*options.compare == ModelKind::Learned) {
            return fail(ErrorCode::InvalidArgument, "a session is compared with a predictor that learns nothing");
        }
        if (*options.compare == ModelKind::Shift && options.source == SourceKind::Replay && run->scene.actions() == nullptr) {
            return fail(ErrorCode::Unsupported, "this recording does not tell how the probe moved: --compare shift would be persistence");
        }
        Options other = options;
        other.model = *options.compare;
        auto second = makeModel(other, stream.geometry, run->scene.metresPerColumn, nullptr);
        if (!second) {
            return std::unexpected(second.error());
        }
        run->compared = std::make_unique<ComparedModel>(std::move(second->model));
        session.attach(*run->compared);
    }
    // The arm is guided by a sink: with no guide, the same sink watches and commands nothing.
    if (run->scene.held != nullptr) {
        run->guidance = std::make_unique<GuidanceSink>(run->scene.held,
                                                       options.guide == GuideKind::Observed ? GuidanceFrame::Observed : GuidanceFrame::Predicted,
                                                       run->scene.metresPerColumn, options.guide == GuideKind::None ? 0.0 : 1.0);
        if (options.guide == GuideKind::Predicted) {
            run->guidance->lookAhead(*run->chosen.model, options.anticipate, options.anticipateBy);
        }
        run->guidance->goOnUnseen(options.goOnUnseen);
        run->guidance->delayCommands(options.commandDelay);
        if (run->scene.simulated) {
            run->guidance->knowCavity(*run->scene.simulated);
        }
        session.attach(*run->guidance);
    }
    if (!options.record.empty()) {
        // A session that is told what was done records it with each frame.
        auto created = RecordingSink::create(options.record, stream, run->scene.actions() != nullptr);
        if (!created) {
            return std::unexpected(created.error());
        }
        run->recording = std::move(*created);
        run->recordingFile = options.record;
        session.attach(*run->recording);
    }
    if (!options.eventsFile.empty()) {
        auto created = EventsFile::create(options.eventsFile, run->events);
        if (!created) {
            return std::unexpected(created.error());
        }
        run->eventsFile = std::move(*created);
    }
    run->beforeRun = run->events ? run->events->totals() : Totals{};
    return run;
}

/// Makes a recorder of the session of a run write the frames it observes from its next step on, to
/// `path` or, when a file has that name, to the first of `path` with -2, -3 and so on before its
/// extension that is free: a recording is never written over. Called between two steps. Gives the
/// file. The first frame of it keeps the number it carries, and the action that led to it.
[[nodiscard]] Result<std::filesystem::path> startRecording(Run& run, const std::filesystem::path& path) {
    if (path.filename().empty()) {
        return fail(ErrorCode::InvalidArgument, "a recording is written to a file that has a name");
    }
    if (run.recording != nullptr) {
        return fail(ErrorCode::InvalidArgument, std::format("this session is already recorded, to '{}'", run.recordingFile.string()));
    }
    for (std::size_t number = 1; number <= 9999; ++number) {
        std::filesystem::path file = path;
        if (number > 1) {
            file.replace_filename(std::format("{}-{}{}", path.stem().string(), number, path.extension().string()));
        }
        const auto taken = [&] {
            std::error_code unknown;
            return std::filesystem::exists(std::filesystem::symlink_status(file, unknown));
        };
        if (taken()) {
            continue;
        }
        auto created = RecordingSink::create(file, run.scene.source->description(), run.scene.actions() != nullptr, true);
        if (!created) {
            if (taken()) {
                continue; // it was made by another in between
            }
            return std::unexpected(created.error());
        }
        run.recording = std::move(*created);
        run.recordingFile = file;
        run.session->attach(*run.recording);
        return file;
    }
    return fail(ErrorCode::Io, std::format("'{}' and its 9998 numbered names all exist: nothing is recorded", path.string()));
}

/// Ends the recording of a run between two steps: its file is closed, and the session goes on
/// without it. The recorder is handed over, for what it counted. Fails when the file could not be
/// closed whole: the session is no longer recorded then either.
[[nodiscard]] Result<std::unique_ptr<RecordingSink>> endRecording(Run& run) {
    if (run.recording == nullptr) {
        return fail(ErrorCode::InvalidArgument, "this session is not recorded");
    }
    run.session->detach(*run.recording);
    std::unique_ptr<RecordingSink> ended = std::move(run.recording);
    if (const auto closed = ended->finish(); !closed) {
        return std::unexpected(closed.error());
    }
    return ended;
}

/// Drives a run: steps until its source ends or `maxSteps` were run (0: no limit), then finishes
/// its session. The events of each step are written to their file, when the run has one, between
/// that step and the next: outside what the session measures. Gives the number of steps run.
[[nodiscard]] Result<std::uint64_t> drive(Run& run, std::uint64_t maxSteps = 0) {
    std::uint64_t done = 0;
    while (maxSteps == 0 || done < maxSteps) {
        const auto more = run.session->step();
        if (!more) {
            return std::unexpected(more.error());
        }
        if (run.eventsFile) {
            if (const auto written = run.eventsFile->drain(); !written) {
                return std::unexpected(written.error());
            }
        }
        if (!*more) {
            break;
        }
        ++done;
    }
    if (const auto finished = run.session->finish(); !finished) {
        return std::unexpected(finished.error());
    }
    if (run.eventsFile) {
        if (const auto written = run.eventsFile->drain(); !written) {
            return std::unexpected(written.error());
        }
    }
    return done;
}

/// Takes a run down and closes the file of its events, when it has one: what the model and its
/// backend give back when they go is published then, and is written before the file is closed.
/// A failure to write it is told, where a run that is only dropped would tell nobody.
[[nodiscard]] Result<void> takeDown(std::unique_ptr<Run> run) {
    if (run == nullptr) {
        return {};
    }
    const std::shared_ptr<EventsFile> file = std::move(run->eventsFile);
    run.reset();
    return file ? file->close() : Result<void>{};
}

/// The options of a run as it was computed: where the backend of a learned model was left to
/// choose, the one that was taken, with its accelerator when it is a card. An experiment saved
/// with these is run again on what computed it, and not on what another day's measure prefers.
/// Computed by a plan, they hold that plan.
[[nodiscard]] Options asComputed(const Options& options, const Run& run) {
    Options computed = options;
    if (run.chosen.kept && options.model == ModelKind::Learned && options.bricks) {
        computed.adapter = run.chosen.kept->accelerator;
    } else if (run.chosen.kept && options.model == ModelKind::Learned && options.planned()) {
        computed.modelPlan.clear();
        computed.modelPlanText = compute::fileTextOf(run.chosen.kept->plan); // the plan itself: its file can go
    } else if (run.chosen.kept && options.model == ModelKind::Learned) {
        computed.backend = run.chosen.kept->computedOn;
        computed.adapter = run.chosen.kept->accelerator;
    }
    return computed;
}

/// Ages, as a line of a run or of a window says them.
[[nodiscard]] std::string agesInWords(const Ages& ages) {
    return std::format("mean {:.0f} ms, {:.0f} ms at worst", ages.mean() * 1e3, ages.worst * 1e3);
}

/// What a run measured, as the lines printed when it is over.
[[nodiscard]] std::string summary(const Run& run, const Options& options) {
    const PredictionStatistics& statistics = run.metrics.statistics();
    const StreamDescription& stream = run.scene.source->description();
    std::string text;
    text += std::format("source      {} ({}x{}, {})\n", stream.name, stream.geometry.width, stream.geometry.height,
                 toString(stream.modality));
    text += std::format("data        {}\n", stream.provenance == stream.origin
                                       ? std::string{toString(stream.origin)}
                                       : std::format("{}, {}", toString(stream.origin), toString(stream.provenance)));
    if (run.scene.simulated) {
        text += std::format("scene       {}\n", describeScene(*run.scene.simulated));
    }
    text += std::format("model       {}\n", run.chosen.model->name());
    if (!run.chosen.engine.empty()) {
        text += std::format("{}\n", run.chosen.engine);
    }
    text += std::format("frames      {} observed, {} scored\n", statistics.frames, statistics.scoredFrames);
    if (const auto* const camera = dynamic_cast<const CameraSource*>(run.scene.source.get())) {
        text += std::format("camera      {} images it took between these frames were not read; {}\n", camera->missed(),
                            stream.framesPerSecond > 0.0 ? std::format("it states {:g} a second, and can give fewer", stream.framesPerSecond) : std::string{"it does not state how many it takes a second"});
    }
    if (const LatenessStatistics& late = run.lateness.statistics(); late.received.count != 0) {
        text += std::format("age         of an image when it reached the session: {}{}\n", agesInWords(late.received),
                            late.untimed == 0 ? "" : ", from when it came: the camera does not say when it was taken");
        if (late.predicted.count != 0) {
            text += std::format("            when the prediction of it was ready: {}\n", agesInWords(late.predicted));
        }
    }
    if (statistics.scoredFrames > 0) {
        text += std::format("mean MSE    {:.6f}\n", statistics.meanSquaredError);
        text += std::format("worst MSE   {:.6f}\n", statistics.worstSquaredError);
        text += std::format("PSNR        {:.2f} dB\n", statistics.peakSignalToNoiseRatio());
        text += std::format("predict     mean {:.3f} ms, worst {:.3f} ms per step\n", statistics.meanPredictionSeconds * 1e3,
                     statistics.worstPredictionSeconds * 1e3);
    }
    if (run.compared) {
        text += std::format("compared    {}\n", describe(run.compared->compared()));
    }
    if (run.guidance) {
        const GuidanceStatistics& tracked = run.guidance->statistics();
        text += std::format("robot       {} (simulated: nothing real is moved)\n", run.scene.held->holder().description());
        text += std::format("tissue      {}\n", describe(options.drift));
        if (options.outOfPlane) {
            text += std::format("            and across the plane of the image it {}, where the arm cannot follow: the plane cut nothing of the cavity in {} of {} frames, "
                                "and the guidance found one in {} of these\n",
                                describe(*options.outOfPlane), tracked.uncut, tracked.frames, tracked.mistaken);
        }
        if (options.commandDelay != 0) {
            text += std::format("commands    each reaches the arm {} frame{} after it is given\n", options.commandDelay, options.commandDelay == 1 ? "" : "s");
        }
        text += std::format("guidance    {}\n", options.guide == GuideKind::None       ? "none: the arm is left where it is"
                                       : options.guide == GuideKind::Observed ? "by the frame just acquired, with no delay"
                                       : run.guidance != nullptr && run.guidance->ahead() != 0
                                           ? std::format("by what the model predicts, {} further than the frame being acquired: the arm is commanded to "
                                                         "where the cavity is expected to be, {}",
                                                         run.guidance->ahead() == 1 ? std::string{"1 frame"} : std::format("{} frames", run.guidance->ahead()),
                                                         describe(run.guidance->anticipation()))
                                           : std::string{"by the frame the model predicts, as a system one frame late has it"});
        if (run.guidance->goesOnUnseen()) {
            text += std::format("            while it finds no cavity it goes on by what it learned: it did in {} frame{}\n", tracked.foreseen, tracked.foreseen == 1 ? "" : "s");
        }
        text += std::format("tracking    cavity off centre by {:.2f} mm on average, {:.2f} mm at worst; found in {} of {} frames; tip {:.2f} mm out of the image plane at most\n",
                     tracked.meanAbsoluteOffsetMetres * 1e3, tracked.worstAbsoluteOffsetMetres * 1e3, tracked.guided, tracked.frames,
                     run.scene.held->farthestOutOfPlaneMetres() * 1e3);
    }
    if (run.scene.actions() != nullptr) {
        text += std::format("actions     told to the model before each prediction, {}\n",
                            run.scene.held != nullptr       ? "by the simulated arm, from its joints"
                            : run.scene.scripted != nullptr ? "by the script of the swept probe"
                                                            : "by the recording");
    }
    if (run.chosen.learned != nullptr && run.chosen.learned->usesActions()) {
        // A model made to be told the motion of the probe says when it is not, or when what it is told can move nothing.
        if (run.scene.actions() == nullptr) {
            text += "actions     none: this model is made to be told the motion of the probe, and nothing tells it here\n";
        } else if (!(run.scene.metresPerColumn > 0.0)) {
            text += "            this stream does not say what a column covers: the motion told moves nothing\n";
        }
    }
    if (run.recording) {
        text += std::format("recording   {} frames in {}{}\n", run.recording->frameCount(), run.recordingFile.string(),
                            run.scene.actions() != nullptr ? ", each with the action that led to it" : ", without actions: nothing told how the probe moved");
    }
    if (run.eventsFile) {
        // What the engine gives back when the run is taken down is written after this is printed.
        const EventsWriter& writer = run.eventsFile->writer();
        text += std::format("events      {} written to {} by the end of the session{}\n", writer.written(), options.eventsFile.string(),
                            writer.lost() != 0 ? std::format("; {} lost: the stream no longer kept them when they were to be written", writer.lost()) : std::string{});
    }
    if (run.events && options.events) {
        text += eventsReport(*run.events, run.beforeRun, run.events->totals());
    }
    return text;
}

} // namespace worldbolt::app
