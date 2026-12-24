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
import worldbolt.events.file;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.compute.backend;
import worldbolt.compute.tensor;
import worldbolt.compute.plan;
import worldbolt.compute.safetensors;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.robot;
import worldbolt.app.options;
import worldbolt.app.engine;

export namespace worldbolt::app {

/// The file the events of a run are written to, and the stream they are read from. It is the
/// first thing a run holds and so the last it lets go of: what the engine gives back when the run
/// is taken down, after its session finished, is written when this is destroyed.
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
        // Nobody is left to tell of a failure here: the file then misses its last events, as one that was not closed does.
        static_cast<void>(writer_.drain(*events_));
        static_cast<void>(writer_.close());
    }

    /// Adds to the file what the stream published since the last time, and lets it be read.
    [[nodiscard]] Result<void> drain() {
        if (const auto drained = writer_.drain(*events_); !drained) {
            return drained;
        }
        return writer_.flush();
    }

    [[nodiscard]] const EventsWriter& writer() const noexcept { return writer_; }

private:
    EventsFile(EventsWriter writer, std::shared_ptr<const EventStream> events) : writer_{std::move(writer)}, events_{std::move(events)} {}

    EventsWriter writer_;
    std::shared_ptr<const EventStream> events_;
};

/// Writes the events of a run to their file as the run goes: after each step, what the stream
/// published since the step before. It reads the stream, as a view does: the engine and the
/// session do not know they are written down.
class EventsFileSink final : public Sink {
public:
    explicit EventsFileSink(std::shared_ptr<EventsFile> file) : file_{std::move(file)} {}

    [[nodiscard]] Result<void> consume(const Step& step) override {
        static_cast<void>(step);
        return file_->drain();
    }

    [[nodiscard]] Result<void> finish() override { return file_->drain(); }

private:
    std::shared_ptr<EventsFile> file_;
};


/// A learned model once prepared: what another model of the same weights is made from, without
/// reading the weights or choosing a backend again.
struct LearnedKept {
    std::shared_ptr<const compute::Backend> backend;
    std::shared_ptr<const compute::WeightsFile> weights;
    FrameGeometry geometry{}; ///< What the plan was made for.
    std::string engine;       ///< The lines that say what it is computed with.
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
        auto again = PatchPredictor::create(*kept->weights, kept->backend);
        if (!again) {
            return std::unexpected(again.error());
        }
        PatchPredictor* const learned = again->get();
        learned->seesColumnsOf(metresPerColumn);
        return ChosenModel{std::move(*again), kept->engine, learned, *kept};
    }
    if (options.model == ModelKind::Learned) {
        auto prepared = prepareLearnedModel(options, geometry, events);
        if (!prepared) {
            return std::unexpected(prepared.error());
        }
        std::string engine = std::format("weights sha256 {}\nread        {}\nengine      {}\nplan        {}\nchosen      {}",
                                         prepared->model->weightsDigest(), prepared->weightsRead,
                                         describeEngine(*prepared->backend), compute::summarise(prepared->plan),
                                         prepared->choice);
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
        LearnedKept keep{.backend = prepared->backend, .weights = prepared->weights, .geometry = geometry, .engine = engine};
        return ChosenModel{std::move(prepared->model), std::move(engine), learned, std::move(keep)};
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
    std::unique_ptr<GuidanceSink> guidance;
    std::unique_ptr<RecordingSink> recording;
    std::unique_ptr<EventsFileSink> eventsWritten; ///< What writes the events to a file, when one was asked for.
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
    // The arm is guided by a sink: with no guide, the same sink watches and commands nothing.
    if (run->scene.held != nullptr) {
        run->guidance = std::make_unique<GuidanceSink>(run->scene.held,
                                                       options.guide == GuideKind::Observed ? GuidanceFrame::Observed : GuidanceFrame::Predicted,
                                                       run->scene.metresPerColumn, options.guide == GuideKind::None ? 0.0 : 1.0);
        session.attach(*run->guidance);
    }
    if (!options.record.empty()) {
        // A session that is told what was done records it with each frame.
        auto created = RecordingSink::create(options.record, stream, run->scene.actions() != nullptr);
        if (!created) {
            return std::unexpected(created.error());
        }
        run->recording = std::move(*created);
        session.attach(*run->recording);
    }
    if (!options.eventsFile.empty()) {
        // The last of the sinks: what the others did at a step is published when it reads.
        auto created = EventsFile::create(options.eventsFile, run->events);
        if (!created) {
            return std::unexpected(created.error());
        }
        run->eventsFile = std::move(*created);
        run->eventsWritten = std::make_unique<EventsFileSink>(run->eventsFile);
        session.attach(*run->eventsWritten);
    }
    run->beforeRun = run->events ? run->events->totals() : Totals{};
    return run;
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
    text += std::format("model       {}\n", run.chosen.model->name());
    if (!run.chosen.engine.empty()) {
        text += std::format("{}\n", run.chosen.engine);
    }
    text += std::format("frames      {} observed, {} scored\n", statistics.frames, statistics.scoredFrames);
    if (statistics.scoredFrames > 0) {
        text += std::format("mean MSE    {:.6f}\n", statistics.meanSquaredError);
        text += std::format("worst MSE   {:.6f}\n", statistics.worstSquaredError);
        text += std::format("PSNR        {:.2f} dB\n", statistics.peakSignalToNoiseRatio());
        text += std::format("predict     mean {:.3f} ms, worst {:.3f} ms per step\n", statistics.meanPredictionSeconds * 1e3,
                     statistics.worstPredictionSeconds * 1e3);
    }
    if (run.guidance) {
        const GuidanceStatistics& tracked = run.guidance->statistics();
        text += std::format("robot       {} (simulated: nothing real is moved)\n", run.scene.held->holder().description());
        text += std::format("tissue      drifts {:.1f} mm to each side in {:.1f} s\n", options.drift.first * 1e3, options.drift.second);
        text += std::format("guidance    {}\n", options.guide == GuideKind::None       ? "none: the arm is left where it is"
                                       : options.guide == GuideKind::Observed ? "by the frame just acquired, with no delay"
                                                                                   : "by the frame the model predicts, as a system one frame late has it");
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
        text += std::format("recording   {} frames in {}{}\n", run.recording->frameCount(), options.record.string(),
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
