// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: conducts a session that a window shows (ADR-017): runs it beat by beat, pauses it, runs
//       one step when asked, and starts it again from its first frame with the same model or
//       another. It keeps the frames of the last step on the adapter that draws, the figures of
//       the session and the errors of its last steps, for whoever shows them. Commands and
//       questions come from any thread; the beats come from one.
//
// A session that is started again is a new session on the same stream: its figures start again
// too. A learned model is prepared once: started again, it is made from the same weights on the
// same backend.

export module worldbolt.app.conductor;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.terms;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.robot;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.machine;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.compared;
import worldbolt.app.run;
import worldbolt.app.experiment;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.latentview;
import worldbolt.app.videoahead;
import worldbolt.app.videoview;
import worldbolt.app.modelview;

export namespace worldbolt::app {

/// The name a model kind has on the command line and in a window.
[[nodiscard]] constexpr std::string_view toString(ModelKind kind) noexcept {
    switch (kind) {
    case ModelKind::Persistence: return "persistence";
    case ModelKind::Linear: return "linear";
    case ModelKind::Filter: return "filter";
    case ModelKind::Recent: return "recent";
    case ModelKind::Learned: return "learned";
    case ModelKind::Shift: return "shift";
    }
    return "unknown";
}

/// How late a session is on a source that does not wait, as a window says it.
struct LatenessShown {
    LatenessStatistics session{};
    Ages given{}; ///< Of the observed images when they were given to a window, drawn.
    /// How long ago the image that stays shown was taken, in seconds, while the session does not step.
    std::optional<double> standing{};
};

/// Where a conducted session stands.
struct Conducted {
    ModelKind kind{ModelKind::Persistence};
    std::string model;            ///< The name the model gives itself.
    bool paused{false};
    bool over{false};             ///< Its frames are run, its source ended, or a step failed.
    std::string stopped;          ///< The error of the step that failed. Empty: none did.
    std::uint64_t steps{0};       ///< Since it was last started.
    std::uint64_t starts{1};      ///< How many times it was started, the first included.
    PredictionStatistics statistics{};
    /// The number the last frame observed carries: the frame these figures are of. Nothing before the first.
    std::optional<std::uint64_t> lastFrame;
    /// The mean squared error of each of the last steps that were scored, oldest first.
    std::vector<float> errors;
    /// The second predictor run on the same frames, when there is one, and both errors on them.
    std::optional<Compared> compared;
    /// Whether the prediction now shown is drawn from where the model computed it.
    bool predictionOnAdapter{false};
    /// The simulated arm as it was at the last step, when the session has one.
    std::optional<ArmShown> arm;
    /// How old its images are, when its source does not wait: at the last step, but for what stands, which is read when it is asked.
    std::optional<LatenessShown> late;
    /// The recorder of the session as it was at the last step, when the session is recorded or can be from the window.
    /// What is left of its storage is not asked here: a view asks it.
    std::optional<RecorderShown> recorder;
    /// Whether the model has latents a view can follow: it is a learned one.
    bool hasLatents{false};
};

/// Who computes each brick of a learned model now, its encoder, its predictor and its decoder, whether it was asked for,
/// measured or read in a plan.
struct BricksPlaced {
    std::array<BackendKind, 3> on{};
    std::optional<std::size_t> accelerator{}; ///< The card, when one computes a brick.
};

/// Who computes each brick of a learned model that was chosen. Nothing for another model.
[[nodiscard]] std::optional<BricksPlaced> bricksPlacedOf(const ChosenModel& chosen) {
    if (chosen.learned == nullptr || !chosen.kept) {
        return std::nullopt;
    }
    const BackendKind one = chosen.kept->computedOn;
    return BricksPlaced{.on = chosen.kept->bricks.value_or(std::array{one, one, one}), .accelerator = chosen.kept->accelerator};
}

/// What a conducted session is made of, in words.
struct ConductedWith {
    StreamDescription stream;
    std::string engine; ///< The lines that say what a learned model is computed with. Empty for the others.
    std::string robot;  ///< The simulated arm, when the session has one.
    /// The terms the weights file of a learned model states for its use, when it states any.
    std::optional<Terms> terms{};
    /// The bricks of a learned model, for the frames of the session. Nothing for the others.
    std::optional<BricksShown> bricks;
};

/// An image handed over, and the backend that must be told when it is no longer read.
struct Handed {
    compute::VulkanBackend::ExportedImage image;
    std::shared_ptr<const compute::VulkanBackend> by;
    /// The number of the observed frame it was drawn from, and the session it was drawn of. None: no frame was there yet.
    std::optional<std::uint64_t> sequence{};
    std::weak_ptr<const ShownSession> of{};
};

class Conductor {
public:
    /// How many errors of the last steps are kept.
    static constexpr std::size_t errorsKept = 300;

    /// The session the options ask for, ready for its first beat, with the adapter that draws it:
    /// the card its model is computed on when there is one, the first card otherwise, or the one
    /// the options name. Fails with the reason when no card can draw.
    [[nodiscard]] static Result<std::unique_ptr<Conductor>> create(const Options& options, std::shared_ptr<EventStream> events) {
        // A file of events is the conductor's, not a session's: a session is started again, and its file would be.
        std::shared_ptr<EventsFile> file;
        if (!options.eventsFile.empty()) {
            if (events == nullptr) {
                events = std::make_shared<EventStream>();
            }
            auto created = EventsFile::create(options.eventsFile, events);
            if (!created) {
                return std::unexpected(created.error());
            }
            file = std::move(*created);
        }
        std::unique_ptr<Conductor> conductor{new Conductor{options, std::move(events)}};
        conductor->eventsFile_ = std::move(file);
        if (!options.videoLatents.empty()) {
            const ClipShape shape{.seen = options.videoClip[0], .ahead = options.videoClip[1], .every = options.videoClip[2]};
            conductor->video_ = std::make_unique<VideoTrace>(videoAssembler(options, shape), shape);
        }
        if (auto started = conductor->start(options.model); !started) {
            return std::unexpected(started.error());
        }
        return conductor;
    }

    /// One beat, on the thread that gives them: a step of the session when it runs, or when one
    /// was asked while it is paused. False when nothing was done. A step that fails ends the
    /// session and is told once.
    [[nodiscard]] Result<bool> tick() {
        const Result<bool> done = beat();
        // Between two steps, outside what the session measures; and at each beat, whether a step was made or not:
        // a window draws, and the engine publishes that, while its session is paused or over.
        drainEvents();
        return done;
    }

    /// What the file of events holds, and what it missed.
    struct EventsEnded {
        std::filesystem::path file;
        std::uint64_t written{0};
        std::uint64_t lost{0};
        std::uint64_t sessions{0}; ///< How many times a session was started while the file was written.
    };

    /// Takes everything down, the session, its model and what draws it, which gives back what it
    /// held, then closes the file of events, which holds that too. Nothing else may be asked of
    /// the conductor after it. Fails when the file could not be written whole, at any time.
    [[nodiscard]] Result<EventsEnded> end() {
        const std::lock_guard session{session_};
        EventsEnded ended;
        {
            const std::lock_guard lock{mutex_};
            state_.over = true;
            ended.sessions = state_.starts;
        }
        run_.reset(); // the session goes first: its sinks point to what goes next
        shown_.reset();
        latents_.reset();
        passing_.reset();
        video_.reset();
        kept_.reset();
        card_.reset();
        const std::lock_guard events{eventsMutex_};
        if (eventsFile_ == nullptr) {
            return ended;
        }
        const auto closed = eventsFile_->close();
        ended.file = eventsPath_;
        ended.written = eventsFile_->writer().written();
        ended.lost = eventsFile_->writer().lost();
        if (eventsFailure_) {
            return std::unexpected(*eventsFailure_);
        }
        if (!closed) {
            return std::unexpected(closed.error());
        }
        return ended;
    }

private:
    /// Adds to the file of events what the stream published since the last beat.
    void drainEvents() {
        const std::lock_guard events{eventsMutex_};
        if (eventsFile_ == nullptr || eventsFailure_) {
            return;
        }
        if (const auto written = eventsFile_->drain(); !written) {
            eventsFailure_ = written.error(); // told when the conductor ends
        }
    }

    [[nodiscard]] Result<bool> beat() {
        const std::lock_guard session{session_};
        {
            const std::lock_guard lock{mutex_};
            if (state_.over || (state_.paused && !single_)) {
                return false;
            }
            single_ = false;
            stepping_ = true; // from here until its figures are kept, what is shown is changing
        }
        const auto more = run_->session->step();
        const std::lock_guard lock{mutex_};
        stepping_ = false;
        if (!more) {
            state_.stopped = std::format("{}: {}", toString(more.error().code), more.error().message);
            state_.over = true;
            return std::unexpected(more.error());
        }
        if (!*more) {
            state_.over = true;
            return false;
        }
        ++state_.steps;
        const PredictionStatistics& statistics = run_->metrics.statistics();
        if (statistics.scoredFrames > state_.statistics.scoredFrames) {
            if (state_.errors.size() == errorsKept) {
                state_.errors.erase(state_.errors.begin());
            }
            state_.errors.push_back(static_cast<float>(statistics.lastSquaredError));
        }
        state_.statistics = statistics;
        state_.lastFrame = shown_->lastSequence();
        if (const LatenessStatistics& late = run_->lateness.statistics(); late.received.count != 0) {
            state_.late = LatenessShown{.session = late};
        }
        if (run_->compared) {
            state_.compared = run_->compared->compared();
        }
        state_.arm = armOf(*run_, statistics.frames, past_);
        if (run_->recording != nullptr) {
            state_.recorder = recorderOf(*run_, state_.recorder ? std::move(state_.recorder->past) : std::vector<FrameWritten>{});
        }
        state_.predictionOnAdapter = shown_->predictionWasOnTheAdapter();
        state_.over = options_.frames != 0 && state_.steps >= options_.frames;
        return true;
    }

public:

    /// Says whether someone looks at the latents of the model. They are followed, at the cost of
    /// computing them again at each step, only while someone does.
    void wantLatents(bool wanted) {
        latentsWanted_.store(wanted);
        const std::lock_guard lock{mutex_};
        if (latents_) {
            latents_->want(wanted);
        }
    }

    /// Says whether someone looks at what passes between the bricks of the model: it is computed
    /// again at each step while someone does.
    void wantPassing(bool wanted) {
        passingWanted_.store(wanted);
        const std::lock_guard lock{mutex_};
        if (passing_) {
            passing_->want(wanted);
        }
    }
    /// What passed for the last prediction, or nothing: no bricks, nobody looking, or no prediction yet.
    [[nodiscard]] std::optional<PassingShown> passing() const {
        const std::lock_guard lock{mutex_};
        return passing_ ? passing_->shown() : std::nullopt;
    }

    /// Whether a video model follows the frames of the sessions, and whether someone looks at its tokens: it computes only
    /// while someone does.
    [[nodiscard]] bool hasVideo() const noexcept { return video_ != nullptr; }
    void wantVideo(bool wanted) {
        if (video_) {
            video_->want(wanted);
        }
    }
    void scoreVideo(bool scoring) {
        if (video_) {
            video_->score(scoring);
        }
    }
    void pickBlock(std::optional<std::size_t> block) {
        if (video_) {
            video_->pick(block);
        }
    }
    [[nodiscard]] std::optional<VideoShown> video() const { return video_ ? std::optional{video_->shown()} : std::nullopt; }

    /// Picks a patch of the frames to follow among the latents, or lets go of the one picked. It
    /// is kept when the session is started again.
    void pickPatch(std::optional<std::size_t> patch) {
        const std::lock_guard lock{mutex_};
        picked_ = patch;
        if (latents_) {
            latents_->pick(patch);
        }
    }

    /// The latents of the session as a view shows them, or nothing when its model has none.
    [[nodiscard]] std::optional<LatentsShown> latents() const {
        const std::lock_guard lock{mutex_};
        return latents_ ? std::optional{latents_->shown()} : std::nullopt;
    }

    /// Stops the beats from running steps, or lets them again.
    void pause(bool paused) {
        const std::lock_guard lock{mutex_};
        state_.paused = paused;
        single_ = false;
    }

    /// Asks for one step at the next beat, of a session that is paused.
    void stepOnce() {
        const std::lock_guard lock{mutex_};
        single_ = state_.paused;
    }

    /// Starts the stream again from its first frame, with the same model or with another. The
    /// session that was running goes on when the new one cannot be made, and the reason is given.
    /// A session that is being recorded is not started again: its recording would be replaced.
    [[nodiscard]] Result<void> restart(std::optional<ModelKind> kind = std::nullopt) {
        if (recorded_) {
            return std::unexpected(recordedRefusal());
        }
        ModelKind wanted{};
        {
            const std::lock_guard lock{mutex_};
            wanted = kind.value_or(state_.kind);
        }
        if (!std::ranges::contains(offered(), wanted)) {
            return fail(ErrorCode::InvalidArgument, std::format("the model '{}' cannot be chosen for this session", toString(wanted)));
        }
        return start(wanted);
    }

    /// Runs a second predictor, which learns nothing, on the same frames beside the model of the
    /// session, or none. The session starts again from its first frame: two predictors are
    /// compared on the same frames or not at all.
    [[nodiscard]] Result<void> compareWith(std::optional<ModelKind> other) {
        if (recorded_) {
            return std::unexpected(recordedRefusal());
        }
        const std::vector<ModelKind> kinds = comparable();
        if (other && !std::ranges::contains(kinds, *other)) {
            return fail(ErrorCode::InvalidArgument, std::format("this session cannot be compared with '{}'", toString(*other)));
        }
        const std::lock_guard session{session_};
        Options options = options_;
        options.compare = other;
        return startAs(std::move(options), true);
    }

    /// The predictors that learn nothing the session can be compared with: those it offers, but
    /// the one that runs.
    [[nodiscard]] std::vector<ModelKind> comparable() const {
        std::vector<ModelKind> kinds = offered();
        const std::lock_guard lock{mutex_};
        std::erase_if(kinds, [&](ModelKind kind) { return kind == ModelKind::Learned || kind == state_.kind; });
        return kinds;
    }

    /// The predictor the session is compared with, or nothing.
    [[nodiscard]] std::optional<ModelKind> comparedWith() const {
        const std::lock_guard session{session_};
        return options_.compare;
    }

    /// What the session is made of, as the command line would say it: its options as they stand,
    /// with the model it was last given.
    [[nodiscard]] Options assembled() const {
        const std::lock_guard session{session_};
        return options_;
    }

    /// Who computes each brick of the learned model of the session. Nothing when its model is not one.
    [[nodiscard]] std::optional<BricksPlaced> bricksPlaced() const {
        const std::lock_guard session{session_};
        const std::lock_guard lock{mutex_};
        return run_ != nullptr ? bricksPlacedOf(run_->chosen) : std::nullopt;
    }

    /// Makes of the session the experiment of `options`, and starts it from its first frame: another
    /// scene, another motion of its probe, another backend. What says how a session is run, its
    /// window, its files, is kept as it was. The options have to be a command line the workshop
    /// takes: what it refuses is refused here with the same reason, and the session that runs
    /// goes on. A session that is being recorded is not changed.
    [[nodiscard]] Result<void> assemble(Options options) { return assembleFor(std::move(options), framesAsked_); }

    /// Makes of the session the experiment of a file that was opened, `options`, and runs it for
    /// as many frames as it was saved with: it then stops, and its figures are those of the
    /// experiment. Another choice made after gives the session back the frames it was asked for.
    [[nodiscard]] Result<void> open(Options options) {
        const std::uint64_t frames = options.frames;
        return assembleFor(std::move(options), frames);
    }

    /// What was changed in the session from its window, that can be undone, and what was undone that can be done again.
    struct Changes {
        std::size_t toUndo{0};
        std::size_t toRedo{0};
        std::string undoes{}; ///< What undoing the last one changes, as options of the command line. Empty without any.
        std::string redoes{};
    };
    [[nodiscard]] Changes changes() const {
        const std::lock_guard session{session_};
        return {.toUndo = changed_.size(),
                .toRedo = undone_.size(),
                .undoes = changed_.empty() ? std::string{} : changedBetween(options_, changed_.back()),
                .redoes = undone_.empty() ? std::string{} : changedBetween(options_, undone_.back())};
    }

    /// Makes the session again what it was made of before its last change, from its first frame. The
    /// session that runs goes on when that one cannot be made any more, and the reason is given: a
    /// file it read is gone, for one. A session that is being recorded is not changed.
    [[nodiscard]] Result<void> undo() { return step(changed_, undone_, "nothing was changed in this session that can be undone"); }
    /// Makes the change again that was undone last. Another change made since forgets those.
    [[nodiscard]] Result<void> redo() { return step(undone_, changed_, "nothing was undone in this session that can be done again"); }

    /// Starts the stream again from its first frame with the learned model of other weights: those
    /// a training just wrote, for one. The weights become those of the session: the learned model
    /// is then among the models a restart can choose. The session that was running goes on when
    /// the new one cannot be made, with the weights it had, and the reason is given.
    [[nodiscard]] Result<void> restartWith(const std::filesystem::path& weights) {
        if (recorded_) {
            return std::unexpected(recordedRefusal());
        }
        if (weights.empty()) {
            return fail(ErrorCode::InvalidArgument, "a learned model needs the file of its weights");
        }
        return start(ModelKind::Learned, &weights);
    }

    /// Whether the window can ask for a recording, and end it: it was given a file to write to, and
    /// the whole session is not recorded already.
    [[nodiscard]] bool canRecord() const noexcept { return recordAsGiven_; }

    /// Records the session from its next step on, to the file the window was given or to the first
    /// of its numbered names that is free. The session is not started again: the recording holds the
    /// frames from there, with the numbers they carry. Until it is ended, the session cannot be
    /// started again nor changed. Refused when the session is over.
    [[nodiscard]] Result<std::filesystem::path> startRecording() {
        const std::lock_guard session{session_};
        if (options_.recordAs.empty()) {
            return fail(ErrorCode::InvalidArgument, "this window was given no file to record to");
        }
        const std::lock_guard lock{mutex_};
        if (state_.over) {
            return fail(ErrorCode::NotReady, "the session is over: there is no frame left to record");
        }
        auto file = worldbolt::app::startRecording(*run_, options_.recordAs);
        if (file) {
            recorded_ = true;
            state_.recorder = recorderOf(*run_, {});
        }
        return file;
    }

    /// Ends the recording the window asked for: its file is closed, and the session goes on.
    [[nodiscard]] Result<void> endRecording() {
        const std::lock_guard session{session_};
        if (options_.recordAs.empty()) {
            return fail(ErrorCode::InvalidArgument, "this recording was not started from the window: it is that of the whole session, and ends with it");
        }
        const std::lock_guard lock{mutex_};
        const auto ended = worldbolt::app::endRecording(*run_);
        if (!ended && run_->recording != nullptr) {
            return std::unexpected(ended.error());
        }
        recorded_ = false;
        if (!ended) {
            state_.recorder = waitingRecorder();
            return std::unexpected(ended.error());
        }
        state_.recorder->is = RecorderIs::Ended;
        recordingsEnded_.push_back({.file = run_->recordingFile, .frames = (*ended)->frameCount(), .bytes = (*ended)->byteCount()});
        return {};
    }

    /// A recording the window asked for and ended.
    struct RecordingEnded {
        std::filesystem::path file;
        std::uint64_t frames{0};
        std::uint64_t bytes{0};
    };
    [[nodiscard]] std::vector<RecordingEnded> recordingsEnded() const {
        const std::lock_guard lock{mutex_};
        return recordingsEnded_;
    }

    /// The experiment of the session as it stands: what it is made of, with the backend that
    /// computes it, the frames it has run so far as its frames, and what it measured over them.
    /// Run again without a window, it is the same session up to this frame. Fails before the first
    /// step, when a file the session reads changed since it started, and when one of its numbers
    /// is one the command line would not give back. Asked for only by a conductor that was told
    /// an experiment would be saved: it then hashed what the session reads when it started.
    /// `start`, when given, is told which start of the session the experiment is of.
    [[nodiscard]] Result<Experiment> experimentNow(std::uint64_t* start = nullptr) {
        const std::lock_guard session{session_};
        if (start != nullptr) {
            *start = state_.starts;
        }
        if (run_ == nullptr || state_.steps == 0) {
            return fail(ErrorCode::NotReady, "the session has run no frame yet: there is nothing to save of it");
        }
        if (!readAtStart_) {
            return fail(ErrorCode::InvalidArgument, "this session was not told that its experiment would be saved: what it reads was not hashed when it started");
        }
        if (!*readAtStart_) {
            return std::unexpected(readAtStart_->error());
        }
        Options options = asComputed(options_, *run_);
        options.frames = state_.steps;
        if (const auto writable = givenBack(options); !writable) {
            return std::unexpected(writable.error());
        }
        return experimentAfter(options, **readAtStart_, measuredOf(run_->metrics.statistics(), run_->chosen.engine),
                               run_->chosen.learned != nullptr ? std::string_view{run_->chosen.learned->weightsDigest()} : std::string_view{});
    }

    /// The models a restart can choose: the reference predictors, the learned one when weights
    /// were given, and shifted persistence when the source says how far a pixel is.
    [[nodiscard]] std::vector<ModelKind> offered() const {
        std::vector<ModelKind> kinds{ModelKind::Persistence, ModelKind::Linear, ModelKind::Filter, ModelKind::Recent};
        const std::lock_guard lock{mutex_};
        if (!options_.weights.empty()) {
            kinds.push_back(ModelKind::Learned);
        }
        if (shiftOffered_) {
            kinds.push_back(ModelKind::Shift);
        }
        return kinds;
    }

    [[nodiscard]] Conducted state() const {
        const std::lock_guard lock{mutex_};
        Conducted state = state_;
        if (state.late) {
            state.late->given = shown_->ages();
            if (const auto& taken = state.late->session.lastTaken; taken && !stepping_ && (state.over || (state.paused && !single_))) {
                state.late->standing = std::chrono::duration<double>{std::chrono::steady_clock::now() - *taken}.count();
            }
        }
        return state;
    }

    [[nodiscard]] ConductedWith with() const {
        const std::lock_guard lock{mutex_};
        return with_;
    }

    /// What the engine published since the session was last started.
    [[nodiscard]] Totals publishedSinceStart() const {
        const std::lock_guard lock{mutex_};
        return events_ ? since(events_->totals(), beforeStart_) : Totals{};
    }
    [[nodiscard]] const std::shared_ptr<EventStream>& events() const noexcept { return events_; }

    // ----- What is shown. From any thread.

    /// The adapter that draws now.
    [[nodiscard]] std::shared_ptr<const compute::VulkanBackend> card() const {
        const std::lock_guard lock{mutex_};
        return card_;
    }

    [[nodiscard]] Result<Handed> handOver(View view, std::uint32_t width, std::uint32_t height, compute::VulkanBackend::ImageFormat format,
                                          std::span<const compute::VulkanBackend::Shape> over = {}, std::span<const compute::VulkanBackend::Tile> beside = {}) const {
        const auto [shown, card] = showing();
        auto image = shown->handOver(view, width, height, format, over, beside);
        if (!image) {
            return std::unexpected(image.error());
        }
        return Handed{.image = image->image, .by = card, .sequence = image->sequence, .of = shown};
    }

    [[nodiscard]] Result<std::vector<std::uint8_t>> pixels(View view, std::uint32_t width, std::uint32_t height,
                                                           std::span<const compute::VulkanBackend::Shape> over = {}, std::span<const compute::VulkanBackend::Tile> beside = {}) const {
        auto drawn = showing().first->pixels(view, width, height, over, beside);
        if (drawn) {
            broughtBack_ += drawn->size();
        }
        return drawn;
    }

    /// The words under the images of a view. The observed image names its frame while the session
    /// does not step, and only then: over, or paused with no step asked for, and no step being
    /// made. Its image then stays the one named. A step asked of a paused session takes the number
    /// away until it has run, and so does a step that was being made when the session was paused.
    ///
    /// While it steps they name a frame no image on the screen is before, "frame N or later", when
    /// `oldest` is given: the oldest image the window has not given back. What is on the screen is one
    /// of those it holds, and images only replace earlier ones; so the words stay true until the
    /// session is started again. An image of another start says nothing of this one.
    ///
    /// What this cannot do: the page places these words when it reads them, and shows the ones it
    /// last read until then. It reads them again as soon as a control was used (`act` in
    /// app/ui/window.js), so that a number stays under an image that moved on for the time of that
    /// one reading, and no longer. Holding the session until the page has answered would make the
    /// engine wait for a view, which it never does (ADR-017, point 7). The SRS states this limit.
    [[nodiscard]] std::vector<Caption> captions(View view, std::uint32_t width, std::uint32_t height, const Handed* oldest = nullptr) const {
        bool still = false;
        {
            const std::lock_guard lock{mutex_};
            still = !stepping_ && (state_.over || (state_.paused && !single_));
        }
        const auto shown = showing().first;
        return shown->captions(view, width, height, still, oldest != nullptr && oldest->of.lock() == shown ? oldest->sequence : std::nullopt);
    }

    /// A small image of one grey (what the kernel draws for one half), for a window to prove
    /// that it reads what the adapter drew.
    [[nodiscard]] Result<Handed> probe(compute::VulkanBackend::ImageFormat format) const {
        const auto drawing = card();
        const auto half = compute::Tensor::fromFloats({1, 1}, std::array{0.5F});
        if (!half) {
            return std::unexpected(half.error());
        }
        const auto flat = drawing->place(*half);
        if (!flat) {
            return std::unexpected(flat.error());
        }
        auto image = drawing->exportImage(*flat, 64, 64, format);
        if (!image) {
            return std::unexpected(image.error());
        }
        return Handed{.image = *image, .by = drawing, .sequence = {}, .of = {}};
    }

    /// Bytes brought back from the adapter to draw, by `pixels`, since the conductor was made.
    [[nodiscard]] std::uint64_t bytesBroughtBackToDraw() const noexcept { return broughtBack_.load(); }

    /// Ends the session, and gives the lines of its summary, with what the engine published of it.
    [[nodiscard]] Result<std::string> finish() {
        const std::lock_guard session{session_};
        if (auto finished = run_->session->finish(); !finished) {
            return std::unexpected(finished.error());
        }
        return summary(*run_, options_);
    }

private:
    /// What a session is made of, as options of the command line: two that give the same are the same session started again.
    [[nodiscard]] static std::vector<std::pair<std::string, std::string>> madeOf(const Options& options) {
        auto made = experimentArguments(options);
        if (options.model == ModelKind::Learned && options.planned()) {
            // An experiment holds its plan beside its options: here it is one of them, whole when it is held, for two plans to be told apart.
            made.emplace_back("--model-plan", options.modelPlanText.empty() ? options.modelPlan.string() : options.modelPlanText);
        }
        if (options.compare) {
            made.emplace_back("--compare", std::string{toString(*options.compare)});
        }
        return made;
    }

    /// What goes and what comes from one to the other, a file by its name alone.
    [[nodiscard]] static std::string changedBetween(const Options& before, const Options& after) {
        const auto was = madeOf(before);
        const auto becomes = madeOf(after);
        const auto said = [](const auto& all, const auto& other) {
            std::string text;
            for (const auto& argument : all) {
                if (std::ranges::contains(other, argument)) {
                    continue;
                }
                const auto& [option, value] = argument;
                text += std::format("{}{}{}{}", text.empty() ? "" : " ", option, value.empty() ? "" : " ", value.contains('\n') ? std::string{"of another experiment"} : value.contains('/') ? std::filesystem::path{value}.filename().string() : value);
            }
            return text.empty() ? std::string{"nothing"} : text;
        };
        return std::format("{} becomes {}", said(was, becomes), said(becomes, was));
    }

    /// Takes the last of `from` as what the session is made of, and leaves what it was in `to`.
    [[nodiscard]] Result<void> step(std::deque<Options>& from, std::deque<Options>& to, std::string_view none) {
        if (recorded_) {
            return std::unexpected(recordedRefusal("changed"));
        }
        const std::lock_guard session{session_};
        if (from.empty()) {
            return fail(ErrorCode::NotReady, std::string{none});
        }
        const Options left = options_;
        if (auto started = startAs(from.back(), false, false); !started) {
            return started;
        }
        from.pop_back();
        to.push_back(left);
        return {};
    }

    /// `assemble` and `open`, for `frames` frames; 0: no limit.
    [[nodiscard]] Result<void> assembleFor(Options options, std::uint64_t frames) {
        if (recorded_) {
            return std::unexpected(recordedRefusal("changed"));
        }
        if (const auto holds = givenBack(options); !holds) {
            return fail(holds.error().code, std::format("this experiment cannot be assembled: {}", holds.error().message));
        }
        const std::lock_guard session{session_};
        // The files the window writes were kept out of what it was opened on: they are kept out of what it now reads too.
        for (const auto& [written, what] : {std::pair{&eventsPath_, "the events of the engine"}, std::pair{&options_.recordAs, "its recordings"}, std::pair{&saveExperimentTo_, "its experiments"}}) {
            if (isWithin(*written, options.input)) {
                return fail(ErrorCode::InvalidArgument, std::format("the window writes {} in '{}': the session cannot read the images of that folder", what, options.input.string()));
            }
        }
        // How the session is run is not what it is made of: it stays the conductor's.
        options.view = options_.view;
        options.compare = options_.compare;
        options.record = options_.record;
        options.recordAs = options_.recordAs;
        options.eventsFile = options_.eventsFile;
        options.saveExperiment = options_.saveExperiment;
        options.experiment = options_.experiment;
        options.frames = frames;
        options.recordings = options_.recordings;
        options.experiments = options_.experiments;
        options.openedOn = options_.openedOn;
        if (options.weights.empty()) {
            options.weights = options_.weights; // an experiment without a learned model names none: those the window had are still offered
        }
        return startAs(options, false);
    }

    Conductor(const Options& options, std::shared_ptr<EventStream> events)
        : options_{options}, events_{std::move(events)}, eventsPath_{options.eventsFile}, saveExperimentTo_{options.saveExperiment},
          recorded_{!options.record.empty()}, recordAsGiven_{!options.recordAs.empty()}, framesAsked_{options.frames} {
        options_.eventsFile.clear(); // no session makes a file of its own
        if (options.source != SourceKind::Synthetic && options.source != SourceKind::Simulated) {
            options_.openedOn = {.file = options.input, .source = options.source, .modality = options.modality, .origin = options.origin, .window = options.window};
        }
    }

    /// Makes a session with a model of `kind` and puts it in the place of the one that runs. With
    /// `weights`, the learned model is that of this file, read anew, and not the one kept.
    [[nodiscard]] Result<void> start(ModelKind kind, const std::filesystem::path* weights = nullptr) {
        const std::lock_guard session{session_};
        Options options = options_;
        options.model = kind;
        if (weights != nullptr) {
            if (*weights != options.weights) {
                options.withoutPlan(); // a plan is made for its weights
            }
            options.weights = *weights;
        }
        return startAs(options, weights == nullptr);
    }

    /// Makes the session of `options` and puts it in the place of the one that runs, which goes on
    /// when the new one cannot be made. With `sameEngine`, a learned model is made of what was
    /// kept for the session: the same weights on the same backend. Without, it is prepared anew,
    /// and what was kept is forgotten: another source, another backend or other weights may not
    /// fit it. With `isChange`, what the session was made of is kept when it is not what it becomes,
    /// for it to be undone. Under the lock of the session.
    [[nodiscard]] Result<void> startAs(Options options, bool sameEngine, bool isChange = true) {
        if (run_ != nullptr && run_->recording != nullptr) {
            return std::unexpected(recordedRefusal()); // a recording was started since it was asked whether there was one
        }
        const ModelKind kind = options.model;
        if (options.compare == kind) {
            options.compare.reset(); // the model became the predictor it was compared with
        }
        if (options.compare == ModelKind::Shift && options.source != SourceKind::Simulated && options.source != SourceKind::Replay) {
            options.compare.reset(); // no source but these tells how its probe moved
        }
        auto prepared = prepareRun(options, events_, sameEngine && kept_ ? &*kept_ : nullptr);
        if (!prepared) {
            return std::unexpected(prepared.error());
        }
        std::unique_ptr<Run> run = std::move(*prepared);
        auto drawing = cardFor(*run);
        if (!drawing) {
            return std::unexpected(drawing.error());
        }
        if (!sameEngine) {
            kept_.reset();
        }
        if (run->chosen.kept) {
            kept_ = run->chosen.kept;
        }
        auto shown = std::make_shared<ShownSession>(*drawing, run->chosen.learned, std::string{run->chosen.model->name()});
        run->session->attach(*shown);
        // A learned model has latents: they are followed while someone looks, and not otherwise.
        std::shared_ptr<LatentTrace> latents;
        if (run->chosen.learned != nullptr) {
            latents = std::make_shared<LatentTrace>(*run->chosen.learned);
            latents->want(latentsWanted_.load());
            latents->pick(picked_);
            run->session->attach(*latents);
        }
        // So is what passes between its bricks.
        std::shared_ptr<PassingTrace> passing;
        if (run->chosen.learned != nullptr) {
            passing = std::make_shared<PassingTrace>(*run->chosen.learned);
            passing->want(passingWanted_.load());
            run->session->attach(*passing);
        }
        if (video_) {
            run->session->attach(*video_);
        }
        // What was done to prepare the session is not the session's.
        run->beforeRun = events_ ? events_->totals() : Totals{};
        // A session whose experiment may be saved says what it reads now, before it runs.
        std::optional<Result<Experiment>> read;
        if (!saveExperimentTo_.empty()) {
            read = experimentOf(options);
        }

        if (video_) {
            video_->startAgain(); // under the lock of the session: no frame of the one that is left comes after
        }

        const std::lock_guard lock{mutex_};
        const bool first = run_ == nullptr;
        with_ = {.stream = run->scene.source->description(),
                 .engine = run->chosen.engine,
                 .robot = run->guidance ? std::string{run->scene.held->holder().description()} : std::string{},
                 .terms = run->chosen.learned != nullptr ? run->chosen.learned->terms() : std::nullopt,
                 .bricks = std::nullopt};
        if (const PatchPredictor* const learned = run->chosen.learned; learned != nullptr) {
            with_.bricks = bricksShownOf(*learned, with_.stream.geometry);
        }
        shiftOffered_ = run->scene.metresPerColumn > 0.0;
        beforeStart_ = run->beforeRun;
        const bool paused = state_.paused;
        std::optional<RecorderShown> recorderBefore = std::move(state_.recorder);
        const std::uint64_t starts = first ? 1 : state_.starts + 1;
        state_ = Conducted{};
        state_.kind = kind;
        state_.model = std::string{run->chosen.model->name()};
        state_.paused = paused;
        state_.starts = starts;
        past_.clear();
        state_.arm = armOf(*run, 0, past_);
        if (run->recording != nullptr) {
            state_.recorder = recorderOf(*run, {});
        } else if (!options.recordAs.empty()) {
            // What was last recorded stays told, whatever session runs since.
            state_.recorder = recorderBefore ? std::move(*recorderBefore) : waitingRecorder(options.recordAs);
        }
        if (run->compared) {
            state_.compared = run->compared->compared();
        }
        state_.hasLatents = latents != nullptr;
        single_ = false;
        if (!first && isChange && madeOf(options_) != madeOf(options)) {
            changed_.push_back(options_);
            if (changed_.size() > changesKept) {
                changed_.pop_front();
            }
            undone_.clear();
        }
        options_ = options;
        readAtStart_ = std::move(read);
        // The session that ran goes first: its sinks point to what is replaced next.
        run_ = std::move(run);
        shown_ = std::move(shown);
        latents_ = std::move(latents);
        passing_ = std::move(passing);
        card_ = std::move(*drawing);
        return {};
    }

    /// The arm of a run as its simulation has it after `frames` frames, or nothing without one. On
    /// the thread of the beats, or before the first: the simulation is advanced by the steps and by
    /// nothing else. The tissue is where its drift puts it at the time of the last frame. After a
    /// frame, the moment is added to `past`, which keeps the last of them.
    [[nodiscard]] static std::optional<ArmShown> armOf(const Run& run, std::uint64_t frames, std::deque<ArmMoment>& past) {
        if (run.scene.held == nullptr) {
            return std::nullopt;
        }
        const HeldProbe& held = *run.scene.held;
        const ProbeHolder& holder = held.holder();
        const auto failure = held.failure();
        // What the plane of the image cuts of the cavity at the last frame: the scene and the drift say it, not the image.
        const double now = frames > 0 ? static_cast<double>(frames - 1) / held.framesPerSecond() : 0.0;
        const double away = held.tissueOutOfPlaneAt(now);
        const std::optional<double> section = run.scene.simulated ? std::optional{sectionOf(cavityRadiusAt(*run.scene.simulated, now), away)} : std::nullopt;
        ArmShown arm{.simulator = holder.description(),
                     .joints = holder.joints(),
                     .tipMetres = holder.lateralMetres(),
                     .commandedMetres = holder.commandedMetres(),
                     .outOfPlaneMetres = holder.outOfPlaneMetres(),
                     .tissueMetres = held.tissueAt(frames > 0 ? static_cast<double>(frames - 1) / held.framesPerSecond() : 0.0),
                     .reachMetres = ProbeHolder::reachMetres,
                     .imageMetres = run.scene.metresPerColumn * static_cast<double>(run.scene.source->description().geometry.width),
                     .imageDepthMetres = run.scene.simulated ? run.scene.simulated->depthMetres : 0.0,
                     .cavityDepthMetres = run.scene.simulated ? run.scene.simulated->cavityDepthMetres : 0.0,
                     .cavityRadiusMetres = section.value_or(0.0),
                     .cavityAwayMetres = away,
                     .cut = !section || *section > 0.0,
                     .commandDelay = run.guidance != nullptr ? run.guidance->commandDelay() : 0U,
                     .unlooked = run.guidance != nullptr && run.guidance->last() && !run.guidance->last()->looked,
                     .goneOn = run.guidance != nullptr && run.guidance->last() && run.guidance->last()->goneOn,
                     .seenMetres = std::nullopt,
                     .looksAtPrediction = run.guidance == nullptr || run.guidance->look() == GuidanceFrame::Predicted,
                     .guided = run.guidance != nullptr && run.guidance->commands(),
                     .tracking = run.guidance ? run.guidance->statistics() : GuidanceStatistics{},
                     .past = {},
                     .secondsBetween = 1.0 / held.framesPerSecond(),
                     .failure = failure ? std::format("{}: {}", toString(failure->code), failure->message) : std::string{}};
        if (frames > 0) {
            // Where the guidance saw the cavity along the line: where the probe was, plus how far from the centre of
            // its image the cavity was estimated to be.
            if (run.guidance != nullptr && run.guidance->last() && run.guidance->last()->frame == frames - 1 && run.guidance->last()->estimateMetres) {
                arm.seenMetres = run.guidance->last()->tipMetres + *run.guidance->last()->estimateMetres;
            }
            past.push_back({.tissueMetres = arm.tissueMetres, .tipMetres = arm.tipMetres, .seenMetres = arm.seenMetres, .cut = arm.cut});
            while (past.size() > ArmShown::momentsKept) {
                past.pop_front();
            }
        }
        arm.past.assign(past.begin(), past.end());
        return arm;
    }

    /// Why a session that is recorded is not `started again`, or not `changed`, with what lets it be when something does.
    [[nodiscard]] Error recordedRefusal(std::string_view what = "started again") const {
        return {ErrorCode::Unsupported, recordAsGiven_ ? std::format("a session that is being recorded is not {}: end the recording first", what)
                                                       : std::format("a session that is being recorded is not {}: its recording would be replaced", what)};
    }

    /// A recorder that was never asked to write.
    [[nodiscard]] static RecorderShown waitingRecorder(const std::filesystem::path& file) { return {.is = RecorderIs::Waiting, .file = file}; }
    [[nodiscard]] RecorderShown waitingRecorder() const { return waitingRecorder(options_.recordAs); }

    /// The recorder of a run that has one, as it stands. `past` are the frames kept before, to which
    /// the last one written is added once.
    [[nodiscard]] static RecorderShown recorderOf(const Run& run, std::vector<FrameWritten> past) {
        const RecordingSink& sink = *run.recording;
        const StreamDescription& stream = run.scene.source->description();
        RecorderShown recorder{.is = RecorderIs::Writing,
                               .file = run.recordingFile,
                               .origin = stream.origin,
                               .withActions = sink.carriesActions(),
                               .framesPerSecond = stream.framesPerSecond,
                               .frames = sink.frameCount(),
                               .bytes = sink.byteCount(),
                               .bytesOfAFrame = sink.bytesOfTheLastFrame(),
                               .past = std::move(past),
                               .room = std::nullopt};
        if (const auto& last = sink.last(); last) {
            if (recorder.past.size() == RecorderShown::framesKept) {
                recorder.past.erase(recorder.past.begin());
            }
            recorder.past.push_back({.sequence = last->sequence, .movedMetres = last->action ? std::optional{last->action->probeLateralMetres} : std::nullopt});
        }
        return recorder;
    }

    /// The adapter that draws a run: the one its model is computed on, so that its prediction is
    /// drawn from where it is, when that is the adapter already drawing or when none draws yet;
    /// otherwise the adapter already drawing, or the first card.
    [[nodiscard]] Result<std::shared_ptr<const compute::VulkanBackend>> cardFor(const Run& run) const {
        std::shared_ptr<const compute::VulkanBackend> current;
        {
            const std::lock_guard lock{mutex_};
            current = card_;
        }
        if (run.chosen.learned != nullptr) {
            const auto models = std::dynamic_pointer_cast<const compute::VulkanBackend>(run.chosen.learned->sharedBackend());
            if (models && (!current || current->device() == models->device())) {
                return models;
            }
        }
        if (current) {
            return current;
        }
        const auto machine = compute::surveyMachine();
        if (!machine) {
            return std::unexpected(machine.error());
        }
        const auto made = makeVulkanBackend(*machine, options_.adapter, events_);
        if (!made) {
            return fail(made.error().code, std::format("the window draws on a card, and none can be used: {}", made.error().message));
        }
        auto card = std::dynamic_pointer_cast<const compute::VulkanBackend>(*made);
        if (!card) {
            return fail(ErrorCode::Unsupported, "the backend of the card is not the Vulkan backend");
        }
        return card;
    }

    [[nodiscard]] std::pair<std::shared_ptr<const ShownSession>, std::shared_ptr<const compute::VulkanBackend>> showing() const {
        const std::lock_guard lock{mutex_};
        return {shown_, card_};
    }

    Options options_;
    std::shared_ptr<EventStream> events_;
    std::filesystem::path eventsPath_;
    std::filesystem::path saveExperimentTo_; ///< Where the experiment of the session may be saved. Empty: nowhere.
    /// Whether the session is recorded now. Changed under the lock of the session, when the window starts a recording or
    /// ends it, and read without one while the options of the session are replaced under it.
    std::atomic<bool> recorded_{false};
    bool recordAsGiven_{false}; ///< Whether the window can record: said once, when the conductor is made.
    std::vector<RecordingEnded> recordingsEnded_; ///< Those the window started and ended. Under the mutex.
    static constexpr std::size_t changesKept = 64;
    std::deque<Options> changed_; ///< What the session was made of before each change, the last at the end. Under the lock of the session.
    std::deque<Options> undone_;  ///< What it was made of before each step back, the last at the end. The same.
    std::uint64_t framesAsked_{0}; ///< The frames the window was asked for: an experiment that is opened runs for its own.
    /// What the session reads, hashed when it was last started. Nothing unless an experiment may be saved.
    std::optional<Result<Experiment>> readAtStart_;
    /// The file of the events, when one was asked for. Declared before everything that computes:
    /// destroyed after it, so that what it gives back is written.
    std::shared_ptr<EventsFile> eventsFile_;
    std::mutex eventsMutex_;
    std::optional<Error> eventsFailure_;
    mutable std::mutex session_;       ///< Held for a step, and while a session takes the place of another.
    mutable std::mutex mutex_; ///< What the other threads read. Taken after `session_`, never before.
    std::optional<LearnedKept> kept_;
    std::shared_ptr<const compute::VulkanBackend> card_;
    std::shared_ptr<ShownSession> shown_; ///< Declared before the run, whose session points to it: destroyed after.
    std::shared_ptr<PassingTrace> passing_; ///< The same. Null when the model has no bricks.
    std::shared_ptr<LatentTrace> latents_; ///< The same. Null when the model has no latents.
    std::unique_ptr<VideoTrace> video_; ///< Every session is followed by the same, made with the conductor. Null without one.
    std::atomic<bool> passingWanted_{false}; ///< The same of what passes between the bricks.
    std::atomic<bool> latentsWanted_{false}; ///< Whether someone looks at the latents: kept from one session to the next.
    std::optional<std::size_t> picked_;      ///< The patch picked to be followed, kept the same way. Under the mutex.
    std::unique_ptr<Run> run_;
    Conducted state_;
    ConductedWith with_;
    Totals beforeStart_;
    bool shiftOffered_{false};
    bool single_{false}; ///< One step was asked of a paused session.
    bool stepping_{false}; ///< A step is being made: what is shown is changing. Under the mutex.
    std::deque<ArmMoment> past_; ///< The last moments of the arm of the run, the oldest first.
    mutable std::atomic<std::uint64_t> broughtBack_{0};
};

} // namespace worldbolt::app
