// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: a training that is watched (ADR-017, ADR-018; roadmap, T7 and A8). The training is the one
//       `worldbolt-train` runs, by the same code, on a thread of its own: this module starts it,
//       stops it, keeps what it tells as it goes, and draws that for a window: the loss of its
//       batches, each candidate measured on the recording kept apart beside the two
//       persistences, and a sample of what goes in.
//
// Watching changes nothing of a training: the same recordings, options and seed give the same
// file, watched or not. What is drawn of a sample is the mean of each of its patches, which is
// said: a view made of shapes shows no pixel.

export module worldbolt.app.trainingwatch;

import std;
import worldbolt.core;
import worldbolt.training;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.train;

export namespace worldbolt::app {

/// A candidate of a training, as it was measured on the recording kept apart.
struct CandidateWatched {
    std::uint64_t step{0};
    double error{0.0};       ///< Its mean squared error.
    double persistence{0.0}; ///< That of the last frame, on the same frames.
    double shifted{0.0};     ///< And of the last frame displaced as the probe moved.
    std::optional<double> offsetMetres; ///< In the loop of the simulated arm, when the training judges there.
    std::optional<double> persistenceOffsetMetres; ///< What the last frame leaves on the same runs of the arm.
    std::optional<OnUnseen> onUnseen; ///< On the recordings the weights are chosen on, when there are some.
    bool best{false};
    std::filesystem::path file; ///< The weights file it was kept in, when the training keeps its candidates. Empty: it was not.
};

/// Where a watched training stands.
struct TrainingWatched {
    enum class State : std::uint8_t {
        Waiting,  ///< Not started.
        Reading,  ///< Its recordings are being read.
        Training, ///< Its steps run.
        Written,  ///< It ended and wrote its file.
        Stopped,  ///< It was stopped: nothing was written.
        Failed,   ///< It could not run, or could not write.
    };
    State state{State::Waiting};
    std::string said; ///< Why it failed.
    /// It was asked to stop and has not yet: it stops after the step, the reading or the measure
    /// it is in.
    bool stopAsked{false};
    std::uint64_t step{0};
    std::uint64_t steps{0};
    std::size_t latentSteps{1};
    bool inTheLoop{false}; ///< Its candidates are judged as guides of the simulated arm, and its weights chosen on both.
    std::size_t unseen{0}; ///< The recordings the weights are chosen on, none of which it learns from. 0: it has none.
    std::size_t recordings{0};
    std::size_t frames{0};
    std::size_t validationFrames{0};
    unsigned threads{0};
    training::Losses last; ///< Of the last step.
    /// The mean loss of each run of `lossesOver` steps that is complete, oldest first.
    std::vector<float> losses;
    std::uint64_t lossesOver{1};
    std::vector<CandidateWatched> candidates;
    double seconds{0.0}; ///< Since its first step.
    /// The first sample of the last batch: the mean of each patch of its three frames, `across`
    /// to a row. Empty before the first step.
    std::size_t across{0};
    std::array<std::vector<float>, 3> sample;
    std::filesystem::path output;
    /// The file was written: by this training, or by the one before it when this one failed
    /// before its first step, as a training started again does when its file exists.
    bool outputWritten{false};
};

[[nodiscard]] constexpr std::string_view toString(TrainingWatched::State state) noexcept {
    switch (state) {
    case TrainingWatched::State::Waiting: return "not started";
    case TrainingWatched::State::Reading: return "reading its recordings";
    case TrainingWatched::State::Training: return "training";
    case TrainingWatched::State::Written: return "ended, its weights written";
    case TrainingWatched::State::Stopped: return "stopped, nothing written";
    case TrainingWatched::State::Failed: return "failed";
    }
    return "unknown";
}

/// The mean of each patch of a frame, in the order of its rows.
[[nodiscard]] std::vector<float> meanOfPatches(const Frame& frame, std::size_t patch) {
    const std::size_t width = frame.geometry().width;
    const std::size_t across = patch != 0 ? width / patch : 0;
    const std::size_t down = patch != 0 ? frame.geometry().height / patch : 0;
    std::vector<float> means(across * down);
    const auto pixels = frame.pixels();
    for (std::size_t py = 0; py < down; ++py) {
        for (std::size_t px = 0; px < across; ++px) {
            double sum = 0.0;
            for (std::size_t y = 0; y < patch; ++y) {
                for (std::size_t x = 0; x < patch; ++x) {
                    sum += static_cast<double>(pixels[(py * patch + y) * width + px * patch + x]);
                }
            }
            means[py * across + px] = static_cast<float>(sum / static_cast<double>(patch * patch));
        }
    }
    return means;
}

/// A training started and stopped by whoever watches it. Every function can be called from any
/// thread.
class TrainingWatch {
public:
    /// How many means of the loss are kept at most: a training of more steps has each mean cover
    /// more of them.
    static constexpr std::uint64_t lossesKept = 240;

    explicit TrainingWatch(TrainOptions options) : options_{std::move(options)} {
        watched_.steps = options_.steps;
        watched_.latentSteps = options_.latentSteps;
        watched_.inTheLoop = options_.loop;
        watched_.lossesOver = std::max<std::uint64_t>(1, (options_.steps + lossesKept - 1) / lossesKept);
        watched_.output = options_.output;
    }

    TrainingWatch(const TrainingWatch&) = delete;
    TrainingWatch& operator=(const TrainingWatch&) = delete;

    ~TrainingWatch() { stop(); }

    /// Starts the training, unless one runs. A training that ended, was stopped or failed is
    /// started again from its first step: with a file that now exists it fails, since a weights
    /// file is never written over.
    void start() {
        const std::lock_guard starting{control_};
        {
            const std::lock_guard lock{mutex_};
            if (watched_.state == TrainingWatched::State::Reading || watched_.state == TrainingWatched::State::Training) {
                return;
            }
        }
        if (running_.joinable()) {
            running_.join();
        }
        {
            const std::lock_guard lock{mutex_};
            TrainingWatched fresh;
            fresh.state = TrainingWatched::State::Reading;
            fresh.steps = watched_.steps;
            fresh.latentSteps = watched_.latentSteps;
            fresh.inTheLoop = watched_.inTheLoop;
            fresh.lossesOver = watched_.lossesOver;
            fresh.output = watched_.output;
            // The candidates the training before kept as files are files still: a training that fails before its first
            // step, as one does when its file exists, wrote nothing, and gives them back to whoever watches.
            earlier_.clear();
            std::ranges::copy_if(watched_.candidates, std::back_inserter(earlier_), [](const CandidateWatched& candidate) { return !candidate.file.empty(); });
            earlierWritten_ = watched_.outputWritten;
            watched_ = std::move(fresh);
            report_.clear();
        }
        asked_.store(false);
        running_ = std::jthread{[this] { run(); }};
    }

    /// Asks the training to stop, and does not wait: it stops after the step it is in, and a
    /// training that reads its recordings or measures a candidate finishes that first. For
    /// whoever must not wait, a window among them.
    void askToStop() { asked_.store(true); }

    /// Asks the training to stop after its step, and waits for it. Nothing is written, unless the
    /// training had already ended and begun to write its file: its state says which.
    void stop() {
        const std::lock_guard stopping{control_};
        asked_.store(true);
        if (running_.joinable()) {
            running_.join();
        }
    }

    /// Waits for the training to end by itself.
    void wait() {
        const std::lock_guard waiting{control_};
        if (running_.joinable()) {
            running_.join();
        }
    }

    [[nodiscard]] TrainingWatched watched() const {
        const std::lock_guard lock{mutex_};
        TrainingWatched now = watched_;
        now.stopAsked = asked_.load() && (now.state == TrainingWatched::State::Reading || now.state == TrainingWatched::State::Training);
        return now;
    }

    /// What the trainer said, as `worldbolt-train` would have printed it.
    [[nodiscard]] std::string report() const {
        const std::lock_guard lock{mutex_};
        return report_;
    }

private:
    void run() {
        std::ostringstream out;
        double sum = 0.0;
        std::uint64_t summed = 0;
        bool stopped = false; // the training was told to stop, by a step or before its file
        std::chrono::steady_clock::time_point firstStep{};
        TrainingFollowed followed;
        followed.begun = [&](const TrainingFollowed::Begun& begun) {
            const std::lock_guard lock{mutex_};
            watched_.state = TrainingWatched::State::Training;
            watched_.recordings = begun.recordings;
            watched_.frames = begun.frames;
            watched_.validationFrames = begun.validationFrames;
            watched_.unseen = begun.unseen;
            watched_.threads = begun.threads;
            firstStep = std::chrono::steady_clock::now();
        };
        followed.stepped = [&](const TrainingFollowed::Stepped& stepped) {
            // The means of the patches are made outside the lock: a view that reads does not wait for them.
            std::array<std::vector<float>, 3> sample;
            std::size_t across = 0;
            if (stepped.previous != nullptr && stepped.last != nullptr && stepped.following != nullptr) {
                const std::size_t patch = training::Shape{}.patch;
                across = stepped.last->geometry().width / patch;
                sample = {meanOfPatches(*stepped.previous, patch), meanOfPatches(*stepped.last, patch), meanOfPatches(*stepped.following, patch)};
            }
            sum += stepped.losses.total();
            ++summed;
            const std::lock_guard lock{mutex_};
            watched_.step = stepped.step;
            watched_.last = stepped.losses;
            watched_.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - firstStep).count();
            if (summed == watched_.lossesOver) {
                watched_.losses.push_back(static_cast<float>(sum / static_cast<double>(summed)));
                sum = 0.0;
                summed = 0;
            }
            if (across != 0) {
                watched_.across = across;
                watched_.sample = std::move(sample);
            }
            report_ = out.str();
            // What stopped the training is kept: a stop asked later, while the file is written, stops nothing.
            stopped = asked_.load();
            return !stopped;
        };
        followed.mayWrite = [&] {
            stopped = asked_.load();
            return !stopped;
        };
        followed.candidate = [&](const TrainingFollowed::Candidate& candidate) {
            const std::lock_guard lock{mutex_};
            watched_.candidates.push_back({.step = candidate.step,
                                           .error = candidate.measured.learned,
                                           .persistence = candidate.measured.persistence,
                                           .shifted = candidate.measured.shifted,
                                           .offsetMetres = candidate.offsetMetres,
                                           .persistenceOffsetMetres = candidate.persistenceOffsetMetres,
                                           .onUnseen = candidate.onUnseen,
                                           .best = candidate.best,
                                           .file = candidate.file});
        };
        const auto done = runTraining(options_, out, &followed);
        const std::lock_guard lock{mutex_};
        report_ = out.str();
        if (!done) {
            watched_.state = TrainingWatched::State::Failed;
            watched_.said = done.error().message;
            if (watched_.step == 0 && watched_.candidates.empty()) {
                // It did nothing: what the training before kept, and what it wrote, are still there.
                watched_.candidates = earlier_;
                watched_.outputWritten = earlierWritten_;
            }
        } else {
            watched_.state = stopped ? TrainingWatched::State::Stopped : TrainingWatched::State::Written;
            watched_.outputWritten = !stopped;
        }
    }

    TrainOptions options_;
    mutable std::mutex mutex_;
    std::mutex control_; ///< Held by whoever starts, stops or waits: one at a time.
    TrainingWatched watched_;
    std::vector<CandidateWatched> earlier_; ///< The candidates the training before kept as files. Under the mutex.
    bool earlierWritten_{false};            ///< Whether the training before wrote its file. Under the mutex.
    std::string report_;
    std::atomic<bool> asked_{false};
    std::jthread running_;
};

/// The colours of the view of a training, as a word reads: opacity, red, green, blue.
struct TrainingColours {
    static constexpr std::uint32_t frame = 0xFF3C4B5AU;       ///< The frame of a plot.
    static constexpr std::uint32_t loss = 0xFFF2CC60U;        ///< The loss of the batches: amber.
    static constexpr std::uint32_t candidate = 0xFF56D364U;   ///< The error of a candidate: green.
    static constexpr std::uint32_t above = 0xFFFF7B72U;       ///< A candidate that is not below both persistences: red.
    static constexpr std::uint32_t persistence = 0xFFC9D4E0U; ///< The error of the last frame.
    static constexpr std::uint32_t shifted = 0xFF58A6FFU;     ///< And of the last frame displaced: blue.
    static constexpr std::uint32_t done = 0xFF58A6FFU;        ///< What is done of the steps.
    static constexpr std::uint32_t best = 0xFFFFFFFFU;        ///< The ring of the candidate that would be written if the training ended there.
};

/// What a number of steps reads as.
[[nodiscard]] std::string stepsSaid(std::uint64_t steps) {
    std::string digits = std::to_string(steps);
    for (std::size_t at = digits.size(); at > 3; at -= 3) {
        digits.insert(at - 3, ",");
    }
    return digits;
}

/// The view of a training in an area of a scene: to the left the loss of its batches over its
/// steps and, under it, the error of each candidate on the recording kept apart, with the errors
/// of the two persistences as lines; to the right the three frames of a sample, each patch by its
/// mean; along the foot how far the training is. The words are for the page.
[[nodiscard]] DeviceDrawing drawTraining(Area where, const TrainingWatched& watched) {
    using Shape = compute::VulkanBackend::Shape;
    DeviceDrawing drawing;
    if (where.width <= 0.0F || where.height <= 0.0F) {
        return drawing;
    }
    std::vector<Shape>& shapes = drawing.shapes;
    const auto words = [&](std::string text, float left, float top, float right, float bottom, CaptionPlace place) {
        drawing.captions.push_back({.text = std::move(text),
                                    .x = static_cast<double>((left - where.x) / where.width),
                                    .y = static_cast<double>((top - where.y) / where.height),
                                    .width = static_cast<double>((right - left) / where.width),
                                    .height = static_cast<double>((bottom - top) / where.height),
                                    .place = place});
    };
    shapes.push_back({.x0 = where.x, .y0 = where.y, .x1 = where.x + where.width, .y1 = where.y + where.height, .radius = 10.0F, .colour = DeviceColours::backdrop});

    // The lines that say more are the same whatever is drawn.
    const double stepSeconds = watched.step != 0 ? watched.seconds / static_cast<double>(watched.step) : 0.0;
    drawing.rows.emplace_back("Training", watched.state == TrainingWatched::State::Failed ? std::format("failed: {}", watched.said)
                                          : watched.stopAsked ? std::format("{}; asked to stop, which it does after what it is doing", toString(watched.state))
                                                              : std::string{toString(watched.state)});
    if (watched.inTheLoop) {
        drawing.rows.emplace_back("Judged", "each candidate also guides the simulated arm, and the weights written are those of the candidate that leaves the cavity "
                                            "nearest the centre among those below both persistences: nothing real is moved");
    }
    if (watched.unseen != 0) {
        drawing.rows.emplace_back("Chosen", std::format("the weights written are those of the candidate whose error is the smallest part of the best persistence, on average over {} recordings it does "
                                                        "not learn from, among those below both on the recording kept apart",
                                                        watched.unseen));
    }
    if (watched.recordings != 0) {
        drawing.rows.emplace_back("Learns from", std::format("{} recordings, {} frames; measured on a recording kept apart, {} frames", watched.recordings,
                                                             stepsSaid(watched.frames), stepsSaid(watched.validationFrames)));
    }
    drawing.rows.emplace_back("Steps", std::format("{} of {}{}{}", stepsSaid(watched.step), stepsSaid(watched.steps),
                                                   watched.latentSteps > 1 ? std::format(", each {} frames ahead where the probe stays in place", watched.latentSteps)
                                                                           : std::string{},
                                                   watched.step != 0 ? std::format("; {:.1f} ms a step on {} threads", stepSeconds * 1e3, watched.threads)
                                                                     : std::string{}));
    if (watched.step != 0) {
        drawing.rows.emplace_back("Loss of the last batch",
                                  std::format("{:.6f}: {:.6f} on the next frame, {:.6f} on its latent{}", watched.last.total(), watched.last.image, watched.last.latent,
                                              watched.latentSteps > 1 ? std::format(", {:.6f} on the frames after it", watched.last.ahead) : std::string{}));
    }
    for (const CandidateWatched& candidate : watched.candidates) {
        const bool below = candidate.error < candidate.persistence && candidate.error < candidate.shifted;
        drawing.rows.emplace_back(std::format("Candidate of step {}", stepsSaid(candidate.step)),
                                  std::format("error {:.6f} on the recording kept apart; the last frame {:.6f}, displaced as the probe moved {:.6f}: {}{}{}",
                                              candidate.error, candidate.persistence, candidate.shifted, below ? "below both" : "not below both",
                                              candidate.offsetMetres
                                                  ? std::format("; guiding the simulated arm, the cavity {:.3f} mm off centre{}{}", *candidate.offsetMetres * 1e3,
                                                                candidate.persistenceOffsetMetres
                                                                    ? std::format(", against {:.3f} mm with the last frame", *candidate.persistenceOffsetMetres * 1e3)
                                                                    : std::string{},
                                                                candidate.best ? ": the best so far among those below both" : below ? "" : ": not counted")
                                                  : std::string{},
                                              candidate.onUnseen
                                                  ? std::format("; on the {} recordings it is chosen on, {:.4f} of the best persistence, below both on {}{}", watched.unseen, candidate.onUnseen->part,
                                                                candidate.onUnseen->below, candidate.best ? ": the best so far among those below both" : below ? "" : ": not counted")
                                                  : std::string{}));
    }
    drawing.rows.emplace_back("Weights", watched.state == TrainingWatched::State::Written
                                             ? std::format("written to {}", watched.output.string())
                                             : std::format("to be written to {} when the training ends; a file that exists is never written over",
                                                           watched.output.string()));
    drawing.rows.emplace_back("Sample", "the first sample of the last batch: the frame before, the last frame and the next frame, each patch of 8 x 8 "
                                        "pixels by its mean. The model is given the first two and asked for the third");

    const float pad = 14.0F;
    if (where.width < 420.0F || where.height < 240.0F) {
        words("this view is too small for a training: enlarge it", where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F, where.y + where.height - 8.0F,
              CaptionPlace::Inside);
        return drawing;
    }
    if (watched.state == TrainingWatched::State::Waiting || watched.state == TrainingWatched::State::Reading ||
        (watched.state == TrainingWatched::State::Failed && watched.step == 0)) {
        words(watched.state == TrainingWatched::State::Waiting   ? std::string{"no training yet: start it"}
              : watched.state == TrainingWatched::State::Reading ? std::string{"reading the recordings"}
                                                                 : std::format("the training failed: {}", watched.said),
              where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F, where.y + where.height - 8.0F, CaptionPlace::Inside);
        return drawing;
    }

    // The foot: how far the training is.
    const float footTop = where.y + where.height - pad - 6.0F;
    const float left = where.x + pad;
    const float right = where.x + where.width - pad;
    shapes.push_back({.x0 = left, .y0 = footTop, .x1 = right, .y1 = footTop + 6.0F, .radius = 3.0F, .colour = TrainingColours::frame});
    const float part = watched.steps != 0 ? static_cast<float>(static_cast<double>(watched.step) / static_cast<double>(watched.steps)) : 0.0F;
    if (part > 0.0F) {
        shapes.push_back({.x0 = left, .y0 = footTop, .x1 = left + std::max(6.0F, (right - left) * part), .y1 = footTop + 6.0F, .radius = 3.0F, .colour = TrainingColours::done});
    }
    words(std::format("step {} of {}: {}", stepsSaid(watched.step), stepsSaid(watched.steps), toString(watched.state)), left, footTop - 20.0F, right, footTop - 2.0F,
          CaptionPlace::Foot);

    // To the right, the sample: three squares, one under the other.
    const float body = footTop - 24.0F - (where.y + pad);
    const float title = 16.0F;
    const float square = std::min((body - 2.0F * 6.0F) / 3.0F - title, 0.26F * where.width);
    const float sampleLeft = right - square;
    static constexpr std::array<std::string_view, 3> named{"the frame before", "the last frame", "the next frame"};
    for (std::size_t frame = 0; frame < 3; ++frame) {
        const float top = where.y + pad + static_cast<float>(frame) * (square + title + 6.0F) + title;
        shapes.push_back({.x0 = sampleLeft - 1.0F, .y0 = top - 1.0F, .x1 = sampleLeft + square + 1.0F, .y1 = top + square + 1.0F, .radius = 2.0F, .outline = 1.0F,
                          .colour = TrainingColours::frame});
        words(std::string{named[frame]}, sampleLeft, top - title, sampleLeft + square, top - 1.0F, CaptionPlace::Foot);
        const std::vector<float>& means = watched.sample[frame];
        if (watched.across == 0 || means.empty()) {
            continue;
        }
        const std::size_t down = means.size() / watched.across;
        const float cell = square / static_cast<float>(std::max(watched.across, down));
        for (std::size_t row = 0; row < down; ++row) {
            for (std::size_t column = 0; column < watched.across; ++column) {
                const auto grey = static_cast<std::uint32_t>(std::clamp(means[row * watched.across + column], 0.0F, 1.0F) * 255.0F + 0.5F);
                const float x = sampleLeft + static_cast<float>(column) * cell;
                const float y = top + static_cast<float>(row) * cell;
                // Each square reaches a little under the next: the edge of a shape is softened, and would show as a grid.
                shapes.push_back({.x0 = x - 0.5F, .y0 = y - 0.5F, .x1 = x + cell + 0.5F, .y1 = y + cell + 0.5F, .colour = 0xFF000000U | (grey << 16) | (grey << 8) | grey});
            }
        }
    }

    // To the left, two plots: the loss over the steps, and the candidates.
    const float plotLeft = left;
    const float plotRight = sampleLeft - 18.0F;
    const float plotHeight = (body - 2.0F * title - 10.0F) / 2.0F;
    const float lossTop = where.y + pad + title;
    const float candidatesTop = lossTop + plotHeight + 10.0F + title;
    const auto framed = [&](float top) {
        shapes.push_back({.x0 = plotLeft, .y0 = top, .x1 = plotRight, .y1 = top + plotHeight, .radius = 4.0F, .outline = 1.2F, .colour = TrainingColours::frame});
    };
    framed(lossTop);
    framed(candidatesTop);
    const float inner = 5.0F;
    const float across = plotRight - plotLeft - 2.0F * inner;
    const float high = plotHeight - 2.0F * inner;
    // A point of a plot: how far the training was, and a value against the top of its scale.
    const auto at = [&](float top, double step, double value, double scale) {
        const double along = watched.steps != 0 ? step / static_cast<double>(watched.steps) : 0.0;
        const double up = scale > 0.0 ? std::clamp(value / scale, 0.0, 1.0) : 0.0;
        return std::pair{plotLeft + inner + across * static_cast<float>(along), top + inner + high * static_cast<float>(1.0 - up)};
    };
    if (watched.losses.empty()) {
        words(std::format("the loss of a batch, its mean over each {} steps: none is complete yet", stepsSaid(watched.lossesOver)), plotLeft, lossTop - title, plotRight,
              lossTop - 1.0F, CaptionPlace::Foot);
    } else {
        const double largest = static_cast<double>(std::ranges::max(watched.losses));
        words(std::format("the loss of a batch, its mean over each {} steps; top {:.6f}, bottom 0", stepsSaid(watched.lossesOver), largest), plotLeft, lossTop - title,
              plotRight, lossTop - 1.0F, CaptionPlace::Foot);
        for (std::size_t index = 0; index < watched.losses.size(); ++index) {
            // A mean stands at the middle of the steps it covers.
            const double step = (static_cast<double>(index) + 0.5) * static_cast<double>(watched.lossesOver);
            const auto [x, y] = at(lossTop, step, static_cast<double>(watched.losses[index]), largest);
            if (index != 0) {
                const double before = (static_cast<double>(index) - 0.5) * static_cast<double>(watched.lossesOver);
                const auto [x0, y0] = at(lossTop, before, static_cast<double>(watched.losses[index - 1]), largest);
                shapes.push_back({.kind = Shape::Kind::Line, .x0 = x0, .y0 = y0, .x1 = x, .y1 = y, .radius = 0.9F, .colour = TrainingColours::loss});
            } else {
                shapes.push_back({.x0 = x - 1.5F, .y0 = y - 1.5F, .x1 = x + 1.5F, .y1 = y + 1.5F, .radius = 1.5F, .colour = TrainingColours::loss});
            }
        }
    }
    if (watched.candidates.empty()) {
        words("the error of each candidate on the recording kept apart: none is measured yet", plotLeft, candidatesTop - title, plotRight, candidatesTop - 1.0F,
              CaptionPlace::Foot);
    } else {
        double largest = 0.0;
        for (const CandidateWatched& candidate : watched.candidates) {
            largest = std::max({largest, candidate.error, candidate.persistence, candidate.shifted});
        }
        const CandidateWatched& newest = watched.candidates.back();
        const bool told = newest.shifted != newest.persistence;
        const bool judged = std::ranges::any_of(watched.candidates, [](const CandidateWatched& candidate) { return candidate.offsetMetres.has_value(); });
        words(std::format("the error of each candidate on the recording kept apart; top {:.6f}, bottom 0\nwhite, the last frame {:.6f}{}{}", largest, newest.persistence,
                          told ? std::format("; blue, displaced as the probe moved {:.6f}", newest.shifted) : std::string{},
                          judged ? std::string{"; ringed, the best guide of the simulated arm so far"}
                          : newest.onUnseen ? std::format("; ringed, the best so far on {} others ({:.4f} of persistence for the newest)", watched.unseen, newest.onUnseen->part)
                                            : std::string{}),
              plotLeft, candidatesTop - title, plotRight, candidatesTop - 1.0F, CaptionPlace::Foot);
        const auto level = [&](double value, std::uint32_t colour) {
            const auto [x0, y] = at(candidatesTop, 0.0, value, largest);
            shapes.push_back({.kind = Shape::Kind::Line, .x0 = x0, .y0 = y, .x1 = plotLeft + inner + across, .y1 = y, .radius = 0.7F, .colour = colour});
        };
        level(newest.persistence, TrainingColours::persistence);
        if (told) {
            level(newest.shifted, TrainingColours::shifted);
        }
        for (std::size_t index = 0; index < watched.candidates.size(); ++index) {
            const CandidateWatched& candidate = watched.candidates[index];
            const auto [x, y] = at(candidatesTop, static_cast<double>(candidate.step), candidate.error, largest);
            if (index != 0) {
                const CandidateWatched& before = watched.candidates[index - 1];
                const auto [x0, y0] = at(candidatesTop, static_cast<double>(before.step), before.error, largest);
                shapes.push_back({.kind = Shape::Kind::Line, .x0 = x0, .y0 = y0, .x1 = x, .y1 = y, .radius = 0.9F, .colour = TrainingColours::candidate});
            }
            const bool below = candidate.error < candidate.persistence && candidate.error < candidate.shifted;
            shapes.push_back({.x0 = x - 3.0F, .y0 = y - 3.0F, .x1 = x + 3.0F, .y1 = y + 3.0F, .radius = 3.0F,
                              .colour = below ? TrainingColours::candidate : TrainingColours::above});
        }
        // Chosen by a rule, in the loop of the simulated arm or on recordings kept for it: the best so far is ringed, the last to have been.
        const auto ringed = std::ranges::find_if(watched.candidates.rbegin(), watched.candidates.rend(), [](const CandidateWatched& candidate) { return candidate.best; });
        if (ringed != watched.candidates.rend()) {
            const auto [x, y] = at(candidatesTop, static_cast<double>(ringed->step), ringed->error, largest);
            shapes.push_back({.x0 = x - 6.0F, .y0 = y - 6.0F, .x1 = x + 6.0F, .y1 = y + 6.0F, .radius = 6.0F, .outline = 1.5F, .colour = TrainingColours::best});
        }
    }
    return drawing;
}

} // namespace worldbolt::app
