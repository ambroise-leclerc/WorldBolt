// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the tokens of a video model of the latent space, as a window shows them beside a session
//       (ADR-017; roadmap, W4 and A5). The model is given the last frames of the session, one in
//       so many, and predicts the tokens of those that follow. This takes seconds where a frame
//       lasts a thirtieth of one: it is done on a thread of its own, one clip after the other, and
//       the session waits for none. What the view shows is of the last clip whose tokens are known,
//       and it says of which frames it is.
//
// A token is a thousand numbers. What is drawn is the mean token of each time, along the two
// directions the first clips vary most along, as worldbolt.app.latentview does for the latents of
// the workshop's own predictors. The tokens of what was seen are brought to a mean of 0 and a
// spread of 1 first, as the publisher of the model does with those a prediction is compared with:
// without it the two could not be drawn in one place.

export module worldbolt.app.videoview;

import std;
import worldbolt.core;
import worldbolt.sinks;
import worldbolt.terms;
import worldbolt.models.video;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.encoder;
import worldbolt.app.latentview;
import worldbolt.app.videoahead;

export namespace worldbolt::app {

/// A video model put together for clips of one shape, and what is said of it.
struct VideoModel {
    std::unique_ptr<VideoEncoder> seeing;
    std::unique_ptr<VideoPredictor> predictor;
    /// Puts together the encoder of the frames seen and of those that follow, which only scoring needs. Called once.
    std::move_only_function<Result<std::unique_ptr<VideoEncoder>>()> looking;
    std::string file;       ///< The name of the file its weights are in.
    std::string computedBy; ///< In words.
    std::string terms;      ///< What the weights state for their use, in words.
};

/// Puts a video model together. Called on the thread of the trace, the first time someone looks: it takes seconds.
using VideoAssembler = std::move_only_function<Result<VideoModel>()>;

/// Where the mean token of each time of a clip is, along the two directions.
struct VideoPath {
    std::vector<std::array<float, 2>> seen;      ///< Of the times that were seen, the oldest first.
    std::vector<std::array<float, 2>> predicted; ///< Of the times predicted, the nearest first.
};

/// The tokens of a video model as a window shows them.
struct VideoShown {
    ClipShape shape;
    std::string file;
    std::string computedBy;
    std::string terms;
    bool assembled{false};
    bool computing{false};      ///< A clip is being encoded now.
    std::size_t held{0};        ///< Frames kept for the next clip, of those it needs.
    std::size_t needed{0};      ///< Those that are seen, and to score a prediction those that follow.
    std::size_t clips{0};       ///< Followed since the stream was started.
    std::size_t fitAfter{0};    ///< Clips after which the two directions are fitted, once.
    bool fitted{false};
    std::array<double, 2> shares{}; ///< What each direction holds of what the mean tokens seen varied by then.
    std::vector<VideoPath> paths;   ///< Of the last clips, the oldest first.
    /// Where each block of the last time seen is along the direction the blocks of one time vary most along, by rows, and
    /// what that direction held of what they varied by. It is theirs: the mean tokens do not vary along it.
    std::vector<float> blocks;
    double blockShare{0.0};
    std::size_t across{0};          ///< Blocks in a row.
    /// The block that was picked, if one was, by rows, and the path of its own token in each of the last clips, along the
    /// two directions of the mean tokens.
    std::optional<std::size_t> picked;
    std::vector<VideoPath> pickedPaths;
    std::size_t width{0};           ///< Numbers in a token.
    std::uint64_t firstFrame{0};    ///< The frames of the stream the last clip was made of.
    std::uint64_t lastFrame{0};
    double seconds{0.0};            ///< What the last clip took to compute.
    bool scoring{false};            ///< The predictions are compared with what came.
    /// The errors by time ahead over the clips that were scored, as worldbolt.app.videoahead measures them, and how many.
    std::vector<AheadError> errors;
    std::size_t scored{0};
    std::string refused;            ///< Why there is nothing more to show. Empty: nothing went wrong.
};

/// Follows the frames of a session with a video model: a sink that, while someone looks, keeps the last frames and gives
/// them to a thread of its own whenever that thread has nothing to do. It outlives the sessions it is attached to.
class VideoTrace final : public Sink {
public:
    /// How many clips are kept and drawn, and after how many the directions are fitted.
    static constexpr std::size_t clipsKept = 6;
    static constexpr std::size_t fitAfterClips = 4;

    VideoTrace(VideoAssembler assemble, const ClipShape& shape) : assemble_{std::move(assemble)}, shape_{shape} {
        shown_.shape = shape;
        shown_.fitAfter = fitAfterClips;
        shown_.needed = shape.seen;
        thread_ = std::jthread{[this](const std::stop_token& stop) { work(stop); }};
    }
    ~VideoTrace() override {
        leaving_.store(true); // an encoder that computes stops between two blocks
        thread_.request_stop();
    }

    /// Whether the frames are followed. They are not until someone looks; the frames kept are forgotten when nobody
    /// does, for a clip has no gap.
    void want(bool wanted) {
        const std::lock_guard lock{mutex_};
        if (wanted_ == wanted) {
            return;
        }
        wanted_ = wanted;
        forgetFrames();
        ++looks_; // a clip that is being computed is of frames that are forgotten, and so is what went wrong with one
        if (shown_.assembled) {
            shown_.refused.clear();
        }
        woken_.notify_all();
    }

    /// Whether the predictions are scored: a clip then ends with the frames that were to be predicted, and what it shows is
    /// older by as much. Asked again after it was not, the mean starts again.
    void score(bool scoring) {
        const std::lock_guard lock{mutex_};
        if (shown_.scoring == scoring) {
            return;
        }
        shown_.scoring = scoring;
        forgetErrors();
        if (shown_.assembled) {
            shown_.refused.clear(); // it may have been scoring that went wrong: the encoder it needs is large
        }
        shown_.needed = needed();
        shown_.held = std::min(frames_.size(), shown_.needed);
        woken_.notify_all();
    }

    /// Picks a block to follow, by rows, or none. The clips that are kept hold its path already.
    void pick(std::optional<std::size_t> block) {
        const std::lock_guard lock{mutex_};
        shown_.picked = block;
        followPicked();
    }

    /// The stream starts again, or is another: nothing of what was followed holds, but the model.
    void startAgain() {
        const std::lock_guard lock{mutex_};
        ++stream_;
        forgetFrames(); // what the thread keeps of the clips it forgets itself, at the first one of this stream
        if (shown_.assembled) {
            shown_.refused.clear(); // what went wrong was a clip of the stream that is left; a model that could not be had stays so
        }
        shown_.clips = 0;
        shown_.fitted = false;
        shown_.paths.clear();
        shown_.blocks.clear();
        shown_.pickedPaths.clear();
        shown_.picked.reset(); // it was a block of the images that are left
        tracks_.clear();
        forgetErrors();
    }

    [[nodiscard]] Result<void> consume(const Step& step) override {
        const std::lock_guard lock{mutex_};
        if (!wanted_ || !shown_.refused.empty()) {
            return {};
        }
        if (counted_++ % shape_.every != 0) {
            return {};
        }
        frames_.push_back(step.observed);
        if (frames_.size() > shape_.seen + shape_.ahead) {
            frames_.pop_front(); // those that follow are kept too: scoring can be asked at any time
        }
        shown_.held = std::min(frames_.size(), needed());
        fresh_ = true;
        woken_.notify_all();
        return {};
    }

    [[nodiscard]] Result<void> finish() override { return {}; }

    [[nodiscard]] VideoShown shown() const {
        const std::lock_guard lock{mutex_};
        return shown_;
    }

    /// Waits until the thread has nothing to do with what it was given. For whoever needs the figures of a clip and not
    /// the last ones there are: a window never does.
    void settle() const {
        std::unique_lock lock{mutex_};
        settled_.wait(lock, [&] { return !busy_ && !hasWork(); });
    }

private:
    /// Where every token of a clip is along the two directions: by time, those seen first, then by block.
    struct Tracks {
        std::size_t timesSeen{0};
        std::vector<std::array<float, 2>> along{};
    };

    /// What is kept of a clip: the mean token of each time.
    struct Clip {
        std::vector<std::vector<double>> seen{};
        std::vector<std::vector<double>> predicted{};
        std::vector<std::vector<double>> blocks{}; ///< The tokens of the last time seen.
        std::vector<float> all{};                  ///< Every token, those seen then those predicted, until the directions are fitted.
        std::vector<AheadError> errors{};          ///< By time ahead, when the prediction was scored.
        std::shared_ptr<const Tracks> along{};     ///< Then where each is along the two directions, and no more of them.
    };

    /// The clips that are kept, and the directions found in them. What a new clip changes of it is made apart, and takes
    /// its place only if the clip still counts once it is made.
    struct Kept {
        std::uint64_t of{0}; ///< The stream they are of.
        std::deque<std::shared_ptr<const Clip>> clips{};
        std::optional<PrincipalAxes> axes{};      ///< Of the mean tokens.
        std::optional<PrincipalAxes> blockAxes{}; ///< Of the blocks of one time.
    };

    /// What the clips that are kept give to draw.
    struct Drawn {
        bool fitted{false};
        std::array<double, 2> shares{};
        double blockShare{0.0};
        std::vector<VideoPath> paths;
        std::vector<float> blocks;
        std::vector<std::shared_ptr<const Tracks>> tracks; ///< By clip, oldest first.
    };

    void forgetFrames() {
        frames_.clear();
        counted_ = 0;
        fresh_ = false;
        shown_.held = 0;
    }

    [[nodiscard]] std::size_t needed() const { return shape_.seen + (shown_.scoring ? shape_.ahead : 0); }

    void forgetErrors() {
        ++scores_;
        shown_.errors.clear();
        shown_.scored = 0;
    }

    [[nodiscard]] bool hasWork() const {
        return wanted_ && shown_.refused.empty() && (!shown_.assembled || (fresh_ && frames_.size() >= needed()));
    }

    void work(const std::stop_token& stop) {
        std::unique_lock lock{mutex_};
        while (woken_.wait(lock, stop, [&] { return hasWork(); })) {
            busy_ = true;
            if (!shown_.assembled) {
                lock.unlock();
                auto made = assemble_();
                lock.lock();
                if (made) {
                    model_ = std::move(*made);
                    shown_.assembled = true;
                    shown_.file = model_.file;
                    shown_.computedBy = model_.computedBy;
                    shown_.terms = model_.terms;
                    shown_.width = model_.seeing->width();
                    shown_.across = shape_.side / model_.seeing->patch();
                } else {
                    shown_.refused = made.error().message;
                }
            } else {
                // The last frames: those that are seen, then those that came after them when the prediction is scored.
                const std::vector<Frame> frames{frames_.end() - static_cast<std::ptrdiff_t>(needed()), frames_.end()};
                const std::uint64_t scores = scores_;
                const std::uint64_t stream = stream_;
                const std::uint64_t looks = looks_;
                fresh_ = false;
                shown_.computing = true;
                lock.unlock();
                const auto began = std::chrono::steady_clock::now();
                auto clip = follow(frames);
                Kept next;
                Drawn drawn;
                const std::vector<AheadError> errors = clip ? std::move(clip->errors) : std::vector<AheadError>{};
                if (clip && !stop.stop_requested()) {
                    next = kept_.of == stream ? kept_ : Kept{.of = stream};
                    drawn = keep(next, std::move(*clip));
                }
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                lock.lock();
                shown_.computing = false;
                if (stop.stop_requested()) {
                    break;
                }
                if (stream != stream_ || looks != looks_) {
                    // A clip of a stream that was left, or of before nobody looked: neither what it holds nor what went
                    // wrong with it is shown, and no direction is drawn from it.
                } else if (!clip) {
                    if (scores == scores_) { // otherwise scoring was asked for, or no longer is, since: the next clip says
                        shown_.refused = clip.error().message;
                    }
                } else {
                    shown_.seconds = seconds;
                    shown_.firstFrame = frames.front().sequence();
                    shown_.lastFrame = frames[shape_.seen - 1].sequence();
                    kept_ = std::move(next);
                    ++shown_.clips;
                    if (drawn.fitted) {
                        shown_.fitted = true;
                        shown_.shares = drawn.shares;
                        shown_.blockShare = drawn.blockShare;
                        shown_.paths = std::move(drawn.paths);
                        shown_.blocks = std::move(drawn.blocks);
                        tracks_ = std::move(drawn.tracks);
                        followPicked();
                    }
                    if (!errors.empty() && scores == scores_) {
                        keepErrors(errors);
                    }
                }
            }
            busy_ = false;
            settled_.notify_all();
        }
        busy_ = false;
        settled_.notify_all();
    }

    /// The tokens of a clip, and those predicted for what follows it. Without the lock.
    [[nodiscard]] Result<Clip> follow(std::span<const Frame> frames) {
        const auto video = videoOf(frames.first(shape_.seen), shape_.side);
        if (!video) {
            return std::unexpected(video.error());
        }
        const auto seen = model_.seeing->encode(*video, &leaving_);
        if (!seen) {
            return std::unexpected(seen.error());
        }
        const auto predicted = model_.predictor->predict(seen->tokens);
        if (!predicted) {
            return std::unexpected(predicted.error());
        }
        const std::size_t width = model_.seeing->width();
        const std::size_t across = shape_.side / model_.seeing->patch();
        const std::size_t each = across * across;
        const std::size_t timesSeen = shape_.seen / model_.seeing->framesTogether();
        const std::size_t timesAhead = model_.predictor->wanted() / each;
        Clip clip;
        const auto gather = [&](std::span<const float> tokens, std::size_t times, bool normalised, std::vector<std::vector<double>>& means) {
            std::vector<double> row;
            for (std::size_t time = 0; time < times; ++time) {
                std::vector<double> mean(width, 0.0);
                for (std::size_t block = 0; block < each; ++block) {
                    const auto token = tokens.subspan((time * each + block) * width, width);
                    if (normalised) {
                        normaliseRow(token, row);
                    } else {
                        row.assign(token.begin(), token.end());
                    }
                    for (std::size_t i = 0; i < width; ++i) {
                        mean[i] += row[i] / static_cast<double>(each);
                        clip.all.push_back(static_cast<float>(row[i]));
                    }
                    if (normalised && time + 1 == times) {
                        clip.blocks.push_back(row);
                    }
                }
                means.push_back(std::move(mean));
            }
        };
        gather(*seen->tokens.floats(), timesSeen, true, clip.seen);
        gather(*predicted->floats(), timesAhead, false, clip.predicted);
        if (frames.size() > shape_.seen) {
            // Only now, the prediction made, is what follows looked at.
            if (!looking_) {
                auto made = model_.looking();
                if (!made) {
                    return std::unexpected(made.error());
                }
                looking_ = std::move(*made);
            }
            const auto whole = videoOf(frames, shape_.side);
            if (!whole) {
                return std::unexpected(whole.error());
            }
            const auto came = looking_->encode(*whole, &leaving_);
            if (!came) {
                return std::unexpected(came.error());
            }
            auto errors = errorsOf(*seen->tokens.floats(), *predicted->floats(), came->tokens.floats()->subspan(timesSeen * each * width), each, width);
            if (!errors) {
                return std::unexpected(errors.error());
            }
            clip.errors = std::move(*errors);
        }
        return clip;
    }

    /// Adds the errors of a clip to the mean of those before. Under the lock.
    void keepErrors(std::span<const AheadError> errors) {
        shown_.errors.resize(errors.size());
        const double before = static_cast<double>(shown_.scored);
        for (std::size_t time = 0; time < errors.size(); ++time) {
            AheadError& mean = shown_.errors[time];
            const auto added = [&](double had, double here) { return (had * before + here) / (before + 1.0); };
            mean.predicted = added(mean.predicted, errors[time].predicted);
            mean.persistence = added(mean.persistence, errors[time].persistence);
            mean.mean = added(mean.mean, errors[time].mean);
            mean.nearer += errors[time].nearer;
        }
        ++shown_.scored;
    }

    /// Adds a clip to those kept, and puts along the directions what there is to draw. Without the lock: finding the
    /// directions takes long, and the session gives its frames under it.
    [[nodiscard]] static Drawn keep(Kept& next, Clip clip) {
        next.clips.push_back(std::make_shared<const Clip>(std::move(clip)));
        if (next.clips.size() > clipsKept) {
            next.clips.pop_front();
        }
        if (!next.axes && next.clips.size() >= fitAfterClips) {
            // Fitted on what was seen alone: with the predictions, the first direction would be what sets the two apart.
            std::vector<std::vector<double>> rows;
            for (const auto& kept : next.clips) {
                rows.insert(rows.end(), kept->seen.begin(), kept->seen.end());
            }
            auto axes = principalAxes(rows, 2);
            auto blockAxes = principalAxes(next.clips.back()->blocks, 1);
            if (axes && blockAxes) {
                next.axes = std::move(*axes);
                next.blockAxes = std::move(*blockAxes);
            }
        }
        Drawn drawn;
        if (!next.axes || !next.blockAxes) {
            return drawn;
        }
        drawn.fitted = true;
        drawn.shares = {next.axes->shares[0], next.axes->shares[1]};
        drawn.blockShare = next.blockAxes->shares[0];
        const auto along = [&](const std::vector<double>& row) {
            const std::vector<double> placed = next.axes->project(row);
            return std::array<float, 2>{static_cast<float>(placed[0]), static_cast<float>(placed[1])};
        };
        for (auto& kept : next.clips) {
            if (!kept->along) {
                Tracks tracks{.timesSeen = kept->seen.size()};
                std::vector<double> token(kept->seen.front().size());
                for (std::size_t first = 0; first < kept->all.size(); first += token.size()) {
                    std::ranges::copy(std::span{kept->all}.subspan(first, token.size()), token.begin());
                    tracks.along.push_back(along(token));
                }
                Clip lighter{.seen = kept->seen, .predicted = kept->predicted, .blocks = kept->blocks, .along = std::make_shared<const Tracks>(std::move(tracks))};
                kept = std::make_shared<const Clip>(std::move(lighter));
            }
            drawn.tracks.push_back(kept->along);
            VideoPath path;
            std::ranges::transform(kept->seen, std::back_inserter(path.seen), along);
            std::ranges::transform(kept->predicted, std::back_inserter(path.predicted), along);
            drawn.paths.push_back(std::move(path));
        }
        for (const std::vector<double>& block : next.clips.back()->blocks) {
            drawn.blocks.push_back(static_cast<float>(next.blockAxes->project(block)[0]));
        }
        return drawn;
    }

    /// The paths of the block that is picked, in the clips that are drawn. Under the lock.
    void followPicked() {
        shown_.pickedPaths.clear();
        const std::size_t each = shown_.across * shown_.across;
        if (shown_.picked && shown_.assembled && *shown_.picked >= each) {
            shown_.picked.reset(); // a block there is not
        }
        if (!shown_.picked) {
            return;
        }
        for (const auto& tracks : tracks_) {
            VideoPath path;
            for (std::size_t time = 0; (time + 1) * each <= tracks->along.size(); ++time) {
                (time < tracks->timesSeen ? path.seen : path.predicted).push_back(tracks->along[time * each + *shown_.picked]);
            }
            shown_.pickedPaths.push_back(std::move(path));
        }
    }

    VideoAssembler assemble_;
    ClipShape shape_;
    VideoModel model_; ///< Of the thread, once assembled.
    std::unique_ptr<VideoEncoder> looking_; ///< Of the thread, once a prediction was scored.
    std::uint64_t scores_{0};               ///< How many times the mean of the errors started again.
    std::atomic<bool> leaving_{false};
    mutable std::mutex mutex_;
    std::condition_variable_any woken_;
    mutable std::condition_variable_any settled_;
    std::deque<Frame> frames_;
    std::uint64_t counted_{0}; ///< Frames of the session since the first that was kept.
    std::uint64_t stream_{0};  ///< How many times the stream was started again.
    std::uint64_t looks_{0};   ///< How many times someone began to look, or no longer did.
    bool fresh_{false};        ///< A frame came since the last clip was taken.
    bool wanted_{false};
    bool busy_{false};
    VideoShown shown_;
    std::vector<std::shared_ptr<const Tracks>> tracks_; ///< Of the clips that are drawn: a block picked is found in them.
    Kept kept_; ///< Of the thread alone, and not under the lock.
    std::jthread thread_; ///< The last: it uses all of the above, and is joined before any of it goes.
};

/// Puts together the video model the options name with `--video-latents`: on the backend they name, or on the card when
/// they name none, for the window has one. It publishes nothing: what it does is not of the session.
[[nodiscard]] VideoAssembler videoAssembler(const Options& options, const ClipShape& shape) {
    return [file = options.videoLatents, backend = options.backend == BackendKind::Fastest ? BackendKind::Vulkan : options.backend, adapter = options.adapter,
            shape]() -> Result<VideoModel> {
        const auto weights = EncoderWeights::read(file, std::nullopt);
        if (!weights) {
            return std::unexpected(weights.error());
        }
        const auto terms = termsOf(weights->metadata());
        if (!terms) {
            return std::unexpected(terms.error());
        }
        if (!encodesVideos(weights->source())) {
            return fail(ErrorCode::Unsupported, std::format("'{}' holds no video encoder", file.string()));
        }
        // In short parts: a clip is long, and the window waits for what the card is computing.
        const auto compute = makeBackend(backend, adapter, nullptr, compute::VulkanBackend::Pace::Yielding);
        if (!compute) {
            return std::unexpected(compute.error());
        }
        auto seeing = VideoEncoder::create(weights->source(), {}, {.frames = shape.seen, .width = shape.side, .height = shape.side}, *compute);
        if (!seeing) {
            return std::unexpected(seeing.error());
        }
        auto predictor = predictorOf(weights->source(), {}, **seeing, shape, *compute);
        if (!predictor) {
            return std::unexpected(predictor.error());
        }
        // Its weights are read again when it is asked for, and held on the card a second time.
        auto looking = [file, shape, compute = *compute]() -> Result<std::unique_ptr<VideoEncoder>> {
            const auto again = EncoderWeights::read(file, std::nullopt);
            if (!again) {
                return std::unexpected(again.error());
            }
            return VideoEncoder::create(again->source(), {}, {.frames = shape.seen + shape.ahead, .width = shape.side, .height = shape.side}, compute);
        };
        return VideoModel{.seeing = std::move(*seeing), .predictor = std::move(*predictor), .looking = std::move(looking), .file = file.filename().string(), .computedBy = namedInAReport(**compute), .terms = describeTerms(*terms)};
    };
}

/// The colour of what is predicted of the block that was picked: that of the picked, paler.
inline constexpr std::uint32_t pickedPredicted = 0xFFB7F0C3U;

/// The colour of the error of the mean of what was seen.
inline constexpr std::uint32_t meanOfTheSeen = 0xFF9AA7B4U;

/// The two parts of the view are where those of the view of the latents of the workshop's own predictors are: what places
/// these is asked with the blocks for patches.
[[nodiscard]] LatentsShown placedAs(const VideoShown& video) {
    LatentsShown asLatents;
    asLatents.fitted = true;
    asLatents.patches = video.blocks;
    asLatents.across = video.across;
    return asLatents;
}

/// The block a pixel of a frame is of, by rows, for blocks `across` in a row and in a column of the whole frame.
[[nodiscard]] constexpr std::size_t blockOfPixel(FrameGeometry geometry, std::size_t across, std::uint32_t column, std::uint32_t row) noexcept {
    return row * across / geometry.height * across + column * across / geometry.width;
}

/// The pixels of a frame.
struct Pixels {
    std::uint32_t column{0};
    std::uint32_t row{0};
    std::uint32_t columns{0};
    std::uint32_t rows{0};
};

/// The pixels that are of a block, as `blockOfPixel` finds them; one at least, the nearest, when a frame has fewer
/// pixels than blocks.
[[nodiscard]] constexpr Pixels pixelsOfBlock(FrameGeometry geometry, std::size_t across, std::size_t block) noexcept {
    const auto first = [&](std::size_t index, std::uint32_t length) { return static_cast<std::uint32_t>((index * length + across - 1) / across); };
    const std::uint32_t left = std::min(first(block % across, geometry.width), geometry.width - 1);
    const std::uint32_t top = std::min(first(block / across, geometry.height), geometry.height - 1);
    return {.column = left, .row = top, .columns = std::max(left + 1, first(block % across + 1, geometry.width)) - left, .rows = std::max(top + 1, first(block / across + 1, geometry.height)) - top};
}

/// The block whose square is at a point of the view, or none: once errors are drawn in the place of the squares, there is
/// none to press.
[[nodiscard]] std::optional<std::size_t> blockAt(Area where, const VideoShown& video, float x, float y) {
    return video.fitted && video.scored == 0 ? patchAt(where, placedAs(video), x, y) : std::nullopt;
}

/// The tokens in `where`. To the left, the mean token of each time along the two directions: of each of the last clips,
/// the times that were seen joined in one colour, then those predicted from them in another. To the right, the blocks of
/// the last time that was seen, coloured by where their token is along the direction the blocks vary most along.
[[nodiscard]] DeviceDrawing drawVideo(Area where, const VideoShown& video) {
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
    const auto only = [&](std::string text) {
        words(std::move(text), where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F, where.y + where.height - 8.0F, CaptionPlace::Inside);
    };
    shapes.push_back({.x0 = where.x, .y0 = where.y, .x1 = where.x + where.width, .y1 = where.y + where.height, .radius = 10.0F, .colour = DeviceColours::backdrop});
    if (!video.file.empty()) {
        drawing.rows.emplace_back("Model", std::format("{}, a video model of the latent space: what it predicts is no image. Computed by {}", video.file, video.computedBy));
        drawing.rows.emplace_back("Weights", video.terms);
    }
    const LatentLayout layout = layoutOf(where, placedAs(video));
    if (!layout.drawn) {
        only("this view is too small for the tokens: enlarge it");
        return drawing;
    }
    if (!video.refused.empty()) {
        only(std::format("the tokens of the video model could not be had: {}. The session goes on without them", video.refused));
        return drawing;
    }
    if (!video.fitted) {
        only(!video.assembled ? std::string{"the video model is being read and put together"}
             : video.clips == 0 ? std::format("{} of the {} frames of the first clip", video.held, video.needed)
                                : std::format("{} of the {} clips after which the two directions are fitted", video.clips, video.fitAfter));
        return drawing;
    }
    const float side = layout.side;
    const float left = layout.plotLeft;
    const float top = layout.plotTop;
    const float centreX = left + 0.5F * side;
    const float centreY = top + 0.5F * side;
    shapes.push_back({.x0 = left, .y0 = top, .x1 = left + side, .y1 = top + side, .radius = 4.0F, .outline = 1.2F, .colour = LatentColours::frame});
    shapes.push_back({.kind = Shape::Kind::Line, .x0 = left, .y0 = centreY, .x1 = left + side, .y1 = centreY, .radius = 0.5F, .colour = LatentColours::frame});
    shapes.push_back({.kind = Shape::Kind::Line, .x0 = centreX, .y0 = top, .x1 = centreX, .y1 = top + side, .radius = 0.5F, .colour = LatentColours::frame});
    // The token of one block is far from the mean of them all: its paths are drawn about the middle of what was seen of
    // it, so that how it moves can be set beside how the mean moves, at one scale.
    std::vector<VideoPath> pickedPaths = video.pickedPaths;
    std::array<double, 2> middle{};
    std::size_t counted = 0;
    for (const VideoPath& path : pickedPaths) {
        for (const auto& point : path.seen) {
            middle[0] += static_cast<double>(point[0]);
            middle[1] += static_cast<double>(point[1]);
            ++counted;
        }
    }
    float farthest = 0.0F;
    const auto measure = [&](const std::vector<VideoPath>& paths) {
        for (const VideoPath& path : paths) {
            for (const auto* points : {&path.seen, &path.predicted}) {
                for (const auto& point : *points) {
                    farthest = std::max({farthest, std::abs(point[0]), std::abs(point[1])});
                }
            }
        }
    };
    for (VideoPath& path : pickedPaths) {
        for (auto* points : {&path.seen, &path.predicted}) {
            for (auto& point : *points) {
                for (std::size_t axis = 0; axis < 2; ++axis) {
                    point[axis] -= static_cast<float>(middle[axis] / static_cast<double>(std::max<std::size_t>(counted, 1)));
                }
            }
        }
    }
    measure(video.paths);
    measure(pickedPaths);
    const float scale = farthest > 0.0F ? 0.46F * side / farthest : 0.0F;
    const auto place = [&](const std::array<float, 2>& point) { return std::array<float, 2>{centreX + point[0] * scale, centreY - point[1] * scale}; };
    const auto drawn = [&](const std::vector<VideoPath>& paths, std::size_t index, std::uint32_t ofSeen, std::uint32_t ofPredicted) {
        // An older clip is fainter: the opacity goes from a quarter to the whole.
        const VideoPath& path = paths[index];
        const bool newest = index + 1 == paths.size();
        const float age = static_cast<float>(index + 1) / static_cast<float>(paths.size());
        const auto opacity = static_cast<std::uint32_t>(newest ? 255.0F : 40.0F + 90.0F * age) << 24;
        const auto joined = [&](const std::vector<std::array<float, 2>>& points, std::uint32_t colour) {
            const std::uint32_t faded = (colour & 0x00FFFFFFU) | opacity;
            for (std::size_t i = 0; i < points.size(); ++i) {
                const auto at = place(points[i]);
                if (i > 0) {
                    const auto from = place(points[i - 1]);
                    shapes.push_back({.kind = Shape::Kind::Line, .x0 = from[0], .y0 = from[1], .x1 = at[0], .y1 = at[1], .radius = newest ? 1.1F : 0.7F, .colour = faded});
                }
                const float radius = newest ? 3.5F : 2.0F;
                shapes.push_back({.x0 = at[0] - radius, .y0 = at[1] - radius, .x1 = at[0] + radius, .y1 = at[1] + radius, .radius = radius, .colour = faded});
            }
        };
        joined(path.seen, ofSeen);
        joined(path.predicted, ofPredicted);
        if (newest && !path.seen.empty()) {
            const auto last = place(path.seen.back()); // the last time that was seen
            shapes.push_back({.x0 = last[0] - 1.6F, .y0 = last[1] - 1.6F, .x1 = last[0] + 1.6F, .y1 = last[1] + 1.6F, .radius = 1.6F, .colour = LatentColours::newest});
        }
    };
    for (std::size_t index = 0; index < video.paths.size(); ++index) {
        drawn(video.paths, index, LatentColours::ofLast, LatentColours::predicted);
    }
    for (std::size_t index = 0; index < pickedPaths.size(); ++index) {
        drawn(pickedPaths, index, LatentColours::picked, pickedPredicted);
    }
    words(std::format("the mean token of each time, along the two directions that hold {:.0f} % and {:.0f} % of what those seen varied by", video.shares[0] * 100.0, video.shares[1] * 100.0), left,
          where.y + 4.0F, left + side, top - 2.0F, CaptionPlace::Foot);
    words(video.picked ? "blue: the times seen · amber: those predicted · green: the block picked, seen then predicted, about its own middle" : "blue: the times seen · amber: those predicted", left, top + side + 2.0F, left + side, where.y + where.height - 4.0F, CaptionPlace::Foot);
    if (layout.down > 0 && video.scored > 0) {
        // In the place of the blocks: by time ahead, what the prediction is away from what came, and what the two that learn
        // nothing are, from zero up at one scale.
        const float right = layout.mapLeft + layout.cell * static_cast<float>(video.across);
        const float down = layout.mapTop + layout.cell * static_cast<float>(layout.down) - 18.0F;
        double largest = 0.0;
        for (const AheadError& error : video.errors) {
            largest = std::max({largest, error.predicted, error.persistence, error.mean});
        }
        const float group = (right - layout.mapLeft) / static_cast<float>(video.errors.size());
        const float bar = 0.22F * group;
        for (std::size_t time = 0; time < video.errors.size(); ++time) {
            const AheadError& error = video.errors[time];
            const float start = layout.mapLeft + (static_cast<float>(time) + 0.17F) * group;
            const std::array<std::pair<double, std::uint32_t>, 3> bars{{{error.predicted, LatentColours::predicted}, {error.persistence, LatentColours::ofLast}, {error.mean, meanOfTheSeen}}};
            for (std::size_t which = 0; which < bars.size(); ++which) {
                const float x = start + static_cast<float>(which) * bar;
                const float high = largest > 0.0 ? static_cast<float>(bars[which].first / largest) * (down - layout.mapTop) : 0.0F;
                shapes.push_back({.x0 = x + 1.0F, .y0 = down - high, .x1 = x + bar - 1.0F, .y1 = down, .radius = 1.0F, .colour = bars[which].second});
            }
            words(std::format("+{} frames", (time + 1) * video.shape.ahead / video.errors.size() * video.shape.every), layout.mapLeft + static_cast<float>(time) * group, down + 2.0F,
                  layout.mapLeft + static_cast<float>(time + 1) * group, down + 18.0F, CaptionPlace::Foot);
        }
        shapes.push_back({.kind = Shape::Kind::Line, .x0 = layout.mapLeft, .y0 = down, .x1 = right, .y1 = down, .radius = 0.5F, .colour = LatentColours::frame});
        words(std::format("how far from what came, over {} clips · amber: predicted · blue: the last seen, again · grey: the mean of the seen", video.scored), layout.mapLeft, where.y + 4.0F, right,
              layout.mapTop - 2.0F, CaptionPlace::Foot);
    } else if (layout.down > 0) {
        float largest = 0.0F;
        for (const float value : video.blocks) {
            largest = std::max(largest, std::abs(value));
        }
        for (std::size_t block = 0; block < video.blocks.size(); ++block) {
            const float value = largest > 0.0F ? video.blocks[block] / largest : 0.0F;
            const float x = layout.mapLeft + static_cast<float>(block % video.across) * layout.cell;
            const float y = layout.mapTop + static_cast<float>(block / video.across) * layout.cell;
            shapes.push_back({.x0 = x + 0.5F, .y0 = y + 0.5F, .x1 = x + layout.cell - 0.5F, .y1 = y + layout.cell - 0.5F, .radius = 1.0F,
                              .colour = between(LatentColours::nothing, value >= 0.0F ? LatentColours::predicted : LatentColours::ofLast, std::abs(value))});
        }
        if (video.picked && *video.picked < video.blocks.size()) {
            const float x = layout.mapLeft + static_cast<float>(*video.picked % video.across) * layout.cell;
            const float y = layout.mapTop + static_cast<float>(*video.picked / video.across) * layout.cell;
            shapes.push_back({.x0 = x - 1.0F, .y0 = y - 1.0F, .x1 = x + layout.cell + 1.0F, .y1 = y + layout.cell + 1.0F, .radius = 2.0F, .outline = 2.0F, .colour = LatentColours::picked});
        }
        const float mapRight = layout.mapLeft + layout.cell * static_cast<float>(video.across);
        words(std::format("each block of the last time seen, along the direction that held {:.0f} % of what blocks varied by", video.blockShare * 100.0), layout.mapLeft, where.y + 4.0F, mapRight, layout.mapTop - 2.0F, CaptionPlace::Foot);
    }
    drawing.rows.emplace_back("Clip", std::format("{} frames of the session, one in {}, from number {} to {}, brought to {} x {}; the tokens of the {} that follow at that pace are predicted. {:.1f} s to compute: "
                                                  "the frames observed meanwhile are in no clip but the next, or in none{}",
                                                  video.shape.seen, video.shape.every, video.firstFrame, video.lastFrame, video.shape.side, video.shape.side, video.shape.ahead, video.seconds,
                                                  video.computing ? ". Another is being computed" : ""));
    drawing.rows.emplace_back("Directions", std::format("those along which the mean tokens of the times seen, of {} numbers each brought to a spread of 1, varied most over the first {} clips, fitted once and "
                                                        "kept; for the blocks, that along which those of the last of these clips varied most. What sets a prediction apart along any other direction is not drawn",
                                                        video.width, video.fitAfter));
    drawing.rows.emplace_back("Paths", std::format("the last {} clips, the newest brightest: blue, the times that were seen, the last marked; amber, those the model predicts from them", video.paths.size()));
    if (video.scoring) {
        std::string errors;
        for (std::size_t time = 0; time < video.errors.size(); ++time) {
            const AheadError& error = video.errors[time];
            errors += std::format("{}{} frames ahead: {:.3f} predicted, {:.3f} the last seen, {:.3f} the mean of the seen, nearer than both in {}", time == 0 ? "" : "; ",
                                  (time + 1) * video.shape.ahead / video.errors.size() * video.shape.every, error.predicted, error.persistence, error.mean, error.nearer);
        }
        drawing.rows.emplace_back("Error", video.scored == 0 ? std::string{"no clip scored yet: the frames that follow have to come, and an encoder for them to be put together"}
                                                             : std::format("{}. Over {} clips, which may share frames: the mean magnitude of the differences with the tokens of what came, brought to a spread of 1. "
                                                                           "It is in the latent space of this model, not between images",
                                                                           errors, video.scored));
    }
    drawing.rows.emplace_back("Picked", video.picked ? std::format("the block of column {} and row {} of {} x {}, counted from 1: green, where its own token is at each time of the last clips, and paler where the model "
                                                                   "predicts it, about the middle of where it was seen, at the scale of the mean; pick it again to let it go",
                                                                   *video.picked % video.across + 1, *video.picked / video.across + 1, video.across, video.across)
                                                     : std::string{"no block: pick one in an image or among the squares, with the pointer"});
    drawing.rows.emplace_back("Cost", "while this view is open a clip is computed as soon as the one before is done, beside the session, which waits for none: the engine's figures of the session do not count it, "
                                      "and it shares the executor it runs on. Closed, it costs nothing but the memory of the model");
    return drawing;
}

} // namespace worldbolt::app
