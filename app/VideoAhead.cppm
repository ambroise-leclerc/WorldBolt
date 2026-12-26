// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: how near a video model of the latent space comes to what follows (roadmap, W4). Some frames
//       of a source are encoded alone; the tokens of the frames that follow are predicted from
//       them; then those frames are looked at, encoded with the others, and the prediction is
//       scored against their tokens, beside predictors that learn nothing.
//
// What is compared are tokens, not images: an error here is in the units of the model's own latent
// space. It says whether this model predicts better than one that learns nothing in that space,
// and nothing of another model, nor of what the frames show.

export module worldbolt.app.videoahead;

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.terms;
import worldbolt.models.video;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.encoder;

export namespace worldbolt::app {

/// What a clip is: the frames the model is given, those it is asked for, and how the frames of a
/// source are taken, one in `every`.
struct ClipShape {
    std::size_t seen{8};
    std::size_t ahead{8};
    std::size_t every{4};
    std::size_t side{256}; ///< Of the frames once brought to the size the model is given, in pixels.
};

/// The errors at one time ahead, over the clips: the mean of the magnitudes of the differences between the tokens that
/// were given for it and those of the frames that came, each of these brought to a mean of 0 and a spread of 1 as the
/// publisher of the model does to score it in training.
struct AheadError {
    double predicted{0.0};
    double persistence{0.0}; ///< Of the tokens of the last time that was seen, given again.
    double mean{0.0};        ///< Of the mean, place by place, of the tokens of every time that was seen.
    std::size_t nearer{0};   ///< The clips where the model was nearer than both.
};

struct VideoAheadMeasured {
    std::vector<AheadError> ahead; ///< By time ahead, the first that follows first.
    std::size_t clips{0};
    std::size_t framesTogether{0}; ///< The frames of a time.
    double seconds{0.0};           ///< What it all took to compute, for one clip.
};

/// A row brought to a mean of 0 and a spread of 1, as the publisher's code does with the tokens a prediction is compared
/// with: what it adds to the variance is that of its framework.
void normaliseRow(std::span<const float> row, std::vector<double>& into) {
    into.assign(row.begin(), row.end());
    const auto count = static_cast<double>(row.size());
    const double mean = std::accumulate(into.begin(), into.end(), 0.0) / count;
    double variance = 0.0;
    for (const double value : into) {
        variance += (value - mean) * (value - mean) / count;
    }
    const double spread = std::sqrt(variance + 1e-5);
    for (double& value : into) {
        value = (value - mean) / spread;
    }
}

/// The errors of one clip by time ahead: `given` are the tokens of every time that was seen, `guessed` those predicted,
/// `follows` those of the times that came, each time of `each` tokens of `width` numbers. Fails when they are not all numbers.
[[nodiscard]] Result<std::vector<AheadError>> errorsOf(std::span<const float> given, std::span<const float> guessed, std::span<const float> follows, std::size_t each, std::size_t width) {
    const std::size_t timesSeen = given.size() / (each * width);
    std::vector<AheadError> errors(follows.size() / (each * width));
    std::vector<double> target;
    std::vector<double> last;
    std::vector<double> one;
    std::vector<double> mean;
    for (std::size_t time = 0; time < errors.size(); ++time) {
        AheadError& here = errors[time];
        const double share = 1.0 / static_cast<double>(each * width);
        for (std::size_t place = 0; place < each; ++place) {
            const std::size_t at = (time * each + place) * width;
            normaliseRow(follows.subspan(at, width), target);
            normaliseRow(given.subspan(((timesSeen - 1) * each + place) * width, width), last);
            mean.assign(width, 0.0);
            for (std::size_t past = 0; past < timesSeen; ++past) {
                normaliseRow(given.subspan((past * each + place) * width, width), one);
                for (std::size_t i = 0; i < width; ++i) {
                    mean[i] += one[i] / static_cast<double>(timesSeen);
                }
            }
            for (std::size_t i = 0; i < width; ++i) {
                here.predicted += std::abs(static_cast<double>(guessed[at + i]) - target[i]) * share;
                here.persistence += std::abs(last[i] - target[i]) * share;
                here.mean += std::abs(mean[i] - target[i]) * share;
            }
        }
        if (!std::isfinite(here.predicted) || !std::isfinite(here.persistence)) {
            return fail(ErrorCode::Unsupported, "the tokens of a clip are not all numbers");
        }
        here.nearer = here.predicted < here.persistence && here.predicted < here.mean ? 1U : 0U;
    }
    return errors;
}

/// The predictor of the tokens that follow what `seeing` encodes, for a clip of `shape`. Fails with InvalidArgument when
/// the frames ahead are no whole number of times.
[[nodiscard]] Result<std::unique_ptr<VideoPredictor>> predictorOf(compute::WeightsSource weights, VideoPredictorConfig config, const VideoEncoder& seeing, const ClipShape& shape,
                                                                  const std::shared_ptr<const compute::Backend>& backend) {
    const std::size_t together = seeing.framesTogether();
    if (shape.ahead == 0 || shape.ahead % together != 0) {
        return fail(ErrorCode::InvalidArgument, std::format("{} frames ahead are no whole number of times of {} frames", shape.ahead, together));
    }
    const std::size_t across = shape.side / seeing.patch();
    return VideoPredictor::create(weights, config, placesOf(shape.seen / together, across, across), placesOf(shape.ahead / together, across, across, shape.seen / together), backend);
}

/// Scores a video model on clips, each of `shape.seen` + `shape.ahead` frames in their order. Of each clip the frames that
/// were seen are encoded alone and the prediction is made before the frames that follow are given to anything.
/// Fails with InvalidArgument when there is no clip or one has another number of frames, and with what the model says
/// when it cannot be assembled for that shape.
[[nodiscard]] Result<VideoAheadMeasured> measureVideoAhead(compute::WeightsSource weights, VideoEncoderConfig encoding, VideoPredictorConfig predicting, const ClipShape& shape,
                                                           std::span<const std::vector<Frame>> clips, const std::shared_ptr<const compute::Backend>& backend) {
    if (clips.empty() || std::ranges::any_of(clips, [&](const auto& clip) { return clip.size() != shape.seen + shape.ahead; })) {
        return fail(ErrorCode::InvalidArgument, std::format("a video model is scored on clips of {} frames", shape.seen + shape.ahead));
    }
    const auto seeing = VideoEncoder::create(weights, encoding, {.frames = shape.seen, .width = shape.side, .height = shape.side}, backend);
    if (!seeing) {
        return std::unexpected(seeing.error());
    }
    const std::size_t together = (*seeing)->framesTogether();
    if (shape.ahead == 0 || shape.ahead % together != 0) {
        return fail(ErrorCode::InvalidArgument, std::format("{} frames ahead are no whole number of times of {} frames", shape.ahead, together));
    }
    const auto looking = VideoEncoder::create(weights, encoding, {.frames = shape.seen + shape.ahead, .width = shape.side, .height = shape.side}, backend);
    if (!looking) {
        return std::unexpected(looking.error());
    }
    const std::size_t across = shape.side / (*seeing)->patch();
    const std::size_t each = across * across; // tokens of one time
    const std::size_t timesSeen = shape.seen / together;
    const std::size_t timesAhead = shape.ahead / together;
    const auto predictor = predictorOf(weights, predicting, **seeing, shape, backend);
    if (!predictor) {
        return std::unexpected(predictor.error());
    }
    const std::size_t width = (*seeing)->width();
    VideoAheadMeasured measured{.ahead = std::vector<AheadError>(timesAhead), .clips = clips.size(), .framesTogether = together};
    const auto began = std::chrono::steady_clock::now();
    for (const std::vector<Frame>& clip : clips) {
        const auto before = videoOf(std::span{clip}.first(shape.seen), shape.side);
        if (!before) {
            return std::unexpected(before.error());
        }
        const auto seen = (*seeing)->encode(*before);
        if (!seen) {
            return std::unexpected(seen.error());
        }
        const auto predicted = (*predictor)->predict(seen->tokens);
        if (!predicted) {
            return std::unexpected(predicted.error());
        }
        // Only now is what follows looked at.
        const auto whole = videoOf(clip, shape.side);
        if (!whole) {
            return std::unexpected(whole.error());
        }
        const auto came = (*looking)->encode(*whole);
        if (!came) {
            return std::unexpected(came.error());
        }
        const auto given = *seen->tokens.floats();
        const auto guessed = *predicted->floats();
        const auto follows = came->tokens.floats()->subspan(timesSeen * each * width);
        const auto errors = errorsOf(given, guessed, follows, each, width);
        if (!errors) {
            return std::unexpected(errors.error());
        }
        for (std::size_t time = 0; time < timesAhead; ++time) {
            const AheadError& here = (*errors)[time];
            AheadError& sum = measured.ahead[time];
            const auto count = static_cast<double>(clips.size());
            sum.predicted += here.predicted / count;
            sum.persistence += here.persistence / count;
            sum.mean += here.mean / count;
            sum.nearer += here.nearer;
        }
    }
    measured.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count() / static_cast<double>(clips.size());
    return measured;
}

/// The clips of a source, one after the other: one frame in `every` is kept. Fails with EndOfStream when the source ends
/// before the last one is whole.
[[nodiscard]] Result<std::vector<std::vector<Frame>>> clipsOf(Source& source, const ClipShape& shape, std::size_t count) {
    std::vector<std::vector<Frame>> clips(count);
    std::uint64_t index = 0;
    for (std::size_t clip = 0; clip < count; ++clip) {
        while (clips[clip].size() < shape.seen + shape.ahead) {
            auto frame = source.next();
            if (!frame) {
                return frame.error().code == ErrorCode::EndOfStream
                           ? fail(ErrorCode::EndOfStream, std::format("the source ends after {} frames, before {} clips of {} frames, one in {}, are whole", index, count, shape.seen + shape.ahead, shape.every))
                           : std::unexpected(frame.error());
            }
            if (index++ % shape.every == 0) {
                clips[clip].push_back(std::move(*frame));
            }
        }
    }
    return clips;
}

/// What the score of a video model says, as the lines a report prints.
[[nodiscard]] std::string describeVideoAhead(const VideoAheadMeasured& measured, const ClipShape& shape, double framesPerSecond) {
    std::string text = std::format("clips       {} of {} frames, one frame in {} of the source, brought to {} x {}: {} seen, {} to predict\n", measured.clips, shape.seen + shape.ahead, shape.every,
                                   shape.side, shape.side, shape.seen, shape.ahead);
    text += "error       mean magnitude of the differences between tokens, those of the frames that came brought to a spread of 1:\n"
            "            in the model's own latent space, not between images, and not to be compared with that of another model\n";
    text += "            ahead        predicted  last seen, again  mean of what was seen  nearer than both\n";
    for (std::size_t time = 0; time < measured.ahead.size(); ++time) {
        const AheadError& here = measured.ahead[time];
        const double frames = static_cast<double>((time + 1) * measured.framesTogether * shape.every);
        const std::string when = framesPerSecond > 0.0 ? std::format("{:.2f} s", frames / framesPerSecond) : std::format("{:.0f} frames", frames);
        text += std::format("            {:<12} {:<10.4f} {:<17.4f} {:<22.4f} {} of {}\n", when, here.predicted, here.persistence, here.mean, here.nearer, measured.clips);
    }
    text += std::format("            what was seen was encoded alone, and predicted from, before the rest was looked at; {:.2f} s for a clip\n", measured.seconds);
    return text;
}

/// Reads the weights of a video model, takes clips of the source the options name and scores the model on them.
[[nodiscard]] Result<std::string> videoAheadReport(const Options& options) {
    const auto weights = EncoderWeights::read(options.videoAhead, options.encoderByParts ? std::optional{options.lane} : std::nullopt);
    if (!weights) {
        return std::unexpected(weights.error());
    }
    const auto terms = termsOf(weights->metadata());
    if (!terms) {
        return std::unexpected(terms.error());
    }
    if (!encodesVideos(weights->source())) {
        return fail(ErrorCode::Unsupported, std::format("'{}' holds no video encoder", options.videoAhead.string()));
    }
    auto scene = makeScene(options);
    if (!scene) {
        return std::unexpected(scene.error());
    }
    const StreamDescription stream = scene->source->description();
    const auto dataTerms = termsOf(stream.terms);
    if (!dataTerms) {
        return std::unexpected(dataTerms.error());
    }
    const ClipShape shape{.seen = options.videoClip[0], .ahead = options.videoClip[1], .every = options.videoClip[2]};
    const auto clips = clipsOf(*scene->source, shape, options.videoClips);
    if (!clips) {
        return std::unexpected(clips.error());
    }
    const auto backend = makeBackend(options.backend, options.adapter);
    if (!backend) {
        return std::unexpected(backend.error());
    }
    const auto measured = measureVideoAhead(weights->source(), {}, {}, shape, *clips, *backend);
    if (!measured) {
        return std::unexpected(measured.error());
    }
    std::string text = std::format("model       {}\nweights sha256 {}\n{}\n", options.videoAhead.string(), weights->sha256(), describeTerms(*terms));
    text += "it is       a video model of the latent space: what it predicts is no image\n";
    text += std::format("computed    by {}\n", namedInAReport(**backend));
    text += std::format("source      {} ({}x{}, {})\n", stream.name, stream.geometry.width, stream.geometry.height, toString(stream.modality));
    text += std::format("data        {}\n", stream.provenance == stream.origin ? std::string{toString(stream.origin)} : std::format("{}, {}", toString(stream.origin), toString(stream.provenance)));
    if (!stream.terms.empty()) {
        text += describeTerms(*dataTerms) + "\n";
    }
    return text + describeVideoAhead(*measured, shape, stream.framesPerSecond) + weights->describeReading();
}

} // namespace worldbolt::app
