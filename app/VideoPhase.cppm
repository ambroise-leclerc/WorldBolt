// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: what the latents of a video model hold (roadmap, W4 and T5), by the question asked of the
//       workshop's own predictors: can the phase of the cavity's cycle be told from them? A
//       straight line is fitted from tokens to the phase, which the simulated source knows, on some
//       clips, and tried on clips of other tissue. What it tells from the tokens of frames that were
//       seen, and from those predicted for frames that were not, is given beside what the same line
//       tells from the pixels.
//
// A straight line is all that is fitted, as in worldbolt.app.latents: what it cannot read is not
// said to be absent from the tokens.

export module worldbolt.app.videophase;

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.terms;
import worldbolt.models.video;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.encoder;
import worldbolt.app.latents;
import worldbolt.app.videoahead;

export namespace worldbolt::app {

/// The clips a line is fitted on and those it is tried on: each of a tissue of its own, whose cavity starts elsewhere in
/// its cycle.
struct VideoPhaseConditions {
    std::size_t fitClips{60};
    std::size_t testClips{30};
    std::uint64_t fitSeed{1};
    std::uint64_t testSeed{1001};
    /// What keeps the line from following noise: rows are fewer than the numbers of one, so that a line without it would
    /// go through every row it is fitted on.
    double ridge{0.1};
};

struct VideoPhaseMeasured {
    PhaseTold seen{};      ///< From the mean token of a time that was seen, for the phase in the middle of its frames.
    PhaseTold predicted{}; ///< From the mean of the tokens predicted for a time that was not, for the phase then.
    std::vector<double> predictedByTime{}; ///< The same line, in degrees, by time ahead.
    PhaseTold pixels{};    ///< From the mean patch of the frames of a time that was seen.
    std::size_t fitted{0}; ///< Rows a line was fitted on, for the tokens of what was seen.
    std::size_t tested{0};
};

/// Asks the tokens of a video model for the phase of the cavity's cycle, on clips of the simulated source. `config` is
/// its scene; the seed, the start of the cycle and the number of frames are those of each clip.
[[nodiscard]] Result<VideoPhaseMeasured> measureVideoPhase(compute::WeightsSource weights, VideoEncoderConfig encoding, VideoPredictorConfig predicting, const ClipShape& shape,
                                                           const SimulatedUltrasoundConfig& config, const VideoPhaseConditions& conditions,
                                                           const std::shared_ptr<const compute::Backend>& backend) {
    if (conditions.fitClips < 2 || conditions.testClips == 0) {
        return fail(ErrorCode::InvalidArgument, "a line is fitted on two clips at least, and tried on one");
    }
    constexpr std::uint64_t largest = std::numeric_limits<std::uint64_t>::max();
    if (conditions.fitSeed > largest - conditions.fitClips || conditions.testSeed > largest - conditions.testClips ||
        (conditions.fitSeed < conditions.testSeed + conditions.testClips && conditions.testSeed < conditions.fitSeed + conditions.fitClips)) {
        return fail(ErrorCode::InvalidArgument, "the clips a line is tried on are not among those it is fitted on: their seeds overlap, or pass the largest there is");
    }
    const auto encoder = VideoEncoder::create(weights, encoding, {.frames = shape.seen, .width = shape.side, .height = shape.side}, backend);
    if (!encoder) {
        return std::unexpected(encoder.error());
    }
    const std::size_t together = (*encoder)->framesTogether();
    const std::size_t patch = (*encoder)->patch();
    if (shape.ahead == 0 || shape.ahead % together != 0) {
        return fail(ErrorCode::InvalidArgument, std::format("{} frames ahead are no whole number of times of {} frames", shape.ahead, together));
    }
    const std::size_t across = shape.side / patch;
    const std::size_t timesSeen = shape.seen / together;
    const std::size_t timesAhead = shape.ahead / together;
    const auto predictor = VideoPredictor::create(weights, predicting, placesOf(timesSeen, across, across), placesOf(timesAhead, across, across, timesSeen), backend);
    if (!predictor) {
        return std::unexpected(predictor.error());
    }
    // Three kinds of rows, those to fit apart from those to try. A row of a kind is of one time of one clip.
    constexpr std::size_t kinds = 3;
    struct Rows {
        std::vector<std::vector<double>> rows;
        std::vector<double> phases;
    };
    std::array<std::array<Rows, kinds>, 2> all;
    const std::size_t each = across * across;
    const auto meanToken = [&](std::span<const float> tokens, std::size_t time) {
        const std::size_t width = (*encoder)->width();
        std::vector<double> mean(width, 0.0);
        for (std::size_t place = 0; place < each; ++place) {
            for (std::size_t i = 0; i < width; ++i) {
                mean[i] += static_cast<double>(tokens[(time * each + place) * width + i]) / static_cast<double>(each);
            }
        }
        return mean;
    };
    // The phase in the middle of the frames of a time, the first of the clip being the first of the source.
    const auto phaseAt = [&](const SimulatedUltrasoundConfig& of, std::size_t time) {
        const double frame = (static_cast<double>(time * together) + static_cast<double>(together - 1) / 2.0) * static_cast<double>(shape.every);
        return 2.0 * std::numbers::pi * (of.cyclesPerSecond * frame / of.framesPerSecond + of.cyclePhase);
    };
    for (std::size_t clip = 0; clip < conditions.fitClips + conditions.testClips; ++clip) {
        const bool fitting = clip < conditions.fitClips;
        SimulatedUltrasoundConfig here = config;
        here.seed = fitting ? conditions.fitSeed + clip : conditions.testSeed + (clip - conditions.fitClips);
        here.cyclePhase = std::fmod(static_cast<double>(clip) * std::numbers::phi, 1.0); // spreads the starts evenly
        here.frameCount = (shape.seen - 1) * shape.every + 1;
        auto source = SimulatedUltrasoundSource::create(here);
        if (!source) {
            return std::unexpected(source.error());
        }
        // Only what is seen is rendered: what is predicted is asked for its phase, which is known without its frames.
        std::vector<Frame> frames;
        for (std::uint64_t index = 0; index < here.frameCount; ++index) {
            auto frame = (*source)->next();
            if (!frame) {
                return std::unexpected(frame.error());
            }
            if (index % shape.every == 0) {
                frames.push_back(std::move(*frame));
            }
        }
        const auto video = videoOf(frames, shape.side);
        if (!video) {
            return std::unexpected(video.error());
        }
        const auto seen = (*encoder)->encode(*video);
        if (!seen) {
            return std::unexpected(seen.error());
        }
        const auto predicted = (*predictor)->predict(seen->tokens);
        if (!predicted) {
            return std::unexpected(predicted.error());
        }
        auto& [ofSeen, ofPredicted, ofPixels] = all[fitting ? 0 : 1];
        const std::size_t plane = shape.side * shape.side;
        for (std::size_t time = 0; time < timesSeen; ++time) {
            ofSeen.rows.push_back(meanToken(*seen->tokens.floats(), time));
            ofSeen.phases.push_back(phaseAt(here, time));
            // The same pixels the tokens are made from, their first channel: the three hold one grey.
            std::vector<double> mean(together * patch * patch, 0.0);
            for (std::size_t frame = 0; frame < together; ++frame) {
                const std::size_t first = (time * together + frame) * VideoEncoder::channels * plane;
                for (std::size_t y = 0; y < shape.side; ++y) {
                    for (std::size_t x = 0; x < shape.side; ++x) {
                        mean[(frame * patch + y % patch) * patch + x % patch] += static_cast<double>((*video)[first + y * shape.side + x]) / static_cast<double>(each);
                    }
                }
            }
            ofPixels.rows.push_back(std::move(mean));
            ofPixels.phases.push_back(phaseAt(here, time));
        }
        for (std::size_t time = 0; time < timesAhead; ++time) {
            ofPredicted.rows.push_back(meanToken(*predicted->floats(), time));
            ofPredicted.phases.push_back(phaseAt(here, timesSeen + time));
        }
    }
    VideoPhaseMeasured measured{.predictedByTime = std::vector<double>(timesAhead, 0.0), .fitted = all[0][0].rows.size(), .tested = all[1][0].rows.size()};
    const std::array<PhaseTold*, kinds> told{&measured.seen, &measured.predicted, &measured.pixels};
    for (std::size_t kind = 0; kind < kinds; ++kind) {
        const auto probe = AngleProbe::fit(all[0][kind].rows, all[0][kind].phases, conditions.ridge);
        if (!probe) {
            return std::unexpected(probe.error());
        }
        const Rows& tried = all[1][kind];
        for (std::size_t row = 0; row < tried.rows.size(); ++row) {
            const double apart = degreesApart(probe->told(tried.rows[row]), tried.phases[row]);
            told[kind]->degrees += apart / static_cast<double>(tried.rows.size());
            if (kind == 1) {
                measured.predictedByTime[row % timesAhead] += apart / static_cast<double>(conditions.testClips);
            }
        }
        told[kind]->features = tried.rows.front().size();
    }
    return measured;
}

/// What the tokens tell of the phase, as the lines a report prints.
[[nodiscard]] std::string describeVideoPhase(const VideoPhaseMeasured& measured, const ClipShape& shape, const VideoPhaseConditions& conditions, double framesPerSecond) {
    std::string text = std::format("clips       of {} frames that are seen, one frame in {} of the source, brought to {} x {}; {} more are predicted\n", shape.seen, shape.every, shape.side, shape.side, shape.ahead);
    text += std::format("phase       of the cavity's cycle, told by a straight line fitted on {} clips and tried on {} others, of other tissue: {} rows and {}\n", conditions.fitClips, conditions.testClips,
                        measured.fitted, measured.tested);
    text += "            how far what the line tells is from the phase, on average; a line that tells nothing is 90 degrees away\n";
    text += std::format("            {:<52} {:.1f} degrees, from {} numbers\n", "the mean token of a time that was seen", measured.seen.degrees, measured.seen.features);
    text += std::format("            {:<52} {:.1f} degrees, from {} numbers\n", "the mean patch of the same frames, their pixels", measured.pixels.degrees, measured.pixels.features);
    text += std::format("            {:<52} {:.1f} degrees, from {} numbers\n", "the mean token predicted for a time to come", measured.predicted.degrees, measured.predicted.features);
    const std::size_t together = shape.ahead / measured.predictedByTime.size();
    for (std::size_t time = 0; time < measured.predictedByTime.size(); ++time) {
        text += std::format("              {:.2f} s ahead: {:.1f} degrees\n", static_cast<double>((time + 1) * together * shape.every) / framesPerSecond, measured.predictedByTime[time]);
    }
    text += "            the cavity has one pace in every clip: the phase to come follows from the phase that was seen\n";
    return text;
}

/// Reads the weights of a video model and asks its tokens for the phase, on clips of the simulated source of the options.
[[nodiscard]] Result<std::string> videoPhaseReport(const Options& options) {
    const auto weights = EncoderWeights::read(options.videoAhead, options.encoderByParts ? std::optional{options.lane} : std::nullopt);
    if (!weights) {
        return std::unexpected(weights.error());
    }
    const auto terms = termsOf(weights->metadata());
    const auto config = simulatedConfig(options);
    const auto backend = makeBackend(options.backend, options.adapter);
    if (!terms || !config || !backend) {
        return std::unexpected(!terms ? terms.error() : !config ? config.error() : backend.error());
    }
    if (!encodesVideos(weights->source())) {
        return fail(ErrorCode::Unsupported, std::format("'{}' holds no video encoder", options.videoAhead.string()));
    }
    const ClipShape shape{.seen = options.videoClip[0], .ahead = options.videoClip[1], .every = options.videoClip[2]};
    const VideoPhaseConditions conditions{.fitClips = options.videoPhase->first, .testClips = options.videoPhase->second};
    const auto measured = measureVideoPhase(weights->source(), {}, {}, shape, *config, conditions, *backend);
    if (!measured) {
        return std::unexpected(measured.error());
    }
    return std::format("model       {}\nweights sha256 {}\n{}\nit is       a video model of the latent space: what it predicts is no image\ncomputed    by {}\ndata        simulated: {}\n",
                       options.videoAhead.string(), weights->sha256(), describeTerms(*terms), namedInAReport(**backend), describeScene(*config)) +
           describeVideoPhase(*measured, shape, conditions, config->framesPerSecond) + weights->describeReading();
}

} // namespace worldbolt::app
