// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: what the tokens of an image encoder hold (roadmap, W5), by the question asked of the
//       workshop's own predictors and of a video model: can the phase of the cavity's cycle be told
//       from them? A straight line is fitted from tokens to the phase, which the simulated source
//       knows, on some clips, and tried on clips of other tissue. An image encoder sees one image:
//       what one says is given apart from what two of them say, and each beside the pixels.
//
// A straight line is all that is fitted, as in worldbolt.app.latents: what it cannot read is not
// said to be absent from the tokens.

export module worldbolt.app.encoderphase;

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.models.vision;
import worldbolt.models.video;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.encoder;
import worldbolt.app.latents;

export namespace worldbolt::app {

/// The clips a line is fitted on and those it is tried on: each of a tissue of its own, whose cavity starts elsewhere in
/// its cycle. A clip is so many pairs of frames, one frame of the source in `every`: the pairs, and the pace, a video
/// model is asked about by default (worldbolt.app.videophase), so that the figures of the two can be read together.
struct EncoderPhaseConditions {
    std::size_t fitClips{60};
    std::size_t testClips{24};
    std::uint64_t fitSeed{1};
    std::uint64_t testSeed{1001};
    std::size_t pairs{4};
    std::size_t every{4};
    double ridge{0.1}; ///< What keeps the line from following noise, as for a video model.
};

struct EncoderPhaseMeasured {
    PhaseTold patches{};     ///< From the mean token of the patches of one image, for its phase.
    PhaseTold pixels{};      ///< From the mean patch of the same image.
    PhaseTold patchesOfTwo{}; ///< From the mean tokens of two images, one after the other, for the phase between them.
    PhaseTold imagesOfTwo{};  ///< From the tokens of the whole of the same two images.
    PhaseTold pixelsOfTwo{};
    std::size_t side{0};     ///< The square an image is brought to.
    std::size_t fitted{0};   ///< Rows a line was fitted on, for two images; twice as many for one.
    std::size_t tested{0};
};

/// Asks the tokens of an image encoder for the phase of the cavity's cycle, on clips of the simulated source. `config`
/// is its scene; the seed, the start of the cycle and the number of frames are those of each clip.
[[nodiscard]] Result<EncoderPhaseMeasured> measureEncoderPhase(compute::WeightsSource weights, VisionEncoderConfig encoding, const SimulatedUltrasoundConfig& config,
                                                               const EncoderPhaseConditions& conditions, const std::shared_ptr<const compute::Backend>& backend) {
    if (conditions.fitClips < 2 || conditions.testClips == 0 || conditions.pairs == 0 || conditions.every == 0) {
        return fail(ErrorCode::InvalidArgument, "a line is fitted on two clips at least, and tried on one, each of a pair of frames at least");
    }
    constexpr std::uint64_t largest = std::numeric_limits<std::uint64_t>::max();
    if (conditions.fitSeed > largest - conditions.fitClips || conditions.testSeed > largest - conditions.testClips ||
        (conditions.fitSeed < conditions.testSeed + conditions.testClips && conditions.testSeed < conditions.fitSeed + conditions.fitClips)) {
        return fail(ErrorCode::InvalidArgument, "the clips a line is tried on are not among those it is fitted on: their seeds overlap, or pass the largest there is");
    }
    const auto encoder = VisionEncoder::create(weights, encoding, backend);
    if (!encoder) {
        return std::unexpected(encoder.error());
    }
    const std::size_t patch = (*encoder)->patch();
    const std::size_t width = (*encoder)->width();
    const std::size_t patches = (*encoder)->patches();
    std::size_t across = 1;
    while (across * across < patches) {
        ++across;
    }
    if (across * across != patches) {
        return fail(ErrorCode::Unsupported, std::format("the {} patches of an image of this encoder are no square, which is what a frame is brought to", patches));
    }
    const std::size_t side = across * patch;
    // Five kinds of rows, those to fit apart from those to try.
    constexpr std::size_t kinds = 5;
    struct Rows {
        std::vector<std::vector<double>> rows;
        std::vector<double> phases;
    };
    std::array<std::array<Rows, kinds>, 2> all;
    const auto joined = [](std::vector<double> first, const std::vector<double>& second) {
        first.append_range(second);
        return first;
    };
    for (std::size_t clip = 0; clip < conditions.fitClips + conditions.testClips; ++clip) {
        const bool fitting = clip < conditions.fitClips;
        SimulatedUltrasoundConfig here = config;
        here.seed = fitting ? conditions.fitSeed + clip : conditions.testSeed + (clip - conditions.fitClips);
        here.cyclePhase = std::fmod(static_cast<double>(clip) * std::numbers::phi, 1.0); // spreads the starts evenly
        here.frameCount = (2 * conditions.pairs - 1) * conditions.every + 1;
        auto source = SimulatedUltrasoundSource::create(here);
        if (!source) {
            return std::unexpected(source.error());
        }
        const auto phaseAt = [&](double frame) { return 2.0 * std::numbers::pi * (here.cyclesPerSecond * frame / here.framesPerSecond + here.cyclePhase); };
        // What one image gives: its mean token, the token of the whole, its mean patch.
        struct Told {
            std::vector<double> patches;
            std::vector<double> image;
            std::vector<double> pixels;
        };
        std::optional<Told> before;
        auto& [ofPatches, ofPixels, ofTwoPatches, ofTwoImages, ofTwoPixels] = all[fitting ? 0 : 1];
        for (std::uint64_t index = 0; index < here.frameCount; ++index) {
            auto frame = (*source)->next();
            if (!frame) {
                return std::unexpected(frame.error());
            }
            if (index % conditions.every != 0) {
                continue;
            }
            // Brought to the encoder as a video of one frame is: the mean and the spread are those its publisher states too.
            const auto image = videoOf(std::span{&*frame, 1}, side);
            if (!image) {
                return std::unexpected(image.error());
            }
            const auto encoded = (*encoder)->encode(*image, side, side);
            if (!encoded) {
                return std::unexpected(encoded.error());
            }
            Told told{.patches = std::vector<double>(width, 0.0), .image = {}, .pixels = std::vector<double>(patch * patch, 0.0)};
            const auto tokens = *encoded->tokens.floats();
            for (std::size_t at = 0; at < patches; ++at) {
                for (std::size_t i = 0; i < width; ++i) {
                    told.patches[i] += static_cast<double>(tokens[(1 + at) * width + i]) / static_cast<double>(patches);
                }
            }
            told.image.assign_range(encoded->ofTheImage());
            for (std::size_t y = 0; y < side; ++y) { // the first channel: the three hold one grey
                for (std::size_t x = 0; x < side; ++x) {
                    told.pixels[(y % patch) * patch + x % patch] += static_cast<double>((*image)[y * side + x]) / static_cast<double>(patches);
                }
            }
            const auto at = static_cast<double>(index);
            ofPatches.rows.push_back(told.patches);
            ofPatches.phases.push_back(phaseAt(at));
            ofPixels.rows.push_back(told.pixels);
            ofPixels.phases.push_back(phaseAt(at));
            if (!before) {
                before = std::move(told);
                continue;
            }
            const double between = phaseAt(at - static_cast<double>(conditions.every) / 2.0);
            ofTwoPatches.rows.push_back(joined(std::move(before->patches), told.patches));
            ofTwoImages.rows.push_back(joined(std::move(before->image), told.image));
            ofTwoPixels.rows.push_back(joined(std::move(before->pixels), told.pixels));
            for (Rows* rows : {&ofTwoPatches, &ofTwoImages, &ofTwoPixels}) {
                rows->phases.push_back(between);
            }
            before.reset();
        }
    }
    EncoderPhaseMeasured measured{.side = side, .fitted = all[0][2].rows.size(), .tested = all[1][2].rows.size()};
    const std::array<PhaseTold*, kinds> told{&measured.patches, &measured.pixels, &measured.patchesOfTwo, &measured.imagesOfTwo, &measured.pixelsOfTwo};
    for (std::size_t kind = 0; kind < kinds; ++kind) {
        const auto probe = AngleProbe::fit(all[0][kind].rows, all[0][kind].phases, conditions.ridge);
        if (!probe) {
            return std::unexpected(probe.error());
        }
        const Rows& tried = all[1][kind];
        for (std::size_t row = 0; row < tried.rows.size(); ++row) {
            told[kind]->degrees += degreesApart(probe->told(tried.rows[row]), tried.phases[row]) / static_cast<double>(tried.rows.size());
        }
        told[kind]->features = tried.rows.front().size();
    }
    return measured;
}

/// What the tokens tell of the phase, as the lines a report prints.
[[nodiscard]] std::string describeEncoderPhase(const EncoderPhaseMeasured& measured, const EncoderPhaseConditions& conditions, double framesPerSecond) {
    std::string text = std::format("clips       of {} pairs of frames, one frame in {} of the source, {:.2f} s from one to the next, brought to {} x {}\n", conditions.pairs, conditions.every,
                                   static_cast<double>(conditions.every) / framesPerSecond, measured.side, measured.side);
    text += std::format("phase       of the cavity's cycle, told by a straight line fitted on {} clips and tried on {} others, of other tissue: {} pairs and {}\n", conditions.fitClips,
                        conditions.testClips, measured.fitted, measured.tested);
    text += "            how far what the line tells is from the phase, on average; a line that tells nothing is 90 degrees away\n";
    const auto line = [&](std::string_view what, const PhaseTold& told) { text += std::format("            {:<52} {:.1f} degrees, from {} numbers\n", what, told.degrees, told.features); };
    line("the mean token of the patches of one image", measured.patches);
    line("the mean patch of the same image, its pixels", measured.pixels);
    line("the mean tokens of two images", measured.patchesOfTwo);
    line("the tokens of the whole of the same two images", measured.imagesOfTwo);
    line("the mean patches of the same two images", measured.pixelsOfTwo);
    text += "            one image says how large the cavity is, and not whether it grows: the phase needs two\n";
    return text;
}

/// Reads the weights of an image encoder and asks its tokens for the phase, on clips of the simulated source of the options.
[[nodiscard]] Result<std::string> encoderPhaseReport(const Options& options) {
    const auto weights = EncoderWeights::read(options.encoderInfo, options.encoderByParts ? std::optional{options.lane} : std::nullopt);
    if (!weights) {
        return std::unexpected(weights.error());
    }
    const auto terms = weights->describeTheirTerms();
    const auto config = simulatedConfig(options);
    const auto backend = makeBackend(options.backend, options.adapter);
    if (!terms || !config || !backend) {
        return std::unexpected(!terms ? terms.error() : !config ? config.error() : backend.error());
    }
    if (encodesVideos(weights->source())) {
        return fail(ErrorCode::Unsupported, std::format("'{}' holds a video encoder: --video-ahead with --video-phase asks it", options.encoderInfo.string()));
    }
    const EncoderPhaseConditions conditions{.fitClips = options.encoderPhase->first, .testClips = options.encoderPhase->second};
    const auto measured = measureEncoderPhase(weights->source(), {.heads = options.encoderHeads}, *config, conditions, *backend);
    if (!measured) {
        return std::unexpected(measured.error());
    }
    return std::format("encoder     {}\nweights sha256 {}\n{}\nit is       an image encoder: it predicts nothing, and is no world model\ncomputed    by {}\ndata        simulated: {}\n",
                       options.encoderInfo.string(), weights->sha256(), *terms, namedInAReport(**backend), describeScene(*config)) +
           describeEncoderPhase(*measured, conditions, config->framesPerSecond) + weights->describeReading();
}

} // namespace worldbolt::app
