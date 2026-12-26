// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop's trainer
// Role: what `worldbolt-train` does: it reads recordings, trains a patch predictor on them with
//       the workshop's own trainer (worldbolt.training, ADR-018), measures it on a recording kept
//       apart, and writes its weights as a new file with where they come from and one example
//       the engine has to reproduce (ADR-013). It never writes over a file: a new training is a
//       new version.

export module worldbolt.app.train;

import std;
import worldbolt.core;
import worldbolt.terms;
import worldbolt.recording;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.models.filter;
import worldbolt.compute.tensor;
import worldbolt.compute.sha256;
import worldbolt.compute.lanes;
import worldbolt.compute.safetensors;
import worldbolt.compute.backend;
import worldbolt.compute.half;
import worldbolt.robot;
import worldbolt.training;
import worldbolt.app.loop;
import worldbolt.app.latents;
import worldbolt.app.errorplaces;
import worldbolt.app.options;
import worldbolt.app.run;

export namespace worldbolt::app {

/// What the command line of the trainer asks for.
struct TrainOptions {
    std::vector<std::filesystem::path> recordings; ///< To learn from.
    std::filesystem::path validation;              ///< Kept apart: what the model is measured on.
    std::filesystem::path output;                  ///< The weights file to write. It must not exist.
    std::uint64_t steps{6000};
    std::size_t batch{16};
    std::uint64_t seed{1};
    bool actions{false};      ///< Train the model that is told the motion of the probe.
    bool fromFilter{false};   ///< The model starts from a filter fitted on the recordings, not from the last frame.
    std::size_t margin{0};    ///< The pixels the encoder of the model sees on each side of a patch.
    std::size_t latent{training::Shape{}.latent}; ///< The numbers of a latent. The hidden layers are as many times wider as it is.
    unsigned threads{0};      ///< 0: as many as the machine has.
    std::uint64_t report{1000}; ///< Measure on the validation recording every so many steps.
    /// Judge each candidate of a training as a guide of the simulated arm, and choose on both the
    /// image error and that (roadmap, T4).
    bool loop{false};
    /// Recordings none of the training is on, of scenes it does not see: the weights written are
    /// those of the candidate that does best on them, against the best persistence of each.
    std::vector<std::filesystem::path> chooseOn;
    /// Keep each candidate of a training as a weights file of its own, beside the one the training
    /// writes at its end: the weights as they were at each step they were measured at.
    bool keepCandidates{false};
    /// Weights files to judge as guides of the simulated arm, instead of training.
    std::vector<std::filesystem::path> judge;
    std::size_t loopRuns{8};        ///< Runs of the arm a model is judged on, one a seed.
    std::uint64_t loopSeed{101};    ///< The seed of the first of them.
    std::uint64_t loopFrames{240};  ///< Frames in a run.
    /// Weights files to score on recordings none of them learned from, instead of training, and
    /// those recordings.
    std::vector<std::filesystem::path> score;
    std::vector<std::filesystem::path> scoreOn;
    /// With `--score` or `--judge`: each weights file is also computed with every tensor kept in
    /// 16-bit floats, and the two are compared (roadmap, E4).
    bool half{false};
    /// With `--score`: each weights file is also scored told nothing of the motion the recordings tell.
    bool untold{false};
    /// The weights and recordings of `score` and `scoreOn` are asked where the error is, instead of how much it is.
    bool where{false};
    /// With `--judge`: each guide is also judged looking so many frames further than the one being
    /// acquired, against itself looking at that frame (ADR-007). Empty: none.
    std::vector<std::uint32_t> anticipate;
    Anticipation anticipateBy{Anticipation::GoesOn}; ///< And how.
    bool goOnUnseen{false};          ///< And whether it goes on while it finds no cavity.
    std::optional<TissueDrift> outOfPlane{}; ///< With `--judge`: how the tissue also drifts across the plane of the image.
    std::uint32_t commandDelay{0};   ///< With `--judge`: the frames a command takes to reach the arm.
    std::vector<TissueDrift> drifts; ///< With `--judge`: how the tissue drifts, one after the other. None: the drift of ADR-007.
    /// The frames ahead a prediction is trained on: 1, the next frame; more, the frames after it
    /// too, each predicted in the latent space from the latent predicted before it (roadmap, T5).
    std::size_t latentSteps{1};
    /// Weights files to measure several frames ahead, instead of training, the recordings to
    /// measure them on, and how many frames ahead.
    std::vector<std::filesystem::path> ahead;
    std::vector<std::filesystem::path> aheadOn;
    std::size_t horizon{4};
    /// Weights files whose latents are asked what they hold, instead of training.
    std::vector<std::filesystem::path> latents;
    /// With them: they are also asked under a probe that goes this far to each side, in metres, there and back in this
    /// many seconds.
    std::optional<std::pair<double, double>> latentsSweep;
    bool help{false};
};

constexpr std::string_view trainUsage =
    "Usage: worldbolt-train RECORDING... --validation FILE --output FILE [options]\n"
    "\n"
    "Trains a patch predictor on recordings made by `worldbolt --record`, with the workshop's own\n"
    "trainer, and writes its weights as a new safetensors file.\n"
    "\n"
    "  --validation FILE   a recording kept out of the training: what the model is measured on\n"
    "  --output FILE       the weights file to write; a file that exists is never written over\n"
    "  --actions           train the model that is told how the probe moved: recordings that carry\n"
    "                      actions tell it, the others are taken as a probe that did not move\n"
    "  --margin N          with --actions: train the model whose encoder also sees N pixels on each\n"
    "                      side of a patch, 1 to 8 (default: none, the patch alone)\n"
    "  --from-filter       with --actions: the model starts from a weighted sum of the pixels around\n"
    "                      each pixel in the last two frames, fitted on the recordings and written\n"
    "                      with its weights, and learns what is left; without it, from the last frame\n"
    "  --latent N          the numbers a patch is encoded in, a multiple of 32 up to 512 (default:\n"
    "                      64); the hidden layers are as many times wider or narrower\n"
    "  --steps N           steps of the training (default: 6000)\n"
    "  --latent-steps N    train the prediction N frames ahead: the frames after the next are each\n"
    "                      predicted in the latent space from the latent predicted before it, where\n"
    "                      the probe does not move after the next frame (default: 1, the next frame,\n"
    "                      the only one with --from-filter)\n"
    "  --batch N           samples in a step (default: 16)\n"
    "  --seed N            what the training starts from and draws its samples with (default: 1)\n"
    "  --threads N         threads to compute with (default: those of the machine); the weights\n"
    "                      are the same for any number\n"
    "  --report N          measure on the validation recording every N steps (default: 1000)\n"
    "  --loop              at each of those steps, also have the candidate guide the simulated arm,\n"
    "                      and write the weights of the step that guided best among those whose\n"
    "                      error on the validation recording is below both persistences. The\n"
    "                      candidates are compared on seeds kept apart from those the chosen one is\n"
    "                      then judged on. Needs a build with the simulator of the arm\n"
    "  --choose-on FILE    a recording of a scene the training does not see, as many times as there\n"
    "                      are: at each of those steps the candidate is also measured on them, and the\n"
    "                      weights written are those of the step whose error is the smallest part of\n"
    "                      the best persistence, on average over them, among those whose error on the\n"
    "                      validation recording is below both persistences. Not with --loop, which is\n"
    "                      another rule\n"
    "  --candidates        keep the weights of each step they are measured at as a file of its own,\n"
    "                      OUTPUT-stepN beside OUTPUT, with what was measured of it: a candidate can\n"
    "                      then be chosen by hand. None is written over, and those kept before a\n"
    "                      training is stopped stay\n"
    "  --help              print this text\n"
    "\n"
    "       worldbolt-train --judge WEIGHTS... [--loop-runs N] [--loop-seed N] [--loop-frames N]\n"
    "\n"
    "Judges weights by what they are used for: each guides the simulated arm over tissue that\n"
    "drifts, beside the reference predictors, and what is printed is how far the cavity was from\n"
    "the centre of the frames. Nothing real is moved.\n"
    "\n"
    "  --judge             the files that follow are weights to judge, not recordings to learn from\n"
    "  --loop-runs N       runs of the arm for each guide, one a seed (default: 8)\n"
    "  --loop-seed N       the seed of the first run (default: 101)\n"
    "  --loop-frames N     frames in a run (default: 240)\n"
    "  --drift MM:SECONDS[:regular|resting|uneven]\n"
    "                      how the tissue drifts under the arm (default: 4:4), as worldbolt --help\n"
    "                      says; given several times, each guide is judged on each\n"
    "  --out-of-plane MM:SECONDS[:regular|resting|uneven]\n"
    "                      how it also drifts across the plane of the image, 50 mm at most, where the\n"
    "                      arm cannot follow (default: it stays in the plane)\n"
    "  --anticipate N      also judge each guide looking N frames further than the frame being\n"
    "                      acquired; once for each N\n"
    "  --anticipate-by moving|staying|tracking|learning\n"
    "                      how: in the frame predicted for a probe that goes on moving (default) or\n"
    "                      that stays, or along a line through where the cavity was over 8 frames,\n"
    "                      or by how it moved so far, learned as the frames come\n"
    "  --go-on-unseen      with --anticipate-by learning: while no cavity is found, the arm is commanded\n"
    "                      to where what was learned says it is\n"
    "  --command-delay N   each command reaches the arm N frames after it is given, 1 to 30\n"
    "                      (default: at once)\n"
    "\n"
    "       worldbolt-train --score WEIGHTS... --on RECORDING...\n"
    "\n"
    "Scores weights on recordings: the mean squared error of each on each recording, replayed with\n"
    "the actions it carries, beside those of persistence and of shifted persistence, and on how\n"
    "many recordings each is below both. The recordings are to be ones no training used.\n"
    "With --half, each weights file is also computed with every tensor kept in 16-bit floats.\n"
    "With --untold, each is also told nothing of how the probe moved, on the recordings that tell it.\n"
    "\n"
    "       worldbolt-train --where WEIGHTS... --on RECORDING...\n"
    "\n"
    "Says where the error of weights is: on the recordings, by how far a pixel is from the edge of\n"
    "the patch the model sees it in, and by how much the image changed around it, beside\n"
    "persistence and a filter fitted as the stream goes.\n"
    "\n"
    "       worldbolt-train --ahead WEIGHTS... --on RECORDING... [--horizon N]\n"
    "\n"
    "Measures weights several frames ahead, up to N (default: 4), on recordings: the mean\n"
    "squared error of the frame each predicts 1 to N frames ahead, carried in the latent space, and\n"
    "carried through its own predicted images, beside that of the last frame. Where the probe moves,\n"
    "weights that can be told are told how, and the last frame displaced as it moved is beside too.\n"
    "So is a filter fitted on the last frames as they come (--model recent), told no motion.\n"
    "\n"
    "       worldbolt-train --latents WEIGHTS... [--probe-sweep MM:SECONDS]\n"
    "\n"
    "Says what the latents of weights hold: whether the phase of the cavity's cycle can be told\n"
    "from them by a straight line, on runs of the simulated source the line was not fitted on,\n"
    "beside what the same line tells from the pixels. With --probe-sweep, also while the probe goes MM\n"
    "millimetres to each side and back in SECONDS, for a model told so and for the same told nothing.\n";

[[nodiscard]] Result<TrainOptions> parseTrainOptions(std::span<const std::string_view> arguments) {
    TrainOptions options;
    bool latentGiven = false;
    bool judging = false;
    bool asking = false;
    bool scoring = false;
    bool scoringOn = false;
    bool lookingAhead = false;
    bool horizonGiven = false;
    const auto number = [](std::string_view name, std::string_view text, std::uint64_t least) -> Result<std::uint64_t> {
        std::uint64_t value = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (error != std::errc{} || end != text.data() + text.size() || value < least) {
            return fail(ErrorCode::InvalidArgument, std::format("{} needs a whole number of {} at least, not '{}'", name, least, text));
        }
        return value;
    };
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const std::string_view argument = arguments[i];
        const auto value = [&]() -> Result<std::string_view> {
            if (i + 1 >= arguments.size()) {
                return fail(ErrorCode::InvalidArgument, std::format("{} needs a value", argument));
            }
            return arguments[++i];
        };
        if (argument == "--help") {
            options.help = true;
        } else if (argument == "--actions") {
            options.actions = true;
        } else if (argument == "--loop") {
            options.loop = true;
        } else if (argument == "--candidates") {
            options.keepCandidates = true;
        } else if (argument == "--half") {
            options.half = true;
        } else if (argument == "--untold") {
            options.untold = true;
        } else if (argument == "--judge") {
            judging = true;
        } else if (argument == "--latents") {
            asking = true;
        } else if (argument == "--score" || argument == "--where") {
            if (scoring && options.where != (argument == "--where")) {
                return fail(ErrorCode::InvalidArgument, "--score and --where are two questions: ask one");
            }
            scoring = true;
            options.where = argument == "--where";
            scoringOn = false;
        } else if (argument == "--ahead") {
            lookingAhead = true;
            scoringOn = false;
        } else if (argument == "--on") {
            scoringOn = true;
        } else if (argument == "--choose-on") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            options.chooseOn.emplace_back(*text);
        } else if (argument == "--validation" || argument == "--output") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            (argument == "--validation" ? options.validation : options.output) = *text;
        } else if (argument == "--probe-sweep") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            const auto separator = text->find(':');
            double millimetres = 0.0;
            double seconds = 0.0;
            const char* const end = text->data() + text->size();
            const bool parsed = separator != std::string_view::npos && std::from_chars(text->data(), text->data() + separator, millimetres).ptr == text->data() + separator &&
                                std::from_chars(text->data() + separator + 1, end, seconds).ptr == end;
            if (!parsed || !(millimetres > 0.0) || !(millimetres <= 1000.0) || !(seconds > 0.0) || !std::isfinite(seconds)) {
                return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a motion such as 5:4 (millimetres to each side, then seconds)", *text));
            }
            options.latentsSweep = std::pair{millimetres / 1000.0, seconds};
        } else if (argument == "--anticipate") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            const auto parsed = number(argument, *text, 1);
            if (!parsed) {
                return std::unexpected(parsed.error());
            }
            if (*parsed > 30) {
                return fail(ErrorCode::InvalidArgument, std::format("--anticipate is 30 frames at most, not {}", *parsed));
            }
            options.anticipate.push_back(static_cast<std::uint32_t>(*parsed));
        } else if (argument == "--out-of-plane") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            const auto drift = outOfPlaneNamed(*text);
            if (!drift) {
                return std::unexpected(drift.error());
            }
            options.outOfPlane = *drift;
        } else if (argument == "--command-delay") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            const auto parsed = number(argument, *text, 1);
            if (!parsed) {
                return std::unexpected(parsed.error());
            }
            if (*parsed > 30) {
                return fail(ErrorCode::InvalidArgument, std::format("--command-delay is 30 frames at most, not {}", *parsed));
            }
            options.commandDelay = static_cast<std::uint32_t>(*parsed);
        } else if (argument == "--drift") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            const auto drift = driftNamed(*text);
            if (!drift) {
                return std::unexpected(drift.error());
            }
            options.drifts.push_back(*drift);
        } else if (argument == "--anticipate-by") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            const auto by = anticipationNamed(*text);
            if (!by) {
                return std::unexpected(by.error());
            }
            options.anticipateBy = *by;
        } else if (argument == "--go-on-unseen") {
            options.goOnUnseen = true;
        } else if (argument == "--from-filter") {
            options.fromFilter = true;
        } else if (argument == "--latent") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            const auto parsed = number(argument, *text, 32);
            if (!parsed) {
                return std::unexpected(parsed.error());
            }
            if (*parsed > 512 || *parsed % 32 != 0) {
                return fail(ErrorCode::InvalidArgument, std::format("--latent is a multiple of 32, 512 at most, not {}", *parsed));
            }
            options.latent = static_cast<std::size_t>(*parsed);
            latentGiven = true;
        } else if (argument == "--margin") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            const auto parsed = number(argument, *text, 1);
            if (!parsed) {
                return std::unexpected(parsed.error());
            }
            if (*parsed > training::Shape{}.patch) {
                return fail(ErrorCode::InvalidArgument, std::format("--margin is {} pixels at most, the side of a patch, not {}", training::Shape{}.patch, *parsed));
            }
            options.margin = static_cast<std::size_t>(*parsed);
        } else if (argument == "--latent-steps" || argument == "--horizon") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            const auto parsed = number(argument, *text, 1);
            if (!parsed) {
                return std::unexpected(parsed.error());
            }
            if (*parsed > 16) {
                return fail(ErrorCode::InvalidArgument, std::format("{} is 16 frames ahead at most, not {}", argument, *parsed));
            }
            (argument == "--horizon" ? options.horizon : options.latentSteps) = static_cast<std::size_t>(*parsed);
            horizonGiven = horizonGiven || argument == "--horizon";
        } else if (argument == "--steps" || argument == "--batch" || argument == "--seed" || argument == "--threads" || argument == "--report" ||
                   argument == "--loop-runs" || argument == "--loop-seed" || argument == "--loop-frames") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            const auto parsed = number(argument, *text, argument == "--seed" || argument == "--threads" || argument == "--loop-seed" ? 0 : 1);
            if (!parsed) {
                return std::unexpected(parsed.error());
            }
            if (argument == "--steps") {
                options.steps = *parsed;
            } else if (argument == "--batch") {
                options.batch = static_cast<std::size_t>(*parsed);
            } else if (argument == "--seed") {
                options.seed = *parsed;
            } else if (argument == "--threads") {
                options.threads = static_cast<unsigned>(std::min<std::uint64_t>(*parsed, 1024));
            } else if (argument == "--loop-runs") {
                options.loopRuns = static_cast<std::size_t>(std::min<std::uint64_t>(*parsed, 4096));
            } else if (argument == "--loop-seed") {
                options.loopSeed = *parsed;
            } else if (argument == "--loop-frames") {
                options.loopFrames = *parsed;
            } else {
                options.report = *parsed;
            }
        } else if (argument.starts_with("--")) {
            return fail(ErrorCode::InvalidArgument, std::format("unknown option '{}'", argument));
        } else {
            (lookingAhead ? (scoringOn ? options.aheadOn : options.ahead)
             : scoringOn  ? options.scoreOn
             : scoring    ? options.score
             : asking     ? options.latents
             : judging    ? options.judge
                          : options.recordings)
                .emplace_back(argument);
        }
    }
    if (options.help) {
        return options;
    }
    if (options.where && (options.untold || options.half)) {
        return fail(ErrorCode::InvalidArgument, "--untold and --half are not used with --where");
    }
    if (options.untold && !scoring) {
        return fail(ErrorCode::InvalidArgument, "--untold is only used with --score");
    }
    if (options.half && !scoring && !judging) {
        return fail(ErrorCode::InvalidArgument, "--half is only used with --score or --judge");
    }
    if (options.latentsSweep && !asking) {
        return fail(ErrorCode::InvalidArgument, "--probe-sweep is only used with --latents: a training is told how the probe moves by its recordings");
    }
    if (!options.drifts.empty() && !judging) {
        return fail(ErrorCode::InvalidArgument, "--drift is only used with --judge");
    }
    if (options.outOfPlane && !judging) {
        return fail(ErrorCode::InvalidArgument, "--out-of-plane is only used with --judge");
    }
    if (options.commandDelay != 0 && !judging) {
        return fail(ErrorCode::InvalidArgument, "--command-delay is only used with --judge");
    }
    if (!options.anticipate.empty() && !judging) {
        return fail(ErrorCode::InvalidArgument, "--anticipate is only used with --judge");
    }
    if (options.goOnUnseen && (options.anticipate.empty() || options.anticipateBy != Anticipation::Learns)) {
        return fail(ErrorCode::InvalidArgument, "--go-on-unseen is only used with --anticipate N --anticipate-by learning");
    }
    if (options.anticipateBy != Anticipation::GoesOn && options.anticipate.empty()) {
        return fail(ErrorCode::InvalidArgument, "--anticipate-by is only used with --anticipate");
    }
    if (latentGiven && (lookingAhead || scoring || scoringOn || asking || judging)) {
        return fail(ErrorCode::InvalidArgument, "--latent is only used with a training: weights say their own sizes");
    }
    if (options.fromFilter && (!options.actions || lookingAhead || scoring || scoringOn || asking || judging)) {
        return fail(ErrorCode::InvalidArgument, "--from-filter is only used with a training with --actions: weights say what they start from");
    }
    if (options.margin != 0 && (!options.actions || lookingAhead || scoring || scoringOn || asking || judging)) {
        return fail(ErrorCode::InvalidArgument, "--margin is only used with a training with --actions: weights say their own margin");
    }
    if (options.keepCandidates && (lookingAhead || scoring || scoringOn || asking || judging)) {
        return fail(ErrorCode::InvalidArgument, "--candidates is only used with a training: it keeps the weights of the steps a training measures");
    }
    if (!options.chooseOn.empty() && (lookingAhead || scoring || scoringOn || asking || judging)) {
        return fail(ErrorCode::InvalidArgument, "--choose-on is only used with a training: it chooses among the weights of the steps a training measures");
    }
    if (!options.chooseOn.empty() && options.loop) {
        return fail(ErrorCode::InvalidArgument, "--choose-on and --loop are two rules to choose the weights of a training: give one");
    }
    if (lookingAhead) {
        if (options.ahead.empty() || options.aheadOn.empty() || scoring || asking || judging || !options.recordings.empty() || !options.validation.empty() ||
            !options.output.empty() || options.latentSteps != 1) {
            return fail(ErrorCode::InvalidArgument, "--ahead takes weights files, then --on and recordings, and nothing of a training, a scoring, a judging or the latents");
        }
        return options;
    }
    if (horizonGiven) {
        return fail(ErrorCode::InvalidArgument, "--horizon is only used with --ahead");
    }
    if (scoring || scoringOn) {
        if (options.score.empty() || options.scoreOn.empty() || asking || judging || !options.recordings.empty() || !options.validation.empty() ||
            !options.output.empty()) {
            return fail(ErrorCode::InvalidArgument, "--score takes weights files, then --on and recordings, and nothing of a training, a judging or the latents");
        }
        return options;
    }
    if (asking) {
        if (options.latents.empty() || judging || !options.recordings.empty() || !options.validation.empty() || !options.output.empty()) {
            return fail(ErrorCode::InvalidArgument, "--latents takes weights files, and nothing of a training or of a judging");
        }
        return options;
    }
    if (judging) {
        if (options.judge.empty() || !options.recordings.empty() || !options.validation.empty() || !options.output.empty()) {
            return fail(ErrorCode::InvalidArgument, "--judge takes weights files, and neither recordings nor --validation nor --output");
        }
        return options;
    }
    if (options.recordings.empty() || options.validation.empty() || options.output.empty()) {
        return fail(ErrorCode::InvalidArgument, "a training needs recordings, --validation and --output");
    }
    return options;
}

/// The sizes of the model a training is asked for.
[[nodiscard]] training::Shape shapeOf(const TrainOptions& options) {
    constexpr training::Shape usual;
    const auto widened = [&](std::size_t hidden) { return hidden * options.latent / usual.latent; };
    return {.latent = options.latent,
            .encoderHidden = widened(usual.encoderHidden),
            .predictorHidden = widened(usual.predictorHidden),
            .decoderHidden = widened(usual.decoderHidden),
            .actions = options.actions,
            .margin = options.margin,
            .filter = options.fromFilter};
}

/// A recording read whole, as a training takes it.
struct LoadedStream {
    training::Stream stream;
    std::string described; ///< Its name, the origin of its data, and whether it tells how the probe moved.
    std::string sha256;    ///< Of the file.
    std::optional<Terms> terms{}; ///< Under which its data may be used, when the recording states them.
};

/// Reads a recording. The motion of the probe is turned into columns of the image with what the
/// recording says a column covers; a recording that tells a motion and not what a column covers
/// is refused, since its motion could move no image.
[[nodiscard]] Result<LoadedStream> loadStream(const std::filesystem::path& path) {
    auto reader = RecordingReader::open(path);
    if (!reader) {
        return std::unexpected(reader.error());
    }
    const StreamDescription description = reader->description();
    if (reader->carriesActions() && !(description.metresPerColumn > 0.0)) {
        return fail(ErrorCode::Format, std::format("'{}' tells how the probe moved, in metres, and not what a column covers", path.string()));
    }
    LoadedStream loaded;
    if (auto terms = termsOf(description.terms); terms) {
        loaded.terms = std::move(*terms);
    } else {
        return fail(terms.error().code, std::format("'{}': {}", path.string(), terms.error().message));
    }
    for (;;) {
        auto frame = reader->next();
        if (!frame) {
            if (frame.error().code != ErrorCode::EndOfStream) {
                return std::unexpected(frame.error());
            }
            break;
        }
        loaded.stream.frames.push_back(std::move(*frame));
        if (reader->carriesActions()) {
            loaded.stream.columns.push_back(reader->actionOfLast()->probeLateralMetres / description.metresPerColumn);
        }
    }
    loaded.described = std::format("{} ({}{})", description.name, toString(description.origin),
                                   reader->carriesActions() ? ", tells the motion of the probe" : "");
    std::ifstream file{path, std::ios::binary};
    const std::vector<char> bytes{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    loaded.sha256 = compute::sha256(std::span{reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
    return loaded;
}

/// A frame as a tensor of its rows.
[[nodiscard]] Result<compute::Tensor> tensorOf(const Frame& frame) {
    return compute::Tensor::fromFloats({frame.geometry().height, frame.geometry().width}, frame.pixels());
}

/// What a training makes, in words: what it is told, and its sizes when they are not the usual ones.
[[nodiscard]] std::string modelInWords(const TrainOptions& options) {
    std::string text{options.actions ? "told the motion of the probe" : "told nothing"};
    if (options.margin != 0) {
        text += std::format(", that sees {} pixel{} around each patch", options.margin, options.margin == 1 ? "" : "s");
    }
    if (options.fromFilter) {
        text += ", that starts from a filter fitted on them";
    }
    if (options.latent != training::Shape{}.latent) {
        text += std::format(", with latents of {} numbers", options.latent);
    }
    return text;
}

/// Says in the metadata of a weights file which format weights of this shape are of.
void nameFormat(std::map<std::string, std::string, std::less<>>& metadata, const training::Shape& shape) {
    metadata["format"] = shape.filter ? PatchPredictor::formatWithFilter : shape.margin != 0 ? PatchPredictor::formatWithMargin : shape.actions ? PatchPredictor::formatWithActions : PatchPredictor::format;
    if (shape.margin != 0) {
        metadata["margin"] = std::to_string(shape.margin);
    }
}

/// The bytes of the weights file of a training: its weights, where they come from, and one
/// example for the engine to reproduce, taken from the validation stream: two frames, how the
/// probe moved around them, and the frame the weights predict, computed here in the precision
/// the reference backend sums in.
[[nodiscard]] Result<std::vector<std::uint8_t>> weightsFile(const training::Weights<float>& weights, const training::Stream& validation,
                                                           std::map<std::string, std::string, std::less<>> metadata) {
    auto tensors = training::tensorsOf(weights);
    if (!tensors) {
        return std::unexpected(tensors.error());
    }
    if (validation.frames.size() < 3) {
        return fail(ErrorCode::InvalidArgument, "the validation stream is too short to give an example");
    }
    const std::size_t last = std::min<std::size_t>(11, validation.frames.size() - 2);
    const ImageMotion motion = validation.motionAt(last);
    const Frame output = training::predictedFrame(training::converted<double>(weights), validation.frames[last - 1], validation.frames[last], motion);
    auto goldenPrevious = tensorOf(validation.frames[last - 1]);
    auto goldenLast = tensorOf(validation.frames[last]);
    auto goldenOutput = tensorOf(output);
    const std::array<float, 2> moved{static_cast<float>(motion.toLast), static_cast<float>(motion.toNext)};
    auto goldenMotion = compute::Tensor::fromFloats({2}, moved);
    if (!goldenPrevious || !goldenLast || !goldenOutput || !goldenMotion) {
        return fail(ErrorCode::InvalidArgument, "the example of the weights file could not be made");
    }
    tensors->emplace("golden.previous", std::move(*goldenPrevious));
    tensors->emplace("golden.last", std::move(*goldenLast));
    tensors->emplace("golden.output", std::move(*goldenOutput));
    if (weights.shape.actions) {
        tensors->emplace("golden.motion", std::move(*goldenMotion));
    }
    nameFormat(metadata, weights.shape);
    metadata["patch"] = std::to_string(weights.shape.patch);
    metadata["latent"] = std::to_string(weights.shape.latent);
    return compute::encodeSafetensors(*tensors, metadata);
}

/// A line of what a guide did, beside the guide it is compared with on the same seeds.
[[nodiscard]] std::string describeGuide(std::string_view name, const LoopMeasured& measured, const LoopMeasured* against) {
    std::string line = std::format("  {:<40} {:.3f} mm ({:.3f} from run to run), {:.2f} mm at worst; seen {:.3f} mm from where it was; image error {:.6f}",
                                   name, measured.offset * 1e3, measured.spread * 1e3, measured.worst * 1e3, measured.estimateError * 1e3,
                                   measured.imageError);
    if (against != nullptr) {
        const LoopDifference apart = difference(measured, *against);
        line += std::format("; {:+.3f} mm against persistence, give or take {:.3f}", apart.mean * 1e3, apart.standardError * 1e3);
    }
    return line + '\n';
}

/// A maker of patch predictors from one weights file, each computed by the reference backend.
[[nodiscard]] Result<ModelMaker> makerOf(const std::filesystem::path& path, bool half = false) {
    auto read = compute::readSafetensors(path);
    if (!read) {
        return std::unexpected(read.error());
    }
    const auto weights = std::make_shared<const compute::WeightsFile>(std::move(*read));
    // On the reference backend, or with every tensor kept in 16-bit floats.
    const std::shared_ptr<const compute::Backend> backend =
        half ? std::shared_ptr<const compute::Backend>{std::make_shared<const compute::HalfBackend>()} : std::make_shared<const compute::ReferenceBackend>();
    // The weights are checked once here, so that a file that is not a model is refused before any run.
    if (const auto checked = PatchPredictor::create(*weights, backend); !checked) {
        return std::unexpected(checked.error());
    }
    return ModelMaker{[weights, backend](double metresPerColumn) -> Result<std::unique_ptr<WorldModel>> {
        auto model = PatchPredictor::create(*weights, backend, metresPerColumn);
        if (!model) {
            return std::unexpected(model.error());
        }
        return std::unique_ptr<WorldModel>{std::move(*model)};
    }};
}

/// A maker of patch predictors from the weights of a training, each computed by the reference backend.
[[nodiscard]] Result<ModelMaker> makerOf(const training::Weights<float>& weights) {
    auto tensors = training::tensorsOf(weights);
    if (!tensors) {
        return std::unexpected(tensors.error());
    }
    auto file = std::make_shared<compute::WeightsFile>();
    file->tensors = std::move(*tensors);
    nameFormat(file->metadata, weights.shape);
    file->metadata["patch"] = std::to_string(weights.shape.patch);
    const auto backend = std::make_shared<const compute::ReferenceBackend>();
    return ModelMaker{[file, backend](double metresPerColumn) -> Result<std::unique_ptr<WorldModel>> {
        auto model = PatchPredictor::create(*file, backend, metresPerColumn);
        if (!model) {
            return std::unexpected(model.error());
        }
        return std::unique_ptr<WorldModel>{std::move(*model)};
    }};
}

/// Whether a candidate predicts well enough for how it guides to count: its error on the
/// validation recording is below that of persistence and below that of shifted persistence.
[[nodiscard]] bool predictsBetterThanBothPersistences(const training::Measured& measured) noexcept {
    return measured.learned < std::min(measured.persistence, measured.shifted);
}

/// Whether a candidate of a training is chosen over the best so far: on both measures (roadmap,
/// T4 and A8). It has to predict better than both persistences, and then to do better than the
/// best so far on what it is chosen by, where less is better: how far off centre it leaves the
/// cavity, or its part of the best persistence on scenes the training does not see. `best` is null
/// when none was chosen yet; at the same figure, the one chosen first stays.
[[nodiscard]] bool chosenOver(const training::Measured& measured, double figure, const double* best) noexcept {
    return predictsBetterThanBothPersistences(measured) && (best == nullptr || figure < *best);
}

/// What a candidate does on the recordings it is chosen on.
struct OnUnseen {
    /// Its error as a part of that of the best persistence, the last frame or the last frame
    /// displaced as the probe moved, on average over the recordings: each counts the same, whatever
    /// its noise. Below 1, it is better than both, on average.
    double part{0.0};
    std::size_t below{0}; ///< On how many of them it is below both persistences.
};

[[nodiscard]] OnUnseen measureOnUnseen(const training::Weights<float>& weights, std::span<const training::Stream> unseen, unsigned workers) {
    OnUnseen found;
    for (const training::Stream& stream : unseen) {
        const training::Measured measured = training::measure(weights, stream, workers);
        found.part += measured.learned / std::min(measured.persistence, measured.shifted) / static_cast<double>(unseen.size());
        found.below += predictsBetterThanBothPersistences(measured) ? 1U : 0U;
    }
    return found;
}

/// The seed of the first run the candidates of a training are compared on, given the seed of the
/// first run the chosen one is judged on and the number of runs of each: a hundred seeds further,
/// or as many as there are runs when there are more, so that no run serves both. Fails with
/// InvalidArgument when the seeds would pass the largest there is.
[[nodiscard]] Result<std::uint64_t> firstComparisonSeed(std::uint64_t judgingSeed, std::size_t runs) {
    const std::uint64_t apart = std::max<std::uint64_t>(100, runs);
    if (judgingSeed > std::numeric_limits<std::uint64_t>::max() - apart - runs) {
        return fail(ErrorCode::InvalidArgument, "--loop-seed is too large for the seeds of the runs that follow it");
    }
    return judgingSeed + apart;
}

/// Says in `out` under what terms the weights a command is about to use may be used, as their
/// files state them: a file a line, and how many state nothing. Fails when one cannot be read, or
/// states terms that cannot be told.
[[nodiscard]] Result<void> sayTerms(const std::vector<std::filesystem::path>& files, std::ostream& out) {
    std::size_t silent = 0;
    for (const std::filesystem::path& file : files) {
        const auto lane = compute::MappedLane::open(file);
        const auto description = lane ? compute::describeSafetensors(**lane) : std::unexpected(lane.error());
        const auto terms = description ? termsOf(description->metadata) : std::unexpected(description.error());
        if (!terms) {
            return fail(terms.error().code, std::format("'{}': {}", file.string(), terms.error().message));
        }
        if (!*terms) {
            ++silent;
            continue;
        }
        out << std::format("terms       {}: {}: {}\n", file.filename().string(), (*terms)->licence, describeLimits(**terms));
    }
    if (silent != 0) {
        out << std::format("terms       not stated by {} of the {} weights files\n", silent, files.size());
    }
    return {};
}

/// Judges guides of the simulated arm in given conditions, beside the reference predictors, and says what each did in `out`.
[[nodiscard]] Result<void> judgeIn(const LoopConditions& conditions, const std::vector<std::pair<std::string, ModelMaker>>& guides, const TrainOptions& options,
                                   std::ostream& out) {
    const ModelMaker persistence = [](double) -> Result<std::unique_ptr<WorldModel>> { return std::make_unique<PersistenceModel>(); };
    out << std::format("judged      as guides of the simulated arm (nothing real is moved): {} runs of {} frames, seeds {} to {}; the tissue {}\n",
                       conditions.runs, conditions.frames, conditions.firstSeed, conditions.firstSeed + conditions.runs - 1,
                       describe(conditions.drift));
    if (conditions.outOfPlane) {
        out << std::format("            across the plane of the image it {}, where the arm cannot follow\n", describe(*conditions.outOfPlane));
    }
    if (conditions.commandDelay != 0) {
        out << std::format("            each command reaches the arm {} frame{} after it is given\n", conditions.commandDelay, conditions.commandDelay == 1 ? "" : "s");
    }
    out << "            the cavity off the centre of the frames, on average: the truth of the simulation\n";
    LoopConditions noDelay = conditions;
    noDelay.look = GuidanceFrame::Observed;
    const auto reference = measureLoop(persistence, conditions);
    const auto acquired = measureLoop(persistence, noDelay);
    if (!reference || !acquired) {
        return std::unexpected(!reference ? reference.error() : acquired.error());
    }
    out << describeGuide(conditions.commandDelay == 0 ? "the frame just acquired, with no delay" : "the frame just acquired", *acquired, &*reference);
    out << describeGuide("persistence", *reference, nullptr);
    const std::array<std::pair<std::string_view, ModelMaker>, 2> others{
        {{"shifted persistence",
          [](double column) -> Result<std::unique_ptr<WorldModel>> {
              auto model = ProbeShiftModel::create(column);
              if (!model) {
                  return std::unexpected(model.error());
              }
              return std::unique_ptr<WorldModel>{std::move(*model)};
          }},
         {"linear extrapolation", [](double) -> Result<std::unique_ptr<WorldModel>> { return std::make_unique<LinearExtrapolationModel>(); }}}};
    // A guide that looks further: the same guide, on the same seeds, commanded to where it expects the cavity to be.
    // And against persistence that looks as far in the same way, seed by seed: what a model brings beyond the anticipation.
    std::vector<LoopMeasured> persistenceFurther;
    const auto anticipating = [&](const ModelMaker& maker, const LoopMeasured& atTheFrame) -> Result<void> {
        for (std::size_t asked = 0; asked < options.anticipate.size(); ++asked) {
            const std::uint32_t frames = options.anticipate[asked];
            LoopConditions further = conditions;
            further.ahead = frames;
            further.by = options.anticipateBy;
            further.goOnUnseen = options.goOnUnseen;
            const auto measured = measureLoop(maker, further);
            if (!measured) {
                return std::unexpected(measured.error());
            }
            const LoopDifference apart = difference(*measured, atTheFrame);
            out << std::format("  {:<40} {:.3f} mm ({:.3f} from run to run), {:.2f} mm at worst; {:+.3f} mm against itself looking at the frame being acquired, "
                               "give or take {:.3f}",
                               std::format("  the same, looking {} frame{} further", frames, frames == 1 ? "" : "s"), measured->offset * 1e3, measured->spread * 1e3,
                               measured->worst * 1e3, apart.mean * 1e3, apart.standardError * 1e3);
            if (persistenceFurther.size() == options.anticipate.size()) {
                const LoopDifference beyond = difference(*measured, persistenceFurther[asked]);
                out << std::format("; {:+.3f} mm against persistence looking as far, give or take {:.3f}", beyond.mean * 1e3, beyond.standardError * 1e3);
            } else if (followsPlaces(options.anticipateBy)) {
                persistenceFurther.push_back(*measured); // persistence is the first that looks further, below
            }
            out << '\n' << std::flush;
        }
        return {};
    };
    if (!options.anticipate.empty()) {
        out << std::format("            looking further, the cavity is expected {}{}\n", describe(options.anticipateBy), options.goOnUnseen ? ", and gone on to by it while none is found" : "");
    }
    if (followsPlaces(options.anticipateBy)) {
        // Followed from place to place, the cavity is expected elsewhere even by a model that repeats its last frame.
        if (const auto further = anticipating(persistence, *reference); !further) {
            return std::unexpected(further.error());
        }
    }
    for (const auto& [name, maker] : others) {
        const auto measured = measureLoop(maker, conditions);
        if (!measured) {
            return std::unexpected(measured.error());
        }
        out << describeGuide(name, *measured, &*reference);
        if (const auto further = anticipating(maker, *measured); !further) {
            return std::unexpected(further.error());
        }
    }
    for (std::size_t guide = 0; guide < guides.size(); ++guide) {
        const auto& [name, maker] = guides[guide];
        const auto measured = measureLoop(maker, conditions);
        if (!measured) {
            return std::unexpected(measured.error());
        }
        out << describeGuide(name, *measured, &*reference) << std::flush;
        if (const auto further = anticipating(maker, *measured); !further) {
            return std::unexpected(further.error());
        }
        if (options.half) {
            // The same weights with every tensor kept in 16-bit floats, on the same seeds: compared with themselves.
            const auto halfMaker = makerOf(options.judge[guide], true);
            if (!halfMaker) {
                return std::unexpected(halfMaker.error());
            }
            const auto inHalf = measureLoop(*halfMaker, conditions);
            if (!inHalf) {
                return std::unexpected(inHalf.error());
            }
            const LoopDifference apart = difference(*inHalf, *measured);
            out << std::format("  {:<40} {:.3f} mm ({:.3f} from run to run); image error {:.6f}; {:+.5f} mm against the same weights in 32-bit floats, give or take {:.5f}\n",
                               "  the same, kept in 16-bit floats", inHalf->offset * 1e3, inHalf->spread * 1e3, inHalf->imageError, apart.mean * 1e3,
                               apart.standardError * 1e3)
                << std::flush;
        }
    }
    return {};
}

/// Judges weights files as guides of the simulated arm, beside the reference predictors, and says
/// what each did in `out`.
[[nodiscard]] Result<void> runJudging(const TrainOptions& options, std::ostream& out) {
    if (const auto said = sayTerms(options.judge, out); !said) {
        return said;
    }
    const unsigned threads = options.threads != 0 ? options.threads : std::max(1U, std::thread::hardware_concurrency());
    std::vector<std::pair<std::string, ModelMaker>> guides;
    for (const std::filesystem::path& path : options.judge) {
        auto maker = makerOf(path);
        if (!maker) {
            return fail(maker.error().code, std::format("'{}': {}", path.string(), maker.error().message));
        }
        guides.emplace_back(path.filename().string(), std::move(*maker));
    }
    // The drifts are one after the other: what is measured on one does not depend on the others.
    const std::vector<TissueDrift> drifts = options.drifts.empty() ? std::vector{TissueDrift{}} : options.drifts;
    for (const TissueDrift& drift : drifts) {
        if (const auto judged = judgeIn({.firstSeed = options.loopSeed, .runs = options.loopRuns, .frames = options.loopFrames, .drift = drift, .outOfPlane = options.outOfPlane, .commandDelay = options.commandDelay, .workers = threads}, guides, options, out); !judged) {
            return judged;
        }
    }
    return {};
}

/// What weights scored on recordings, beside the reference predictors.
struct Scored {
    /// For each recording: the error of persistence, of shifted persistence (nothing when the
    /// recording tells no motion), and of each weights file, in their order.
    struct OnOne {
        std::string recording;
        double persistence{0.0};
        std::optional<double> shifted;
        std::vector<double> learned;
        std::vector<double> learnedInHalf; ///< The same weights with every tensor kept in 16-bit floats. Empty unless asked.
        std::vector<double> learnedUntold; ///< The same weights told nothing of the motion. Empty unless asked, and on a recording that tells none.
    };
    std::vector<OnOne> recordings;
    /// For each weights file: on how many recordings it is below persistence and below shifted
    /// persistence where there is one.
    std::vector<std::size_t> belowBoth;
};

/// Scores weights files on recordings: each recording is replayed, with the actions it carries,
/// to persistence, to shifted persistence when it tells the motion of the probe, and to each
/// weights file computed by the reference backend. The recordings are scored on several threads;
/// the result does not depend on how many.
[[nodiscard]] Result<Scored> score(std::span<const std::filesystem::path> weights, std::span<const std::filesystem::path> recordings, unsigned workers,
                                   bool half = false, bool untold = false) {
    if (weights.empty() || recordings.empty()) {
        return fail(ErrorCode::InvalidArgument, "weights are scored on one recording at least");
    }
    Scored scored;
    scored.recordings.resize(recordings.size());
    std::vector<std::optional<Error>> errors(recordings.size());
    // What a replay gave: the error of the model, and what the recording says of the motion of the probe.
    struct Replayed {
        double error{0.0};
        bool tellsMotion{false};
        double metresPerColumn{0.0};
    };
    const auto replay = [](const Options& options) -> Result<Replayed> {
        auto run = prepareRun(options, nullptr);
        if (!run) {
            return std::unexpected(run.error());
        }
        Replayed replayed{.tellsMotion = (*run)->scene.replayed != nullptr, .metresPerColumn = (*run)->scene.metresPerColumn};
        if (const auto driven = drive(**run, 0); !driven) {
            return std::unexpected(driven.error());
        }
        const auto statistics = (*run)->metrics.statistics();
        if (statistics.scoredFrames == 0) {
            // A mean over no frame is not an error of zero.
            return fail(ErrorCode::InvalidArgument, "it holds no frame a prediction was scored on");
        }
        replayed.error = statistics.meanSquaredError;
        return replayed;
    };
    const auto one = [&](std::size_t index) {
        Scored::OnOne& on = scored.recordings[index];
        on.recording = recordings[index].filename().string();
        Options options;
        options.source = SourceKind::Replay;
        options.input = recordings[index];
        options.frames = 0;
        const auto persistence = replay(options);
        if (!persistence) {
            errors[index] = persistence.error();
            return;
        }
        on.persistence = persistence->error;
        if (persistence->tellsMotion) {
            // The reference of a recording that tells a motion is shifted persistence: without it, nothing is below both.
            if (!(persistence->metresPerColumn > 0.0)) {
                errors[index] = Error{ErrorCode::InvalidArgument,
                                      "it tells the motion of the probe and not what a column covers: shifted persistence cannot be scored on it"};
                return;
            }
            options.model = ModelKind::Shift;
            const auto shifted = replay(options);
            if (!shifted) {
                errors[index] = shifted.error();
                return;
            }
            on.shifted = shifted->error;
        }
        options.model = ModelKind::Learned;
        options.backend = BackendKind::Reference;
        for (const std::filesystem::path& file : weights) {
            options.weights = file;
            const auto learned = replay(options);
            if (!learned) {
                errors[index] = learned.error();
                return;
            }
            on.learned.push_back(learned->error);
            if (untold && persistence->tellsMotion) {
                options.untold = true;
                const auto without = replay(options);
                options.untold = false;
                if (!without) {
                    errors[index] = without.error();
                    return;
                }
                on.learnedUntold.push_back(without->error);
            }
            if (half) {
                options.backend = BackendKind::Half;
                const auto inHalf = replay(options);
                options.backend = BackendKind::Reference;
                if (!inHalf) {
                    errors[index] = inHalf.error();
                    return;
                }
                on.learnedInHalf.push_back(inHalf->error);
            }
        }
    };
    {
        const unsigned threads = std::max(1U, std::min(workers, static_cast<unsigned>(recordings.size())));
        std::atomic<std::size_t> next{0};
        std::vector<std::jthread> running;
        for (unsigned thread = 0; thread < threads; ++thread) {
            running.emplace_back([&] {
                for (std::size_t index = next.fetch_add(1); index < recordings.size(); index = next.fetch_add(1)) {
                    one(index);
                }
            });
        }
    }
    for (std::size_t index = 0; index < recordings.size(); ++index) {
        if (errors[index]) {
            return fail(errors[index]->code, std::format("'{}': {}", recordings[index].string(), errors[index]->message));
        }
    }
    scored.belowBoth.assign(weights.size(), 0);
    for (const Scored::OnOne& on : scored.recordings) {
        for (std::size_t file = 0; file < weights.size(); ++file) {
            scored.belowBoth[file] += on.learned[file] < on.persistence && (!on.shifted || on.learned[file] < *on.shifted) ? 1U : 0U;
        }
    }
    return scored;
}

/// Scores weights files on recordings and says it in `out`.
[[nodiscard]] Result<void> runScoring(const TrainOptions& options, std::ostream& out) {
    if (const auto said = sayTerms(options.score, out); !said) {
        return said;
    }
    const unsigned threads = options.threads != 0 ? options.threads : std::max(1U, std::thread::hardware_concurrency());
    const auto scored = score(options.score, options.scoreOn, threads, options.half, options.untold);
    if (!scored) {
        return std::unexpected(scored.error());
    }
    out << std::format("scored      on {} recordings, replayed with the actions they carry; mean squared error, the reference backend\n", scored->recordings.size());
    std::string heading = std::format("  {:<26} {:>12} {:>12}", "recording", "persistence", "shifted");
    for (const std::filesystem::path& file : options.score) {
        heading += std::format(" {:>30}", file.filename().string());
    }
    out << heading << '\n';
    std::vector<double> sums(options.score.size(), 0.0);
    double persistence = 0.0;
    for (const Scored::OnOne& on : scored->recordings) {
        std::string line = std::format("  {:<26} {:>12.6f} {:>12}", on.recording, on.persistence, on.shifted ? std::format("{:.6f}", *on.shifted) : std::string{"the same"});
        for (std::size_t file = 0; file < on.learned.size(); ++file) {
            line += std::format(" {:>30.6f}", on.learned[file]);
            sums[file] += on.learned[file];
        }
        persistence += on.persistence;
        out << line << '\n';
    }
    const auto count = static_cast<double>(scored->recordings.size());
    std::string mean = std::format("  {:<26} {:>12.6f} {:>12}", "mean", persistence / count, "");
    std::string below = std::format("  {:<26} {:>12} {:>12}", "below both, of " + std::to_string(scored->recordings.size()), "", "");
    for (std::size_t file = 0; file < sums.size(); ++file) {
        mean += std::format(" {:>30.6f}", sums[file] / count);
        below += std::format(" {:>30}", scored->belowBoth[file]);
    }
    out << mean << '\n' << below << '\n';
    if (options.untold) {
        // What telling the motion changes, on the recordings that tell one.
        out << "told nothing of the motion the recordings tell: the mean squared error of the same weights\n" << heading << '\n';
        std::vector<double> told(options.score.size(), 0.0);
        std::vector<double> without(options.score.size(), 0.0);
        std::vector<std::size_t> helped(options.score.size(), 0);
        std::size_t telling = 0;
        for (const Scored::OnOne& on : scored->recordings) {
            if (!on.shifted) {
                continue;
            }
            ++telling;
            std::string line = std::format("  {:<26} {:>12.6f} {:>12.6f}", on.recording, on.persistence, *on.shifted);
            for (std::size_t file = 0; file < on.learnedUntold.size(); ++file) {
                line += std::format(" {:>30.6f}", on.learnedUntold[file]);
                told[file] += on.learned[file];
                without[file] += on.learnedUntold[file];
                helped[file] += on.learned[file] < on.learnedUntold[file] ? 1U : 0U;
            }
            out << line << '\n';
        }
        if (telling == 0) {
            out << "  no recording tells a motion: nothing was compared\n";
        }
        for (std::size_t file = 0; telling != 0 && file < options.score.size(); ++file) {
            out << std::format("  {:<34} mean error {:.6f} told, {:.6f} told nothing: telling it lowers the error on {} of {}\n", options.score[file].filename().string(),
                               told[file] / static_cast<double>(telling), without[file] / static_cast<double>(telling), helped[file], telling);
        }
    }
    if (options.half) {
        // What keeping every tensor in 16-bit floats changes, weights file by weights file: the error at 16 bits less
        // the error at 32, recording by recording.
        out << "kept in 16-bit floats, every tensor: the mean squared error less that of the same weights in 32-bit floats\n";
        for (std::size_t file = 0; file < options.score.size(); ++file) {
            double sum = 0.0;
            double largest = 0.0;
            double inHalf = 0.0;
            for (const Scored::OnOne& on : scored->recordings) {
                const double apart = on.learnedInHalf[file] - on.learned[file];
                sum += apart;
                inHalf += on.learnedInHalf[file];
                largest = std::abs(apart) > std::abs(largest) ? apart : largest;
            }
            out << std::format("  {:<34} mean error {:.6f}: {:+.2e} on average, {:+.2e} where it changes most; {:+.3f} % of the error\n",
                               options.score[file].filename().string(), inHalf / count, sum / count, largest, 100.0 * sum / sums[file]);
        }
    }
    return {};
}

/// Says in `out` where the error of weights is on recordings.
[[nodiscard]] Result<void> runPlacing(const TrainOptions& options, std::ostream& out) {
    if (const auto said = sayTerms(options.score, out); !said) {
        return said;
    }
    const auto placed = placeErrors(options.score, options.scoreOn, options.threads != 0 ? options.threads : std::max(1U, std::thread::hardware_concurrency()));
    if (!placed) {
        return std::unexpected(placed.error());
    }
    out << placedErrorsInWords(*placed);
    return {};
}

/// What weights score several frames ahead, beside the last frame.
struct AheadMeasured {
    std::uint64_t starts{0};                        ///< Pairs of frames a prediction was started from.
    std::vector<double> persistence;                ///< [frames ahead - 1]: the last frame, for the frame so many ahead.
    bool moves{false};                              ///< Whether the probe moves in one recording at least.
    std::vector<double> displaced;                  ///< The last frame displaced as the probe moved: persistence where it does not.
    std::vector<double> recentFilter;               ///< The recent filter, which learns nothing before the recording and is told no motion.
    std::vector<std::vector<double>> inLatents;     ///< [weights][frames ahead - 1]: carried in the latent space.
    std::vector<std::vector<double>> throughImages; ///< The same, carried through the images the model predicts.
};

/// Measures weights files up to `horizon` frames ahead on recordings, the motion of the probe told as they hold it:
/// from every two frames that follow each other and have `horizon` frames after them, each model
/// predicts those frames, once carried in the latent space (`PatchPredictor::ahead`) and once by
/// being given its own predicted images as if they were frames; the mean squared error against
/// the frames that came, by how far ahead. Computed by the reference backend; the result does not
/// depend on `workers`. Every motion up to the frame predicted is told: it is what the probe was asked to do.
[[nodiscard]] Result<AheadMeasured> measureAhead(std::span<const std::filesystem::path> weights, std::span<const std::filesystem::path> recordings,
                                                 std::size_t horizon, unsigned workers) {
    if (weights.empty() || recordings.empty() || horizon == 0) {
        return fail(ErrorCode::InvalidArgument, "weights are measured ahead on one recording at least, one frame ahead at least");
    }
    std::vector<training::Stream> streams;
    for (const std::filesystem::path& path : recordings) {
        auto loaded = loadStream(path);
        if (!loaded) {
            return fail(loaded.error().code, std::format("'{}': {}", path.string(), loaded.error().message));
        }
        if (loaded->stream.frames.size() < horizon + 2) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}': {} frames ahead need a recording of {} frames at least, not {}", path.string(), horizon,
                                                                horizon + 2, loaded->stream.frames.size()));
        }
        streams.push_back(std::move(loaded->stream));
    }
    // One part of the work is one recording for one model: its sums by how far ahead, in the order of its starts.
    struct Part {
        std::vector<double> persistence;
        std::vector<double> displaced;
        std::vector<double> inLatents;
        std::vector<double> throughImages;
        std::optional<Error> error;
    };
    std::vector<Part> parts(weights.size() * streams.size());
    const auto between = [](const Frame& a, const Frame& b) {
        double sum = 0.0;
        const auto x = a.pixels();
        const auto y = b.pixels();
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double difference = static_cast<double>(x[i]) - static_cast<double>(y[i]);
            sum += difference * difference;
        }
        return sum / static_cast<double>(x.size());
    };
    // After the parts of the models, one for each recording: the filter fitted on its last frames as they come.
    std::vector<std::vector<double>> filtered(streams.size(), std::vector<double>(horizon, 0.0));
    std::vector<std::optional<Error>> notFiltered(streams.size());
    const auto filter = [&](std::size_t index) {
        const training::Stream& stream = streams[index];
        RecentFilterModel model;
        for (std::size_t last = 0; last + horizon < stream.frames.size(); ++last) {
            if (const auto observed = model.observe(stream.frames[last]); !observed) {
                notFiltered[index] = observed.error();
                return;
            }
            for (std::size_t step = 0; last != 0 && step < horizon; ++step) {
                const auto predicted = model.predict(static_cast<std::uint32_t>(step + 1));
                if (!predicted) {
                    notFiltered[index] = predicted.error();
                    return;
                }
                filtered[index][step] += between(*predicted, stream.frames[last + 1 + step]);
            }
        }
    };
    const auto one = [&](std::size_t index) {
        if (index >= parts.size()) {
            filter(index - parts.size());
            return;
        }
        Part& part = parts[index];
        const training::Stream& stream = streams[index % streams.size()];
        auto model = PatchPredictor::load(weights[index / streams.size()], std::make_shared<compute::ReferenceBackend>());
        if (!model) {
            part.error = Error{model.error().code, std::format("'{}': {}", weights[index / streams.size()].string(), model.error().message)};
            return;
        }
        part.persistence.assign(horizon, 0.0);
        part.displaced.assign(horizon, 0.0);
        part.inLatents.assign(horizon, 0.0);
        part.throughImages.assign(horizon, 0.0);
        for (std::size_t last = 1; last + horizon < stream.frames.size(); ++last) {
            const std::span<const double> after = stream.columns.empty() ? std::span<const double>{} : std::span{stream.columns}.subspan(last + 2, horizon - 1);
            const auto carried = (*model)->ahead(stream.frames[last - 1], stream.frames[last], horizon, stream.motionAt(last), after);
            if (!carried) {
                part.error = carried.error();
                return;
            }
            Frame before = stream.frames[last - 1];
            Frame current = stream.frames[last];
            double moved = 0.0;
            for (std::size_t step = 0; step < horizon; ++step) {
                const Frame& came = stream.frames[last + 1 + step];
                const ImageMotion motion = stream.motionAt(last + step);
                moved += motion.toNext;
                auto next = (*model)->step(before, current, motion);
                if (!next) {
                    part.error = next.error();
                    return;
                }
                part.persistence[step] += between(stream.frames[last], came);
                part.displaced[step] += between(shiftedAcross(stream.frames[last], moved), came);
                part.inLatents[step] += between((*carried)[step], came);
                part.throughImages[step] += between(*next, came);
                before = std::move(current);
                current = std::move(*next);
            }
        }
    };
    {
        const std::size_t work = parts.size() + streams.size();
        const unsigned threads = std::max(1U, std::min(workers, static_cast<unsigned>(work)));
        std::atomic<std::size_t> next{0};
        std::vector<std::jthread> running;
        for (unsigned thread = 0; thread < threads; ++thread) {
            running.emplace_back([&] {
                for (std::size_t index = next.fetch_add(1); index < work; index = next.fetch_add(1)) {
                    one(index);
                }
            });
        }
    }
    AheadMeasured measured;
    for (const training::Stream& stream : streams) {
        measured.starts += stream.frames.size() - 1 - horizon;
        measured.moves = measured.moves || std::ranges::any_of(stream.columns, [](double columns) { return columns != 0.0; });
    }
    measured.persistence.assign(horizon, 0.0);
    measured.displaced.assign(horizon, 0.0);
    measured.recentFilter.assign(horizon, 0.0);
    for (std::size_t index = 0; index < streams.size(); ++index) {
        if (notFiltered[index]) {
            return std::unexpected(*notFiltered[index]);
        }
        for (std::size_t step = 0; step < horizon; ++step) {
            measured.recentFilter[step] += filtered[index][step] / static_cast<double>(measured.starts);
        }
    }
    measured.inLatents.assign(weights.size(), std::vector<double>(horizon, 0.0));
    measured.throughImages.assign(weights.size(), std::vector<double>(horizon, 0.0));
    for (std::size_t index = 0; index < parts.size(); ++index) {
        if (parts[index].error) {
            return std::unexpected(*parts[index].error);
        }
        const std::size_t file = index / streams.size();
        for (std::size_t step = 0; step < horizon; ++step) {
            if (file == 0) {
                measured.persistence[step] += parts[index].persistence[step] / static_cast<double>(measured.starts);
                measured.displaced[step] += parts[index].displaced[step] / static_cast<double>(measured.starts);
            }
            measured.inLatents[file][step] += parts[index].inLatents[step] / static_cast<double>(measured.starts);
            measured.throughImages[file][step] += parts[index].throughImages[step] / static_cast<double>(measured.starts);
        }
    }
    return measured;
}

/// Measures weights files several frames ahead and says it in `out`.
[[nodiscard]] Result<void> runLookingAhead(const TrainOptions& options, std::ostream& out) {
    if (const auto said = sayTerms(options.ahead, out); !said) {
        return said;
    }
    const unsigned threads = options.threads != 0 ? options.threads : std::max(1U, std::thread::hardware_concurrency());
    const auto measured = measureAhead(options.ahead, options.aheadOn, options.horizon, threads);
    if (!measured) {
        return std::unexpected(measured.error());
    }
    out << std::format("ahead       on {} recordings{}, from {} pairs of frames; mean squared error against the frame that came, "
                       "the reference backend\n",
                       options.aheadOn.size(), measured->moves ? ", each model told how the probe moves up to each frame" : " whose probe does not move", measured->starts);
    const auto line = [&](std::string_view name, const std::vector<double>& errors) {
        std::string text = std::format("  {:<62}", name);
        for (const double error : errors) {
            text += std::format(" {:>10.6f}", error);
        }
        out << text << '\n';
    };
    std::string heading = std::format("  {:<62}", "frames ahead");
    for (std::size_t step = 1; step <= options.horizon; ++step) {
        heading += std::format(" {:>10}", step);
    }
    out << heading << '\n';
    line("the last frame", measured->persistence);
    if (measured->moves) {
        line("the last frame displaced as the probe moved", measured->displaced);
    }
    line(measured->moves ? "the recent filter, told no motion" : "the recent filter", measured->recentFilter);
    for (std::size_t file = 0; file < options.ahead.size(); ++file) {
        const std::string name = options.ahead[file].filename().string();
        line(std::format("{}, carried in the latent space", name), measured->inLatents[file]);
        line(std::format("{}, through its own images", name), measured->throughImages[file]);
    }
    return {};
}

/// Asks the latents of weights files what they hold, and says it in `out`.
[[nodiscard]] Result<void> runAskingLatents(const TrainOptions& options, std::ostream& out, LatentConditions conditions = {}) {
    if (const auto said = sayTerms(options.latents, out); !said) {
        return said;
    }
    conditions.workers = options.threads != 0 ? options.threads : std::max(1U, std::thread::hardware_concurrency());
    bool first = true;
    for (const std::filesystem::path& path : options.latents) {
        auto read = compute::readSafetensors(path);
        if (!read) {
            return fail(read.error().code, std::format("'{}': {}", path.string(), read.error().message));
        }
        const auto weights = std::make_shared<const compute::WeightsFile>(std::move(*read));
        const auto backend = std::make_shared<const compute::ReferenceBackend>();
        const LearnedMaker maker = [weights, backend] { return PatchPredictor::create(*weights, backend); };
        const auto checked = maker();
        if (!checked) {
            return fail(checked.error().code, std::format("'{}': {}", path.string(), checked.error().message));
        }
        const auto measured = measureLatents(maker, conditions);
        if (!measured) {
            return std::unexpected(measured.error());
        }
        const auto say = [&](std::string_view of, const LatentsMeasured& told) {
            // The pixels are those the latents of this model are made from: its own patches, beside its own latents.
            out << std::format("  {:<34} the mean latent of one frame {:.1f} degrees, of two frames {:.1f} degrees; the latent predicted for the next frame {:.1f} "
                               "degrees; from its pixels, the mean patch of one frame {:.1f} degrees, of two frames {:.1f} degrees\n",
                               of, told.oneFrame.degrees, told.twoFrames.degrees, told.predicted.degrees, told.pixelsOne.degrees, told.pixelsTwo.degrees)
                << std::flush;
        };
        if (first) {
            out << std::format("latents     asked for the phase of the cavity's cycle, by a straight line fitted on {} runs of {} frames of the simulated source "
                               "(seeds {} to {}) and tried on {} others (seeds {} to {}): {} rows fitted, {} tried\n",
                               conditions.fitRuns, conditions.frames, conditions.fitSeed, conditions.fitSeed + conditions.fitRuns - 1, conditions.testRuns,
                               conditions.testSeed, conditions.testSeed + conditions.testRuns - 1, measured->fitted, measured->tested);
            if (options.latentsSweep) {
                out << std::format("            then while the probe goes {:g} mm to each side and back in {:g} s, each run starting elsewhere in the cycle\n",
                                   options.latentsSweep->first * 1e3, options.latentsSweep->second);
            }
            out << "            how far what the line tells is from the phase, on average; a line that tells nothing is 90 degrees away\n";
            first = false;
        }
        say(path.filename().string(), *measured);
        if (options.latentsSweep) {
            LatentConditions swept = conditions;
            swept.probeSweepMetres = options.latentsSweep->first;
            swept.probeSweepSeconds = options.latentsSweep->second;
            // A model that is told nothing of the motion gives the same latents told or not: it is asked once.
            const bool canBeTold = (*checked)->bricks().toldTheMotion;
            for (const bool told : canBeTold ? std::vector<bool>{true, false} : std::vector<bool>{false}) {
                swept.tellMotion = told;
                const auto moving = measureLatents(maker, swept);
                if (!moving) {
                    return std::unexpected(moving.error());
                }
                say(told ? "  the probe moves, and it is told" : canBeTold ? "  the probe moves, untold" : "  the probe moves", *moving);
            }
        }
    }
    return {};
}

/// Runs a training as the options ask and writes its weights. What it reads, measures and writes
/// is said in `out`.
/// What a training tells whoever follows it, as it goes. Following changes nothing of the
/// training: the same recordings, options and seed give the same file, followed or not.
struct TrainingFollowed {
    /// Once the recordings are read, before the first step.
    struct Begun {
        std::size_t recordings{0};
        std::size_t frames{0};
        std::size_t validationFrames{0};
        std::size_t unseen{0}; ///< The recordings the weights are chosen on.
        unsigned threads{0};
    };
    /// After each step: its losses, and the three frames of the first sample of its batch.
    struct Stepped {
        std::uint64_t step{0};
        training::Losses losses;
        const Frame* previous{nullptr};
        const Frame* last{nullptr};
        const Frame* following{nullptr};
    };
    /// Each time the weights are measured on the recording kept apart.
    struct Candidate {
        std::uint64_t step{0};
        training::Measured measured;
        std::optional<double> offsetMetres; ///< In the loop of the simulated arm, with `--loop`.
        /// With `--loop`: what persistence leaves on the same runs of the arm, the reference of a guide.
        std::optional<double> persistenceOffsetMetres;
        std::optional<OnUnseen> onUnseen;   ///< On the recordings of `--choose-on`, when there are some.
        bool best{false};                   ///< With `--loop` or `--choose-on`: the best so far on both measures.
        std::filesystem::path file;         ///< The file it was kept in, when candidates are kept. Empty: it was not.
    };
    std::function<void(const Begun&)> begun;
    /// Returning false stops the training there: nothing is written.
    std::function<bool(const Stepped&)> stepped;
    std::function<void(const Candidate&)> candidate;
    /// Asked once, after the last step, before the file is created: returning false stops the
    /// training there, and nothing is written.
    std::function<bool()> mayWrite;
};

/// Writes a weights file that does not exist yet. One that exists is not written over: it may
/// have appeared while the training ran. A file that was created and could not be written whole
/// is taken away again: left there, it would be a weights file that is none, and would stop the
/// next training from starting.
[[nodiscard]] Result<void> writeNewWeights(const std::filesystem::path& path, std::span<const std::uint8_t> bytes) {
    std::ofstream written{path, std::ios::binary | std::ios::noreplace};
    if (!written) {
        return fail(ErrorCode::Io, std::format("cannot create '{}': it may have appeared during the training, and a weights file is never written over", path.string()));
    }
    written.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    written.close();
    if (!written) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        return fail(ErrorCode::Io, std::format("cannot write '{}'", path.string()));
    }
    return {};
}

/// The file a candidate of a training is kept in: beside the file the training writes, with its
/// step in its name. "new.safetensors" and step 2000: "new-step2000.safetensors".
[[nodiscard]] std::filesystem::path candidateFile(const std::filesystem::path& output, std::uint64_t step) {
    std::filesystem::path file = output;
    file.replace_filename(std::format("{}-step{}{}", output.stem().string(), step, output.extension().string()));
    return file;
}

/// The start of the SHA-256 of the weights of a training, every number of them in the order of `parametersOf` and then
/// those of its filter: two trainings with the same one are at the same weights, bit for bit.
[[nodiscard]] std::string digestOf(const training::Weights<float>& weights) {
    compute::Sha256 hashed;
    const auto add = [&](const std::vector<float>& numbers) {
        for (const float number : numbers) {
            const auto bits = std::bit_cast<std::uint32_t>(number);
            // The lowest byte first, whatever the machine.
            const std::array<std::uint8_t, 4> bytes{static_cast<std::uint8_t>(bits), static_cast<std::uint8_t>(bits >> 8U), static_cast<std::uint8_t>(bits >> 16U), static_cast<std::uint8_t>(bits >> 24U)};
            hashed.add(bytes);
        }
    };
    for (const std::vector<float>* numbers : training::parametersOf(weights)) {
        add(*numbers);
    }
    add(weights.filter);
    return hashed.digest().substr(0, 16);
}

/// Trains as the options say and writes the weights file, saying what it does in `out`. When
/// `followed` stops it, its weights are not written and that is said; the candidates it had kept
/// until then, when it keeps them, are files already.
[[nodiscard]] Result<void> runTraining(const TrainOptions& options, std::ostream& out, const TrainingFollowed* followed = nullptr) {
    std::error_code ignored;
    if (std::filesystem::exists(options.output, ignored)) {
        return fail(ErrorCode::InvalidArgument,
                    std::format("'{}' exists: a weights file is never written over, a new training is a new version", options.output.string()));
    }
    // The steps the weights are measured at, each a candidate; kept, each has a file that must not exist either.
    const auto measuredAt = [&](std::uint64_t step) { return step % options.report == 0 || step == options.steps; };
    if (options.keepCandidates) {
        for (std::uint64_t step = 1; step <= options.steps; ++step) {
            if (const std::filesystem::path file = candidateFile(options.output, step); measuredAt(step) && std::filesystem::exists(file, ignored)) {
                return fail(ErrorCode::InvalidArgument,
                            std::format("'{}' exists: it is where the candidate of step {} would be kept, and a weights file is never written over", file.string(), step));
            }
        }
    }
    auto validation = loadStream(options.validation);
    if (!validation) {
        return std::unexpected(validation.error());
    }
    std::vector<training::Stream> streams;
    std::set<std::string> described;
    std::string digests;
    std::vector<std::optional<Terms>> stated;
    for (const std::filesystem::path& path : options.recordings) {
        auto loaded = loadStream(path);
        if (!loaded) {
            return std::unexpected(loaded.error());
        }
        // What the model is measured on is kept apart: the same bytes under another name are the same recording.
        if (loaded->sha256 == validation->sha256) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' is the validation recording: what a model is measured on is kept out of its training",
                                                                path.string()));
        }
        streams.push_back(std::move(loaded->stream));
        described.insert(loaded->described);
        stated.push_back(std::move(loaded->terms));
        digests += std::format("{}{}", digests.empty() ? "" : ",", loaded->sha256);
    }
    // The recording kept apart is measured on and gives the example of the file: it has to fit the model too.
    if (const auto fit = training::fits(shapeOf(options), validation->stream); !fit) {
        return fail(fit.error().code, std::format("'{}': {}", options.validation.string(), fit.error().message));
    }
    // What the weights are chosen on is none of what they learn from or are measured on, and is there once.
    std::vector<training::Stream> unseen;
    std::set<std::string> known{validation->sha256};
    std::string chosenOnDigests;
    for (const auto digest : std::views::split(std::string_view{digests}, ',')) {
        known.emplace(std::string_view{digest});
    }
    for (const std::filesystem::path& path : options.chooseOn) {
        auto loaded = loadStream(path);
        if (!loaded) {
            return std::unexpected(loaded.error());
        }
        if (!known.insert(loaded->sha256).second) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' is already a recording of this training: what its weights are chosen on is none of what it learns from or is measured on, and is given once", path.string()));
        }
        if (const auto fit = training::fits(shapeOf(options), loaded->stream); !fit) {
            return fail(fit.error().code, std::format("'{}': {}", path.string(), fit.error().message));
        }
        if (const training::Measured still = training::measure(training::Weights<float>::sized(shapeOf(options)), loaded->stream, 1); !(std::min(still.persistence, still.shifted) > 0.0)) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' cannot choose anything: repeating its last frame has no error on it", path.string()));
        }
        unseen.push_back(std::move(loaded->stream));
        // Its terms count too: which weights are kept is made of its data.
        stated.push_back(std::move(loaded->terms));
        chosenOnDigests += std::format("{}{}", chosenOnDigests.empty() ? "" : ",", loaded->sha256);
    }
    // The terms of all the data together. The recording kept apart counts: the example of the file holds frames of it.
    stated.push_back(validation->terms);
    const auto terms = termsTogether(stated);
    if (!terms) {
        return fail(ErrorCode::InvalidArgument, std::format("the terms of these recordings do not hold together in a weights file: {}", terms.error().message));
    }
    const auto silent = std::ranges::count_if(stated, [](const std::optional<Terms>& each) { return !each; });
    // What a file of weights of this training says of where it comes from, with what was measured of those weights.
    // Nothing here changes from one run to the next: the same recordings, options and seed give the same file.
    std::string from;
    for (const std::string& stream : described) {
        from += std::format("{}{}", from.empty() ? "" : "; ", stream);
    }
    const auto provenance = [&](const training::Measured& of) {
        std::map<std::string, std::string, std::less<>> about{
            {"trained_with", "worldbolt-train, the workshop's own trainer (worldbolt.training)"},
            {"steps", std::to_string(options.steps)},
            {"batch", std::to_string(options.batch)},
            {"seed", std::to_string(options.seed)},
            {"training_streams", from},
            {"validation_stream", validation->described},
            {"training_recordings_sha256", digests},
            {"validation_recording_sha256", validation->sha256},
            {"validation_mse", std::format("{:.8f}", of.learned)},
            {"validation_mse_persistence", std::format("{:.8f}", of.persistence)},
            {"validation_mse_shifted_persistence", std::format("{:.8f}", of.shifted)}};
        if (options.latentSteps > 1) {
            about["latent_steps"] = std::to_string(options.latentSteps);
        }
        if (*terms) {
            about.merge(entriesOf(**terms));
            if (silent != 0) {
                about["recordings_without_terms"] = std::format("{} of {}", silent, stated.size());
            }
        }
        return about;
    };
    std::size_t candidatesKept = 0;
    const unsigned threads = options.threads != 0 ? options.threads : std::max(1U, std::thread::hardware_concurrency());
    const training::Config config{.shape = shapeOf(options),
                                  .steps = options.steps,
                                  .batch = options.batch,
                                  .seed = options.seed,
                                  .workers = threads,
                                  .latentSteps = options.latentSteps};
    auto training = training::Training::create(config, streams);
    if (!training) {
        return std::unexpected(training.error());
    }
    std::size_t frames = 0;
    for (const training::Stream& stream : streams) {
        frames += stream.frames.size();
    }
    out << std::format("training    {} recordings, {} frames; a patch predictor {}; {} steps of {} samples, seed {}, {} threads\n", streams.size(),
                       frames, modelInWords(options), options.steps, options.batch, options.seed, threads);
    if (options.latentSteps > 1) {
        std::size_t still = 0;
        for (const training::Stream& stream : streams) {
            still += stream.columns.empty() || std::ranges::all_of(stream.columns, [](double moved) { return moved == 0.0; }) ? 1U : 0U;
        }
        out << std::format("  ahead     {} frames, the frames after the next predicted in the latent space; {} of the {} recordings have a probe that never moves, "
                           "the others only where it stays in place\n",
                           options.latentSteps, still, streams.size());
    }
    for (const std::string& stream : described) {
        out << std::format("  from      {}\n", stream);
    }
    out << std::format("validation  {}, {} frames\n", validation->described, validation->stream.frames.size());
    if (!unseen.empty()) {
        out << std::format("choice      among the steps measured, on {} recordings the training does not learn from: that they are of scenes it does not see is yours to know\n", unseen.size());
    }
    if (*terms) {
        out << std::format("terms       the weights will state {}: {}\n", (*terms)->licence, describeLimits(**terms));
        if ((*terms)->restricted()) {
            out << "            committed, such weights go in models/restricted (ADR-022)\n";
        }
    }
    if (silent != 0) {
        out << std::format("terms       not stated by {} of the {} recordings\n", silent, stated.size());
    }
    if (followed != nullptr && followed->begun) {
        followed->begun({.recordings = streams.size(), .frames = frames, .validationFrames = validation->stream.frames.size(), .unseen = unseen.size(), .threads = threads});
    }
    // With --loop, the candidates are compared as guides on seeds that are not those the chosen one is judged on.
    const auto comparisonSeed = firstComparisonSeed(options.loopSeed, options.loopRuns);
    if (options.loop && !comparisonSeed) {
        return std::unexpected(comparisonSeed.error());
    }
    const LoopConditions comparing{.firstSeed = comparisonSeed.value_or(0), .runs = options.loopRuns, .frames = options.loopFrames, .workers = threads};
    const LoopConditions judging{.firstSeed = options.loopSeed, .runs = options.loopRuns, .frames = options.loopFrames, .workers = threads};
    const ModelMaker persistence = [](double) -> Result<std::unique_ptr<WorldModel>> { return std::make_unique<PersistenceModel>(); };
    std::optional<LoopMeasured> persistenceCompared;
    if (options.loop) {
        auto reference = measureLoop(persistence, comparing);
        if (!reference) {
            return fail(reference.error().code, std::format("--loop: {}", reference.error().message));
        }
        persistenceCompared = std::move(*reference);
        out << std::format("in the loop the simulated arm, {} runs of {} frames (nothing real is moved); candidates compared on seeds {} to {}, where "
                           "persistence leaves the cavity {:.3f} mm off centre\n",
                           comparing.runs, comparing.frames, comparing.firstSeed, comparing.firstSeed + comparing.runs - 1, persistenceCompared->offset * 1e3);
    }
    struct Chosen {
        training::Weights<float> weights;
        std::uint64_t step{0};
        training::Measured measured;
        double figure{0.0}; ///< What it was chosen by: metres off centre, or a part of the best persistence.
        std::optional<OnUnseen> onUnseen;
    };
    std::optional<Chosen> chosen;
    const auto started = std::chrono::steady_clock::now();
    training::Measured measured;
    for (std::uint64_t step = 1; step <= options.steps; ++step) {
        const training::Losses losses = training->step();
        if (followed != nullptr && followed->stepped) {
            const auto& drawn = training->firstOfLastBatch();
            const bool goesOn = followed->stepped({.step = step,
                                                   .losses = losses,
                                                   .previous = drawn ? &drawn->stream->frames[drawn->last - 1] : nullptr,
                                                   .last = drawn ? &drawn->stream->frames[drawn->last] : nullptr,
                                                   .following = drawn ? &drawn->stream->frames[drawn->last + 1] : nullptr});
            if (!goesOn) {
                out << std::format("stopped     at step {} of {}: {}\n", step, options.steps,
                                   candidatesKept == 0 ? std::string{"nothing is written"}
                                                       : std::format("its weights are not written; the {} candidates kept before it stay", candidatesKept));
                return {};
            }
        }
        if (measuredAt(step)) {
            measured = training::measure(training->weights(), validation->stream, threads);
            std::optional<double> offset;
            std::optional<OnUnseen> onUnseen;
            bool bestSoFar = false;
            out << std::format("step {:6}  image loss {:.6f}  latent loss {:.6f}  {}validation MSE {:.6f}  (persistence {:.6f}, shifted persistence {:.6f})  weights {}",
                               step, losses.image, losses.latent, options.latentSteps > 1 ? std::format("ahead loss {:.6f}  ", losses.ahead) : std::string{},
                               measured.learned, measured.persistence, measured.shifted, digestOf(training->weights()));
            if (options.loop) {
                const auto maker = makerOf(training->weights());
                if (!maker) {
                    return std::unexpected(maker.error());
                }
                const auto guided = measureLoop(*maker, comparing);
                if (!guided) {
                    return std::unexpected(guided.error());
                }
                // Chosen on both: a candidate has to predict better than both persistences before how it guides counts.
                const bool predicts = predictsBetterThanBothPersistences(measured);
                const bool best = chosenOver(measured, guided->offset, chosen ? &chosen->figure : nullptr);
                out << std::format("  in the loop {:.3f} mm{}", guided->offset * 1e3,
                                   best ? ": the best so far" : predicts ? "" : ": not counted, its image error is not below both persistences");
                if (best) {
                    chosen = Chosen{.weights = training->weights(), .step = step, .measured = measured, .figure = guided->offset, .onUnseen = std::nullopt};
                }
                offset = guided->offset;
                bestSoFar = best;
            }
            if (!unseen.empty()) {
                onUnseen = measureOnUnseen(training->weights(), unseen, threads);
                bestSoFar = chosenOver(measured, onUnseen->part, chosen ? &chosen->figure : nullptr);
                out << std::format("  on the scenes it does not see {:.4f} of the best persistence, below both on {} of {}{}", onUnseen->part, onUnseen->below, unseen.size(),
                                   bestSoFar ? ": the best so far" : predictsBetterThanBothPersistences(measured) ? "" : ": not counted, its validation error is not below both persistences");
                if (bestSoFar) {
                    chosen = Chosen{.weights = training->weights(), .step = step, .measured = measured, .figure = onUnseen->part, .onUnseen = onUnseen};
                }
            }
            out << std::endl;
            std::filesystem::path keptIn;
            if (options.keepCandidates) {
                // The weights as they are at this step, with what was just measured of them: a file that says it is a
                // candidate, of which step of which training.
                std::map<std::string, std::string, std::less<>> about = provenance(measured);
                about["candidate_step"] = std::to_string(step);
                about["candidate"] = std::format("the weights of step {} of a training of {}, kept when they were measured, before the training ended", step, options.steps);
                if (offset) {
                    about["candidate_loop_offset_mm"] = std::format("{:.4f}", *offset * 1e3);
                }
                if (onUnseen) {
                    about["candidate_part_of_best_persistence"] = std::format("{:.6f}", onUnseen->part);
                    about["choice_recordings_sha256"] = chosenOnDigests; // what that figure was measured on
                }
                const auto candidate = weightsFile(training->weights(), validation->stream, std::move(about));
                if (!candidate) {
                    return std::unexpected(candidate.error());
                }
                keptIn = candidateFile(options.output, step);
                if (const auto written = writeNewWeights(keptIn, *candidate); !written) {
                    return std::unexpected(written.error());
                }
                ++candidatesKept;
                out << std::format("kept        the candidate of step {} in {}: {} bytes, sha256 {}\n", step, keptIn.string(), candidate->size(), compute::sha256(*candidate));
            }
            if (followed != nullptr && followed->candidate) {
                followed->candidate({.step = step,
                                     .measured = measured,
                                     .offsetMetres = offset,
                                     .persistenceOffsetMetres = persistenceCompared ? std::optional<double>{persistenceCompared->offset} : std::nullopt,
                                     .onUnseen = onUnseen,
                                     .best = bestSoFar,
                                     .file = keptIn});
            }
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if ((options.loop || !unseen.empty()) && !chosen) {
        return fail(ErrorCode::Unsupported, "no candidate had an image error below both persistences on the validation recording: nothing is written");
    }
    const training::Weights<float>& kept = chosen ? chosen->weights : training->weights();
    if (chosen) {
        measured = chosen->measured;
    }
    std::map<std::string, std::string, std::less<>> metadata = provenance(measured);
    if (chosen && chosen->onUnseen) {
        out << std::format("chosen      the weights of step {}, whose error is the smallest part of the best persistence on the {} recordings: {:.4f}, and below both on {}. They were chosen on "
                           "these: score them on others to know what they do on a scene never seen\n",
                           chosen->step, unseen.size(), chosen->onUnseen->part, chosen->onUnseen->below);
        metadata["chosen_step"] = std::to_string(chosen->step);
        metadata["chosen_on"] = std::format("the smallest error as a part of that of the best persistence, on average over {} recordings the training did not learn from; among the steps whose "
                                            "validation error is below both persistences",
                                            unseen.size());
        metadata["choice_recordings_sha256"] = chosenOnDigests;
        metadata["choice_part_of_best_persistence"] = std::format("{:.6f}", chosen->onUnseen->part);
        metadata["choice_below_both_persistences"] = std::format("{} of {}", chosen->onUnseen->below, unseen.size());
    } else if (chosen) {
        // The chosen candidate is judged on seeds none was compared on, beside persistence on the same.
        const auto maker = makerOf(chosen->weights);
        if (!maker) {
            return std::unexpected(maker.error());
        }
        const auto guided = measureLoop(*maker, judging);
        const auto reference = measureLoop(persistence, judging);
        if (!guided || !reference) {
            return std::unexpected(!guided ? guided.error() : reference.error());
        }
        const LoopDifference apart = difference(*guided, *reference);
        out << std::format("chosen      the weights of step {}, which guided best among the candidates that predict better than both persistences\n", chosen->step);
        out << std::format("judged      on seeds {} to {}: the cavity {:.3f} mm off centre, against {:.3f} mm with persistence: {:+.3f} mm, give or take {:.3f}\n",
                           judging.firstSeed, judging.firstSeed + judging.runs - 1, guided->offset * 1e3, reference->offset * 1e3, apart.mean * 1e3,
                           apart.standardError * 1e3);
        metadata["chosen_step"] = std::to_string(chosen->step);
        metadata["chosen_on"] = std::format("the simulated arm guided by the frame predicted, {} runs of {} frames, seeds {} to {}; among the steps whose validation "
                                            "error is below both persistences",
                                            comparing.runs, comparing.frames, comparing.firstSeed, comparing.firstSeed + comparing.runs - 1);
        metadata["loop_seeds"] = std::format("{} to {}", judging.firstSeed, judging.firstSeed + judging.runs - 1);
        metadata["loop_frames"] = std::to_string(judging.frames);
        metadata["loop_offset_mm"] = std::format("{:.4f}", guided->offset * 1e3);
        metadata["loop_offset_persistence_mm"] = std::format("{:.4f}", reference->offset * 1e3);
        metadata["loop_offset_difference_mm"] = std::format("{:+.4f}", apart.mean * 1e3);
        metadata["loop_offset_difference_standard_error_mm"] = std::format("{:.4f}", apart.standardError * 1e3);
    }
    const auto file = weightsFile(kept, validation->stream, std::move(metadata));
    if (!file) {
        return std::unexpected(file.error());
    }
    if (followed != nullptr && followed->mayWrite && !followed->mayWrite()) {
        out << std::format("stopped     after its last step, before its file was created: nothing is written\n");
        return {};
    }
    // The file is created only if it does not exist, at the moment it is written: one that appeared while the
    // training ran is not written over either.
    if (const auto written = writeNewWeights(options.output, *file); !written) {
        return std::unexpected(written.error());
    }
    out << std::format("trained     in {:.0f} s, {:.1f} ms a step\n", seconds, seconds * 1e3 / static_cast<double>(options.steps));
    out << std::format("weights     {}: {} bytes, sha256 {}\n", options.output.string(), file->size(), compute::sha256(*file));
    return {};
}

} // namespace worldbolt::app
