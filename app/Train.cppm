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
import worldbolt.recording;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.compute.tensor;
import worldbolt.compute.sha256;
import worldbolt.compute.safetensors;
import worldbolt.training;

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
    unsigned threads{0};      ///< 0: as many as the machine has.
    std::uint64_t report{1000}; ///< Measure on the validation recording every so many steps.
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
    "  --steps N           steps of the training (default: 6000)\n"
    "  --batch N           samples in a step (default: 16)\n"
    "  --seed N            what the training starts from and draws its samples with (default: 1)\n"
    "  --threads N         threads to compute with (default: those of the machine); the weights\n"
    "                      are the same for any number\n"
    "  --report N          measure on the validation recording every N steps (default: 1000)\n"
    "  --help              print this text\n";

[[nodiscard]] Result<TrainOptions> parseTrainOptions(std::span<const std::string_view> arguments) {
    TrainOptions options;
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
        } else if (argument == "--validation" || argument == "--output") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            (argument == "--validation" ? options.validation : options.output) = *text;
        } else if (argument == "--steps" || argument == "--batch" || argument == "--seed" || argument == "--threads" || argument == "--report") {
            const auto text = value();
            if (!text) {
                return std::unexpected(text.error());
            }
            const auto parsed = number(argument, *text, argument == "--seed" || argument == "--threads" ? 0 : 1);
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
            } else {
                options.report = *parsed;
            }
        } else if (argument.starts_with("--")) {
            return fail(ErrorCode::InvalidArgument, std::format("unknown option '{}'", argument));
        } else {
            options.recordings.emplace_back(argument);
        }
    }
    if (options.help) {
        return options;
    }
    if (options.recordings.empty() || options.validation.empty() || options.output.empty()) {
        return fail(ErrorCode::InvalidArgument, "a training needs recordings, --validation and --output");
    }
    return options;
}

/// A recording read whole, as a training takes it.
struct LoadedStream {
    training::Stream stream;
    std::string described; ///< Its name, the origin of its data, and whether it tells how the probe moved.
    std::string sha256;    ///< Of the file.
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
    metadata["format"] = weights.shape.actions ? PatchPredictor::formatWithActions : PatchPredictor::format;
    metadata["patch"] = std::to_string(weights.shape.patch);
    metadata["latent"] = std::to_string(weights.shape.latent);
    return compute::encodeSafetensors(*tensors, metadata);
}

/// Runs a training as the options ask and writes its weights. What it reads, measures and writes
/// is said in `out`.
[[nodiscard]] Result<void> runTraining(const TrainOptions& options, std::ostream& out) {
    std::error_code ignored;
    if (std::filesystem::exists(options.output, ignored)) {
        return fail(ErrorCode::InvalidArgument,
                    std::format("'{}' exists: a weights file is never written over, a new training is a new version", options.output.string()));
    }
    auto validation = loadStream(options.validation);
    if (!validation) {
        return std::unexpected(validation.error());
    }
    std::vector<training::Stream> streams;
    std::set<std::string> described;
    std::string digests;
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
        digests += std::format("{}{}", digests.empty() ? "" : ",", loaded->sha256);
    }
    // The recording kept apart is measured on and gives the example of the file: it has to fit the model too.
    if (const auto fit = training::fits({.actions = options.actions}, validation->stream); !fit) {
        return fail(fit.error().code, std::format("'{}': {}", options.validation.string(), fit.error().message));
    }
    const unsigned threads = options.threads != 0 ? options.threads : std::max(1U, std::thread::hardware_concurrency());
    const training::Config config{.shape = {.actions = options.actions},
                                  .steps = options.steps,
                                  .batch = options.batch,
                                  .seed = options.seed,
                                  .workers = threads};
    auto training = training::Training::create(config, streams);
    if (!training) {
        return std::unexpected(training.error());
    }
    std::size_t frames = 0;
    for (const training::Stream& stream : streams) {
        frames += stream.frames.size();
    }
    out << std::format("training    {} recordings, {} frames; a patch predictor {}; {} steps of {} samples, seed {}, {} threads\n", streams.size(),
                       frames, options.actions ? "told the motion of the probe" : "told nothing", options.steps, options.batch, options.seed, threads);
    for (const std::string& stream : described) {
        out << std::format("  from      {}\n", stream);
    }
    out << std::format("validation  {}, {} frames\n", validation->described, validation->stream.frames.size());
    const auto started = std::chrono::steady_clock::now();
    training::Measured measured;
    for (std::uint64_t step = 1; step <= options.steps; ++step) {
        const training::Losses losses = training->step();
        if (step % options.report == 0 || step == options.steps) {
            measured = training::measure(training->weights(), validation->stream, threads);
            out << std::format("step {:6}  image loss {:.6f}  latent loss {:.6f}  validation MSE {:.6f}  (persistence {:.6f}, shifted persistence {:.6f})\n",
                               step, losses.image, losses.latent, measured.learned, measured.persistence, measured.shifted)
                << std::flush;
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::string from;
    for (const std::string& stream : described) {
        from += std::format("{}{}", from.empty() ? "" : "; ", stream);
    }
    // Nothing here changes from one run to the next: the same recordings, options and seed give the same file.
    std::map<std::string, std::string, std::less<>> metadata{
        {"trained_with", "worldbolt-train, the workshop's own trainer (worldbolt.training)"},
        {"steps", std::to_string(options.steps)},
        {"batch", std::to_string(options.batch)},
        {"seed", std::to_string(options.seed)},
        {"training_streams", from},
        {"validation_stream", validation->described},
        {"training_recordings_sha256", digests},
        {"validation_recording_sha256", validation->sha256},
        {"validation_mse", std::format("{:.8f}", measured.learned)},
        {"validation_mse_persistence", std::format("{:.8f}", measured.persistence)},
        {"validation_mse_shifted_persistence", std::format("{:.8f}", measured.shifted)}};
    const auto file = weightsFile(training->weights(), validation->stream, std::move(metadata));
    if (!file) {
        return std::unexpected(file.error());
    }
    {
        // The file is created only if it does not exist, at the moment it is written: one that appeared while the
        // training ran is not written over either.
        std::ofstream written{options.output, std::ios::binary | std::ios::noreplace};
        if (!written) {
            return fail(ErrorCode::Io, std::format("cannot create '{}': it may have appeared during the training, and a weights file is never written over",
                                                   options.output.string()));
        }
        written.write(reinterpret_cast<const char*>(file->data()), static_cast<std::streamsize>(file->size()));
        written.close();
        if (!written) {
            return fail(ErrorCode::Io, std::format("cannot write '{}'", options.output.string()));
        }
    }
    out << std::format("trained     in {:.0f} s, {:.1f} ms a step\n", seconds, seconds * 1e3 / static_cast<double>(options.steps));
    out << std::format("weights     {}: {} bytes, sha256 {}\n", options.output.string(), file->size(), compute::sha256(*file));
    return {};
}

} // namespace worldbolt::app
