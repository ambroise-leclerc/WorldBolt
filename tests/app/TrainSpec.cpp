// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the workshop's trainer as its command line runs it: what it reads, the file
//       it writes and what that file says, and what it refuses.

import std;
import speclab;
import worldbolt.robot;
import worldbolt.core;
import worldbolt.recording;
import worldbolt.terms;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.models.filter;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;
import worldbolt.training;
import worldbolt.app.train;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

/// A recording of 16 frames of the synthetic source at 32 x 32. With `told`, it says that a column
/// covers a millimetre and that the probe moved a quarter of a column more at each frame.
void record(const std::filesystem::path& path, std::uint64_t seed, bool told, double metresPerColumn = 0.001, FrameGeometry geometry = {32, 32},
            std::map<std::string, std::string, std::less<>> terms = {}) {
    auto source = SyntheticUltrasoundSource::create({.geometry = geometry, .frameCount = 16, .seed = seed});
    Assertions::require(source.has_value(), "the synthetic source must be creatable");
    StreamDescription description = (*source)->description();
    description.metresPerColumn = metresPerColumn;
    description.terms = std::move(terms);
    auto writer = RecordingWriter::create(path, description, told);
    Assertions::require(writer.has_value(), "the recording must be creatable");
    for (std::uint64_t index = 0;; ++index) {
        const auto frame = (*source)->next();
        if (!frame) {
            break;
        }
        const Action action{.probeLateralMetres = 0.00025 * static_cast<double>(index)};
        Assertions::require(writer->write(*frame, told ? &action : nullptr).has_value(), "a frame must be written");
    }
    Assertions::require(writer->close().has_value(), "the recording must close");
}

std::vector<std::uint8_t> bytesOf(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    const std::vector<char> bytes{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    return {bytes.begin(), bytes.end()};
}

Frame frameOf(const compute::Tensor& tensor) {
    auto frame = Frame::create({static_cast<std::uint32_t>(tensor.shape()[1]), static_cast<std::uint32_t>(tensor.shape()[0])}, 0, Timestamp{});
    Assertions::require(frame.has_value(), "the frame must be creatable");
    std::ranges::copy(*tensor.floats(), frame->pixels().begin());
    return *frame;
}

const speclab::Register trainsFromTheCommandLine{"The trainer writes a weights file that says where it comes from, and that the engine reproduces", "app,integration", [] {
    return speclab::Test("APP-TRAIN-001")
        .Then("the same recordings, options and seed give the same file, and say the same digest of the weights at each measure; its example is reproduced by the engine; and a file that exists is not written over", [] {
            const TempFile told{"told.wbrec"};
            const TempFile untold{"untold.wbrec"};
            const TempFile apart{"apart.wbrec"};
            record(told.path(), 1, true);
            record(untold.path(), 2, false);
            record(apart.path(), 3, true);
            const TempFile first{"first.safetensors"};
            const TempFile second{"second.safetensors"};
            const auto parsed = parseTrainOptions(std::vector<std::string_view>{
                told.path().native(), untold.path().native(), "--validation", apart.path().native(), "--output", first.path().native(), "--actions",
                "--steps", "30", "--batch", "4", "--seed", "5", "--threads", "3", "--report", "10"});
            Assertions::require(parsed.has_value(), "the command line must be understood: {}", parsed ? "" : parsed.error().message);
            Assertions::assertTrue(parsed->recordings.size() == 2 && parsed->actions && parsed->steps == 30 && parsed->batch == 4 && parsed->seed == 5 &&
                                       parsed->threads == 3 && parsed->report == 10,
                                   "every option is read");
            std::ostringstream said;
            const auto trained = runTraining(*parsed, said);
            Assertions::require(trained.has_value(), "the training must run: {}", trained ? "" : trained.error().message);
            const std::string text = said.str();
            Assertions::assertTrue(text.contains("a patch predictor told the motion of the probe; 30 steps of 4 samples, seed 5, 3 threads") &&
                                       text.contains("synthetic pulsating cavity (synthetic, tells the motion of the probe)") &&
                                       text.contains("step     30") && text.contains("shifted persistence") && text.contains("sha256 "),
                                   std::format("what it did is said: {}", text));

            // On one thread, into another file: the same bytes.
            TrainOptions again = *parsed;
            again.output = second.path();
            again.threads = 1;
            std::ostringstream quiet;
            Assertions::require(runTraining(again, quiet).has_value(), "the second training must run");
            // At each measure both say the same digest of their weights, and another at each: where two trainings part is read from what they print.
            const auto digestsIn = [](const std::string& printed) {
                std::vector<std::string> found;
                constexpr std::string_view mark = ")  weights ";
                for (std::size_t at = printed.find(mark); at != std::string::npos; at = printed.find(mark, at + 1)) {
                    found.push_back(printed.substr(at + mark.size(), 16));
                }
                return found;
            };
            const std::vector<std::string> digests = digestsIn(text);
            Assertions::assertTrue(digests.size() == 3 && digests == digestsIn(quiet.str()) && std::set<std::string>{digests.begin(), digests.end()}.size() == 3 &&
                                       std::ranges::all_of(digests, [](const std::string& digest) { return digest.find_first_not_of("0123456789abcdef") == std::string::npos; }),
                                   "the same weights at each of the three measures, and others at each");
            const TempFile third{"third.safetensors"};
            TrainOptions other = *parsed;
            other.output = third.path();
            other.seed = 6;
            std::ostringstream differs;
            Assertions::require(runTraining(other, differs).has_value(), "a training of another seed must run");
            Assertions::assertTrue(digestsIn(differs.str()).size() == 3 && digestsIn(differs.str()) != digests, "another seed gives other weights, and says so");
            const std::vector<std::uint8_t> bytes = bytesOf(first.path());
            Assertions::assertTrue(!bytes.empty() && bytes == bytesOf(second.path()), "the same recordings, options and seed give the same file, on any number of threads");

            // What the file says of itself.
            const auto weights = compute::parseSafetensors(bytes);
            Assertions::require(weights.has_value(), "the file must be read: {}", weights ? "" : weights.error().message);
            const auto says = [&](std::string_view key) {
                const auto found = weights->metadata.find(key);
                return found != weights->metadata.end() ? found->second : std::string{};
            };
            Assertions::assertEqual(std::string{PatchPredictor::formatWithActions}, says("format"));
            Assertions::assertTrue(says("patch") == "8" && says("latent") == "64" && says("steps") == "30" && says("batch") == "4" && says("seed") == "5",
                                   "the shape of the model and how it was trained");
            Assertions::assertTrue(says("trained_with").contains("worldbolt-train"), "what trained it");
            Assertions::assertEqual("synthetic pulsating cavity (synthetic); synthetic pulsating cavity (synthetic, tells the motion of the probe)",
                                    says("training_streams"));
            Assertions::assertTrue(says("validation_stream").contains("tells the motion of the probe"), "the stream it was measured on");
            Assertions::assertTrue(says("training_recordings_sha256").size() == 64 + 1 + 64 && says("validation_recording_sha256").size() == 64,
                                   "the digests of the recordings");
            for (const std::string_view figure : {"validation_mse", "validation_mse_persistence", "validation_mse_shifted_persistence"}) {
                double value = -1.0;
                const std::string written = says(figure);
                Assertions::assertTrue(std::from_chars(written.data(), written.data() + written.size(), value).ec == std::errc{} && value > 0.0,
                                       std::format("{} is a figure", figure));
            }

            // Its example, reproduced by the engine.
            const compute::Tensor* previous = weights->find("golden.previous");
            const compute::Tensor* last = weights->find("golden.last");
            const compute::Tensor* output = weights->find("golden.output");
            const compute::Tensor* motion = weights->find("golden.motion");
            Assertions::require(previous != nullptr && last != nullptr && output != nullptr && motion != nullptr, "the file carries an example, with its motion");
            const auto moved = *motion->floats();
            Assertions::assertTrue(moved.size() == 2 && moved[0] == 2.75F && moved[1] == 3.0F,
                                   "the motion of the example is that of the validation recording around its frame 11: a quarter of a column a frame");
            auto model = PatchPredictor::create(*weights, std::make_shared<const compute::ReferenceBackend>());
            Assertions::require(model.has_value(), "the engine must take the weights");
            const auto computed = (*model)->step(frameOf(*previous), frameOf(*last), {.toLast = moved[0], .toNext = moved[1]});
            Assertions::require(computed.has_value(), "the engine must compute the example");
            float largest = 0.0F;
            for (std::size_t i = 0; i < computed->pixels().size(); ++i) {
                largest = std::max(largest, std::abs(computed->pixels()[i] - (*output->floats())[i]));
            }
            Assertions::require(largest <= 1e-5F, "the largest difference is {}, above the tolerance of 1e-5", largest);

            // A file that exists is never written over.
            const auto over = runTraining(*parsed, quiet);
            Assertions::require(!over.has_value() && over.error().code == ErrorCode::InvalidArgument && over.error().message.contains("never written over"),
                                "a weights file that exists is not written over");
            Assertions::assertTrue(bytes == bytesOf(first.path()), "and is left as it was");

            // Told nothing, the model is of the first format and its example has no motion.
            const TempFile plain{"plain.safetensors"};
            TrainOptions untoldOptions = *parsed;
            untoldOptions.actions = false;
            untoldOptions.output = plain.path();
            Assertions::require(runTraining(untoldOptions, quiet).has_value(), "the training told nothing must run");
            const auto plainWeights = compute::parseSafetensors(bytesOf(plain.path()));
            Assertions::require(plainWeights.has_value(), "its file must be read");
            Assertions::assertTrue(plainWeights->metadata.at("format") == PatchPredictor::format && plainWeights->find("golden.motion") == nullptr,
                                   "a model told nothing is of the first format");
        })
        .Then("what cannot be trained from is refused with the reason", [] {
            const auto parse = [](std::initializer_list<std::string_view> arguments) { return parseTrainOptions(std::vector<std::string_view>{arguments}); };
            Assertions::assertTrue(parse({"--help"}).has_value() && parse({"--help"})->help, "help needs nothing else");
            for (const auto& arguments : std::initializer_list<std::initializer_list<std::string_view>>{
                     {},
                     {"a.wbrec", "--validation", "v.wbrec"},
                     {"a.wbrec", "--output", "w.safetensors"},
                     {"--validation", "v.wbrec", "--output", "w.safetensors"},
                     {"a.wbrec", "--validation", "v.wbrec", "--output", "w.safetensors", "--steps", "0"},
                     {"a.wbrec", "--validation", "v.wbrec", "--output", "w.safetensors", "--batch", "many"},
                     {"a.wbrec", "--validation", "v.wbrec", "--output", "w.safetensors", "--steps"},
                     {"a.wbrec", "--validation", "v.wbrec", "--output", "w.safetensors", "--faster"}}) {
                const auto refused = parse(arguments);
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument, "a command line that cannot be run is refused");
            }
            // A recording that tells a motion in metres and not what a column covers could move no image.
            const TempFile scaleless{"scaleless.wbrec"};
            record(scaleless.path(), 4, true, 0.0);
            const auto loaded = loadStream(scaleless.path());
            Assertions::require(!loaded.has_value() && loaded.error().code == ErrorCode::Format && loaded.error().message.contains("what a column covers"),
                                "a motion without the width of a column is refused");
            // A recording that is told nothing is read with no motion, and one that is with its motion in columns.
            const TempFile told{"told.wbrec"};
            const TempFile untold{"untold.wbrec"};
            record(told.path(), 1, true);
            record(untold.path(), 1, false);
            const auto withMotion = loadStream(told.path());
            const auto without = loadStream(untold.path());
            Assertions::require(withMotion.has_value() && without.has_value(), "both recordings are read");
            Assertions::assertTrue(without->stream.columns.empty() && without->stream.frames.size() == 16, "nothing told, nothing read");
            Assertions::assertTrue(withMotion->stream.columns.size() == 16 && withMotion->stream.columns[4] == 1.0, "a millimetre is a column of this recording");
            Assertions::assertTrue(withMotion->sha256.size() == 64 && withMotion->sha256 != without->sha256, "each has the digest of its file");
            // A recording kept apart that the model cannot take is refused before anything is trained or written.
            const TempFile odd{"odd.wbrec"};
            const TempFile never{"never.safetensors"};
            record(odd.path(), 5, true, 0.001, {36, 36});
            TrainOptions misfit;
            misfit.recordings = {told.path()};
            misfit.validation = odd.path();
            misfit.output = never.path();
            misfit.steps = 2;
            std::ostringstream unsaid;
            const auto unfit = runTraining(misfit, unsaid);
            Assertions::require(!unfit.has_value() && unfit.error().code == ErrorCode::InvalidArgument && unfit.error().message.contains("multiples of 8"),
                                "a validation recording whose sides are not multiples of the patch is refused");
            Assertions::assertTrue(!unsaid.str().contains("step") && !std::filesystem::exists(never.path()), "nothing was trained and nothing written");
            // Recordings of two sizes are refused too.
            const TempFile small{"small.wbrec"};
            record(small.path(), 6, true, 0.001, {16, 16});
            misfit.recordings = {told.path(), small.path()};
            misfit.validation = untold.path();
            const auto mixed = runTraining(misfit, unsaid);
            Assertions::require(!mixed.has_value() && mixed.error().message.contains("one geometry"), "recordings of two geometries are refused");
            // The recording kept apart is not among those learned from, under its own name or another.
            const TempFile copy{"copy.wbrec"};
            std::filesystem::copy_file(told.path(), copy.path());
            misfit.recordings = {untold.path(), copy.path()};
            misfit.validation = told.path();
            const auto overlap = runTraining(misfit, unsaid);
            Assertions::require(!overlap.has_value() && overlap.error().code == ErrorCode::InvalidArgument && overlap.error().message.contains("kept out of its training"),
                                "a validation recording that is also learned from is refused");
            Assertions::assertTrue(!std::filesystem::exists(never.path()), "and nothing is written");
            TrainOptions missing;
            missing.recordings = {told.path()};
            missing.validation = "/nonexistent/validation.wbrec";
            missing.output = "/nonexistent/weights.safetensors";
            std::ostringstream quiet;
            Assertions::assertTrue(!runTraining(missing, quiet).has_value(), "a validation recording that cannot be read stops the training");
        })
        .Execute();
}};

const speclab::Register weightsKeepTheTerms{"Weights state the terms of the recordings they were trained on", "app,integration", [] {
    return speclab::Test("APP-TRAIN-003")
        .Then("the file and each candidate state every licence and every limit of the recordings, that of the one kept apart included, and how many recordings state none; without any, they state none; what would not be told whole stops the training before it starts", [] {
            using Entries = std::map<std::string, std::string, std::less<>>;
            const TempFile own{"own.wbrec"};
            const TempFile brought{"brought.wbrec"};
            const TempFile apart{"apart.wbrec"};
            const TempFile ownApart{"own-apart.wbrec"};
            const Entries setA{{"licence", "CC BY-NC-SA 4.0"}, {"licence_from", "Set A 1"}, {"licence_limits", "non-commercial, share-alike"}, {"licence_read", "2026-12-24"}};
            record(own.path(), 1, false);
            record(brought.path(), 2, false, 0.001, {32, 32}, setA);
            record(apart.path(), 3, false, 0.001, {32, 32}, {{"licence", "CC BY 4.0"}, {"licence_from", "Set B 2"}, {"licence_limits", "attribution"}, {"licence_read", "2026-12-25"}});
            record(ownApart.path(), 4, false);
            const TempFile folder{"with-terms"};
            std::filesystem::remove_all(folder.path());
            std::filesystem::create_directory(folder.path());
            TrainOptions options;
            options.recordings = {own.path(), brought.path()};
            options.validation = apart.path();
            options.output = folder.path() / "both.safetensors";
            options.steps = 4;
            options.batch = 2;
            options.report = 2;
            options.keepCandidates = true;
            const auto trained = [](const TrainOptions& with) {
                std::ostringstream out;
                const auto done = runTraining(with, out);
                Assertions::require(done.has_value(), "the training must run: {}", done ? "" : done.error().message);
                return out.str();
            };
            const std::string said = trained(options);
            Assertions::assertTrue(said.contains("terms       the weights will state CC BY-NC-SA 4.0; CC BY 4.0: not for commercial use; what is made of them is shared under the same licence; "
                                                 "whoever made the data is credited\n            committed, such weights go in models/restricted") &&
                                       said.contains("terms       not stated by 1 of the 3 recordings"),
                                   std::format("what the weights will state is said before they are made: {}", said));
            for (const std::filesystem::path& file : {options.output, candidateFile(options.output, 2)}) {
                const auto weights = compute::readSafetensors(file);
                Assertions::require(weights.has_value(), "the weights are read");
                const auto terms = termsOf(weights->metadata);
                Assertions::require(terms.has_value() && *terms == Terms{.licence = "CC BY-NC-SA 4.0; CC BY 4.0",
                                                                         .limits = std::vector<std::string>{"non-commercial", "share-alike", "attribution"},
                                                                         .from = "Set A 1; Set B 2",
                                                                         .read = "2026-12-24, 2026-12-25"} &&
                                        weights->metadata.at("recordings_without_terms") == "1 of 3",
                                    "'{}' states the terms of all of them", file.filename().string());
            }

            // Without terms: nothing is stated, and that is said.
            TrainOptions ownOnly = options;
            ownOnly.recordings = {own.path()};
            ownOnly.validation = ownApart.path();
            ownOnly.output = folder.path() / "own.safetensors";
            ownOnly.keepCandidates = false;
            Assertions::assertTrue(trained(ownOnly).contains("terms       not stated by 2 of the 2 recordings"), "a silence is told as one");
            const auto silent = compute::readSafetensors(ownOnly.output);
            Assertions::assertTrue(silent.has_value() && !silent->metadata.contains("licence") && !silent->metadata.contains("recordings_without_terms"), "and the file states nothing");

            // Terms that no line can hold: nothing is trained, and nothing is written.
            TrainOptions tooMany = options;
            tooMany.keepCandidates = false;
            tooMany.output = folder.path() / "never.safetensors";
            std::vector<std::unique_ptr<TempFile>> kept;
            for (std::uint64_t i = 0; i < 4; ++i) {
                kept.push_back(std::make_unique<TempFile>(std::format("long-{}.wbrec", i)));
                record(kept.back()->path(), 10 + i, false, 0.001, {32, 32}, {{"licence", std::format("{} {}", i, std::string(100, 'x'))}});
                tooMany.recordings.push_back(kept.back()->path());
            }
            std::ostringstream quiet;
            const auto refused = runTraining(tooMany, quiet);
            Assertions::require(!refused.has_value() && refused.error().message.contains("do not hold together") && !quiet.str().contains("step ") &&
                                    !std::filesystem::exists(tooMany.output),
                                "terms that cannot be told whole make no weights: {}", refused ? "" : refused.error().message);
            std::filesystem::remove_all(folder.path());
        })
        .Execute();
}};

const speclab::Register keepsItsCandidates{"A training keeps each of its candidates as a weights file, when it is asked to", "app,integration", [] {
    return speclab::Test("APP-TRAIN-002")
        .Then("each step the weights are measured at has a file of its own, which says which step of which training it is and what was measured of it, and which the engine computes; the file the training writes at its end is the same bytes as without; a file where a candidate would go stops the training before it starts; stopped, the candidates kept stay", [] {
            const TempFile told{"told.wbrec"};
            const TempFile apart{"apart.wbrec"};
            record(told.path(), 1, true);
            record(apart.path(), 3, true);
            const TempFile plain{"plain.safetensors"};
            const TempFile kept{"kept.safetensors"};
            const auto parsed = parseTrainOptions(std::vector<std::string_view>{told.path().native(), "--validation", apart.path().native(), "--output", kept.path().native(),
                                                                               "--actions", "--steps", "25", "--batch", "4", "--report", "10", "--threads", "2", "--candidates"});
            Assertions::require(parsed.has_value() && parsed->keepCandidates, "the command line must be understood: {}", parsed ? "" : parsed.error().message);
            // The steps measured: 10, 20, and 25, the last.
            const std::array<std::uint64_t, 3> steps{10, 20, 25};
            const auto files = [&] {
                std::vector<std::filesystem::path> all;
                for (const std::uint64_t step : steps) {
                    all.push_back(candidateFile(kept.path(), step));
                }
                return all;
            };
            const auto clean = [&] {
                for (const std::filesystem::path& file : files()) {
                    std::filesystem::remove(file);
                }
            };
            clean();
            Assertions::assertEqual(std::string{"kept-step10.safetensors"}, candidateFile(kept.path(), 10).filename().string().substr(candidateFile(kept.path(), 10).filename().string().find("kept")));

            std::ostringstream said;
            Assertions::require(runTraining(*parsed, said).has_value(), "the training must run: {}", said.str());
            TrainOptions without = *parsed;
            without.keepCandidates = false;
            without.output = plain.path();
            std::ostringstream quiet;
            Assertions::require(runTraining(without, quiet).has_value(), "the same training without its candidates must run");
            Assertions::assertTrue(bytesOf(kept.path()) == bytesOf(plain.path()), "what the training writes at its end is the same file, candidates kept or not");
            Assertions::assertTrue(!quiet.str().contains("kept  ") && !std::filesystem::exists(candidateFile(plain.path(), 10)), "and without the option nothing else is written");

            std::vector<std::vector<std::uint8_t>> bytes;
            for (const std::uint64_t step : steps) {
                const std::filesystem::path file = candidateFile(kept.path(), step);
                Assertions::require(std::filesystem::exists(file) && said.str().contains(std::format("kept        the candidate of step {} in {}", step, file.string())),
                                    "the candidate of step {} is kept, and it is said", step);
                bytes.push_back(bytesOf(file));
                const auto weights = compute::parseSafetensors(bytes.back());
                Assertions::require(weights.has_value(), "the candidate must be read: {}", weights ? "" : weights.error().message);
                const auto says = [&](std::string_view key) {
                    const auto found = weights->metadata.find(key);
                    return found != weights->metadata.end() ? found->second : std::string{};
                };
                Assertions::assertTrue(says("candidate_step") == std::to_string(step) && says("steps") == "25" &&
                                           says("candidate") == std::format("the weights of step {} of a training of 25, kept when they were measured, before the training ended", step) &&
                                           says("trained_with").contains("worldbolt-train") && says("validation_recording_sha256").size() == 64,
                                       std::format("the candidate of step {} says what it is", step));
                // What it says was measured of it is what the training said at that step.
                const std::string error = says("validation_mse");
                double measuredError = -1.0;
                Assertions::require(std::from_chars(error.data(), error.data() + error.size(), measuredError).ec == std::errc{}, "its error is a figure: {}", error);
                Assertions::assertTrue(said.str().contains(std::format("step {:6}  ", step)) && said.str().contains(std::format("validation MSE {:.6f}", measuredError)),
                                       std::format("its error is the one the training printed at step {}: {}", step, error));
                // The engine takes it, and computes its own example.
                auto model = PatchPredictor::create(*weights, std::make_shared<const compute::ReferenceBackend>());
                Assertions::require(model.has_value(), "the engine must take the candidate of step {}", step);
            }
            Assertions::assertTrue(bytes[0] != bytes[1] && bytes[1] != bytes[2], "the candidates are the weights of different steps");
            // The last candidate is the weights the training wrote: the same tensors, in a file that says it is a candidate.
            const auto last = compute::parseSafetensors(bytes[2]);
            const auto final = compute::parseSafetensors(bytesOf(kept.path()));
            Assertions::require(last.has_value() && final.has_value(), "both files must be read");
            const compute::Tensor* lastWeight = last->find("golden.output");
            const compute::Tensor* finalWeight = final->find("golden.output");
            Assertions::require(lastWeight != nullptr && finalWeight != nullptr && std::ranges::equal(*lastWeight->floats(), *finalWeight->floats()),
                                "the candidate of the last step predicts what the written weights predict");
            Assertions::assertTrue(!final->metadata.contains("candidate_step"), "and the file the training wrote is not said to be a candidate");

            // A file where a candidate would go: the training does not start, and nothing is written.
            std::filesystem::remove(kept.path());
            std::filesystem::remove(candidateFile(kept.path(), 10));
            std::filesystem::remove(candidateFile(kept.path(), 25));
            std::ostringstream third;
            const auto refused = runTraining(*parsed, third);
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument &&
                                    refused.error().message.contains(candidateFile(kept.path(), 20).string()) && refused.error().message.contains("candidate of step 20 would be kept"),
                                "a file where a candidate would be kept stops the training before it starts");
            Assertions::assertTrue(!std::filesystem::exists(kept.path()) && !std::filesystem::exists(candidateFile(kept.path(), 10)) && bytesOf(candidateFile(kept.path(), 20)) == bytes[1],
                                   "nothing was written, and the file that was there is as it was");

            // Stopped after its first candidate: its weights are not written, the candidate kept stays, and it is said.
            clean();
            TrainingFollowed followed;
            followed.stepped = [](const TrainingFollowed::Stepped& step) { return step.step < 15; };
            std::vector<std::filesystem::path> toldOf;
            followed.candidate = [&](const TrainingFollowed::Candidate& candidate) { toldOf.push_back(candidate.file); };
            std::ostringstream fourth;
            Assertions::require(runTraining(*parsed, fourth, &followed).has_value(), "a training that is stopped ends without an error");
            Assertions::assertTrue(fourth.str().contains("stopped     at step 15 of 25: its weights are not written; the 1 candidates kept before it stay") &&
                                       !std::filesystem::exists(kept.path()) && bytesOf(candidateFile(kept.path(), 10)) == bytes[0] &&
                                       !std::filesystem::exists(candidateFile(kept.path(), 20)),
                                   fourth.str());
            Assertions::assertTrue(toldOf == std::vector<std::filesystem::path>{candidateFile(kept.path(), 10)}, "whoever follows the training is told the file of each candidate");
            clean();
            // A weights file that cannot be written whole is not left behind, and one that exists is not touched.
            const std::array<std::uint8_t, 4> some{1, 2, 3, 4};
            if (std::filesystem::exists("/dev/full")) {
                const auto full = writeNewWeights("/dev/full", some);
                Assertions::assertTrue(!full.has_value() && full.error().message.contains("never written over"), "a name that is taken is not written to");
            }
            const TempFile whole{"whole.safetensors"};
            Assertions::require(writeNewWeights(whole.path(), some).has_value() && bytesOf(whole.path()) == std::vector<std::uint8_t>{1, 2, 3, 4}, "a new file holds what it was given");
            const auto again = writeNewWeights(whole.path(), std::array<std::uint8_t, 1>{9});
            Assertions::assertTrue(!again.has_value() && again.error().code == ErrorCode::Io && bytesOf(whole.path()).size() == 4, "and is not written over");
            Assertions::assertTrue(!writeNewWeights("/nonexistent/folder/none.safetensors", some).has_value() && !std::filesystem::exists("/nonexistent/folder/none.safetensors"),
                                   "a file that cannot be created leaves nothing");
            // The option is of a training only.
            const auto notATraining = parseTrainOptions(std::vector<std::string_view>{"--judge", kept.path().native(), "--candidates"});
            Assertions::assertTrue(!notATraining.has_value() && notATraining.error().message.contains("--candidates is only used with a training"), "judging keeps no candidate");
        })
        .Execute();
}};

const speclab::Register measuresAhead{"Weights are measured several frames ahead, beside the last frame", "app,integration", [] {
    return speclab::Test("APP-AHEAD-001")
        .Then("one frame ahead, carried in the latent space and through images are the same figure, that of a step; the last frame's error is that of the frames so many apart; a recording whose probe moves, or too short, is refused", [] {
            const TempFile still{"still.wbrec"};
            const TempFile moving{"moving.wbrec"};
            record(still.path(), 21, false);
            record(moving.path(), 22, true);
            const std::vector<std::filesystem::path> weights{std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v3.safetensors",
                                                             std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors"};
            const std::vector<std::filesystem::path> recordings{still.path()};
            const auto measured = measureAhead(weights, recordings, 3, 2);
            Assertions::require(measured.has_value(), "the weights must be measured ahead: {}", measured ? "" : measured.error().message);
            // 16 frames: a prediction starts from frames 0 and 1 up to frames 11 and 12, which have three frames after them.
            Assertions::assertEqual(12U, measured->starts);
            Assertions::require(measured->persistence.size() == 3 && measured->inLatents.size() == 2 && measured->throughImages.size() == 2 &&
                                    measured->inLatents[1].size() == 3,
                                "a figure for each of three frames ahead, for the last frame and for each weights file both ways");
            for (std::size_t file = 0; file < 2; ++file) {
                Assertions::assertEqual(measured->inLatents[file][0], measured->throughImages[file][0]);
                Assertions::assertTrue(measured->inLatents[file][1] != measured->throughImages[file][1], "two frames ahead the two ways differ");
                Assertions::assertTrue(std::ranges::all_of(measured->inLatents[file], [](double error) { return error > 0.0; }), "every figure is an error");
            }
            // The error of the last frame, by hand from the recording.
            auto reader = RecordingReader::open(still.path());
            Assertions::require(reader.has_value(), "the recording must open");
            std::vector<Frame> frames;
            for (auto frame = reader->next(); frame; frame = reader->next()) {
                frames.push_back(std::move(*frame));
            }
            for (std::size_t ahead = 1; ahead <= 3; ++ahead) {
                double sum = 0.0;
                for (std::size_t last = 1; last + 3 < frames.size(); ++last) {
                    double squares = 0.0;
                    for (std::size_t i = 0; i < frames[last].pixels().size(); ++i) {
                        const double difference = static_cast<double>(frames[last].pixels()[i]) - static_cast<double>(frames[last + ahead].pixels()[i]);
                        squares += difference * difference;
                    }
                    sum += squares / static_cast<double>(frames[last].pixels().size());
                }
                Assertions::assertNear(sum / 12.0, measured->persistence[ahead - 1], 1e-12, "the last frame's error is that of frames so many apart");
                // The recent filter, given the recording from its first frame.
                RecentFilterModel filter;
                double filtered = 0.0;
                for (std::size_t last = 0; last + 3 < frames.size(); ++last) {
                    Assertions::require(filter.observe(frames[last]).has_value(), "the filter must observe");
                    if (last != 0) {
                        filtered += meanSquaredError(*filter.predict(static_cast<std::uint32_t>(ahead)), frames[last + ahead]).value();
                    }
                }
                Assertions::assertNear(filtered / 12.0, measured->recentFilter[ahead - 1], 1e-9, "the recent filter's error is that of what it predicts from the frames before");
            }
            const auto again = measureAhead(weights, recordings, 3, 1);
            Assertions::require(again.has_value(), "the same must be measured on one thread");
            Assertions::assertTrue(again->inLatents == measured->inLatents && again->throughImages == measured->throughImages && again->persistence == measured->persistence && again->recentFilter == measured->recentFilter,
                                   "the figures do not depend on the threads");

            Assertions::assertTrue(!measured->moves && measured->displaced == measured->persistence, "a last frame displaced by nothing is the last frame");

            // Where the probe moves, every way is told how: one frame ahead both are still the figure of a step.
            const std::vector<std::filesystem::path> moved{moving.path()};
            const auto swept = measureAhead(weights, moved, 3, 2);
            Assertions::require(swept.has_value() && swept->moves && swept->displaced.size() == 3, "weights are measured ahead under a probe that moves: {}", swept ? "" : swept.error().message);
            Assertions::assertTrue(swept->displaced != swept->persistence, "the last frame displaced is another reference than the last frame");
            Assertions::assertEqual(swept->inLatents[1][0], swept->throughImages[1][0]);
            const auto loaded = loadStream(moving.path());
            const auto sixth = PatchPredictor::load(weights[1], std::make_shared<compute::ReferenceBackend>());
            Assertions::require(loaded.has_value() && sixth.has_value(), "the recording and the weights must be read");
            const training::Stream& stream = loaded->stream;
            double byHand = 0.0;
            double displacedByHand = 0.0;
            for (std::size_t last = 1; last + 3 < stream.frames.size(); ++last) {
                const auto ahead = (*sixth)->ahead(stream.frames[last - 1], stream.frames[last], 3, stream.motionAt(last), std::array{stream.columns[last + 2], stream.columns[last + 3]});
                Assertions::require(ahead.has_value(), "three frames ahead must be computed");
                byHand += meanSquaredError(ahead->back(), stream.frames[last + 3]).value();
                displacedByHand += meanSquaredError(shiftedAcross(stream.frames[last], stream.columns[last + 1] + stream.columns[last + 2] + stream.columns[last + 3]), stream.frames[last + 3]).value();
            }
            Assertions::assertNear(byHand / 12.0, swept->inLatents[1][2], 1e-9, "the figure is that of the model told every motion");
            Assertions::assertNear(displacedByHand / 12.0, swept->displaced[2], 1e-9, "and that of the last frame displaced by all of them");
            const auto tooFar = measureAhead(weights, recordings, 15, 1);
            Assertions::require(!tooFar.has_value() && tooFar.error().message.contains("17 frames at least"), "fifteen frames ahead need more than sixteen frames");

            TrainOptions options;
            options.ahead = weights;
            options.aheadOn = recordings;
            options.horizon = 2;
            options.threads = 2;
            std::ostringstream said;
            Assertions::require(runLookingAhead(options, said).has_value(), "the measure must run from the options");
            const std::string text = said.str();
            Assertions::assertTrue(text.contains("ahead       on 1 recordings whose probe does not move, from 13 pairs of frames") && text.contains("the last frame") && text.contains("the recent filter ") &&
                                       text.contains("patch-predictor-v6.safetensors, carried in the latent space") &&
                                       text.contains("patch-predictor-v6.safetensors, through its own images"),
                                   std::format("what was measured is said: {}", text));

            const auto parse = [](std::initializer_list<std::string_view> arguments) { return parseTrainOptions(std::vector<std::string_view>{arguments}); };
            const auto parsed = parse({"--ahead", "a.safetensors", "b.safetensors", "--on", "x.wbrec", "--horizon", "6"});
            Assertions::require(parsed.has_value() && parsed->ahead.size() == 2 && parsed->aheadOn.size() == 1 && parsed->horizon == 6 && parsed->score.empty(),
                                "weights, then the recordings to measure them on, and how far ahead");
            Assertions::assertEqual(4U, parse({"--ahead", "a.safetensors", "--on", "x.wbrec"})->horizon);
            Assertions::assertTrue(!parse({"--ahead", "a.safetensors"}).has_value() && !parse({"--ahead", "--on", "x.wbrec"}).has_value() &&
                                       !parse({"--ahead", "a.safetensors", "--on", "x.wbrec", "--horizon", "17"}).has_value() &&
                                       !parse({"--ahead", "a.safetensors", "--on", "x.wbrec", "--horizon", "0"}).has_value() &&
                                       !parse({"x.wbrec", "--validation", "v.wbrec", "--output", "o.safetensors", "--horizon", "3"}).has_value(),
                                   "weights without recordings, recordings without weights, a horizon out of 1 to 16, and a horizon with a training are refused");
            const auto training = parse({"x.wbrec", "--validation", "v.wbrec", "--output", "o.safetensors", "--latent-steps", "3"});
            Assertions::require(training.has_value() && training->latentSteps == 3, "a training is asked for three frames ahead");
            Assertions::assertEqual(1U, parse({"x.wbrec", "--validation", "v.wbrec", "--output", "o.safetensors"})->latentSteps);
            Assertions::assertTrue(!parse({"x.wbrec", "--validation", "v.wbrec", "--output", "o.safetensors", "--latent-steps", "0"}).has_value() &&
                                       !parse({"x.wbrec", "--validation", "v.wbrec", "--output", "o.safetensors", "--latent-steps", "17"}).has_value(),
                                   "a training is 1 to 16 frames ahead");
        })
        .Execute();
}};

const speclab::Register trainsOtherSizes{"The trainer is asked for a model of another size, that sees around its patches", "app,integration", [] {
    return speclab::Test("APP-TRAIN-006")
        .Then("the file says the format, the margin and the latent asked for, and the engine reads them and gives the example of the file; without them a training is as it was; and sizes no model has, or asked without a training, are refused", [] {
            const TempFile stream{"sizes.wbrec"};
            const TempFile apart{"sizes-apart.wbrec"};
            record(stream.path(), 1, true);
            record(apart.path(), 3, true);
            const TempFile output{"sizes.safetensors"};
            const auto parsed = parseTrainOptions(std::vector<std::string_view>{stream.path().native(), "--validation", apart.path().native(), "--output", output.path().native(), "--actions", "--margin", "2",
                                                                                "--latent", "32", "--steps", "10", "--batch", "2", "--report", "10", "--threads", "2"});
            Assertions::require(parsed.has_value() && parsed->margin == 2 && parsed->latent == 32, "the sizes are read: {}", parsed ? "" : parsed.error().message);
            std::ostringstream said;
            const auto trained = runTraining(*parsed, said);
            Assertions::require(trained.has_value(), "the training must run: {}", trained ? "" : trained.error().message);
            Assertions::assertTrue(said.str().contains("told the motion of the probe, that sees 2 pixels around each patch, with latents of 32 numbers; 10 steps"), said.str());
            const auto weights = compute::readSafetensors(output.path());
            Assertions::require(weights.has_value(), "the file must be read");
            Assertions::assertTrue(weights->metadata.at("format") == PatchPredictor::formatWithMargin && weights->metadata.at("margin") == "2" && weights->metadata.at("latent") == "32", "it says its sizes");
            const auto model = PatchPredictor::create(*weights, std::make_shared<const compute::ReferenceBackend>());
            Assertions::require(model.has_value(), "the engine must take it: {}", model ? "" : model.error().message);
            const PatchPredictor::Bricks bricks = (*model)->bricks();
            Assertions::assertTrue(bricks.margin == 2 && bricks.seen == 144 && bricks.latent == 32 && bricks.encoderHidden == 64 && bricks.predictorHidden == 96 && bricks.decoderHidden == 64, "a latent half as long, and hidden layers half as wide");
            const auto frameOf = [&](std::string_view name) {
                auto frame = Frame::create({32, 32}, 0, Timestamp{});
                std::ranges::copy(*weights->find(name)->floats(), frame->pixels().begin());
                return *frame;
            };
            const auto moved = *weights->find("golden.motion")->floats();
            const auto step = (*model)->step(frameOf("golden.previous"), frameOf("golden.last"), {.toLast = static_cast<double>(moved[0]), .toNext = static_cast<double>(moved[1])});
            Assertions::require(step.has_value(), "the example must be computed");
            const Frame expected = frameOf("golden.output");
            float largest = 0.0F;
            for (std::size_t i = 0; i < expected.pixels().size(); ++i) {
                largest = std::max(largest, std::abs(step->pixels()[i] - expected.pixels()[i]));
            }
            Assertions::require(largest <= 1e-5F, "the example of the file is given back: the largest difference is {}", largest);

            const auto parse = [](std::initializer_list<std::string_view> more) {
                std::vector<std::string_view> arguments{"x.wbrec", "--validation", "v.wbrec", "--output", "o.safetensors"};
                arguments.insert(arguments.end(), more);
                return parseTrainOptions(arguments);
            };
            // From a filter: it is fitted on the recordings before the first step, said, and written with the weights.
            const TempFile fromFilter{"sizes-filter.safetensors"};
            TrainOptions filtered = *parsed;
            filtered.fromFilter = true;
            filtered.margin = 0;
            filtered.output = fromFilter.path();
            std::ostringstream told;
            const auto second = runTraining(filtered, told);
            Assertions::require(second.has_value() && told.str().contains("that starts from a filter fitted on them"), "it must train from a filter: {}", second ? told.str() : second.error().message);
            const auto withFilter = compute::readSafetensors(fromFilter.path());
            Assertions::require(withFilter.has_value() && withFilter->find("filter") != nullptr, "the file holds the filter");
            const auto itsModel = PatchPredictor::create(*withFilter, std::make_shared<const compute::ReferenceBackend>());
            Assertions::assertTrue(itsModel.has_value() && withFilter->metadata.at("format") == PatchPredictor::formatWithFilter && !withFilter->metadata.contains("margin") && (*itsModel)->bricks().fromFilter,
                                   "the file says its format, and the engine takes it");
            Assertions::assertTrue(parse({"--actions", "--from-filter"})->fromFilter && !parse({"--from-filter"}).has_value() &&
                                       !parseTrainOptions(std::vector<std::string_view>{"--score", "a.safetensors", "--on", "x.wbrec", "--actions", "--from-filter"}).has_value(),
                                   "a filter is asked of a training told the motion, and of nothing else");
            Assertions::assertTrue(shapeOf(*parse({"--actions"})) == training::Shape{.actions = true} && shapeOf(*parse({})) == training::Shape{}, "asked for nothing, a model has the sizes it had");
            Assertions::assertTrue(!parse({"--margin", "2"}).has_value() && !parse({"--actions", "--margin", "9"}).has_value() && !parse({"--actions", "--margin", "0"}).has_value() &&
                                       !parse({"--latent", "48"}).has_value() && !parse({"--latent", "544"}).has_value() && !parse({"--latent", "0"}).has_value(),
                                   "a margin without --actions, wider than a patch or of nothing, and a latent that is not a multiple of 32 up to 512 are refused");
            Assertions::assertTrue(!parseTrainOptions(std::vector<std::string_view>{"--score", "a.safetensors", "--on", "x.wbrec", "--latent", "128"}).has_value() &&
                                       !parseTrainOptions(std::vector<std::string_view>{"--score", "a.safetensors", "--on", "x.wbrec", "--latent", "64"}).has_value(),
                                   "weights that are scored have their own sizes, the usual one included");
        })
        .Execute();
}};

const speclab::Register scoresOnRecordings{"Weights are scored on recordings, beside the two persistences", "app,integration", [] {
    return speclab::Test("APP-SCORE-001")
        .Then("each recording is replayed with its actions to the references and to each weights file; a recording that tells no motion has no shifted persistence; the count of those below both is that of the figures; and told nothing of the motion, weights do as on the same frames of a recording that tells none", [] {
            const TempFile told{"told.wbrec"};
            const TempFile untold{"untold.wbrec"};
            record(told.path(), 11, true);
            record(untold.path(), 12, false);
            const std::vector<std::filesystem::path> weights{std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v3.safetensors",
                                                             std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v4.safetensors"};
            const std::vector<std::filesystem::path> recordings{told.path(), untold.path()};
            const auto scored = score(weights, recordings, 2);
            Assertions::require(scored.has_value(), "the weights must be scored: {}", scored ? "" : scored.error().message);
            Assertions::require(scored->recordings.size() == 2 && scored->belowBoth.size() == 2, "a line for each recording, a count for each weights file");
            const Scored::OnOne& first = scored->recordings[0];
            const Scored::OnOne& second = scored->recordings[1];
            Assertions::assertTrue(first.recording == told.path().filename() && second.recording == untold.path().filename(), "in the order they were given");
            Assertions::assertTrue(first.shifted.has_value() && !second.shifted.has_value(), "shifted persistence is scored where the recording tells the motion, and only there");
            Assertions::assertTrue(first.persistence > 0.0 && second.persistence > 0.0 && first.learned.size() == 2 && second.learned.size() == 2 &&
                                       std::ranges::all_of(first.learned, [](double error) { return error > 0.0; }),
                                   "every figure is an error");
            // The motion this recording tells is not the motion of its frames: shifted persistence is not persistence there.
            Assertions::assertTrue(*first.shifted != first.persistence, "a recording that tells a motion is replayed with it");
            for (std::size_t file = 0; file < 2; ++file) {
                std::size_t below = 0;
                for (const Scored::OnOne& on : scored->recordings) {
                    below += on.learned[file] < on.persistence && (!on.shifted || on.learned[file] < *on.shifted) ? 1U : 0U;
                }
                Assertions::assertEqual(below, scored->belowBoth[file]);
            }
            // With every tensor kept in 16-bit floats too: each weights file beside itself.
            Assertions::assertTrue(first.learnedInHalf.empty(), "which is computed only when asked");
            const auto both = score(weights, recordings, 2, true);
            Assertions::require(both.has_value() && both->recordings[0].learnedInHalf.size() == 2 && both->recordings[1].learnedInHalf.size() == 2,
                                "asked, each weights file is also scored at 16 bits");
            for (std::size_t file = 0; file < 2; ++file) {
                const double single = both->recordings[0].learned[file];
                const double inHalf = both->recordings[0].learnedInHalf[file];
                Assertions::assertTrue(single == first.learned[file] && inHalf != single && std::abs(inHalf - single) < 1e-2 * single,
                                       std::format("the two precisions are near and not the same: {} and {}", single, inHalf));
            }
            // Told nothing of the motion: as the same frames in a recording that tells none.
            {
                Assertions::assertTrue(first.learnedUntold.empty() && second.learnedUntold.empty(), "which is computed only when asked");
                const TempFile same{"same-frames.wbrec"};
                record(same.path(), 11, false);
                const std::vector<std::filesystem::path> three{told.path(), untold.path(), same.path()};
                const auto without = score(weights, three, 2, false, true);
                Assertions::require(without.has_value(), "the weights must be scored told nothing: {}", without ? "" : without.error().message);
                const auto& on = without->recordings;
                Assertions::assertTrue(on[0].learned == first.learned && on[0].learnedUntold.size() == 2 && on[1].learnedUntold.empty() && on[2].learnedUntold.empty(),
                                       "each is scored told and untold where a motion is told, and once elsewhere");
                Assertions::assertTrue(on[0].learnedUntold == on[2].learned, "told nothing, the error is that on the same frames with no motion");
                Assertions::assertTrue(on[0].learnedUntold[0] == on[0].learned[0] && on[0].learnedUntold[1] != on[0].learned[1],
                                       "version 3 has no use for the motion, and version 4 has");
                TrainOptions asked;
                asked.score = weights;
                asked.scoreOn = three;
                asked.untold = true;
                std::ostringstream out;
                Assertions::require(runScoring(asked, out).has_value(), "the scoring must run from the options");
                Assertions::assertTrue(out.str().contains(std::format("{:.6f} told, {:.6f} told nothing: telling it lowers the error on {} of 1", on[0].learned[1], on[0].learnedUntold[1],
                                                                      on[0].learned[1] < on[0].learnedUntold[1] ? 1 : 0)),
                                       out.str());
                asked.scoreOn = {untold.path()};
                std::ostringstream none;
                Assertions::assertTrue(runScoring(asked, none).has_value() && none.str().contains("no recording tells a motion"), none.str());
            }
            const auto again = score(weights, recordings, 1);
            Assertions::require(again.has_value(), "the same must be scored on one thread");
            Assertions::assertTrue(again->recordings[0].learned == first.learned && again->recordings[1].persistence == second.persistence,
                                   "the figures do not depend on the threads");

            TrainOptions options;
            options.score = weights;
            options.scoreOn = recordings;
            options.threads = 2;
            std::ostringstream said;
            Assertions::require(runScoring(options, said).has_value(), "the scoring must run from the options");
            const std::string text = said.str();
            Assertions::assertTrue(text.contains("scored      on 2 recordings") && text.contains("patch-predictor-v3.safetensors") && text.contains("the same") &&
                                       text.contains("\n  mean ") && text.contains("below both, of 2"),
                                   std::format("what was scored is said: {}", text));

            const auto parse = [](std::initializer_list<std::string_view> arguments) { return parseTrainOptions(std::vector<std::string_view>{arguments}); };
            Assertions::assertTrue(parse({"--score", "a.safetensors", "--on", "x.wbrec", "--half"})->half && parse({"--judge", "a.safetensors", "--half"})->half &&
                                       !parse({"--score", "a.safetensors", "--on", "x.wbrec"})->half &&
                                       !parse({"x.wbrec", "--validation", "v.wbrec", "--output", "o.safetensors", "--half"}).has_value() &&
                                       !parse({"--latents", "a.safetensors", "--half"}).has_value(),
                                   "--half is asked with a scoring or a judging, and with nothing else");
            Assertions::assertTrue(parse({"--score", "a.safetensors", "--on", "x.wbrec", "--untold"})->untold && !parse({"--judge", "a.safetensors", "--untold"}).has_value() &&
                                       !parse({"x.wbrec", "--validation", "v.wbrec", "--output", "o.safetensors", "--untold"}).has_value(),
                                   "--untold is asked with a scoring, and with nothing else");
            Assertions::assertTrue(parse({"--judge", "a.safetensors", "--anticipate", "1", "--anticipate", "3"})->anticipate == std::vector<std::uint32_t>{1, 3} &&
                                       !parse({"--judge", "a.safetensors", "--anticipate", "0"}).has_value() && !parse({"--judge", "a.safetensors", "--anticipate", "31"}).has_value() &&
                                       !parse({"--score", "a.safetensors", "--on", "x.wbrec", "--anticipate", "2"}).has_value(),
                                   "--anticipate is asked with a judging, once for each number of frames, from 1 to 30");
            Assertions::assertTrue(parse({"--judge", "a.safetensors", "--anticipate", "1", "--anticipate-by", "staying"})->anticipateBy == Anticipation::Stays &&
                                       !parse({"--judge", "a.safetensors", "--anticipate-by", "staying"}).has_value() &&
                                       !parse({"--judge", "a.safetensors", "--anticipate", "1", "--anticipate-by", "guessing"}).has_value(),
                                   "--anticipate-by says how, and is only used with it");
            Assertions::assertTrue(parse({"--judge", "a.safetensors", "--anticipate", "1", "--anticipate-by", "learning", "--go-on-unseen"})->goOnUnseen &&
                                       !parse({"--judge", "a.safetensors", "--anticipate", "1", "--anticipate-by", "tracking", "--go-on-unseen"}).has_value() && !parse({"--judge", "a.safetensors", "--go-on-unseen"}).has_value(),
                                   "--go-on-unseen is asked with a guide that learns");
            Assertions::assertTrue(parse({"--judge", "a.safetensors", "--out-of-plane", "10:5"})->outOfPlane == TissueDrift{.amplitudeMetres = 0.010, .periodSeconds = 5.0} && !parse({"--judge", "a.safetensors"})->outOfPlane &&
                                       !parse({"--judge", "a.safetensors", "--out-of-plane", "51:5"}).has_value() && !parse({"--score", "a.safetensors", "--on", "x.wbrec", "--out-of-plane", "10:5"}).has_value(),
                                   "--out-of-plane is asked with a judging");
            Assertions::assertTrue(parse({"--judge", "a.safetensors", "--command-delay", "4"})->commandDelay == 4 && parse({"--judge", "a.safetensors"})->commandDelay == 0 &&
                                       !parse({"--judge", "a.safetensors", "--command-delay", "0"}).has_value() && !parse({"--judge", "a.safetensors", "--command-delay", "31"}).has_value() &&
                                       !parse({"--score", "a.safetensors", "--on", "x.wbrec", "--command-delay", "2"}).has_value(),
                                   "--command-delay is asked with a judging, from 1 to 30 frames");
            const auto parsed = parse({"--score", "a.safetensors", "b.safetensors", "--on", "x.wbrec", "y.wbrec", "z.wbrec"});
            Assertions::require(parsed.has_value() && parsed->score.size() == 2 && parsed->scoreOn.size() == 3 && parsed->recordings.empty(), "weights, then the recordings to score them on");
            Assertions::assertTrue(!parse({"--score", "a.safetensors"}).has_value() && !parse({"--score", "--on", "x.wbrec"}).has_value() &&
                                       !parse({"x.wbrec", "--score", "a.safetensors", "--on", "y.wbrec"}).has_value(),
                                   "weights without recordings, recordings without weights and a training with them are refused");
            // A figure that was not measured is not given: a recording too short to score a prediction on, and one
            // that tells a motion without what a column covers, on which shifted persistence cannot be scored.
            const TempFile oneFrame{"one-frame.wbrec"};
            {
                auto source = SyntheticUltrasoundSource::create({.geometry = {32, 32}, .frameCount = 1, .seed = 13});
                Assertions::require(source.has_value(), "the synthetic source must be creatable");
                auto writer = RecordingWriter::create(oneFrame.path(), (*source)->description(), false);
                Assertions::require(writer.has_value() && writer->write(*(*source)->next(), nullptr).has_value() && writer->close().has_value(),
                                    "a recording of one frame must be written");
            }
            const std::vector<std::filesystem::path> tooShort{told.path(), oneFrame.path()};
            const auto unscored = score(weights, tooShort, 2);
            Assertions::require(!unscored.has_value() && unscored.error().message.contains("one-frame.wbrec") &&
                                    unscored.error().message.contains("no frame a prediction was scored on"),
                                "a recording with no scored prediction is refused, by its name: {}", unscored ? "" : unscored.error().message);
            const TempFile noColumn{"no-column.wbrec"};
            record(noColumn.path(), 14, true, 0.0);
            const std::vector<std::filesystem::path> unsized{noColumn.path()};
            const auto unshifted = score(weights, unsized, 1);
            Assertions::require(!unshifted.has_value() && unshifted.error().message.contains("no-column.wbrec") &&
                                    unshifted.error().message.contains("shifted persistence cannot be scored"),
                                "a recording that tells a motion and not what a column covers is refused: {}", unshifted ? "" : unshifted.error().message);
            const std::vector<std::filesystem::path> missing{"/nonexistent/recording.wbrec"};
            const auto refused = score(weights, missing, 1);
            Assertions::require(!refused.has_value() && refused.error().message.contains("recording.wbrec"), "a recording that cannot be read stops the scoring, by its name");
        })
        .Execute();
}};

const speclab::Register choosesOnUnseen{"A training chooses its weights on recordings it does not learn from", "app,integration", [] {
    return speclab::Test("APP-TRAIN-004")
        .Then("the weights written are those of the step whose error is the smallest part of the best persistence on them, among those below both persistences on the recording kept apart; they are neither the last nor the best on that recording; the file says how it was chosen and on what; and a recording the training knows already, or one that can choose nothing, is refused", [] {
            // Two recordings to learn from, few enough for the training to end by learning them alone.
            std::vector<std::unique_ptr<TempFile>> files;
            for (std::uint64_t seed = 1; seed <= 5; ++seed) {
                files.push_back(std::make_unique<TempFile>(std::format("choice{}.wbrec", seed)));
                record(files.back()->path(), seed, false);
            }
            const TempFile output{"choice.safetensors"};
            const std::vector<std::string_view> command{files[0]->path().native(), files[1]->path().native(), "--validation", files[2]->path().native(), "--choose-on", files[3]->path().native(),
                                                        "--choose-on", files[4]->path().native(), "--output", output.path().native(), "--steps", "800", "--batch", "8", "--report", "100", "--threads", "4", "--candidates"};
            const auto options = parseTrainOptions(command);
            Assertions::require(options.has_value() && options->chooseOn.size() == 2 && options->recordings.size() == 2, "the command line must be understood: {}", options ? "" : options.error().message);
            struct Clean {
                std::filesystem::path output;
                ~Clean() {
                    std::error_code ignored;
                    for (std::uint64_t step = 100; step <= 800; step += 100) {
                        std::filesystem::remove(candidateFile(output, step), ignored);
                    }
                }
            } const clean{output.path()};
            std::vector<TrainingFollowed::Candidate> told;
            TrainingFollowed followed;
            followed.candidate = [&](const TrainingFollowed::Candidate& candidate) { told.push_back(candidate); };
            std::size_t unseen = 0;
            followed.begun = [&](const TrainingFollowed::Begun& begun) { unseen = begun.unseen; };
            std::ostringstream said;
            const auto trained = runTraining(*options, said, &followed);
            Assertions::require(trained.has_value() && told.size() == 8 && unseen == 2, "the training must run: {}", trained ? said.str() : trained.error().message);

            // What each candidate does there, computed again by the engine from its file: the same choice, by the same rule.
            std::vector<std::filesystem::path> candidates;
            for (const TrainingFollowed::Candidate& candidate : told) {
                candidates.push_back(candidate.file);
            }
            const auto scored = score(candidates, std::vector{files[3]->path(), files[4]->path()}, 4);
            Assertions::require(scored.has_value(), "the candidates must be scored: {}", scored ? "" : scored.error().message);
            // Repeating the last frame, over the frames a patch predictor can predict: from the third, since it is given two.
            const auto repeated = [](const std::filesystem::path& path) {
                auto read = RecordingReader::open(path);
                Assertions::require(read.has_value(), "the recording must be read");
                std::vector<Frame> frames;
                for (auto frame = read->next(); frame; frame = read->next()) {
                    frames.push_back(std::move(*frame));
                }
                double sum = 0.0;
                for (std::size_t i = 2; i < frames.size(); ++i) {
                    sum += *meanSquaredError(frames[i], frames[i - 1]);
                }
                return sum / static_cast<double>(frames.size() - 2);
            };
            const std::array<double, 2> persistence{repeated(files[3]->path()), repeated(files[4]->path())};
            std::optional<std::size_t> chosen;
            std::size_t bestKeptApart = 0;
            for (std::size_t i = 0; i < told.size(); ++i) {
                double part = 0.0;
                for (std::size_t on = 0; on < 2; ++on) {
                    part += 0.5 * scored->recordings[on].learned[i] / persistence[on];
                }
                Assertions::require(told[i].onUnseen.has_value(), "candidate {} says what it does on them", i);
                Assertions::assertNear(part, told[i].onUnseen->part, 1e-5, std::format("the part of candidate {} is what the engine finds", i));
                if (predictsBetterThanBothPersistences(told[i].measured) && (!chosen || told[i].onUnseen->part < told[*chosen].onUnseen->part)) {
                    chosen = i;
                }
                if (told[i].measured.learned < told[bestKeptApart].measured.learned) {
                    bestKeptApart = i;
                }
            }
            Assertions::require(chosen && *chosen + 1 < told.size() && *chosen != bestKeptApart, "this training learns its two recordings by heart: the last candidate is not the best elsewhere, nor is the best on the recording kept apart: {}",
                                said.str());
            const auto written = compute::parseSafetensors(bytesOf(output.path()));
            const auto kept = compute::parseSafetensors(bytesOf(told[*chosen].file));
            Assertions::require(written.has_value() && kept.has_value(), "both files must be read");
            for (const auto& [name, tensor] : kept->tensors) {
                Assertions::require(written->find(name) != nullptr && std::ranges::equal(*written->find(name)->floats(), *tensor.floats()), "the weights written are those of the candidate chosen: {}", name);
            }
            Assertions::assertTrue(written->metadata.at("chosen_step") == std::to_string(told[*chosen].step) && written->metadata.at("chosen_on").contains("over 2 recordings the training did not learn from") &&
                                       written->metadata.at("choice_recordings_sha256").size() == 64 + 1 + 64 && written->metadata.at("validation_mse") == std::format("{:.8f}", told[*chosen].measured.learned) &&
                                       written->metadata.at("choice_part_of_best_persistence") == std::format("{:.6f}", told[*chosen].onUnseen->part) && kept->metadata.contains("candidate_part_of_best_persistence") &&
                                       kept->metadata.at("choice_recordings_sha256") == written->metadata.at("choice_recordings_sha256"),
                                   "and the file says which step it is of, how and on what it was chosen");
            Assertions::assertTrue(said.str().contains(std::format("chosen      the weights of step {}", told[*chosen].step)) && said.str().contains("score them on others"), "as the trainer does, with what that figure is not");
            Assertions::assertTrue(told[*chosen].best && !told.back().best, "whoever follows is told which is the best so far");

            // Refused before anything is trained.
            const auto refused = [&](const std::filesystem::path& on, std::string_view why) {
                TrainOptions wrong = *options;
                wrong.output = output.path().string() + ".other";
                wrong.chooseOn = {on};
                std::ostringstream quiet;
                const auto run = runTraining(wrong, quiet);
                Assertions::require(!run.has_value() && run.error().message.contains(why) && !std::filesystem::exists(wrong.output), "{} must be refused: {}", on.string(), run ? "it ran" : run.error().message);
            };
            refused(files[0]->path(), "is already a recording of this training");
            refused(files[2]->path(), "is already a recording of this training");
            TrainOptions twice = *options;
            twice.output = output.path().string() + ".other";
            twice.chooseOn.push_back(files[3]->path());
            std::ostringstream quiet;
            Assertions::assertTrue(!runTraining(twice, quiet).has_value(), "one given twice would count twice");
            const TempFile still{"still.wbrec"};
            {
                auto writer = RecordingWriter::create(still.path(), {.name = "still", .geometry = {32, 32}});
                Assertions::require(writer.has_value(), "the recording must be creatable");
                for (std::uint64_t index = 0; index < 5; ++index) {
                    Assertions::require(writer->write(*Frame::create({32, 32}, index, Timestamp{})).has_value(), "a frame must be written");
                }
                Assertions::require(writer->close().has_value(), "the recording must close");
            }
            refused(still.path(), "cannot choose anything");
            Assertions::assertTrue(!parseTrainOptions(std::vector<std::string_view>{"a.wbrec", "--validation", "b.wbrec", "--output", "c", "--choose-on", "d.wbrec", "--loop"}).has_value() &&
                                       !parseTrainOptions(std::vector<std::string_view>{"--score", "a", "--on", "b", "--choose-on", "c"}).has_value(),
                                   "two rules at once, and a rule without a training, are refused");
        })
        .Execute();
}};

} // namespace
