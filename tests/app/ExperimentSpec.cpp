// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for an experiment as data: that what defines a session goes to the command
//       line and comes back the same, that its file is read whole or not at all, and that a
//       session run again from its file gives the figures it was saved with.

import std;
import speclab;
import worldbolt.robot;
import worldbolt.core;
import worldbolt.sinks;
import worldbolt.models.learned;
import worldbolt.compute.backend;
import worldbolt.compute.sha256;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.run;
import worldbolt.app.experiment;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

const std::filesystem::path third = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v3.safetensors";

/// The options a command line of these arguments gives.
Options parsed(const std::vector<std::pair<std::string, std::string>>& arguments) {
    std::vector<std::string_view> flat;
    for (const auto& [option, value] : arguments) {
        flat.push_back(option);
        if (!value.empty()) {
            flat.push_back(value);
        }
    }
    const auto options = parseOptions(flat);
    Assertions::require(options.has_value(), "the arguments of an experiment must be a command line: {}", options ? "" : options.error().message);
    return *options;
}

const speclab::Register goesToTheCommandLineAndBack{"What defines an experiment goes to the command line and comes back the same", "app,unit", [] {
    return speclab::Test("APP-EXPER-001")
        .Then("for sessions of every kind of source and of model, the arguments of the experiment are a command line that gives the same experiment, to the last digit of a motion in millimetres; and what says how a session is run is not in them", [] {
            std::vector<Options> every;
            every.emplace_back(); // the synthetic source, persistence, 300 frames
            {
                Options simulated;
                simulated.source = SourceKind::Simulated;
                simulated.geometry = {96, 160};
                simulated.seed = 77;
                simulated.scene = 12;
                simulated.cavities = 2;
                simulated.pulsation = 0.13;
                simulated.probeSweep = std::pair{0.0073, 2.5};
                simulated.model = ModelKind::Shift;
                simulated.frames = 0;
                every.push_back(simulated);
                simulated.cavities = 4;
                simulated.secondPulsates = true;
                every.push_back(simulated);
                Options held = simulated;
                held.scene = 0;
                held.secondPulsates = false;
                held.cavities = 1; // the arm is guided over one cavity
                held.pulsation.reset();
                held.probeSweep.reset();
                held.robot = true;
                held.guide = GuideKind::Observed;
                held.drift = {0.0031, 3.3};
                held.model = ModelKind::Linear;
                every.push_back(held);
                held.guide = GuideKind::Predicted;
                held.anticipate = 2;
                held.anticipateBy = Anticipation::Stays;
                held.commandDelay = 3;
                held.outOfPlane = TissueDrift{.amplitudeMetres = 0.010, .periodSeconds = 5.0, .pace = DriftPace::Resting};
                held.drift.pace = DriftPace::Uneven;
                held.model = ModelKind::Learned;
                held.weights = third;
                held.backend = BackendKind::Half;
                every.push_back(held);
            }
            {
                Options replayed;
                replayed.source = SourceKind::Replay;
                replayed.input = "/data/run.wbrec";
                replayed.model = ModelKind::Learned;
                replayed.weights = third;
                replayed.backend = BackendKind::Vulkan;
                replayed.adapter = 1;
                replayed.lane = LaneKind::Direct;
                every.push_back(replayed);
                Options volume;
                volume.source = SourceKind::Nifti;
                volume.input = "/data/head.nii";
                volume.modality = Modality::ComputedTomography;
                volume.origin = Provenance::Synthetic;
                volume.window = std::pair{-160.5, 240.25};
                every.push_back(volume);
                Options sequence = volume;
                sequence.source = SourceKind::MetaImage;
                sequence.input = "/data/loop.mha";
                sequence.modality = Modality::Ultrasound;
                sequence.origin = Provenance::Real;
                sequence.window.reset();
                every.push_back(sequence);
                Options series;
                series.source = SourceKind::Dicom;
                series.input = "/data/series";
                series.origin = Provenance::Simulated;
                every.push_back(series);
                series.source = SourceKind::Png;
                series.modality = Modality::Ultrasound;
                every.push_back(series);
            }
            for (const Options& options : every) {
                const auto arguments = experimentArguments(options);
                for (const auto& [option, value] : arguments) {
                    Assertions::assertTrue(std::ranges::contains(experimentOptions, option), std::format("{} is an option that defines an experiment", option));
                }
                const Options back = parsed(arguments);
                Assertions::assertTrue(experimentArguments(back) == arguments, "the arguments come back as they went");
                Assertions::assertTrue(back.source == options.source && back.model == options.model && back.frames == options.frames && back.scene == options.scene && back.cavities == options.cavities && back.secondPulsates == options.secondPulsates &&
                                           back.pulsation == options.pulsation && back.probeSweep == options.probeSweep && back.robot == options.robot &&
                                           back.window == options.window && back.modality == options.modality && back.backend == options.backend &&
                                           back.adapter == options.adapter && back.lane == options.lane && back.anticipate == options.anticipate && back.anticipateBy == options.anticipateBy && back.commandDelay == options.commandDelay && back.goOnUnseen == options.goOnUnseen && back.outOfPlane == options.outOfPlane &&
                                           back.input == options.input && back.weights == options.weights,
                                       "and give the same experiment");
                if (options.robot) {
                    Assertions::assertTrue(back.drift == options.drift && back.guide == options.guide, "the drift of the tissue and the guide of the arm come back exactly");
                }
                if (options.source == SourceKind::Synthetic || options.source == SourceKind::Simulated) {
                    Assertions::assertTrue(back.geometry == options.geometry && back.seed == options.seed, "the geometry and the seed of a source that makes its frames");
                }
            }
            // A motion the command line gave, in millimetres, is written in millimetres that it turns back into the same metres.
            for (std::size_t i = 1; i < 4000; ++i) {
                const double metres = static_cast<double>(i) * 0.1 / 3.0 / 1000.0; // as the command line makes metres of millimetres
                Assertions::require(millimetresOf(metres) / 1000.0 == metres, "{} m is written as millimetres that come back exactly", metres);
            }
            for (const Options& options : every) {
                Assertions::require(givenBack(options).has_value(), "an experiment whose numbers the command line gives back can be saved");
            }
            // A number that no millimetres give back is found, and the session then cannot be saved as an experiment.
            Options odd = every[1];
            bool found = false;
            for (std::size_t i = 1; i < 4000 && !found; ++i) {
                const double metres = static_cast<double>(i) * 0.0001 / 3.0;
                if (millimetresOf(metres) / 1000.0 != metres) {
                    odd.probeSweep = std::pair{metres, 2.0};
                    found = true;
                }
            }
            Assertions::require(found, "some metres are the thousandth of no millimetres");
            const auto unwritable = givenBack(odd);
            Assertions::require(!unwritable.has_value() && unwritable.error().message.contains("does not give back to its last digit"),
                                "a motion the command line cannot give back is refused, not written nearly");
            // How a session is run is not what it is: none of this is in its experiment.
            Options shown;
            shown.view = true;
            shown.events = true;
            shown.eventsFile = "run.events";
            shown.record = "run.wbrec";
            shown.plan = true;
            shown.closeAfter = 5;
            Assertions::assertTrue(experimentArguments(shown) == experimentArguments(Options{}), "a window, a file of events, a recording and a plan printed are how it is run");
            // Weights a window was given to offer a learned model are not part of the experiment of another model.
            Options offered;
            offered.view = true;
            offered.model = ModelKind::Linear;
            offered.weights = third;
            Options linear;
            linear.model = ModelKind::Linear;
            Assertions::assertTrue(experimentArguments(offered) == experimentArguments(linear) && givenBack(offered).has_value(),
                                   "a session of another model names no weights");
            // A file is named by its whole path, wherever the experiment is run from.
            Options relative;
            relative.source = SourceKind::Replay;
            relative.input = "runs/../run.wbrec";
            const auto named = experimentArguments(relative);
            const auto input = std::ranges::find(named, std::string{"--input"}, [](const auto& entry) { return entry.first; });
            Assertions::assertTrue(input != named.end() && std::filesystem::path{input->second}.is_absolute() && input->second.ends_with("/run.wbrec") && !input->second.contains(".."),
                                   std::format("a file is named by its whole path: {}", input->second));
        })
        .Execute();
}};

const speclab::Register fileIsReadWholeOrNot{"An experiment file is read whole, or not at all", "app,unit", [] {
    return speclab::Test("APP-EXPER-002")
        .Then("what was written is what is read, with what was measured to its last digit; a file cut short, changed, of another kind, or with an option that defines no experiment is refused with the reason; and a file that exists is not written over", [] {
            Experiment experiment;
            experiment.options = {{"--source", "simulated"}, {"--robot", ""}, {"--frames", "40"}};
            experiment.digests = {{"weights", std::string(64, 'a')}};
            experiment.measured = ExperimentMeasured{.frames = 40, .scored = 38, .meanSquaredError = 0.0016413617825347816, .plan = "549c1fd58685"};
            const auto text = encodeExperiment(experiment);
            Assertions::require(text.has_value(), "the experiment must be written");
            Assertions::assertTrue(text->starts_with("WBEXPERIMENT 1\no\t--source\tsimulated\no\t--robot\t\no\t--frames\t40\nd\tweights\t") && text->ends_with("m\tplan\t549c1fd58685\nz\t9\n"),
                                   std::format("the file is text, a line for each thing: {}", *text));
            const auto read = parseExperiment(*text);
            Assertions::require(read.has_value(), "what was written must be read: {}", read ? "" : read.error().message);
            Assertions::assertTrue(read->options == experiment.options && read->digests == experiment.digests && read->measured == experiment.measured,
                                   "what is read is what was written, the error to its last digit");
            // Without anything measured, and without a plan.
            Experiment bare{.options = {{"--source", "synthetic"}}, .digests = {}, .measured = std::nullopt};
            const auto bareRead = parseExperiment(*encodeExperiment(bare));
            Assertions::require(bareRead.has_value() && !bareRead->measured.has_value() && bareRead->options == bare.options, "an experiment that measured nothing is read too");

            const auto refused = [](std::string_view file, std::string_view said) {
                const auto result = parseExperiment(file);
                Assertions::require(!result.has_value() && result.error().code == ErrorCode::Format && result.error().message.contains(said),
                                    "a file is refused with '{}', not accepted or refused with '{}'", said, result ? "nothing" : result.error().message);
            };
            refused(text->substr(0, text->size() - 4), "cut short");
            refused(text->substr(0, text->rfind("z\t")), "no last line");
            refused("WBEXPERIMENT 2\no\t--source\tsynthetic\nz\t2\n", "not an experiment file of the workshop, version 1");
            refused("o\t--source\tsynthetic\nz\t1\n", "not an experiment file");
            refused("WBEXPERIMENT 1\no\t--view\t\nz\t2\n", "'--view' is not an option that defines an experiment");
            refused("WBEXPERIMENT 1\no\t--source\tsynthetic\nz\t3\n", "does not hold the lines it says it holds");
            refused("WBEXPERIMENT 1\no\t--source\tsynthetic\nz\t2\no\t--frames\t3\n", "goes on after its last line");
            refused("WBEXPERIMENT 1\no\t--source\tsynthetic\nq\tsomething\nz\t3\n", "line 3 of the experiment is not one of its kinds");
            refused("WBEXPERIMENT 1\no\t--source\tsynthetic\nm\tframes\t4\nz\t3\n", "part of what it measured");
            refused("WBEXPERIMENT 1\no\t--source\tsynthetic\nm\tframes\t4\nm\tscored\t3\nm\tmean_squared_error\tsmall\nz\t5\n", "is not an error");
            refused("WBEXPERIMENT 1\no\t--source\tsynthetic\nd\tweights\tabc\nz\t3\n", "not one of its kinds");
            refused("WBEXPERIMENT 1\nz\t1\n", "defines nothing");
            refused("", "no last line");
            // A path that holds the end of a line cannot be written: it would be read as two lines.
            Experiment odd{.options = {{"--input", "a\nb.wbrec"}}, .digests = {}, .measured = std::nullopt};
            Assertions::assertTrue(!encodeExperiment(odd).has_value(), "a value that holds the end of a line is not written");

            const TempFile file{"saved.wbexp"};
            Assertions::require(saveExperiment(file.path(), experiment).has_value(), "the experiment must be saved");
            const auto fromFile = readExperiment(file.path());
            Assertions::require(fromFile.has_value() && fromFile->measured == experiment.measured, "and read from its file");
            const auto again = saveExperiment(file.path(), bare);
            Assertions::require(!again.has_value() && again.error().code == ErrorCode::Io && again.error().message.contains("not written over"), "a file that exists is not written over");
            Assertions::assertTrue(readExperiment(file.path())->options == experiment.options, "and still holds what it held");
            Assertions::assertTrue(!readExperiment("/nonexistent/none.wbexp").has_value(), "a file that does not exist is not an experiment");
            // Numbered names are tried when a name is taken, and only then: a file that cannot be created is an error, said as it is.
            const std::filesystem::path numbered = file.path().parent_path() / (file.path().stem().string() + "-2" + file.path().extension().string());
            std::filesystem::remove(numbered);
            const auto next = saveExperimentNumbered(file.path(), bare);
            Assertions::require(next.has_value() && *next == numbered && readExperiment(numbered)->options == bare.options, "a name that is taken gives the next one");
            std::filesystem::remove(numbered);
            const auto nowhere = saveExperimentNumbered("/nonexistent/folder/none.wbexp", bare);
            Assertions::require(!nowhere.has_value() && nowhere.error().code == ErrorCode::Io && nowhere.error().message.contains("cannot create '/nonexistent/folder/none.wbexp'"),
                                "a file that cannot be created is said so at its first name, not tried under every other: {}", nowhere ? "" : nowhere.error().message);
            if (std::filesystem::exists("/dev/full")) {
                // A device that refuses every byte stands for a full disk: it exists, so nothing is written to it.
                const auto full = writeNewExperiment("/dev/full", bare);
                Assertions::require(full.has_value() && !*full, "a name that is taken is not written to");
            }
        })
        .Execute();
}};

/// Runs the session of some options without a window, and gives what it measured.
ExperimentMeasured ran(const Options& options) {
    auto run = prepareRun(options, nullptr);
    Assertions::require(run.has_value(), "the run must be preparable: {}", run ? "" : run.error().message);
    const auto steps = drive(**run, options.frames);
    Assertions::require(steps.has_value(), "the run must be driven: {}", steps ? "" : steps.error().message);
    return measuredOf((*run)->metrics.statistics(), (*run)->chosen.engine);
}

const speclab::Register holdsItsPlan{"An experiment whose session was computed by a plan holds that plan, and is computed by it again", "app,integration", [] {
    return speclab::Test("APP-EXPER-005")
        .Then("the file names no backend and holds the lines of the plan; run again without the file of the plan, the session measures the same by the same plan; a plan that was changed, one of other weights, a backend beside it and a second plan are refused", [] {
            const TempFile planFile{"taken.wbplan"};
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.model = ModelKind::Learned;
            options.weights = third;
            options.backend = BackendKind::Reference;
            options.frames = 12;
            options.savePlan = planFile.path();
            const ExperimentMeasured measured = ran(options);

            Options planned = options;
            planned.savePlan.clear();
            planned.backend = BackendKind::Fastest;
            planned.modelPlan = planFile.path();
            auto run = prepareRun(planned, nullptr);
            Assertions::require(run.has_value(), "the session must be computed by its plan: {}", run ? "" : run.error().message);
            const Options computed = asComputed(planned, **run);
            Assertions::assertTrue(computed.modelPlan.empty() && computed.planned() && computed.backend == BackendKind::Fastest, "what is saved is the plan, not the name of its file");
            Assertions::assertTrue(givenBack(computed).has_value(), "such a session can be saved");
            const auto experiment = experimentOf(computed, measured);
            Assertions::require(experiment.has_value() && experiment->plan.starts_with("WBPLAN 1\n"), "the experiment holds the plan");
            Assertions::assertTrue(experimentOf(planned, measured)->plan == experiment->plan, "as it does when it is asked with the file still there");
            Assertions::assertTrue(std::ranges::none_of(experiment->options, [](const auto& option) { return option.first == "--backend" || option.first == "--adapter"; }), "and names no backend beside it");
            const auto text = encodeExperiment(*experiment);
            Assertions::require(text.has_value() && text->contains("\np\tWBPLAN 1\np\tw\t"), "a line of the plan is a line of the experiment");
            const auto back = parseExperiment(*text);
            Assertions::require(back.has_value() && back->plan == experiment->plan && encodeExperiment(*back) == *text, "read back, it is the same: {}", back ? "" : back.error().message);

            const TempFile file{"planned.wbexp"};
            Assertions::require(saveExperiment(file.path(), *experiment).has_value(), "the experiment must be saved");
            std::filesystem::remove(planFile.path());
            const std::string name = file.path().string();
            const auto read = optionsFromExperiment(std::vector<std::string_view>{"--experiment", name});
            Assertions::require(read.has_value() && read->has_value() && (*read)->options.planned(), "the experiment must be read: {}", read ? "" : read.error().message);
            Assertions::assertTrue(ran((*read)->options) == measured, "run again it measures the same, by the same plan, without the file of the plan");
            auto again = prepareRun((*read)->options, nullptr);
            Assertions::require(again.has_value() && (*again)->chosen.engine.contains("of the experiment"), "and the run says where the plan came from");
            Options larger = (*read)->options;
            larger.geometry = {128, 128};
            const auto refused = prepareRun(larger, nullptr);
            Assertions::assertTrue(!refused.has_value() && refused.error().message.contains("of the experiment does not hold here"), "for other frames it does not hold");

            const auto beside = optionsFromExperiment(std::vector<std::string_view>{"--experiment", name, "--model-plan", "other.wbplan"});
            Assertions::assertTrue(!beside.has_value() && beside.error().message.contains("holds the plan"), "one plan at a time");
            const auto keeping = optionsFromExperiment(std::vector<std::string_view>{"--experiment", name, "--save-plan", "other.wbplan"});
            Assertions::assertTrue(!keeping.has_value() && keeping.error().message.contains("there is none to take"), "and none is kept where none is taken");
            const auto changed = [&](auto change) {
                Experiment other = *experiment;
                change(other);
                const auto written = encodeExperiment(other);
                Assertions::require(written.has_value(), "a text is written");
                return parseExperiment(*written);
            };
            const auto edited = changed([](Experiment& other) { other.plan.replace(other.plan.find("reference"), 9, "AVX2"); });
            Assertions::assertTrue(!edited.has_value() && edited.error().message.contains("not those that were written"), "a plan changed by hand is not believed");
            const auto others = changed([](Experiment& other) { other.digests["weights"] = std::string(64, 'b'); });
            Assertions::assertTrue(!others.has_value() && others.error().message.contains("not one for the weights"), "nor one for other weights");
            const auto twice = changed([](Experiment& other) { other.options.emplace_back("--backend", "avx2"); });
            Assertions::assertTrue(!twice.has_value() && twice.error().message.contains("beside its plan"), "nor who computes said twice");
        })
        .Execute();
}};

const speclab::Register holdsWhoComputesEachBrick{"A session whose bricks are shared between backends is saved and run again as it was shared", "app,integration", [] {
    return speclab::Test("APP-EXPER-006")
        .Then("the session says who computes each brick and that it is no plan; it measures what one backend measures; its experiment names the three backends, no other and no plan, and measures the same again", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.model = ModelKind::Learned;
            options.weights = third;
            options.backend = BackendKind::Reference;
            options.frames = 12;
            const ExperimentMeasured whole = ran(options);
            options.backend = BackendKind::Fastest;
            options.bricks = std::array{BackendKind::Reference, BackendKind::Half, BackendKind::Reference};
            auto run = prepareRun(options, nullptr);
            Assertions::require(run.has_value(), "the bricks must be shared out: {}", run ? "" : run.error().message);
            const std::string& engine = (*run)->chosen.engine;
            Assertions::assertTrue(engine.contains("\nengine      encoder on the reference backend") && engine.contains("\nengine      predictor on the half-precision backend") &&
                                       engine.contains("\nengine      decoder on the reference backend") && engine.contains("it is no plan") && !engine.contains("\nplan "),
                                   engine);
            const PatchPredictor& learned = *(*run)->chosen.learned;
            Assertions::assertTrue(!learned.computedByOne() && learned.backends()[0] == learned.backends()[2], "two bricks of one kind are on one backend");
            const Options computed = asComputed(options, **run);
            const ExperimentMeasured measured = ran(options);
            Assertions::require(measured.scored == whole.scored && std::abs(measured.meanSquaredError - whole.meanSquaredError) < 1e-4 && measured.plan.empty(),
                                "the figures are those of the reference, near what half precision keeps: {} and {}", measured.meanSquaredError, whole.meanSquaredError);
            const auto experiment = experimentOf(computed, measured);
            Assertions::require(experiment.has_value(), "it can be saved: {}", experiment ? "" : experiment.error().message);
            Assertions::assertTrue(std::ranges::contains(experiment->options, std::pair<std::string, std::string>{"--bricks", "reference:half:reference"}) && experiment->plan.empty() &&
                                       std::ranges::none_of(experiment->options, [](const auto& option) { return option.first == "--backend" || option.first == "--adapter"; }),
                                   "the experiment names the backend of each brick, and no other");
            // A window that goes to a model that learned nothing keeps who computed the learned one: the session can still be saved.
            Options persistence = options;
            persistence.model = ModelKind::Persistence;
            Assertions::assertTrue(givenBack(persistence).has_value(), "bricks that are not used do not prevent a saving");
            persistence.bricks.reset();
            persistence.backend = BackendKind::Half;
            Assertions::assertTrue(givenBack(persistence).has_value(), "nor does a backend");
            const TempFile file{"shared.wbexp"};
            Assertions::require(saveExperiment(file.path(), *experiment).has_value(), "the experiment must be saved");
            const std::string name = file.path().string();
            const auto read = optionsFromExperiment(std::vector<std::string_view>{"--experiment", name});
            Assertions::require(read.has_value() && read->has_value() && (*read)->options.bricks == options.bricks, "the experiment must be read");
            Assertions::assertTrue(ran((*read)->options) == measured, "run again it measures the same");

            // Shared in two parts, it can be computed by a plan: the experiment then holds the plan, and names no backend.
            const TempFile planFile{"shared.wbplan"};
            std::filesystem::remove(planFile.path());
            Options keeping = options;
            keeping.bricks = std::array{BackendKind::Reference, BackendKind::Half, BackendKind::Half};
            keeping.savePlan = planFile.path();
            const ExperimentMeasured first = ran(keeping);
            Options planned = options;
            planned.bricks.reset();
            planned.modelPlan = planFile.path();
            auto byPlan = prepareRun(planned, nullptr);
            Assertions::require(byPlan.has_value() && (*byPlan)->chosen.kept && (*byPlan)->chosen.kept->bricks == keeping.bricks, "the plan says who computes each brick: {}", byPlan ? "" : byPlan.error().message);
            const Options held = asComputed(planned, **byPlan);
            const ExperimentMeasured second = ran(planned);
            Assertions::require(second.meanSquaredError == first.meanSquaredError && !second.plan.empty() && second.plan == first.plan, "it measures the same, by the same plan: {} and {}", second.plan, first.plan);
            const auto withPlan = experimentOf(held, second);
            Assertions::require(withPlan.has_value() && !withPlan->plan.empty() && std::ranges::none_of(withPlan->options, [](const auto& option) { return option.first == "--bricks" || option.first == "--backend"; }),
                                "the experiment holds the plan: {}", withPlan ? "" : withPlan.error().message);
            std::filesystem::remove(planFile.path());
            const TempFile other{"planned.wbexp"};
            Assertions::require(saveExperiment(other.path(), *withPlan).has_value(), "the experiment must be saved");
            const std::string otherName = other.path().string();
            const auto readAgain = optionsFromExperiment(std::vector<std::string_view>{"--experiment", otherName});
            Assertions::require(readAgain.has_value() && readAgain->has_value(), "the experiment must be read: {}", readAgain ? "" : readAgain.error().message);
            Assertions::assertTrue(ran((*readAgain)->options) == second, "run again without the file of the plan, it measures the same");
        })
        .Execute();
}};

const speclab::Register runsAgainTheSame{"A session run again from its experiment gives the figures it was saved with", "app,integration", [] {
    return speclab::Test("APP-EXPER-003")
        .Then("the experiment of a session with a learned model, saved with what it measured, is read by a command line that names only it; run again it has the same frames, the same error to its last digit and the same plan; weights that are no longer those it was saved with, and an option of the experiment given beside it, are refused", [] {
            // The weights are copied, so that they can be changed later without touching a committed file.
            const TempFile weights{"copy.safetensors"};
            std::filesystem::copy_file(third, weights.path());
            Options options;
            options.source = SourceKind::Simulated;
            options.scene = 5;
            options.geometry = {64, 64};
            options.probeSweep = std::pair{0.004, 3.0};
            options.model = ModelKind::Learned;
            options.weights = weights.path();
            options.backend = BackendKind::Reference;
            options.frames = 12;
            const ExperimentMeasured measured = ran(options);
            Assertions::assertTrue(measured.frames == 12 && measured.scored == 10 && measured.meanSquaredError > 0.0 && measured.plan.size() == 12,
                                   std::format("a learned model scores from its third frame, and has a plan: '{}'", measured.plan));
            const TempFile file{"session.wbexp"};
            Assertions::require(saveExperiment(file.path(), *experimentOf(options, measured)).has_value(), "the experiment must be saved");

            const std::string name = file.path().string();
            const std::vector<std::string_view> alone{"--experiment", name};
            const auto read = optionsFromExperiment(alone);
            Assertions::require(read.has_value() && read->has_value(), "a command line that names the experiment must be read: {}", read ? "" : read.error().message);
            const Options& again = (*read)->options;
            Assertions::assertTrue(again.source == SourceKind::Simulated && again.scene == 5 && again.geometry == FrameGeometry{64, 64} && again.probeSweep == options.probeSweep &&
                                       again.model == ModelKind::Learned && again.backend == BackendKind::Reference && again.frames == 12 && again.experiment == file.path(),
                                   "the options are those of the session that was saved");
            const ExperimentMeasured now = ran(again);
            Assertions::assertTrue(now == measured, "run again, the session measures the same, to the last digit, with the same plan");
            const std::string said = compareWithSaved(file.path(), (*read)->experiment, now);
            Assertions::assertTrue(said.contains("the same figures as when it was saved: 12 frames, 10 scored") && said.contains("computed with the same plan, " + measured.plan),
                                   std::format("which the run says: {}", said));
            // Other figures are said as other figures, and another plan as another plan.
            ExperimentMeasured other = now;
            other.meanSquaredError *= 1.5;
            other.plan = "000000000000";
            const std::string differs = compareWithSaved(file.path(), (*read)->experiment, other);
            Assertions::assertTrue(differs.contains("not the figures it was saved with") && differs.contains("computed with another plan: 000000000000 now, " + measured.plan + " when saved"),
                                   "a session that measures otherwise is said to");
            // How it is run can be said beside it; what it is cannot.
            const std::vector<std::string_view> withEvents{"--experiment", name, "--events", "--plan"};
            const auto shown = optionsFromExperiment(withEvents);
            Assertions::require(shown.has_value() && shown->has_value() && (*shown)->options.events && (*shown)->options.plan, "how the experiment is run is said beside it");
            for (const std::vector<std::string_view>& beside : {std::vector<std::string_view>{"--experiment", name, "--frames", "3"},
                                                               std::vector<std::string_view>{"--model", "persistence", "--experiment", name},
                                                               std::vector<std::string_view>{"--experiment", name, "--save-experiment", "again.wbexp"},
                                                               std::vector<std::string_view>{"--experiment", name, "--experiment", name},
                                                               std::vector<std::string_view>{"--experiment", name, "--probe"},
                                                               std::vector<std::string_view>{"--experiment", name, "--weights-info", "w.safetensors"},
                                                               std::vector<std::string_view>{"--experiment", name, "--encoder-info", "e.safetensors"},
                                                               std::vector<std::string_view>{"--experiment", name, "--ui"},
                                                               std::vector<std::string_view>{"--experiment"}}) {
                const auto refused = optionsFromExperiment(beside);
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument,
                                    "an option the experiment defines, or one that runs no session of it, is not given beside it");
            }
            const std::vector<std::string_view> none{"--frames", "3"};
            Assertions::assertTrue(optionsFromExperiment(none).has_value() && !optionsFromExperiment(none)->has_value(), "a command line that names no experiment is left as it is");

            const std::string savedWith = experimentOf(options)->digests.at("weights");
            // A file that changes while its session runs: what was found before is not what is found after, and no experiment is saved.
            {
                const TempFile moving{"moving.safetensors"};
                std::filesystem::copy_file(third, moving.path());
                Options watched = options;
                watched.weights = moving.path();
                const auto before = experimentOf(watched);
                Assertions::require(before.has_value(), "what the session reads is found before it runs");
                Assertions::assertTrue(experimentAfter(watched, *before, measured).has_value() && experimentAfter(watched, *before, measured)->measured == measured,
                                       "unchanged, the session is saved with what it measured");
                {
                    std::fstream changed{moving.path(), std::ios::binary | std::ios::in | std::ios::out};
                    changed.seekp(-1, std::ios::end);
                    changed.put('\x7e');
                }
                const auto after = experimentAfter(watched, *before, measured);
                Assertions::require(!after.has_value() && after.error().message.contains("changed while it ran"), "weights that changed during the run leave no experiment");
                // Weights changed between the hashing and the reading: the file holds what was hashed, and the model read something else.
                const auto changedBefore = experimentOf(watched);
                Assertions::require(changedBefore.has_value(), "the changed file is hashed");
                const auto readOther = experimentAfter(watched, *changedBefore, measured, savedWith);
                Assertions::require(!readOther.has_value() && readOther.error().message.contains("are not those its file holds now"),
                                    "weights the model did not read leave no experiment");
                Assertions::assertTrue(experimentAfter(watched, *changedBefore, measured, changedBefore->digests.at("weights")).has_value(),
                                       "weights the model read, unchanged, are saved");
            }
            // An experiment that names weights, or an input, and holds no digest of them is not run: it could not refuse others.
            {
                Experiment without = *experimentOf(options, measured);
                without.digests.erase("weights");
                const TempFile unsigned_{"no-digest.wbexp"};
                Assertions::require(saveExperiment(unsigned_.path(), without).has_value(), "the file must be written");
                const std::string unsignedName = unsigned_.path().string();
                const std::vector<std::string_view> naming{"--experiment", unsignedName};
                const auto refused = optionsFromExperiment(naming);
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Format && refused.error().message.contains("no SHA-256 of its weights"),
                                    "weights with no digest are not run: {}", refused ? "" : refused.error().message);
                Experiment reading{.options = {{"--source", "replay"}, {"--input", "/data/run.wbrec"}, {"--model", "persistence"}, {"--frames", "0"}}, .digests = {}, .measured = std::nullopt};
                const TempFile unread{"no-input-digest.wbexp"};
                Assertions::require(saveExperiment(unread.path(), reading).has_value(), "the file must be written");
                const std::string unreadName = unread.path().string();
                const std::vector<std::string_view> namingInput{"--experiment", unreadName};
                const auto refusedInput = optionsFromExperiment(namingInput);
                Assertions::require(!refusedInput.has_value() && refusedInput.error().message.contains("holds no SHA-256 of it"), "nor is an input with no digest");
            }
            // The weights are changed: the same path no longer holds what the experiment was saved with.
            {
                std::fstream changed{weights.path(), std::ios::binary | std::ios::in | std::ios::out};
                changed.seekp(-1, std::ios::end);
                changed.put('\x7f');
            }
            const auto stale = optionsFromExperiment(alone);
            Assertions::require(!stale.has_value() && stale.error().message.contains("is not the weights the experiment was saved with") &&
                                    stale.error().message.contains(savedWith),
                                "weights that changed are refused, with both digests: {}", stale ? "" : stale.error().message);
            std::filesystem::remove(weights.path());
            const auto gone = optionsFromExperiment(alone);
            Assertions::require(!gone.has_value() && gone.error().message.contains("cannot be read"), "weights that are gone are refused");
            // A file larger than the pieces it is hashed in has the digest of its bytes: three megabytes and a few more.
            {
                const TempFile large{"large.bin"};
                std::string bytes(std::size_t{3} * (1U << 20) + 77, '\0');
                for (std::size_t i = 0; i < bytes.size(); ++i) {
                    bytes[i] = static_cast<char>((i * 131 + i / 7) % 251);
                }
                {
                    std::ofstream written{large.path(), std::ios::binary};
                    written.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
                }
                Assertions::assertEqual(compute::sha256(std::span{reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()}), *digestOfFile(large.path()));
            }
            // A folder that is read, as a series of images is: its digest is that of the files it holds, by name and by bytes.
            const TempFile folder{"series"};
            std::filesystem::create_directory(folder.path());
            const auto put = [&](std::string_view called, std::string_view bytes) {
                std::ofstream written{folder.path() / called, std::ios::binary};
                written << bytes;
            };
            put("b.dcm", "second");
            put("a.dcm", "first");
            const auto ofFolder = digestOfFile(folder.path());
            Assertions::require(ofFolder.has_value() && ofFolder->size() == 64, "a folder has a digest");
            Assertions::assertTrue(digestOfFile(folder.path()) == ofFolder, "the same each time, whatever the order its files are listed in");
            put("b.dcm", "changed");
            const auto changedFile = digestOfFile(folder.path());
            Assertions::assertTrue(changedFile != ofFolder, "a file whose bytes changed changes it");
            put("c.dcm", "third");
            const auto added = digestOfFile(folder.path());
            Assertions::assertTrue(added != changedFile, "a file added changes it");
            std::filesystem::rename(folder.path() / "c.dcm", folder.path() / "d.dcm");
            Assertions::assertTrue(digestOfFile(folder.path()) != added, "and so does a file that changed its name");
            Options ofSeries;
            ofSeries.source = SourceKind::Dicom;
            ofSeries.input = folder.path();
            Assertions::assertTrue(experimentOf(ofSeries)->digests.at("input") == *digestOfFile(folder.path()), "an experiment that reads a folder keeps its digest");
            std::filesystem::remove_all(folder.path());
            Assertions::assertTrue(!digestOfFile(folder.path()).has_value() && !digestOfFile({}).has_value(), "what is not there has no digest");
            // What a session read and can no longer be read: its experiment is not saved, since it could not say what it read.
            const auto unreadable = experimentOf(ofSeries);
            Assertions::require(!unreadable.has_value() && unreadable.error().code == ErrorCode::Io && unreadable.error().message.contains("can no longer be read"),
                                "an input that is gone leaves no experiment");
            Options learnedGone = options; // its weights were removed above
            const auto withoutWeights = experimentOf(learnedGone);
            Assertions::require(!withoutWeights.has_value() && withoutWeights.error().message.contains("weights"), "nor do weights that are gone");
            Assertions::assertTrue(experimentOf(Options{}).has_value() && experimentOf(Options{})->digests.empty(), "a session that reads nothing has nothing to say of it");

            // An experiment saved before any session ran holds no figure.
            Options plain;
            plain.frames = 4;
            const std::string before = compareWithSaved("early.wbexp", *experimentOf(plain), ran(plain));
            Assertions::assertTrue(before.contains("holds no figure to compare with"), "and says so when it is run");
        })
        .Execute();
}};

} // namespace
