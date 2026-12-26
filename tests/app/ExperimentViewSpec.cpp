// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the view of an experiment and for the choices a window offers of it: that
//       each choice makes of the options what the command line would take, and that what is not
//       offered is not taken.

import std;
import speclab;
import worldbolt.robot;
import worldbolt.core;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.conductor;
import worldbolt.app.experiment;
import worldbolt.app.experimentview;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;
using Shape = compute::VulkanBackend::Shape;

const speclab::Register choicesAreCommandLines{"What a window offers of an experiment is what the command line takes", "app,unit", [] {
    return speclab::Test("APP-EXPVIEW-001")
        .Then("a simulated source offers its scene, a second cavity and the motion of its probe, a learned model the backend that computes it, and nothing else is offered; each choice gives options that are a command line; an answer or a choice that is not offered is refused; the view says the source, the model and what the session gives, and lists what a saving would hold", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.scene = 5;
            options.model = ModelKind::Learned;
            options.weights = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";
            const auto ids = [](const Options& of) {
                std::vector<std::string> all;
                for (const ExperimentChoice& choice : experimentChoices(of)) {
                    all.push_back(choice.id);
                }
                return all;
            };
            Assertions::assertTrue(ids(options) == std::vector<std::string>{"source", "scene", "cavities", "probe", "arm", "weights", "backend"}, "what a simulated source with a learned model offers");
            const std::vector<ExperimentChoice> everything = experimentChoices(options);
            const std::vector<ExperimentChoice> offered{everything[1], everything[2], everything[3], everything[6]};
            Assertions::assertTrue(offered[0].value == "5" && offered[0].answers.size() == scenesOffered && offered[0].answers[0].second == "0, the scene of ADR-016" &&
                                       offered[1].label == "Cavities" && offered[1].value == "1" && offered[1].answers.size() == mostCavitiesAsked && offered[2].label == "Sweep the probe" &&
                                       offered[3].value == "fastest" && offered[3].answers.size() == 6 && offered[3].answers.back().first == "vulkan-half",
                                   "each says the answer in force, and a button has no answers");
            // A scene the command line asked beyond those offered is still the answer in force.
            Options far = options;
            far.scene = 108;
            Assertions::assertTrue(experimentChoices(far)[1].answers.back().first == "108" && experimentChoices(far)[1].value == "108", "the scene in force is among the answers");

            // Each choice, and what it makes of the options: a command line the workshop takes.
            const auto chosen = [&](const Options& from, std::string_view id, std::string_view value) {
                const auto result = chosenIn(from, id, value);
                Assertions::require(result.has_value(), "the choice '{}' = '{}' must be taken: {}", id, value, result ? "" : result.error().message);
                Assertions::require(givenBack(*result).has_value(), "and gives options that are a command line");
                return *result;
            };
            Options pulsed = options;
            pulsed.pulsation = 0.1;
            Assertions::assertTrue(chosen(pulsed, "scene", "3").scene == 3 && !chosen(pulsed, "scene", "3").pulsation.has_value(), "another scene, with its own pulsation");
            const Options three = chosen(options, "cavities", "3");
            Assertions::assertTrue(three.cavities == 3 && chosen(three, "cavities", "1").cavities == 1 && chosen(three, "cavities", "2").cavities == 2 && experimentChoices(three)[2].value == "3" &&
                                       !chosenIn(options, "cavities", "5").has_value() && !chosenIn(options, "cavities", "").has_value(),
                                   "cavities are added, and taken away");
            const Options pulsates = chosen(three, "second", "");
            Assertions::assertTrue(pulsates.secondPulsates && !chosen(pulsates, "second", "").secondPulsates && chosen(pulsates, "cavities", "2").secondPulsates &&
                                       !chosen(pulsates, "cavities", "1").secondPulsates && !chosenIn(options, "second", "").has_value() &&
                                       experimentChoices(pulsates)[3].label == "Keep the second cavity from pulsating",
                                   "the second pulsates or not, where there is one");
            const Options swept = chosen(options, "probe", "");
            Assertions::assertTrue(swept.probeSweep == std::optional{sweepOffered} && !chosen(swept, "probe", "").probeSweep.has_value() &&
                                       experimentChoices(swept)[3].label == "Keep the probe still",
                                   "the probe is swept 5 mm to each side in 4 s, and kept still again");
            Options shifted = swept;
            shifted.model = ModelKind::Shift;
            Assertions::assertTrue(chosen(shifted, "probe", "").model == ModelKind::Persistence, "over a probe that stays still, shifted persistence is persistence");
            Options onCard = options;
            onCard.backend = BackendKind::Vulkan;
            onCard.adapter = 0;
            Assertions::assertTrue(chosen(options, "backend", "avx2").backend == BackendKind::Avx2 && chosen(options, "backend", "half").backend == BackendKind::Half &&
                                       chosen(onCard, "backend", "reference").backend == BackendKind::Reference && !chosen(onCard, "backend", "reference").adapter.has_value() &&
                                       chosen(onCard, "backend", "vulkan").adapter == std::optional<std::size_t>{0} && chosen(onCard, "backend", "vulkan-half").backend == BackendKind::VulkanHalf &&
                                       chosen(onCard, "backend", "vulkan-half").adapter == std::optional<std::size_t>{0} && experimentChoices(onCard)[6].value == "vulkan",
                                   "another backend is taken, and an adapter is kept for a card only");
            // The plan an experiment holds is what computes its model until another answer is given, or other weights.
            Options planned = options;
            planned.modelPlanText = "WBPLAN 1\n";
            Assertions::assertTrue(experimentChoices(planned).back().value == "plan" && chosen(planned, "backend", "plan").planned() && !chosenIn(options, "backend", "plan").has_value(),
                                   "a plan is the answer in force where there is one, and is not offered where there is none");
            Assertions::assertTrue(!chosen(planned, "backend", "avx2").planned() && chosen(planned, "backend", "avx2").backend == BackendKind::Avx2 && !chosen(planned, "backend", "fastest").planned(),
                                   "a backend asked for takes the place of the plan");
            Assertions::assertTrue(!chosen(planned, "weights", "patch-predictor-v3.safetensors").planned() && chosen(planned, "weights", "patch-predictor-v6.safetensors").planned() &&
                                       chosen(planned, "scene", "6").planned(),
                                   "and other weights let it go, where the same ones and another scene do not");
            Options shared = options;
            shared.bricks = std::array{BackendKind::Reference, BackendKind::Half, BackendKind::Reference};
            Assertions::assertTrue(experimentChoices(shared).back().value == "bricks" && chosen(shared, "backend", "bricks").bricks == shared.bricks && chosen(shared, "scene", "6").bricks == shared.bricks &&
                                       !chosen(shared, "backend", "avx2").bricks.has_value(),
                                   "a model whose bricks are shared out says so, and one backend asked for computes them all");

            // What is not offered is not taken.
            for (const auto& [id, value, said] : {std::tuple{"scene", "4000", "'4000' is not an answer of the choice 'scene'"}, std::tuple{"backend", "quantum", "'quantum' is not an answer of the choice 'backend'"},
                                                  std::tuple{"colour", "blue", "this experiment has no choice 'colour'"}}) {
                const auto refused = chosenIn(options, id, value);
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument && refused.error().message == said, "'{}' = '{}' is refused", id, value);
            }
            // A model that learned nothing has no backend; the arm, and a source that is a file, have no scene to change.
            Options plain = options;
            plain.model = ModelKind::Persistence;
            plain.weights.clear();
            Assertions::assertTrue(ids(plain) == std::vector<std::string>{"source", "scene", "cavities", "probe", "arm"} && !chosenIn(plain, "backend", "avx2").has_value(), "no backend for persistence");
            Options held = plain;
            held.scene = 0;
            held.robot = true;
            Options replayed;
            replayed.source = SourceKind::Replay;
            replayed.input = "run.wbrec";
            Assertions::assertTrue(ids(held) == std::vector<std::string>{"source", "arm", "drift", "out", "guide", "ahead", "late"} && ids(replayed).empty() && !chosenIn(held, "scene", "3").has_value(), "the arm is guided over one scene, and a recording is what it is");

            // The source: what only the simulated one has goes when it does.
            Options full = swept;
            full.cavities = 2;
            full.model = ModelKind::Shift;
            const Options pattern = chosen(full, "source", "synthetic");
            Assertions::assertTrue(pattern.source == SourceKind::Synthetic && pattern.scene == 0 && pattern.cavities == 1 && !pattern.probeSweep && pattern.model == ModelKind::Persistence &&
                                       ids(pattern) == std::vector<std::string>{"source", "weights"} && chosen(pattern, "source", "simulated").source == SourceKind::Simulated,
                                   "a test pattern has no scene, no second cavity, no probe that moves");
            // The arm: over the scene of ADR-007, holding the probe itself; and what guides it.
            const Options arm = chosen(three, "arm", "");
            Assertions::assertTrue(arm.robot && arm.scene == 0 && arm.cavities == 1 && !arm.probeSweep && arm.guide == GuideKind::Predicted && experimentChoices(arm)[1].label == "Take the simulated arm away" &&
                                       !chosen(arm, "arm", "").robot,
                                   "the arm holds the probe over its own scene, and is taken away");
            // How the tissue drifts under it, and how far its guide looks: those that were judged, and the ones in force.
            const auto answer = [](const Options& of, std::string_view id) {
                const auto choices = experimentChoices(of);
                const auto found = std::ranges::find(choices, id, &ExperimentChoice::id);
                Assertions::require(found != choices.end(), "{} is offered", id);
                return *found;
            };
            const Options uneven = chosen(arm, "drift", "4:2.5:uneven");
            Assertions::assertTrue(answer(arm, "drift").value == "4:4" && answer(arm, "drift").answers[3].second == "4 mm in 2.5 s, no two cycles alike" && answer(arm, "drift").answers.size() == driftsOffered.size() && uneven.drift.pace == DriftPace::Uneven && uneven.drift.periodSeconds == 2.5 &&
                                       answer(uneven, "drift").value == "4:2.5:uneven" && chosen(uneven, "drift", "4:4").drift == arm.drift && chosen(uneven, "arm", "").drift == Options{}.drift,
                                   "the drift is chosen among those the guides were judged on, and goes with the arm");
            Options slow = arm;
            slow.drift = {.amplitudeMetres = 0.0025, .periodSeconds = 6.0, .pace = DriftPace::Resting};
            slow.anticipate = 5;
            slow.anticipateBy = Anticipation::Tracks;
            Assertions::assertTrue(answer(slow, "drift").answers.back().first == "2.5:6:resting" && answer(slow, "drift").value == "2.5:6:resting" && answer(slow, "ahead").answers.back().first == "5:tracking" &&
                                       answer(slow, "ahead").value == "5:tracking" && !chosenIn(arm, "drift", "2.5:6:resting").has_value() && !chosenIn(arm, "ahead", "5:tracking").has_value(),
                                   "what the command line asked beyond those is among the answers, and offered to no other session");
            for (const Anticipation by : {Anticipation::GoesOn, Anticipation::Stays, Anticipation::Tracks, Anticipation::Learns}) {
                const Options looks = chosen(arm, "ahead", std::format("2:{}", nameOf(by)));
                Assertions::require(looks.anticipate == 2 && looks.anticipateBy == by && answer(looks, "ahead").value == std::format("2:{}", nameOf(by)), "a guide that looks further by {}", nameOf(by));
                Assertions::require(chosen(looks, "ahead", "0").anticipate == 0 && chosen(looks, "ahead", "0").anticipateBy == Options{}.anticipateBy, "and no further again");
            }
            Assertions::assertTrue(!std::ranges::contains(ids(chosen(arm, "guide", "observed")), std::string{"ahead"}) && !chosenIn(chosen(arm, "guide", "none"), "ahead", "1:learning").has_value(),
                                   "one that looks at no prediction is not offered to look further");
            Options ahead = arm;
            ahead.anticipate = 2;
            ahead.anticipateBy = Anticipation::Tracks;
            Assertions::assertTrue(chosen(ahead, "guide", "observed").guide == GuideKind::Observed && chosen(ahead, "guide", "observed").anticipate == 0 && chosen(ahead, "guide", "observed").anticipateBy == Anticipation::GoesOn &&
                                       chosen(ahead, "guide", "none").guide == GuideKind::None && chosen(ahead, "guide", "predicted").anticipate == 2,
                                   "only a guide that looks at a prediction looks further ahead");
            // The tissue leaves the plane of the image, under an arm.
            const Options away = chosen(arm, "out", "10:5");
            Assertions::assertTrue(answer(arm, "out").value == "none" && away.outOfPlane == TissueDrift{.amplitudeMetres = 0.010, .periodSeconds = 5.0} && answer(away, "out").value == "10:5" &&
                                       !chosen(away, "out", "none").outOfPlane && chosen(away, "guide", "none").outOfPlane.has_value() && !chosen(away, "arm", "").outOfPlane,
                                   "how the tissue leaves the plane is chosen, and goes with the arm");
            Options further = arm;
            further.outOfPlane = TissueDrift{.amplitudeMetres = 0.012, .periodSeconds = 3.0, .pace = DriftPace::Uneven};
            Assertions::assertTrue(answer(further, "out").answers.back().first == "12:3:uneven" && answer(further, "out").value == "12:3:uneven", "one the command line asked is among the answers");
            // A guide that learns can go on while it finds no cavity; no other is offered to.
            const Options learning = chosen(arm, "ahead", "1:learning");
            const Options goes = chosen(learning, "unseen", "goes");
            Assertions::assertTrue(!std::ranges::contains(ids(arm), std::string{"unseen"}) && !std::ranges::contains(ids(chosen(arm, "ahead", "1:tracking")), std::string{"unseen"}) &&
                                       answer(learning, "unseen").value == "waits" && goes.goOnUnseen && answer(goes, "unseen").value == "goes" && !chosen(goes, "unseen", "waits").goOnUnseen,
                                   "going on unseen is chosen for the guide that learns");
            Assertions::assertTrue(!chosen(goes, "ahead", "1:tracking").goOnUnseen && !chosen(goes, "guide", "none").goOnUnseen && !chosen(goes, "arm", "").goOnUnseen && chosen(goes, "late", "4").goOnUnseen &&
                                       chosen(goes, "ahead", "2:learning").goOnUnseen,
                                   "and goes with it");
            Assertions::assertTrue(std::ranges::any_of(experimentArguments(goes), [](const auto& argument) { return argument.first == "--go-on-unseen"; }) &&
                                       std::ranges::none_of(experimentArguments(learning), [](const auto& argument) { return argument.first == "--go-on-unseen"; }),
                                   "and is of the experiment that is saved");
            // A command takes time to reach an arm that is guided, whatever by.
            const Options late = chosen(arm, "late", "4");
            Assertions::assertTrue(answer(arm, "late").value == "0" && late.commandDelay == 4 && answer(late, "late").value == "4" && chosen(late, "late", "0").commandDelay == 0 && chosen(late, "guide", "observed").commandDelay == 4 &&
                                       chosen(late, "guide", "none").commandDelay == 0 && !std::ranges::contains(ids(chosen(arm, "guide", "none")), std::string{"late"}) && chosen(late, "arm", "").commandDelay == 0,
                                   "the delay of a command is chosen, and goes with the guide");
            Assertions::assertTrue(std::ranges::any_of(experimentArguments(late), [](const auto& argument) { return argument.first == "--command-delay" && argument.second == "4"; }) && lateInWords(1) == "1 frame later" && lateInWords(0) == "at once",
                                   "and is of the experiment that is saved");
            Options asked = arm;
            asked.commandDelay = 7;
            Assertions::assertTrue(answer(asked, "late").answers.back().first == "7" && answer(asked, "late").value == "7" && !chosenIn(arm, "late", "7").has_value(), "one the command line asked is offered to no other session");
            // The weights: those of the folder of the session's, the one in force among them.
            const std::vector<std::string> files = weightsBeside(options.weights).names;
            Assertions::assertTrue(files.size() >= 7 && std::ranges::is_sorted(files) && std::ranges::contains(files, std::string{"patch-predictor-v7.safetensors"}) &&
                                       everything[5].value == "patch-predictor-v6.safetensors" && weightsBeside({}).names.empty() &&
                                       weightsBeside("/nonexistent/one.safetensors").names == std::vector<std::string>{"one.safetensors"},
                                   "the versions of the workshop are offered beside the one in force");
            Options unlearned = options;
            unlearned.model = ModelKind::Linear;
            const Options seventh = chosen(unlearned, "weights", "patch-predictor-v7.safetensors");
            Assertions::assertTrue(seventh.weights == options.weights.parent_path() / "patch-predictor-v7.safetensors" && seventh.model == ModelKind::Learned, "weights that are chosen are computed with");
            const auto elsewhere = chosenIn(options, "weights", "../README.md");
            Assertions::assertTrue(!elsewhere.has_value() && elsewhere.error().message == "'../README.md' is not an answer of the choice 'weights'", "a file that is not offered is not opened");

            // The view: three boxes in the order the frames go, and the lines of the experiment.
            ConductedWith with;
            with.stream.name = "simulated ultrasound, linear pulse-echo model of a pulsating cavity, scene 5";
            with.stream.geometry = {128, 128};
            with.stream.origin = Provenance::Simulated;
            with.engine = "weights sha256 abc\nengine      AVX2 backend, float32, host memory\nplan        123";
            const Area where{20.0F, 10.0F, 700.0F, 260.0F};
            const DeviceDrawing drawn = drawExperiment(where, swept, with, "patch predictor");
            std::vector<Shape> boxes;
            std::ranges::copy_if(drawn.shapes, std::back_inserter(boxes), [](const Shape& shape) { return shape.kind != Shape::Kind::Line && shape.outline > 0.0F; });
            Assertions::require(boxes.size() == 3 && boxes[0].colour == ExperimentColours::source && boxes[1].colour == ExperimentColours::model && boxes[2].colour == ExperimentColours::outputs &&
                                    boxes[0].x1 < boxes[1].x0 && boxes[1].x1 < boxes[2].x0,
                                "the source, the model and what the session gives, from left to right");
            Assertions::assertEqual(std::ptrdiff_t{6}, std::ranges::count_if(drawn.shapes, [](const Shape& shape) { return shape.kind == Shape::Kind::Line; }));
            Assertions::require(drawn.captions.size() == 3, "a caption a box");
            Assertions::assertTrue(drawn.captions[0].text.starts_with("the source\nsimulated ultrasound") && drawn.captions[0].text.contains("128 x 128, simulated data") &&
                                       drawn.captions[0].text.contains("its probe is swept 5 mm to each side in 4 s") &&
                                       drawn.captions[1].text == "the model\npatch predictor\n\ncomputed by the AVX2 backend, float32, host memory" &&
                                       drawn.captions[2].text.contains("scored before the model observes the frame") && !drawn.captions[2].text.contains("arm"),
                                   drawn.captions[1].text);
            for (const Caption& caption : drawn.captions) {
                Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 + 1e-6 && caption.y + caption.height <= 1.0 + 1e-6, "the words are in the view");
            }
            // Its lines are those of the experiment, an option a line, and one that says nothing is measured.
            const auto arguments = experimentArguments(swept);
            Assertions::require(drawn.rows.size() == arguments.size() + 1 && drawn.rows.back().first == "What this is" && drawn.rows.back().second.contains("Nothing here is measured"),
                                "the lines are the arguments of the experiment");
            for (std::size_t i = 0; i < arguments.size(); ++i) {
                Assertions::assertTrue(drawn.rows[i].first == arguments[i].first && drawn.rows[i].second == (arguments[i].second.empty() ? std::string{"yes"} : arguments[i].second),
                                       std::format("the line {} is the option as the command line takes it", arguments[i].first));
            }
            // A rule written in the code, and an arm: said as such.
            ConductedWith withArm = with;
            withArm.engine.clear();
            withArm.robot = "a simulated arm";
            const DeviceDrawing ruled = drawExperiment(where, held, withArm, "persistence");
            Assertions::assertTrue(ruled.captions[1].text.contains("a rule written in the code") && ruled.captions[0].text.contains("its probe is held by the simulated arm; the tissue drifts 4.0 mm to each side in 4.0 s") &&
                                       ruled.captions[2].text.contains("nothing real is moved"),
                                   ruled.captions[2].text);
            const DeviceDrawing small = drawExperiment({0.0F, 0.0F, 300.0F, 100.0F}, swept, with, "patch predictor");
            Assertions::assertTrue(small.captions.size() == 1 && small.captions[0].text.contains("too small for an experiment") && !small.rows.empty(), "too small, it says so and keeps its lines");
        })
        .Execute();
}};

const speclab::Register placesABrick{"Putting a brick of a learned model on another backend gives options that are a command line", "app,unit", [] {
    return speclab::Test("APP-EXPVIEW-005")
        .Then("the other bricks stay on what computed them, whether it was named, measured or read in a plan, and on the same card; three bricks on one backend are a model it computes; a card that computes no brick any more is not named; a brick or a backend that is not offered is refused, and so is a model that learned nothing", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.model = ModelKind::Learned;
            options.weights = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";
            const auto all = [](BackendKind kind, std::optional<std::size_t> accelerator = {}) { return BricksPlaced{.on = {kind, kind, kind}, .accelerator = accelerator}; };
            const auto placed = [](const Options& from, const BricksPlaced& now, std::string_view brick, std::string_view value) {
                auto chosen = placedIn(from, now, brick, value);
                Assertions::require(chosen.has_value(), "'{}' on '{}' is taken: {}", brick, value, chosen ? "" : chosen.error().message);
                const auto back = givenBack(*chosen);
                Assertions::require(back.has_value(), "and is a command line: {}", back ? "" : back.error().message);
                return *std::move(chosen);
            };
            const std::vector<ExperimentChoice> offered = brickChoices({.on = {BackendKind::Vulkan, BackendKind::Avx2, BackendKind::Half}, .accelerator = 0});
            Assertions::assertTrue(offered.size() == 3 && offered[0].id == "encoder" && offered[0].value == "vulkan" && offered[1].id == "predictor" && offered[1].value == "avx2" &&
                                       offered[2].id == "decoder" && offered[2].value == "half" && offered[0].answers.size() == 5,
                                   "a choice for each brick, with who computes it");
            // Measured: the card that was taken keeps the two that stay.
            const Options one = placed(options, all(BackendKind::Vulkan, 1), "predictor", "avx2");
            Assertions::assertTrue(one.bricks == std::array{BackendKind::Vulkan, BackendKind::Avx2, BackendKind::Vulkan} && one.adapter == std::optional<std::size_t>{1} && one.backend == BackendKind::Fastest,
                                   "the predictor alone moves");
            // Read in a plan: it does not hold any more.
            Options planned = options;
            planned.modelPlanText = "WBPLAN 1\n";
            const Options left = placed(planned, all(BackendKind::Avx2), "decoder", "reference");
            Assertions::assertTrue(!left.planned() && left.bricks == std::array{BackendKind::Avx2, BackendKind::Avx2, BackendKind::Reference} && !left.adapter, "the plan is let go");
            // Named, and brought back to one: the model is computed by it, and a card that computes nothing is not named.
            const Options back = placed(one, {.on = *one.bricks, .accelerator = 1}, "predictor", "vulkan");
            Assertions::assertTrue(!back.bricks && back.backend == BackendKind::Vulkan && back.adapter == std::optional<std::size_t>{1}, "three bricks on the card are a model the card computes");
            Options half = options;
            half.bricks = std::array{BackendKind::Vulkan, BackendKind::Avx2, BackendKind::Avx2};
            half.adapter = 0;
            const Options without = placed(half, {.on = *half.bricks, .accelerator = 0}, "encoder", "avx2");
            Assertions::assertTrue(!without.bricks && without.backend == BackendKind::Avx2 && !without.adapter, "no brick on the card, no card");

            for (const auto& [brick, value] : {std::pair{"encoder", "abacus"}, std::pair{"encoder", "fastest"}, std::pair{"encoder", ""}, std::pair{"attention", "avx2"}}) {
                Assertions::assertTrue(!placedIn(options, all(BackendKind::Avx2), brick, value).has_value(), std::format("'{}' on '{}' is refused", brick, value));
            }
            Options plain = options;
            plain.model = ModelKind::Persistence;
            Assertions::assertTrue(!placedIn(plain, all(BackendKind::Avx2), "encoder", "avx2").has_value(), "a model that learned nothing has no brick");
        })
        .Execute();
}};

const speclab::Register offersRecordings{"The recordings of a folder are offered by the names of their files, and one that is chosen is what the command line would replay", "app,unit", [] {
    return speclab::Test("APP-EXPVIEW-002")
        .Then("without a folder none is offered; with one, its recordings are, and no other file; one that is chosen replaces what only the simulated source has; the session comes back to a source that makes its frames; a folder with too many says how many it does not offer; a session on a file of another folder says so", [] {
            const std::filesystem::path folder = std::filesystem::temp_directory_path() / std::format("worldbolt-recordings-{}", std::chrono::steady_clock::now().time_since_epoch().count());
            std::filesystem::create_directories(folder / "inside.wbrec"); // a folder with the name of a recording is none
            struct Removed {
                std::filesystem::path path;
                ~Removed() {
                    std::error_code ignored;
                    std::filesystem::remove_all(path, ignored);
                }
            } const removed{folder};
            const auto touch = [&](const std::string& name) { std::ofstream{folder / name} << "x"; };
            for (const std::string name : {"b.wbrec", "a.wbrec", "notes.txt", "two=names.wbrec"}) {
                touch(name);
            }
            const auto choiceOf = [](const Options& options, std::string_view id) {
                const auto choices = experimentChoices(options);
                const auto found = std::ranges::find(choices, id, &ExperimentChoice::id);
                return found != choices.end() ? std::optional{*found} : std::nullopt;
            };
            Options options;
            options.view = true;
            options.source = SourceKind::Simulated;
            options.scene = 3;
            options.cavities = 2;
            options.probeSweep = std::pair{0.005, 4.0};
            options.model = ModelKind::Shift;
            Assertions::assertTrue(!choiceOf(options, "recording"), "without a folder, no recording is offered");
            options.recordings = folder;
            using Answers = std::vector<std::pair<std::string, std::string>>;
            const auto offered = choiceOf(options, "recording");
            Assertions::require(offered && offered->label == "File" && offered->value.empty() && offered->answers == Answers{{"", "none"}, {"a.wbrec", "a.wbrec"}, {"b.wbrec", "b.wbrec"}},
                                "the recordings of the folder, in the order of their names, and none in force");
            const auto taken = chosenIn(options, "recording", "b.wbrec");
            Assertions::require(taken.has_value() && taken->source == SourceKind::Replay && taken->input == folder / "b.wbrec" && taken->scene == 0 && taken->cavities == 1 && !taken->probeSweep &&
                                    taken->model == ModelKind::Shift && givenBack(*taken).has_value(),
                                "the recording is what the command line would replay, and nothing of the simulation is left");
            Assertions::assertTrue(choiceOf(*taken, "recording")->value == "b.wbrec" && choiceOf(*taken, "recording")->answers.size() == 2 && choiceOf(*taken, "source")->value == "replay" &&
                                       !choiceOf(*taken, "scene") && !choiceOf(*taken, "arm"),
                                   "it is the one in force");
            for (const std::string_view wrong : {"", "notes.txt", "../b.wbrec", "two=names.wbrec", "inside.wbrec"}) {
                Assertions::assertTrue(!chosenIn(options, "recording", wrong).has_value(), std::format("'{}' is not a recording that is offered", wrong));
            }
            const auto back = chosenIn(*taken, "source", "simulated");
            Assertions::require(back.has_value() && back->source == SourceKind::Simulated && back->input.empty() && back->model == ModelKind::Persistence && givenBack(*back).has_value(),
                                "the session comes back to a source that makes its frames, over a probe that stays still");
            const auto again = chosenIn(*taken, "source", "replay");
            Assertions::assertTrue(again.has_value() && again->input == taken->input, "the recording in force stays the source when it is chosen again");
            // Started on a file of another folder.
            Options elsewhere = options;
            elsewhere.source = SourceKind::Replay;
            elsewhere.input = "/nonexistent/c.wbrec";
            Assertions::assertTrue(choiceOf(elsewhere, "recording")->answers.front() == std::pair<std::string, std::string>{"", "another file"} && choiceOf(elsewhere, "source")->value == "replay",
                                   "a recording of another folder is said to be another");
            // The one the window was opened on can be left, and come back to.
            elsewhere.openedOn.file = elsewhere.input;
            Assertions::assertTrue(choiceOf(elsewhere, "recording")->value == asOpenedOn && choiceOf(elsewhere, "recording")->answers.size() == 3, "the one the window was opened on is in force");
            for (const auto& [id, value] : {std::pair{"source", "simulated"}, std::pair{"recording", "a.wbrec"}}) {
                const auto left = chosenIn(elsewhere, id, value);
                Assertions::require(left.has_value() && left->input != elsewhere.input && choiceOf(*left, "recording")->value != asOpenedOn, "it is left for {}", value);
                const auto returned = chosenIn(*left, "recording", asOpenedOn);
                Assertions::assertTrue(returned.has_value() && returned->source == SourceKind::Replay && returned->input == elsewhere.input, "and come back to from there");
            }
            elsewhere.recordings.clear();
            Assertions::assertTrue(!choiceOf(elsewhere, "source") && !choiceOf(elsewhere, "recording"), "and without a folder, a session on a file stays on it");
            // Too many to offer: it is said.
            for (std::size_t number = 0; number < mostFilesOffered; ++number) {
                touch(std::format("many-{:03}.wbrec", number));
            }
            const Options late = *chosenIn(options, "recording", "a.wbrec");
            Assertions::assertTrue(choiceOf(late, "recording")->answers.size() == mostFilesOffered && choiceOf(late, "recording")->label == std::format("File ({} of the {} of the folder)", mostFilesOffered, mostFilesOffered + 2),
                                   choiceOf(late, "recording")->label);
            Options last = late;
            last.input = folder / "many-063.wbrec";
            Assertions::assertTrue(choiceOf(last, "recording")->answers.back().first == "many-063.wbrec" && choiceOf(last, "recording")->value == "many-063.wbrec", "the one in force is among them all the same");
        })
        .Execute();
}};

const speclab::Register offersOtherFormats{"The volumes and images of a folder are offered beside its recordings, with what has to be said of them", "app,unit", [] {
    return speclab::Test("APP-EXPVIEW-003")
        .Then("each file is read by the source its name says; what produced a volume and whether its data is real are choices, and an image of DICOM has the second alone; what was said of one file is not said of the next; and the file the window was opened on comes back with what was said of it", [] {
            const std::filesystem::path folder = std::filesystem::temp_directory_path() / std::format("worldbolt-formats-{}", std::chrono::steady_clock::now().time_since_epoch().count());
            std::filesystem::create_directories(folder);
            struct Removed {
                std::filesystem::path path;
                ~Removed() {
                    std::error_code ignored;
                    std::filesystem::remove_all(path, ignored);
                }
            } const removed{folder};
            for (const std::string name : {"a.wbrec", "b.nii", "c.mha", "d.DCM", "e.nii.gz", "f.jpg", "g.png"}) {
                std::ofstream{folder / name} << "x";
            }
            const auto choiceOf = [](const Options& options, std::string_view id) {
                const auto choices = experimentChoices(options);
                const auto found = std::ranges::find(choices, id, &ExperimentChoice::id);
                return found != choices.end() ? std::optional{*found} : std::nullopt;
            };
            Options options;
            options.view = true;
            options.source = SourceKind::Simulated;
            options.probeSweep = std::pair{0.005, 4.0};
            options.model = ModelKind::Shift;
            options.recordings = folder;
            using Answers = std::vector<std::pair<std::string, std::string>>;
            const auto offered = choiceOf(options, "recording");
            Assertions::require(offered && offered->answers == Answers{{"", "none"}, {"a.wbrec", "a.wbrec"}, {"b.nii", "b.nii"}, {"c.mha", "c.mha"}, {"d.DCM", "d.DCM"}, {"g.png", "g.png"}},
                                "the five formats are offered, whatever the case of the name, and no other");
            Assertions::assertTrue(!choiceOf(options, "modality") && !choiceOf(options, "origin"), "a source that makes its frames says what they are");
            for (const auto& [name, kind, volume] : {std::tuple{"b.nii", SourceKind::Nifti, true}, std::tuple{"c.mha", SourceKind::MetaImage, true}, std::tuple{"d.DCM", SourceKind::Dicom, false}, std::tuple{"g.png", SourceKind::Png, true}}) {
                const auto taken = chosenIn(options, "recording", name);
                Assertions::require(taken.has_value() && taken->source == kind && taken->input == folder / name && taken->model == ModelKind::Persistence && givenBack(*taken).has_value(),
                                    "{} is read by its own source, with a predictor that needs no motion told", name);
                Assertions::assertTrue(choiceOf(*taken, "recording")->value == name && choiceOf(*taken, "source")->value == "replay", "it is the one in force");
                Assertions::assertTrue(choiceOf(*taken, "modality").has_value() == volume && choiceOf(*taken, "origin")->value == "real", "what it does not say of itself is a choice");
            }
            // What is said of a volume goes with it, and with no other file.
            const auto said = [&] {
                const Options volume = *chosenIn(options, "recording", "b.nii");
                return *chosenIn(*chosenIn(volume, "modality", "mr"), "origin", "simulated");
            }();
            Assertions::require(said.modality == Modality::MagneticResonance && said.origin == Provenance::Simulated && givenBack(said).has_value(), "both are said of the volume");
            Assertions::assertTrue(choiceOf(said, "modality")->value == "mr" && choiceOf(said, "origin")->value == "simulated", "and shown as said");
            Assertions::assertTrue(!chosenIn(said, "modality", "photograph").has_value() && !chosenIn(said, "origin", "replayed").has_value(), "an answer that is not offered is refused");
            for (const std::string_view next : {"a.wbrec", "c.mha", "d.DCM", "g.png"}) {
                const auto after = chosenIn(said, "recording", next);
                Assertions::require(after.has_value() && after->modality == Modality::Unknown && after->origin == Provenance::Real && givenBack(*after).has_value(), "nothing of it is said of {}", next);
            }
            const auto made = chosenIn(said, "source", "synthetic");
            Assertions::require(made.has_value() && made->modality == Modality::Unknown && made->origin == Provenance::Real && made->input.empty() && givenBack(*made).has_value(), "nor of a source that makes its frames");
            // Opened on a file its name does not say how to read, with what was said of it: it is left and come back to.
            Options opened = options;
            opened.source = SourceKind::Nifti;
            opened.probeSweep.reset();
            opened.model = ModelKind::Persistence;
            opened.input = folder / "f.jpg";
            opened.modality = Modality::Ultrasound;
            opened.origin = Provenance::Simulated;
            opened.window = std::pair{0.0, 255.0};
            opened.openedOn = {.file = opened.input, .source = opened.source, .modality = opened.modality, .origin = opened.origin, .window = opened.window};
            Assertions::assertTrue(choiceOf(opened, "recording")->value == asOpenedOn, "the file it was opened on is in force");
            const auto left = chosenIn(opened, "recording", "a.wbrec");
            Assertions::require(left.has_value() && !left->window && choiceOf(*left, "recording")->value == "a.wbrec", "it is left");
            const auto returned = chosenIn(*left, "recording", asOpenedOn);
            Assertions::assertTrue(returned.has_value() && returned->source == SourceKind::Nifti && returned->input == opened.input && returned->modality == Modality::Ultrasound &&
                                       returned->origin == Provenance::Simulated && returned->window == opened.window,
                                   "and comes back as it was");
            // The same for one the folder offers, by its name.
            Options inside = opened;
            inside.input = folder / "b.nii";
            inside.openedOn.file = inside.input;
            Assertions::assertTrue(choiceOf(inside, "recording")->value == "b.nii", "a file of the folder is in force by its name");
            const auto back = chosenIn(*chosenIn(inside, "recording", "c.mha"), "recording", "b.nii");
            Assertions::assertTrue(back.has_value() && back->input == inside.input && back->modality == Modality::Ultrasound && back->origin == Provenance::Simulated && back->window == inside.window,
                                   "it comes back with what the command line said of it, its origin first");
            Assertions::assertTrue(chosenIn(inside, "recording", "c.mha")->origin == Provenance::Real, "and nothing of it is said of its neighbour");
        })
        .Execute();
}};

const speclab::Register offersASeries{"A folder of images is offered as one series beside the files", "app,unit", [] {
    return speclab::Test("APP-EXPVIEW-004")
        .Then("the folders that hold DICOM or PNG images are among the answers, with a mark no file name has; one is chosen, left and come back to as a file is; a folder that holds none is not offered, and what a folder holds is looked at within bounds", [] {
            const TempFile kept{"series"};
            const std::filesystem::path& folder = kept.path();
            for (const std::string name : {"head", "unnamed", "notes", "x.dcm", "stills"}) {
                std::filesystem::create_directories(folder / name);
            }
            const auto touch = [](const std::filesystem::path& file) { std::ofstream{file} << "x"; };
            touch(folder / "a.wbrec");
            touch(folder / "head" / "1.dcm");
            touch(folder / "x.dcm" / "1.DCM");
            touch(folder / "notes" / "1.txt");
            touch(folder / "stills" / "1.PNG");
            touch(folder / "x.dcm" / "0.png"); // a picture beside a series of DICOM
            touch(folder / "notes" / "README"); // no extension, and not an image either
            std::ofstream{folder / "unnamed" / "IM0001"} << std::string(128, '\0') << "DICM";
            const auto choiceOf = [](const Options& options, std::string_view id) {
                const auto choices = experimentChoices(options);
                const auto found = std::ranges::find(choices, id, &ExperimentChoice::id);
                return found != choices.end() ? std::optional{*found} : std::nullopt;
            };
            Options options;
            options.view = true;
            options.source = SourceKind::Simulated;
            options.recordings = folder;
            using Answers = std::vector<std::pair<std::string, std::string>>;
            Assertions::require(choiceOf(options, "recording")->answers == Answers{{"", "none"}, {"a.wbrec", "a.wbrec"}, {"head/", "head/ (a series of images)"}, {"stills/", "stills/ (a series of images)"}, {"unnamed/", "unnamed/ (a series of images)"}, {"x.dcm/", "x.dcm/ (a series of images)"}},
                                "the files, then the folders that hold images, whether their names say it or their first bytes");
            for (const std::string name : {"head", "unnamed", "x.dcm", "stills"}) {
                const bool stills = name == "stills";
                const auto taken = chosenIn(options, "recording", name + "/");
                Assertions::require(taken.has_value() && taken->source == (stills ? SourceKind::Png : SourceKind::Dicom) && taken->input == folder / name && taken->input.has_filename() && givenBack(*taken).has_value(), "{} is read by the source of its images", name);
                Assertions::assertTrue(choiceOf(*taken, "recording")->value == name + "/" && choiceOf(*taken, "recording")->answers.size() == 5 && choiceOf(*taken, "origin")->value == "real" && choiceOf(*taken, "modality").has_value() == stills,
                                       "it is the one in force, whether its data is real is a choice, and what produced it too when its images do not say it");
            }
            for (const std::string_view wrong : {"head", "notes/", "../", "head/1.dcm"}) {
                Assertions::assertTrue(!chosenIn(options, "recording", wrong).has_value(), std::format("'{}' is not offered", wrong));
            }
            // Opened on a folder of the folder, written with its mark: it is in force by its name, and comes back with what was said of it.
            Options opened = options;
            opened.source = SourceKind::Dicom;
            opened.input = folder / "head/";
            opened.origin = Provenance::Synthetic;
            opened.openedOn = {.file = opened.input, .source = opened.source, .origin = opened.origin};
            Assertions::assertTrue(choiceOf(opened, "recording")->value == "head/", choiceOf(opened, "recording")->value);
            const auto other = chosenIn(opened, "recording", "unnamed/");
            Assertions::require(other.has_value() && other->origin == Provenance::Real, "nothing said of a series is said of the next");
            const auto back = chosenIn(*other, "recording", "head/");
            Assertions::assertTrue(back.has_value() && back->input == opened.input && back->origin == Provenance::Synthetic, "and it comes back as it was opened");
            // Beyond the bounds, a folder is not looked into: its images would be found in the first hundreds of its entries.
            std::filesystem::create_directories(folder / "many");
            for (std::size_t number = 0; number < mostFilesLookedInto + 4; ++number) {
                touch(folder / "many" / std::format("NOTE{}", number));
            }
            Assertions::assertTrue(!seriesIn(folder / "many") && !seriesIn(folder / "nothing"), "neither one of notes, nor one that is not there");
            // Files that would fill the choice leave places to the folders, and the one in force keeps its own.
            for (std::size_t number = 0; number < mostFilesOffered + 6; ++number) {
                touch(folder / std::format("f{:03}.wbrec", number));
            }
            const Options late = *chosenIn(options, "recording", "f010.wbrec");
            for (const std::string inForce : {"f010.wbrec", "f069.wbrec"}) {
                Options on = late;
                on.input = folder / inForce;
                const auto offered = *choiceOf(on, "recording");
                const auto has = [&](std::string_view name) { return std::ranges::contains(offered.answers, name, [](const auto& answer) { return std::string_view{answer.first}; }); };
                Assertions::assertTrue(offered.answers.size() == mostFilesOffered && has("head/") && has("unnamed/") && has("x.dcm/") && has(inForce) && offered.value == inForce &&
                                           offered.label == std::format("File ({} of the {} of the folder)", mostFilesOffered, mostFilesOffered + 7 + 4),
                                       std::format("{}: {} answers, {}", inForce, offered.answers.size(), offered.label));
            }
            for (std::size_t number = 0; number < mostFilesOffered; ++number) {
                std::filesystem::create_directories(folder / std::format("s{:03}", number));
                touch(folder / std::format("s{:03}", number) / "1.dcm");
            }
            const auto both = *choiceOf(late, "recording");
            Assertions::assertTrue(both.answers.size() == mostFilesOffered && std::ranges::count_if(both.answers, [](const auto& answer) { return answer.first.ends_with('/'); }) == mostFilesOffered / 2,
                                   "when both are many, each has half");
        })
        .Execute();
}};

} // namespace
