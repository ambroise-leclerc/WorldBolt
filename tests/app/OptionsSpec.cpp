// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the command line of the workshop.

import std;
import speclab;
import worldbolt.robot;
import worldbolt.core;
import worldbolt.app.options;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;

Result<Options> parse(std::initializer_list<std::string_view> arguments) {
    return parseOptions(std::vector<std::string_view>{arguments});
}

const speclab::Register defaults{"Without argument the workshop runs the synthetic source with persistence", "app,unit", [] {
    return speclab::Test("APP-OPT-001")
        .Then("the defaults are those the usage text states", [] {
            const auto options = parse({});
            Assertions::require(options.has_value(), "no argument is a valid command line");
            Assertions::assertTrue(options->source == SourceKind::Synthetic, "synthetic source");
            Assertions::assertTrue(options->model == ModelKind::Persistence, "persistence");
            Assertions::assertTrue(options->geometry == FrameGeometry{128, 128}, "128x128");
            Assertions::assertEqual(300, options->frames);
            Assertions::assertEqual(1, options->seed);
            Assertions::assertTrue(!options->ui && !options->help && options->record.empty(), "nothing else is set");
        })
        .Execute();
}};

const speclab::Register everyOption{"Every option is read", "app,unit", [] {
    return speclab::Test("APP-OPT-002")
        .Then("a full command line gives the options it names", [] {
            const auto options = parse({"--source", "replay", "--input", "in.wbrec", "--model", "linear", "--frames", "0",
                                        "--seed", "77", "--size", "64x48", "--record", "out.wbrec"});
            Assertions::require(options.has_value(), "the command line is valid");
            Assertions::assertTrue(options->source == SourceKind::Replay, "replay");
            Assertions::assertTrue(options->model == ModelKind::Linear, "linear");
            Assertions::assertEqual("in.wbrec", options->input.string());
            Assertions::assertEqual("out.wbrec", options->record.string());
            Assertions::assertEqual(0, options->frames);
            Assertions::assertEqual(77, options->seed);
            Assertions::assertTrue(options->geometry == FrameGeometry{64, 48}, "64x48");

            const auto interface = parse({"--ui", "--no-browser"});
            Assertions::require(interface.has_value(), "--ui --no-browser is valid");
            Assertions::assertTrue(interface->ui && interface->noBrowser, "--ui and --no-browser");

            const auto learned = parse({"--model", "learned", "--weights", "w.safetensors"});
            Assertions::require(learned.has_value(), "--model learned --weights FILE is valid");
            Assertions::assertTrue(learned->model == ModelKind::Learned, "learned");
            Assertions::assertEqual("w.safetensors", learned->weights.string());
            Assertions::assertTrue(parse({"--ui", "--weights", "w.safetensors"}).has_value(), "the interface may be given weights to offer");
            Assertions::assertTrue(learned->backend == BackendKind::Fastest, "the fastest backend by default");
            const auto reference = parse({"--model", "learned", "--weights", "w.safetensors", "--backend", "reference"});
            const auto avx2 = parse({"--model", "learned", "--weights", "w.safetensors", "--backend", "avx2"});
            Assertions::require(reference.has_value() && avx2.has_value(), "--backend names a backend");
            const auto within = parse({"--encoder-info", "e.safetensors", "--backend", "vulkan", "--encoder-within", "40:avx2"});
            Assertions::require(within.has_value() && within->encoderWithin == std::pair{std::uint64_t{40} << 20, BackendKind::Avx2}, "a budget in mebibytes and a second backend");
            const auto keeps = parse({"--encoder-info", "e.safetensors", "--backend", "vulkan", "--encoder-within", "40:avx2", "--save-plan", "p.wbplan"});
            Assertions::assertTrue(keeps.has_value() && keeps->savePlan == "p.wbplan", "the plan that is taken can be written");
            const auto runs = parse({"--encoder-info", "e.safetensors", "--encoder-plan", "p.wbplan"});
            Assertions::assertTrue(runs.has_value() && runs->encoderPlan == "p.wbplan", "and run again");
            const auto session = parse({"--model", "learned", "--weights", "w.safetensors", "--save-plan", "p.wbplan"});
            const auto shared = parse({"--model", "learned", "--weights", "w.safetensors", "--view", "--bricks", "vulkan:avx2:half", "--adapter", "0"});
            Assertions::assertTrue(shared.has_value() && shared->bricks == std::array{BackendKind::Vulkan, BackendKind::Avx2, BackendKind::Half} && shared->adapter == std::optional<std::size_t>{0},
                                   "each brick of a learned model is given a backend");
            for (const std::string_view wrong : {"vulkan", "vulkan:avx2", "vulkan:avx2:", "vulkan:avx2:half:half", ":avx2:half", "vulkan:fastest:half", "vulkan:avx2:abacus", ""}) {
                Assertions::assertTrue(!parse({"--model", "learned", "--weights", "w.safetensors", "--bricks", wrong}).has_value(), std::format("'{}' is not three backends", wrong));
            }
            for (const auto& [option, given] : {std::pair{"--backend", "avx2"}, std::pair{"--model-plan", "p.wbplan"}, std::pair{"--adapter", "0"}}) {
                Assertions::assertTrue(!parse({"--model", "learned", "--weights", "w.safetensors", "--bricks", "avx2:half:avx2", option, given}).has_value(),
                                       std::format("{} is not used beside bricks on the processor", option));
            }
            Assertions::assertTrue(!parse({"--bricks", "avx2:half:avx2"}).has_value(), "nor bricks without a learned model");
            Assertions::assertTrue(parse({"--model", "learned", "--weights", "w.safetensors", "--bricks", "vulkan:avx2:avx2", "--save-plan", "p.wbplan"}).has_value(), "a model shared between two backends has a plan to keep");
            const auto bySaved = parse({"--model", "learned", "--weights", "w.safetensors", "--view", "--model-plan", "p.wbplan"});
            Assertions::assertTrue(session.has_value() && session->savePlan == "p.wbplan" && bySaved.has_value() && bySaved->modelPlan == "p.wbplan", "a session keeps the plan it takes, or takes one that was kept");
            Assertions::assertTrue(!parse({"--save-plan", "p.wbplan"}).has_value() && !parse({"--model-plan", "p.wbplan"}).has_value() &&
                                       !parse({"--model", "learned", "--weights", "w.safetensors", "--view", "--save-plan", "p.wbplan"}).has_value() &&
                                       !parse({"--model", "learned", "--weights", "w.safetensors", "--model-plan", "p.wbplan", "--backend", "avx2"}).has_value() &&
                                       !parse({"--model", "learned", "--weights", "w.safetensors", "--model-plan", "p.wbplan", "--save-plan", "q.wbplan"}).has_value(),
                                   "with a learned model only, written without a window, and with no other choice of who computes");
            Assertions::assertTrue(!parse({"--encoder-info", "e.safetensors", "--save-plan", "p.wbplan"}).has_value() && !parse({"--encoder-plan", "p.wbplan"}).has_value() &&
                                       !parse({"--encoder-info", "e.safetensors", "--encoder-plan", ""}).has_value() &&
                                       !parse({"--encoder-info", "e.safetensors", "--encoder-plan", "p.wbplan", "--backend", "avx2"}).has_value() &&
                                       !parse({"--encoder-info", "e.safetensors", "--encoder-plan", "p.wbplan", "--encoder-heads", "6"}).has_value(),
                                   "a plan is written by what makes it, and is run alone: it says who computes and with how many heads");
            const auto splitAsked = parse({"--encoder-info", "e.safetensors", "--backend", "vulkan", "--encoder-split", "6:avx2"});
            Assertions::require(splitAsked.has_value() && splitAsked->encoderSplit == std::pair{std::size_t{6}, BackendKind::Avx2} && !parse({"--encoder-info", "e.safetensors"})->encoderSplit,
                                "a split is asked as the blocks of the first backend and the name of the second");
            const auto byParts = parse({"--encoder-info", "e.safetensors", "--by-parts", "--lane", "direct"});
            Assertions::require(byParts.has_value() && byParts->encoderByParts && byParts->lane == LaneKind::Direct && !parse({"--encoder-info", "e.safetensors"})->encoderByParts &&
                                    parse({"--encoder-info", "e.safetensors", "--encoder-plan", "p.wbplan", "--by-parts"}).has_value(),
                                "the weights of an encoder are read by parts when it is asked, through the lane that is named, and not otherwise");
            const auto ofAnEncoder = parse({"--encoder-info", "e.safetensors", "--encoder-heads", "12", "--backend", "avx2"});
            Assertions::require(ofAnEncoder.has_value() && ofAnEncoder->encoderInfo == "e.safetensors" && ofAnEncoder->encoderHeads == 12 && ofAnEncoder->backend == BackendKind::Avx2,
                                "an encoder is described with its heads, on a backend that is asked for or left to choose");
            Assertions::assertEqual(std::size_t{6}, parse({"--encoder-info", "e.safetensors"})->encoderHeads);
            const auto ofVideos = parse({"--encoder-info", "e.safetensors", "--encoder-video", "16:256"});
            Assertions::require(ofVideos.has_value() && ofVideos->encoderVideo == std::pair{std::size_t{16}, std::size_t{256}} && ofVideos->encoderHeads == 16 &&
                                    parse({"--encoder-info", "e.safetensors", "--encoder-heads", "12", "--encoder-video", "16:256"})->encoderHeads == 12,
                                "a video encoder is described for a number of frames and a side, with sixteen heads unless told otherwise");
            Assertions::assertTrue(!parse({"--encoder-video", "16:256"}).has_value() && !parse({"--encoder-info", "e.safetensors", "--encoder-video", "16"}).has_value() &&
                                       !parse({"--encoder-info", "e.safetensors", "--encoder-video", "0:256"}).has_value() &&
                                       parse({"--encoder-info", "e.safetensors", "--encoder-video", "16:256", "--backend", "avx2"}).has_value() &&
                                       parse({"--encoder-info", "e.safetensors", "--encoder-video", "16:256", "--backend", "vulkan", "--encoder-split", "6:avx2"}).has_value() &&
                                       !parse({"--encoder-info", "e.safetensors", "--encoder-video", "16:256", "--backend", "vulkan", "--encoder-within", "40:avx2"}).has_value() &&
                                       !parse({"--encoder-info", "e.safetensors", "--encoder-video", "16:256", "--encoder-plan", "p.wbplan"}).has_value(),
                                   "it is said with an encoder, in full; the encoder may be split where it is told, not searched for nor run from a plan");
            const auto phase = parse({"--encoder-info", "e.safetensors", "--encoder-heads", "12", "--backend", "vulkan", "--source", "simulated", "--encoder-phase", "60:24"});
            Assertions::assertTrue(phase.has_value() && phase->encoderPhase == std::pair{std::size_t{60}, std::size_t{24}} && phase->encoderHeads == 12 && !phase->videoPhase, "an image encoder is asked for the phase");
            Assertions::assertTrue(!parse({"--encoder-info", "e.safetensors", "--source", "simulated", "--encoder-phase", "60:24"}).has_value() &&
                                       !parse({"--encoder-info", "e.safetensors", "--backend", "vulkan", "--encoder-phase", "60:24"}).has_value() &&
                                       !parse({"--backend", "vulkan", "--source", "simulated", "--encoder-phase", "60:24"}).has_value() &&
                                       !parse({"--encoder-info", "e.safetensors", "--backend", "vulkan", "--source", "simulated", "--encoder-phase", "1:24"}).has_value() &&
                                       !parse({"--encoder-info", "e.safetensors", "--backend", "vulkan", "--source", "simulated", "--encoder-phase", "60:24", "--seed", "3"}).has_value(),
                                   "with a backend that is named, on the source that knows it, and on clips it chooses");
            const auto ahead = parse({"--video-ahead", "v.safetensors", "--backend", "vulkan", "--source", "simulated", "--video-clip", "8:4:2", "--video-clips", "3"});
            Assertions::require(ahead.has_value() && ahead->videoAhead == "v.safetensors" && ahead->videoClip == std::array<std::size_t, 3>{8, 4, 2} && ahead->videoClips == 3,
                                "a video model is scored on clips of a source, whose shape and number are said");
            Assertions::assertTrue(!parse({"--video-ahead", "v.safetensors"}).has_value() && !parse({"--video-ahead", "v.safetensors", "--backend", "avx2", "--model", "linear"}).has_value() &&
                                       !parse({"--video-ahead", "v.safetensors", "--backend", "avx2", "--video-clip", "8:4"}).has_value() && !parse({"--video-clips", "3"}).has_value() &&
                                       parse({"--video-ahead", "v.safetensors", "--backend", "avx2", "--source", "simulated", "--video-phase", "6:3"})->videoPhase == std::pair{std::size_t{6}, std::size_t{3}} &&
                                       !parse({"--video-ahead", "v.safetensors", "--backend", "avx2", "--video-phase", "6:3"}).has_value() &&
                                       !parse({"--video-ahead", "v.safetensors", "--backend", "avx2", "--source", "simulated", "--video-phase", "1:3"}).has_value(),
                                   "its backend is named, and no session goes with it");
            const auto inWindow = parse({"--view", "--video-latents", "v.safetensors", "--video-clip", "8:4:2"});
            Assertions::assertTrue(inWindow.has_value() && inWindow->videoLatents == "v.safetensors" && inWindow->videoClip[1] == 4 && inWindow->videoAhead.empty(), "a video model follows the session of a window");
            Assertions::assertTrue(!parse({"--video-latents", "v.safetensors"}).has_value() && !parse({"--view", "--video-latents", "v.safetensors", "--video-clips", "2"}).has_value(),
                                   "only of a window, which takes its clips as they come");
            const auto half = parse({"--model", "learned", "--weights", "w.safetensors", "--backend", "half"});
            Assertions::require(half.has_value() && half->backend == BackendKind::Half, "half is the reference with every tensor kept in 16-bit floats");
            const auto onCard = parse({"--model", "learned", "--weights", "w.safetensors", "--backend", "vulkan-half", "--adapter", "1"});
            Assertions::require(onCard.has_value() && onCard->backend == BackendKind::VulkanHalf && onCard->adapter == std::size_t{1}, "vulkan-half is on a card, which can be named");
            Assertions::assertTrue(!parse({"--model", "learned", "--weights", "w.safetensors", "--backend", "half", "--adapter", "1"}).has_value(), "half is on none");
            for (const BackendKind kind : {BackendKind::Reference, BackendKind::Avx2, BackendKind::Vulkan, BackendKind::Half, BackendKind::VulkanHalf}) {
                Assertions::assertTrue(backendNamed(nameOf(kind)) == kind, "each kind is named, and found by its name");
            }
            Assertions::assertTrue(reference->backend == BackendKind::Reference && avx2->backend == BackendKind::Avx2, "the one named");
            const auto vulkan = parse({"--model", "learned", "--weights", "w.safetensors", "--backend", "vulkan"});
            const auto second = parse({"--model", "learned", "--weights", "w.safetensors", "--backend", "vulkan", "--adapter", "1"});
            Assertions::require(vulkan.has_value() && second.has_value(), "--backend vulkan, with or without --adapter, is valid");
            Assertions::assertTrue(vulkan->backend == BackendKind::Vulkan && !vulkan->adapter, "the first card unless told otherwise");
            Assertions::assertTrue(second->adapter == std::size_t{1}, "the accelerator named");
            const auto direct = parse({"--model", "learned", "--weights", "w.safetensors", "--lane", "direct"});
            Assertions::require(direct.has_value() && direct->lane == LaneKind::Direct && learned->lane == LaneKind::Mapping,
                                "--lane names the read lane, the mapping unless told otherwise");
            const auto viewed = parse({"--view", "--beside", "--detach-source", "--close-after", "12", "--events"});
            Assertions::require(viewed.has_value() && viewed->view && viewed->beside && viewed->detachSource && viewed->closeAfter == 12 &&
                                    viewed->events,
                                "--view shows the session in a window, with its layout, its second window and its end");
            Assertions::assertTrue(!learned->view && !learned->events && learned->closeAfter == 0, "without them there is no window and no report");
            const auto planned = parse({"--model", "learned", "--weights", "w.safetensors", "--plan"});
            Assertions::require(planned.has_value() && planned->plan && !learned->plan, "--plan asks for the whole plan");

            const auto volume = parse({"--source", "nifti", "--input", "head.nii", "--modality", "ct", "--origin", "simulated",
                                       "--window", "-160:240"});
            Assertions::require(volume.has_value(), "a volume with its options is valid");
            Assertions::assertTrue(volume->source == SourceKind::Nifti && volume->modality == Modality::ComputedTomography &&
                                       volume->origin == Provenance::Simulated,
                                   "the source, the modality and the origin given");
            Assertions::assertTrue(volume->window == std::pair{-160.0, 240.0}, "the window given");
            Assertions::assertTrue(parse({"--view", "--save-experiment", "window.wbexp"}).has_value(), "a window saves the experiment of its session too");
            const auto records = parse({"--view", "--record-as", "loop.wbrec"});
            Assertions::require(records.has_value() && records->recordAs == "loop.wbrec" && records->record.empty(), "a window is given a file to record to, and records when it is asked");
            Assertions::assertTrue(!parse({"--record-as", "loop.wbrec"}).has_value() && !parse({"--view", "--record-as", "a.wbrec", "--record", "b.wbrec"}).has_value() && !parse({"--view", "--record-as", ""}).has_value() &&
                                       !parse({"--view", "--source", "dicom", "--input", std::filesystem::temp_directory_path().string(), "--record-as", (std::filesystem::temp_directory_path() / "a.wbrec").string()}).has_value(),
                                   "it needs a window, a session that is not recorded whole, a name, and a place that is not among what the session reads");
            const auto kept = parse({"--frames", "20", "--save-experiment", "session.wbexp"});
            Assertions::require(kept.has_value() && kept->saveExperiment == "session.wbexp" && kept->experiment.empty(), "a session can be saved as an experiment once it has run");
            const auto anticipating = parse({"--source", "simulated", "--robot", "--anticipate", "2"});
            Assertions::assertTrue(anticipating->anticipateBy == Anticipation::GoesOn && parse({"--source", "simulated", "--robot", "--anticipate", "2", "--anticipate-by", "tracking"})->anticipateBy == Anticipation::Tracks,
                                   "the guidance expects a probe that goes on moving, unless it is told how to anticipate");
            Assertions::assertTrue(anticipating->commandDelay == 0 && parse({"--source", "simulated", "--robot", "--guide", "observed", "--command-delay", "5"})->commandDelay == 5, "a command reaches the arm at once, unless it is told to be late");
            Assertions::assertTrue(!anticipating->goOnUnseen && parse({"--source", "simulated", "--robot", "--anticipate", "1", "--anticipate-by", "learning", "--go-on-unseen"})->goOnUnseen,
                                   "a guide that learns waits while it finds nothing, unless it is told to go on");
            Assertions::assertTrue(!anticipating->outOfPlane && parse({"--source", "simulated", "--robot", "--out-of-plane", "10:5:resting"})->outOfPlane ==
                                                                    TissueDrift{.amplitudeMetres = 0.010, .periodSeconds = 5.0, .pace = DriftPace::Resting},
                                   "the tissue stays in the plane of the image, unless it is told to leave it");
            Assertions::require(anticipating.has_value() && anticipating->anticipate == 2 && parse({"--source", "simulated", "--robot"})->anticipate == 0,
                                "the guidance of the arm can be told to look further than the frame being acquired");
            const auto sequence = parse({"--source", "mha", "--input", "loop.mha", "--modality", "ultrasound", "--origin", "synthetic", "--window", "0:255"});
            Assertions::require(sequence.has_value() && sequence->source == SourceKind::MetaImage && sequence->input == "loop.mha" &&
                                    sequence->modality == Modality::Ultrasound && sequence->origin == Provenance::Synthetic && sequence->window == std::pair{0.0, 255.0},
                                "a MetaImage file is a source, with the modality, the origin and the window the user gives");
            const auto stills = parse({"--source", "png", "--input", "loop/", "--modality", "ultrasound", "--origin", "simulated", "--window", "0:100"});
            Assertions::require(stills.has_value() && stills->source == SourceKind::Png && stills->input == "loop/" && stills->modality == Modality::Ultrasound && stills->origin == Provenance::Simulated &&
                                    stills->window == std::pair{0.0, 100.0},
                                "PNG images are a source, with the same");
            const auto camera = parse({"--source", "camera", "--input", "/dev/video0", "--size", "64x48", "--record", "seen.wbrec"});
            Assertions::require(camera.has_value() && camera->source == SourceKind::Camera && camera->input == "/dev/video0" && camera->geometry == FrameGeometry{64, 48}, "a camera is a source, named by its device");
            const auto plain = parse({"--source", "nifti", "--input", "head.nii"});
            Assertions::require(plain.has_value(), "a volume alone is valid");
            Assertions::assertTrue(plain->origin == Provenance::Real && plain->modality == Modality::Unknown && !plain->window,
                                   "real data of unknown modality over its own range, unless told otherwise");

            const auto images = parse({"--source", "dicom", "--input", "series/", "--origin", "synthetic", "--window", "-160:240"});
            Assertions::require(images.has_value(), "DICOM images with their options are valid");
            Assertions::assertTrue(images->source == SourceKind::Dicom && images->origin == Provenance::Synthetic &&
                                       images->window == std::pair{-160.0, 240.0} && images->input == "series/",
                                   "the source, the origin, the window and the path given");

            const auto simulated = parse({"--source", "simulated", "--size", "64x64", "--seed", "3", "--probe-sweep", "5:4"});
            Assertions::require(simulated.has_value(), "the simulated source with its options is valid");
            Assertions::assertTrue(simulated->source == SourceKind::Simulated && simulated->geometry == FrameGeometry{64, 64} && simulated->seed == 3,
                                   "the simulated source, its size and its seed");
            Assertions::require(simulated->probeSweep.has_value(), "a sweep was given");
            Assertions::assertNear(0.005, simulated->probeSweep->first, 1e-12, "five millimetres, kept in metres");
            Assertions::assertNear(4.0, simulated->probeSweep->second, 1e-12, "in four seconds");
            Assertions::assertTrue(!parse({"--source", "simulated"})->probeSweep, "without a sweep the probe stays where it is");
            Assertions::assertTrue(!parse({"--source", "simulated"})->pulsation.has_value() && parse({"--source", "simulated"})->scene == 0,
                                   "without them the scene and its pulsation are those of ADR-016");
            Assertions::assertTrue(parse({"--view", "--under-load"}).has_value() && parse({"--view", "--under-load"})->underLoad, "and so does the view of the machine");
            const auto loaded = parse({"--probe", "--under-load"});
            Assertions::require(loaded.has_value() && loaded->probe && loaded->underLoad && !parse({"--probe"})->underLoad, "the probe measures under load when it is asked to");
            Assertions::assertTrue(parse({"--view", "--recordings", "somewhere"}).has_value() && parse({"--view", "--recordings", "somewhere"})->recordings == "somewhere", "a folder whose recordings a window offers");
            Assertions::assertTrue(parse({"--view", "--experiments", "elsewhere"}).has_value() && parse({"--view", "--experiments", "elsewhere"})->experiments == "elsewhere", "and one whose experiments it opens");
            const auto compared = parse({"--source", "simulated", "--model", "linear", "--compare", "shift"});
            Assertions::require(compared.has_value() && compared->compare == ModelKind::Shift && !parse({"--model", "linear"})->compare, "a session is compared with a predictor when it is asked");
            const auto twoCavities = parse({"--source", "simulated", "--scene", "7", "--second-cavity"});
            Assertions::require(twoCavities.has_value() && twoCavities->cavities == 2 && twoCavities->scene == 7 && parse({"--source", "simulated"})->cavities == 1 &&
                                    parse({"--source", "simulated", "--cavities", "4"})->cavities == 4 && parse({"--source", "simulated", "--cavities", "1"})->cavities == 1 &&
                                    parse({"--source", "simulated", "--second-pulsates", "--cavities", "3"})->secondPulsates && !twoCavities->secondPulsates,
                                "a scene is asked a second cavity, and has none unless it is asked");
            const auto seventh = parse({"--source", "simulated", "--scene", "7", "--pulsation", "0.1"});
            Assertions::require(seventh.has_value() && seventh->scene == 7 && seventh->pulsation == 0.1, "a scene is asked for by its number, and its pulsation can be set");
            const auto inPlace = parse({"--source", "simulated", "--pulsation", "0", "--probe-sweep", "5:4"});
            Assertions::require(inPlace.has_value() && inPlace->pulsation == 0.0, "tissue that stays in place under a swept probe is valid");
            // Nothing is written in the folder a series of images is read from: one of its images could be emptied.
            const std::filesystem::path series = std::filesystem::temp_directory_path() / "worldbolt-options-series";
            std::filesystem::create_directories(series / "deeper");
            const std::string folder = series.string();
            const std::string among = (series / "image-3.dcm").string();
            const std::string below = (series / "deeper" / "events.txt").string();
            const std::string beside = (series.parent_path() / "worldbolt-options-events.txt").string();
            for (const std::string_view option : {"--events-file", "--record"}) {
                for (const std::string& inside : {among, below, folder + "/./image-3.dcm"}) {
                    const auto refused = parse({"--source", "dicom", "--input", folder, option, inside});
                    Assertions::require(!refused.has_value() && refused.error().message.contains("in the folder --input reads"),
                                        "{} in the folder of the series is refused", option);
                }
                Assertions::assertTrue(parse({"--source", "dicom", "--input", folder, option, beside}).has_value(), "and beside that folder it is not");
            }
            std::filesystem::remove_all(series);
            const auto trained = parse({"--view", "--train", "a.wbrec", "--train", "b.wbrec", "--train-validation", "v.wbrec", "--train-output", "o.safetensors",
                                        "--train-steps", "1200", "--train-ahead", "3", "--train-actions", "--train-loop"});
            Assertions::require(trained.has_value() && trained->trainLoop && trained->trainOn.size() == 2 && trained->trainOn[1] == "b.wbrec" && trained->trainValidation == "v.wbrec" &&
                                    trained->trainOutput == "o.safetensors" && trained->trainSteps == 1200 && trained->trainAhead == 3 && trained->trainActions,
                                "a training the window starts is asked with its recordings, the one kept apart, its file, its steps and its frames ahead");
            const auto keeping = parse({"--view", "--train", "a.wbrec", "--train-validation", "v.wbrec", "--train-output", "new.safetensors", "--train-candidates"});
            Assertions::require(keeping.has_value() && keeping->trainCandidates && !parse({"--view", "--train", "a.wbrec", "--train-validation", "v.wbrec", "--train-output", "new.safetensors"})->trainCandidates,
                                "a training of the window keeps its candidates when it is asked to, and not otherwise");
            const auto choosing = parse({"--view", "--train", "a.wbrec", "--train-validation", "v.wbrec", "--train-output", "o.safetensors", "--train-choose-on", "c.wbrec", "--train-choose-on", "d.wbrec"});
            Assertions::require(choosing.has_value() && choosing->trainChooseOn == std::vector<std::filesystem::path>{"c.wbrec", "d.wbrec"}, "and chooses its weights on the recordings given for that");
            const auto trainedPlainly = parse({"--view", "--train", "a.wbrec", "--train-validation", "v.wbrec", "--train-output", "o.safetensors"});
            Assertions::require(trainedPlainly.has_value() && trainedPlainly->trainSteps == 6000 && trainedPlainly->trainAhead == 1 && !trainedPlainly->trainActions && !trainedPlainly->trainLoop,
                                "by default 6,000 steps, one frame ahead, told nothing");
            Assertions::assertTrue(parse({"--view"})->trainOn.empty(), "and no training without --train");
            Assertions::assertTrue(parse({"--view", "--measure-again"}).has_value() && parse({"--view", "--measure-again"})->measureAgain && !parse({"--view"})->measureAgain,
                                   "new measures of the links are asked for with the window");
            Assertions::assertTrue(parse({"--view", "--events-file", "events.txt"}).has_value(), "a window writes its events to a file too");
            const auto written = parse({"--events-file", "events.txt"});
            Assertions::require(written.has_value() && written->eventsFile == "events.txt" && !written->events, "a file of events is asked for by its own option");
            const auto shiftOnReplay = parse({"--source", "replay", "--input", "in.wbrec", "--model", "shift"});
            Assertions::require(shiftOnReplay.has_value() && shiftOnReplay->model == ModelKind::Shift, "shifted persistence is accepted on a recording");

            const auto robot = parse({"--source", "simulated", "--robot", "--guide", "observed", "--drift", "2.5:3", "--model", "shift"});
            Assertions::require(robot.has_value(), "the simulated arm with its options is valid");
            Assertions::assertTrue(robot->robot && robot->guide == GuideKind::Observed && robot->model == ModelKind::Shift,
                                   "the arm, what guides it and the model told its motion");
            Assertions::assertNear(0.0025, robot->drift.amplitudeMetres, 1e-12, "2.5 mm of drift, kept in metres");
            Assertions::assertNear(3.0, robot->drift.periodSeconds, 1e-12, "in three seconds");
            Assertions::assertTrue(parse({"--source", "simulated", "--robot", "--anticipate", "1", "--anticipate-by", "learning"})->anticipateBy == Anticipation::Learns, "a guide that learns is asked for");
            const auto plainRobot = parse({"--source", "simulated", "--robot"});
            Assertions::require(plainRobot.has_value(), "the arm alone is valid");
            Assertions::assertTrue(plainRobot->guide == GuideKind::Predicted && plainRobot->drift == TissueDrift{.amplitudeMetres = 0.004, .periodSeconds = 4.0},
                                   "guided by the predicted frame over tissue that drifts 4 mm in 4 s, unless told otherwise");
            Assertions::assertTrue(parse({"--source", "simulated", "--robot", "--guide", "none"})->guide == GuideKind::None, "or by nothing");
            Assertions::assertTrue(!simulated->robot, "and no arm unless asked");

            const auto described = parse({"--weights-info", "model.safetensors"});
            Assertions::require(described.has_value() && described->weightsInfo == "model.safetensors", "--weights-info FILE is valid alone");

            const auto probe = parse({"--probe"});
            Assertions::require(probe.has_value(), "--probe is valid");
            Assertions::assertTrue(probe->probe && probe->probeRead.empty(), "--probe alone reads no file");
            const auto probeRead = parse({"--probe-read", "weights.bin"});
            Assertions::require(probeRead.has_value(), "--probe-read FILE is valid");
            Assertions::assertTrue(probeRead->probe, "--probe-read implies the probe");
            Assertions::assertEqual("weights.bin", probeRead->probeRead.string());
        })
        .Execute();
}};

const speclab::Register refusals{"A command line that cannot be honoured is refused", "app,unit", [] {
    return speclab::Test("APP-OPT-003")
        .Then("unknown options, missing values, bad numbers and inconsistent choices are InvalidArgument", [] {
            const std::initializer_list<std::initializer_list<std::string_view>> commandLines{
                {"--bogus"},
                {"--frames"},
                {"--frames", "many"},
                {"--frames", "-1"},
                {"--frames", "12abc"},
                {"--seed", ""},
                {"--size", "128"},
                {"--size", "0x16"},
                {"--size", "16x"},
                {"--size", "9000x16"},
                {"--source", "camera"},
                {"--model", "jepa"},
                {"--source", "replay"},
                {"--input", "in.wbrec"},
                {"--no-browser"},
                {"--probe-read"},
                {"--source", "nifti"},
                {"--model", "learned", "--weights", "w.safetensors", "--adapter", "0"},
                {"--plan"},
                {"--weights-info"},
                {"--measure-card"},
                {"--measure-card", ""},
                {"--measure-card", "/dev/video0"},
                {"--card-side", "20"},
                {"--card-seconds", "3"},
                {"--measure-card", "/dev/video0", "--card-side", "4.9"},
                {"--measure-card", "/dev/video0", "--card-side", "nan"},
                {"--measure-card", "/dev/video0", "--card-side", "20mm"},
                {"--measure-card", "/dev/video0", "--card-side", "20", "--card-seconds", "0"},
                {"--measure-card", "/dev/video0", "--card-side", "20", "--view"},
                {"--measure-card", "/dev/video0", "--card-side", "20", "--read-arm", "/dev/ttyACM0"},
                {"--measure-card", "/dev/video0", "--card-side", "20", "--seed", "3"},
                {"--read-arm"},
                {"--read-arm", ""},
                {"--read-arm", "/dev/ttyACM0", "--ui"},
                {"--view", "--arm-would-go", "0,300,0"},
                {"--view", "--read-arm", "/dev/ttyACM0", "--probe"},
                {"--view", "--read-arm", "/dev/ttyACM0", "--graph"},
                {"--view", "--read-arm", "/dev/ttyACM0", "--encoder-info", "w.safetensors"},
                {"--view", "--read-arm", "/dev/ttyACM0", "--video-ahead", "w.safetensors", "--backend", "reference"},
                {"--read-arm", "/dev/ttyACM0", "--robot"},
                {"--view", "--read-arm", "/dev/ttyACM0", "--arm-program", "worldbolt-arm"},
                {"--view", "--read-arm", "/dev/ttyACM0", "--arm-record", "run.txt"},
                {"--view", "--read-arm", "/dev/ttyACM0", "--arm-program", "", "--arm-record", "run.txt"},
                {"--view", "--arm-program", "worldbolt-arm", "--arm-record", "run.txt"},
                {"--view", "--read-arm", "/dev/ttyACM0", "--arm-camera", "/dev/video0", "--card-side", "20"},
                {"--choose-arm"},
                {"--view", "--choose-arm"},
                {"--choose-arm", "--arm-program", "worldbolt-arm", "--arm-record", "run.txt"},
                {"--view", "--choose-arm", "--read-arm", "/dev/ttyACM0", "--arm-program", "worldbolt-arm", "--arm-record", "run.txt"},
                {"--view", "--choose-arm", "--arm-program", "worldbolt-arm", "--arm-record", "run.txt", "--arm-camera", "/dev/video0", "--card-side", "20"},
                {"--view", "--choose-arm", "--arm-program", "worldbolt-arm", "--arm-record", "run.txt", "--source", "camera", "--input", "/dev/video0"},
                {"--view", "--read-arm", "/dev/ttyACM0", "--arm-program", "worldbolt-arm", "--arm-record", "run.txt", "--arm-camera", "/dev/video0"},
                {"--view", "--read-arm", "/dev/ttyACM0", "--arm-program", "worldbolt-arm", "--arm-record", "run.txt", "--card-side", "20"},
                {"--view", "--read-arm", "/dev/ttyACM0", "--arm-program", "worldbolt-arm", "--arm-record", "run.txt", "--arm-camera", "/dev/video0", "--card-side", "20", "--source", "camera", "--input", "/dev/video0"},
                {"--read-arm", "/dev/ttyACM0", "--arm-program", "worldbolt-arm", "--arm-record", "run.txt"},
                {"--arm-would-go", "0,300,0", "--frames", "3"},
                {"--weights-info", "model.safetensors", "--frames", "3"},
                {"--source", "dicom"},
                {"--probe-sweep", "5:4"},
                {"--robot"},
                {"--source", "simulated", "--robot", "--probe-sweep", "5:4"},
                {"--source", "simulated", "--robot", "--ui"},
                {"--source", "simulated", "--robot", "--guide", "sometimes"},
                {"--source", "simulated", "--robot", "--drift", "4"},
                {"--source", "simulated", "--guide", "observed"},
                {"--source", "simulated", "--drift", "4:4"},
                {"--model", "shift"},
                {"--source", "simulated", "--model", "shift", "--ui"},
                {"--source", "nifti", "--input", "volume.nii", "--model", "shift"},
                {"--pulsation", "0"},
                {"--train", "a.wbrec", "--train-validation", "v.wbrec", "--train-output", "o.safetensors"},
                {"--view", "--train", "a.wbrec", "--train-output", "o.safetensors"},
                {"--view", "--train", "a.wbrec", "--train-validation", "v.wbrec"},
                {"--view", "--train-steps", "100"},
                {"--view", "--train-actions"},
                {"--view", "--train-loop"},
                {"--view", "--train-choose-on", "c.wbrec"},
                {"--view", "--train", "a.wbrec", "--train-validation", "v.wbrec", "--train-output", "o.safetensors", "--train-loop", "--train-choose-on", "c.wbrec"},
                {"--view", "--train-candidates"},
                {"--save-experiment"},
                {"--ui", "--save-experiment", "e.wbexp"},
                {"--experiment", "e.wbexp", "--record", "./e.wbexp"},
                {"--experiment", "e.wbexp", "--events-file", "e.wbexp"},
                {"--probe", "--save-experiment", "e.wbexp"},
                {"--source", "replay", "--input", "run.wbrec", "--save-experiment", "./run.wbrec"},
                {"--record", "out.wbrec", "--save-experiment", "out.wbrec"},
                {"--events-file", "e.txt", "--save-experiment", "e.txt"},
                {"--source", "simulated", "--anticipate", "2"},
                {"--source", "simulated", "--robot", "--anticipate-by", "staying"},
                {"--source", "simulated", "--robot", "--anticipate", "2", "--anticipate-by", "guessing"},
                {"--source", "simulated", "--robot", "--guide", "observed", "--anticipate", "2"},
                {"--source", "simulated", "--robot", "--anticipate", "0"},
                {"--source", "simulated", "--robot", "--anticipate", "31"},
                {"--source", "simulated", "--command-delay", "2"},
                {"--source", "simulated", "--robot", "--go-on-unseen"},
                {"--source", "simulated", "--robot", "--anticipate", "1", "--anticipate-by", "tracking", "--go-on-unseen"},
                {"--source", "simulated", "--out-of-plane", "10:5"},
                {"--source", "simulated", "--robot", "--out-of-plane", "0:5"},
                {"--source", "simulated", "--robot", "--out-of-plane", "51:5"},
                {"--source", "simulated", "--robot", "--out-of-plane", "10"},
                {"--source", "simulated", "--robot", "--cavities", "2", "--out-of-plane", "10:5"},
                {"--source", "simulated", "--robot", "--command-delay", "0"},
                {"--source", "simulated", "--robot", "--command-delay", "31"},
                {"--source", "simulated", "--robot", "--guide", "none", "--command-delay", "2"},
                {"--source", "mha"},
                {"--source", "png"},
                {"--source", "camera"},
                {"--source", "camera", "--input", "/dev/video0", "--save-experiment", "e.wbexp"},
                {"--source", "camera", "--input", "/dev/video0", "--modality", "ultrasound"},
                {"--source", "camera", "--input", "/dev/video0", "--origin", "simulated"},
                {"--source", "camera", "--input", "/dev/video0", "--robot"},
                {"--source", "simulated", "--modality", "ultrasound"},
                {"--encoder-heads", "6"},
                {"--encoder-info", "e.safetensors", "--encoder-heads", "0"},
                {"--encoder-info", "e.safetensors", "--frames", "3"},
                {"--encoder-info", "e.safetensors", "--encoder-split", "6:avx2"},
                {"--encoder-info", "e.safetensors", "--backend", "vulkan", "--encoder-split", "6"},
                {"--encoder-info", "e.safetensors", "--backend", "vulkan", "--encoder-split", "0:avx2"},
                {"--encoder-info", "e.safetensors", "--backend", "vulkan", "--encoder-split", "6:fastest"},
                {"--frames", "3", "--encoder-split", "6:avx2"},
                {"--encoder-info", "e.safetensors", "--encoder-within", "40:avx2"},
                {"--encoder-info", "e.safetensors", "--backend", "vulkan", "--encoder-within", "40"},
                {"--encoder-info", "e.safetensors", "--backend", "vulkan", "--encoder-within", "0:avx2"},
                {"--encoder-info", "e.safetensors", "--backend", "vulkan", "--encoder-within", "40:fastest"},
                {"--encoder-info", "e.safetensors", "--backend", "vulkan", "--encoder-within", "40:vulkan"},
                {"--encoder-info", "e.safetensors", "--backend", "vulkan", "--encoder-within", "40:avx2", "--encoder-split", "3:avx2"},
                {"--frames", "3", "--encoder-within", "40:avx2"},
                {"--by-parts"},
                {"--model", "learned", "--weights", "w.safetensors", "--by-parts"},
                {"--encoder-info", "e.safetensors", "--lane", "direct"},
                {"--encoder-info", "e.safetensors", "--view"},
                {"--encoder-info"},
                {"--view", "--train-validation", "v.wbrec"},
                {"--view", "--train", "a.wbrec", "--train-validation", "v.wbrec", "--train-output", "o.safetensors", "--train-steps", "0"},
                {"--view", "--train", "a.wbrec", "--train-validation", "v.wbrec", "--train-output", "o.safetensors", "--train-ahead", "17"},
                {"--view", "--train", "a.wbrec", "--train-validation", "v.wbrec", "--train-output", "o.safetensors", "--train-ahead", "none"},
                {"--scene", "3"},
                {"--source", "simulated", "--scene", "third"},
                {"--source", "simulated", "--robot", "--scene", "3"},
                {"--second-cavity"},
                {"--cavities", "2"},
                {"--second-pulsates"},
                {"--source", "simulated", "--second-pulsates"},
                {"--source", "simulated", "--cavities", "1", "--second-pulsates"},
                {"--source", "simulated", "--cavities"},
                {"--source", "simulated", "--cavities", "0"},
                {"--source", "simulated", "--cavities", "5"},
                {"--source", "simulated", "--cavities", "3", "--second-cavity"},
                {"--source", "simulated", "--robot", "--cavities", "3"},
                {"--recordings", "somewhere"},
                {"--experiments", "somewhere"},
                {"--view", "--recordings"},
                {"--compare"},
                {"--compare", "learned"},
                {"--compare", "persistence"},
                {"--model", "linear", "--compare", "linear"},
                {"--compare", "shift", "--model", "linear"},
                {"--ui", "--compare", "linear"},
                {"--under-load"},
                {"--frames", "10", "--under-load"},
                {"--source", "simulated", "--robot", "--second-cavity"},
                {"--measure-again"},
                {"--ui", "--events-file", "events.txt"},
                {"--view", "--train", "a.wbrec", "--train-validation", "v.wbrec", "--train-output", "o.safetensors", "--events-file", "a.wbrec"},
                {"--view", "--train", "a.wbrec", "--train-validation", "v.wbrec", "--train-output", "o.safetensors", "--events-file", "./o.safetensors"},
                {"--source", "replay", "--input", "run.wbrec", "--events-file", "run.wbrec"},
                {"--model", "learned", "--weights", "w.safetensors", "--events-file", "./w.safetensors"},
                {"--record", "out.wbrec", "--events-file", "out.wbrec"},
                {"--source", "replay", "--input", "run.wbrec", "--record", "run.wbrec"},
                {"--events-file"},
                {"--source", "simulated", "--pulsation", "0.6"},
                {"--source", "simulated", "--pulsation", "-0.1"},
                {"--source", "simulated", "--pulsation", "still"},
                {"--source", "simulated", "--probe-sweep", "5"},
                {"--source", "simulated", "--probe-sweep", "5:0"},
                {"--source", "simulated", "--probe-sweep", "-5:4"},
                {"--source", "simulated", "--input", "file.bin"},
                {"--source", "dicom", "--input", "image.dcm", "--modality", "ct"},
                {"--lane", "direct"},
                {"--model", "learned", "--weights", "w.safetensors", "--lane", "tape"},
                {"--ui", "--weights", "w.safetensors", "--plan"},
                {"--model", "learned", "--weights", "w.safetensors", "--backend", "vulkan", "--adapter", "first"},
                {"--model", "learned", "--weights", "w.safetensors", "--backend", "metal"},
                {"--modality", "ct"},
                {"--source", "nifti", "--input", "head.nii", "--modality", "pet"},
                {"--source", "nifti", "--input", "head.nii", "--origin", "replayed"},
                {"--source", "nifti", "--input", "head.nii", "--window", "240:-160"},
                {"--source", "nifti", "--input", "head.nii", "--window", "240"},
                {"--source", "nifti", "--input", "head.nii", "--window", "a:b"},
                {"--source", "replay", "--input", "in.wbrec", "--window", "0:1"},
                {"--model", "learned"},
                {"--backend", "avx2"},
                {"--model", "learned", "--weights", "w.safetensors", "--backend", "gpu"},
                {"--weights", "w.safetensors"},
                {"--model", "linear", "--weights", "w.safetensors"},
                {"--probe", "--ui"},
                {"--ui", "--record", "out.wbrec"},
                {"--view", "--ui"},
                {"--beside"},
                {"--detach-source"},
                {"--view", "--show-machine"},
                {"--close-after", "5"},
                {"--view", "--close-after", "0"},
                {"--view", "--close-after", "soon"},
                {"--ui", "--events"},
            };
            for (const auto& commandLine : commandLines) {
                const auto options = parse(commandLine);
                Assertions::require(!options.has_value(), "{} must be refused", std::vector<std::string_view>{commandLine});
                Assertions::assertTrue(options.error().code == ErrorCode::InvalidArgument, "InvalidArgument");
            }
        })
        .Execute();
}};

} // namespace
