// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the scene of a session, asked what a window would ask it: what it says can
//       be done, what doing it does, what floats over it, and what is drawn of that, read back
//       from the card. The window itself, and its page, are looked at by hand.

#include "../../app/NativeWindow.hpp"

import std;
import speclab;
import worldbolt.core;
import worldbolt.robot;
import worldbolt.events;
import worldbolt.sinks;
import worldbolt.recording;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.app.run;
import worldbolt.compute.vulkan.backend;
import worldbolt.compute.measures;
import worldbolt.compute.safetensors;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.compared;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.arm;
import worldbolt.app.arm;
import worldbolt.app.armed;
import worldbolt.app.cardwatch;
import worldbolt.app.armdevices;
import worldbolt.card;
import worldbolt.sources.camera;
import worldbolt.compute.tensor;
import worldbolt.app.realarm;
import worldbolt.app.latentview;
import worldbolt.app.videoview;
import worldbolt.app.modelview;
import worldbolt.app.conductor;
import worldbolt.app.explained;
import worldbolt.app.guided;
import worldbolt.app.eventsread;
import worldbolt.app.eventsview;
import worldbolt.app.experiment;
import worldbolt.app.experimentview;
import worldbolt.app.graphview;
import worldbolt.app.places;
import worldbolt.app.machineview;
import worldbolt.app.linksview;
import worldbolt.compute.inventory;
import worldbolt.compute.links;
import worldbolt.compute.vulkan;
import worldbolt.compute.machine;
import worldbolt.app.train;
import worldbolt.app.trainingwatch;

#include "../../app/SessionScene.hpp"
#include "../TempFile.hpp"
#include "SceneAsked.hpp"
#include "../card/PaintedCards.hpp"
#include "../card/WatchedCards.hpp"
#include "StatedWeights.hpp"
#include "../sources/DicomBytes.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;
using namespace worldbolt::test;

std::vector<std::string> insetIds(const window::Scene& scene) {
    std::vector<std::string> ids;
    for (const window::Inset& inset : scene.insets()) {
        ids.push_back(inset.id);
    }
    return ids;
}

const speclab::Register saysAndDoes{"The scene of a session says what can be done to it, and does what it says", "app,integration", [] {
    return speclab::Test("APP-WINDOW-001")
        .Then("its controls are those of the session as it stands, with the words of its state; using one does what it says and nothing else; a control that is not described, and a choice that is not offered, are refused with the reason", [] {
            const TempFile file{"scene.wbexp"};
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = sixth;
            options.saveExperiment = file.path();
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, file.path()};

            // What every window says of the data: the stream's own statement of its origin.
            Assertions::assertEqual(std::string{"simulated"}, scene.origin());
            Assertions::assertTrue(!scene.device().empty() && scene.device() == conductor->card()->device(), "and what draws it: the card, as it names itself");

            // Before its first frame: everything a session has, and nothing it has not.
            std::vector<std::string> ids;
            for (const window::Control& control : scene.controls()) {
                ids.push_back(control.id);
            }
            Assertions::assertTrue(ids == std::vector<std::string>{"run", "step", "restart", "model", "compare", "takeout:source", "experiment:save"},
                                   "the controls of a session with a file to save to, no arm, no training and its path closed");
            Assertions::assertTrue(controlOf(scene, "run").label == "Pause" && !controlOf(scene, "step").enabled && !controlOf(scene, "experiment:save").enabled,
                                   "it runs: it can be paused, not stepped; and it has no frame to save yet");
            const window::Control model = controlOf(scene, "model");
            Assertions::assertTrue(model.value == "learned" && model.choices.size() == conductor->offered().size() &&
                                       std::ranges::all_of(model.choices, [](const window::Choice& choice) { return !choice.label.empty(); }),
                                   "the choice of the model offers what the session offers, each in words, and says the one in force");

            // A line says what saving will write, and that it is the session since its last start only.
            const auto lineOf = [&](std::string_view label) {
                const auto rows = scene.figures("");
                const auto found = std::ranges::find(rows, label, [](const window::Row& row) { return std::string_view{row.label}; });
                Assertions::require(found != rows.end(), "the line '{}' is listed", label);
                return *found;
            };
            Assertions::assertTrue(lineOf("Experiment").value == std::format("not saved: {} will hold the frames since the last start", file.path().filename().string()) &&
                                       lineOf("Experiment").from.contains("Nothing the window showed before that start will be in it"),
                                   lineOf("Experiment").value);
            beats(*conductor, 3);
            Assertions::assertTrue(controlOf(scene, "experiment:save").enabled, "with a frame run, the session can be saved");
            // The figures name the frame they are of. An image that still changes names none: its words are read apart, and later.
            Assertions::assertTrue(lineOf("Frames").value == "3 observed, 1 scored, at frame 2" && lineOf("Frames").from.contains("an image can be of a later frame than these figures"),
                                   lineOf("Frames").value);
            Assertions::require(scene.captions("", 800, 300).size() == 3 && scene.captions("", 800, 300).front().text == "observed", "while the session runs, the observed image names no frame");
            // Pause, then one step.
            Assertions::require(scene.act("run", "").has_value() && conductor->state().paused, "the control that pauses does");
            Assertions::assertEqual(std::string{"observed, frame 2"}, scene.captions("", 800, 300).front().text);
            Assertions::assertTrue(controlOf(scene, "run").label == "Run" && controlOf(scene, "step").enabled, "paused, it can be run or stepped");
            beats(*conductor, 2);
            Assertions::assertEqual(3U, conductor->state().steps);
            Assertions::require(scene.act("step", "").has_value(), "the control of one step");
            // A step was asked: the image is about to change, and names no frame until the step has run.
            Assertions::assertEqual(std::string{"observed"}, scene.captions("", 800, 300).front().text);
            beats(*conductor, 2);
            Assertions::assertEqual(4U, conductor->state().steps);
            Assertions::assertEqual(std::string{"observed, frame 3"}, scene.captions("", 800, 300).front().text);
            Assertions::require(scene.act("run", "").has_value() && !conductor->state().paused, "and it runs again");

            // The experiment: saved to the file it was given, and the control then names it.
            Assertions::require(scene.act("experiment:save", "").has_value() && std::filesystem::exists(file.path()), "the control that saves writes the file");
            Assertions::assertEqual(std::format("Saved as {}: save again", file.path().filename().string()), controlOf(scene, "experiment:save").label);
            const auto saved = readExperiment(file.path());
            Assertions::require(saved.has_value() && saved->measured.has_value() && saved->measured->frames == 4, "it is the session up to its fourth frame");
            Assertions::assertTrue(scene.saved() == std::vector<std::filesystem::path>{file.path()}, "and the scene keeps what it saved");
            Assertions::assertTrue(lineOf("Experiment").value == std::format("{}: the first 4 frames of this start", file.path().filename().string()) &&
                                       lineOf("Experiment").from.contains(file.path().string()) && lineOf("Experiment").from.contains("nothing the window showed before that start is"),
                                   lineOf("Experiment").value);
            // The session goes on: the file still holds its first four frames, and the line still says four.
            beats(*conductor, 3);
            Assertions::assertTrue(conductor->state().steps == 7 && lineOf("Experiment").value.contains("the first 4 frames of this start") &&
                                       lineOf("Experiment").from.contains("The frames run since the saving are not in it"),
                                   lineOf("Experiment").value);
            std::filesystem::remove(file.path());

            // Another model: the session starts again with it; one that is not offered is refused.
            Assertions::require(scene.act("model", "linear").has_value(), "a model the session offers is taken");
            Assertions::assertTrue(conductor->state().kind == ModelKind::Linear && conductor->state().steps == 0 && controlOf(scene, "model").value == "linear",
                                   "the session is that of the model chosen, from its first frame");
            // What was saved is of the start before: the line says so, and that the session that runs is not saved.
            Assertions::assertTrue(lineOf("Experiment").value == std::format("{}: 4 frames of an earlier start; the session that runs is not saved", file.path().filename().string()) &&
                                       lineOf("Experiment").from.contains("start number 1") && lineOf("Experiment").from.contains("now at its start number 2"),
                                   lineOf("Experiment").value);
            Assertions::assertEqual(std::string{"0 observed, 0 scored"}, lineOf("Frames").value);
            const auto unknownModel = scene.act("model", "oracle");
            Assertions::require(!unknownModel.has_value() && unknownModel.error() == "'oracle' is not a model this session offers", "a model that is not offered is refused");
            Assertions::assertTrue(conductor->state().kind == ModelKind::Linear, "and the session is left as it was");
            Assertions::require(scene.act("restart", "").has_value() && conductor->state().starts == 3, "started again, it counts one more start");

            // Compared with a predictor that learns nothing: two lines on one scale, for the same frames.
            Assertions::assertTrue(controlOf(scene, "compare").value.empty() && scene.charts().front().against.empty(), "compared with nothing, the chart has one line");
            Assertions::require(scene.act("compare", "persistence").has_value(), "the session is compared with persistence");
            beats(*conductor, 6);
            const window::Chart both = scene.charts().front();
            Assertions::require(controlOf(scene, "compare").value == "persistence" && both.points.size() == 4 && both.against.size() == 4 && both.names.contains("amber: persistence"),
                                "the chart has two lines of a point for each frame both had predicted");
            Assertions::assertTrue(std::max(std::ranges::max(both.points), std::ranges::max(both.against)) == 1.0F && std::ranges::min(both.points) >= 0.0F, "on one scale, the largest of both at its top");
            const auto noOther = scene.act("compare", "learned");
            Assertions::require(!noOther.has_value() && noOther.error() == "this session cannot be compared with 'learned'" && scene.act("compare", "").has_value() &&
                                    controlOf(scene, "compare").value.empty(),
                                "what is not offered is refused, and a comparison is ended");

            // A device taken out and brought back.
            Assertions::assertTrue(scene.detached().empty() && controlOf(scene, "takeout:source").label == "Take the source out", "the source is in the window");
            Assertions::require(scene.act("takeout:source", "").has_value(), "the source is taken out");
            Assertions::assertTrue(scene.detached().size() == 1 && controlOf(scene, "takeout:source").label == "Bring the source back", "it has a window of its own, and the control says so");
            Assertions::require(scene.act("takeout:source", "").has_value() && scene.detached().empty(), "and is brought back");

            // What is not described is not done.
            for (const std::string_view id : {"takeout:arm", "training", "training:use", "path:next", "path:back", "nothing"}) {
                const auto refused = scene.act(std::string{id}, "");
                Assertions::require(!refused.has_value() && refused.error() == std::format("the session has no control '{}'", id), "'{}' is not a control of this session", id);
            }
            const SessionScene unsaved{*conductor, places, nullptr, false};
            Assertions::assertTrue(!described(unsaved, "experiment:save") && !unsaved.act("experiment:save", "").has_value(), "a scene with no file to save to offers no saving");
            Assertions::assertTrue(std::ranges::none_of(unsaved.figures(""), [](const window::Row& row) { return row.label == "Experiment"; }), "and says nothing of one");
        })
        .Execute();
}};

/// Whether a pixel of four bytes is the amber of the station that is explained, whichever of red
/// and blue comes first.
bool amber(std::span<const std::uint8_t> pixels, std::uint32_t width, std::uint32_t column, std::uint32_t row) {
    const std::size_t at = (static_cast<std::size_t>(row) * width + column) * 4;
    const std::uint8_t first = pixels[at];
    const std::uint8_t green = pixels[at + 1];
    const std::uint8_t third = pixels[at + 2];
    return std::max(first, third) > 200 && std::min(first, third) < 140 && green > 160 && green < 235;
}

/// Whether the top edge of a box is drawn in amber: looked for about its middle.
bool markedAt(std::span<const std::uint8_t> pixels, std::uint32_t width, Area box) {
    const auto column = static_cast<std::uint32_t>(box.x + 0.5F * box.width);
    const auto top = static_cast<std::uint32_t>(box.y);
    for (std::uint32_t row = top > 3 ? top - 3 : 0; row <= top + 4; ++row) {
        for (std::uint32_t at = column - 3; at <= column + 3; ++at) {
            if (amber(pixels, width, at, row)) {
                return true;
            }
        }
    }
    return false;
}

const speclab::Register namesTheImageWhileItRuns{"While a session runs, the observed image names a frame it is not before", "app,integration", [] {
    return speclab::Test("APP-WINDOW-017")
        .Then("the words name the oldest frame of the images the window still holds, which the one on its screen is or follows; an image skipped and given back at once moves nothing, nor one of another view; paused, the frame is named; and a session started again names none until an image of it is held", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, {}};
            const auto formats = scene.formats();
            if (!formats || formats->empty()) {
                std::println("this adapter exports no image: nothing is held, and nothing is named");
                beats(*conductor, 3);
                Assertions::assertEqual(std::string{"observed"}, scene.captions("", 800, 300).front().text);
                return;
            }
            const auto held = [&](const window::View& view) {
                const auto image = scene.draw(view, 800, 300, formats->front());
                Assertions::require(image.has_value(), "an image must be drawn: {}", image ? "" : image.error());
                return image->ticket;
            };
            const auto words = [&](const window::View& view) { return scene.captions(view, 800, 300).front().text; };
            beats(*conductor, 3);
            Assertions::assertEqual(std::string{"observed"}, words(""));
            const std::uint64_t first = held(""); // shown, of frame 2
            Assertions::assertEqual(std::string{"observed, frame 2 or later"}, words(""));
            beats(*conductor, 2);
            const std::uint64_t skipped = held(""); // of frame 4, waiting while the first is on the screen
            Assertions::assertEqual(std::string{"observed, frame 2 or later"}, words(""));
            beats(*conductor, 3);
            const std::uint64_t third = held(""); // of frame 7: it takes the place of the one that waited, which is given back
            scene.release(skipped);
            Assertions::assertEqual(std::string{"observed, frame 2 or later"}, words(""));
            scene.release(first); // the third is on the screen
            Assertions::assertEqual(std::string{"observed, frame 7 or later"}, words(""));
            // The source in a window of its own has images of its own.
            Assertions::assertEqual(std::string{"observed"}, words("source"));
            beats(*conductor, 1);
            const std::uint64_t alone = held("source");
            Assertions::assertTrue(words("source") == "observed, frame 8 or later" && words("") == "observed, frame 7 or later", "each window names its own");
            // Paused, the image that stays is named; a step asked, it is the one before or a later one.
            Assertions::require(scene.act("run", "").has_value(), "the session is paused");
            Assertions::assertEqual(std::string{"observed, frame 8"}, words(""));
            Assertions::require(scene.act("step", "").has_value(), "one step is asked");
            Assertions::assertEqual(std::string{"observed, frame 7 or later"}, words(""));
            // Started again: what the window still holds is of the session before, and says nothing of this one.
            Assertions::require(scene.act("restart", "").has_value() && scene.act("run", "").has_value(), "the session is started again, and runs");
            beats(*conductor, 2);
            Assertions::assertEqual(std::string{"observed"}, words(""));
            scene.release(third);
            scene.release(alone);
            const std::uint64_t anew = held("");
            Assertions::assertEqual(std::string{"observed, frame 1 or later"}, words(""));
            scene.release(anew);
            Assertions::assertEqual(std::string{"observed"}, words(""));
        })
        .Execute();
}};

const speclab::Register drawsWhatFloats{"What floats over a session is listed, drawn where it is placed, and pressed there", "app,integration", [] {
    return speclab::Test("APP-WINDOW-002")
        .Then("the views that float are those the session has; a closed one has no words; the path, opened, is drawn where its panel is, its station that is explained in amber on the pixels read back from the card, and that station changes with the control and with a press on another", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = sixth;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false};
            beats(*conductor, 4);
            Assertions::assertTrue(insetIds(scene) == std::vector<std::string>{"latents", "model", "experiment", "graph", "path"}, "a learned model without an arm, on a machine that was not surveyed");
            for (const window::Inset& inset : scene.insets()) {
                Assertions::assertTrue(inset.captions.empty() && inset.rows.empty() && !inset.title.empty() && !inset.note.empty(),
                                       std::format("the view '{}' is closed: it has its title, and no words", inset.id));
            }
            Assertions::assertTrue(!described(scene, "path:next") && !described(scene, "path:back"), "a path that is closed is not walked");

            // The path is opened over the scene, at a place given in fractions of it.
            const std::uint32_t width = 1000;
            const std::uint32_t height = 700;
            scene.placeInset("path", true, 0.1, 0.2, 0.8, 0.6);
            scene.placeInset("no such view", true, 0.0, 0.0, 1.0, 1.0);
            const Area where{100.0F, 140.0F, 800.0F, 420.0F};
            const auto drawnAt = [&](std::size_t station, std::string_view when) {
                const auto pixels = scene.drawToHost("", width, height);
                Assertions::require(pixels.has_value() && pixels->size() == std::size_t{4} * width * height, "the scene must be drawn in host memory: {}", pixels ? "" : pixels.error());
                for (std::size_t other = 0; other < pathStations; ++other) {
                    Assertions::require(markedAt(*pixels, width, stationBox(where, other)) == (other == station),
                                        "{}: of the pixels read back, the box of the station {} is {} in amber", when, other + 1, other == station ? "the one" : "not");
                }
            };
            drawnAt(0, "opened");
            Assertions::assertTrue(insetIds(scene) == std::vector<std::string>{"latents", "model", "experiment", "graph", "path"}, "a view that does not exist is not opened");
            const auto opened = scene.insets();
            const window::Inset& path = opened.back();
            Assertions::require(path.captions.size() == pathStations + 1 && path.captions.back().place == window::CaptionPlace::Told &&
                                    path.captions.back().text.starts_with("1 of 5. Where the frames come from"),
                                "the path that is open has the words of its stations and of the one explained");
            for (const window::Caption& caption : path.captions) {
                Assertions::assertTrue(caption.x >= 0.0 && caption.y >= 0.0 && caption.x + caption.width <= 1.0 + 1e-6 && caption.y + caption.height <= 1.0 + 1e-6,
                                       "its words are placed in fractions of the view");
            }
            Assertions::assertTrue(!path.rows.empty() && std::ranges::all_of(path.rows, [](const window::Row& row) { return !row.from.empty(); }),
                                   "and its lines say where they come from");
            Assertions::assertTrue(!controlOf(scene, "path:back").enabled && controlOf(scene, "path:next").label == "Path: next (2 of 5)", "at its first station, it goes on only");

            // Walked with its control.
            Assertions::require(scene.act("path:next", "").has_value(), "the control that goes on");
            drawnAt(1, "after the control");
            Assertions::assertTrue(scene.insets().back().captions.back().text.starts_with("2 of 5. Where the weights travel") && controlOf(scene, "path:back").enabled,
                                   "the second station is explained");
            // A press on the box of the last station: where it is in the scene, in fractions of it.
            const Area last = stationBox(where, 4);
            scene.point("", static_cast<double>(last.x + 0.5F * last.width) / width, static_cast<double>(last.y + 0.5F * last.height) / height);
            drawnAt(4, "after a press");
            Assertions::assertTrue(controlOf(scene, "path:next").label == "Path: at its end" && !controlOf(scene, "path:next").enabled, "at its last station, it goes back only");
            Assertions::assertTrue(scene.insets().back().captions.back().text.contains("This session has no arm"), "which says what this session lacks");
            // A press on the path beside its boxes, and one beside the path, change nothing.
            scene.point("", static_cast<double>(where.x + 20.0F) / width, static_cast<double>(where.y + where.height - 10.0F) / height);
            scene.point("", 0.02, 0.95);
            drawnAt(4, "after a press elsewhere");
            Assertions::require(scene.act("path:back", "").has_value(), "the control that goes back");
            drawnAt(3, "after going back");

            // Closed again: nothing of it is drawn, and it is no longer walked.
            scene.placeInset("path", false, 0.0, 0.0, 0.0, 0.0);
            const auto closed = scene.drawToHost("", width, height);
            Assertions::require(closed.has_value(), "the scene must be drawn");
            for (std::size_t station = 0; station < pathStations; ++station) {
                Assertions::assertTrue(!markedAt(*closed, width, stationBox(where, station)), "a path that is closed is not drawn");
            }
            Assertions::assertTrue(scene.insets().back().captions.empty() && !described(scene, "path:next") && !scene.act("path:next", "").has_value(),
                                   "and has neither words nor controls");

            // Another model: the views of a learned model go with it.
            Assertions::require(scene.act("model", "persistence").has_value(), "the model is changed");
            beats(*conductor, 2);
            Assertions::assertTrue(insetIds(scene) == std::vector<std::string>{"experiment", "graph", "path"}, "persistence has neither latents nor bricks: its path remains");
        })
        .Execute();
}};

const speclab::Register pathOpensWhatItNames{"A station of the path opens the views it names", "app,integration", [] {
    return speclab::Test("APP-WINDOW-004")
        .Then("at a station that names views the session has and that are closed, a control offers to open them, by their titles; using it asks the page for each, until the page says the view is open; a station that names none, or only views the session has not, offers nothing", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = sixth;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false};
            beats(*conductor, 3);
            const auto askedFor = [&] {
                std::vector<std::string> ids;
                for (const window::Inset& inset : scene.insets()) {
                    if (inset.asked) {
                        ids.push_back(inset.id);
                    }
                }
                return ids;
            };
            Assertions::assertTrue(!described(scene, "path:show") && !scene.act("path:show", "").has_value(), "a path that is closed opens nothing");
            scene.placeInset("path", true, 0.1, 0.1, 0.8, 0.6);
            // The frames name no view. The weights name the machine, which was not surveyed here: nothing to open.
            Assertions::assertTrue(!described(scene, "path:show"), "the first station names no view");
            Assertions::require(scene.act("path:next", "").has_value(), "to the weights");
            Assertions::assertTrue(!described(scene, "path:show") && !scene.act("path:show", "").has_value(), "a view the session has not is not offered");
            // A latent names the bricks and the latents, both closed.
            Assertions::require(scene.act("path:next", "").has_value(), "to a latent");
            Assertions::assertEqual(std::string{"Path: open Model and Latents"}, controlOf(scene, "path:show").label);
            Assertions::assertTrue(askedFor().empty(), "nothing is asked of the page before the control is used");
            Assertions::require(scene.act("path:show", "").has_value(), "the control that opens");
            Assertions::assertTrue(askedFor() == std::vector<std::string>{"latents", "model"}, "the page is asked for both");
            // The page opens one, and says where it is: it is no longer asked for, and no longer offered.
            scene.placeInset("model", true, 0.2, 0.3, 0.5, 0.4);
            Assertions::assertTrue(askedFor() == std::vector<std::string>{"latents"} && controlOf(scene, "path:show").label == "Path: open Latents", "one remains");
            scene.placeInset("latents", true, 0.3, 0.3, 0.5, 0.4);
            Assertions::assertTrue(askedFor().empty() && !described(scene, "path:show"), "both are open: nothing is asked, nothing offered");
            // Folded again by the user, a view is offered again, and not opened against them.
            scene.placeInset("model", false, 0.0, 0.0, 0.0, 0.0);
            Assertions::assertTrue(askedFor().empty() && controlOf(scene, "path:show").label == "Path: open Model", "a view that was folded is offered, not asked for");
            // The score names no view; the arm names one this session has not.
            Assertions::require(scene.act("path:next", "").has_value() && !described(scene, "path:show"), "the score names no view");
            Assertions::require(scene.act("path:next", "").has_value() && !described(scene, "path:show"), "this session has no arm to open");
            // A view asked for, then lost with its model, is not asked for when the model comes back.
            Assertions::require(scene.act("path:back", "").has_value() && scene.act("path:back", "").has_value() && scene.act("path:show", "").has_value(), "the bricks are asked for");
            Assertions::assertTrue(askedFor() == std::vector<std::string>{"model"}, "asked");
            Assertions::require(scene.act("model", "persistence").has_value() && askedFor().empty(), "persistence has no bricks: nothing is asked");
            Assertions::require(scene.act("model", "learned").has_value() && askedFor().empty(), "and nothing opens by itself when the learned model is back");
        })
        .Execute();
}};

const speclab::Register showsWhatPasses{"The window shows what passes between the bricks while their view is open", "app,integration", [] {
    return speclab::Test("APP-WINDOW-008")
        .Then("closed, nothing is followed and the session measures the same; open, the lines say what passed for the frame the session just scored; closed again, it is forgotten", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = sixth;
            // On one backend named: left to choose, each session is placed where its own step was measured the fastest,
            // and two backends give errors that differ within their tolerance.
            options.backend = BackendKind::Reference;
            const auto conductor = conducting(options);
            const auto alone = conducting(options);
            if (!conductor || !alone) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false};
            const auto passed = [&] {
                for (const window::Inset& inset : scene.insets()) {
                    for (const auto& row : inset.rows) {
                        if (inset.id == "model" && row.label == "What passed") {
                            return row.value;
                        }
                    }
                }
                return std::string{};
            };
            beats(*conductor, 4);
            Assertions::assertTrue(passed().empty() && !conductor->passing(), "the view is closed: nothing is followed");
            scene.placeInset("model", true, 0.05, 0.1, 0.9, 0.5);
            Assertions::assertTrue(passed().empty(), "opened between two steps, it has nothing to show yet");
            beats(*conductor, 2);
            Assertions::assertTrue(passed().starts_with("for frame 5, a number for each patch"), std::format("the sixth frame is number 5: '{}'", passed()));
            beats(*alone, 6);
            Assertions::assertTrue(conductor->state().steps == 6 && !conductor->state().errors.empty() && conductor->state().errors == alone->state().errors, "looking changes no figure of the session");
            scene.placeInset("model", false, 0.0, 0.0, 0.0, 0.0);
            Assertions::assertTrue(passed().empty() && !conductor->passing(), "closed, it is forgotten");
        })
        .Execute();
}};

const speclab::Register placesABrickFromItsView{"A brick of the learned model is put on another backend from the view that shows it", "app,integration", [] {
    return speclab::Test("APP-WINDOW-016")
        .Then("while the view of the model is open, each brick has a choice with who computes it; another answer starts the session again with that brick there and the others where they were, which the view, its choices and the engine then say; the session measures what it measured; put back, the model is on one backend again; a session of another model offers none", [] {
            const TempFile file{"placed.wbexp"};
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = sixth;
            options.backend = BackendKind::Reference;
            options.saveExperiment = file.path();
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, file.path()};
            beats(*conductor, 6);
            const double before = conductor->state().statistics.meanSquaredError;
            Assertions::assertTrue(!described(scene, "model:predictor") && !scene.act("model:predictor", "half").has_value(), "closed, the view of the model changes nothing");
            scene.placeInset("model", true, 0.05, 0.1, 0.9, 0.5);
            Assertions::require(scene.drawToHost("", 1000, 700).has_value(), "the scene must be drawn with the view of its model");
            for (const std::string_view brick : {"model:encoder", "model:predictor", "model:decoder"}) {
                Assertions::assertTrue(controlOf(scene, brick).value == "reference" && controlOf(scene, brick).choices.size() == 5, "each brick has its choice, with who computes it");
            }
            Assertions::assertTrue(!conductor->with().bricks->sharedOut, "one backend computes them");

            Assertions::require(scene.act("model:predictor", "half").has_value(), "the predictor is put elsewhere");
            Assertions::assertTrue(conductor->state().steps == 0 && conductor->state().starts == 2 && conductor->state().kind == ModelKind::Learned, "the session starts again, with its model");
            Assertions::assertTrue(controlOf(scene, "model:encoder").value == "reference" && controlOf(scene, "model:predictor").value == "half" && controlOf(scene, "model:decoder").value == "reference",
                                   "the predictor alone moved");
            Assertions::assertTrue(conductor->with().bricks->crosses(0, 1) && conductor->with().bricks->crosses(1, 2) &&
                                       conductor->with().engine.contains("\nengine      predictor on the half-precision backend"),
                                   "the view and the engine say it");
            beats(*conductor, 6);
            const double shared = conductor->state().statistics.meanSquaredError;
            Assertions::require(std::abs(shared - before) < 1e-4, "the error is that of one backend, near what 16-bit floats keep: {} and {}", shared, before);
            // Another model keeps the place of the bricks for when the learned one is back, and offers none.
            Assertions::require(conductor->restart(ModelKind::Persistence).has_value(), "another model is taken");
            Assertions::assertTrue(!described(scene, "model:predictor") && !scene.act("model:predictor", "reference").has_value(), "a model that learned nothing has no brick to place");
            Assertions::require(conductor->restart(ModelKind::Learned).has_value(), "the learned model is taken back");
            Assertions::assertTrue(controlOf(scene, "model:predictor").value == "half", "with its bricks where they were");
            beats(*conductor, 3);
            Assertions::require(scene.act("experiment:save", "").has_value(), "the session can be saved");
            const auto read = readExperiment(file.path());
            Assertions::assertTrue(read.has_value() && std::ranges::contains(read->options, std::pair<std::string, std::string>{"--bricks", "reference:half:reference"}), "with who computes each brick");

            const auto refused = scene.act("model:predictor", "abacus");
            Assertions::assertTrue(!refused.has_value() && refused.error().contains("'abacus' is not a backend") && conductor->state().steps == 3, "an answer that is not offered is refused, and the session goes on");
            Assertions::require(scene.act("model:predictor", "reference").has_value(), "the predictor is put back");
            Assertions::assertTrue(!conductor->with().bricks->sharedOut && conductor->assembled().backend == BackendKind::Reference && !conductor->assembled().bricks, "one backend computes the model again");
        })
        .Execute();
}};

/// A recording of 16 frames of the synthetic source at 32 x 32.
void recordSynthetic(const std::filesystem::path& path, std::uint64_t seed) {
    auto source = SyntheticUltrasoundSource::create({.geometry = {32, 32}, .frameCount = 16, .seed = seed});
    Assertions::require(source.has_value(), "the synthetic source must be creatable");
    auto writer = RecordingWriter::create(path, (*source)->description(), false);
    Assertions::require(writer.has_value(), "the recording must be creatable");
    for (auto frame = (*source)->next(); frame; frame = (*source)->next()) {
        Assertions::require(writer->write(*frame, nullptr).has_value(), "a frame must be written");
    }
    Assertions::require(writer->close().has_value(), "the recording must close");
}

const speclab::Register putsACandidateInTheSession{"A candidate a training kept is put in the session from its window", "app,integration", [] {
    return speclab::Test("APP-WINDOW-005")
        .Then("the candidates a training kept as files are offered by their step and their error, with a first answer that is none of them; choosing one starts the session again with its weights, which the session names by their digest; one that was not kept is refused; a training that keeps none offers none", [] {
            const TempFile first{"scene-first.wbrec"};
            const TempFile apart{"scene-apart.wbrec"};
            const TempFile output{"scene-trained.safetensors"};
            recordSynthetic(first.path(), 1);
            recordSynthetic(apart.path(), 3);
            TrainOptions asked;
            asked.recordings = {first.path()};
            asked.validation = apart.path();
            asked.output = output.path();
            asked.steps = 30;
            asked.batch = 4;
            asked.report = 10;
            asked.threads = 2;
            asked.keepCandidates = true;
            const std::array<std::filesystem::path, 3> files{candidateFile(output.path(), 10), candidateFile(output.path(), 20), candidateFile(output.path(), 30)};
            for (const std::filesystem::path& file : files) {
                std::filesystem::remove(file);
            }
            Options options;
            options.geometry = {32, 32};
            options.frames = 0;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            TrainingWatch training{asked};
            const SessionScene scene{*conductor, places, nullptr, false, &training};
            beats(*conductor, 3);
            Assertions::assertTrue(described(scene, "training") && !described(scene, "training:candidate"), "before a training kept anything, no candidate is offered");
            Assertions::require(scene.act("training", "").has_value(), "the training is started from the scene");
            for (int waited = 0; waited < 600 && training.watched().state != TrainingWatched::State::Written && training.watched().state != TrainingWatched::State::Failed; ++waited) {
                std::this_thread::sleep_for(std::chrono::milliseconds{50});
            }
            const TrainingWatched watched = training.watched();
            Assertions::require(watched.state == TrainingWatched::State::Written && watched.candidates.size() == 3, "the training must end, with its three candidates: {}", watched.said);
            for (std::size_t i = 0; i < files.size(); ++i) {
                Assertions::require(watched.candidates[i].file == files[i] && std::filesystem::exists(files[i]), "the candidate of step {} was kept, and the window knows its file", 10 * (i + 1));
            }
            const window::Control offered = controlOf(scene, "training:candidate");
            Assertions::require(offered.choices.size() == 4 && offered.value.empty() && offered.choices[0].value.empty() && offered.choices[0].label == "none: choose among 3 kept",
                                "three candidates are offered, after an answer that is none of them, and none is in force");
            for (std::size_t i = 0; i < 3; ++i) {
                Assertions::assertEqual(std::format("step {}: {:.6f}", watched.candidates[i].step, watched.candidates[i].error), offered.choices[i + 1].label);
            }
            // The candidate of step 20 is put in the session: it starts again with those weights, named by their digest.
            const std::uint64_t startsBefore = conductor->state().starts;
            Assertions::require(scene.act("training:candidate", "20").has_value(), "a candidate that was kept is put in the session");
            const auto digest = digestOfFile(files[1]);
            Assertions::require(digest.has_value(), "the candidate has a digest");
            Assertions::assertTrue(conductor->state().kind == ModelKind::Learned && conductor->state().starts == startsBefore + 1 && conductor->with().engine.contains(*digest) &&
                                       controlOf(scene, "training:candidate").value == "20",
                                   "the session is that of the candidate, and the choice says which is in force");
            beats(*conductor, 4);
            Assertions::assertEqual(2U, conductor->state().statistics.scoredFrames);
            // Another model, then the learned one again: its weights are still the candidate's.
            Assertions::require(scene.act("model", "persistence").has_value() && scene.act("model", "learned").has_value(), "the model is changed and changed back");
            Assertions::assertTrue(conductor->with().engine.contains(*digest) && controlOf(scene, "training:candidate").value == "20", "the learned model of the session is still that candidate");
            // What was not kept is not put, and what was asked is said.
            const auto none = scene.act("training:candidate", "");
            const auto unknown = scene.act("training:candidate", "15");
            Assertions::require(!none.has_value() && none.error() == "choose one of the candidates the training kept" && !unknown.has_value() &&
                                    unknown.error() == "the training kept no candidate of step '15'",
                                "the answer that is none, and a step that was not kept, are refused with the reason");
            Assertions::assertTrue(conductor->with().engine.contains(*digest), "and the session is left as it was");
            // Trained again, the training fails at once, since its file exists: the candidates it kept before are files still, and still offered.
            Assertions::require(scene.act("training", "").has_value(), "the training is asked again");
            for (int waited = 0; waited < 600 && training.watched().state != TrainingWatched::State::Failed && training.watched().state != TrainingWatched::State::Written; ++waited) {
                std::this_thread::sleep_for(std::chrono::milliseconds{50});
            }
            Assertions::require(training.watched().state == TrainingWatched::State::Failed && training.watched().said.contains("is never written over"),
                                "a training whose file exists does not run again: {}", training.watched().said);
            Assertions::assertTrue(controlOf(scene, "training:candidate").choices.size() == 4 && scene.act("training:candidate", "10").has_value() &&
                                       conductor->with().engine.contains(*digestOfFile(files[0])),
                                   "what the training before kept is still offered, and still put in the session");
            Assertions::require(scene.act("training:candidate", "20").has_value(), "the candidate of step 20 again");
            Assertions::assertTrue(described(scene, "training:use") && controlOf(scene, "training").label == "Train again", "and so are the weights it wrote, which are still its file");
            // The weights the training wrote take the place of the candidate.
            Assertions::require(scene.act("training:use", "").has_value(), "the weights the training wrote are put in the session");
            Assertions::assertTrue(controlOf(scene, "training:candidate").value.empty() && conductor->with().engine.contains(*digestOfFile(output.path())), "no candidate is in force then");
            for (const std::filesystem::path& file : files) {
                std::filesystem::remove(file);
            }
        })
        .Execute();
}};

const speclab::Register assemblesItsExperiment{"What a session is made of is changed from its window, as the command line would", "app,integration", [] {
    return speclab::Test("APP-WINDOW-006")
        .Then("while the view of the experiment is open, the scene offers the choices its options allow; another scene, a second cavity, a probe that is swept and another backend each start the session again as the command line would have made it; what the command line refuses is refused with its reason and the session goes on; saved, the experiment is the one that was assembled", [] {
            const TempFile file{"assembled.wbexp"};
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = sixth;
            options.backend = BackendKind::Reference;
            options.saveExperiment = file.path();
            const TempFile folder{"recordings"};
            std::filesystem::create_directory(folder.path());
            {
                Options swept;
                swept.source = SourceKind::Simulated;
                swept.geometry = {64, 64};
                swept.frames = 6;
                swept.probeSweep = std::pair{0.004, 3.0};
                swept.record = folder.path() / "swept.wbrec";
                auto run = prepareRun(swept, nullptr);
                Assertions::require(run.has_value() && drive(**run, swept.frames).has_value(), "a recording must be made to choose");
                std::ofstream{folder.path() / "broken.wbrec"} << "no recording";
                std::ofstream volume{folder.path() / "volume.mha", std::ios::binary};
                volume << "ObjectType = Image\nNDims = 3\nDimSize = 64 64 5\nElementType = MET_UCHAR\nBinaryData = True\nBinaryDataByteOrderMSB = False\nCompressedData = False\nElementDataFile = LOCAL\n";
                for (std::size_t i = 0; i < 64 * 64 * 5; ++i) {
                    volume.put(static_cast<char>(i % 251));
                }
            }
            options.recordings = folder.path();
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, file.path()};
            beats(*conductor, 3);
            Assertions::assertTrue(!described(scene, "experiment:scene") && !scene.act("experiment:scene", "3").has_value(), "closed, the view of the experiment changes nothing");
            scene.placeInset("experiment", true, 0.1, 0.5, 0.7, 0.4);
            Assertions::require(scene.drawToHost("", 1000, 700).has_value(), "the scene must be drawn with the view of its experiment");
            const auto view = [&] {
                const auto all = scene.insets();
                const auto found = std::ranges::find(all, std::string{"experiment"}, &window::Inset::id);
                Assertions::require(found != all.end(), "the experiment has its view");
                return *found;
            };
            const auto lineOf = [&](std::string_view label) {
                const window::Inset shown = view();
                const auto found = std::ranges::find(shown.rows, label, [](const window::Row& row) { return std::string_view{row.label}; });
                return found != shown.rows.end() ? found->value : std::string{"(not said)"};
            };
            Assertions::assertTrue(view().captions.size() == 3 && view().captions[0].text.starts_with("the source\nsimulated ultrasound") &&
                                       view().captions[1].text.contains("computed by the reference backend") && lineOf("--source") == "simulated" && lineOf("--scene") == "(not said)" &&
                                       lineOf("--backend") == "reference",
                                   "the view says the source, the model and what computes it, and the lines a saving would hold");
            Assertions::assertTrue(controlOf(scene, "experiment:scene").value == "0" && controlOf(scene, "experiment:scene").choices.size() == scenesOffered &&
                                       controlOf(scene, "experiment:cavities").value == "1" && controlOf(scene, "experiment:probe").label == "Sweep the probe" &&
                                       controlOf(scene, "experiment:backend").value == "reference",
                                   "the choices are those of a simulated source and of a learned model");

            // Another scene: the session starts again on it, and says which.
            Assertions::require(scene.act("experiment:scene", "3").has_value(), "scene 3 is taken");
            Assertions::assertTrue(conductor->state().steps == 0 && conductor->state().starts == 2 && conductor->with().stream.name.ends_with("scene 3") &&
                                       conductor->state().kind == ModelKind::Learned && lineOf("--scene") == "3" && controlOf(scene, "experiment:scene").value == "3",
                                   std::format("the session is that of scene 3, with the model it had: {}", conductor->with().stream.name));
            // A second cavity, and a probe that is swept.
            Assertions::require(scene.act("experiment:cavities", "2").has_value() && scene.act("experiment:probe", "").has_value(), "a second cavity and a swept probe are taken");
            Assertions::assertTrue(conductor->with().stream.name.ends_with("with a second cavity that does not pulsate") && lineOf("--second-cavity") == "yes" &&
                                       lineOf("--probe-sweep") == "5:4" && controlOf(scene, "experiment:cavities").value == "2" &&
                                       controlOf(scene, "experiment:probe").label == "Keep the probe still" && view().captions[0].text.contains("its probe is swept 5 mm to each side in 4 s"),
                                   "the session has them, and the view and the choices say so");
            beats(*conductor, 4);
            Assertions::assertEqual(2U, conductor->state().statistics.scoredFrames);

            // What the command line refuses is refused here, with its reason, and the session goes on as it was.
            std::optional<std::uint64_t> full;
            for (std::uint64_t number = 1; number < scenesOffered && !full; ++number) {
                if (withCavities(sceneOf(number), 2).others.empty()) {
                    full = number;
                }
            }
            if (full) {
                const auto refused = scene.act("experiment:scene", std::to_string(*full));
                Assertions::require(!refused.has_value() && refused.error().contains("has no room for a second cavity") && conductor->with().stream.name.contains("scene 3") &&
                                        conductor->state().steps == 4,
                                    "a scene with no room for the second cavity is refused, and the session goes on: {}", refused ? "" : refused.error());
            }
            const auto noAnswer = scene.act("experiment:scene", "4000");
            const auto noChoice = scene.act("experiment:colour", "blue");
            Assertions::require(!noAnswer.has_value() && noAnswer.error() == "'4000' is not an answer of the choice 'scene'" && !noChoice.has_value() &&
                                    noChoice.error() == "this experiment has no choice 'colour'",
                                "an answer that is not offered, and a choice that does not exist, are refused");

            // Another backend: the model is prepared anew on it.
            if (scene.act("experiment:backend", "avx2").has_value()) {
                Assertions::assertTrue(conductor->with().engine.contains("AVX2 backend") && lineOf("--backend") == "avx2" && conductor->state().kind == ModelKind::Learned,
                                       "the learned model is computed by the backend that was chosen");
            }
            Assertions::require(scene.act("experiment:backend", "reference").has_value() && conductor->with().engine.contains("reference backend"), "and by the reference again");

            // Saved from the window, the experiment is the one that was assembled, and runs again the same without a window.
            beats(*conductor, 5);
            Assertions::require(scene.act("experiment:save", "").has_value(), "the assembled experiment is saved");
            const auto saved = readExperiment(file.path());
            Assertions::require(saved.has_value() && saved->measured.has_value(), "it is read back");
            const auto says = [&](std::string_view option) {
                const auto found = std::ranges::find(saved->options, option, [](const auto& entry) { return std::string_view{entry.first}; });
                return found != saved->options.end() ? found->second : std::string{"(not said)"};
            };
            Assertions::assertTrue(says("--scene") == "3" && says("--second-cavity").empty() && says("--probe-sweep") == "5:4" && says("--backend") == "reference" &&
                                       says("--frames") == "5",
                                   "the file holds the scene, the second cavity, the sweep and the backend that were chosen in the window");
            const std::string name = file.path().string();
            const std::vector<std::string_view> alone{"--experiment", name};
            const auto read = optionsFromExperiment(alone);
            Assertions::require(read.has_value() && read->has_value(), "the saved experiment is a command line: {}", read ? "" : read.error().message);
            auto run = prepareRun((*read)->options, nullptr);
            Assertions::require(run.has_value() && drive(**run, (*read)->options.frames).has_value(), "it runs without a window");
            Assertions::assertTrue(measuredOf((*run)->metrics.statistics(), (*run)->chosen.engine) == *saved->measured,
                                   "and measures what the window measured, to the last digit, with the same plan");
            // Other weights of the same folder: the session is that of the file, named by its digest.
            Assertions::require(scene.act("experiment:weights", "patch-predictor-v7.safetensors").has_value(), "version 7 is taken");
            Assertions::assertTrue(conductor->with().engine.contains(*digestOfFile(sixth.parent_path() / "patch-predictor-v7.safetensors")) && conductor->state().kind == ModelKind::Learned &&
                                       controlOf(scene, "experiment:weights").value == "patch-predictor-v7.safetensors",
                                   "the session computes with the weights that were chosen");
            // The arm, where the build has its simulator: taken out into its window, then taken away with it.
            if (scene.act("experiment:arm", "").has_value()) {
                Assertions::require(conductor->state().arm.has_value() && controlOf(scene, "experiment:guide").value == "predicted" && !described(scene, "experiment:scene") &&
                                        scene.act("takeout:arm", "").has_value() && scene.detached().size() == 1,
                                    "the simulated arm holds the probe, and can be taken out");
                beats(*conductor, 3);
                // How the tissue drifts and how far the guide looks: the session starts again with them, and says so.
                Assertions::require(scene.act("experiment:drift", "4:2.5:uneven").has_value() && scene.act("experiment:ahead", "1:learning").has_value() && conductor->assembled().drift == *driftNamed("4:2.5:uneven") &&
                                        conductor->assembled().anticipate == 1 && controlOf(scene, "experiment:drift").value == "4:2.5:uneven" && controlOf(scene, "experiment:ahead").value == "1:learning" && conductor->state().arm,
                                    "the tissue drifts and the guide looks as they were chosen");
                Assertions::require(!scene.act("experiment:ahead", "9:learning").has_value(), "an answer that is not offered is refused");
                Assertions::require(scene.act("experiment:guide", "observed").has_value() && !described(scene, "experiment:ahead") && conductor->state().arm && !conductor->state().arm->looksAtPrediction, "and is guided by the frame acquired");
                Assertions::require(scene.act("experiment:arm", "").has_value() && !conductor->state().arm && scene.detached().empty(), "taken away, it leaves no window behind it");
            }
            // The other source that makes its frames, compared with shifted persistence before: nothing tells it how a probe moves.
            Assertions::require(scene.act("compare", "shift").has_value() && scene.act("experiment:source", "synthetic").has_value(), "the test pattern is taken");
            Assertions::assertTrue(conductor->with().stream.origin == Provenance::Synthetic && !conductor->comparedWith() && scene.origin() == "synthetic" && !described(scene, "experiment:scene"),
                                   "the session is that of the test pattern, says that its data is synthetic, and is no longer compared with a probe that moves");
            Assertions::require(scene.act("experiment:source", "simulated").has_value() && scene.origin() == "simulated", "and that it is simulated again");
            // A recording of the folder the window was given: its frames, their origin, and a file that is none.
            const auto replayed = scene.act("experiment:recording", "swept.wbrec");
            Assertions::require(replayed.has_value(), "the recording is taken: {}", replayed ? "" : replayed.error());
            Assertions::require(conductor->with().stream.provenance == Provenance::Replayed && scene.origin() == "simulated, replayed" && controlOf(scene, "experiment:source").value == "replay" &&
                                    controlOf(scene, "experiment:recording").value == "swept.wbrec" && !described(scene, "experiment:scene"),
                                "the session replays it, and says where its frames came from: {}", scene.origin());
            beats(*conductor, 3);
            Assertions::assertTrue(conductor->state().statistics.frames == 3 && conductor->state().statistics.scoredFrames == 1, "and runs on it");
            const auto broken = scene.act("experiment:recording", "broken.wbrec");
            Assertions::require(!broken.has_value() && conductor->state().statistics.frames == 3 && controlOf(scene, "experiment:recording").value == "swept.wbrec",
                                "a file that is no recording is refused, and the session goes on");
            // A volume of the same folder: real until it is said otherwise, and starting again once it is.
            const auto volume = scene.act("experiment:recording", "volume.mha");
            Assertions::require(volume.has_value() && scene.origin() == "real" && lineOf("--source") == "mha" && lineOf("--modality") == "(not said)", "the volume is taken: {} {}", volume ? "" : volume.error(), scene.origin());
            beats(*conductor, 3);
            Assertions::require(scene.act("experiment:origin", "simulated").has_value() && scene.act("experiment:modality", "ultrasound").has_value(), "what it does not say is said of it");
            Assertions::assertTrue(scene.origin() == "simulated" && lineOf("--modality") == "ultrasound" && lineOf("--origin") == "simulated" && conductor->state().steps == 0 &&
                                       conductor->with().stream.modality == Modality::Ultrasound,
                                   "and the session started again on it");
            Assertions::require(scene.act("experiment:source", "simulated").has_value() && scene.origin() == "simulated", "it comes back to the simulated source");
            // With persistence, no backend is to choose.
            Assertions::require(scene.act("model", "persistence").has_value() && !described(scene, "experiment:backend") && described(scene, "experiment:scene"),
                                "a model that learned nothing has no backend to choose");
        })
        .Execute();
}};

const speclab::Register hasItsArm{"The scene of a session with the simulated arm offers its view and its window", "app,integration", [] {
    return speclab::Test("APP-WINDOW-003")
        .Then("the arm is the first of the views that float and a device that can be taken out; its view, opened, says that nothing real is moved; the path then has its last station", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.robot = true;
            options.drift = {0.004, 4.0};
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false};
            beats(*conductor, 6);
            const auto views = scene.insets();
            Assertions::require(!views.empty() && views.front().id == "arm" && views.front().note == "simulated: nothing real is moved" && views.back().id == "path",
                                "the arm is a view of the session, said to be simulated");
            Assertions::assertTrue(controlOf(scene, "takeout:arm").label == "Take the arm out", "and a device that can be taken out");
            scene.placeInset("arm", true, 0.05, 0.3, 0.6, 0.6);
            scene.placeInset("path", true, 0.3, 0.05, 0.65, 0.5);
            Assertions::require(scene.drawToHost("", 1000, 700).has_value(), "the scene must be drawn with both");
            // It is looked at from where it is asked, in its words as in its drawing.
            const auto sayIt = [&](std::string_view start) {
                const auto shown = scene.insets().front().captions;
                return std::ranges::any_of(shown, [&](const window::Caption& caption) { return caption.text.starts_with(start); });
            };
            Assertions::assertTrue(controlOf(scene, "arm:eye").value == "line" && controlOf(scene, "arm:eye").choices.size() == 4 && sayIt("the line of the tip, enlarged"), "first by its line, enlarged");
            Assertions::require(scene.act("arm:eye", "left").has_value() && scene.drawToHost("", 1000, 700).has_value(), "then from behind");
            Assertions::assertTrue(controlOf(scene, "arm:eye").value == "left" && sayIt("under the probe, ") && !sayIt("the line of the tip, enlarged"), "and its words follow");
            Assertions::assertTrue(!scene.act("arm:eye", "below").has_value() && controlOf(scene, "arm:eye").value == "left", "a place that is not offered is refused");
            const auto open = scene.insets();
            Assertions::assertTrue(!open.front().captions.empty() && !open.front().rows.empty(), "opened, the view of the arm has its words and its lines");
            Assertions::require(scene.act("takeout:arm", "").has_value() && scene.detached().size() == 1, "the arm is taken out into a window of its own");
            Assertions::assertEqual(std::string{"Bring the arm back"}, controlOf(scene, "takeout:arm").label);
            for (int station = 0; station < 4; ++station) {
                Assertions::require(scene.act("path:next", "").has_value(), "the path is walked to its end");
            }
            // The arm is open: its station has nothing to open. Folded, it offers it.
            Assertions::assertTrue(!described(scene, "path:show"), "a view that is open is not offered");
            scene.placeInset("arm", false, 0.0, 0.0, 0.0, 0.0);
            Assertions::assertEqual(std::string{"Path: open Arm"}, controlOf(scene, "path:show").label);
            const std::string told = scene.insets().back().captions.back().text;
            Assertions::assertTrue(told.starts_with("5 of 5. Why a model that predicts well can guide badly") && told.contains("nothing real is moved") &&
                                       told.contains("over 6 frames"),
                                   told);
            const auto arm = scene.figures("arm");
            Assertions::assertTrue(!arm.empty() && std::ranges::all_of(arm, [](const window::Row& row) { return !row.from.empty(); }),
                                   "the lines of the window of the arm say where they come from");
        })
        .Execute();
}};

/// Answers as an arm at its origin does, and keeps what it was asked.
class ImitatedLink final : public ArmLink {
public:
    explicit ImitatedLink(std::shared_ptr<std::atomic<int>> asked) : asked_{std::move(asked)} {}
    [[nodiscard]] Result<void> ask(ArmQuestion question) override {
        ++*asked_;
        lines_ = question == ArmQuestion::Position ? std::deque<std::string>{"X:0.00 Y:300.00 Z:0.00 E:0.00", "DEXARM", "ok"} : question == ArmQuestion::Sensors ? std::deque<std::string>{"X:0.00 Y:300.00 Z:0.00", "ok"} : question == ArmQuestion::Module ? std::deque<std::string>{"The current module is PEN", "ok"} : std::deque<std::string>{std::string{wordsOf(question)} + " answered", "ok"};
        return {};
    }
    [[nodiscard]] Result<std::optional<std::string>> line(std::chrono::milliseconds) override {
        if (lines_.empty()) {
            return std::nullopt;
        }
        std::string next = lines_.front();
        lines_.pop_front();
        return next;
    }
    [[nodiscard]] bool midLine() const noexcept override { return false; }

private:
    std::shared_ptr<std::atomic<int>> asked_;
    std::deque<std::string> lines_;
};

const speclab::Register besideARealArm{"The scene shows a real arm beside a session, apart from a simulated one, and reads it when it is asked", "app,integration", [] {
    return speclab::Test("APP-WINDOW-025")
        .Then("without one there is no such view; with one its view is asked to be open, says that it is real and not moved, is read again by its control only, can be taken out, and the session measures the same", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            const auto plain = conducting(options);
            if (!plain) {
                return;
            }
            Places places{{}};
            {
                const SessionScene scene{*plain, places, nullptr, false};
                Assertions::assertTrue(!described(scene, "takeout:realarm") && !described(scene, "realarm:read") && !std::ranges::contains(insetIds(scene), std::string{"realarm"}) && !scene.act("realarm:read", "").has_value() && !scene.act("takeout:realarm", "").has_value(),
                                       "a session without one has nothing of it");
            }
            const auto conductor = conducting(options);
            Assertions::require(conductor != nullptr, "a second session is made as the first was");
            const auto asked = std::make_shared<std::atomic<int>>(0);
            RealArm arm{"/dev/imitated", ArmPlace{0.0, 304.0, 0.0}, [asked]() -> Result<ArmReader> { return ArmReader{std::make_shared<ImitatedLink>(asked), std::chrono::milliseconds{0}}; }};
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, {}, nullptr, 0, &arm};
            const auto view = [&] {
                const auto insets = scene.insets();
                const auto found = std::ranges::find(insets, std::string{"realarm"}, &window::Inset::id);
                Assertions::require(found != insets.end(), "the real arm is a view");
                return *found;
            };
            const auto readings = [&](std::uint64_t count) {
                for (int i = 0; i < 5000 && (arm.shown().reading || arm.shown().readings < count); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds{1});
                }
                return arm.shown().readings;
            };
            Assertions::assertTrue(view().title == "Real arm" && view().note == "real: read, not moved, not armed" && view().asked && view().captions.empty(), "it is named apart from the simulated one, and its view is asked to open");
            Assertions::assertTrue(!described(scene, "realarm:read") && *asked == 0, "until its view is open, it is asked nothing");
            scene.placeInset("realarm", false, 0.0, 0.0, 0.0, 0.0);
            Assertions::assertTrue(*asked == 0 && !arm.shown().reading, "nor when it is said to be folded");
            scene.placeInset("realarm", true, 0.4, 0.4, 0.6, 0.6);
            Assertions::require(readings(1) == 1 && *asked == 5 && controlOf(scene, "realarm:read").label == "Read the real arm again", "its view, once open, reads it");
            scene.placeInset("realarm", true, 0.3, 0.4, 0.6, 0.6);
            Assertions::assertTrue(readings(1) == 1 && *asked == 5, "once: moving it asks nothing");
            Assertions::require(scene.act("realarm:read", "").has_value() && readings(2) == 2 && *asked == 10, "its control reads it again");
            beats(*conductor, 6);
            beats(*plain, 6);
            const auto pixels = scene.drawToHost("", 1100, 800);
            Assertions::require(pixels.has_value(), "the scene is drawn with it");
            const auto says = [](const std::vector<window::Row>& rows, std::string_view label, std::string_view part) { return std::ranges::any_of(rows, [&](const window::Row& row) { return row.label == label && row.value.contains(part); }); };
            Assertions::assertTrue(says(view().rows, "Arm", "a real one") && says(view().rows, "Place", "X0.00 Y300.00 Z0.00") && says(view().rows, "Not sent", "G1 X0.00 Y304.00") && view().captions.front().text.contains("not moved, not armed"), "it says where it is, and what is not sent");
            Assertions::assertTrue(*asked == 10 && arm.shown().readings == 2, "neither the session nor a drawing asks it anything");
            Assertions::assertTrue(conductor->state().statistics.meanSquaredError == plain->state().statistics.meanSquaredError && conductor->state().steps == 6, "the session measures what it does without it");

            Assertions::require(scene.act("takeout:realarm", "").has_value() && scene.detached().size() == 1 && scene.detached()[0].view == "realarm" && scene.detached()[0].title == "WorldBolt - the real arm, taken out" && scene.detached()[0].heading.contains("not moved"), "it can be taken out");
            Assertions::assertTrue(view().captions.front().text.contains("the session does not reach it"), "and no link of the session goes to it");
            // The place, in white, is drawn on the card in its own window: the middle of the box, from above.
            const auto own = scene.drawToHost("realarm", 640, 400);
            Assertions::require(own.has_value() && !scene.captions("realarm", 640, 400).empty() && says(scene.figures("realarm"), "Module", "what it was set to") && says(scene.facts("realarm"), "Real arm", "/dev/imitated"), "its window shows it");
            const DeviceDrawing drawn = drawRealArm({0.0F, 0.0F, 640.0F, 400.0F}, arm.shown());
            const auto tip = std::ranges::find(drawn.shapes, DeviceColours::tip, &VulkanBackend::Shape::colour);
            Assertions::require(tip != drawn.shapes.end(), "the place is drawn");
            const auto at = 4 * (static_cast<std::size_t>(0.5F * (tip->y0 + tip->y1)) * 640 + static_cast<std::size_t>(0.5F * (tip->x0 + tip->x1)));
            Assertions::assertTrue((*own)[at] > 240 && (*own)[at + 1] > 240 && (*own)[at + 2] > 240, "white, where it says it is");
            scene.closed("realarm");
            Assertions::assertTrue(scene.detached().empty() && *asked == 10, "closing its window brings it back, and asks it nothing");
        })
        .Execute();
}};

/// Arms at once, and takes what it is told.
class ImitatedProgram final : public ArmProgram {
public:
    struct Heard {
        std::mutex mutex;
        std::vector<std::string> lines;
        std::deque<std::string> says;
        std::atomic<bool> ends{false}; ///< Without a word.
        [[nodiscard]] std::ptrdiff_t count(std::string_view line) {
            const std::lock_guard lock{mutex};
            return std::ranges::count(lines, line);
        }
    };
    explicit ImitatedProgram(std::shared_ptr<Heard> heard) : heard_{std::move(heard)} {}
    [[nodiscard]] bool tell(std::string_view line) override {
        const std::lock_guard lock{heard_->mutex};
        heard_->lines.emplace_back(line);
        const std::string when = "2026-12-27T10:00:00.123Z ";
        if (line == "arm pen") {
            heard_->says.insert(heard_->says.end(), {when + "sending M114", when + "received X:0.00 Y:300.00 Z:10.00 E:0.00", when + "sending M895", when + "received X:0.00 Y:300.00 Z:10.00", when + "armed X0.00 Y300.00 Z10.00"});
        } else if (line == "stop") {
            heard_->says.push_back(when + "stopped: it was asked to; M410 was sent and answered");
            ended_ = true;
        }
        return true;
    }
    void leave() override { ended_ = true; }
    [[nodiscard]] Said said(std::chrono::milliseconds) override {
        {
            const std::lock_guard lock{heard_->mutex};
            if (!heard_->says.empty()) {
                Said next{.line = heard_->says.front()};
                heard_->says.pop_front();
                return next;
            }
            if (ended_ || heard_->ends) { // once all it said was taken
                return {.ended = true};
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
        return {};
    }

private:
    std::shared_ptr<Heard> heard_;
    std::atomic<bool> ended_{false};
};

const speclab::Register armsARealArm{"In the scene a real arm is armed by a person alone, watched while it is, and stopped before anything else", "app,integration", [] {
    return speclab::Test("APP-WINDOW-026")
        .Then("it is armed once what is on it was chosen, offers one move at a time and nothing else of the session meanwhile, is said in every window with its stop, and stops when it is asked or when the session is paused", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const TempFile record{"arm-run"};
            const auto heard = std::make_shared<ImitatedProgram::Heard>();
            ArmedArm armed{record.path(), [heard]() -> Result<std::unique_ptr<ArmProgram>> { return std::make_unique<ImitatedProgram>(heard); }};
            const auto asked = std::make_shared<std::atomic<int>>(0);
            const auto opens = [asked]() -> Result<ArmReader> { return ArmReader{std::make_shared<ImitatedLink>(asked), std::chrono::milliseconds{0}}; };
            {
                RealArm only{"/dev/imitated", std::nullopt, opens};
                const SessionScene scene{*conductor, places, nullptr, false, nullptr, {}, nullptr, 0, &only};
                scene.placeInset("realarm", true, 0.4, 0.4, 0.6, 0.6);
                Assertions::assertTrue(!described(scene, "realarm:arm") && !scene.act("realarm:arm", "").has_value() && !scene.act("realarm:go:up", "").has_value() && !scene.guarded(true), "without a program that moves it, it cannot be armed");
            }
            const int before = *asked; // of the arm that no program moves
            RealArm arm{"/dev/imitated", std::nullopt, opens, &armed};
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, {}, nullptr, 0, &arm};
            const auto waits = [](const auto& until) {
                for (int i = 0; i < 5000 && !until(); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds{1});
                }
                return until();
            };
            const auto on = [&](const std::string& id) {
                const auto bench = scene.bench();
                Assertions::require(bench.has_value(), "the window is the screen of the arm");
                const auto found = std::ranges::find(bench->controls, id, &window::BenchControl::id);
                return found == bench->controls.end() ? window::BenchControl{} : *found;
            };
            const auto moves = [&] {
                const auto bench = scene.bench();
                return bench ? static_cast<int>(std::ranges::count_if(bench->controls, [](const window::BenchControl& control) { return control.enabled && control.id.starts_with("realarm:go:"); })) : -1;
            };
            Assertions::assertTrue(scene.bench() && scene.controls().empty() && *asked == before, "the window opens on the screen of the arm, with nothing of the session, and nothing is asked before it is seen");
            Assertions::assertTrue(!scene.act("realarm:arm", "").has_value(), "it is not armed before it is read");
            scene.placeInset("bench", true, 0.0, 0.3, 0.6, 0.6);
            Assertions::require(waits([&] { return arm.shown().last && !arm.shown().reading; }), "it is read");
            Assertions::require(scene.act("realarm:session", "").has_value() && !scene.bench() && described(scene, "realarm:bench") && !described(scene, "realarm:arm") && !scene.act("realarm:tool", "holder").has_value() && !scene.act("realarm:arm", "").has_value(), "from the session it cannot be armed");
            Assertions::require(scene.act("realarm:bench", "").has_value() && scene.bench(), "its screen is shown again");
            const auto starts = conductor->state().starts;
            Assertions::require(!scene.act("run", "").has_value() && !scene.act("restart", "").has_value() && !scene.act("takeout:source", "").has_value() && !conductor->state().paused && conductor->state().starts == starts && scene.detached().empty(), "what was asked of the session just before is not done there");
            const auto arms = [&] {
                if (!arm.shown().last) {
                    Assertions::require(scene.bench()->step == 0 && !on("realarm:arm").enabled && !scene.act("realarm:arm", "").has_value(), "each run starts from a reading");
                    Assertions::require(scene.act("realarm:read", "").has_value() && waits([&] { return arm.shown().last && !arm.shown().reading; }), "it is read");
                }
                if (armed.shown().declared.tool == ArmTool::Unsaid) {
                    Assertions::require(on("realarm:tool").value.empty() && on("realarm:tool").choices.size() == 3 && !on("realarm:arm").enabled && !scene.act("realarm:arm", "").has_value(), "before what is on it is chosen, it is not armed");
                    Assertions::require(scene.bench()->step == 1 && scene.bench()->told.contains("choose what is on it") && !scene.act("realarm:tool", "laser").has_value(), "and what to do is said");
                    Assertions::require(scene.act("realarm:tool", "holder").has_value() && on("realarm:tool").value == "holder" && on("realarm:card").id.empty(), "it is chosen; no camera looks at a card");
                }
                Assertions::require(scene.bench()->step == 2 && on("realarm:arm").enabled && scene.act("realarm:arm", "").has_value() && waits([&] { return armed.shown().is == ArmedIs::Armed; }), "then it is armed");
                Assertions::require(moves() == 0 && waits([&] { return !armed.shown().fresh; }), "and offers no move at once, where a pointer may press twice");
            };
            arms();
            const auto readings = asked->load();
            Assertions::assertTrue(moves() == 6 && scene.bench()->controls.size() == 6 && scene.controls().empty() && scene.bench()->tone == "live" && scene.bench()->step == 3, "only its moves are offered");
            Assertions::assertTrue(!scene.act("run", "").has_value() && !scene.act("realarm:read", "").has_value() && !scene.act("takeout:realarm", "").has_value() && !scene.act("realarm:session", "").has_value() && scene.bench() && *asked == readings && !conductor->state().paused, "nothing else is done meanwhile, and it is not read");
            const auto guarded = scene.guarded(false);
            Assertions::require(guarded && guarded->id == "realarm:stop" && guarded->words.contains("ARMED") && guarded->words.contains("power switch") && guarded->unheard.contains("CUT THE POWER"), "every window says it, with its stop");
            Assertions::assertTrue(heard->count("alive") == 0, "a window that only shows it is no sign that it is watched");
            scene.turned();
            Assertions::assertTrue(scene.guarded(true).has_value() && heard->count("alive") == 1, "the first window is");
            Assertions::assertTrue(scene.bench()->state == "Armed, still" && scene.drawToHost("", 1100, 800).has_value() && !scene.bench()->captions.empty() && scene.bench()->figures.size() == 3 && scene.bench()->way.empty(), "its screen says that it is armed");
            Assertions::require(on("realarm:go:up").label.contains("Z14.00") && scene.act("realarm:go:up", "").has_value() && heard->count("go 0.00 300.00 14.00") == 1, "a move is asked where its button says");
            Assertions::assertTrue(!scene.act("realarm:go:up", "").has_value() && moves() == 0 && scene.bench()->state == "Armed, moving" && scene.bench()->way == "Up" && std::ranges::any_of(scene.bench()->captions, [](const window::Caption& caption) { return caption.text.contains("sent to Z 14.00"); }), "and no other until it is over");
            scene.placeInset("bench", false, 0.0, 0.0, 0.0, 0.0);
            Assertions::require(scene.act("realarm:stop", "").has_value() && waits([&] { return !armed.shown().live(); }) && heard->count("stop") == 1, "it is stopped, wherever its drawing is");
            Assertions::assertTrue(!scene.guarded(true) && scene.bench()->tone == "quiet" && scene.bench()->place.empty() && scene.bench()->figures.empty() && scene.bench()->step == 0, "where it was before it was armed is no longer shown");
            const auto refused = scene.act("realarm:arm", "");
            Assertions::require(!refused.has_value() && refused.error().contains("read first") && !armed.shown().live() && armed.shown().declared.whole(), "what is on it is still known, and it is not armed again without a reading");

            arms();
            conductor->pause(true);
            static_cast<void>(scene.guarded(true));
            Assertions::require(waits([&] { return !armed.shown().live(); }) && heard->count("stop") == 2, "a session that is paused stops it");
            Assertions::require(scene.act("realarm:read", "").has_value() && waits([&] { return arm.shown().last && !arm.shown().reading; }), "it is read");
            Assertions::assertTrue(!on("realarm:arm").enabled && scene.bench()->told.contains("paused") && !scene.act("realarm:arm", "").has_value(), "and it is not armed while it is paused");

            conductor->pause(false);
            Assertions::require(scene.act("realarm:arm", "").has_value() && waits([&] { return armed.shown().is == ArmedIs::Armed; }), "it runs again, and the arm is armed");
            heard->ends = true;
            Assertions::require(waits([&] { return !armed.shown().live(); }), "its program ends without a word");
            const auto warned = scene.guarded(false);
            Assertions::require(warned && warned->id == "realarm:cut" && !warned->key && warned->words.contains("CUT THE POWER") && scene.bench()->tone == "alert" && !on("realarm:read").enabled && !on("realarm:session").enabled && !scene.act("realarm:session", "").has_value(), "every window says to cut its power, and no key takes that away");
            Assertions::assertTrue(scene.act("realarm:cut", "").has_value() && !scene.guarded(false) && on("realarm:read").enabled, "until the person says that they did");
        })
        .Then("after a stop, the page of the first window has the arm asked where it is, and no other window does", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const TempFile record{"arm-run"};
            const auto heard = std::make_shared<ImitatedProgram::Heard>();
            ArmedArm armed{record.path(), [heard]() -> Result<std::unique_ptr<ArmProgram>> { return std::make_unique<ImitatedProgram>(heard); }};
            const auto asked = std::make_shared<std::atomic<int>>(0);
            RealArm arm{"/dev/imitated", std::nullopt, [asked]() -> Result<ArmReader> { return ArmReader{std::make_shared<ImitatedLink>(asked), std::chrono::milliseconds{0}}; }, &armed, std::chrono::milliseconds{50}};
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, {}, nullptr, 0, &arm};
            const auto waits = [](const auto& until) {
                for (int i = 0; i < 5000 && !until(); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds{1});
                }
                return until();
            };
            Assertions::require(armed.declare(ArmDeclared::with(ArmTool::PenHolder)).has_value() && arm.arm().has_value() && waits([&] { return armed.shown().is == ArmedIs::Armed; }), "it is armed");
            Assertions::require(scene.act("realarm:stop", "").has_value() && waits([&] { return !armed.shown().live(); }), "then stopped");
            std::this_thread::sleep_for(std::chrono::milliseconds{100});
            static_cast<void>(scene.guarded(false));
            static_cast<void>(scene.bench());
            Assertions::require(!arm.shown().reading && *asked == 0, "a window that only shows it asks nothing, nor does what is drawn");
            static_cast<void>(scene.guarded(true));
            Assertions::require(waits([&] { return arm.shown().last && !arm.shown().reading; }) && *asked != 0, "the first one has it asked");
            const auto warned = scene.guarded(false); // the arm that is read is imitated 10 mm from the one that was moved
            Assertions::require(warned && warned->id == "realarm:cut" && warned->words.contains("WENT ON") && warned->words.contains("10.00 mm") && scene.bench()->tone == "alert", "found elsewhere, every window says to cut its power");
        })
        .Execute();
}};

const speclab::Register showsWhatTheCameraSees{"The screen of a real arm shows what its camera sees, and what it measured of each move", "app,integration", [] {
    return speclab::Test("APP-WINDOW-027")
        .Then("the image is drawn where its place is, whole and in its proportions, with the marks of the cards ringed; a move is measured without being asked, no other is taken meanwhile, and what was asked, what the arm says and what the camera saw are side by side", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const TempFile record{"arm-camera"};
            const auto heard = std::make_shared<ImitatedProgram::Heard>();
            ArmedArm armed{record.path(), [heard]() -> Result<std::unique_ptr<ArmProgram>> { return std::make_unique<ImitatedProgram>(heard); }};
            const auto asked = std::make_shared<std::atomic<int>>(0);
            RealArm arm{"/dev/imitated", std::nullopt, [asked]() -> Result<ArmReader> { return ArmReader{std::make_shared<ImitatedLink>(asked), std::chrono::milliseconds{0}}; }, &armed};
            const auto stand = std::make_shared<CardsStand>();
            const CardWatch watch{"/dev/imitated-camera", 20.0, [stand]() -> Result<std::shared_ptr<CameraDevice>> { return std::make_shared<LiveCamera>(stand); }, armed, 1.0};
            arm.watchedBy(watch);
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, {}, nullptr, 0, &arm};
            const auto waits = [](const auto& until) {
                for (int i = 0; i < 8000 && !until(); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds{1});
                }
                return until();
            };
            const auto says = [&](std::string_view words) { return std::ranges::any_of(scene.bench()->captions, [&](const window::Caption& caption) { return caption.text.contains(words); }); };
            scene.placeInset("bench", true, 0.0, 0.25, 0.6, 0.6);
            Assertions::require(waits([&] { return watch.shown().both() && arm.shown().last && !arm.shown().reading; }), "both cards are seen, and the arm is read");
            constexpr std::uint32_t width = 1000;
            constexpr std::uint32_t height = 800;
            const auto pixels = scene.drawToHost("", width, height);
            Assertions::require(pixels.has_value() && says("Both cards are seen"), "it is drawn, and says so");
            // The stage is 600 by 480 at 0,200: the image, 480 by 320, is 552 wide in it from 24,200.
            constexpr double scale = 552.0 / 480.0;
            const auto grey = [&](double column, double row) {
                const auto x = static_cast<std::size_t>(24.0 + scale * column);
                const auto y = static_cast<std::size_t>(200.0 + scale * row);
                return static_cast<int>((*pixels)[4 * (y * width + x)]);
            };
            // At 4 pixels a millimetre: the middle of the carried card is 22 mm left of that of the image, its paper 16 mm around, its corner discs 10 mm away.
            Assertions::require(grey(151.5, 159.5) < 60 && grey(111.5, 119.5) < 60 && grey(131.5, 159.5) > 180 && grey(240.0, 20.0) > 95 && grey(240.0, 20.0) < 145, "ink, paper and what is behind are where the camera saw them: {} {} {} {}", grey(151.5, 159.5), grey(111.5, 119.5),
                                grey(131.5, 159.5), grey(240.0, 20.0));
            const auto on = [&](std::string_view id) {
                const auto now = scene.bench();
                const auto found = std::ranges::find(now->controls, id, &window::BenchControl::id);
                return found == now->controls.end() ? window::BenchControl{} : *found;
            };
            Assertions::require(on("realarm:card").id.empty() && !scene.act("realarm:card", "260").has_value(), "where the card is is asked once what is on the arm is chosen");
            Assertions::require(scene.act("realarm:tool", "holder").has_value() && on("realarm:card").number, "on a holder it is supposed to be where the arm says");
            const double reach = std::stod(on("realarm:card").value);
            Assertions::require(scene.act("realarm:tool", "nothing").has_value() && std::abs(std::stod(on("realarm:card").value) - (reach - 40.0)) < 0.01 && on("realarm:card").label.contains("supposed"), "with nothing mounted, 40 mm nearer, and it says that it is supposed");
            Assertions::require(scene.act("realarm:card", "26").has_value() && !on("realarm:arm").enabled && scene.bench()->told.contains("between 50 and 500") && !scene.act("realarm:arm", "").has_value(), "what is no such distance does not let it be armed");
            Assertions::require(scene.act("realarm:card", std::format("{:.1f}", reach - 60.5)).has_value() && std::abs(std::stod(on("realarm:card").value) - (reach - 60.5)) < 0.01 && on("realarm:card").label.contains("as you said") && scene.act("realarm:arm", "").has_value(), "another is typed, and kept to its tenth");
            Assertions::require(waits([&] { return armed.shown().is == ArmedIs::Armed && !armed.shown().fresh; }), "it is armed");
            Assertions::assertTrue(scene.bench()->table.empty() && scene.bench()->figures.front().first == "X", "no move was made: where it is, is shown");
            std::this_thread::sleep_for(CardWatch::looking);
            Assertions::require(scene.act("realarm:go:up", "").has_value(), "a move is asked");
            stand->up = 4.0;
            {
                const std::lock_guard lock{heard->mutex};
                const std::string when = "2026-12-28T10:00:00.123Z ";
                heard->says.insert(heard->says.end(), {when + "sending M895", when + "received X:0.00 Y:300.00 Z:13.90", when + "arrived X0.00 Y300.00 Z13.90, near its end after 800 ms"});
            }
            Assertions::require(waits([&] { return armed.shown().is == ArmedIs::Armed; }), "it arrives");
            const auto offered = [&] { return std::ranges::count_if(scene.bench()->controls, &window::BenchControl::enabled); };
            const auto refused = scene.act("realarm:go:down", "");
            Assertions::require(offered() == 0 && !refused && refused.error().contains("still measures") && scene.bench()->told.contains("The camera measures"), "no other is taken while it is measured");
            Assertions::require(waits([&] { return !watch.shown().measuring; }) && offered() > 0, "then one is");
            const auto bench = scene.bench();
            Assertions::require(bench->figures.size() == 3 && bench->figures[0] == std::pair{std::string{"Asked"}, std::string{"4.00"}} && bench->figures[1] == std::pair{std::string{"Arm"}, std::string{"3.90"}} && bench->figures[2].first == "Camera" &&
                                    std::abs(std::stod(bench->figures[2].second) - 4.0) < 0.03 && bench->place.contains("where the card is said to be, the arm gives 3.90 mm") && bench->place.contains("Directions are not compared"),
                                "the three are side by side: {} / {}", bench->figures[2].second, bench->place);
            Assertions::assertTrue(bench->table.size() == 1 && bench->table[0].size() == bench->heads.size() && bench->table[0][0] == "Up" && bench->table[0][2] == "3.90", "and it is a line of the table");
            Assertions::require(scene.act("realarm:stop", "").has_value() && waits([&] { return !armed.shown().live(); }) && scene.bench()->table.size() == 1, "which stays after the run");
        })
        .Execute();
}};

const speclab::Register choosesTheArm{"A real arm and its camera are chosen in the window, which opens neither before a person presses Connect", "app,integration", [] {
    return speclab::Test("APP-WINDOW-028")
        .Then("they are chosen among what is plugged in, connected and read once asked, kept for the next time, and let go of to choose again", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            const TempFile kept{"places"};
            Places places{kept.path()};
            const TempFile record{"arm-chosen"};
            const auto heard = std::make_shared<ImitatedProgram::Heard>();
            ArmedArm armed{record.path(), [heard]() -> Result<std::unique_ptr<ArmProgram>> { return std::make_unique<ImitatedProgram>(heard); }};
            const auto asked = std::make_shared<std::atomic<int>>(0);
            RealArm arm{"", std::nullopt, [asked]() -> Result<ArmReader> { return ArmReader{std::make_shared<ImitatedLink>(asked), std::chrono::milliseconds{0}}; }, &armed, std::chrono::milliseconds{1}};
            const PluggedDevice first{"/dev/ttyACM0", "An arm"};
            const PluggedDevice second{"/dev/ttyUSB0", "A converter"};
            const PluggedDevice camera{"/dev/video0", "A camera"};
            PluggedDevices plugged;
            std::vector<ArmChoice> connected;
            const auto stand = std::make_shared<CardsStand>();
            arm.chooses([&] { return plugged; },
                        [&](const ArmChoice& choice) -> std::shared_ptr<const CardWatch> {
                            connected.push_back(choice);
                            return choice.camera.path.empty() ? nullptr : std::make_shared<const CardWatch>(choice.camera.path, *cardSideOf(choice.side), [stand]() -> Result<std::shared_ptr<CameraDevice>> { return std::make_shared<LiveCamera>(stand); }, armed);
                        },
                        std::nullopt);
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, {}, nullptr, 0, &arm};
            const auto on = [&](std::string_view id) {
                const auto bench = scene.bench();
                const auto found = std::ranges::find(bench->controls, id, &window::BenchControl::id);
                return found == bench->controls.end() ? window::BenchControl{} : *found;
            };
            const auto waits = [](const auto& until) {
                for (int i = 0; i < 8000 && !until(); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds{1});
                }
                return until();
            };
            scene.placeInset("bench", true, 0.0, 0.25, 0.6, 0.6);
            Assertions::require(scene.bench()->steps.front() == "Connect" && scene.bench()->told.contains("No arm is plugged in") && !on("realarm:connect").enabled && !scene.act("realarm:connect", ""), "with no arm, that is said");
            plugged = {.arms = {first, second}, .cameras = {camera}};
            Assertions::require(on("realarm:choose:arm").choices.size() == 3 && on("realarm:choose:arm").value.empty() && !on("realarm:connect").enabled && scene.bench()->told.contains("Choose the arm"), "none is chosen among two");
            Assertions::assertTrue(!scene.act("realarm:choose:arm", "/dev/sda").has_value() && !scene.act("realarm:choose:arm", "").has_value() && !scene.act("realarm:choose:other", "x").has_value(), "nor one that is not listed");
            Assertions::require(scene.act("realarm:choose:arm", first.path).has_value() && on("realarm:choose:camera").value == camera.path && on("realarm:choose:side").number && !on("realarm:connect").enabled && scene.bench()->told.contains("measured on the paper"), "the only camera is shown as chosen, and the side of the cards is never supposed");
            Assertions::require(scene.act("realarm:choose:side", "2").has_value() && !on("realarm:connect").enabled && scene.act("realarm:choose:side", "20").has_value() && on("realarm:connect").enabled, "it is typed");
            Assertions::require(!scene.act("realarm:tool", "holder").has_value() && !scene.act("realarm:card", "260").has_value(), "what is on an arm is said of one that is connected");
            Assertions::assertTrue(!scene.act("realarm:arm", "").has_value() && !scene.act("realarm:read", "").has_value() && connected.empty() && *asked == 0 && heard->lines.empty() && places.of(SessionScene::chosenDevices).empty(), "until Connect nothing is opened, read, armed or kept");
            plugged.arms = {second};
            Assertions::assertTrue(!scene.act("realarm:connect", "").has_value() && connected.empty(), "what was unplugged since is not opened");
            Assertions::assertTrue(on("realarm:choose:arm").value.empty() && !on("realarm:connect").enabled, "nor is the only one that is left put in its place");
            plugged.arms = {first, second};
            Assertions::require(on("realarm:choose:arm").value == first.path, "it is shown as chosen once it is back");
            plugged.cameras = {};
            Assertions::require(on("realarm:choose:camera").value == "gone" && !on("realarm:connect").enabled && scene.bench()->told.contains("camera that was chosen is not plugged in") && !scene.act("realarm:connect", "").has_value() && !scene.act("realarm:choose:camera", "gone").has_value(), "a camera that is gone is not a choice of having none");
            Assertions::require(scene.act("realarm:choose:camera", "").has_value() && on("realarm:choose:camera").value.empty() && on("realarm:connect").enabled, "which is said");
            plugged.cameras = {camera};
            Assertions::require(on("realarm:choose:camera").value.empty() && scene.act("realarm:choose:camera", camera.path).has_value(), "and kept to, until another is chosen");
            Assertions::require(scene.act("realarm:choose:arm", first.path).has_value() && scene.act("realarm:connect", "").has_value() && connected.size() == 1 && connected[0].arm == first && connected[0].camera == camera && connected[0].side == "20", "it is connected as chosen");
            Assertions::require(waits([&] { return arm.shown().last && !arm.shown().reading && arm.shown().camera && arm.shown().camera->both(); }) && *asked > 0 && scene.bench()->step == 1 && scene.bench()->title.contains(first.path), "then the arm is read, and the camera watches");
            Assertions::assertTrue(!scene.act("realarm:connect", "").has_value() && !scene.act("realarm:choose:arm", second.path).has_value() && on("realarm:choose:arm").id.empty(), "nothing is chosen under a connected arm");
            const auto last = choiceOf(Places{kept.path()}.of(SessionScene::chosenDevices));
            Assertions::require(last && last->arm == first && last->camera == camera && last->side == "20", "the choice is kept");
            Assertions::require(scene.act("realarm:tool", "holder").has_value() && scene.act("realarm:arm", "").has_value(), "it is armed");
            Assertions::require(waits([&] { return armed.shown().is == ArmedIs::Armed; }) && !scene.act("realarm:choose:again", "").has_value() && on("realarm:choose:again").id.empty(), "an armed arm is not let go of");
            Assertions::require(scene.act("realarm:stop", "").has_value() && waits([&] { static_cast<void>(scene.guarded(true)); return !armed.shown().live() && !arm.shown().looksIn && !arm.shown().reading; }), "it is stopped, and looked at");
            // The two that are imitated do not say the same place: the arm was found elsewhere than it was stopped.
            Assertions::require(armed.shown().cutPower && !scene.act("realarm:choose:again", "").has_value() && scene.act("realarm:cut", "").has_value(), "an arm whose power has to be cut is not let go of before a person did");
            const auto again = scene.act("realarm:choose:again", "");
            Assertions::require(again.has_value(), "it is let go of: {}", again ? "" : again.error());
            Assertions::assertTrue(!armed.shown().ran() && armed.made().empty() && armed.shown().stopped.empty() && !scene.bench()->told.contains("last run"), "nothing of its runs is said of the next one");
            Assertions::require(!arm.shown().camera && scene.bench()->step == 0 && on("realarm:choose:arm").value == first.path && on("realarm:choose:side").value == "20", "both are let go of, and shown as they were chosen");
            Assertions::require(scene.act("realarm:choose:camera", "").has_value() && on("realarm:choose:side").id.empty() && scene.act("realarm:connect", "").has_value() && connected.back().camera.path.empty() && !arm.shown().camera, "without a camera, the arm alone");
            Assertions::require(waits([&] { return !arm.shown().reading; }), "it is read");
        })
        .Execute();
}};

const speclab::Register statesTheLimits{"Every window states what limits the use of the weights that predict", "app,integration", [] {
    return speclab::Test("APP-WINDOW-009")
        .Then("the limits are stated beside the origin of the data while the session computes with weights that have some, whatever weights or model are chosen, and nothing is stated otherwise", [] {
            const TempFile folder{"weights"};
            std::filesystem::create_directory(folder.path());
            test::writeWeights(folder.path() / "limited.safetensors", {{"licence", "CC BY-NC-SA 4.0"}, {"licence_limits", "non-commercial, share-alike"}});
            test::writeWeights(folder.path() / "own.safetensors", {});
            test::writeWeights(folder.path() / "untold.safetensors", {{"licence_limits", "non-commercial"}});
            test::writeWeights(folder.path() / "read-it.safetensors", {{"licence", "A licence"}});
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.model = ModelKind::Learned;
            options.weights = folder.path() / "own.safetensors";
            options.backend = BackendKind::Reference;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false, nullptr};
            const auto factOf = [&](std::string_view label) {
                const auto rows = scene.figures("");
                const auto found = std::ranges::find(rows, label, [](const window::Row& row) { return std::string_view{row.label}; });
                return found == rows.end() ? window::Row{} : *found;
            };
            Assertions::assertTrue(scene.terms().empty() && factOf("licence").value == "not stated by the weights file" && factOf("licence").from.contains("ADR-022"),
                                   "weights that state nothing: the facts of the session say so, and nothing warns of a limit nobody stated");

            scene.placeInset("experiment", true, 0.1, 0.1, 0.8, 0.8);
            Assertions::require(scene.act("experiment:weights", "limited.safetensors").has_value(), "other weights are chosen");
            const std::string stated = "Weights under CC BY-NC-SA 4.0: not for commercial use; what is made of them is shared under the same licence.";
            Assertions::assertEqual(stated, scene.terms());
            Assertions::assertTrue(factOf("limits").value == "not for commercial use; what is made of them is shared under the same licence", "the facts say them too");
            beats(*conductor, 3);
            Assertions::require(scene.act("restart", "").has_value() && scene.terms() == stated, "started again from the weights that were kept, the session states them still");

            // Weights whose terms cannot be told are refused, and what is stated stays that of the weights that predict.
            Assertions::assertTrue(!scene.act("experiment:weights", "untold.safetensors").has_value() && scene.terms() == stated, "a refusal changes nothing");
            Assertions::require(scene.act("experiment:weights", "read-it.safetensors").has_value() && scene.terms() == "Weights under A licence: the file does not say what its licence limits: read it.",
                                "a licence without its limits is one to read: {}", scene.terms());
            Assertions::require(scene.act("model", "persistence").has_value() && scene.terms().empty(), "a predictor that has no weights has no limit to state");
            Assertions::require(scene.act("model", "learned").has_value() && !scene.terms().empty(), "they are stated again with the learned model");
            Assertions::require(scene.act("experiment:weights", "own.safetensors").has_value() && scene.terms().empty(), "and no longer once other weights predict");
        })
        .Execute();
}};

const speclab::Register opensAnExperiment{"An experiment file is opened in the window, runs for its frames and is compared with what it was saved with", "app,integration", [] {
    return speclab::Test("APP-WINDOW-007")
        .Then("given a folder, the scene offers its experiments while the view of the experiment is open; one that is opened makes the session of its options, stops at the frames it was saved with and gives the same figures; changed, it is no longer compared, and the session has the frames it was asked for again; a file that is no experiment, one whose weights are not those it was saved with, and one that is not offered are refused, and the session goes on", [] {
            const TempFile folder{"experiments"};
            std::filesystem::create_directory(folder.path());
            // An experiment of a learned model, run without a window and saved with what it measured.
            Options saved;
            saved.source = SourceKind::Simulated;
            saved.geometry = {64, 64};
            saved.scene = 3;
            saved.frames = 7;
            saved.model = ModelKind::Learned;
            saved.weights = sixth;
            saved.backend = BackendKind::Reference;
            {
                auto run = prepareRun(saved, nullptr);
                Assertions::require(run.has_value() && drive(**run, saved.frames).has_value(), "the experiment must run");
                const auto experiment = experimentOf(saved, measuredOf((*run)->metrics.statistics(), (*run)->chosen.engine));
                Assertions::require(experiment.has_value() && saveExperiment(folder.path() / "good.wbexp", *experiment).has_value(), "and be saved");
                Experiment other = *experiment;
                other.digests["weights"] = std::string(64, '0');
                Assertions::require(saveExperiment(folder.path() / "others.wbexp", other).has_value(), "with the digest of other weights");
                other = *experiment;
                other.measured->meanSquaredError = 0.5;
                Assertions::require(saveExperiment(folder.path() / "wrong.wbexp", other).has_value(), "and with another figure");
                std::ofstream{folder.path() / "broken.wbexp"} << "no experiment";
            }
            Options options;
            options.source = SourceKind::Synthetic;
            options.geometry = {64, 64};
            options.frames = 0;
            options.experiments = folder.path();
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, {}};
            const auto opened = [&] {
                const auto rows = scene.figures("");
                const auto found = std::ranges::find(rows, std::string{"Opened"}, &window::Row::label);
                return found != rows.end() ? found->value : std::string{"(not said)"};
            };
            beats(*conductor, 2);
            Assertions::assertTrue(!described(scene, "experiment:open") && !scene.act("experiment:open", "good.wbexp").has_value() && opened() == "(not said)", "closed, the view opens nothing");
            scene.placeInset("experiment", true, 0.1, 0.5, 0.7, 0.4);
            const window::Control offered = controlOf(scene, "experiment:open");
            Assertions::assertTrue(offered.value.empty() && offered.choices.size() == 5, "four files and none");
            for (const std::string wrong : {"", "broken.wbexp", "others.wbexp", "missing.wbexp", "../good.wbexp"}) {
                const auto refused = scene.act("experiment:open", wrong);
                Assertions::require(!refused.has_value() && conductor->state().steps == 2 && opened() == "(not said)", "'{}' is refused, and the session goes on", wrong);
            }
            Assertions::assertTrue(scene.act("experiment:open", "others.wbexp").error().contains("is not the weights the experiment was saved with"), "weights that are not those are said");
            const auto good = scene.act("experiment:open", "good.wbexp");
            Assertions::require(good.has_value(), "the experiment is opened: {}", good ? "" : good.error());
            Assertions::assertTrue(conductor->state().steps == 0 && conductor->state().kind == ModelKind::Learned && scene.origin() == "simulated" && controlOf(scene, "experiment:open").value == "good.wbexp" &&
                                       controlOf(scene, "experiment:scene").value == "3" && opened() == "good.wbexp: 0 of its 7 frames run",
                                   opened());
            for (int beat = 0; beat < 12; ++beat) {
                static_cast<void>(conductor->tick());
            }
            Assertions::require(conductor->state().over && conductor->state().statistics.frames == 7 && opened() == "good.wbexp: the same figures as when it was saved, over 7 frames",
                                "it stops at its frames, and gives the same figures: {}", opened());
            // Changed, it is no longer that experiment; and the session runs without an end, as the window was asked to.
            Assertions::require(scene.act("experiment:scene", "4").has_value() && opened() == "good.wbexp: changed since it was opened, and no longer compared", "changed, it is said: {}", opened());
            beats(*conductor, 9);
            Assertions::assertTrue(!conductor->state().over && conductor->state().steps == 9, "the session goes on past the frames of the experiment");
            Assertions::require(scene.act("experiment:open", "wrong.wbexp").has_value(), "a file whose figure is another is opened");
            for (int beat = 0; beat < 8; ++beat) {
                static_cast<void>(conductor->tick());
            }
            Assertions::require(opened().starts_with("wrong.wbexp: not the figures it was saved with: ") && opened().contains("where it had 0.500000 over 7"), "and its figures are said not to be the same: {}", opened());
        })
        .Execute();
}};

const speclab::Register hasItsRecorder{"The scene of a session that is recorded offers the recorder as a device", "app,integration", [] {
    return speclab::Test("APP-WINDOW-010")
        .Then("its view says what was written so far, frame by frame with the actions, and is a device that can be taken out and brought back while the session writes; the bytes it counts are those of the file once it is closed; a session that is not recorded has none", [] {
            const TempFile file{"recorder.wbrec"};
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.probeSweep = std::pair{0.004, 3.0};
            {
                const auto plain = conducting(options);
                if (!plain) {
                    return;
                }
                Places places{{}};
                const SessionScene scene{*plain, places, nullptr, false};
                Assertions::assertTrue(!described(scene, "takeout:recorder") && !std::ranges::contains(insetIds(scene), std::string{"recorder"}) && !scene.act("takeout:recorder", "").has_value(),
                                       "a session that is not recorded has no recorder");
            }
            options.record = file.path();
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false};
            Assertions::require(insetIds(scene).front() == "recorder" && scene.insets().front().captions.empty(), "the recorder is a view of the session, closed at first");
            Assertions::assertTrue(controlOf(scene, "takeout:recorder").label == "Take the recorder out", "and a device that can be taken out");
            scene.placeInset("recorder", true, 0.05, 0.6, 0.6, 0.35);
            const auto sayIt = [](const std::vector<window::Caption>& captions, std::string_view part) {
                return std::ranges::any_of(captions, [&](const window::Caption& caption) { return caption.text.contains(part); });
            };
            Assertions::require(scene.drawToHost("", 1000, 700).has_value(), "the scene must be drawn with it");
            Assertions::assertTrue(sayIt(scene.insets().front().captions, "no frame written yet"), "nothing is written before the first step");
            beats(*conductor, 15);
            Assertions::require(scene.drawToHost("", 1000, 700).has_value(), "and after the steps");
            const auto shown = conductor->state().recorder;
            Assertions::require(shown && shown->frames == 15 && shown->withActions && shown->origin == Provenance::Simulated && shown->past.size() == RecorderShown::framesKept && shown->past.back().sequence == 14 &&
                                    shown->past.front().sequence == 3 && shown->bytesOfAFrame == 24 + 4 * 64 * 64 && !shown->room,
                                "the recorder is as it is after the last step");
            Assertions::assertTrue(std::ranges::all_of(shown->past, [](const FrameWritten& frame) { return frame.movedMetres.has_value() && *frame.movedMetres != 0.0; }), "a swept probe moved to come to each");
            const auto said = scene.insets().front().captions;
            Assertions::assertTrue(sayIt(said, "15 frames, ") && sayIt(said, "the last 12 written, from frame 14 back to frame 3") && sayIt(said, "left where the file is, room for "), "its words say them, and the room its storage says is left");

            // Taken out, it has its window, and the session goes on writing.
            Assertions::require(scene.act("takeout:recorder", "").has_value() && scene.detached().size() == 1 && scene.detached()[0].view == "recorder" && scene.detached()[0].title == "WorldBolt - the recorder, taken out",
                                "it is taken out into a window of its own");
            Assertions::assertTrue(sayIt(scene.insets().front().captions, "the recorder, taken out") && sayIt(scene.insets().front().captions, "the session still writes to it"), "and leaves its link where it was");
            beats(*conductor, 2);
            Assertions::require(scene.drawToHost("recorder", 640, 360).has_value() && sayIt(scene.captions("recorder", 640, 360), "17 frames, "), "its window shows what was written since");
            Assertions::assertTrue(scene.facts("recorder").front().value == file.path().string() && scene.figures("recorder").size() > 4, "and says which file");
            Assertions::assertTrue(std::ranges::any_of(scene.figures("recorder"), [](const window::Row& row) { return row.label == "Room left" && row.value.contains(" left to this program where the file is: "); }),
                                   "and in its lines what its storage says is left, as in its words");
            scene.closed("recorder");
            Assertions::assertTrue(scene.detached().empty() && controlOf(scene, "takeout:recorder").label == "Take the recorder out", "closing its window brings it back");

            const std::uint64_t counted = conductor->state().recorder->bytes;
            Assertions::require(conductor->end().has_value(), "the session ends");
            Assertions::assertEqual(counted, static_cast<std::uint64_t>(std::filesystem::file_size(file.path())));
            auto read = RecordingReader::open(file.path());
            Assertions::require(read.has_value(), "the recording is read back: {}", read ? "" : read.error().message);
            for (std::uint64_t frame = 0; frame < 17; ++frame) {
                Assertions::require(read->next().has_value() && read->actionOfLast().has_value(), "frame {} is in it", frame);
                if (frame >= 3 && frame < 15) {
                    Assertions::assertTrue(read->actionOfLast()->probeLateralMetres == *shown->past[frame - 3].movedMetres, "with the action the view had drawn");
                }
            }
        })
        .Execute();
}};

const speclab::Register recordsFromTheWindow{"A recording is started and ended from the window, the session running", "app,integration", [] {
    return speclab::Test("APP-WINDOW-011")
        .Then("it holds the frames observed in between, with their numbers and their actions, and gives when it is replayed the errors the session had on them; the session is neither started again nor changed while it is written; asked again it writes another file, and never over one that is there", [] {
            const TempFile folder{"records"};
            std::filesystem::create_directories(folder.path());
            const std::filesystem::path first = folder.path() / "loop.wbrec";
            const std::filesystem::path second = folder.path() / "loop-2.wbrec";
            const std::filesystem::path third = folder.path() / "loop-3.wbrec";
            // The second name is taken by something that is not to be lost.
            std::ofstream{second} << "not to be lost";
            Options options;
            options.source = SourceKind::Simulated;
            options.model = ModelKind::Shift;
            options.geometry = {64, 64};
            options.frames = 24;
            options.probeSweep = std::pair{0.004, 3.0};
            {
                const auto plain = conducting(options);
                if (!plain) {
                    return;
                }
                Places places{{}};
                const SessionScene scene{*plain, places, nullptr, false};
                Assertions::assertTrue(!described(scene, "record") && !scene.act("record", "").has_value() && !std::ranges::contains(insetIds(scene), std::string{"recorder"}) && !plain->startRecording().has_value() &&
                                           !plain->endRecording().has_value(),
                                       "a window that was given no file records nothing");
            }
            options.recordAs = first;
            const auto conductor = conducting(options);
            Assertions::require(conductor != nullptr, "the window is conducted");
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false};
            const auto say = [&](std::string_view part) {
                const auto insets = scene.insets();
                const auto recorder = std::ranges::find(insets, std::string{"recorder"}, &window::Inset::id);
                return recorder != insets.end() && std::ranges::any_of(recorder->captions, [&](const window::Caption& caption) { return caption.text.contains(part); });
            };
            scene.placeInset("recorder", true, 0.05, 0.6, 0.6, 0.35);
            Assertions::require(scene.drawToHost("", 1000, 700).has_value(), "the scene is drawn with a recorder that waits");
            Assertions::assertTrue(controlOf(scene, "record").label == "Record from here" && controlOf(scene, "record").enabled && say("nothing is written\nthe control that records writes loop.wbrec") && say("left where the file is"),
                                   "it says that nothing is written, and what would be");
            Assertions::assertTrue(!std::filesystem::exists(first), "and no file is made before it is asked");

            std::vector<double> errors;
            const auto step = [&] {
                beats(*conductor, 1);
                errors.push_back(conductor->state().statistics.lastSquaredError);
            };
            for (int i = 0; i < 5; ++i) {
                step();
            }
            Assertions::require(scene.act("record", "").has_value(), "the recording starts");
            Assertions::assertTrue(controlOf(scene, "record").label == "End the recording" && say("loop.wbrec\n0 frames, ") && conductor->state().steps == 5, "at the next frame: the session is not started again");
            for (int i = 0; i < 9; ++i) {
                step();
            }
            Assertions::assertTrue(say("9 frames, ") && say("from frame 13 back to frame 5"), "the frames are written as they come, with the numbers they carry");
            const auto refusedFor = [](const Result<void>& done) { return !done.has_value() && done.error().code == ErrorCode::Unsupported && done.error().message.ends_with("end the recording first"); };
            Options other = conductor->assembled();
            other.seed = 9;
            Assertions::assertTrue(refusedFor(conductor->restart()) && refusedFor(conductor->restart(ModelKind::Persistence)) && refusedFor(conductor->compareWith(ModelKind::Persistence)) && refusedFor(conductor->assemble(other)) &&
                                       conductor->state().steps == 14,
                                   "while it is written the session is what it is, and says what to do");
            Assertions::require(scene.act("record", "").has_value(), "the recording ends");
            const std::uint64_t counted = conductor->state().recorder->bytes;
            Assertions::assertTrue(counted == std::filesystem::file_size(first) && say("9 frames, ") && say("over, its file is closed") && controlOf(scene, "record").label == "Record from here", "its file is closed, and the window tells what it holds");
            step();
            Assertions::assertTrue(conductor->state().steps == 15 && std::filesystem::file_size(first) == counted && conductor->state().recorder->frames == 9, "the session goes on without it");

            // Replayed, it is the same frames under the same predictor: each has the error it had in the session.
            Options replayed;
            replayed.source = SourceKind::Replay;
            replayed.model = ModelKind::Shift;
            replayed.input = first;
            replayed.frames = 0;
            auto again = prepareRun(replayed, nullptr);
            Assertions::require(again.has_value(), "the recording is replayed: {}", again ? "" : again.error().message);
            for (std::size_t i = 0; i < 9; ++i) {
                Assertions::require((*again)->session->run(1).value_or(0) == 1, "frame {} is there", i);
                if (i > 0) {
                    Assertions::require((*again)->metrics.statistics().lastSquaredError == errors[5 + i], "frame {} has the error it had", i);
                }
            }
            Assertions::assertTrue((*again)->session->run(1).value_or(1) == 0, "and there is no other");

            // Once ended, the session is started again, and what was recorded is still told.
            Assertions::require(conductor->restart().has_value(), "a session whose recording is over is started again");
            Assertions::assertTrue(say("9 frames, ") && conductor->recordingsEnded().size() == 1 && conductor->recordingsEnded().front().file == first, "what was recorded stays told");
            // A second recording goes to the first name that is free, and is left whole by the end of the session.
            beats(*conductor, 20);
            Assertions::require(scene.act("record", "").has_value(), "the window records again");
            beats(*conductor, 10);
            Assertions::assertTrue(conductor->state().over && conductor->state().recorder->file == third && conductor->state().recorder->frames == 4 && std::filesystem::file_size(second) == 14,
                                   "to the first name that is free, up to the last frame; the file that had the second name is as it was");
            Assertions::assertTrue(controlOf(scene, "record").enabled && scene.act("record", "").has_value() && !controlOf(scene, "record").enabled && !scene.act("record", "").has_value(),
                                   "a recording is ended after the last frame, and none is started then");
            auto read = RecordingReader::open(third);
            Assertions::require(read.has_value() && read->next().value().sequence() == 20 && read->actionOfLast().has_value(), "it starts at the frame it was asked at, with what led to it");
        })
        .Execute();
}};

const speclab::Register takesASeries{"The session of a window takes a series of images of the folder it was given", "app,integration", [] {
    return speclab::Test("APP-WINDOW-012")
        .Then("the folder chosen is shown as its images, in their order; one that is not a series is refused with the reason, and the session that ran goes on; and the window does not take one it writes in", [] {
            const TempFile kept{"folder"};
            const std::filesystem::path& folder = kept.path();
            const auto image = [&](const std::string& in, const std::string& name, int instance, int value, std::string_view series = "1.2.826.0.1.3680043.10.999.1") {
                std::filesystem::create_directories(folder / in);
                test::DicomImageSpec spec{.rows = 8, .columns = 8, .instanceNumber = instance, .values = std::vector<int>(64, value)};
                spec.values[0] = 0;
                spec.series = series;
                test::dicomImage(spec).write(folder / in / name);
            };
            image("head", "b.dcm", 1, 100);
            image("head", "a.dcm", 2, 200);
            image("mixed", "a.dcm", 1, 100);
            image("mixed", "b.dcm", 2, 100, "1.2.826.0.1.3680043.10.999.2");
            image("written", "a.dcm", 1, 100);
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            options.recordings = folder;
            options.recordAs = folder / "written" / "loop.wbrec";
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene scene{*conductor, places, nullptr, false};
            scene.placeInset("experiment", true, 0.05, 0.5, 0.6, 0.4);
            beats(*conductor, 3);
            Assertions::assertTrue(controlOf(scene, "experiment:recording").choices.size() == 4, "the three folders, and none");
            const auto refused = scene.act("experiment:recording", "mixed/");
            Assertions::assertTrue(!refused.has_value() && refused.error().contains("2 series") && conductor->state().steps == 3 && controlOf(scene, "experiment:recording").value.empty(), refused ? "" : refused.error());
            const auto among = scene.act("experiment:recording", "written/");
            Assertions::assertTrue(!among.has_value() && among.error().contains("the window writes its recordings in") && conductor->state().steps == 3, among ? "" : among.error());

            const auto taken = scene.act("experiment:recording", "head/");
            Assertions::require(taken.has_value(), "the series is taken: {}", taken ? "" : taken.error());
            Assertions::assertTrue(controlOf(scene, "experiment:recording").value == "head/" && conductor->with().stream.name.starts_with("DICOM series") && conductor->with().stream.geometry == FrameGeometry{8, 8} &&
                                       scene.origin().starts_with("real"),
                                   "the session is that of its images");
            beats(*conductor, 2);
            // From 100 to 200 in the 63 pixels that are not 0, over a range of 200: half of it, but for one pixel.
            Assertions::assertNear(0.25 * 63.0 / 64.0, conductor->state().statistics.lastSquaredError, 1e-7, "its images come in the order of their numbers, not of their names");
            beats(*conductor, 1);
            Assertions::assertTrue(conductor->state().over && conductor->state().steps == 2, "and end with the last");
        })
        .Execute();
}};

const speclab::Register showsTheLinks{"A window shows what the links of the machine give, and by what size its session uses them", "app,integration", [] {
    return speclab::Test("APP-WINDOW-014")
        .Then("the view is there when the machine was surveyed; it says for each link what this session moved over it since it was started, as its events do; and a ring is drawn on the card where that size falls", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {128, 128};
            options.frames = 0;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            beats(*conductor, 4);
            // A machine whose card is the one that draws, with links that are chosen: nothing is measured here.
            const Totals before = conductor->publishedSinceStart();
            MachineSurvey survey;
            compute::Accelerator card;
            card.name = conductor->card()->device();
            card.kind = compute::AdapterKind::Discrete;
            survey.machine.inventory.accelerators.push_back(card);
            compute::Link link;
            for (const std::uint64_t bytes : {4ULL << 10, 64ULL << 10, 1ULL << 20}) {
                link.measures.push_back({.transferBytes = bytes, .passes = 5, .medianSeconds = 1e-4, .percentile95Seconds = 1e-4});
            }
            survey.cards.push_back(compute::CardLinks{.toCard = link, .fromCard = link});
            const MachineView machine{survey, conductor->events()};
            Places places{{}};
            const SessionScene without{*conductor, places, nullptr, false};
            Assertions::assertTrue(!std::ranges::contains(insetIds(without), "links"), "a machine that was not surveyed has no links to show");
            const SessionScene scene{*conductor, places, &machine, false};
            const auto view = [&] {
                const auto all = scene.insets();
                const auto found = std::ranges::find(all, std::string{"links"}, &window::Inset::id);
                Assertions::require(found != all.end(), "the links have their view");
                return *found;
            };
            Assertions::assertTrue(view().rows.empty() && view().captions.empty(), "closed, it says nothing");
            scene.placeInset("links", true, 0.05, 0.4, 0.8, 0.55);
            constexpr std::uint32_t width = 1000;
            constexpr std::uint32_t height = 700;
            const auto pixels = scene.drawToHost("", width, height);
            Assertions::require(pixels.has_value(), "the scene must be drawn: {}", pixels ? "" : pixels.error());

            // An adapter that computes in host memory moves nothing over a link: then nothing is said to have moved.
            const auto over = std::ranges::find_if(before.links, [](const auto& one) { return one.first.from == hostMemory; });
            const auto shown = view();
            const auto line = std::ranges::find(shown.rows, std::string{"To the card"}, &window::Row::label);
            Assertions::require(line != shown.rows.end(), "the link to the card has its line");
            if (over == before.links.end()) {
                Assertions::assertTrue(!line->value.contains("the session moved"), "nothing went over a link");
                return;
            }
            Assertions::require(line->value.contains("; the session moved ") && line->value.ends_with("most of it 64 KiB at a time"), "frames of 128 by 128 go 64 KiB at a time: {}", line->value);
            // The ring, white, around the middle of the curve: its left edge, read back from the card.
            const auto links = linksShown(survey, before, [&](std::uint32_t domain) { return conductor->events()->domainName(domain); });
            const LinksPlot plot = plotOf({50.0F, 280.0F, 800.0F, 385.0F}, links);
            const auto x = static_cast<std::size_t>(plot.xOf(65536.0) - 6.0F);
            const auto y = static_cast<std::size_t>(plot.yOf(65536.0 / 1e-4));
            const std::size_t at = 4 * (y * width + x);
            Assertions::require((*pixels)[at] > 150 && (*pixels)[at + 1] > 150 && (*pixels)[at + 2] > 150, "the ring is drawn where 64 KiB falls: {} {} {}", (*pixels)[at], (*pixels)[at + 1], (*pixels)[at + 2]);
        })
        .Execute();
}};

const speclab::Register showsARunToldAgain{"A window shows a run told again from its events beside its session", "app,integration", [] {
    return speclab::Test("APP-WINDOW-013")
        .Then("its view is asked to be open and has controls that walk its steps, find the longest and play it; a press on a bar takes that step; the session goes on as it would without; and without a run there is no such view", [] {
            // A run of nine steps, with a learned model, written down as it was made.
            const TempFile file{"told.wbevents"};
            Options written;
            written.source = SourceKind::Simulated;
            written.geometry = {64, 64};
            written.model = ModelKind::Learned;
            written.weights = sixth;
            written.backend = BackendKind::Reference;
            written.frames = 9;
            written.eventsFile = file.path();
            {
                auto made = prepareRun(written, nullptr);
                Assertions::require(made.has_value() && drive(**made, written.frames).has_value() && takeDown(std::move(*made)).has_value(), "the run must be driven and written down");
            }
            const auto run = readRun(file.path());
            Assertions::require(run.has_value() && run->steps.size() == 9, "its nine steps are read");

            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            const auto conductor = conducting(options);
            if (!conductor) {
                return;
            }
            Places places{{}};
            const SessionScene without{*conductor, places, nullptr, false};
            Assertions::assertTrue(!std::ranges::contains(insetIds(without), "events") && !without.act("events:next", "").has_value(), "no run, no view of one");
            const SessionScene scene{*conductor, places, nullptr, false, nullptr, {}, &*run, 3};
            const auto view = [&] {
                const auto all = scene.insets();
                const auto found = std::ranges::find(all, std::string{"events"}, &window::Inset::id);
                Assertions::require(found != all.end(), "the run has its view");
                return *found;
            };
            const auto stepShown = [&] {
                const auto shown = view();
                const auto line = std::ranges::find(shown.rows, std::string{"Step shown"}, &window::Row::label);
                Assertions::require(line != shown.rows.end(), "the step shown is said");
                return line->value.substr(0, line->value.find(','));
            };
            Assertions::assertTrue(view().asked && view().rows.empty() && !described(scene, "events:next") && !scene.act("events:next", "").has_value(), "it is asked to be open, and closed says nothing");
            scene.placeInset("events", true, 0.05, 0.45, 0.8, 0.5);
            Assertions::assertTrue(!view().asked && stepShown() == "4 of 9", stepShown());
            beats(*conductor, 3);
            Assertions::require(scene.act("events:next", "").has_value(), "the next step");
            Assertions::assertTrue(stepShown() == "5 of 9", stepShown());
            Assertions::require(scene.act("events:longest", "").has_value(), "the longest step");
            Assertions::assertTrue(stepShown() == std::format("{} of 9", run->longest + 1) && !controlOf(scene, "events:longest").enabled, stepShown());

            // A press on the bar of the first step, where the view is drawn.
            constexpr std::uint32_t width = 1000;
            constexpr std::uint32_t height = 700;
            const auto pixels = scene.drawToHost("", width, height);
            Assertions::require(pixels.has_value(), "the scene must be drawn: {}", pixels ? "" : pixels.error());
            const RunBars bars = barsOf({50.0F, 315.0F, 800.0F, 350.0F}, 9);
            scene.point("", static_cast<double>(bars.where.x + 2.0F) / width, static_cast<double>(bars.where.y + 5.0F) / height);
            Assertions::assertTrue(stepShown() == "1 of 9" && !controlOf(scene, "events:back").enabled, stepShown());
            // Its bar is in amber on the card, at its foot; the one beside it is not.
            const auto inAmber = [&](std::size_t bar) {
                const auto now = scene.drawToHost("", width, height);
                Assertions::require(now.has_value(), "the scene must be drawn");
                const auto x = static_cast<std::size_t>(bars.where.x + (static_cast<float>(bar) + 0.5F) * bars.pitch);
                const auto y = static_cast<std::size_t>(bars.where.y + bars.where.height - 1.0F);
                const std::size_t at = 4 * (y * width + x);
                return (*now)[at] == (RunColours::shown & 0xFFU) && (*now)[at + 1] == ((RunColours::shown >> 8) & 0xFFU) && (*now)[at + 2] == ((RunColours::shown >> 16) & 0xFFU);
            };
            Assertions::assertTrue(inAmber(0) && !inAmber(1), "the step shown is the one in amber, read back from the card");

            // Played, then stopped: the step it had reached stays, whole.
            Assertions::assertTrue(controlOf(scene, "events:play").label == "Run: play it slowly", "it can be played");
            Assertions::require(scene.act("events:play", "").has_value(), "play it");
            Assertions::assertTrue(controlOf(scene, "events:play").label == "Run: stop" && stepShown() == "1 of 9", "it is played from the step shown");
            Assertions::require(scene.act("events:play", "").has_value(), "stop it");
            Assertions::assertTrue(controlOf(scene, "events:play").label == "Run: play it slowly" && stepShown() == "1 of 9", "and stopped there");
            Assertions::assertTrue(!scene.act("events:jump", "").has_value(), "a control that is not described does nothing");
            Assertions::assertTrue(conductor->state().steps == 3 && !conductor->state().over, "the session is where its beats took it");
        })
        .Execute();
}};

const speclab::Register offersTheVideoModel{"A window offers the view of a video model that was asked for, and says why it shows nothing", "app,integration", [] {
    return speclab::Test("APP-WINDOW-015")
        .Then("without the option there is no such view; with it the page is asked to open one; weights that cannot be read are said in it, drawn in its place, and the session runs on; closed, it has no words", [] {
            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 0;
            Places places{{}};
            {
                const auto plain = conducting(options);
                if (!plain) {
                    return;
                }
                const SessionScene scene{*plain, places, nullptr, false};
                Assertions::assertTrue(!std::ranges::contains(insetIds(scene), "video") && !plain->video().has_value(), "no video model was asked for");
            }
            options.videoLatents = "/no such folder/model.safetensors";
            options.model = ModelKind::Learned;
            options.weights = sixth;
            const auto conductor = conducting(options);
            Assertions::require(conductor != nullptr, "the session must be conducted: its video model is put together when someone looks");
            const SessionScene scene{*conductor, places, nullptr, false};
            const auto view = [&] {
                const auto insets = scene.insets();
                const auto found = std::ranges::find(insets, "video", &window::Inset::id);
                Assertions::require(found != insets.end(), "the view of the video model is offered");
                return *found;
            };
            Assertions::assertTrue(view().asked && view().captions.empty() && view().rows.empty(), "the page is asked to open it, and until then it has no words");
            beats(*conductor, 3);
            Assertions::assertTrue(!conductor->video()->assembled && conductor->video()->refused.empty(), "closed, nothing is read");
            scene.placeInset("video", true, 0.1, 0.1, 0.6, 0.5);
            Assertions::assertTrue(!view().asked, "it is open: it is asked for no longer");
            Assertions::require(controlOf(scene, "video:score").label == "Video model: score its predictions" && scene.act("video:score", "").has_value(), "its predictions can be scored");
            Assertions::assertTrue(conductor->video()->scoring && controlOf(scene, "video:score").label == "Video model: stop scoring" && scene.act("video:score", "").has_value() && !conductor->video()->scoring,
                                   "and no longer, by the same control");
            for (int waited = 0; waited < 500 && conductor->video()->refused.empty(); ++waited) {
                std::this_thread::sleep_for(std::chrono::milliseconds{10});
            }
            const window::Inset refused = view();
            Assertions::require(!refused.captions.empty() && refused.captions.front().text.contains("could not be had"), "weights that cannot be read are said");
            const std::uint64_t before = conductor->state().steps;
            beats(*conductor, 3);
            Assertions::assertTrue(conductor->state().steps == before + 3, "and the session runs on");
            const auto pixels = scene.drawToHost("", 800, 600);
            Assertions::require(pixels.has_value(), "the scene must be drawn: {}", pixels ? "" : pixels.error());
            // Where it and the view of the latents overlap, the one last opened or moved is in front, as in the page.
            Assertions::assertTrue(!scene.latentsInFront(), "it alone was opened");
            scene.placeInset("latents", true, 0.2, 0.2, 0.6, 0.5);
            Assertions::assertTrue(scene.latentsInFront(), "opened after it");
            scene.placeInset("video", true, 0.15, 0.1, 0.6, 0.5);
            Assertions::assertTrue(!scene.latentsInFront(), "it was moved since");
            scene.placeInset("video", true, 0.1, 0.1, 0.5, 0.4);
            scene.placeInset("latents", true, 0.18, 0.2, 0.5, 0.4);
            Assertions::assertTrue(!scene.latentsInFront(), "a window that changes size tells of both, and brings none in front");
            // In front, it keeps every press on it, even while it has no block to give: none reaches the image under it.
            static_cast<void>(view()); // the page reads the views: those that are open are followed
            for (int beat = 0; beat < 200 && !conductor->latents()->fitted; ++beat) {
                beats(*conductor, 1);
            }
            Assertions::require(conductor->latents()->fitted && scene.drawToHost("", 800, 600).has_value(), "the latents have their directions, and patches to pick");
            scene.placeInset("latents", false, 0.0, 0.0, 0.0, 0.0);
            scene.placeInset("video", true, 0.0, 0.0, 1.0, 1.0);
            scene.point("", 0.17, 0.5);
            Assertions::assertTrue(!conductor->latents()->picked.has_value() && !conductor->video()->picked.has_value(), "a press on the view picks nothing behind it");
            scene.placeInset("video", true, 0.5, 0.0, 0.5, 0.4);
            scene.point("", 0.17, 0.5);
            Assertions::assertTrue(conductor->latents()->picked.has_value(), "the same press picks a patch of the observed image once the view is away from it");
            scene.placeInset("latents", true, 0.18, 0.2, 0.5, 0.4);
            Assertions::assertTrue(scene.latentsInFront(), "opened again");

            scene.placeInset("video", false, 0.0, 0.0, 0.0, 0.0);
            Assertions::assertTrue(view().captions.empty() && !described(scene, "video:score") && !scene.act("video:score", "").has_value(), "closed, it has neither words nor its control");
        })
        .Execute();
}};

} // namespace
