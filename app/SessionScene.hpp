// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the scene of a session, as a window asks for it (ADR-017): what a conductor has to show,
//       what the user can do to it and what doing it does. Pause, one step, start again, another
//       model, a device taken out or brought back, the path walked, the experiment saved. It
//       knows the workshop's modules and the plain types of NativeWindow.hpp; it does not know
//       WebFront, and needs no window: a scenario asks it what a window would.
//
// This is a header and not a module because NativeWindow.hpp is one: it is included, after
// NativeWindow.hpp and after the modules below are imported, by the file that opens the window
// and by the scenarios of the scene.
//
//   std, worldbolt.core, worldbolt.card, worldbolt.compute.tensor, worldbolt.events, worldbolt.sinks, worldbolt.compute.vulkan.backend,
//   worldbolt.app.options, .engine, .compared, .shown, .devices, .armed, .cardwatch, .realarm, .latentview, .videoview, .modelview, .conductor,
//   .explained, .guided, .eventsread, .eventsview, .experiment, .experimentview, .graphview, .places, .machineview, .linksview, .train, .trainingwatch

#pragma once

namespace worldbolt::app {

using compute::VulkanBackend;

/// The words a model kind has in the window.
inline std::string_view labelOf(ModelKind kind) {
    switch (kind) {
    case ModelKind::Persistence: return "Persistence (the last frame)";
    case ModelKind::Linear: return "Linear extrapolation";
    case ModelKind::Learned: return "Learned patch predictor";
    case ModelKind::Filter: return "Filter, fitted as the frames come";
    case ModelKind::Recent: return "Filter fitted on the last frames";
    case ModelKind::Shift: return "Persistence, shifted by the probe's motion";
    }
    return "unknown";
}

/// A conducted session, as the window asks for it.
class SessionScene final : public window::Scene {
public:
    /// `machine` is the view of the machine, or nothing when the machine could not be surveyed:
    /// the window then shows the session only.
    /// `sourceOut` is whether the source starts in a window of its own.
    /// `training` is a training the window can start and follow, or nothing.
    /// `saveTo` is the file the experiment of the session is saved to when it is asked, or nothing.
    /// `run` is a run told again beside the session, or nothing; `runStep` the step of it shown first.
    /// Under what name the arm and the camera that were chosen last are kept, beside the places of the windows.
    static constexpr std::string_view chosenDevices = "bench-devices";

    /// `realArm` is a real arm that is read beside the session, or nothing. It is no part of the session (ADR-025).
    SessionScene(Conductor& conductor, Places& places, const MachineView* machine, bool sourceOut, TrainingWatch* training = nullptr,
                 std::filesystem::path saveTo = {}, const RunRead* run = nullptr, std::size_t runStep = 0, RealArm* realArm = nullptr)
        : conductor_{conductor}, places_{places}, machine_{machine}, training_{training}, saveTo_{std::move(saveTo)}, run_{run}, runStep_{runStep}, realArm_{realArm} {
        if (realArm_ != nullptr && realArm_->moves() == nullptr) {
            asked_.insert("realarm"); // it was named on the command line: its view opens with the window
        }
        bench_ = realArm_ != nullptr && realArm_->moves() != nullptr; // one that can be moved has the window for itself
        if (run_ != nullptr) {
            asked_.insert("events"); // it was asked for when the window was: its view opens with it
        }
        if (conductor_.hasVideo()) {
            asked_.insert("video"); // so was the video model
        }
        if (sourceOut) {
            takenOut_.insert("source");
        }
    }

    [[nodiscard]] std::string device() const override { return conductor_.card()->device(); }

    [[nodiscard]] std::string origin() const override {
        const StreamDescription stream = conductor_.with().stream;
        return stream.provenance == stream.origin ? std::string{toString(stream.origin)}
                                                  : std::format("{}, {}", toString(stream.origin), toString(stream.provenance));
    }

    [[nodiscard]] std::string terms() const override { return statementOf(conductor_.with().terms); }

    [[nodiscard]] std::vector<window::Row> facts(const window::View& view) const override {
        if (view == "realarm") {
            return {{"Real arm", realArm_ != nullptr ? realArm_->shown().port : "none", false, "the serial port named on the command line. It is a real arm, no part of the session (ADR-025)"}};
        }
        return told(explainedFacts(conductor_, view));
    }

    /// Every line of the session comes with where its value comes from (`worldbolt.app.explained`).
    [[nodiscard]] std::vector<window::Row> figures(const window::View& view) const override {
        if (view == "realarm") {
            std::vector<window::Row> rows;
            if (realArm_ != nullptr) {
                for (auto& [label, value] : realArmRows(realArm_->shown())) {
                    rows.push_back({std::move(label), std::move(value), false, "from the real arm: what it answered to the questions of ADR-025 the last time it was read or, while it is armed, what the program that moves it says. No part of the session"});
                }
            }
            return rows;
        }
        if (view == "recorder") {
            // With what the storage of the file says is left, which the session does not ask.
            Conducted state = conductor_.state();
            state.recorder = recorderNow(state);
            return told(explainedFigures(state, conductor_.with(), nullptr, {}, view));
        }
        std::vector<window::Row> rows = told(explainedFigures(conductor_, view));
        if (view.empty()) {
            std::optional<ExperimentOpened> opened;
            {
                const std::lock_guard lock{mutex_};
                opened = experimentOpened_;
            }
            if (opened) {
                rows.push_back({"Opened", describeOpened(*opened, conductor_.assembled(), measuredOf(conductor_.state().statistics, conductor_.with().engine)), false,
                                std::format("an experiment opened in this window from {}: the session was made of the options the file holds, once the files it reads were found to "
                                            "have the SHA-256 it was saved with. It runs for as many frames as the file has the figures of, and is then compared with them to the "
                                            "last digit",
                                            opened->file.string())});
            }
        }
        if (view.empty() && !saveTo_.empty()) {
            // What the control of the experiment saves, or saved: the session since its last start, and nothing before.
            std::optional<Saved> last;
            {
                const std::lock_guard lock{mutex_};
                if (!saved_.empty()) {
                    last = lastSaved_;
                }
            }
            const std::string name = saveTo_.filename().string();
            const std::uint64_t starts = conductor_.state().starts;
            std::string value;
            std::string from;
            if (!last) {
                value = std::format("not saved: {} will hold the frames since the last start", name);
                from = std::format("what the control that saves will write to {}: what the session is made of as it stands, the SHA-256 of what it reads, and what "
                                   "it measured since it was last started. Nothing the window showed before that start will be in it",
                                   saveTo_.string());
            } else if (last->start == starts) {
                value = std::format("{}: the first {} frames of this start", last->file.filename().string(), last->frames);
                from = std::format("written to {} by the control that saves: what the session is made of, the SHA-256 of what it reads, and what it measured "
                                   "over the first {} frames run since it was last started. The frames run since the saving are not in it, and nothing the "
                                   "window showed before that start is. Run again without a window, it is that session up to that frame",
                                   last->file.string(), last->frames);
            } else {
                // The session was started again since: what was saved is of a start before, and the session that runs is not saved.
                value = std::format("{}: {} frames of an earlier start; the session that runs is not saved", last->file.filename().string(), last->frames);
                from = std::format("written to {} by the control that saves, when the session was at its start number {}; it is now at its start number {}, "
                                   "with the model or the weights it was then given. Saving again writes another file, with the frames since this last start",
                                   last->file.string(), last->start, starts);
            }
            rows.push_back({"Experiment", std::move(value), false, std::move(from)});
        }
        return rows;
    }

    [[nodiscard]] std::vector<window::Caption> captions(const window::View& view, std::uint32_t width, std::uint32_t height) const override {
        std::vector<window::Caption> result;
        if (view == "realarm") {
            if (realArm_ != nullptr) {
                for (Caption& caption : drawRealArm(whole(width, height), realArm_->shown()).captions) {
                    result.push_back(told(std::move(caption)));
                }
            }
            return result;
        }
        if (view == "arm") {
            if (const auto arm = conductor_.state().arm; arm) {
                for (Caption& caption : drawArm(whole(width, height), *arm, armEye()).captions) {
                    result.push_back(told(std::move(caption)));
                }
            }
            return result;
        }
        if (view == "recorder") {
            if (const auto recorder = recorderNow(conductor_.state()); recorder) {
                for (Caption& caption : drawRecorder(whole(width, height), *recorder, runs(), seconds()).captions) {
                    result.push_back(told(std::move(caption)));
                }
            }
            return result;
        }
        if (view.empty() && onBench()) {
            return result; // its words are on its stage
        }
        const bool sourceOut = view.empty() && isTakenOut("source");
        const std::optional<Handed> oldest = oldestOut(view);
        for (Caption& caption : conductor_.captions(viewOf(view, sourceOut), width, height, oldest ? &*oldest : nullptr)) {
            result.push_back(told(std::move(caption)));
        }
        if (sourceOut) {
            // The words of what stands for the source are in fractions of its place: they are brought to the scene's.
            if (const auto place = ShownSession::placeOfTheSource(width, height); place) {
                for (Caption& caption : sourceTakenOut(*place).captions) {
                    caption.x = (static_cast<double>(place->x) + caption.x * static_cast<double>(place->width)) / width;
                    caption.y = (static_cast<double>(place->y) + caption.y * static_cast<double>(place->height)) / height;
                    caption.width *= static_cast<double>(place->width) / width;
                    caption.height *= static_cast<double>(place->height) / height;
                    result.push_back(told(std::move(caption)));
                }
            }
        }
        return result;
    }

    /// The devices that are in windows of their own.
    [[nodiscard]] std::vector<window::DetachedView> detached() const override {
        std::vector<window::DetachedView> result;
        const std::lock_guard lock{mutex_};
        for (const std::string& device : takenOut_) {
            const bool arm = device == "arm";
            const bool recorder = device == "recorder";
            if (device == "realarm") {
                result.push_back({.view = device,
                                  .title = "WorldBolt - the real arm, taken out",
                                  .heading = "a real arm: read, not moved, not armed",
                                  .note = "The view of the real arm can be taken out of the machine's window. Close this window, or use the control of the first one, to bring it back."});
                continue;
            }
            result.push_back({.view = device,
                              .title = std::format("WorldBolt - {}, taken out", arm ? "the arm" : recorder ? "the recorder" : "the source"),
                              .heading = "a device of the experiment, taken out of the machine",
                              .note = std::format("{} can be taken out of the machine's window. Close this window, or use the control of the first one, to bring it back.",
                                                  arm        ? "The simulated arm is a sink of the session: its view"
                                                  : recorder ? "The recorder is a sink of the session: its view"
                                                             : "The source is a device of the experiment: its image")});
        }
        return result;
    }

    void closed(const window::View& view) const override {
        const std::lock_guard lock{mutex_};
        takenOut_.erase(view);
    }

    /// The machine, as a view that floats over the session: what the page writes in its panel.
    [[nodiscard]] std::vector<window::Inset> insets() const override {
        std::vector<window::Inset> result;
        const Conducted state = conductor_.state();
        if (state.arm) {
            // The arm is a device: its view floats over the session, or is in a window of its own.
            window::Inset arm{.id = "arm", .title = "Arm", .note = "simulated: nothing real is moved"};
            if (floatingAt("arm").open) {
                // The words of the arm depend on the size of its view, which lays itself out by it: they are placed
                // in the size it was last drawn at.
                const Area place = armDrawnIn();
                DeviceDrawing drawn = isTakenOut("arm") ? armTakenOut(place) : drawArm(place, *state.arm, armEye());
                for (Caption& caption : drawn.captions) {
                    arm.captions.push_back(told(std::move(caption)));
                }
                for (auto& [label, value] : drawn.rows) {
                    arm.rows.push_back({std::move(label), std::move(value), true});
                }
            }
            result.push_back(std::move(arm));
        }
        if (realArm_ != nullptr) {
            // A real arm is never named as the simulated one, which the session may have too.
            window::Inset arm{.id = "realarm", .title = "Real arm", .note = noteOf(realArm_->shown())};
            if (floatingAt("realarm").open) {
                const Area place = drawnIn("realarm", {0.0F, 0.0F, 620.0F, 380.0F});
                DeviceDrawing drawn = isTakenOut("realarm") ? realArmTakenOut(place) : drawRealArm(place, realArm_->shown());
                for (Caption& caption : drawn.captions) {
                    arm.captions.push_back(told(std::move(caption)));
                }
                for (auto& [label, value] : drawn.rows) {
                    arm.rows.push_back({std::move(label), std::move(value), true});
                }
            }
            result.push_back(std::move(arm));
        }
        if (state.recorder) {
            // So is the recorder: a sink, with its file.
            window::Inset recorder{.id = "recorder", .title = "Recorder", .note = "the file the frames of this session are written to"};
            if (floatingAt("recorder").open) {
                const Area place = drawnIn("recorder", {0.0F, 0.0F, 620.0F, 240.0F});
                DeviceDrawing drawn = isTakenOut("recorder") ? recorderTakenOut(place, state.recorder->is) : drawRecorder(place, *recorderNow(state), runs(), seconds());
                for (Caption& caption : drawn.captions) {
                    recorder.captions.push_back(told(std::move(caption)));
                }
                for (auto& [label, value] : drawn.rows) {
                    recorder.rows.push_back({std::move(label), std::move(value), true});
                }
            }
            result.push_back(std::move(recorder));
        }
        if (state.hasLatents) {
            // The latents of a learned model: followed, at a cost, only while their panel is open.
            window::Inset latents{.id = "latents", .title = "Latents", .note = "what the model holds of the frames, projected"};
            const bool open = floatingAt("latents").open;
            conductor_.wantLatents(open);
            if (open) {
                if (const auto shown = conductor_.latents(); shown) {
                    DeviceDrawing drawn = drawLatents(drawnIn("latents", {0.0F, 0.0F, 620.0F, 330.0F}), *shown);
                    for (Caption& caption : drawn.captions) {
                        latents.captions.push_back(told(std::move(caption)));
                    }
                    for (auto& [label, value] : drawn.rows) {
                        latents.rows.push_back({std::move(label), std::move(value), true});
                    }
                }
            }
            result.push_back(std::move(latents));
        }
        if (conductor_.hasVideo()) {
            // The tokens of a video model: computed only while their panel is open.
            window::Inset video{.id = "video", .title = "Video latents", .note = "what a video model holds of the last frames, and predicts"};
            const bool open = floatingAt("video").open;
            conductor_.wantVideo(open);
            if (open) {
                DeviceDrawing drawn = drawVideo(drawnIn("video", {0.0F, 0.0F, 620.0F, 330.0F}), *conductor_.video());
                for (Caption& caption : drawn.captions) {
                    video.captions.push_back(told(std::move(caption)));
                }
                for (auto& [label, value] : drawn.rows) {
                    video.rows.push_back({std::move(label), std::move(value), true});
                }
            }
            result.push_back(std::move(video));
        }
        // The machine has a view when it could be surveyed; the views after it do not depend on that.
        if (machine_ != nullptr) {
            window::Inset inset{.id = "machine", .title = "Machine", .note = "where the data of a step goes, and what takes its time"};
            if (floatingAt("machine").open) {
                // The words do not depend on where the view is: they are placed in fractions of it.
                MachineInset drawn = machine_->draw({0.0F, 0.0F, 620.0F, 330.0F}, conductor_.with().stream.framesPerSecond);
                for (Caption& caption : drawn.captions) {
                    inset.captions.push_back(told(std::move(caption)));
                }
                for (auto& [label, value] : drawn.rows) {
                    inset.rows.push_back({std::move(label), std::move(value), true});
                }
            }
            result.push_back(std::move(inset));
        }
        if (machine_ != nullptr) {
            // What its links give by the size of a transfer, with the size this session moves its bytes by.
            window::Inset links{.id = "links", .title = "Links", .note = "what each link of the machine gives, by the size of a transfer"};
            if (floatingAt("links").open) {
                DeviceDrawing drawn = drawLinks(drawnIn("links", {0.0F, 0.0F, 640.0F, 330.0F}), linksNow());
                for (Caption& caption : drawn.captions) {
                    links.captions.push_back(told(std::move(caption)));
                }
                for (auto& [label, value] : drawn.rows) {
                    links.rows.push_back({std::move(label), std::move(value), true});
                }
            }
            result.push_back(std::move(links));
        }
        if (const auto bricks = conductor_.with().bricks; bricks) {
            // The learned model as its bricks: sizes, which change only when the session is started again.
            window::Inset model{.id = "model", .title = "Model", .note = "the bricks of the learned model, and what passes between them"};
            const bool open = floatingAt("model").open;
            conductor_.wantPassing(open);
            if (open) {
                const std::optional<BrickTimes> times = brickTimesNow();
                const std::optional<PassingShown> passing = conductor_.passing();
                DeviceDrawing drawn = drawModel(drawnIn("model", {0.0F, 0.0F, 760.0F, 300.0F}), *bricks, times ? &*times : nullptr, passing ? &*passing : nullptr);
                for (Caption& caption : drawn.captions) {
                    model.captions.push_back(told(std::move(caption)));
                }
                for (auto& [label, value] : drawn.rows) {
                    model.rows.push_back({std::move(label), std::move(value), true});
                }
            }
            result.push_back(std::move(model));
        }
        {
            // The experiment as what it is made of: what the session was asked to be, and the lines a saving would hold.
            window::Inset experiment{.id = "experiment", .title = "Experiment", .note = "what this session is made of, and what can be changed of it here"};
            if (floatingAt("experiment").open) {
                DeviceDrawing drawn = drawExperiment(drawnIn("experiment", {0.0F, 0.0F, 700.0F, 260.0F}), conductor_.assembled(), conductor_.with(), state.model);
                for (Caption& caption : drawn.captions) {
                    experiment.captions.push_back(told(std::move(caption)));
                }
                for (auto& [label, value] : drawn.rows) {
                    experiment.rows.push_back({std::move(label), std::move(value), true});
                }
            }
            result.push_back(std::move(experiment));
        }
        {
            // The same as a graph placed on the hardware: where each brick of a learned model is computed, and where it can be put.
            window::Inset graph{.id = "graph", .title = "Graph", .note = "this session placed on the hardware: press a place to join it, or to put a brick there", .width = 860, .height = 560};
            if (floatingAt("graph").open) {
                DeviceDrawing drawn = graphDrawn(drawnIn("graph", {0.0F, 0.0F, 720.0F, 340.0F}), state.model);
                for (Caption& caption : drawn.captions) {
                    graph.captions.push_back(told(std::move(caption)));
                }
                for (auto& [label, value] : drawn.rows) {
                    graph.rows.push_back({std::move(label), std::move(value), true});
                }
            }
            result.push_back(std::move(graph));
        }
        {
            // The path through the experiment: its stations, the one explained, and its lines with where they come from.
            window::Inset path{.id = "path", .title = "Guided path", .note = "this experiment in five stations, from its frames to its arm"};
            if (floatingAt("path").open) {
                PathDrawing drawn = drawPath(drawnIn("path", {0.0F, 0.0F, 620.0F, 330.0F}), guidedPath(conductor_), pathAt());
                for (Caption& caption : drawn.captions) {
                    path.captions.push_back(told(std::move(caption)));
                }
                path.rows = told(std::move(drawn.rows));
            }
            result.push_back(std::move(path));
        }
        if (run_ != nullptr) {
            // A run that is over, read from the file of its events: nothing of it is of this session.
            window::Inset events{.id = "events", .title = "Run told again", .note = "read from a file, and not the session of this window"};
            if (floatingAt("events").open) {
                DeviceDrawing drawn = drawRun(drawnIn("events", {0.0F, 0.0F, 700.0F, 330.0F}), *run_, runMoment());
                for (Caption& caption : drawn.captions) {
                    events.captions.push_back(told(std::move(caption)));
                }
                for (auto& [label, value] : drawn.rows) {
                    events.rows.push_back({std::move(label), std::move(value), true});
                }
            }
            result.push_back(std::move(events));
        }
        if (training_ != nullptr) {
            // A training is its own thread of work beside the session: its view floats over it.
            window::Inset training{.id = "training", .title = "Training", .note = "a patch predictor trained here, as worldbolt-train does"};
            if (floatingAt("training").open) {
                DeviceDrawing drawn = drawTraining(drawnIn("training", {0.0F, 0.0F, 660.0F, 380.0F}), training_->watched());
                for (Caption& caption : drawn.captions) {
                    training.captions.push_back(told(std::move(caption)));
                }
                for (auto& [label, value] : drawn.rows) {
                    training.rows.push_back({std::move(label), std::move(value), true});
                }
            }
            result.push_back(std::move(training));
        }
        {
            const std::lock_guard lock{mutex_};
            // A view the session no longer has is no longer asked for: it would open when the session has it again.
            std::erase_if(asked_, [&](const std::string& id) { return !std::ranges::contains(result, id, [](const window::Inset& inset) { return inset.id; }); });
            for (window::Inset& inset : result) {
                inset.asked = asked_.contains(inset.id);
            }
        }
        return result;
    }

    /// Whether the view of the latents is in front of that of a video model, where the two overlap.
    [[nodiscard]] bool latentsInFront() const {
        const std::lock_guard lock{mutex_};
        const auto of = [&](const std::string& id) {
            const auto found = raised_.find(id);
            return found != raised_.end() ? found->second : std::uint64_t{0};
        };
        return of("latents") > of("video");
    }

    void placeInset(const std::string& id, bool open, double x, double y, double width, double height) const override {
        if (id == "machine" || id == "arm" || id == "latents" || id == "video" || id == "training" || id == "model" || id == "path" || id == "experiment" || id == "graph" || id == "recorder" || id == "events" || id == "links" || ((id == "realarm" || id == "bench") && realArm_ != nullptr)) {
            const std::lock_guard lock{mutex_};
            if (open) {
                asked_.erase(id); // it is open: the page did what was asked, or the user did
            }
            // The page brings a view above the others when it is unfolded or moved, and says no more of it than where it
            // is. All of them are told anew when the window changes size: those have not moved.
            const Floating& was = floating_[id];
            const bool sameSize = was.width == static_cast<float>(width) && was.height == static_cast<float>(height);
            if (open && (!was.open || (sameSize && (was.x != static_cast<float>(x) || was.y != static_cast<float>(y))))) {
                raised_[id] = ++raisings_;
            }
            floating_[id] = {.open = open,
                             .x = static_cast<float>(x),
                             .y = static_cast<float>(y),
                             .width = static_cast<float>(width),
                             .height = static_cast<float>(height)};
        }
        if ((id == "realarm" || id == "bench") && open && realArm_ != nullptr && !realArmOpened_.exchange(true)) {
            realArm_->read(); // its view opens for the first time: a person is there to see it, and nothing was sent to it before
        }
    }

    /// An armed arm is watched: it goes on only as long as the page asks and the loop turns, and as the session runs (ADR-025, point 15).
    [[nodiscard]] std::optional<window::Guarded> guarded(bool watched) const override {
        ArmedArm* const armed = realArm_ != nullptr ? realArm_->moves() : nullptr;
        if (armed == nullptr) {
            return std::nullopt;
        }
        if (watched) {
            realArm_->lookAfterStop();
        }
        const ArmedShown now = armed->shown();
        constexpr std::string_view unheard = "THE PROGRAM NO LONGER ANSWERS THIS PAGE. CUT THE POWER OF THE ARM: whether it was stopped is not known.";
        if (!now.live()) {
            // A warning stays until the person says what they did.
            return now.cutPower ? std::optional{window::Guarded{.id = "realarm:cut", .label = "I have cut its power", .words = std::format("CUT THE POWER OF THE REAL ARM: that it stopped is not known.\nThe reason: {}", now.stopped), .unheard = std::string{unheard}, .key = false}}
                                : std::nullopt;
        }
        if (watched) {
            if (const Conducted state = conductor_.state(); state.over || state.paused) {
                armed->stop(state.over ? "the session is over" : "the session is paused");
            } else {
                armed->seen();
            }
        }
        return window::Guarded{.id = "realarm:stop",
                               .label = "Stop (Esc)",
                               .words = std::format("THE REAL ARM IS {}.\nThe emergency stop is its power switch, not this button.", armedInWords(now.is)),
                               .unheard = std::string{unheard}};
    }
    /// The screen of a real arm that can be moved: nothing of the session is on it.
    [[nodiscard]] std::optional<window::Bench> bench() const override {
        if (!onBench()) {
            return std::nullopt;
        }
        realArm_->lookAround();
        const RealArmShown shown = realArm_->shown();
        const Conducted state = conductor_.state();
        ArmBench now = armBench(shown, state.paused, state.over);
        window::Bench bench{.title = std::format("Real arm\n{}", shown.port),
                            .state = std::move(now.state),
                            .tone = now.alert ? "alert" : now.live ? "live" : "quiet",
                            .step = now.step,
                            .told = std::move(now.told),
                            .figures = std::move(now.axes),
                            .unit = "mm",
                            .place = std::move(now.place),
                            .way = std::move(now.way),
                            .made = std::move(now.made),
                            .part = now.part,
                            .each = std::move(now.each),
                            .foot = "Not armed. The emergency stop is the power switch of the arm.",
                            .more = "Everything it said, and what was sent to it",
                            .drawn = "bench"};
        if (shown.camera || !now.moves.empty()) { // with a camera its place is kept from the start: the image does not shrink at the first move
            bench.heads = {"Length of the last moves, in mm", "Asked", "Arm", "At the card", "Camera", "Difference"};
            for (const auto& line : now.moves) {
                bench.table.emplace_back(line.begin(), line.end());
            }
        }
        bench.steps.assign(ArmBench::steps.begin(), ArmBench::steps.end());
        if (shown.fromList) {
            bench.steps.front() = "Connect";
        }
        for (ArmBenchControl& control : now.controls) {
            bench.controls.push_back({.id = std::move(control.id), .place = std::move(control.place), .label = std::move(control.label), .enabled = control.enabled, .check = control.check, .ticked = control.ticked, .value = std::move(control.value), .number = control.number, .held = control.held});
            for (auto& [value, words] : control.choices) {
                bench.controls.back().choices.push_back({.value = std::move(value), .label = std::move(words)});
            }
        }
        DeviceDrawing drawn = benchDrawing(drawnIn("bench", {0.0F, 0.0F, 820.0F, 480.0F}), shown).drawing;
        for (Caption& caption : drawn.captions) {
            bench.captions.push_back(told(std::move(caption)));
        }
        for (auto& [label, value] : drawn.rows) {
            bench.rows.push_back({std::move(label), std::move(value), true});
        }
        return bench;
    }
    void turned() const override {
        if (realArm_ != nullptr && realArm_->moves() != nullptr) {
            realArm_->moves()->turned();
        }
    }

    [[nodiscard]] std::vector<window::Control> controls() const override {
        if (onBench()) {
            return {}; // the screen of the arm has its own, and nothing of the session is done from it
        }
        const Conducted state = conductor_.state();
        std::vector<window::Control> result{
            {.id = "run", .label = state.paused ? "Run" : "Pause", .enabled = !state.over},
            {.id = "step", .label = "One step", .enabled = state.paused && !state.over},
            {.id = "restart", .label = "Start again"},
        };
        window::Control model{.id = "model", .label = "Model", .value = std::string{toString(state.kind)}};
        for (const ModelKind kind : conductor_.offered()) {
            model.choices.push_back({.value = std::string{toString(kind)}, .label = std::string{labelOf(kind)}});
        }
        result.push_back(std::move(model));
        {
            // A predictor that learns nothing, run on the same frames beside the model.
            const std::optional<ModelKind> with = conductor_.comparedWith();
            window::Control compared{.id = "compare", .label = "Compared with", .choices = {{.value = "", .label = "nothing"}}, .value = with ? std::string{toString(*with)} : std::string{}};
            for (const ModelKind kind : conductor_.comparable()) {
                compared.choices.push_back({.value = std::string{toString(kind)}, .label = std::string{labelOf(kind)}});
            }
            result.push_back(std::move(compared));
        }
        // A device is taken out into a window of its own, or brought back: the source always, the arm when there is one.
        result.push_back({.id = "takeout:source", .label = isTakenOut("source") ? "Bring the source back" : "Take the source out"});
        if (state.arm) {
            result.push_back({.id = "takeout:arm", .label = isTakenOut("arm") ? "Bring the arm back" : "Take the arm out"});
            if (floatingAt("arm").open || isTakenOut("arm")) {
                // From where it is looked at, in its panel or in its window.
                window::Control eye{.id = "arm:eye", .label = "The arm seen", .value = std::string{nameOf(armEye())}};
                for (const auto& [name, label, from] : armEyes) {
                    eye.choices.push_back({.value = std::string{name}, .label = std::string{label}});
                }
                result.push_back(std::move(eye));
            }
        }
        if (realArm_ != nullptr) {
            const bool reading = realArm_->shown().reading;
            result.push_back({.id = "takeout:realarm", .label = isTakenOut("realarm") ? "Bring the real arm back" : "Take the real arm out"});
            if (floatingAt("realarm").open || isTakenOut("realarm")) {
                result.push_back({.id = "realarm:read", .label = reading ? "The real arm is being read" : "Read the real arm again", .enabled = !reading});
            }
            if (realArm_->moves() != nullptr) {
                result.push_back({.id = "realarm:bench", .label = "Show the screen of the real arm"});
            }
        }
        if (conductor_.hasVideo() && floatingAt("video").open) {
            result.push_back({.id = "video:score", .label = conductor_.video()->scoring ? "Video model: stop scoring" : "Video model: score its predictions"});
        }
        if (conductor_.canRecord() && state.recorder) {
            // A recording is started from the next frame and ended when it is asked, the session running.
            const bool writing = state.recorder->is == RecorderIs::Writing;
            result.push_back({.id = "record", .label = writing ? "End the recording" : "Record from here", .enabled = writing || !state.over});
        }
        if (state.recorder) {
            result.push_back({.id = "takeout:recorder", .label = isTakenOut("recorder") ? "Bring the recorder back" : "Take the recorder out"});
        }
        if (floatingAt("experiment").open) {
            // An experiment file of the folder the window was given.
            if (const Options assembled = conductor_.assembled(); !assembled.experiments.empty()) {
                if (const FilesOffered files = filesOffered(assembled.experiments, ".wbexp"); !files.names.empty()) {
                    window::Control open{.id = "experiment:open", .label = labelledWithCount("Open the experiment", files), .choices = {{.value = "", .label = "none opened"}}};
                    {
                        const std::lock_guard lock{mutex_};
                        open.value = experimentOpened_ && std::ranges::contains(files.names, experimentOpened_->file.filename().string()) ? experimentOpened_->file.filename().string() : std::string{};
                    }
                    for (const std::string& name : files.names) {
                        open.choices.push_back({.value = name, .label = name});
                    }
                    result.push_back(std::move(open));
                }
            }
        }
        if (floatingAt("experiment").open || floatingAt("graph").open) {
            // What can be changed of the experiment from here: each choice is one the command line takes. With the graph alone,
            // those its places stand for.
            for (ExperimentChoice& choice : experimentChoices(conductor_.assembled())) {
                if (!choiceIsShown(choice.id)) {
                    continue;
                }
                window::Control control{.id = "experiment:" + choice.id, .label = std::move(choice.label), .value = std::move(choice.value)};
                for (auto& [value, words] : choice.answers) {
                    control.choices.push_back({.value = std::move(value), .label = std::move(words)});
                }
                result.push_back(std::move(control));
            }
        }
        if (floatingAt("model").open || floatingAt("graph").open) {
            // Each brick of the learned model can be put on another backend: the session then starts again.
            if (const auto placed = conductor_.bricksPlaced()) {
                for (ExperimentChoice& choice : brickChoices(*placed)) {
                    window::Control control{.id = "model:" + choice.id, .label = std::move(choice.label), .value = std::move(choice.value)};
                    for (auto& [value, words] : choice.answers) {
                        control.choices.push_back({.value = std::move(value), .label = std::move(words)});
                    }
                    result.push_back(std::move(control));
                }
            }
        }
        if (floatingAt("graph").open || floatingAt("experiment").open) {
            // What was changed from the window is undone from it, once something was.
            if (const Conductor::Changes changes = conductor_.changes(); changes.toUndo + changes.toRedo != 0) {
                result.push_back({.id = "undo", .label = "Undo", .enabled = changes.toUndo != 0});
                result.push_back({.id = "redo", .label = "Redo", .enabled = changes.toRedo != 0});
            }
        }
        if (floatingAt("path").open) {
            // The path is walked from the panel of the session, or by pressing one of its stations.
            const std::size_t at = pathAt();
            result.push_back({.id = "path:back", .label = "Path: back", .enabled = at > 0});
            result.push_back({.id = "path:next",
                              .label = at + 1 < pathStations ? std::format("Path: next ({} of {})", at + 2, pathStations) : std::string{"Path: at its end"},
                              .enabled = at + 1 < pathStations});
            // What the station names elsewhere in the window is opened from here, when the session has it and it is closed.
            if (const std::vector<std::string> closed = namedAndClosed(at); !closed.empty()) {
                std::string names;
                for (std::size_t i = 0; i < closed.size(); ++i) {
                    names += (i == 0 ? "" : i + 1 == closed.size() ? " and " : ", ") + titleOf(closed[i]);
                }
                result.push_back({.id = "path:show", .label = std::format("Path: open {}", names)});
            }
        }
        if (run_ != nullptr && floatingAt("events").open) {
            const RunMoment moment = runMoment();
            result.push_back({.id = "events:back", .label = "Run: step before", .enabled = moment.step > 0});
            result.push_back({.id = "events:next", .label = "Run: next step", .enabled = moment.step + 1 < run_->steps.size()});
            result.push_back({.id = "events:longest", .label = "Run: the longest step", .enabled = moment.step != run_->longest || moment.within});
            result.push_back({.id = "events:play", .label = moment.within ? "Run: stop" : "Run: play it slowly"});
        }
        if (!saveTo_.empty()) {
            // The session as it stands, up to the frame it has reached, saved as an experiment the command line runs again.
            std::string label{"Save the experiment"};
            {
                const std::lock_guard lock{mutex_};
                if (!saved_.empty()) {
                    label = std::format("Saved as {}: save again", saved_.back().filename().string());
                }
            }
            result.push_back({.id = "experiment:save", .label = std::move(label), .enabled = state.steps != 0});
        }
        if (training_ != nullptr) {
            const TrainingWatched watched = training_->watched();
            const TrainingWatched::State training = watched.state;
            const bool runs = training == TrainingWatched::State::Reading || training == TrainingWatched::State::Training;
            // A training asked to stop does so after what it is doing: until then the button says so and does nothing.
            result.push_back({.id = "training",
                              .label = watched.stopAsked ? "Stopping the training"
                                       : runs            ? "Stop the training"
                                                         : training == TrainingWatched::State::Waiting ? "Start the training" : "Train again",
                              .enabled = !watched.stopAsked});
            // The weights a training wrote can be put in the session: it then starts again with them.
            if (watched.outputWritten) {
                result.push_back({.id = "training:use", .label = "Use the trained weights in the session"});
            }
            // The candidates a training kept as files can each be put in the session, while it still runs.
            // The one last put stays the learned model of the session, whatever model runs, until other weights are put.
            window::Control candidate{.id = "training:candidate", .label = "Candidate as the learned model", .value = {}};
            for (const CandidateWatched& kept : watched.candidates) {
                if (kept.file.empty()) {
                    continue;
                }
                candidate.choices.push_back({.value = std::to_string(kept.step),
                                             .label = std::format("step {}: {:.6f}{}", kept.step, kept.error,
                                                                  kept.offsetMetres ? std::format(", {:.3f} mm in the loop", *kept.offsetMetres * 1e3) : std::string{})});
            }
            if (!candidate.choices.empty()) {
                // The first answer is none of them: a choice shows one of its answers, and none is in force until one is put.
                candidate.choices.insert(candidate.choices.begin(), {.value = "", .label = std::format("none: choose among {} kept", candidate.choices.size())});
                {
                    const std::lock_guard lock{mutex_};
                    candidate.value = candidateInSession_;
                }
                result.push_back(std::move(candidate));
            }
        }
        return result;
    }

    [[nodiscard]] std::expected<void, std::string> act(const std::string& id, const std::string& value) const override {
        const auto told = [](const Result<void>& done) -> std::expected<void, std::string> {
            if (!done) {
                return std::unexpected(done.error().message);
            }
            return {};
        };
        if (id.starts_with("realarm:") && id != "realarm:read") {
            return told(actOnTheReal(id, value));
        }
        if (realArm_ != nullptr && realArm_->shown().live()) {
            return std::unexpected("the real arm is armed: it is stopped first");
        }
        if (id != "realarm:read" && onBench()) {
            // Such as one that was on its way when the screen of the arm was shown: its controls are gone, and it is not done unseen.
            return std::unexpected("the screen of the real arm is shown: nothing of the session is done from it");
        }
        if (id == "run") {
            conductor_.pause(!conductor_.state().paused);
            return {};
        }
        if (id == "step") {
            conductor_.stepOnce();
            return {};
        }
        if (id == "restart") {
            return told(conductor_.restart());
        }
        if (id == "takeout:source" || (id == "takeout:arm" && conductor_.state().arm) || (id == "takeout:recorder" && conductor_.state().recorder) || (id == "takeout:realarm" && realArm_ != nullptr)) {
            const std::string device = id.substr(std::string_view{"takeout:"}.size());
            const std::lock_guard lock{mutex_};
            if (!takenOut_.erase(device)) {
                takenOut_.insert(device);
            }
            return {};
        }
        if (id == "realarm:read" && realArm_ != nullptr && (onBench() || floatingAt("realarm").open || isTakenOut("realarm"))) {
            return realArm_->read() ? std::expected<void, std::string>{} : std::unexpected("the real arm is being read or is armed: it is not asked twice at once");
        }
        if (id == "record" && conductor_.canRecord()) {
            const std::optional<RecorderShown> recorder = conductor_.state().recorder;
            if (recorder && recorder->is == RecorderIs::Writing) {
                return told(conductor_.endRecording());
            }
            const auto started = conductor_.startRecording();
            return started ? std::expected<void, std::string>{} : std::unexpected(started.error().message);
        }
        if (id == "video:score" && conductor_.hasVideo() && floatingAt("video").open) {
            conductor_.scoreVideo(!conductor_.video()->scoring);
            return {};
        }
        if (id == "arm:eye" && conductor_.state().arm) {
            const auto chosen = std::ranges::find(armEyes, std::string_view{value}, &ArmEyeOffered::name);
            if (chosen == armEyes.end()) {
                return std::unexpected(std::format("'{}' is nowhere to look at the arm from", value));
            }
            const std::lock_guard lock{mutex_};
            armEye_ = chosen->from;
            return {};
        }
        if (id == "training" && training_ != nullptr) {
            const TrainingWatched::State training = training_->watched().state;
            if (training == TrainingWatched::State::Reading || training == TrainingWatched::State::Training) {
                // The window does not wait for it: a training that reads or measures finishes that first.
                training_->askToStop();
            } else {
                training_->start();
            }
            return {};
        }
        if (id == "experiment:open" && floatingAt("experiment").open) {
            const std::filesystem::path folder = conductor_.assembled().experiments;
            if (value.empty() || folder.empty() || !std::ranges::contains(filesOffered(folder, ".wbexp").names, value)) {
                return std::unexpected(std::format("'{}' is not an experiment that is offered", value));
            }
            const auto read = openExperiment(folder / value);
            if (!read) {
                return std::unexpected(read.error().message);
            }
            const auto opened = told(conductor_.open(read->options));
            if (opened) {
                const std::lock_guard lock{mutex_};
                experimentOpened_ = ExperimentOpened{.file = folder / value, .arguments = experimentArguments(read->options), .saved = read->experiment.measured};
                candidateInSession_.clear(); // the weights of the session are those the file names
                if (!read->options.robot) {
                    takenOut_.erase("arm");
                }
            }
            return opened;
        }
        if (id.starts_with("experiment:") && id != "experiment:save" && choiceIsShown(std::string_view{id}.substr(std::string_view{"experiment:"}.size()))) {
            // The options as they would be once the choice is made; the conductor then takes them, or says why not.
            const auto options = chosenIn(conductor_.assembled(), std::string_view{id}.substr(std::string_view{"experiment:"}.size()), value);
            if (!options) {
                return std::unexpected(options.error().message);
            }
            const auto assembled = told(conductor_.assemble(*options));
            if (assembled) {
                const std::lock_guard lock{mutex_};
                if (!options->robot) {
                    takenOut_.erase("arm"); // an arm that is no longer there has no window of its own
                }
                if (id == "experiment:weights") {
                    candidateInSession_.clear(); // the learned model of the session is this file now
                }
            }
            return assembled;
        }
        if (id.starts_with("model:") && (floatingAt("model").open || floatingAt("graph").open)) {
            if (const auto placed = conductor_.bricksPlaced()) {
                const auto options = placedIn(conductor_.assembled(), *placed, std::string_view{id}.substr(std::string_view{"model:"}.size()), value);
                if (!options) {
                    return std::unexpected(options.error().message);
                }
                return told(conductor_.assemble(*options));
            }
        }
        if ((id == "undo" || id == "redo") && (floatingAt("graph").open || floatingAt("experiment").open)) {
            const auto done = told(id == "undo" ? conductor_.undo() : conductor_.redo());
            if (done) {
                // The candidate in force is the one whose weights the session has now, when it has one's.
                const Options now = conductor_.assembled();
                std::string candidate;
                if (training_ != nullptr) {
                    for (const CandidateWatched& kept : training_->watched().candidates) {
                        if (!kept.file.empty() && kept.file == now.weights) {
                            candidate = std::to_string(kept.step);
                        }
                    }
                }
                const std::lock_guard lock{mutex_};
                candidateInSession_ = std::move(candidate);
                if (!now.robot) {
                    takenOut_.erase("arm");
                }
            }
            return done;
        }
        if (id == "path:show" && floatingAt("path").open) {
            const std::vector<std::string> closed = namedAndClosed(pathAt());
            if (closed.empty()) {
                return std::unexpected(std::format("the session has no control '{}'", id));
            }
            const std::lock_guard lock{mutex_};
            asked_.insert(closed.begin(), closed.end());
            return {};
        }
        // A control that is not described is not acted on: the path is walked only while it is open.
        if ((id == "path:back" || id == "path:next") && floatingAt("path").open) {
            const std::lock_guard lock{mutex_};
            if (id == "path:back" && pathAt_ > 0) {
                --pathAt_;
            } else if (id == "path:next" && pathAt_ + 1 < pathStations) {
                ++pathAt_;
            }
            return {};
        }
        if (id.starts_with("events:") && run_ != nullptr && floatingAt("events").open) {
            const RunMoment moment = runMoment();
            const std::size_t last = run_->steps.size() - 1;
            const std::lock_guard lock{mutex_};
            if (id == "events:play") {
                if (moment.within) {
                    runPlayed_.reset(); // the step it had reached stays, whole
                    runStep_ = moment.step;
                } else {
                    // From the step shown; from the first when the last one is.
                    runStep_ = moment.step == last ? 0 : moment.step;
                    runPlayed_ = std::chrono::steady_clock::now();
                }
                return {};
            }
            if (id == "events:back" || id == "events:next" || id == "events:longest") {
                runPlayed_.reset();
                runStep_ = id == "events:longest" ? run_->longest : id == "events:back" ? moment.step - std::min<std::size_t>(moment.step, 1) : std::min(moment.step + 1, last);
                return {};
            }
            return std::unexpected(std::format("the session has no control '{}'", id));
        }
        if (id == "experiment:save" && !saveTo_.empty()) {
            std::uint64_t start = 0;
            const auto experiment = conductor_.experimentNow(&start);
            if (!experiment) {
                return std::unexpected(experiment.error().message);
            }
            const auto file = saveExperimentNumbered(saveTo_, *experiment);
            if (!file) {
                return std::unexpected(file.error().message);
            }
            const std::lock_guard lock{mutex_};
            saved_.push_back(*file);
            lastSaved_ = {.file = *file, .frames = experiment->measured ? experiment->measured->frames : 0, .start = start};
            return {};
        }
        if (id == "training:use" && training_ != nullptr) {
            const TrainingWatched watched = training_->watched();
            if (!watched.outputWritten) {
                return std::unexpected(std::string{"the training has written no weights"});
            }
            const auto put = told(conductor_.restartWith(watched.output));
            if (put) {
                const std::lock_guard lock{mutex_};
                candidateInSession_.clear(); // what is in the session is what the training wrote, not a candidate
            }
            return put;
        }
        if (id == "training:candidate" && training_ != nullptr) {
            const TrainingWatched watched = training_->watched();
            const auto kept = std::ranges::find_if(watched.candidates, [&](const CandidateWatched& candidate) {
                return !candidate.file.empty() && std::to_string(candidate.step) == value;
            });
            if (kept == watched.candidates.end()) {
                return std::unexpected(value.empty() ? std::string{"choose one of the candidates the training kept"}
                                                     : std::format("the training kept no candidate of step '{}'", value));
            }
            const auto put = told(conductor_.restartWith(kept->file));
            if (put) {
                const std::lock_guard lock{mutex_};
                candidateInSession_ = value;
            }
            return put;
        }
        if (id == "compare") {
            if (value.empty()) {
                return told(conductor_.compareWith(std::nullopt));
            }
            for (const ModelKind kind : conductor_.comparable()) {
                if (value == toString(kind)) {
                    return told(conductor_.compareWith(kind));
                }
            }
            return std::unexpected(std::format("this session cannot be compared with '{}'", value));
        }
        if (id == "model") {
            for (const ModelKind kind : conductor_.offered()) {
                if (value == toString(kind)) {
                    return told(conductor_.restart(kind));
                }
            }
            return std::unexpected(std::format("'{}' is not a model this session offers", value));
        }
        return std::unexpected(std::format("the session has no control '{}'", id));
    }

    [[nodiscard]] std::vector<window::Chart> charts() const override {
        const Conducted state = conductor_.state();
        window::Chart chart{.title = "Error of each step",
                            .top = "-",
                            .bottom = "0",
                            .span = std::format("the last {} steps scored, of {} kept at most", state.errors.size(), Conductor::errorsKept)};
        if (state.compared && !state.compared->modelErrors.empty()) {
            // Two lines on one scale, over the frames both had predicted: a point of one is under the other's for the same frame.
            const Compared& both = *state.compared;
            const float largest = std::max(std::ranges::max(both.modelErrors), std::ranges::max(both.otherErrors));
            chart.top = std::format("{:.6f} (mean squared, the largest shown)", static_cast<double>(largest));
            chart.span = std::format("the last {} frames both had predicted, of {} kept at most", both.modelErrors.size(), Conductor::errorsKept);
            chart.names = std::format("blue: {}; amber: {}", state.model, both.name);
            const auto scaled = [&](float error) { return largest > 0.0F ? error / largest : 0.0F; };
            std::ranges::transform(both.modelErrors, std::back_inserter(chart.points), scaled);
            std::ranges::transform(both.otherErrors, std::back_inserter(chart.against), scaled);
        } else if (!state.errors.empty()) {
            // The scale is the largest error kept: the page joins points, it does not scale them.
            const float largest = std::ranges::max(state.errors);
            chart.top = std::format("{:.6f} (mean squared, the largest shown)", static_cast<double>(largest));
            for (const float error : state.errors) {
                chart.points.push_back(largest > 0.0F ? error / largest : 0.0F);
            }
        }
        return {chart};
    }

    [[nodiscard]] std::string places(const std::string& which) const override { return places_.of(which); }
    [[nodiscard]] bool keepPlaces(const std::string& which, const std::string& text) const override {
        return places_.keep(which, text).has_value();
    }

    [[nodiscard]] std::expected<std::vector<window::Format>, std::string> formats() const override {
        const auto formats = conductor_.card()->exportFormats();
        if (!formats) {
            return std::unexpected(formats.error().message);
        }
        std::vector<window::Format> result;
        for (const auto& format : *formats) {
            result.push_back({.fourcc = format.fourcc, .modifier = format.modifier});
        }
        return result;
    }

    [[nodiscard]] std::expected<window::Image, std::string> probe(window::Format format, std::uint32_t& centre) const override {
        centre = 0xFF808080U; // what the kernel draws for one half
        return out("a probe", conductor_.probe({.fourcc = format.fourcc, .modifier = format.modifier}));
    }

    /// The pointer pressed on the scene: on a square of the view of the latents it picks that patch,
    /// on an image the patch under it; pressed again on the patch picked it lets it go. Only a
    /// learned model has patches to pick, and only while its latents are followed.
    void point(const window::View& view, double x, double y) const override {
        if (view.empty() && onBench()) {
            return; // the session is not under it
        }
        if (!view.empty() && view != "source") {
            return;
        }
        const auto shown = conductor_.latents();
        Area scene;
        {
            const std::lock_guard lock{mutex_};
            const auto found = sceneDrawn_.find(view);
            if (found == sceneDrawn_.end()) {
                return;
            }
            scene = found->second;
        }
        // A station of the path that is pressed is the one explained.
        if (const Floating floating = floatingAt("path"); view.empty() && floating.open) {
            const Area where = floatingPlace(floating, pathCorner(scene.width, scene.height), scene.width, scene.height);
            const float atX = static_cast<float>(x) * scene.width;
            const float atY = static_cast<float>(y) * scene.height;
            if (atX >= where.x && atX < where.x + where.width && atY >= where.y && atY < where.y + where.height) {
                if (const auto station = stationAt(where, atX, atY); station) {
                    const std::lock_guard lock{mutex_};
                    pathAt_ = *station;
                }
                return; // on the path: what is under it is not pointed at
            }
        }
        // A bar of the run told again is the step laid out under them.
        if (const Floating floating = floatingAt("events"); view.empty() && run_ != nullptr && floating.open) {
            const Area where = floatingPlace(floating, runCorner(scene.width, scene.height), scene.width, scene.height);
            const float atX = static_cast<float>(x) * scene.width;
            const float atY = static_cast<float>(y) * scene.height;
            if (atX >= where.x && atX < where.x + where.width && atY >= where.y && atY < where.y + where.height) {
                if (const auto step = stepAt(where, *run_, atX, atY); step) {
                    const std::lock_guard lock{mutex_};
                    runPlayed_.reset();
                    runStep_ = *step;
                }
                return;
            }
        }
        // A place of the graph is joined, or taken away, by the control it stands for.
        if (const Floating floating = floatingAt("graph"); view.empty() && floating.open) {
            const Area where = floatingPlace(floating, graphCorner(scene.width, scene.height), scene.width, scene.height);
            const float atX = static_cast<float>(x) * scene.width;
            const float atY = static_cast<float>(y) * scene.height;
            if (atX >= where.x && atX < where.x + where.width && atY >= where.y && atY < where.y + where.height) {
                const auto place = graphPlaceAt(graphPlaces(where, graphOffered()), atX, atY);
                if (place && place->answers()) {
                    const Result<std::string> value = place->offer.value == firstFile ? graphFileToJoin(conductor_.assembled()) : Result<std::string>{place->offer.value};
                    const auto done = value ? act(place->offer.control, place->offer.joined ? std::string{} : *value) : std::unexpected(value.error().message);
                    const std::lock_guard lock{mutex_};
                    graphRefused_ = done ? std::string{} : done.error();
                }
                return;
            }
        }
        const float px = static_cast<float>(x) * scene.width;
        const float py = static_cast<float>(y) * scene.height;
        // So it is with the blocks of a video model: a square of its view, or what is under the pointer in an image.
        if (const auto video = floatingAt("video").open ? conductor_.video() : std::nullopt; video) {
            std::optional<std::size_t> block;
            const bool underLatents = [&] {
                const Floating floating = floatingAt("latents");
                if (!view.empty() || !floating.open || !shown) {
                    return false;
                }
                const Area where = floatingPlace(floating, videoCorner(scene.width, scene.height), scene.width, scene.height);
                return px >= where.x && px < where.x + where.width && py >= where.y && py < where.y + where.height;
            }();
            if (view.empty() && !(underLatents && latentsInFront())) {
                const Area where = floatingPlace(floatingAt("video"), videoCorner(scene.width, scene.height), scene.width, scene.height);
                if (px >= where.x && px < where.x + where.width && py >= where.y && py < where.y + where.height) {
                    block = blockAt(where, *video, px, py);
                    if (block) {
                        conductor_.pickBlock(video->picked == block ? std::nullopt : block);
                    }
                    return; // on the view: what is under it is not pointed at
                }
            }
            const FrameGeometry geometry = conductor_.with().stream.geometry;
            if (const auto pointed = ShownSession::pointedAt(viewOf(view, view.empty() && isTakenOut("source")), geometry, static_cast<std::uint32_t>(scene.width),
                                                             static_cast<std::uint32_t>(scene.height), static_cast<std::uint32_t>(px), static_cast<std::uint32_t>(py));
                pointed && video->fitted && !underLatents) {
                block = blockOfPixel(geometry, video->across, pointed->column, pointed->row);
                conductor_.pickBlock(video->picked == block ? std::nullopt : block);
            }
        }
        if (!shown || !shown->fitted || shown->across == 0 || shown->patch == 0) {
            return;
        }
        std::optional<std::size_t> patch;
        if (const Floating floating = floatingAt("latents"); view.empty() && floating.open) {
            const Area where = floatingPlace(floating, {0.5F * scene.width - 8.0F, 8.0F, 0.5F * scene.width, 0.42F * scene.height}, scene.width, scene.height);
            if (px >= where.x && px < where.x + where.width && py >= where.y && py < where.y + where.height) {
                patch = patchAt(where, *shown, px, py);
                if (!patch) {
                    return; // on the view, and on none of its squares
                }
            }
        }
        if (!patch) {
            const auto pointed = ShownSession::pointedAt(viewOf(view, view.empty() && isTakenOut("source")), conductor_.with().stream.geometry,
                                                         static_cast<std::uint32_t>(scene.width), static_cast<std::uint32_t>(scene.height),
                                                         static_cast<std::uint32_t>(px), static_cast<std::uint32_t>(py));
            if (!pointed) {
                return;
            }
            patch = (pointed->row / shown->patch) * shown->across + pointed->column / shown->patch;
        }
        conductor_.pickPatch(shown->picked == patch ? std::nullopt : patch);
    }

    /// The image of the camera that watches the real arm, held by the card that draws, and where it goes. It is brought there once.
    struct Watched {
        std::optional<compute::Tensor> image;
        std::vector<VulkanBackend::Tile> tiles;
    };
    /// Which has the first window for itself with its arm: nothing of the session is then drawn under it. `into` holds what the tiles point to.
    void watchedImage(const window::View& view, std::uint32_t width, std::uint32_t height, const std::optional<RealArmShown>& arm, Watched& into) const {
        if (!arm || !arm->camera || !arm->camera->image) {
            return;
        }
        const CardImage& image = *arm->camera->image;
        const Floating floating = floatingAt("bench");
        const Area where = floating.width > 0.0F ? floatingPlace(floating, whole(width, height), static_cast<float>(width), static_cast<float>(height)) : whole(width, height);
        const std::optional<Area> place = benchDrawing(where, *arm).image;
        if (!view.empty() || !place || place->x < 0.0F || place->y < 0.0F || place->x + place->width > static_cast<float>(width) || place->y + place->height > static_cast<float>(height)) {
            return;
        }
        const auto card = conductor_.card();
        const std::lock_guard lock{watchedMutex_};
        if (watchedNumber_ != image.number || watchedBy_ != card) {
            auto readable = compute::Tensor::fromFloats({image.geometry.height, image.geometry.width}, image.greys);
            auto placed = readable ? card->place(std::move(*readable)) : std::move(readable);
            if (!placed) {
                return;
            }
            watchedImage_ = std::move(*placed);
            watchedNumber_ = image.number;
            watchedBy_ = card;
        }
        into.image = watchedImage_;
        into.tiles.push_back({.shown = &*into.image,
                              .layout = {.columns = image.geometry.width, .rows = image.geometry.height},
                              .x = static_cast<std::uint32_t>(place->x),
                              .y = static_cast<std::uint32_t>(place->y),
                              .width = static_cast<std::uint32_t>(place->width),
                              .height = static_cast<std::uint32_t>(place->height)});
    }
    /// What the screen of the real arm draws: what its camera sees, or the arm in its box when it has none.
    [[nodiscard]] static CardsDrawing benchDrawing(Area where, const RealArmShown& arm) {
        if (!arm.camera) {
            return {.drawing = drawArmBench(where, arm), .image = {}};
        }
        CardsDrawing drawn = drawCards(where, *arm.camera);
        drawn.drawing.rows = realArmRows(arm);
        return drawn;
    }
    /// The real arm as it is now, when the first window is its screen: one image is drawn from one state of it.
    [[nodiscard]] std::optional<RealArmShown> armOf(const window::View& view) const { return view.empty() && onBench() ? std::optional{realArm_->shown()} : std::nullopt; }

    [[nodiscard]] std::expected<window::Image, std::string> draw(const window::View& view, std::uint32_t width, std::uint32_t height,
                                                                 window::Format format) const override {
        const auto arm = armOf(view);
        const auto over = shapesOver(view, width, height, arm);
        Watched watched;
        watchedImage(view, width, height, arm, watched);
        const View drawn = arm ? View::Nothing : viewOf(view, view.empty() && isTakenOut("source")); // nothing of the session under the screen of an arm, whether its camera can be shown or not
        return out(view, conductor_.handOver(drawn, width, height, {.fourcc = format.fourcc, .modifier = format.modifier}, over, watched.tiles));
    }

    void release(std::uint64_t ticket) const override {
        std::optional<Handed> handed;
        {
            const std::lock_guard lock{mutex_};
            if (const auto found = out_.find(ticket); found != out_.end()) {
                handed = std::move(found->second.second);
                out_.erase(found);
            }
        }
        if (handed) {
            handed->by->releaseImage(handed->image.ticket);
        }
    }

    [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> drawToHost(const window::View& view, std::uint32_t width,
                                                                                 std::uint32_t height) const override {
        const auto arm = armOf(view);
        const auto over = shapesOver(view, width, height, arm);
        Watched watched;
        watchedImage(view, width, height, arm, watched);
        const View drawn = arm ? View::Nothing : viewOf(view, view.empty() && isTakenOut("source")); // nothing of the session under the screen of an arm, whether its camera can be shown or not
        auto pixels = conductor_.pixels(drawn, width, height, over, watched.tiles);
        if (!pixels) {
            return std::unexpected(pixels.error().message);
        }
        return std::move(*pixels);
    }

    [[nodiscard]] std::uint64_t bytesBroughtBack() const override { return conductor_.bytesBroughtBackToDraw(); }

    /// The experiments saved from the window so far.
    [[nodiscard]] std::vector<std::filesystem::path> saved() const {
        const std::lock_guard lock{mutex_};
        return saved_;
    }

private:
    /// The images a view of the window is made of: the source alone in its own window, no image in
    /// the window of the arm, and the session in the first window, without its source when that
    /// was taken out.
    static View viewOf(const window::View& view, bool sourceOut) {
        return view == "source" ? View::Source : view == "arm" || view == "recorder" || view == "realarm" ? View::Nothing : sourceOut ? View::SessionWithoutSource : View::Session;
    }

    static Area whole(std::uint32_t width, std::uint32_t height) { return {0.0F, 0.0F, static_cast<float>(width), static_cast<float>(height)}; }

    [[nodiscard]] bool isTakenOut(const std::string& device) const {
        const std::lock_guard lock{mutex_};
        return takenOut_.contains(device);
    }

    /// Whether the session runs: what a link of a device that was taken out shows by its dots.
    [[nodiscard]] bool runs() const {
        const Conducted state = conductor_.state();
        return !state.paused && !state.over && state.stopped.empty();
    }

    [[nodiscard]] double seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - opened_).count(); }

    /// What stands for the source where its image was: its link goes to the image beside it, the prediction.
    [[nodiscard]] DeviceDrawing sourceTakenOut(Area place) const {
        return drawTakenOut(place, "the source", runs() ? "its frames still enter the session" : "the session takes no frame now",
                            place.x + place.width + static_cast<float>(ShownSession::gap), runs(), seconds());
    }

    /// What stands for the arm in its panel: its link goes to the edge of the panel, towards the session.
    [[nodiscard]] DeviceDrawing armTakenOut(Area place) const {
        return drawTakenOut(place, "the arm", runs() ? "the session still commands it" : "the session commands nothing now", place.x + 8.0F, runs(),
                            seconds(), true);
    }

    /// What stands for the real arm in its panel. No link of the session goes to it.
    [[nodiscard]] static std::string noteOf(const RealArmShown& arm) { return !arm.armed ? std::string{"real: read, not moved, not armed"} : std::format("real: {}", armedInWords(arm.armed->is)); }
    /// Whether the first window is the screen of the real arm.
    [[nodiscard]] bool onBench() const {
        const std::lock_guard lock{mutex_};
        return bench_;
    }
    [[nodiscard]] Result<void> actOnTheReal(const std::string& id, const std::string& value) const {
        ArmedArm* const armed = realArm_ != nullptr ? realArm_->moves() : nullptr;
        if (armed == nullptr) {
            return fail(ErrorCode::InvalidArgument, "no program that moves the real arm was named: it cannot be armed");
        }
        if (id == "realarm:stop") { // wherever its view is
            armed->stop("a person pressed the stop of the window");
            return {};
        }
        if (id == "realarm:cut") {
            armed->powerCut();
            return {};
        }
        if (id == "realarm:bench" || id == "realarm:session") {
            const ArmedShown now = armed->shown();
            if (id == "realarm:session" && (now.live() || now.cutPower)) {
                return fail(ErrorCode::InvalidArgument, now.live() ? "the real arm is armed: it is stopped first" : "that the arm stopped is not known: its power is cut first");
            }
            const std::lock_guard lock{mutex_};
            bench_ = id == "realarm:bench";
            return {};
        }
        if (!onBench()) {
            return fail(ErrorCode::InvalidArgument, "a real arm is armed and moved from its own screen: it is shown first");
        }
        if (id == "realarm:connect") {
            const auto chosen = realArm_->connect();
            if (!chosen) {
                return std::unexpected(chosen.error());
            }
            static_cast<void>(places_.keep(chosenDevices, lineOf(*chosen))); // what cannot be kept is chosen again the next time
            realArm_->read();
            return {};
        }
        if (id == "realarm:choose:again") {
            return realArm_->letGo();
        }
        if (constexpr std::string_view choose = "realarm:choose:"; id.starts_with(choose)) {
            return realArm_->choose(std::string_view{id}.substr(choose.size()), value);
        }
        if (id == "realarm:tool") {
            return realArm_->mount(value);
        }
        if (id == "realarm:card") {
            return realArm_->cardAt(value);
        }
        if (id == "realarm:arm") {
            if (const Conducted state = conductor_.state(); state.over || state.paused) {
                return fail(ErrorCode::InvalidArgument, "the arm is armed only while the session runs");
            }
            if (const RealArmShown shown = realArm_->shown(); !shown.live() && !shown.reading) {
                // Each run starts from a reading that lets it.
                if (const auto amiss = shown.last ? readingAmiss(*shown.last) : std::optional<std::string>{"it was not read since it was last armed, or never: it is read first"}; amiss) {
                    return fail(ErrorCode::InvalidArgument, *amiss);
                }
            }
            return realArm_->arm();
        }
        if (id == "realarm:guide") {
            const bool lets = value.starts_with("release ");
            std::uint64_t press = 0;
            const std::string_view number = std::string_view{value}.substr(std::min(value.size(), lets ? std::size_t{8} : std::size_t{5}));
            if (const auto [end, wrong] = std::from_chars(number.data(), number.data() + number.size(), press); (!lets && !value.starts_with("hold ")) || wrong != std::errc{} || end != number.data() + number.size()) {
                return fail(ErrorCode::InvalidArgument, "the control of the guide is held or let go");
            }
            if (lets) {
                realArm_->letGoOfGuide(press);
                return {};
            }
            return realArm_->hold(press);
        }
        constexpr std::string_view go = "realarm:go:";
        if (const RealArmShown shown = realArm_->shown(); id.starts_with(go) && shown.camera && shown.camera->measuring) {
            return fail(ErrorCode::InvalidArgument, "the camera still measures the last move: ask again");
        }
        return id.starts_with(go) ? armed->go(std::string_view{id}.substr(go.size())) : fail(ErrorCode::InvalidArgument, std::format("nothing of the real arm is named '{}'", id));
    }
    [[nodiscard]] static DeviceDrawing realArmTakenOut(Area place) { return drawTakenOut(place, "the real arm", "the session does not reach it", place.x + 0.5F * place.width, false, 0.0, true); }

    /// What stands for the recorder in its panel: its link goes to the edge of the panel, towards the session.
    [[nodiscard]] DeviceDrawing recorderTakenOut(Area place, RecorderIs is) const {
        const bool writes = is == RecorderIs::Writing && runs();
        return drawTakenOut(place, "the recorder", writes ? "the session still writes to it" : "the session writes nothing now", place.x + 8.0F, writes, seconds(), true);
    }

    /// The recorder of the session with what its storage says is left, asked once a second at most: a
    /// window draws many times between two frames. Nothing when the session is not recorded.
    [[nodiscard]] std::optional<RecorderShown> recorderNow(const Conducted& state) const {
        if (!state.recorder) {
            return std::nullopt;
        }
        RecorderShown recorder = *state.recorder;
        const auto now = std::chrono::steady_clock::now();
        const std::lock_guard lock{mutex_};
        if (!roomAsked_ || now - *roomAsked_ >= std::chrono::seconds{1}) {
            std::error_code unknown;
            // A file that is not there yet is asked of the folder it goes to.
            const std::filesystem::path folder = recorder.file.has_parent_path() ? recorder.file.parent_path() : std::filesystem::path{"."};
            const std::filesystem::space_info space = std::filesystem::space(recorder.is == RecorderIs::Waiting ? folder : recorder.file, unknown);
            room_ = unknown ? std::nullopt : std::optional{static_cast<std::uint64_t>(space.available)};
            roomAsked_ = now;
        }
        recorder.room = room_;
        return recorder;
    }

    /// Where the panel of a view that floats is, as the page last said it.
    struct Floating {
        bool open{false};
        float x{0.0F};
        float y{0.0F};
        float width{0.0F};
        float height{0.0F};
    };

    static std::vector<window::Row> told(std::vector<Explained> lines) {
        std::vector<window::Row> rows;
        rows.reserve(lines.size());
        for (Explained& line : lines) {
            rows.push_back({std::move(line.label), std::move(line.value), line.detail, std::move(line.from), std::move(line.id)});
        }
        return rows;
    }

    static window::Caption told(Caption caption) {
        return {.text = std::move(caption.text),
                .x = caption.x,
                .y = caption.y,
                .width = caption.width,
                .height = caption.height,
                .place = caption.place == CaptionPlace::Inside   ? window::CaptionPlace::Inside
                         : caption.place == CaptionPlace::Middle ? window::CaptionPlace::Middle
                         : caption.place == CaptionPlace::Told   ? window::CaptionPlace::Told
                                                                 : window::CaptionPlace::Foot};
    }

    /// Where a view that floats is drawn in a scene of `w` x `h` pixels: where its panel is, or in
    /// `corner` when its panel is not over the scene.
    [[nodiscard]] static Area floatingPlace(const Floating& floating, Area corner, float w, float h) {
        return floating.width > 0.0F ? Area{floating.x * w, floating.y * h, floating.width * w, floating.height * h} : corner;
    }

    /// The size a view that floats was last drawn at over the session, or `usual` before it was: its
    /// words are placed in that size.
    [[nodiscard]] Area drawnIn(const std::string& id, Area usual) const {
        const std::lock_guard lock{mutex_};
        const auto found = drawn_.find(id);
        return found != drawn_.end() && found->second.width > 0.0F ? found->second : usual;
    }

    /// The size the view of the arm was last drawn at over the session, or a usual one before it was.
    [[nodiscard]] Area armDrawnIn() const {
        const std::lock_guard lock{mutex_};
        return armDrawn_.width > 0.0F ? armDrawn_ : Area{0.0F, 0.0F, 620.0F, 400.0F};
    }

    /// The places the arm can be looked at from, as the window offers them.
    struct ArmEyeOffered {
        std::string_view name;
        std::string_view label;
        ArmEye from;
    };
    static constexpr std::array<ArmEyeOffered, 4> armEyes{{{"line", "its line enlarged, and from above", ArmEye::Line},
                                                           {"left", "from behind, on the left", ArmEye::Left},
                                                           {"right", "from behind, on the right", ArmEye::Right},
                                                           {"facing", "facing the image plane", ArmEye::Facing}}};
    [[nodiscard]] static std::string_view nameOf(ArmEye eye) { return std::ranges::find(armEyes, eye, &ArmEyeOffered::from)->name; }
    [[nodiscard]] ArmEye armEye() const {
        const std::lock_guard lock{mutex_};
        return armEye_;
    }

    /// Where the view of the latents, and that of a video model, are until they are placed.
    [[nodiscard]] static Area videoCorner(float width, float height) { return {0.5F * width - 8.0F, 8.0F, 0.5F * width, 0.42F * height}; }

    /// Where the graph of the session is until it is placed.
    [[nodiscard]] static Area graphCorner(float width, float height) { return {8.0F, 0.5F * height - 8.0F, 0.6F * width, 0.5F * height}; }

    /// What the graph offers of the session as it stands.
    [[nodiscard]] GraphOffers graphOffered() const {
        const Options options = conductor_.assembled();
        FilesOffered weights;
        {
            // The folder of the weights is read once a second at most: a window draws many times between two frames.
            const auto now = std::chrono::steady_clock::now();
            const std::lock_guard lock{mutex_};
            if (!weightsAsked_ || now - *weightsAsked_ >= std::chrono::seconds{1} || weightsOf_ != options.weights) {
                weights_ = weightsBeside(options.weights);
                weightsOf_ = options.weights;
                weightsAsked_ = now;
            }
            weights = weights_;
        }
        GraphOffers offers = graphOffers(options, conductor_.bricksPlaced(), conductor_.state().recorder, conductor_.canRecord(), conductor_.offered(), conductor_.comparable(), weights, trainerNow());
        const Conductor::Changes changes = conductor_.changes();
        offers.toUndo = changes.toUndo;
        offers.toRedo = changes.toRedo;
        offers.undoes = changes.undoes;
        offers.redoes = changes.redoes;
        return offers;
    }

    /// The training of the window, as the graph shows it. Nothing without one.
    [[nodiscard]] std::optional<GraphTrainer> trainerNow() const {
        if (training_ == nullptr) {
            return std::nullopt;
        }
        const TrainingWatched watched = training_->watched();
        const bool runs = watched.state == TrainingWatched::State::Reading || watched.state == TrainingWatched::State::Training;
        return GraphTrainer{.said = watched.stopAsked ? std::string{"stopping"}
                                    : watched.state == TrainingWatched::State::Training ? std::format("step {} of {}", watched.step, watched.steps)
                                    : watched.state == TrainingWatched::State::Written  ? std::string{"ended"}
                                    : watched.state == TrainingWatched::State::Stopped  ? std::string{"stopped"}
                                                                                        : std::string{toString(watched.state)},
                            .runs = runs,
                            .stopping = watched.stopAsked,
                            .recordings = watched.recordings,
                            .output = watched.output,
                            .written = watched.outputWritten};
    }

    /// The graph of the session as it is now, in an area.
    [[nodiscard]] DeviceDrawing graphDrawn(Area where, std::string_view model) const {
        const std::optional<BrickTimes> times = brickTimesNow();
        std::string refused;
        {
            const std::lock_guard lock{mutex_};
            refused = graphRefused_;
        }
        return drawGraph(where, conductor_.with(), model, graphOffered(), times ? &*times : nullptr, refused);
    }

    /// Whether a choice of the experiment can be made now: any of them with the view of the experiment, and with the
    /// graph those its places stand for.
    [[nodiscard]] bool choiceIsShown(std::string_view choice) const {
        return floatingAt("experiment").open || (floatingAt("graph").open && (choice == "source" || choice == "recording" || choice == "arm" || choice == "drift" || choice == "guide" || choice == "ahead" || choice == "weights"));
    }

    /// The title a view that floats has in the window.
    [[nodiscard]] static std::string titleOf(std::string_view id) {
        return id == "machine" ? "Machine" : id == "arm" ? "Arm" : id == "realarm" ? "Real arm" : id == "recorder" ? "Recorder" : id == "latents" ? "Latents" : id == "video" ? "Video latents" : id == "model" ? "Model" : id == "training" ? "Training"
               : id == "experiment" ? "Experiment" : id == "graph" ? "Graph" : id == "events" ? "Run told again" : id == "links" ? "Links" : "Guided path";
    }

    /// Whether the session has a view that floats: the arm with an arm, the recorder when it is recorded or can be, the latents and the bricks
    /// with a learned model, the machine when it was surveyed.
    [[nodiscard]] bool hasView(std::string_view id) const {
        if (id == "arm") {
            return conductor_.state().arm.has_value();
        }
        if (id == "recorder") {
            return conductor_.state().recorder.has_value();
        }
        if (id == "latents") {
            return conductor_.state().hasLatents;
        }
        if (id == "video") {
            return conductor_.hasVideo();
        }
        if (id == "model") {
            return conductor_.with().bricks.has_value();
        }
        if (id == "machine" || id == "links") {
            return machine_ != nullptr;
        }
        return id == "path" || id == "experiment" || id == "graph" || (id == "training" && training_ != nullptr) || (id == "events" && run_ != nullptr);
    }

    /// The views a station of the path names that this session has and that are closed, in the
    /// order the station names them.
    [[nodiscard]] std::vector<std::string> namedAndClosed(std::size_t station) const {
        std::vector<std::string> closed;
        const std::vector<PathStation> path = guidedPath(conductor_);
        if (station >= path.size()) {
            return closed;
        }
        for (const std::string& view : path[station].views) {
            if (hasView(view) && !floatingAt(view).open) {
                closed.push_back(view);
            }
        }
        return closed;
    }

    /// What the bricks of the model took since the session was last started, as the model said it
    /// in the stream of the engine; nothing without a stream.
    [[nodiscard]] std::optional<BrickTimes> brickTimesNow() const {
        const auto& events = conductor_.events();
        if (!events) {
            return std::nullopt;
        }
        return brickTimes(conductor_.publishedSinceStart(), *events);
    }

    /// The station of the path that is explained.
    [[nodiscard]] std::size_t pathAt() const {
        const std::lock_guard lock{mutex_};
        return pathAt_;
    }

    /// Where the path is drawn when its panel is not over the scene.
    [[nodiscard]] static Area pathCorner(float width, float height) { return {8.0F, 8.0F, 0.6F * width, 0.44F * height}; }

    /// Where the run told again is drawn when its panel is not over the scene.
    [[nodiscard]] static Area runCorner(float width, float height) { return {8.0F, 0.5F * height - 8.0F, 0.6F * width, 0.5F * height}; }

    /// The links of the machine that were measured, with what the session moved over each since it was last started.
    [[nodiscard]] std::vector<LinkShown> linksNow() const {
        return linksShown(machine_->survey(), conductor_.publishedSinceStart(), [&](std::uint32_t domain) { return conductor_.events() ? conductor_.events()->domainName(domain) : std::string{}; });
    }

    /// What is shown of the run told again: the step that was asked, whole, or where playing it has come to.
    [[nodiscard]] RunMoment runMoment() const {
        const std::lock_guard lock{mutex_};
        return runPlayed_ ? playedAt(*run_, runStep_, std::chrono::duration<double>(std::chrono::steady_clock::now() - *runPlayed_).count()) : RunMoment{.step = runStep_};
    }

    [[nodiscard]] Floating floatingAt(const std::string& id) const {
        const std::lock_guard lock{mutex_};
        const auto found = floating_.find(id);
        return found != floating_.end() ? found->second : Floating{};
    }

    /// The shapes drawn over the images of a view. In the window of the arm: the arm. In the
    /// first window: what stands for a source that was taken out, where its image was, and the
    /// views that float, the arm and the machine, each where its panel is. A panel that is not
    /// over the scene has its view in a corner of it.
    [[nodiscard]] std::vector<VulkanBackend::Shape> shapesOver(const window::View& view, std::uint32_t width, std::uint32_t height, const std::optional<RealArmShown>& armShown = {}) const {
        std::vector<VulkanBackend::Shape> shapes;
        const auto add = [&](std::vector<VulkanBackend::Shape> more) { shapes.insert(shapes.end(), more.begin(), more.end()); };
        const Conducted state = conductor_.state();
        {
            const std::lock_guard lock{mutex_};
            sceneDrawn_[view] = whole(width, height);
        }
        if (view.empty() && onBench()) {
            // The images of the session are covered whole.
            const Floating floating = floatingAt("bench");
            const Area where = floating.width > 0.0F ? floatingPlace(floating, whole(width, height), static_cast<float>(width), static_cast<float>(height)) : whole(width, height);
            {
                const std::lock_guard lock{mutex_};
                drawn_["bench"] = {0.0F, 0.0F, where.width, where.height};
            }
            CardsDrawing drawn = benchDrawing(where, armShown ? *armShown : realArm_->shown());
            if (!drawn.image) {
                shapes.push_back({.x0 = 0.0F, .y0 = 0.0F, .x1 = static_cast<float>(width), .y1 = static_cast<float>(height), .colour = 0xFF000000U | ShownSession::ground});
            }
            add(std::move(drawn.drawing.shapes));
            return shapes;
        }
        // The patch that was picked is framed on every image of the view, under what floats.
        if (view.empty() || view == "source") {
            if (const auto latents = state.hasLatents ? conductor_.latents() : std::nullopt; latents && latents->picked && latents->across > 0 && latents->patch > 0) {
                const auto side = static_cast<std::uint32_t>(latents->patch);
                const auto column = static_cast<std::uint32_t>(*latents->picked % latents->across) * side;
                const auto row = static_cast<std::uint32_t>(*latents->picked / latents->across) * side;
                for (std::size_t image = 0; image < 3; ++image) {
                    if (const auto place = ShownSession::placeOf(viewOf(view, view.empty() && isTakenOut("source")), conductor_.with().stream.geometry, width,
                                                                 height, image, column, row, side, side);
                        place) {
                        shapes.push_back({.x0 = place->x - 1.5F, .y0 = place->y - 1.5F, .x1 = place->x + place->width + 1.5F, .y1 = place->y + place->height + 1.5F,
                                          .radius = 2.0F, .outline = 2.0F, .colour = LatentColours::picked});
                    }
                }
            }
        }
        // So is the block of the video model that was picked, while its view is open: the pixels that are of it.
        if (const auto video = (view.empty() || view == "source") && floatingAt("video").open ? conductor_.video() : std::nullopt; video && video->picked && video->across > 0) {
            const FrameGeometry geometry = conductor_.with().stream.geometry;
            const Pixels covered = pixelsOfBlock(geometry, video->across, *video->picked);
            for (std::size_t image = 0; image < 3; ++image) {
                if (const auto place = ShownSession::placeOf(viewOf(view, view.empty() && isTakenOut("source")), geometry, width, height, image, covered.column, covered.row, covered.columns, covered.rows);
                    place) {
                    shapes.push_back({.x0 = place->x - 1.5F, .y0 = place->y - 1.5F, .x1 = place->x + place->width + 1.5F, .y1 = place->y + place->height + 1.5F,
                                      .radius = 2.0F, .outline = 2.0F, .colour = LatentColours::picked});
                }
            }
        }
        if (view == "arm") {
            if (state.arm) {
                add(drawArm(whole(width, height), *state.arm, armEye()).shapes);
            }
            return shapes;
        }
        if (view == "realarm") {
            if (realArm_ != nullptr) {
                add(drawRealArm(whole(width, height), realArm_->shown()).shapes);
            }
            return shapes;
        }
        if (view == "recorder") {
            if (const auto recorder = recorderNow(state); recorder) {
                add(drawRecorder(whole(width, height), *recorder, runs(), seconds()).shapes);
            }
            return shapes;
        }
        if (!view.empty()) {
            return shapes;
        }
        if (isTakenOut("source")) {
            if (const auto place = ShownSession::placeOfTheSource(width, height); place) {
                add(sourceTakenOut(*place).shapes);
            }
        }
        const float w = static_cast<float>(width);
        const float h = static_cast<float>(height);
        const auto placeOf = [&](const Floating& floating, Area corner) { return floatingPlace(floating, corner, w, h); };
        if (const Floating floating = floatingAt("arm"); state.arm && floating.open) {
            const Area where = placeOf(floating, {8.0F, 0.58F * h - 8.0F, 0.46F * w, 0.42F * h});
            {
                const std::lock_guard lock{mutex_};
                armDrawn_ = {0.0F, 0.0F, where.width, where.height};
            }
            add(isTakenOut("arm") ? armTakenOut(where).shapes : drawArm(where, *state.arm, armEye()).shapes);
        }
        if (const Floating floating = floatingAt("realarm"); realArm_ != nullptr && floating.open) {
            const Area where = placeOf(floating, {0.5F * w - 8.0F, 0.5F * h - 8.0F, 0.5F * w, 0.5F * h});
            {
                const std::lock_guard lock{mutex_};
                drawn_["realarm"] = {0.0F, 0.0F, where.width, where.height};
            }
            add(isTakenOut("realarm") ? realArmTakenOut(where).shapes : drawRealArm(where, realArm_->shown()).shapes);
        }
        if (const Floating floating = floatingAt("recorder"); state.recorder && floating.open) {
            const Area where = placeOf(floating, {8.0F, 0.66F * h - 8.0F, 0.46F * w, 0.34F * h});
            {
                const std::lock_guard lock{mutex_};
                drawn_["recorder"] = {0.0F, 0.0F, where.width, where.height};
            }
            add(isTakenOut("recorder") ? recorderTakenOut(where, state.recorder->is).shapes : drawRecorder(where, *recorderNow(state), runs(), seconds()).shapes);
        }
        const auto latentsView = [&] {
            if (const Floating floating = floatingAt("latents"); state.hasLatents && floating.open) {
                if (const auto shown = conductor_.latents(); shown) {
                    const Area where = placeOf(floating, {0.5F * w - 8.0F, 8.0F, 0.5F * w, 0.42F * h});
                    {
                        const std::lock_guard lock{mutex_};
                        drawn_["latents"] = {0.0F, 0.0F, where.width, where.height};
                    }
                    add(drawLatents(where, *shown).shapes);
                }
            }
        };
        const auto videoView = [&] {
            if (const Floating floating = floatingAt("video"); conductor_.hasVideo() && floating.open) {
                const Area where = placeOf(floating, videoCorner(w, h));
                {
                    const std::lock_guard lock{mutex_};
                    drawn_["video"] = {0.0F, 0.0F, where.width, where.height};
                }
                add(drawVideo(where, *conductor_.video()).shapes);
            }
        };
        // The one in front is drawn last: it is the one a press reaches.
        if (latentsInFront()) {
            videoView();
            latentsView();
        } else {
            latentsView();
            videoView();
        }
        if (const Floating floating = floatingAt("model"); floating.open) {
            if (const auto bricks = conductor_.with().bricks; bricks) {
                const Area where = placeOf(floating, {8.0F, 8.0F, 0.6F * w, 0.4F * h});
                {
                    const std::lock_guard lock{mutex_};
                    drawn_["model"] = {0.0F, 0.0F, where.width, where.height};
                }
                const std::optional<BrickTimes> times = brickTimesNow();
                const std::optional<PassingShown> passing = conductor_.passing();
                add(drawModel(where, *bricks, times ? &*times : nullptr, passing ? &*passing : nullptr).shapes);
            }
        }
        if (const Floating floating = floatingAt("experiment"); floating.open) {
            const Area where = placeOf(floating, {8.0F, 0.5F * h, 0.6F * w, 0.36F * h});
            {
                const std::lock_guard lock{mutex_};
                drawn_["experiment"] = {0.0F, 0.0F, where.width, where.height};
            }
            add(drawExperiment(where, conductor_.assembled(), conductor_.with(), state.model).shapes);
        }
        if (const Floating floating = floatingAt("graph"); floating.open) {
            const Area where = placeOf(floating, graphCorner(w, h));
            {
                const std::lock_guard lock{mutex_};
                drawn_["graph"] = {0.0F, 0.0F, where.width, where.height};
            }
            add(graphDrawn(where, state.model).shapes);
        }
        if (const Floating floating = floatingAt("path"); floating.open) {
            const Area where = placeOf(floating, pathCorner(w, h));
            {
                const std::lock_guard lock{mutex_};
                drawn_["path"] = {0.0F, 0.0F, where.width, where.height};
            }
            add(drawPath(where, guidedPath(conductor_), pathAt()).shapes);
        }
        if (const Floating floating = floatingAt("events"); run_ != nullptr && floating.open) {
            const Area where = placeOf(floating, runCorner(w, h));
            {
                const std::lock_guard lock{mutex_};
                drawn_["events"] = {0.0F, 0.0F, where.width, where.height};
            }
            add(drawRun(where, *run_, runMoment()).shapes);
        }
        if (const Floating floating = floatingAt("training"); training_ != nullptr && floating.open) {
            const Area where = placeOf(floating, {8.0F, 0.5F * h - 8.0F, 0.56F * w, 0.5F * h});
            {
                const std::lock_guard lock{mutex_};
                drawn_["training"] = {0.0F, 0.0F, where.width, where.height};
            }
            add(drawTraining(where, training_->watched()).shapes);
        }
        if (const Floating floating = floatingAt("links"); machine_ != nullptr && floating.open) {
            const Area where = placeOf(floating, {8.0F, 0.54F * h - 8.0F, 0.5F * w - 16.0F, 0.46F * h});
            {
                const std::lock_guard lock{mutex_};
                drawn_["links"] = {0.0F, 0.0F, where.width, where.height};
            }
            add(drawLinks(where, linksNow()).shapes);
        }
        if (const Floating floating = floatingAt("machine"); machine_ != nullptr && floating.open) {
            add(machine_->draw(placeOf(floating, {0.5F * w - 8.0F, 0.58F * h - 8.0F, 0.5F * w, 0.42F * h}), conductor_.with().stream.framesPerSecond).shapes);
        }
        return shapes;
    }

    /// The oldest image of a view that its window has not given back. The one on its screen is that one or a later one: a window
    /// gives an image back when it shows a later one, or at once when it never showed it. None: it holds none, as when
    /// its images are copied.
    std::optional<Handed> oldestOut(const window::View& view) const {
        const std::lock_guard lock{mutex_};
        const auto found = std::ranges::find(out_, view, [](const auto& entry) -> const window::View& { return entry.second.first; });
        return found != out_.end() ? std::optional{found->second.second} : std::nullopt;
    }

    /// An image that goes out to a window. The backend that drew it is kept with it: a session
    /// started again may draw on another, and each image is given back to its own.
    std::expected<window::Image, std::string> out(const window::View& view, Result<Handed> handed) const {
        if (!handed) {
            return std::unexpected(handed.error().message);
        }
        const VulkanBackend::ExportedImage image = handed->image;
        const std::lock_guard lock{mutex_};
        const std::uint64_t ticket = ++tickets_;
        out_.emplace(ticket, std::pair{view, std::move(*handed)});
        return window::Image{.width = image.width,
                             .height = image.height,
                             .format = {.fourcc = image.format.fourcc, .modifier = image.format.modifier},
                             .descriptor = image.descriptor,
                             .offset = image.offset,
                             .rowBytes = image.rowBytes,
                             .ticket = ticket};
    }

    Conductor& conductor_;
    Places& places_;
    const MachineView* machine_;
    TrainingWatch* training_;
    std::filesystem::path saveTo_;
    const RunRead* run_;
    mutable std::size_t runStep_; ///< The step of the run told again that was asked, or that it is played from. Under the mutex.
    RealArm* realArm_; ///< A real arm read beside the session, or nothing.
    mutable std::mutex watchedMutex_; ///< Of the three that follow.
    mutable std::optional<compute::Tensor> watchedImage_;
    mutable std::uint64_t watchedNumber_{0};
    mutable std::shared_ptr<const VulkanBackend> watchedBy_;
    mutable std::atomic<bool> realArmOpened_{false}; ///< Its view was opened once, which read it.
    mutable std::optional<std::chrono::steady_clock::time_point> runPlayed_{}; ///< When it was asked to be played, or nothing. Under the mutex.
    mutable std::vector<std::filesystem::path> saved_; ///< The experiments saved from the window so far. Under the mutex.
    /// An experiment that was saved: its file, the frames it holds, and which start of the session it is of.
    struct Saved {
        std::filesystem::path file;
        std::uint64_t frames{0};
        std::uint64_t start{0};
    };
    mutable Saved lastSaved_; ///< The last one saved. Under the mutex.
    mutable std::optional<ExperimentOpened> experimentOpened_; ///< The experiment file last opened in the window. Under the mutex.
    std::chrono::steady_clock::time_point opened_{std::chrono::steady_clock::now()};
    mutable std::mutex mutex_;
    mutable std::map<std::string, Floating> floating_; ///< Under the mutex.
    mutable std::map<std::string, std::uint64_t> raised_; ///< Of each view, when it was last brought in front, counted in `raisings_`. Under the mutex.
    mutable std::uint64_t raisings_{0};
    mutable Area armDrawn_{};                          ///< The size the view of the arm was last drawn at. Under the mutex.
    mutable ArmEye armEye_{ArmEye::Line};              ///< From where the arm is looked at. Under the mutex.
    mutable std::size_t pathAt_{0};                    ///< The station of the path that is explained. Under the mutex.
    mutable std::string graphRefused_;                 ///< Why the place of the graph pressed last was not joined. Under the mutex.
    mutable FilesOffered weights_;                     ///< The weights files beside those of the session, as last read. Under the mutex.
    mutable std::filesystem::path weightsOf_;          ///< The weights of the session they are beside. Under the mutex.
    mutable std::optional<std::chrono::steady_clock::time_point> weightsAsked_; ///< When they were last read. Under the mutex.
    mutable std::set<std::string> asked_;              ///< The views the page is asked to open. Under the mutex.
    mutable std::string candidateInSession_;           ///< The step of the candidate whose weights are the learned model of the session. Under the mutex.
    mutable std::map<std::string, Area> drawn_;        ///< The size other views that float were last drawn at. Under the mutex.
    mutable std::map<std::string, Area> sceneDrawn_;   ///< The size the scene of each view was last drawn at. Under the mutex.
    mutable bool bench_{false};                        ///< The first window is the screen of the real arm, and not the session. Under the mutex.
    mutable std::set<std::string> takenOut_;           ///< The devices that are in windows of their own. Under the mutex.
    mutable std::optional<std::uint64_t> room_;        ///< What the storage of the recording last said is left. Under the mutex.
    mutable std::optional<std::chrono::steady_clock::time_point> roomAsked_; ///< When it was last asked. Under the mutex.
    mutable std::map<std::uint64_t, std::pair<window::View, Handed>> out_; ///< By their tickets, so oldest first.
    mutable std::uint64_t tickets_{0};
};

} // namespace worldbolt::app
