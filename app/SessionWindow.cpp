// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: a session in the native window (`worldbolt --view`, ADR-017). A conductor runs the
//       session; this file gives it its beats, at the rate of its source, from a thread of its
//       own, and tells the window what the conductor has to show and what the user can do: pause,
//       one step, start again, another model, and take a device of the experiment, its source or
//       its simulated arm, out into a window of its own, or bring it back. It knows the workshop's
//       modules and the plain types of NativeWindow.hpp; it does not know WebFront.

#include "NativeWindow.hpp"

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.sinks;
import worldbolt.compute.vulkan.backend;
import worldbolt.compute.measures;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.latentview;
import worldbolt.app.modelview;
import worldbolt.app.conductor;
import worldbolt.app.explained;
import worldbolt.app.guided;
import worldbolt.app.experiment;
import worldbolt.app.places;
import worldbolt.app.machineview;
import worldbolt.app.train;
import worldbolt.app.trainingwatch;

namespace worldbolt::app {

namespace {

namespace window = worldbolt::app::window;
using compute::VulkanBackend;

/// The words a model kind has in the window.
std::string_view labelOf(ModelKind kind) {
    switch (kind) {
    case ModelKind::Persistence: return "Persistence (the last frame)";
    case ModelKind::Linear: return "Linear extrapolation";
    case ModelKind::Learned: return "Learned patch predictor";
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
    SessionScene(Conductor& conductor, Places& places, const MachineView* machine, bool sourceOut, TrainingWatch* training = nullptr,
                 std::filesystem::path saveTo = {})
        : conductor_{conductor}, places_{places}, machine_{machine}, training_{training}, saveTo_{std::move(saveTo)} {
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

    [[nodiscard]] std::vector<window::Row> facts(const window::View& view) const override { return told(explainedFacts(conductor_, view)); }

    /// Every line of the session comes with where its value comes from (`worldbolt.app.explained`).
    [[nodiscard]] std::vector<window::Row> figures(const window::View& view) const override { return told(explainedFigures(conductor_, view)); }

    [[nodiscard]] std::vector<window::Caption> captions(const window::View& view, std::uint32_t width, std::uint32_t height) const override {
        std::vector<window::Caption> result;
        if (view == "arm") {
            if (const auto arm = conductor_.state().arm; arm) {
                for (Caption& caption : drawArm(whole(width, height), *arm).captions) {
                    result.push_back(told(std::move(caption)));
                }
            }
            return result;
        }
        const bool sourceOut = view.empty() && isTakenOut("source");
        for (Caption& caption : conductor_.captions(viewOf(view, sourceOut), width, height)) {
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
            result.push_back({.view = device,
                              .title = std::format("WorldBolt - {}, taken out", device == "arm" ? "the arm" : "the source"),
                              .heading = "a device of the experiment, taken out of the machine",
                              .note = device == "arm" ? "The simulated arm is a sink of the session: its view can be taken out of the machine's window. "
                                                        "Close this window, or use the control of the first one, to bring it back."
                                                      : "The source is a device of the experiment: its image can be taken out of the machine's window. "
                                                        "Close this window, or use the control of the first one, to bring it back."});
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
                DeviceDrawing drawn = isTakenOut("arm") ? armTakenOut(place) : drawArm(place, *state.arm);
                for (Caption& caption : drawn.captions) {
                    arm.captions.push_back(told(std::move(caption)));
                }
                for (auto& [label, value] : drawn.rows) {
                    arm.rows.push_back({std::move(label), std::move(value), true});
                }
            }
            result.push_back(std::move(arm));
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
        if (const auto bricks = conductor_.with().bricks; bricks) {
            // The learned model as its bricks: sizes, which change only when the session is started again.
            window::Inset model{.id = "model", .title = "Model", .note = "the bricks of the learned model, and what passes between them"};
            if (floatingAt("model").open) {
                DeviceDrawing drawn = drawModel(drawnIn("model", {0.0F, 0.0F, 760.0F, 300.0F}), *bricks);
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
        return result;
    }

    void placeInset(const std::string& id, bool open, double x, double y, double width, double height) const override {
        if (id == "machine" || id == "arm" || id == "latents" || id == "training" || id == "model" || id == "path") {
            const std::lock_guard lock{mutex_};
            floating_[id] = {.open = open,
                             .x = static_cast<float>(x),
                             .y = static_cast<float>(y),
                             .width = static_cast<float>(width),
                             .height = static_cast<float>(height)};
        }
    }

    [[nodiscard]] std::vector<window::Control> controls() const override {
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
        // A device is taken out into a window of its own, or brought back: the source always, the arm when there is one.
        result.push_back({.id = "takeout:source", .label = isTakenOut("source") ? "Bring the source back" : "Take the source out"});
        if (state.arm) {
            result.push_back({.id = "takeout:arm", .label = isTakenOut("arm") ? "Bring the arm back" : "Take the arm out"});
        }
        if (floatingAt("path").open) {
            // The path is walked from the panel of the session, or by pressing one of its stations.
            const std::size_t at = pathAt();
            result.push_back({.id = "path:back", .label = "Path: back", .enabled = at > 0});
            result.push_back({.id = "path:next",
                              .label = at + 1 < pathStations ? std::format("Path: next ({} of {})", at + 2, pathStations) : std::string{"Path: at its end"},
                              .enabled = at + 1 < pathStations});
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
            if (training == TrainingWatched::State::Written) {
                result.push_back({.id = "training:use", .label = "Use the trained weights in the session"});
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
        if (id == "takeout:source" || (id == "takeout:arm" && conductor_.state().arm)) {
            const std::string device = id.substr(std::string_view{"takeout:"}.size());
            const std::lock_guard lock{mutex_};
            if (!takenOut_.erase(device)) {
                takenOut_.insert(device);
            }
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
        if (id == "path:back" || id == "path:next") {
            const std::lock_guard lock{mutex_};
            if (id == "path:back" && pathAt_ > 0) {
                --pathAt_;
            } else if (id == "path:next" && pathAt_ + 1 < pathStations) {
                ++pathAt_;
            }
            return {};
        }
        if (id == "experiment:save" && !saveTo_.empty()) {
            const auto experiment = conductor_.experimentNow();
            if (!experiment) {
                return std::unexpected(experiment.error().message);
            }
            const auto file = saveExperimentNumbered(saveTo_, *experiment);
            if (!file) {
                return std::unexpected(file.error().message);
            }
            const std::lock_guard lock{mutex_};
            saved_.push_back(*file);
            return {};
        }
        if (id == "training:use" && training_ != nullptr) {
            const TrainingWatched watched = training_->watched();
            if (watched.state != TrainingWatched::State::Written) {
                return std::unexpected(std::string{"the training has written no weights"});
            }
            return told(conductor_.restartWith(watched.output));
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
        if (!state.errors.empty()) {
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
        return out(conductor_.probe({.fourcc = format.fourcc, .modifier = format.modifier}));
    }

    /// The pointer pressed on the scene: on a square of the view of the latents it picks that patch,
    /// on an image the patch under it; pressed again on the patch picked it lets it go. Only a
    /// learned model has patches to pick, and only while its latents are followed.
    void point(const window::View& view, double x, double y) const override {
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
        if (!shown || !shown->fitted || shown->across == 0 || shown->patch == 0) {
            return;
        }
        const float px = static_cast<float>(x) * scene.width;
        const float py = static_cast<float>(y) * scene.height;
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

    [[nodiscard]] std::expected<window::Image, std::string> draw(const window::View& view, std::uint32_t width, std::uint32_t height,
                                                                 window::Format format) const override {
        const auto over = shapesOver(view, width, height);
        return out(conductor_.handOver(viewOf(view, view.empty() && isTakenOut("source")), width, height,
                                       {.fourcc = format.fourcc, .modifier = format.modifier}, over));
    }

    void release(std::uint64_t ticket) const override {
        std::optional<Handed> handed;
        {
            const std::lock_guard lock{mutex_};
            if (const auto found = out_.find(ticket); found != out_.end()) {
                handed = std::move(found->second);
                out_.erase(found);
            }
        }
        if (handed) {
            handed->by->releaseImage(handed->image.ticket);
        }
    }

    [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> drawToHost(const window::View& view, std::uint32_t width,
                                                                                 std::uint32_t height) const override {
        const auto over = shapesOver(view, width, height);
        auto pixels = conductor_.pixels(viewOf(view, view.empty() && isTakenOut("source")), width, height, over);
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
        return view == "source" ? View::Source : view == "arm" ? View::Nothing : sourceOut ? View::SessionWithoutSource : View::Session;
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

    /// The station of the path that is explained.
    [[nodiscard]] std::size_t pathAt() const {
        const std::lock_guard lock{mutex_};
        return pathAt_;
    }

    /// Where the path is drawn when its panel is not over the scene.
    [[nodiscard]] static Area pathCorner(float width, float height) { return {8.0F, 8.0F, 0.6F * width, 0.44F * height}; }

    [[nodiscard]] Floating floatingAt(const std::string& id) const {
        const std::lock_guard lock{mutex_};
        const auto found = floating_.find(id);
        return found != floating_.end() ? found->second : Floating{};
    }

    /// The shapes drawn over the images of a view. In the window of the arm: the arm. In the
    /// first window: what stands for a source that was taken out, where its image was, and the
    /// views that float, the arm and the machine, each where its panel is. A panel that is not
    /// over the scene has its view in a corner of it.
    [[nodiscard]] std::vector<VulkanBackend::Shape> shapesOver(const window::View& view, std::uint32_t width, std::uint32_t height) const {
        std::vector<VulkanBackend::Shape> shapes;
        const auto add = [&](std::vector<VulkanBackend::Shape> more) { shapes.insert(shapes.end(), more.begin(), more.end()); };
        const Conducted state = conductor_.state();
        {
            const std::lock_guard lock{mutex_};
            sceneDrawn_[view] = whole(width, height);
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
        if (view == "arm") {
            if (state.arm) {
                add(drawArm(whole(width, height), *state.arm).shapes);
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
            add(isTakenOut("arm") ? armTakenOut(where).shapes : drawArm(where, *state.arm).shapes);
        }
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
        if (const Floating floating = floatingAt("model"); floating.open) {
            if (const auto bricks = conductor_.with().bricks; bricks) {
                const Area where = placeOf(floating, {8.0F, 8.0F, 0.6F * w, 0.4F * h});
                {
                    const std::lock_guard lock{mutex_};
                    drawn_["model"] = {0.0F, 0.0F, where.width, where.height};
                }
                add(drawModel(where, *bricks).shapes);
            }
        }
        if (const Floating floating = floatingAt("path"); floating.open) {
            const Area where = placeOf(floating, pathCorner(w, h));
            {
                const std::lock_guard lock{mutex_};
                drawn_["path"] = {0.0F, 0.0F, where.width, where.height};
            }
            add(drawPath(where, guidedPath(conductor_), pathAt()).shapes);
        }
        if (const Floating floating = floatingAt("training"); training_ != nullptr && floating.open) {
            const Area where = placeOf(floating, {8.0F, 0.5F * h - 8.0F, 0.56F * w, 0.5F * h});
            {
                const std::lock_guard lock{mutex_};
                drawn_["training"] = {0.0F, 0.0F, where.width, where.height};
            }
            add(drawTraining(where, training_->watched()).shapes);
        }
        if (const Floating floating = floatingAt("machine"); machine_ != nullptr && floating.open) {
            add(machine_->draw(placeOf(floating, {0.5F * w - 8.0F, 0.58F * h - 8.0F, 0.5F * w, 0.42F * h}), conductor_.with().stream.framesPerSecond).shapes);
        }
        return shapes;
    }

    /// An image that goes out to a window. The backend that drew it is kept with it: a session
    /// started again may draw on another, and each image is given back to its own.
    std::expected<window::Image, std::string> out(Result<Handed> handed) const {
        if (!handed) {
            return std::unexpected(handed.error().message);
        }
        const VulkanBackend::ExportedImage image = handed->image;
        const std::lock_guard lock{mutex_};
        const std::uint64_t ticket = ++tickets_;
        out_.emplace(ticket, std::move(*handed));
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
    mutable std::vector<std::filesystem::path> saved_; ///< The experiments saved from the window so far. Under the mutex.
    std::chrono::steady_clock::time_point opened_{std::chrono::steady_clock::now()};
    mutable std::mutex mutex_;
    mutable std::map<std::string, Floating> floating_; ///< Under the mutex.
    mutable Area armDrawn_{};                          ///< The size the view of the arm was last drawn at. Under the mutex.
    mutable std::size_t pathAt_{0};                    ///< The station of the path that is explained. Under the mutex.
    mutable std::map<std::string, Area> drawn_;        ///< The size other views that float were last drawn at. Under the mutex.
    mutable std::map<std::string, Area> sceneDrawn_;   ///< The size the scene of each view was last drawn at. Under the mutex.
    mutable std::set<std::string> takenOut_;           ///< The devices that are in windows of their own. Under the mutex.
    mutable std::map<std::uint64_t, Handed> out_;
    mutable std::uint64_t tickets_{0};
};

} // namespace

int runWindow(const Options& options) {
    // The engine always tells what it does here: the window shows it.
    auto made = Conductor::create(options, std::make_shared<EventStream>());
    if (!made) {
        std::println(std::cerr, "worldbolt: {}: {}", toString(made.error().code), made.error().message);
        return 1;
    }
    Conductor& conductor = **made;
    const auto environment = [](const char* name) {
        const char* const value = std::getenv(name);
        return std::string{value != nullptr ? value : ""};
    };
    Places places{Places::defaultFile(environment("XDG_CONFIG_HOME"), environment("HOME"))};
    std::println("WorldBolt, a session in a native window (ADR-017). A research workshop: not a medical device.");

    // The machine is surveyed and its links measured now, before the session runs: at rest.
    std::optional<MachineView> machine;
    // A measure made on this machine in an earlier run, the same way, is used again: a link is measured once for a
    // machine, and again when the machine changed or when it is asked.
    compute::MeasureStore kept{compute::MeasureStore::defaultFile(environment("XDG_CACHE_HOME"), environment("HOME"))};
    if (!kept.note().empty()) {
        std::println("measures    {}", kept.note());
    }
    if (auto survey = surveyMachineForView(options.weights, &kept, options.measureAgain); survey) {
        std::println("machine     surveyed in {:.1f} s, {}: {} links measured at rest now, {} kept from earlier runs{}", survey->seconds, survey->when,
                     survey->measuredNow, survey->kept, survey->kept != 0 ? std::format(" ({})", kept.file().string()) : std::string{});
        if (survey->measuredNow != 0) {
            if (const auto saved = kept.save(); !saved) {
                std::println("measures    not kept for the next run: {}", saved.error().message);
            }
        }
        machine.emplace(std::move(*survey), conductor.events());
    } else {
        std::println("machine     its view cannot be opened: {}", survey.error().message);
    }
    // A training the window can start and follow: the one worldbolt-train would run with the same recordings.
    std::optional<TrainingWatch> training;
    if (!options.trainOn.empty()) {
        TrainOptions asked;
        asked.recordings = options.trainOn;
        asked.validation = options.trainValidation;
        asked.output = options.trainOutput;
        asked.steps = options.trainSteps;
        asked.latentSteps = options.trainAhead;
        asked.actions = options.trainActions;
        asked.loop = options.trainLoop;
        asked.report = std::max<std::uint64_t>(1, options.trainSteps / 12);
        training.emplace(std::move(asked));
        std::println("training    {} recordings, {} steps, to be started from the window; its weights go to {}", options.trainOn.size(), options.trainSteps,
                     options.trainOutput.string());
    }
    SessionScene scene{conductor, places, machine ? &*machine : nullptr, options.detachSource, training ? &*training : nullptr, options.saveExperiment};

    const StreamDescription stream = conductor.with().stream;
    std::println("source      {} ({}x{}, {}), data {}", stream.name, stream.geometry.width, stream.geometry.height, toString(stream.modality),
                 scene.origin());

    // The beats, at the rate of the source, until the window is closed.
    std::jthread beating{[&](const std::stop_token& stop) {
        const double rate = stream.framesPerSecond > 0.0 ? stream.framesPerSecond : 30.0;
        const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / rate));
        auto next = std::chrono::steady_clock::now();
        std::mutex sleeping;
        std::condition_variable_any woken;
        while (!stop.stop_requested()) {
            // A step that fails is told by the conductor to whoever asks where the session stands.
            static_cast<void>(conductor.tick());
            next += period;
            if (const auto now = std::chrono::steady_clock::now(); next < now) {
                next = now;
            }
            std::unique_lock lock{sleeping};
            woken.wait_until(lock, stop, next, [] { return false; });
        }
    }};

    const int status = window::run(scene, {.title = "WorldBolt",
                                           .heading = "a session, shown from the card",
                                           .seconds = static_cast<double>(options.closeAfter),
                                           .overlay = !options.beside,
                                           .report = options.events});
    beating.request_stop();
    beating.join();
    if (training) {
        // A training still running when the window closes is stopped: nothing is written of it.
        const TrainingWatched::State left = training->watched().state;
        training->stop();
        const TrainingWatched ended = training->watched();
        if (left != TrainingWatched::State::Waiting) {
            std::print("{}", training->report());
            std::println("training    {}{}", toString(ended.state), ended.state == TrainingWatched::State::Failed ? std::format(": {}", ended.said) : std::string{});
        }
    }
    // The summary of the session that ran last, with what the engine published of it.
    const auto summary = conductor.finish();
    if (!summary) {
        std::println(std::cerr, "worldbolt: {}: {}", toString(summary.error().code), summary.error().message);
        return 1;
    }
    if (const std::uint64_t starts = conductor.state().starts; starts > 1) {
        std::println("started     {} times from the window: what follows is the last session", starts);
    }
    std::print("{}", *summary);
    if (!options.saveExperiment.empty()) {
        const std::vector<std::filesystem::path> saved = scene.saved();
        if (saved.empty()) {
            std::println("experiment  not saved: the window was closed before its button was pressed");
        }
        for (const std::filesystem::path& file : saved) {
            std::println("experiment  saved from the window to {}", file.string());
        }
    }
    if (!options.experiment.empty()) {
        // A session of a window is paused, started again and given other models: what it measured is not what the
        // experiment was saved with, and is not compared with it.
        std::println("experiment  {}: shown in a window, where a session is started again and changed; its figures are compared with those it was saved with when "
                     "it is run without one",
                     options.experiment.string());
    }
    if (!options.eventsFile.empty()) {
        // Everything is taken down, which the engine publishes too, and the file is closed: a failure to write it is told.
        const auto ended = conductor.end();
        if (!ended) {
            std::println(std::cerr, "worldbolt: the events were not all written to {}: {}", options.eventsFile.string(), ended.error().message);
            return 1;
        }
        std::println("events      {} written to {}, those of {} and of what the window drew{}", ended->written, ended->file.string(),
                     ended->sessions == 1 ? std::string{"its session"} : std::format("the {} sessions started from it", ended->sessions),
                     ended->lost != 0 ? std::format("; {} were lost before they could be written", ended->lost) : std::string{});
    }
    return status;
}

} // namespace worldbolt::app
