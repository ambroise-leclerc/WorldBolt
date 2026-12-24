// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: a session in the native window (`worldbolt --view`, ADR-017). A conductor runs the
//       session; this file gives it its beats, at the rate of its source, from a thread of its
//       own, and tells the window what the conductor has to show and what the user can do: pause,
//       one step, start again, another model. It knows the workshop's modules and the plain types
//       of NativeWindow.hpp; it does not know WebFront.

#include "NativeWindow.hpp"

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.sinks;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.shown;
import worldbolt.app.conductor;
import worldbolt.app.places;
import worldbolt.app.machineview;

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
    SessionScene(Conductor& conductor, Places& places, const MachineView* machine)
        : conductor_{conductor}, places_{places}, machine_{machine} {}

    [[nodiscard]] std::string device() const override { return conductor_.card()->device(); }

    [[nodiscard]] std::string origin() const override {
        const StreamDescription stream = conductor_.with().stream;
        return stream.provenance == stream.origin ? std::string{toString(stream.origin)}
                                                  : std::format("{}, {}", toString(stream.origin), toString(stream.provenance));
    }

    [[nodiscard]] std::vector<window::Row> facts() const override {
        const StreamDescription stream = conductor_.with().stream;
        return {{"Source", std::format("{} ({}x{}, {})", stream.name, stream.geometry.width, stream.geometry.height, toString(stream.modality)),
                 false}};
    }

    [[nodiscard]] std::vector<window::Row> figures() const override {
        const Conducted state = conductor_.state();
        const ConductedWith with = conductor_.with();
        const PredictionStatistics& measured = state.statistics;
        std::vector<window::Row> rows{{"Model", state.model, false},
                                      {"Frames", std::format("{} observed, {} scored", measured.frames, measured.scoredFrames), false}};
        if (measured.scoredFrames > 0) {
            rows.push_back({"Error of the last step", std::format("{:.6f} (mean squared)", measured.lastSquaredError), false});
            rows.push_back({"Mean error", std::format("{:.6f} (mean squared)", measured.meanSquaredError), false});
            rows.push_back({"To predict", std::format("{:.3f} ms a step (mean), {:.3f} ms at worst", measured.meanPredictionSeconds * 1e3,
                                                      measured.worstPredictionSeconds * 1e3),
                            false});
        }
        rows.push_back({"Session", !state.stopped.empty() ? "stopped: " + state.stopped
                                   : state.over           ? std::string{"over: the last step stays shown"}
                                   : state.paused         ? std::string{"paused"}
                                                          : std::string{"running"},
                        false});
        if (state.starts > 1) {
            rows.push_back({"Started", std::format("{} times: the figures are of the last", state.starts), false});
        }

        // What explains: the engine of a learned model, then what the engine published since the
        // session was last started.
        for (const auto part : std::views::split(std::string_view{with.engine}, '\n')) {
            const std::string_view line{part};
            const std::size_t space = line.find(' ');
            if (line.empty() || line.starts_with(' ') || space == std::string_view::npos) {
                continue; // the lines of a whole plan are for the terminal
            }
            const std::size_t value = line.find_first_not_of(' ', space);
            rows.push_back({std::string{line.substr(0, space)}, value == std::string_view::npos ? std::string{} : std::string{line.substr(value)},
                            true});
        }
        if (!with.robot.empty()) {
            rows.push_back({"Robot", std::format("{} (simulated: nothing real is moved)", with.robot), true});
        }
        rows.push_back({"Prediction drawn",
                        state.predictionOnAdapter ? "from the card, where the model computed it" : "after being placed on the card", true});
        if (const auto& events = conductor_.events(); events) {
            const Totals during = conductor_.publishedSinceStart();
            for (const auto& [executor, did] : during.executors) {
                if (did.kernels == 0 && did.drawn == 0 && did.bytesPlaced == 0 && did.imagesHandedOver == 0) {
                    continue;
                }
                rows.push_back({"Engine", events->nameOf(executor), true});
                rows.push_back({"  computed",
                                did.batches != 0 ? std::format("{} kernels in {} batches", did.kernels, did.batches)
                                                 : std::format("{} kernels", did.kernels),
                                true});
                rows.push_back({"  longest", std::format("{} for one kernel or one batch, since the engine started",
                                                         milliseconds(std::chrono::duration<double>(did.longest).count())),
                                true});
                if (did.bytesPlaced != 0 || did.bytesFetched != 0) {
                    rows.push_back({"  moved",
                                    std::format("{} placed, {} brought back", byteCount(static_cast<std::int64_t>(did.bytesPlaced)),
                                                byteCount(static_cast<std::int64_t>(did.bytesFetched))),
                                    true});
                }
                if (did.imagesHandedOver != 0) {
                    rows.push_back({"  shown", std::format("{} images handed over, no byte moved, made of {} images and shapes drawn",
                                                          did.imagesHandedOver, did.drawn),
                                    true});
                }
            }
            for (const auto& [domain, held] : events->totals().held) {
                rows.push_back({"Held", std::format("{} in {}", byteCount(held), events->domainName(domain)), true});
            }
        }
        return rows;
    }

    [[nodiscard]] std::vector<window::Caption> captions(window::View view, std::uint32_t width, std::uint32_t height) const override {
        std::vector<window::Caption> result;
        for (Caption& caption : conductor_.captions(viewOf(view), width, height)) {
            result.push_back(told(std::move(caption)));
        }
        return result;
    }

    /// The machine, as a view that floats over the session: what the page writes in its panel.
    [[nodiscard]] std::vector<window::Inset> insets() const override {
        if (machine_ == nullptr) {
            return {};
        }
        window::Inset inset{.id = "machine", .title = "Machine", .note = "where the data of a step goes, and what takes its time"};
        const Floating floating = floating_.load();
        if (floating.open) {
            // The words do not depend on where the view is: they are placed in fractions of it.
            MachineInset drawn = machine_->draw({0.0F, 0.0F, 620.0F, 330.0F}, conductor_.with().stream.framesPerSecond);
            for (Caption& caption : drawn.captions) {
                inset.captions.push_back(told(std::move(caption)));
            }
            for (auto& [label, value] : drawn.rows) {
                inset.rows.push_back({std::move(label), std::move(value), true});
            }
        }
        return {inset};
    }

    void placeInset(const std::string& id, bool open, double x, double y, double width, double height) const override {
        if (id == "machine") {
            floating_.store({.open = open,
                             .x = static_cast<float>(x),
                             .y = static_cast<float>(y),
                             .width = static_cast<float>(width),
                             .height = static_cast<float>(height)});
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

    [[nodiscard]] std::expected<window::Image, std::string> draw(window::View view, std::uint32_t width, std::uint32_t height,
                                                                 window::Format format) const override {
        const auto over = floatingShapes(view, width, height);
        return out(conductor_.handOver(viewOf(view), width, height, {.fourcc = format.fourcc, .modifier = format.modifier}, over));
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

    [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> drawToHost(window::View view, std::uint32_t width,
                                                                                 std::uint32_t height) const override {
        const auto over = floatingShapes(view, width, height);
        auto pixels = conductor_.pixels(viewOf(view), width, height, over);
        if (!pixels) {
            return std::unexpected(pixels.error().message);
        }
        return std::move(*pixels);
    }

    [[nodiscard]] std::uint64_t bytesBroughtBack() const override { return conductor_.bytesBroughtBackToDraw(); }

private:
    static View viewOf(window::View view) { return view == window::View::Source ? View::Source : View::Session; }

    /// Where the panel of the machine is, as the page last said it.
    struct Floating {
        bool open{false};
        float x{0.0F};
        float y{0.0F};
        float width{0.0F};
        float height{0.0F};
    };

    static window::Caption told(Caption caption) {
        return {.text = std::move(caption.text),
                .x = caption.x,
                .y = caption.y,
                .width = caption.width,
                .height = caption.height,
                .place = caption.place == CaptionPlace::Inside   ? window::CaptionPlace::Inside
                         : caption.place == CaptionPlace::Middle ? window::CaptionPlace::Middle
                                                                 : window::CaptionPlace::Foot};
    }

    /// The shapes of what floats over the scene of the first window: the machine, where its
    /// panel is. A panel that is not over the scene has its view in a corner of it.
    [[nodiscard]] std::vector<VulkanBackend::Shape> floatingShapes(window::View view, std::uint32_t width, std::uint32_t height) const {
        const Floating floating = floating_.load();
        if (machine_ == nullptr || view != window::View::Whole || !floating.open) {
            return {};
        }
        const float w = static_cast<float>(width);
        const float h = static_cast<float>(height);
        const Area where = floating.width > 0.0F ? Area{floating.x * w, floating.y * h, floating.width * w, floating.height * h}
                                                 : Area{0.5F * w - 8.0F, 0.58F * h - 8.0F, 0.5F * w, 0.42F * h};
        return machine_->draw(where, conductor_.with().stream.framesPerSecond).shapes;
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
    mutable std::atomic<Floating> floating_{};
    mutable std::mutex mutex_;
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
    if (auto survey = surveyMachineForView(options.weights); survey) {
        std::println("machine     surveyed and its links measured at rest in {:.1f} s, {}", survey->seconds, survey->when);
        machine.emplace(std::move(*survey), conductor.events());
    } else {
        std::println("machine     its view cannot be opened: {}", survey.error().message);
    }
    SessionScene scene{conductor, places, machine ? &*machine : nullptr};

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
                                           .detachAfter = options.detachSource ? 0.0 : -1.0,
                                           .report = options.events});
    beating.request_stop();
    beating.join();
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
    return status;
}

} // namespace worldbolt::app
