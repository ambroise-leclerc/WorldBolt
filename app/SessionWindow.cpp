// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: a session in the native window (`worldbolt --view`, ADR-017). The session runs on a
//       thread of its own, at the rate of its source; a sink keeps its frames on the adapter that
//       draws, and the window is given the scene from there. This file knows the workshop's
//       modules and the plain types of NativeWindow.hpp; it does not know WebFront.
//
// The window shows what the page of `--ui` shows, the observed frame, the prediction and their
// difference, and the figures of the session; it does not yet let the user pause, restart or
// change the model, which the page does.

#include "NativeWindow.hpp"

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.machine;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.run;
import worldbolt.app.shown;

namespace worldbolt::app {

namespace {

namespace window = worldbolt::app::window;
using compute::VulkanBackend;

/// What the thread of the session leaves for the threads that ask: the figures after its last
/// step, and why it stopped when it did.
struct Progress {
    PredictionStatistics statistics{};
    std::uint64_t steps{0};
    bool over{false};
    std::string stopped; ///< The error of a step that failed. Empty: none did.
};

/// A session, as the window asks for it.
class SessionScene final : public window::Scene {
public:
    SessionScene(const Run& run, const ShownSession& shown, compute::Tensor flat)
        : run_{run}, shown_{shown}, flat_{std::move(flat)}, stream_{run.scene.source->description()} {}

    /// On the thread of the session, after each step.
    void tell(const Progress& progress) {
        const std::lock_guard lock{mutex_};
        progress_ = progress;
    }

    [[nodiscard]] std::string device() const override { return shown_.backend().device(); }

    [[nodiscard]] std::string origin() const override {
        return stream_.provenance == stream_.origin ? std::string{toString(stream_.origin)}
                                                    : std::format("{}, {}", toString(stream_.origin), toString(stream_.provenance));
    }

    [[nodiscard]] std::vector<window::Row> facts() const override {
        std::vector<window::Row> rows{
            {"Source", std::format("{} ({}x{}, {})", stream_.name, stream_.geometry.width, stream_.geometry.height, toString(stream_.modality))},
            {"Model", std::string{run_.chosen.model->name()}}};
        // The lines that say what a learned model is computed with: a word, then what it says.
        for (const auto part : std::views::split(std::string_view{run_.chosen.engine}, '\n')) {
            const std::string_view line{part};
            const std::size_t space = line.find(' ');
            if (line.empty() || line.starts_with(' ') || space == std::string_view::npos) {
                continue; // the lines of a whole plan are for the terminal
            }
            const std::size_t value = line.find_first_not_of(' ', space);
            rows.push_back({std::string{line.substr(0, space)}, value == std::string_view::npos ? std::string{} : std::string{line.substr(value)}});
        }
        if (run_.guidance) {
            rows.push_back({"Robot", std::format("{} (simulated: nothing real is moved)", run_.scene.held->holder().description())});
        }
        return rows;
    }

    [[nodiscard]] std::vector<window::Row> figures() const override {
        Progress progress;
        {
            const std::lock_guard lock{mutex_};
            progress = progress_;
        }
        const PredictionStatistics& measured = progress.statistics;
        std::vector<window::Row> rows{{"Frames", std::format("{} observed, {} scored", measured.frames, measured.scoredFrames)}};
        if (measured.scoredFrames > 0) {
            rows.push_back({"Error of the last step", std::format("{:.6f} (mean squared)", measured.lastSquaredError)});
            rows.push_back({"Mean error", std::format("{:.6f} (mean squared)", measured.meanSquaredError)});
            rows.push_back({"To predict", std::format("{:.3f} ms a step (mean)", measured.meanPredictionSeconds * 1e3)});
        }
        rows.push_back({"Prediction drawn",
                        shown_.predictionWasOnTheAdapter() ? "from the card, where the model computed it" : "after being placed on the card",
                        true});
        if (!progress.stopped.empty()) {
            rows.push_back({"Session", "stopped: " + progress.stopped});
        } else if (progress.over) {
            rows.push_back({"Session", "over: the last step stays shown"});
        } else {
            rows.push_back({"Session", "running"});
        }
        // What the engine published since the run was ready to start.
        if (run_.events) {
            const Totals during = since(run_.events->totals(), run_.beforeRun);
            for (const auto& [executor, did] : during.executors) {
                if (did.kernels == 0 && did.bytesPlaced == 0 && did.imagesHandedOver == 0) {
                    continue;
                }
                rows.push_back({"Engine", run_.events->nameOf(executor), true});
                rows.push_back({"  computed",
                                did.batches != 0 ? std::format("{} kernels in {} batches", did.kernels, did.batches)
                                                 : std::format("{} kernels", did.kernels),
                                true});
                if (did.bytesPlaced != 0 || did.bytesFetched != 0) {
                    rows.push_back({"  moved",
                                    std::format("{} placed, {} brought back", byteCount(static_cast<std::int64_t>(did.bytesPlaced)),
                                                byteCount(static_cast<std::int64_t>(did.bytesFetched))),
                                    true});
                }
                if (did.imagesHandedOver != 0) {
                    rows.push_back({"  shown", std::format("{} images handed over, no byte moved", did.imagesHandedOver), true});
                }
            }
            for (const auto& [domain, held] : run_.events->totals().held) {
                rows.push_back({"Held", std::format("{} in {}", byteCount(held), run_.events->domainName(domain)), true});
            }
        }
        return rows;
    }

    [[nodiscard]] std::vector<window::Caption> captions(window::View view, std::uint32_t width, std::uint32_t height) const override {
        std::vector<window::Caption> result;
        for (Caption& caption : shown_.captions(viewOf(view), width, height)) {
            result.push_back({.text = std::move(caption.text), .x = caption.x, .y = caption.y, .width = caption.width, .height = caption.height});
        }
        return result;
    }

    [[nodiscard]] std::expected<std::vector<window::Format>, std::string> formats() const override {
        const auto formats = shown_.backend().exportFormats();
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
        return handedOver(shown_.backend().exportImage(flat_, 64, 64, {.fourcc = format.fourcc, .modifier = format.modifier}));
    }

    [[nodiscard]] std::expected<window::Image, std::string> draw(window::View view, std::uint32_t width, std::uint32_t height,
                                                                 window::Format format) const override {
        return handedOver(shown_.handOver(viewOf(view), width, height, {.fourcc = format.fourcc, .modifier = format.modifier}));
    }

    void release(std::uint64_t ticket) const override { shown_.backend().releaseImage(ticket); }

    [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> drawToHost(window::View view, std::uint32_t width,
                                                                                 std::uint32_t height) const override {
        auto pixels = shown_.pixels(viewOf(view), width, height);
        if (!pixels) {
            return std::unexpected(pixels.error().message);
        }
        return std::move(*pixels);
    }

    [[nodiscard]] std::uint64_t bytesBroughtBack() const override { return shown_.bytesBroughtBackToDraw(); }

private:
    static View viewOf(window::View view) { return view == window::View::Source ? View::Source : View::Session; }

    static std::expected<window::Image, std::string> handedOver(const Result<VulkanBackend::ExportedImage>& image) {
        if (!image) {
            return std::unexpected(image.error().message);
        }
        return window::Image{.width = image->width,
                             .height = image->height,
                             .format = {.fourcc = image->format.fourcc, .modifier = image->format.modifier},
                             .descriptor = image->descriptor,
                             .offset = image->offset,
                             .rowBytes = image->rowBytes,
                             .ticket = image->ticket};
    }

    const Run& run_;
    const ShownSession& shown_;
    compute::Tensor flat_;
    StreamDescription stream_;
    mutable std::mutex mutex_;
    Progress progress_;
};

int refused(const Error& error) {
    std::println(std::cerr, "worldbolt: {}: {}", toString(error.code), error.message);
    return 1;
}

} // namespace

int runWindow(const Options& options) {
    // The engine always tells what it does here: the window shows it.
    auto prepared = prepareRun(options, std::make_shared<EventStream>());
    if (!prepared) {
        return refused(prepared.error());
    }
    Run& run = **prepared;
    // The adapter that draws: the one the model is computed on, when it is on a card; the first
    // card otherwise, or the one named.
    std::shared_ptr<const VulkanBackend> card;
    if (run.chosen.learned != nullptr) {
        card = std::dynamic_pointer_cast<const VulkanBackend>(run.chosen.learned->sharedBackend());
    }
    if (!card) {
        const auto machine = compute::surveyMachine();
        if (!machine) {
            return refused(machine.error());
        }
        const auto made = makeVulkanBackend(*machine, options.adapter, run.events);
        if (!made) {
            std::println(std::cerr, "worldbolt: the window draws on a card, and none can be used: {}", made.error().message);
            return 1;
        }
        card = std::dynamic_pointer_cast<const VulkanBackend>(*made);
    }
    const auto half = compute::Tensor::fromFloats({1, 1}, std::array{0.5F});
    if (!half) {
        return refused(half.error());
    }
    auto flat = card->place(*half);
    if (!flat) {
        return refused(flat.error());
    }
    ShownSession shown{card, run.chosen.learned, std::string{run.chosen.model->name()}};
    run.session->attach(shown);
    // What was placed to prepare the window is not the session's.
    run.beforeRun = run.events->totals();
    SessionScene scene{run, shown, std::move(*flat)};

    const StreamDescription& stream = run.scene.source->description();
    std::println("WorldBolt, a session in a native window (ADR-017). A research workshop: not a medical device.");
    std::println("source      {} ({}x{}, {}), data {}", stream.name, stream.geometry.width, stream.geometry.height, toString(stream.modality),
                 scene.origin());

    // The session, at the rate of its source, until its frames are run, its source ends, a step
    // fails or the window is closed.
    std::jthread stepping{[&](const std::stop_token& stop) {
        const double rate = stream.framesPerSecond > 0.0 ? stream.framesPerSecond : 30.0;
        const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / rate));
        auto next = std::chrono::steady_clock::now();
        std::mutex sleeping;
        std::condition_variable_any woken;
        Progress progress;
        while (!stop.stop_requested() && !progress.over) {
            const auto more = run.session->step();
            if (!more) {
                progress.stopped = std::format("{}: {}", toString(more.error().code), more.error().message);
                progress.over = true;
            } else if (!*more) {
                progress.over = true;
            } else {
                ++progress.steps;
                progress.over = options.frames != 0 && progress.steps >= options.frames;
            }
            progress.statistics = run.metrics.statistics();
            scene.tell(progress);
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
    stepping.request_stop();
    stepping.join();
    if (const auto finished = run.session->finish(); !finished) {
        return refused(finished.error());
    }
    // The summary of a run, with what the engine published of it: the window always gives it a stream.
    std::print("{}", summary(run, options));
    return status;
}

} // namespace worldbolt::app
