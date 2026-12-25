// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the trial of the native window (ADR-017, point 10)
// Role: the scene of the trial and its command line. The window is the workshop's (NativeWindow.cpp);
//       the trial shows it a scene of its own and asks it for its measures. The scene is a loop of frames of the
//       simulated source (ADR-016), placed once on an adapter and drawn there by the Vulkan
//       backend: a window is handed each image without it coming back to host memory. This file
//       knows the workshop's modules and the plain types of NativeWindow.hpp; it does not know
//       WebFront.
//
// A trial, not the application: it measures whether the route of ADR-017 holds on a machine. What
// it shows is simulated, and nothing it draws is a figure of an experiment.

#include "NativeWindow.hpp"

import std;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.compute.tensor;
import worldbolt.compute.backend;
import worldbolt.compute.machine;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.engine;

namespace {

using namespace worldbolt;
namespace window = worldbolt::app::window;

/// Frames of a source, on an adapter.
class HeldScene final : public window::Scene {
public:
    /// `detachAfter` is when the second window is asked for, in seconds after the first image was
    /// drawn for a window. Negative: never.
    HeldScene(std::shared_ptr<const compute::VulkanBackend> backend, StreamDescription description, std::vector<compute::Tensor> frames,
              compute::Tensor flat, double detachAfter)
        : backend_{std::move(backend)}, description_{std::move(description)}, frames_{std::move(frames)}, flat_{std::move(flat)},
          detachAfter_{detachAfter} {}

    [[nodiscard]] std::string device() const override { return backend_->device(); }
    [[nodiscard]] std::string origin() const override { return std::string{toString(description_.origin)}; }
    [[nodiscard]] std::vector<window::Row> facts(const window::View&) const override {
        return {{"Source", description_.name, false},
                {"Frames", std::format("{} in a loop, {:g} a second", frames_.size(), description_.framesPerSecond), false}};
    }
    [[nodiscard]] std::vector<window::Row> figures(const window::View&) const override { return {}; }
    [[nodiscard]] std::vector<window::Caption> captions(const window::View&, std::uint32_t, std::uint32_t) const override {
        return {{.text = description_.name, .x = 0.0, .y = 0.0, .width = 1.0, .height = 1.0}};
    }
    /// The second window of the trial: the same loop of frames, asked for once, at its time.
    [[nodiscard]] std::vector<window::DetachedView> detached() const override {
        const std::int64_t first = firstDrawn_.load();
        const std::int64_t now = std::chrono::steady_clock::now().time_since_epoch().count();
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::duration{now - first}).count();
        if (detachAfter_ < 0.0 || first == 0 || elapsed < detachAfter_ || closed_.load()) {
            return {};
        }
        return {{.view = "source",
                 .title = "WorldBolt - source, detached",
                 .heading = "a device of the experiment, taken out of the machine",
                 .note = "A source is a device of the experiment: its window can be taken out of the machine's."}};
    }
    void closed(const window::View&) const override { closed_ = true; }
    void point(const window::View&, double, double) const override {} // the scene of the trial has nothing to point at
    // The trial shows and measures: it has nothing to command, to chart or to keep.
    [[nodiscard]] std::vector<window::Control> controls() const override { return {}; }
    [[nodiscard]] std::expected<void, std::string> act(const std::string&, const std::string&) const override {
        return std::unexpected("the trial has no control");
    }
    [[nodiscard]] std::vector<window::Chart> charts() const override { return {}; }
    [[nodiscard]] std::vector<window::Inset> insets() const override { return {}; }
    void placeInset(const std::string&, bool, double, double, double, double) const override {}
    [[nodiscard]] std::string places(const std::string&) const override { return {}; }
    [[nodiscard]] bool keepPlaces(const std::string&, const std::string&) const override { return false; }
    [[nodiscard]] std::uint64_t bytesBroughtBack() const override { return broughtBack_.load(); }
    [[nodiscard]] std::size_t frames() const noexcept { return frames_.size(); }

    [[nodiscard]] std::expected<std::vector<window::Format>, std::string> formats() const override {
        const auto formats = backend_->exportFormats();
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
        centre = 0xFF000000U | (probeGrey << 16) | (probeGrey << 8) | probeGrey;
        return handedOver(backend_->exportImage(flat_, 64, 64, {.fourcc = format.fourcc, .modifier = format.modifier}));
    }

    [[nodiscard]] std::expected<window::Image, std::string> draw(const window::View&, std::uint32_t width, std::uint32_t height,
                                                                 window::Format format) const override {
        return handedOver(backend_->exportImage(frames_[now()], width, height, {.fourcc = format.fourcc, .modifier = format.modifier}));
    }

    void release(std::uint64_t ticket) const override { backend_->releaseImage(ticket); }

    [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> drawToHost(const window::View&, std::uint32_t width,
                                                                                 std::uint32_t height) const override {
        auto pixels = backend_->drawToHost(frames_[now()], width, height);
        if (!pixels) {
            return std::unexpected(pixels.error().message);
        }
        broughtBack_ += pixels->size();
        return std::move(*pixels);
    }

    /// The grey of the probe: what the kernel draws for 0.5.
    static constexpr std::uint32_t probeGrey = 128;

private:
    /// The frame of the loop that is the source's at this instant: the loop plays at the source's rate.
    /// The first frame asked starts the time after which the second window is wanted.
    [[nodiscard]] std::size_t now() const {
        std::int64_t never = 0;
        firstDrawn_.compare_exchange_strong(never, std::chrono::steady_clock::now().time_since_epoch().count());
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
        return static_cast<std::size_t>(elapsed * description_.framesPerSecond) % frames_.size();
    }

    static std::expected<window::Image, std::string> handedOver(const Result<compute::VulkanBackend::ExportedImage>& image) {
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

    std::shared_ptr<const compute::VulkanBackend> backend_;
    StreamDescription description_;
    std::vector<compute::Tensor> frames_;
    compute::Tensor flat_;
    std::chrono::steady_clock::time_point started_{std::chrono::steady_clock::now()};
    mutable std::atomic<std::uint64_t> broughtBack_{0};
    double detachAfter_;
    mutable std::atomic<std::int64_t> firstDrawn_{0}; ///< When the first frame was drawn for a window, on the steady clock. 0: not yet.
    mutable std::atomic<bool> closed_{false};
};

struct CommandLine {
    window::Options options{.title = "WorldBolt - native window trial",
                            .heading = "trial of the native window",
                            .seconds = 12.0,
                            .report = true};
    bool detach{true};
    std::optional<std::size_t> accelerator{};
    std::uint32_t side{256};
    bool help{false};
};

constexpr std::string_view usage = R"(worldbolt-native-trial: the trial of the native window (ADR-017)

  --seconds S     how long the trial runs (default 12); 0: until the first window is closed
  --rate R        images a second given to each window (default 60)
  --beside        the page beside the scene, without trying to draw it over
  --no-detach     no second window for the source
  --copy          the images go through host memory even where the window could import them
  --accelerator N the accelerator that holds and draws the frames (default: the first card)
  --side N        the side of the frames of the simulated source, in pixels (default 256)

It ends with 0 when frames were shown, with 77 when the machine lacks what it needs (a Vulkan
adapter, GTK 4, WebKitGTK 6, a display), and with 1 when something failed.
)";

Result<CommandLine> parse(std::span<const std::string_view> arguments) {
    CommandLine line;
    const auto number = [&](std::size_t& at, std::string_view name) -> Result<double> {
        if (at + 1 >= arguments.size()) {
            return fail(ErrorCode::InvalidArgument, std::format("{} needs a value", name));
        }
        const std::string_view text = arguments[++at];
        double value = 0.0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (error != std::errc{} || end != text.data() + text.size() || value < 0.0) {
            return fail(ErrorCode::InvalidArgument, std::format("{} needs a number that is not negative, not '{}'", name, text));
        }
        return value;
    };
    for (std::size_t at = 0; at < arguments.size(); ++at) {
        const std::string_view argument = arguments[at];
        if (argument == "--help" || argument == "-h") {
            line.help = true;
        } else if (argument == "--beside") {
            line.options.overlay = false;
        } else if (argument == "--no-detach") {
            line.detach = false;
        } else if (argument == "--copy") {
            line.options.copy = true;
        } else if (argument == "--seconds" || argument == "--rate" || argument == "--accelerator" || argument == "--side") {
            const auto value = number(at, argument);
            if (!value) {
                return std::unexpected(value.error());
            }
            if (argument == "--seconds") {
                line.options.seconds = *value;
            } else if (argument == "--rate") {
                if (*value < 1.0 || *value > 1000.0) {
                    return fail(ErrorCode::InvalidArgument, "--rate is between 1 and 1000");
                }
                line.options.rate = *value;
            } else if (argument == "--accelerator") {
                line.accelerator = static_cast<std::size_t>(*value);
            } else {
                if (*value < 32.0 || *value > 1024.0) {
                    return fail(ErrorCode::InvalidArgument, "--side is between 32 and 1024");
                }
                line.side = static_cast<std::uint32_t>(*value);
            }
        } else {
            return fail(ErrorCode::InvalidArgument, std::format("unknown option '{}': --help lists them", argument));
        }
    }
    return line;
}

/// A loop of the simulated source, on the adapter: three pulsations of the cavity under a probe
/// that sweeps once across and back, so that the last frame is followed by the first.
Result<std::unique_ptr<HeldScene>> makeScene(const CommandLine& line, double detachAfter) {
    const auto machine = compute::surveyMachine();
    if (!machine) {
        return std::unexpected(machine.error());
    }
    const auto made = app::makeVulkanBackend(*machine, line.accelerator);
    if (!made) {
        return std::unexpected(made.error());
    }
    auto backend = std::dynamic_pointer_cast<const compute::VulkanBackend>(*made);
    if (!backend) {
        return fail(ErrorCode::Unsupported, "the backend of the adapter is not the Vulkan backend");
    }
    SimulatedUltrasoundConfig config;
    config.geometry = {line.side, line.side};
    const double loopSeconds = 3.0 / config.cyclesPerSecond;
    config.frameCount = static_cast<std::uint64_t>(std::llround(loopSeconds * config.framesPerSecond));
    const auto source = SimulatedUltrasoundSource::create(config, std::make_shared<SweepingProbe>(0.004, loopSeconds));
    if (!source) {
        return std::unexpected(source.error());
    }
    std::vector<compute::Tensor> frames;
    for (std::uint64_t i = 0; i < config.frameCount; ++i) {
        const auto frame = (*source)->next();
        if (!frame) {
            return std::unexpected(frame.error());
        }
        const auto readable = compute::Tensor::fromFloats({line.side, line.side}, frame->pixels());
        if (!readable) {
            return std::unexpected(readable.error());
        }
        auto placed = backend->place(*readable);
        if (!placed) {
            return std::unexpected(placed.error());
        }
        frames.push_back(std::move(*placed));
    }
    const auto half = compute::Tensor::fromFloats({1, 1}, std::array{0.5F});
    if (!half) {
        return std::unexpected(half.error());
    }
    auto flat = backend->place(*half);
    if (!flat) {
        return std::unexpected(flat.error());
    }
    return std::make_unique<HeldScene>(std::move(backend), (*source)->description(), std::move(frames), std::move(*flat), detachAfter);
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string_view> arguments;
    for (int i = 1; i < argc; ++i) {
        arguments.emplace_back(argv[i]);
    }
    const auto line = parse(arguments);
    if (!line) {
        std::println(std::cerr, "worldbolt-native-trial: {}", line.error().message);
        return window::failed;
    }
    if (line->help) {
        std::print("{}", usage);
        return window::done;
    }
    std::println("WorldBolt, trial of the native window (ADR-017). A research workshop: not a medical device.");
    const auto started = std::chrono::steady_clock::now();
    // The second window opens halfway through; in a run without an end, three seconds in. The time
    // it takes to make the scene is before both.
    const double detachAfter = !line->detach ? -1.0 : line->options.seconds > 0.0 ? line->options.seconds / 2.0 : 3.0;
    const auto scene = makeScene(*line, detachAfter);
    if (!scene) {
        std::println(std::cerr, "worldbolt-native-trial: no scene: {}", scene.error().message);
        return scene.error().code == ErrorCode::Unsupported ? window::notShown : window::failed;
    }
    const double preparing = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::println("scene: {} frames of {}x{} of the simulated source, origin {}, held on {} ({:.1f} s to compute and place them)",
                 (*scene)->frames(), line->side, line->side, (*scene)->origin(), (*scene)->device(), preparing);
    return window::run(**scene, line->options);
}
