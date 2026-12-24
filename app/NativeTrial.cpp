// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the trial of the native window (ADR-017, point 10)
// Role: the scene of the trial and its command line. The scene is a loop of frames of the
//       simulated source (ADR-016), placed once on an adapter and drawn there by the Vulkan
//       backend: a window is handed each image without it coming back to host memory. This file
//       knows the workshop's modules and the plain types of NativeTrial.hpp; it does not know
//       WebFront.
//
// A trial, not the application: it measures whether the route of ADR-017 holds on a machine. What
// it shows is simulated, and nothing it draws is a figure of an experiment.

#include "NativeTrial.hpp"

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
namespace trial = worldbolt::app::trial;

/// Frames of a source, on an adapter.
class HeldScene final : public trial::Scene {
public:
    HeldScene(std::shared_ptr<const compute::VulkanBackend> backend, StreamDescription description, std::vector<compute::Tensor> frames,
              compute::Tensor flat)
        : backend_{std::move(backend)}, description_{std::move(description)}, frames_{std::move(frames)}, flat_{std::move(flat)} {}

    [[nodiscard]] std::string device() const override { return backend_->device(); }
    [[nodiscard]] std::string source() const override { return description_.name; }
    [[nodiscard]] std::string origin() const override { return std::string{toString(description_.origin)}; }
    [[nodiscard]] std::size_t frames() const override { return frames_.size(); }
    [[nodiscard]] double framesPerSecond() const override { return description_.framesPerSecond; }
    [[nodiscard]] std::uint64_t bytesBroughtBack() const override { return backend_->activity().bytesFetched; }

    [[nodiscard]] std::expected<std::vector<trial::Format>, std::string> formats() const override {
        const auto formats = backend_->exportFormats();
        if (!formats) {
            return std::unexpected(formats.error().message);
        }
        std::vector<trial::Format> result;
        for (const auto& format : *formats) {
            result.push_back({.fourcc = format.fourcc, .modifier = format.modifier});
        }
        return result;
    }

    [[nodiscard]] std::expected<trial::Image, std::string> probe(trial::Format format, std::uint32_t& centre) const override {
        centre = 0xFF000000U | (probeGrey << 16) | (probeGrey << 8) | probeGrey;
        return handedOver(backend_->exportImage(flat_, 64, 64, {.fourcc = format.fourcc, .modifier = format.modifier}));
    }

    [[nodiscard]] std::expected<trial::Image, std::string> draw(std::size_t frame, std::uint32_t width, std::uint32_t height,
                                                                trial::Format format) const override {
        return handedOver(
            backend_->exportImage(frames_[frame % frames_.size()], width, height, {.fourcc = format.fourcc, .modifier = format.modifier}));
    }

    void release(std::uint64_t ticket) const override { backend_->releaseImage(ticket); }

    [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> drawToHost(std::size_t frame, std::uint32_t width,
                                                                                 std::uint32_t height) const override {
        auto pixels = backend_->drawToHost(frames_[frame % frames_.size()], width, height);
        if (!pixels) {
            return std::unexpected(pixels.error().message);
        }
        return std::move(*pixels);
    }

    /// The grey of the probe: what the kernel draws for 0.5.
    static constexpr std::uint32_t probeGrey = 128;

private:
    static std::expected<trial::Image, std::string> handedOver(const Result<compute::VulkanBackend::ExportedImage>& image) {
        if (!image) {
            return std::unexpected(image.error().message);
        }
        return trial::Image{.width = image->width,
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
};

struct CommandLine {
    trial::Options options{};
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
            line.options.detach = false;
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
Result<std::unique_ptr<HeldScene>> makeScene(const CommandLine& line) {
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
    return std::make_unique<HeldScene>(std::move(backend), (*source)->description(), std::move(frames), std::move(*flat));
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
        return trial::failed;
    }
    if (line->help) {
        std::print("{}", usage);
        return trial::done;
    }
    std::println("WorldBolt, trial of the native window (ADR-017). A research workshop: not a medical device.");
    const auto started = std::chrono::steady_clock::now();
    const auto scene = makeScene(*line);
    if (!scene) {
        std::println(std::cerr, "worldbolt-native-trial: no scene: {}", scene.error().message);
        return scene.error().code == ErrorCode::Unsupported ? trial::notTried : trial::failed;
    }
    const double preparing = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::println("scene: {} frames of {}x{} from '{}', origin {}, held on {} ({:.1f} s to compute and place them)", (*scene)->frames(),
                 line->side, line->side, (*scene)->source(), (*scene)->origin(), (*scene)->device(), preparing);
    return trial::run(**scene, line->options);
}
