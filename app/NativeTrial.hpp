// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the trial of the native window (ADR-017, point 10)
// Role: the boundary between the scene, which knows the workshop's modules, and the window, which
//       includes WebFront and is compiled without C++ modules (ADR-004). A plain header on purpose:
//       what crosses it is made of standard library types only. A file that also imports modules
//       includes this header before its imports.

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

namespace worldbolt::app::trial {

/// A format of image an adapter hands over: a DRM fourcc and its modifier.
struct Format {
    std::uint32_t fourcc{0};
    std::uint64_t modifier{0};
};

/// An image drawn on the adapter, as a window imports it. The descriptor stays the scene's, and
/// the image is not drawn again until `Scene::release(ticket)`.
struct Image {
    std::uint32_t width{0};
    std::uint32_t height{0};
    Format format{};
    int descriptor{-1};
    std::uint32_t offset{0};
    std::uint32_t rowBytes{0};
    std::uint64_t ticket{0};
};

/// What the trial shows: the frames of a source, held on an adapter and drawn there. Every
/// function can be called from any thread.
class Scene {
public:
    Scene() = default;
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;
    virtual ~Scene() = default;

    /// The adapter that holds the frames and draws them, with its driver.
    [[nodiscard]] virtual std::string device() const = 0;
    /// The name of the source the frames come from.
    [[nodiscard]] virtual std::string source() const = 0;
    /// The origin of its data: "synthetic", "real" or "simulated" (ADR-010).
    [[nodiscard]] virtual std::string origin() const = 0;
    /// How many frames the scene holds, and at what rate their source gave them.
    [[nodiscard]] virtual std::size_t frames() const = 0;
    [[nodiscard]] virtual double framesPerSecond() const = 0;

    /// Bytes the adapter gave back to host memory since the scene was made: what showing cost in
    /// transfers. Handing over an image moves none.
    [[nodiscard]] virtual std::uint64_t bytesBroughtBack() const = 0;

    /// The formats in which the adapter hands over an image, or why it hands over none.
    [[nodiscard]] virtual std::expected<std::vector<Format>, std::string> formats() const = 0;
    /// A small image of one grey, for a window to prove that it reads what the adapter drew.
    /// `centre` receives its pixel: blue, green, red, alpha in the four bytes of a little-endian word.
    [[nodiscard]] virtual std::expected<Image, std::string> probe(Format format, std::uint32_t& centre) const = 0;
    /// Frame `frame` (counted modulo `frames()`) drawn on the adapter at that size, and handed over.
    [[nodiscard]] virtual std::expected<Image, std::string> draw(std::size_t frame, std::uint32_t width, std::uint32_t height,
                                                                 Format format) const = 0;
    /// Says that the window no longer reads an image.
    virtual void release(std::uint64_t ticket) const = 0;
    /// The same frame as pixels in host memory, four bytes each (blue, green, red, alpha): what a
    /// window that cannot import is given. It costs a transfer from the adapter.
    [[nodiscard]] virtual std::expected<std::vector<std::uint8_t>, std::string> drawToHost(std::size_t frame, std::uint32_t width,
                                                                                         std::uint32_t height) const = 0;
};

struct Options {
    /// How long the trial runs. 0: until its first window is closed.
    double seconds{12.0};
    /// How many images a second each window is given.
    double rate{60.0};
    /// The page lies over the scene, where the display qualifies for it; false: beside it.
    bool overlay{true};
    /// A second window is opened for the source, halfway through the run.
    bool detach{true};
    /// The images go through host memory even where the window could import them.
    bool copy{false};
};

/// What a run of the trial ended with.
inline constexpr int done = 0;
inline constexpr int failed = 1;
/// The machine lacks what the trial needs (GTK 4, WebKitGTK 6, a display): nothing was tried.
inline constexpr int notTried = 77;

/// Opens the window, shows the scene under or beside its page, opens the detached window, and
/// prints what was measured. On the thread of `main`. Defined in NativeTrialWindow.cpp.
int run(const Scene& scene, const Options& options);

} // namespace worldbolt::app::trial
