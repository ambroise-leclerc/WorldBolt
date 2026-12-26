// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: what the scenarios of the scene of a session share: a conductor to ask, its beats, and the
//       controls the scene describes. Included after the modules it names are imported, and after
//       NativeWindow.hpp and SessionScene.hpp.

#pragma once

namespace worldbolt::test {

using namespace worldbolt::app;
using speclab::core::Assertions;

inline const std::filesystem::path sixth = std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors";

/// The conductor of `options`, or nothing where the machine lacks what it needs, a card to draw
/// or the simulator of the arm: the refusal was then checked.
inline std::unique_ptr<Conductor> conducting(const Options& options) {
    auto conductor = Conductor::create(options, std::make_shared<EventStream>());
    if (!conductor) {
        Assertions::require(conductor.error().code == ErrorCode::Unsupported && !conductor.error().message.empty(),
                            "only what the machine lacks refuses, with its reason: {}", conductor.error().message);
        return nullptr;
    }
    return std::move(*conductor);
}

inline void beats(Conductor& conductor, int steps) {
    for (int step = 0; step < steps; ++step) {
        const auto done = conductor.tick();
        Assertions::require(done.has_value(), "a beat must not fail: {}", done ? "" : done.error().message);
    }
}

/// The control of a name, which has to be described once.
inline window::Control controlOf(const window::Scene& scene, std::string_view id) {
    const auto controls = scene.controls();
    const auto found = std::ranges::find(controls, id, [](const window::Control& control) { return std::string_view{control.id}; });
    Assertions::require(found != controls.end() && std::ranges::count(controls, id, [](const window::Control& control) { return std::string_view{control.id}; }) == 1,
                        "the control '{}' is described once", id);
    return *found;
}

inline bool described(const window::Scene& scene, std::string_view id) {
    return std::ranges::contains(scene.controls(), id, [](const window::Control& control) { return std::string_view{control.id}; });
}

} // namespace worldbolt::test
