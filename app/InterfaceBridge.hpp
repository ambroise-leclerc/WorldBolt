// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the boundary between the workshop and WebFront. A plain header on purpose: the file that
//       includes WebFront is compiled without C++ modules (ADR-004), so what crosses this boundary
//       is made of standard library types only. A file that also imports modules includes this
//       header before its imports.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace worldbolt::app::bridge {

struct Description {
    std::string name;
    std::string modality;
    std::string origin;     ///< "synthetic", "real" or "simulated"
    std::string provenance; ///< the same, or "replayed"
    std::uint32_t width{0};
    std::uint32_t height{0};
    double framesPerSecond{0.0};
    std::string model;      ///< "persistence", "linear", "filter", "recent" or "learned"
    std::string learned;    ///< How to name the learned model, with what identifies it. Empty: none is offered.
};

struct StepReply {
    bool ok{false};
    std::string error;         ///< Set when `ok` is false.
    bool more{false};          ///< False when the source has ended.
    double sequence{0.0};
    bool hasPrediction{false};
    double stepError{0.0};
    double meanError{0.0};
    double scored{0.0};
    double meanPredictionSeconds{0.0}; ///< Mean time the model took to predict a step.
    std::vector<std::uint8_t> observed;
    std::vector<std::uint8_t> predicted;
    std::vector<std::uint8_t> errorImage;
};

struct Outcome {
    bool ok{false};
    std::string error;
};

/// What the page can ask. The implementation is called from the server's thread, one call at a
/// time.
class Backend {
public:
    Backend() = default;
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;
    virtual ~Backend() = default;

    [[nodiscard]] virtual Description describe() = 0;
    [[nodiscard]] virtual StepReply step() = 0;
    [[nodiscard]] virtual Outcome restart(const std::string& model) = 0;
};

/// Serves the page until the user stops it. With `openBrowser`, opens the system browser and
/// returns when Enter is pressed; without it, prints the address and serves until the process is
/// stopped.
void serve(Backend& backend, bool openBrowser);

} // namespace worldbolt::app::bridge
