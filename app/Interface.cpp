// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: gives the interface a Workbench to drive. This file knows the workshop's modules and the
//       plain types of InterfaceBridge.hpp; it does not know WebFront.

#include "InterfaceBridge.hpp"

import std;
import worldbolt.core;
import worldbolt.app.options;
import worldbolt.app.workbench;

namespace worldbolt::app {

namespace {

std::string describe(const Error& error) {
    return std::format("{}: {}", toString(error.code), error.message);
}

/// The name a model kind has on the wire and in the page.
constexpr std::string_view key(ModelKind kind) {
    switch (kind) {
    case ModelKind::Persistence: return "persistence";
    case ModelKind::Linear: return "linear";
    case ModelKind::Learned: return "learned";
    case ModelKind::Shift: return "shift"; // not offered by the page
    case ModelKind::Filter: return "filter";
    case ModelKind::Recent: return "recent";
    }
    return "persistence";
}

class WorkbenchBackend final : public bridge::Backend {
public:
    explicit WorkbenchBackend(std::unique_ptr<Workbench> workbench) : workbench_{std::move(workbench)} {}

    [[nodiscard]] bridge::Description describe() override {
        const StreamDescription& stream = workbench_->stream();
        return {.name = stream.name,
                .modality = std::string{toString(stream.modality)},
                .origin = std::string{toString(stream.origin)},
                .provenance = std::string{toString(stream.provenance)},
                .width = stream.geometry.width,
                .height = stream.geometry.height,
                .framesPerSecond = stream.framesPerSecond,
                .model = std::string{key(workbench_->modelKind())},
                .learned = workbench_->learnedLabel()};
    }

    [[nodiscard]] bridge::StepReply step() override {
        auto view = workbench_->advance();
        bridge::StepReply reply;
        if (!view) {
            reply.error = app::describe(view.error());
            return reply;
        }
        reply.ok = true;
        reply.more = view->more;
        reply.sequence = static_cast<double>(view->sequence);
        reply.hasPrediction = view->hasPrediction;
        reply.stepError = view->stepError;
        reply.meanError = view->meanError;
        reply.scored = static_cast<double>(view->scored);
        reply.meanPredictionSeconds = view->meanPredictionSeconds;
        reply.observed = std::move(view->observed);
        reply.predicted = std::move(view->predicted);
        reply.errorImage = std::move(view->error);
        return reply;
    }

    [[nodiscard]] bridge::Outcome restart(const std::string& model) override {
        std::optional<ModelKind> kind;
        for (const ModelKind candidate : {ModelKind::Persistence, ModelKind::Linear, ModelKind::Filter, ModelKind::Recent, ModelKind::Learned}) {
            if (model == key(candidate)) {
                kind = candidate;
            }
        }
        if (!kind) {
            return {.ok = false, .error = std::format("unknown model '{}'", model)};
        }
        const auto restarted = workbench_->restart(*kind);
        if (!restarted) {
            return {.ok = false, .error = app::describe(restarted.error())};
        }
        return {.ok = true, .error = {}};
    }

private:
    std::unique_ptr<Workbench> workbench_;
};

} // namespace

int runInterface(const Options& options) {
    auto workbench = Workbench::create(options);
    if (!workbench) {
        std::println(std::cerr, "worldbolt: {}", describe(workbench.error()));
        return 1;
    }
    WorkbenchBackend backend{std::move(*workbench)};
    bridge::serve(backend, !options.noBrowser);
    return 0;
}

} // namespace worldbolt::app
