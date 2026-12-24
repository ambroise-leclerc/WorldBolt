// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.engine
// Role: chooses the backend a learned model is computed with, from the command line and from what
//       the machine has, and loads the model. There is no execution plan yet (ADR-012): one
//       backend computes the whole model, in host memory or on one adapter.

export module worldbolt.app.engine;

import std;
import worldbolt.core;
import worldbolt.models.learned;
import worldbolt.sources;
import worldbolt.sources.nifti;
import worldbolt.compute.inventory;
import worldbolt.compute.tensor;
import worldbolt.compute.host;
import worldbolt.compute.backend;
import worldbolt.compute.avx2;
import worldbolt.compute.machine;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.options;

export namespace worldbolt::app {

/// The Vulkan backend on an accelerator of `machine`: the one numbered `accelerator`, or the first
/// card a Vulkan driver shows. Fails with the reason when there is none, or when it cannot compute.
[[nodiscard]] Result<std::shared_ptr<const compute::Backend>> makeVulkanBackend(const compute::Machine& machine,
                                                                               std::optional<std::size_t> accelerator) {
    if (machine.vulkanAdapters == 0) {
        return fail(ErrorCode::Unsupported,
                    machine.vulkanNote.empty() ? std::string{"no Vulkan driver shows an adapter on this machine"} : machine.vulkanNote);
    }
    const auto chosen = accelerator ? accelerator : machine.firstVulkanAccelerator();
    if (!chosen || *chosen >= machine.inventory.accelerators.size()) {
        return fail(ErrorCode::InvalidArgument,
                    std::format("there is no accelerator {} on this machine: --probe lists {}", accelerator.value_or(0),
                                machine.inventory.accelerators.size()));
    }
    const auto adapter = machine.vulkanAdapterOf(*chosen);
    if (!adapter) {
        return fail(ErrorCode::Unsupported, std::format("no Vulkan driver shows accelerator {}", *chosen));
    }
    auto backend = compute::VulkanBackend::create(*adapter, machine.inventory.accelerators[*chosen].domain);
    if (!backend) {
        return std::unexpected(backend.error());
    }
    return std::shared_ptr<const compute::Backend>{std::move(*backend)};
}

/// The backend asked for. `Fastest` chooses among the backends that compute in host memory: AVX2
/// when the machine has it, the reference otherwise. It does not take a card, even where one is
/// faster: which executor is fastest on a machine is a measurement, and the engine does not make
/// it yet (ADR-012). Asking for a backend the machine cannot run fails with the reason.
/// `accelerator` is used by the Vulkan backend only.
[[nodiscard]] Result<std::shared_ptr<const compute::Backend>> makeBackend(BackendKind kind,
                                                                         std::optional<std::size_t> accelerator = {}) {
    if (kind == BackendKind::Reference) {
        return std::make_shared<const compute::ReferenceBackend>();
    }
    if (kind == BackendKind::Vulkan) {
        const auto machine = compute::surveyMachine();
        if (!machine) {
            return std::unexpected(machine.error());
        }
        return makeVulkanBackend(*machine, accelerator);
    }
    const compute::Processor processor = compute::probeProcessor();
    auto avx2 = compute::Avx2Backend::create(processor.vectorUnits);
    if (avx2) {
        return std::shared_ptr<const compute::Backend>{std::move(*avx2)};
    }
    if (kind == BackendKind::Avx2) {
        return std::unexpected(avx2.error());
    }
    return std::make_shared<const compute::ReferenceBackend>();
}

/// "AVX2 backend, float32, host memory", or "Vulkan backend on <adapter> (<driver>), float32,
/// card memory": what a result was computed with.
[[nodiscard]] std::string describeEngine(const compute::Backend& backend) {
    const std::string device = backend.device();
    return std::format("{} backend{}, {}, {}", backend.name(), device.empty() ? std::string{} : " on " + device,
                       compute::toString(backend.precision()),
                       backend.domain() == compute::hostDomain ? "host memory" : "card memory");
}

/// The source the command line asks for, opened at its first frame.
[[nodiscard]] Result<std::unique_ptr<Source>> makeSource(const Options& options) {
    switch (options.source) {
    case SourceKind::Replay: return ReplaySource::open(options.input);
    case SourceKind::Nifti:
        return NiftiSource::open(options.input, {.modality = options.modality, .origin = options.origin, .window = options.window});
    case SourceKind::Synthetic: break;
    }
    return SyntheticUltrasoundSource::create({.geometry = options.geometry, .seed = options.seed});
}

/// The learned model of the given weights on the backend asked for.
[[nodiscard]] Result<std::unique_ptr<PatchPredictor>> loadLearnedModel(const Options& options) {
    auto backend = makeBackend(options.backend, options.adapter);
    if (!backend) {
        return std::unexpected(backend.error());
    }
    return PatchPredictor::load(options.weights, std::move(*backend));
}

} // namespace worldbolt::app
