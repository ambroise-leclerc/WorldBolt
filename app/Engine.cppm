// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.engine
// Role: chooses the backend a learned model is computed with, from the command line and from what
//       the machine has, and loads the model. There is no execution plan yet (ADR-012): one
//       backend computes the whole model, in host memory.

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
import worldbolt.app.options;

export namespace worldbolt::app {

/// The backend asked for. `Fastest` takes AVX2 when the machine has it and the reference
/// otherwise; asking for AVX2 on a machine without it fails with the reason.
[[nodiscard]] Result<std::shared_ptr<const compute::Backend>> makeBackend(BackendKind kind) {
    if (kind == BackendKind::Reference) {
        return std::make_shared<const compute::ReferenceBackend>();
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

/// "AVX2 backend, float32, host memory": what a result was computed with.
[[nodiscard]] std::string describeEngine(const compute::Backend& backend) {
    return std::format("{} backend, {}, host memory", backend.name(), compute::toString(backend.precision()));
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
    auto backend = makeBackend(options.backend);
    if (!backend) {
        return std::unexpected(backend.error());
    }
    return PatchPredictor::load(options.weights, std::move(*backend));
}

} // namespace worldbolt::app
