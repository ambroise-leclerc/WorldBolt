# ADR-006: Inference engine for learned world models

## Status
Proposed (2026-12-23). Not decided: the choice needs the measurements listed under *Verification*.

## Context
The workshop has two predictors that learn nothing. The next step is a learned model behind the
same `WorldModel` interface (ADR-005), first a small JEPA-style predictor, later published
weights. That needs a way to run a trained network from C++23 on a workstation, with or without a
GPU. Training is out of scope: models are trained elsewhere and imported.

What is known and what is not:
- The models of the bibliography are published as PyTorch code and weights when they are
  published at all.
- Whether a given JEPA encoder and predictor export cleanly to an exchange format has not been
  tried here.
- The licences of the candidate engines are permissive (to be confirmed per version when one is
  chosen, ADR-001). The licences of weights are a separate question.

## Medical Device Considerations
- **IEC 62304 (SOUP).** The engine would be the largest SOUP of the workshop after the interface,
  with its own dependencies. Its anomaly list and version policy matter.
- **Determinism.** The same weights and input should give the same output on the same machine, or
  the difference must be bounded and stated; otherwise a measure cannot be reproduced.
- **ISO 14971.** A model file is input data that controls computation: an untrusted model file is
  a hazard and a security concern (IEC 81001-5-1) to be analysed before any model is loaded.
- **Traceability of models.** A learned model must be identified by a digest of its file, and a
  report must name it.

## Decision
Proposed, to be confirmed by a spike:
1. Learned models run through **one engine, confined to one module** that implements `WorldModel`,
   as WebFront is confined (ADR-004).
2. The first candidate is **ONNX Runtime** through its C API, because it loads a standard exchange
   format and does not require Python at run time.
3. A model is loaded only from a file whose SHA-256 digest is recorded, and every report states
   that digest.

## Alternatives Considered
- **LibTorch.** Runs TorchScript directly, closest to how the models are published; a large
  dependency, and its interaction with C++ modules and GCC 16 is unknown.
- **ggml / llama.cpp style runtimes.** Small and dependency-free; each architecture has to be
  re-implemented.
- **A purpose-written engine.** Full control and no SOUP; unrealistic beyond small networks.
- **Calling a Python process.** Simplest for research, and it moves the engine outside what the
  build controls.

## Consequences
### Positive
- The rest of the workshop does not change: a learned model is one more `WorldModel`.

### Negative
- Export to an exchange format can fail or lose operators for a given architecture.

### Risks
- The engine does not build with the toolchain of ADR-002, or needs module scanning off as
  WebFront does.

## Verification
The decision is accepted when a spike shows, for one small encoder-predictor trained elsewhere:
the export, the load from C++, the same output as the training framework within a stated
tolerance, and the figures of the model next to the two reference predictors on the synthetic
stream.
