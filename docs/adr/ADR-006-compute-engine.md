# ADR-006: A compute engine of WorldBolt's own, flexible by design

## Status
Accepted (2026-12-23). It replaces the first text of this record, which proposed ONNX Runtime and
was never accepted. ADR-012 completes it: how a model is placed across backends and memories.
Nothing of what it decides is implemented at this date.

## Context
The workshop exists to experiment with every kind of world model and to build bricks that can be
reused and assembled: encoders, predictors, maskings, decoders. An external inference runtime
works against that purpose. It runs a model as one opaque file; the model can be executed, not
taken apart and put together differently.

What was found when the first text of this record was reconsidered:
- **Hardware.** The machines at hand are an AMD Radeon AI PRO R9700 under Linux and an Apple M2.
  According to the vendors' documentation read on 2026-12-23, ONNX Runtime reaches the first
  through the MIGraphX provider on the ROCm stack (ONNX Runtime's own ROCm provider has been
  removed, and AMD's pages disagree on whether Radeon cards are covered) and the second through
  the CoreML provider, whose operator coverage is partial. That is two different stacks for two
  machines. None of it was tried here.
- **The development machine's processor** (Ryzen 9 3900X) has AVX2 and no AVX-512: an AVX-512
  backend could not be verified on it.
- **MduX has already decided to own its inference engine** (its ADR-008), under the constraints of
  a device: arithmetic identical bit for bit, a normative order of summation, no heap, a fixed
  list of architectures, models baked offline into verified packages.

WorldBolt takes the first half of that decision and not the second. It is a research workshop
(ADR-009): it has no device to run on and no arithmetic to certify. Its engine is free to be
dynamic, to allocate, to change, and to compute with as little precision as an experiment
tolerates.

## Medical Device Considerations
- **This engine is deliberately not a device engine.** Its results are not reproducible bit for
  bit across backends or precisions, it allocates freely, and its set of operations changes. A
  manufacturer who wants inference in a device should look at MduX's engine, not at this one.
  Reusing this engine in a device would mean re-specifying it, not qualifying it.
- **IEC 62304 (SOUP).** No inference runtime is linked, so the largest SOUP item the first text
  foresaw does not appear. The engine is the project's own software. A GPU backend will bring the
  Vulkan loader and the graphics driver into the SOUP list when it arrives.
- **ISO 14971.** Freedom on precision and backends creates two ways to be wrong, to be added to the
  risk file with the engine: comparing two figures that were computed with different backends or
  precisions as if they were comparable, and a low precision that degrades a model without anyone
  noticing. The controls are in the decision: a reference backend, stated tolerances, and results
  that name the backend and the precision they were computed with.
- **IEC 81001-5-1.** A weights file is untrusted input: every size read from it is bounded before
  it is used, as for a recording (ADR-011).
- **Traceability of models.** A weights file is identified by its SHA-256 digest, and every result
  states it.

## Decision
1. **WorldBolt has its own compute engine.** No external inference runtime is linked. The engine is
   a family of modules below `worldbolt.models`: tensors, operations, backends, the bricks built
   from them, and what places a model on a machine (ADR-012).
2. **Dynamic.** A tensor's shape and element type are known at run time. A model is assembled in
   code, at run time, from bricks; there is no baking step, no closed list of architectures and no
   restriction on allocation.
3. **Precision is a parameter of an experiment, not a guarantee of the engine.** A tensor carries
   its element type. 32-bit floats come first; lower precisions (16-bit floats, 8-bit integers,
   others) are added when an experiment needs them. A brick may run at the lowest precision that
   keeps what is measured within the tolerance the experiment sets.
   *(added on 2026-12-25)* 16-bit floats enter as a precision a backend keeps to, before any
   tensor is stored in them: the half-precision backend is the reference with what it is given
   and what each operation gives rounded to the nearest half (roadmap, E4). It is no faster. It
   is there so that what the precision costs a model is measured, on images and on a task, before
   a backend is written to gain from it; and it measures a lower bound, since the sums inside an
   operation are still the reference's. The Vulkan backend then holds its tensors in them on an
   adapter that computes in them, and sums in them by runs of 64 products; it is compared with the
   half-precision backend, within tolerances of its own. In host memory a tensor remains one of
   32-bit floats.
4. **A reference backend defines each operation.** It is scalar, portable, in 32-bit floats, and
   written to be read. Every other backend and every other precision is tested against it within a
   tolerance stated in the test, per operation. Backends are not required to agree bit for bit.
5. **Backends, in this order:** the scalar reference; AVX2; Vulkan compute, as the one GPU backend,
   which reaches AMD and Nvidia cards directly; NEON when an ARM platform is added, which needs
   its own record (ADR-002). **AVX-512, CUDA and ROCm are not written** until a measurement shows
   what they would bring and a machine exists to verify them. The backend interface must not
   prevent adding them.
6. **Backends are assembled at run time by an execution plan** (ADR-012): one model may run on
   several of them. **Every result states its plan, the backends and the precisions it was
   computed with**, next to the digest of the weights.
7. **An operation enters the engine when a model of the workshop needs it**, with its reference
   implementation and its test. The engine is not built ahead of its use.
8. **Inference only, for now.** Weights are trained elsewhere and imported from safetensors files.
   Training in the engine (automatic differentiation, optimisers) is not excluded and is not
   decided here: it needs its own record. Since [ADR-018](ADR-018-training-in-the-workshops-own-code.md)
   weights are trained by code of the workshop that is not the engine: this point stands.
   [ADR-021](ADR-021-the-engine-does-not-learn-yet.md), accepted on 2026-12-25, is that
   record: the engine is left as it is, and it says what would reopen the question.
9. A learned model implements `WorldModel` and is scored in image space like any other (ADR-005).
   A model that predicts in a latent space may also expose its latents as tensors, for inspection
   and for measures of its own; they are never the basis of a comparison between two models.
   The patch predictor does (`PatchPredictor::latents`), and one measure is made of them: whether
   the phase of the simulated cavity's cycle can be told from them (`worldbolt-train --latents`).
10. *(added on 2026-12-24)* **The operations of a transformer enter with the model that needs
    them** (roadmap, W2): an image encoder made of blocks of attention and perceptrons
    (`worldbolt.models.vision`), which is not a world model and is there to be compared, later,
    with what a publisher's code gives of published weights. Two operations enter with it: the
    normalisation of the rows of a matrix, and attention with several heads, which holds its
    products, their softmax and the sum they weigh in one operation, as a model uses them. What
    the encoder needs besides, the engine had: a patch becomes a token by a linear layer, the
    token of the image and the positions are one matrix added to the tokens, and the scale of a
    half of a block is folded into the layer before it. An operation of a transformer is defined
    by the reference backend first; a backend that does not compute it refuses it, and computes
    it once it has its scenario against the reference. The AVX2 backend computes attention with
    the kernel of its linear layer, the softmax between its two products in 64-bit floats, and
    normalises rows as the reference does. The Vulkan backend has four kernels for the two: one
    normalises a row for each invocation, and attention is three kernels, each on what the one
    before left on the card. Their tolerances are stated in the backends and held on every
    adapter of the development machine.
11. *(added on 2026-12-25)* **A position told by turning is an operation; which position is a
    brick.** The video encoder (roadmap, W4) adds no position to a token: it turns the queries and
    the keys of each attention. The engine has one operation for it, `turnPairs`, which is given a
    cosine and a sine for each column, and the brick `PlaceTurns` makes them from the time, the
    row and the column of a token. The operation does not take one angle for each pair, as a
    rotation would: the published model it is for has two, and with one the engine would compute
    another model.
12. *(added on 2026-12-26)* **A place told by a bias is an operation too, and its table a brick.** The
    encoder USFM (roadmap, W5) tells no token its position and turns none: it adds to the product of
    two tokens a number that depends on how far apart they are. `biasedAttention` takes that number for
    each head, each query and each key, and knows nothing of an image; the brick `PlacesApart` makes
    them from the table of the weights. It is an operation of its own and not an attention with an
    operand that may be missing, so that a backend that does not compute it says so. Every backend
    computes it; the Vulkan one adds the bias to its products where they are, by a kernel between the
    products and the softmax, so that a plan counts no more memory for it than the bias itself.

## Alternatives Considered
- **ONNX Runtime** (the first text of this record). A model is an opaque graph; two vendor stacks
  for the two machines at hand; a large SOUP item. Still the practical choice for someone who only
  wants to run a published model.
- **LibTorch.** Runs models as published, and is larger still; the same opacity for the purpose of
  assembling bricks.
- **A ggml-style runtime as a dependency.** The closest in spirit (own tensors, CPU and GPU
  backends), but its tensor and graph are its own design, and the bricks would be written against
  someone else's interface.
- **Reusing `mdux.ml` as it is.** Built for the opposite constraints: fixed architectures, baked
  packages, bit-exact arithmetic. Its safetensors reader and its way of testing against golden
  vectors are worth taking; its runtime is not the right shape.
- **Calling a Python process.** Moves the model outside what the build controls.
- **All backends from the start.** Each backend multiplies the work, and above all the
  verification, by the number of operations.

## Consequences
### Positive
- A world model is an assembly that can be changed one brick at a time, which is what the workshop
  is for.
- One GPU backend for every card at hand, and no vendor stack to install.
- No SOUP for inference.
- Low precision becomes something the workshop can measure, not something it must avoid.

### Negative
- Every operation has to be written, in every backend that supports it.
- For a long time the engine will be slower than vendor libraries on large models.
- A published model cannot be loaded as it is: its architecture has to be rebuilt from bricks and
  its weights mapped to them.
- No training: a model that needs fine-tuning is fine-tuned elsewhere.

### Risks
- **The engine absorbs the project.** Point 7 is the control: no operation without a model that
  needs it.
- **A Vulkan compute backend is a large piece of work** (shaders, memory, synchronisation), and
  whether it runs on the Apple M2 through a translation layer is expected, not verified.
- **A rebuilt model silently differs from the published one.** The first milestone below exists to
  catch that.

## Verification
This record is applied when:
- each operation has a test of its reference implementation against values computed independently;
- each other backend and precision is tested against the reference within a stated tolerance;
- a first small encoder-predictor, with weights imported from a safetensors file, gives on the
  reference backend the output of the framework it was trained with, within a stated tolerance,
  and its figures are reported next to those of the two reference predictors on the synthetic
  stream.
