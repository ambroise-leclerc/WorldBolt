# ADR-021: The engine does not learn yet; training stays in the workshop's own trainer

## Status
Proposed (2026-12-25). Whether the engine learns is a decision of the author's (roadmap, "Decisions
that are the author's"). This record sets down what was measured, the choice it argues for, and
what would reopen it; accepting it, or deciding otherwise, is the author's.

## Context
[ADR-006](ADR-006-compute-engine.md), point 8, made the engine inference only "for now", and said
that training in the engine, with automatic differentiation and optimisers, needed its own record.
[ADR-018](ADR-018-training-in-the-workshops-own-code.md) then took training away from a framework:
new weights are trained by code of the workshop, `worldbolt.training`, on the processor, with the
derivative of one model written by hand. That code is not the engine. The roadmap (T7) asks for
the record: does the engine learn, or does training stay outside it?

What is known, measured on the development machine (24 logical processors, one card):

| | |
|---|---|
| A step of the trainer, 16 samples of 128 x 128, on 24 threads | 27.6 ms |
| The same on one thread | 188.4 ms, 11.8 ms a sample |
| A training of 24,000 steps: versions 4 and 6 | 684 s and 757 s, 28.5 and 31.6 ms a step (models/README) |
| Version 5, the same with twelve judgings in the loop of the arm | 1,191 s |
| Versions 2 and 3, a slightly smaller model, by a framework on the card | about three minutes (ADR-018) |
| The same file on 1 thread and on 24 | the same bytes |
| One prediction of the same model in the engine: the card, AVX2, the reference | 1.3 ms, 6.8 ms, 23 ms |

And what is known that is not a time:
- **The model the trainer trains is the model the engine runs.** Every weights file carries an
  example the trainer computed, which the engine reproduces within the tolerance of its backend
  (ADR-013, APP-TRAIN-001). The two are written twice and compared, not shared.
- **The derivative is written by hand for one model** and checked against finite differences
  (ADR-018, hazard H-47). A second model would need a second derivative.
- **The engine has nine operations, on four backends**, each entered when a model needed it, with
  its reference and its scenario (ADR-006, point 7). None has a derivative.
- **On a card, kernels are recorded and computed together**: an intermediate value is not read
  between two operations without changing the step. A time is, since 2026-12-25: the card writes it
  on its own clock where a part is marked (CMP-EVT-004, MOD-LEARNED-019).

## Medical Device Considerations
- **IEC 62304.** An engine that learns is a second item as large as the first: each operation's
  derivative on each backend, with its tolerance and its scenario, and optimisers whose state is
  part of what a file of weights came from. The trainer of today is one module of plain arrays.
- **ISO 14971.** What makes weights traceable is that a training can be made again, byte for
  byte (H-46): the trainer gives the same file on any number of threads. A training on a card
  would give a file that depends on its driver, as its inference already does within a tolerance
  (H-22, H-25): the property would be lost unless the training stays on the reference.
- **Data provenance.** Unchanged by this record: a weights file names its recordings by their
  digests wherever it was trained.

## Decision
1. **The engine does not learn, for now.** It stays inference: nine operations, their backends,
   their plans. No derivative, no optimiser and no gradient tensor enter it.
2. **Training stays in the workshop's own trainer** (ADR-018), on the processor, in plain arrays,
   deterministic to the byte. It is not a backend and does not go through one.
3. **The two are kept honest by the example in each file**, as today: what the trainer computed,
   the engine reproduces. A model whose example the engine does not reproduce is not a model of
   the workshop.
4. **What reopens this record**, any one of:
   - a training that takes longer than a person waits for: an hour on the development machine,
     where the longest so far took 1,191 s, twenty minutes, with its twelve judgings in the loop;
   - a second family of models to train, the image encoder for one, whose derivative would be
     written by hand a second time: two hand-written derivatives are the sign that one mechanism
     is missing;
   - a model that does not fit the processor's memory with its gradients.
5. **If it is reopened, the reference backend learns first**, and alone: derivatives in 64-bit
   sums, compared with finite differences operation by operation, and a training that still
   gives the same bytes. A card learns only once a measure says the reference is what limits a
   training, and with a stated tolerance against it, as for inference (ADR-006).

## Alternatives Considered
- **The engine learns now**: reverse-mode derivatives of the nine operations on the reference,
  AVX2 and Vulkan backends, and optimisers. It would unify the two implementations of the model.
  Not taken: nothing measured asks for it. A training takes about twelve minutes, where a
  framework on the card took about three for a slightly smaller model: a card would gain a
  factor of a few, on a wait that is short. The model is small, and the engine would more than
  double for a need that has not appeared. An operation enters the
  engine when a model needs it (ADR-006, point 7): so does a derivative.
- **The trainer computes its forward pass with the engine's reference backend**, and keeps its
  own backward pass. It would share half. Not taken: the backward pass needs the intermediate
  values of the forward pass, in the trainer's own layout and in 64-bit sums; taking them from
  tensors of the engine couples the two without removing the hand-written derivative, which is
  the part that can be wrong.
- **A framework for training.** Excluded by ADR-018 and by the direction it follows.
- **Training on the card with hand-written shaders for this one model.** The fastest way to a
  fast training of one model, and the one that leaves the most to redo for the next.

## Consequences
### Positive
- The engine stays what was analysed: inference, on backends whose tolerance is stated.
- A training is still made again byte for byte, on any number of threads.
- The decision names what would change it, in figures.

### Negative
- The model exists twice, in the trainer and in the engine, and a new model has to be written
  twice, with its derivative by hand.
- Training does not use the card: a model ten times larger would train ten times longer, and the
  card that computes its inference in a millisecond would stay idle.
- The window follows a training (roadmap, T7, A8) that the engine's stream of events says
  nothing of: the trainer is not the engine, and publishes through its own callbacks.

### Risks
- A hand-written derivative that is wrong and still lowers a loss (H-47). Its control is
  unchanged: finite differences, and the example the engine reproduces.
- The record is argued from one small model. The first larger one may reopen it at once, which
  point 4 says.

## Verification
- `TRN-GRAD-001`, `TRN-GRAD-002` and `TRN-SAME-001`, of `worldbolt.training`: the derivative
  against finite differences, and the same weights for the same training. `APP-TRAIN-001`: the
  same file on any number of threads, and its example reproduced by the engine.
- Nothing in `src/compute` computes a derivative: checked by reading, when this record was
  written.
- The figures of the Context: measured on 2026-12-25 on the development machine, a training of
  200 steps for the trainer, a session in the window for the predictions.
