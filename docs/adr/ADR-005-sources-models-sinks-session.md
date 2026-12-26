# ADR-005: Sources, models, sinks and the session that connects them

## Status
Accepted (2026-12-23)

## Context
The workshop must take frames from very different places (a procedure, a device, a physical
simulation, a recording), give them to very different predictors, and send what happens to very
different outputs (a file, a measure, a page, a simulated robot), in any combination. It must also
make one thing hard to get wrong: comparing a prediction with a frame the model had already seen.
The review of medical world models in the bibliography found few studies with a strict empirical
evaluation; VLA-JEPA names the specific fault, information leakage, and avoids it by construction.

## Medical Device Considerations
- **IEC 62304 §5.3.1 and §5.3.2.** These interfaces are the software architecture: the items and
  what crosses between them (SAD, sections 2 and 3).
- **ISO 14971.** A figure that flatters a model is the main hazard of an evaluation tool
  (hazards H-02 and H-03). The order of a step and the reference predictors are its risk controls.
- **Errors.** No exception crosses a module boundary on purpose; every fallible function returns
  `Result<T>`. An end of stream is a value (`EndOfStream`), distinct from a failure.

## Decision
1. Six named modules, each importing only those before it:
   `worldbolt.core`, `worldbolt.recording`, `worldbolt.sources`, `worldbolt.models`,
   `worldbolt.sinks`, `worldbolt.session`.
2. **`Source`** produces the frames of one stream in order and describes the stream.
   **`WorldModel`** observes frames and predicts the frame `horizon` steps ahead, in image space.
   **`Sink`** receives each step: the observed frame and, when there is one, the prediction that
   had been made for it.
3. **`Session`** runs a step in a fixed order: the model predicts, the sinks receive the observed
   frame with that prediction, then the model observes the frame. **A model never sees a frame
   before it is scored on it.**
4. A frame is a row-major grid of intensities in [0, 1] as 32-bit floats, with its sequence number
   and its time since the start of the stream.
5. Two **reference predictors** are part of the workshop and are not optional: persistence (the
   next frame is the last one) and linear extrapolation. A learned model's figures are reported
   next to theirs on the same stream. *(added on 2026-12-26)* A third is fitted on the session
   itself, a filter of the pixels around each in the last two frames: persistence repeats the
   noise of a frame, so a model can be below it by averaging that noise and nothing else.
6. New kinds of source, model or sink implement these interfaces. A change to an interface is a
   new ADR.

## Alternatives Considered
- **A general dataflow graph** with typed ports. More flexible, and the order of a step would
  become a property of each graph instead of a guarantee of the workshop.
- **A model interface in latent space** (encode, predict, decode). It suits a JEPA, but a latent
  cannot be compared between two models. The interface stays in image space; a latent model
  decodes before it answers (ADR-006 will say how its latent measures are exposed).
- **Callbacks instead of pull.** A source that pushes frames needs threads and back-pressure in
  the core. Sources are pulled; a live source buffers on its side.

## Consequences
### Positive
- Any source works with any model and any sink, and the specifications use small fakes for each.
- The measured error of persistence on the synthetic phantom (mean squared error 0.0028 over 120
  frames at 128 x 128, seed 1) is a floor every model can be compared with. Linear extrapolation
  does worse there (0.0041): it doubles the frame-to-frame noise. That it loses is the point of
  having it.

### Negative
- One prediction horizon per step for now (the next frame). Multi-step rollouts need an extension
  of `Step`.
- Frames are 2D and single-channel. Volumes, colour and Doppler need a new frame type.
- Actions are not modelled yet: an action-conditioned model needs the action in `observe` and
  `predict` (ADR-007).

### Risks
- Mean squared error and PSNR reward blur and say nothing of clinical relevance. They are the
  first measures, not the last; task-level measures come with the first use case.

## Verification
`session_spec` checks the order of a step with a journal shared by a fake model and a fake sink,
and checks the figures on streams whose answer is known. `models_spec` checks both predictors.
