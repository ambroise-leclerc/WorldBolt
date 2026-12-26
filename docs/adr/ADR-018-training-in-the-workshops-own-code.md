# ADR-018: New weights are trained by the workshop's own code

## Status
Accepted (2026-12-24). It follows a direction the author gave that day: avoid Python
dependencies as far as possible, and more generally dependencies that make the regulatory analysis
of the workshop hard.

## Context
The first three versions of the patch predictor were trained by a Python script with PyTorch
(`tools/train/train_patch_predictor.py`, ADR-013). The engine computes inference only, and
[ADR-006](ADR-006-compute-engine.md), point 8, left training to "elsewhere" without deciding more.

Telling a learned model how the probe moves (roadmap, T3) needs a new architecture and a new
training. Extending the script would have kept what was already uncomfortable:

- **The model is written twice, in two languages.** The script holds it for PyTorch, the engine
  for itself; one example carried by the weights is all that ties the two.
- **What trains a configuration item is not under the project's control.** The framework on the
  development machine is a nightly build for one vendor's cards. Its version is written in the
  weights and cannot be pinned by the build.
- **A training was the same twice by observation, not by design** (models, versions 2 and 3):
  nothing was claimed for another machine, driver or version of the framework.
- **A framework is a large item of software of unknown provenance** for one small model of
  95,000 weights whose derivative fits on a page.

## Medical Device Considerations
- **IEC 62304.** Weights are configuration items (ADR-013), and the tool that produces them is
  part of how they are verified. A tool written in the project is under its configuration
  management, its warnings and its scenarios; a framework is an item of unknown provenance that
  can only be checked through what it produced. The framework stays in the SOUP list for the three
  files it trained, and for nothing new.
- **ISO 14971.** Weights that cannot be made again cannot be investigated when a model misbehaves
  (hazard H-46). A derivative written by hand can be wrong in a way the loss still goes down with
  (hazard H-47).
- **IEC 81001-5-1.** Fewer things are installed and run to make a model. Nothing of a training
  framework is loaded: the trainer reads recordings and writes safetensors.
- **This is still not a medical device** (ADR-009). The trainer makes research models from
  simulated and synthetic recordings.

## Decision
1. **New weights are trained by `worldbolt-train`**, written in C++ in this repository
   (`worldbolt.training`, `worldbolt.app.train`), with no dependency beyond the standard library.
   Judging a candidate as a guide of the simulated arm (`--loop`, `--judge`: roadmap, T4) uses
   the simulator the workshop already has for that arm (ADR-007); a build without it trains all
   the same and refuses to judge, with the reason. A second rule chooses on recordings the
   training does not learn from (`--choose-on`: roadmap, A8). It was tried twice on 2026-12-25 and
   is not shown to give better weights than the simplest rule. On eight simulated scenes, 4,000
   steps, chosen on four others, it kept the last step, as no rule would have. On two recordings of
   the test pattern, few enough to be learned by heart, chosen on two others and scored on eight
   more, its weights had a mean squared error of 0.002819, against 0.002851 for the last step and
   0.002802 for the step best on the validation recording alone.
2. **The trainer is not the engine.** ADR-006, point 8, stands: the engine computes inference
   only, no operation was added to a backend, and whether the engine learns is still undecided
   (roadmap, T7). The trainer holds the patch predictor once more, as plain arrays, with the
   derivative of its loss written by hand for this one architecture. Another architecture needs
   its own derivative, written and checked the same way.
3. **What the trainer and the engine have in common is checked, not shared.** A scenario gives the
   same weights and frames to both and compares what they predict within the tolerance of a
   golden example, 1e-5. The example each weights file carries is computed by the trainer in
   64-bit floats, the precision the reference backend sums in.
4. **The derivative is compared with finite differences** for every weight of a small model, with
   and without actions. A change to the model or to its loss that does not pass it is not used to
   train.
5. **A training is determined by its recordings, its options and its seed.** The same three give
   the same file, bit for bit, on any number of threads: the gradient of each sample is computed
   alone and the samples are added in their order; random numbers come from a generator written
   here; nothing in the file changes from one run to the next. The trainer never writes over a
   file. Weights chosen in the loop also depend on what the simulator of the arm computes: version
   5 was trained twice on the development machine and gave the same file, and nothing more is
   claimed.
6. **It computes on the processor.** No card, no backend of the engine.
7. **The Python script stays, as the record of how versions 1 to 3 were made** (ADR-013, point 4).
   It is not extended and trains nothing new.
8. *(added on 2026-12-24)* **A prediction can be trained several frames ahead, carried in the
   latent space** (roadmap, T5; `--latent-steps`). The latent the predictor gave stands for the
   latent of the frame it predicted and the predictor is asked again; each further frame is asked
   for the latent of its frame and, once every change up to it is added to the last frame, for
   that frame; together the further frames weigh as much as the first. The derivative goes back
   through every step, and is compared with finite differences as point 4 asks. A sample is
   carried only where the probe did not move after the next frame: a latent cannot be displaced as
   a frame is. *(added on 2026-12-26)* The model itself follows a probe that goes on moving, by
   displacing what comes out (MOD-LEARNED-025); a training does not do it yet. Nor does it
   train further than the next frame a model that starts from a filter: that is refused, for the loss does not go through
   a filter applied to predicted frames. One frame ahead is the training of before, bit for bit: the same recordings,
   options and seed give the file they gave.

9. *(added on 2026-12-24)* **A training can be followed, and following changes nothing.** It
   tells whoever started it its steps, its candidates and a sample of what goes in, and can be
   stopped after a step, with nothing written. The window starts and shows such a training
   (`worldbolt --view --train`; roadmap, T7 and A8): it is the training of point 1, by the same
   code, on a thread of its own, and it writes the bytes it would have written unwatched. Whether
   the engine itself learns is still the decision ADR-006, point 8, leaves open: this point does
   not take it.

## Alternatives Considered
- **Go on with PyTorch.** The least work, and everything listed under Context.
- **The framework's C++ library.** No Python, and the same item of unknown provenance, larger to
  build against than the whole workshop.
- **A library for automatic differentiation.** Another dependency for a derivative that is six
  layers long.
- **Differentiation in the compute engine**: backward kernels on every backend, optimisers,
  training on a card. It is what T7 has to decide. It is far more than this model needs, and it
  would make the engine, which is what computes every figure of the workshop, a larger thing to
  verify before it is known that the workshop needs it.

## Consequences
### Positive
- One language, one build, no framework to make a new model.
- A training can be made again, and its file compared byte for byte.
- The trainer is small enough to be read: its derivative is in one function.

### Negative
- **Slower than a card.** Version 4, 24,000 steps of 16 samples of 128 x 128, took 684 s on the 24
  threads of the development machine, 28.5 ms a step; versions 2 and 3, as many steps of a
  slightly smaller model, took about three minutes on its card with the framework.
- **Every architecture costs a derivative written by hand.** This is acceptable for perceptrons
  and would not be for a transformer: the models of track W are run, not trained, by this
  decision.
- One optimiser, one loss, one schedule: those of the first trainings.
- Two descriptions of the model remain, the trainer's and the engine's, now in one language and
  compared by a scenario.

### Risks
- "The same file" is shown on one machine and one compiler. The error function, the exponential
  and the cosine come from the C library, which may round differently elsewhere: nothing is
  claimed for another machine.
- The trainer becomes a second engine by small additions. Point 2 is the line: a backend, a card,
  or a model the engine does not run have no place in it without a new record.

## Verification
`training_spec`: the gradient against finite differences (TRN-GRAD-001), and over three frames
ahead (TRN-GRAD-002); a training several frames ahead (TRN-AHEAD-001); the optimiser on a case
done by hand (TRN-ADAM-001), the same weights on one thread and on four (TRN-SAME-001), a
training that lowers the error on frames kept apart (TRN-LEARN-001), the trainer against the
engine (TRN-ENGINE-001). `app_spec`: the file the command line writes, twice the same, and its
example reproduced by the engine (APP-TRAIN-001). `models_spec`: each committed file trained this
way reproduces its example, and the scenarios that state what it does better than the references.
