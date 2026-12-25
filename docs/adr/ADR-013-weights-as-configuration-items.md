# ADR-013: Weights are configuration items, committed with what proves them

## Status
Accepted (2026-12-24)

## Context
ADR-006 says that models are trained elsewhere and their weights imported. The first learned
model of the workshop, the patch predictor, now exists: a file of about 95,000 numbers trained in
one minute on recordings of the synthetic source. Three questions had been left open and have to
be answered before a weights file enters the repository: where weights live, what must come with
them, and under which licence (ADR-001 had set the last one aside).

What was observed while making this first model:
- A first version, which decoded the whole next patch from the latent, scored a mean squared error
  of 0.0064 on a stream kept out of training, against 0.0028 for persistence. The version that
  decodes the change from the last frame scores 0.0018 on the same stream. Without the reference
  predictors beside it, the first version would have looked like a working model.
- The engine, on its reference backend, gives the output of the training framework to within
  1.0e-6 on intensities in [0, 1], and the same mean squared error to six digits over the
  validation stream.

## Medical Device Considerations
- **IEC 62304 §8 (configuration).** A weights file decides what the software computes as much as
  its code does. It is a configuration item: identified, versioned, and changed only by a recorded
  change.
- **Traceability.** A result names the weights by their SHA-256 digest (ADR-006). The digest is
  only useful if the file it names can be found again and its origin read.
- **ISO 14971.** A model that was scored on what it was trained on, or whose engine does not
  compute what the training framework computed, gives figures that mean nothing (hazards H-14 and
  H-15). What must accompany a weights file is the control.
- **Tools.** The training framework is a tool that produces a configuration item. It is not part
  of the delivered software, and its output is checked by the golden example.

## Decision
1. **Weights that the workshop ships are committed under `models/`**, one file per model version,
   named `<model>-v<N>.safetensors`. A committed weights file is never modified: a new training is
   a new version.
2. **A weights file carries its provenance in its own metadata**: the format it is for, the tool
   and framework version that trained it, the training parameters, the digests of the recordings
   it was trained and validated on, and the validation figures of the model and of persistence.
3. **A weights file carries a golden example**: inputs and the output the training framework
   computed for them. A scenario makes the engine reproduce it within a tolerance stated in the
   test.
4. **The tool that trained a committed model is committed too**, in the state that produced the
   weights: under `tools/train/` for the script that trained versions 1 to 3, and in the sources
   of the workshop for `worldbolt-train`, which trains every version since
   ([ADR-018](ADR-018-training-in-the-workshops-own-code.md)).
5. **A model is evaluated on data kept out of its training**, and a scenario compares it there
   with the reference predictors (ADR-005). The comparison is part of what is committed, whichever
   way it turns out.
6. **Licence.** Weights trained by the project's tools on data the project generates are under
   EUPL-1.2, like the rest of the repository. Weights from anyone else, or trained on data from
   anyone else, are not committed without a record that states their licence and the licence of
   their training data. For weights the workshop trains on data that is not for commercial use, or
   that asks for the same licence, that record is
   [ADR-022](ADR-022-weights-under-restricted-terms.md): they are kept apart, and state their
   limits themselves.
7. Large weights are out of scope: a file that does not belong in a Git repository will need its
   own record (where it is kept, how its digest is pinned).

## Alternatives Considered
- **Weights outside the repository, fetched by digest.** Right for large models; for a file of
  600 kB it would make the tests depend on a download.
- **Training during the build.** The build would need the training framework and a graphics card,
  and two builds would give two models.
- **Provenance in a side file.** A side file can be separated from the weights; metadata cannot.
- **No golden example, only the comparison with reference predictors.** A model can beat
  persistence while the engine computes something other than what was trained.

## Consequences
### Positive
- A result can be traced from its digest to a file, to the tool and data that made it, and to the
  evidence that the engine computes it faithfully.
- The tests need nothing but the repository.

### Negative
- Binary files in the repository; each new version adds its size to the history for good.
- The training is not reproducible bit for bit: it ran on a graphics card, and another run gives
  other weights. What is kept is the result, not a recipe that regenerates it identically.

### Risks
- The golden example covers one input. An operation used differently on other inputs would not be
  caught by it; the comparison over a whole stream gives a second, coarser check.
- The model was trained and evaluated on one generator. A held-out seed changes the texture and
  the noise, not the kind of image. Its figures say nothing about any other data (hazard H-14).

## Verification
`MOD-LEARNED-001` reproduces the golden example. `MOD-LEARNED-004` compares the model with both
reference predictors on a seed kept out of training. `cli.learned` checks that a summary names the
weights. `models/README.md` lists each committed file with its digest.

## Addendum (2026-12-24): weights published by others

The decision above speaks of weights the project trains. Weights published by others are now
reachable with a tool (`tools/weights/`), under these rules, which complete point "weights from
elsewhere" of the decision:

1. **They are fetched, never committed.** They go to a folder Git ignores. What the repository
   holds is a catalogue: where each model's weights are, at which revision, under which stated
   licence, read on which day.
2. **A fetched file is pinned and checked**: the revision its repository was at, and a SHA-256
   digest equal to the one its publisher gives. A record of both, with the stated licence, is
   written beside it.
3. **Only safetensors files are read by the engine**, and only they are fetched unless asked
   otherwise: a serialised object of a training framework can run code.
4. **The licence a repository states is reported, not interpreted.** Where the catalogue found two
   statements that disagree, it gives both.
5. **A result computed with such weights names them by their digest**, as for the project's own.
   Committing weights derived from them (fine-tuned, converted) needs the record this ADR asks:
   their licence, and that of what they were trained on.
6. *(added on 2026-12-24)* **What the publisher's code gave of published weights, once, may be
   kept**, under `models/published/`: it is not weights, it is an example, a few thousand numbers
   with the digest of the weights, the version of the code, the day, and the formula of its input.
   The engine is compared with it where the weights were fetched (roadmap, W3). How it was
   computed is written beside it; no code that needs a training framework is kept for it.
