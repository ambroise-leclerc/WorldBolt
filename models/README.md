# Models

Weights the workshop ships, as configuration items ([ADR-013](../docs/adr/ADR-013-weights-as-configuration-items.md)).
A file here is never modified; a new training is a new version. Each file states its own provenance
in its metadata and carries a golden example that the engine must reproduce.

| File | SHA-256 | Model | Trained on | Licence |
|---|---|---|---|---|
| `patch-predictor-v1.safetensors` | `ad4fa03af5fa698c581aa43cc17d1e1e1384b127dcb7bbbfc9004b47247e9697` | Patch predictor | Recordings of the synthetic ultrasound source, seeds 1 to 8, 200 frames each, 128 x 128 | EUPL-1.2 |
| `patch-predictor-v2.safetensors` | `161f3be32005a9e37db82ac2c9cd4273be5b55b5c5e7c3837709fcfecaa7a3b4` | Patch predictor, same architecture | Recordings of the simulated ultrasound source, seeds 1 to 8, probe still and probe swept, 200 frames each, 128 x 128 | EUPL-1.2 |
| `patch-predictor-v3.safetensors` | `f52e18f148cc626f468d4651cd5576570cdc2209958603f8defafd7d290e70cc` | Patch predictor, same architecture | The recordings of version 2 and those of version 1 together | EUPL-1.2 |
| `patch-predictor-v4.safetensors` | `97ae5020598942ec1f7e55642fc2ced3f1e64bb7fe450e62c52eef9c943cdd5c` | Patch predictor told the motion of the probe: another format of weights | 40 recordings of 200 frames, 128 x 128: the simulated source with the probe still, swept at three paces, swept over tissue that stays in place, and held by the simulated arm; and the synthetic source | EUPL-1.2 |
| `patch-predictor-v5.safetensors` | `7bf5f2d69b92ff773b757815542d8fecf2a81832a857c2d7687f68862789ee98` | Patch predictor told the motion of the probe, chosen as a guide of the simulated arm | The recordings of version 4 and 12 more: the tissue drifting under an arm that is left where it is, and the arm guided by the frame just acquired | EUPL-1.2 |

**Which one to use.** To guide the simulated arm, version 5: it is the only one that guides it
better than persistence, by little, and it predicts images worse than version 4. To predict
images under a probe that moves, with something that tells how, a swept probe or a recording that
kept its actions, version 4: it is the best of the two that are told that motion, and the only
one below shifted persistence on every stream. With a probe that stays still, version 3 and version 4
are close on both sources, and version 2 is a little better on the simulated one and fails on the
synthetic one. None was trained on an acquired image.

**How they were trained.** Versions 1 to 3 by a Python script with PyTorch, kept in `tools/train/`
as their record. Version 4 by `worldbolt-train`, the workshop's own trainer, in C++ with no
framework ([ADR-018](../docs/adr/ADR-018-training-in-the-workshops-own-code.md)): new weights are
trained that way.

**Weights published by others** are not here and are never committed: `tools/weights/` finds and
fetches them into a folder Git ignores, with a record of where each came from
([its guide](../tools/weights/README.md)).

## The five versions side by side

Mean squared error over 200 frames that no training used, at 128 x 128, on the reference backend,
each stream recorded once and replayed to every model; and, with the simulated arm guided by what
each predicts, how far the cavity was from the centre of the frames, on average over 16 runs of
240 frames, seeds 101 to 116 (ADR-007; `worldbolt-train --judge`). Measured on 2026-12-24.

| Stream | Persistence | Shifted persistence | Linear extrapolation | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|---|---|
| Simulated, probe still, seed 100 | 0.004008 | the same: nothing moves the probe | 0.005966 | 0.007727 | **0.002549** | 0.002752 | 0.002709 | 0.003226 |
| Simulated, probe swept 5 mm in 4 s, seed 101 | 0.005395 | 0.003833 | 0.008235 | 0.008964 | 0.003404 | 0.003663 | **0.002568** | 0.003071 |
| Simulated, probe swept 8 mm in 3 s, seed 100 | 0.008693 | 0.003826 | 0.015635 | 0.012064 | 0.006206 | 0.006259 | **0.002601** | 0.003108 |
| Simulated, tissue that stays in place, probe swept 5 mm in 4 s, seed 100 | 0.002776 | 0.001025 | 0.004226 | 0.006768 | 0.001990 | 0.002129 | **0.000949** | 0.001095 |
| Synthetic, seed 100 | 0.002837 | the same | 0.004073 | 0.001818 | 0.086531 | **0.001781** | 0.001837 | 0.002546 |
| Simulated arm, 16 seeds: cavity off centre, mean | 0.208 mm | 0.324 mm | 0.518 mm | 0.609 mm | 0.212 mm | 0.251 mm | 0.211 mm | **0.201 mm** |
| The same, against persistence seed by seed | | +0.116 ± 0.001 | +0.310 ± 0.005 | +0.401 ± 0.024 | +0.004 ± 0.004 | +0.043 ± 0.009 | +0.003 ± 0.002 | **-0.007 ± 0.002** |

Guided by the frame just acquired, with no delay, which no model can do better than by predicting
that frame: 0.195 mm, -0.013 ± 0.001 against persistence. What follows a ± is the standard error
of the mean difference over the 16 seeds.

What these figures say and do not say:
- **Told how the probe moves, a learned model is below shifted persistence**, the reference of its
  kind: by 7 % on tissue that stays in place, where there is little left to predict once the
  motion is taken out, and by a third under a probe swept over a pulsating cavity, where it also
  predicts what the cavity does.
- **A model told nothing fails under a fast probe.** Versions 2 and 3 are above shifted
  persistence there, by more than half. Version 4 told nothing does no better (0.0064 on 120
  frames of that stream, against 0.0026 told): what it gained came from what it was told.
- **A model trained on one source alone is worse than doing nothing on the other.** Version 2 on
  the synthetic source has thirty times the error of persistence.
- **As a guide for the arm, one learned model does better than persistence, by little.** Version
  5: 0.201 mm against 0.208 mm, about half of what guiding with no delay at all would gain. On
  16 other seeds, 501 to 516, it is 0.200 mm against 0.203 mm (-0.003 ± 0.002). On the one seed of
  the earlier tables, 100, it is 0.20 mm against 0.19 mm: one seed does not tell two guides
  apart, which is why they are now compared on several, seed by seed.
- **The better guide is the worse predictor of images**, and the other way round. Version 5 is
  the training of step 2,000; left to go on to step 24,000 its error on images fell from 0.0031
  to 0.0025 and the cavity went from 0.202 mm to 0.211 mm off centre, past persistence. Version 4
  sees the cavity nearer to where it is than the frame just acquired does (0.051 mm against
  0.069 mm) and guides no better than persistence. Where the arm follows the tissue, the image
  hardly moves, and what is left to predict is small against what the arm's own response costs:
  the arm takes about three frames to settle (ADR-007).
- **What the arm says of its own motion is not how the image moves there.** Shifted persistence,
  which believes it, is a far worse guide than persistence.
- A lower mean squared error on the simulated source is partly a smoother image: what cannot be
  predicted, the speckle of what fills the cavity and the receiver's noise, is best answered by
  its mean. How much of the gain is that and how much is motion was not measured.
- The simulated source is one scene, a cavity, from a first-order model (ADR-016). Nothing here is
  a statement about ultrasound images of a patient.

## What the latents hold

The model predicts in a latent space: its encoder turns each patch of 8 x 8 pixels into 64
numbers, and its predictor gives the 64 numbers of that patch in the frame to come. One question
was asked of them (roadmap, T5; `worldbolt-train --latents`): **can the phase of the cavity's
cycle be told from them?** The cavity of the simulated source pulsates 1.2 times a second, so the
phase of every frame is known. A straight line was fitted from the latents to that phase on 6
runs of 100 frames, seeds 1 to 6, and tried on 4 others, seeds 101 to 104. What follows is how far
what the line tells is from the phase, on average; a line that tells nothing is 90 degrees away.
Measured on 2026-12-24.

| From | Pixels | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|
| One frame: its mean latent, or its mean patch | 50.1 | 46.1 | 47.9 | 47.9 | 48.8 | 47.7 |
| Two frames that follow each other | 6.0 | 4.8 | 4.4 | 3.7 | 4.5 | 5.0 |
| The latent predicted for the next frame, alone, for the phase of that frame | | 6.7 | 4.5 | 5.8 | 4.8 | 5.0 |

What these figures say and do not say:
- **The phase can be told from the latents of two frames, to about 5 degrees, and not from those
  of one.** One frame says how large the cavity is and not whether it grows or shrinks: its phase
  is half told, which is what the sine of an angle without its cosine gives.
- **The latent the model predicts holds the phase by itself.** It is 64 numbers, as the latent of
  one frame is, and it tells the phase of the frame to come as well as two frames tell that of the
  last: the predictor carries which way the cavity is going into what it gives the decoder.
- **The latents add little over the pixels.** The mean patch of two frames tells the phase to 6
  degrees. What the encoder adds is a degree or two.
- A straight line is all that was fitted, to the mean over the patches of a frame. What it does
  not read is not shown to be absent. One scene, one pace of the cavity.
- Latents are for inspection: they are never what two models are compared on (ADR-006, point 9).

## Patch predictor, version 5: chosen in the loop

The model and the format of version 4. What differs is what it learned from and how its weights
were chosen (roadmap, T4).

It learned from the 40 recordings of version 4 and 12 more, in which what moves the image is not
what the model is told: 8 of the tissue drifting under an arm that is left where it is (`--robot
--guide none`, with drifts from 1 mm in 2 s to 8 mm in 6 s, seeds 1 to 8), and 4 of the arm guided
by the frame just acquired (`--guide observed`, seeds 5 to 8).

Its weights were **chosen on both measures**. Every 2,000 steps, `worldbolt-train --loop` had
the candidate guide the simulated arm, 8 runs of 240 frames on seeds 201 to 208, and kept the one
that left the cavity nearest the centre among those whose error on the validation recording was
below both persistences. The chosen one was then judged on seeds none was compared on, 101 to
108: 0.201 mm, against 0.204 mm with persistence, -0.003 ± 0.001. The file says the step that was
chosen, on what, and those figures.

| Step | Validation error on images | In the loop, seeds 201 to 208 |
|---|---|---|
| 2,000 | 0.003071 | **0.202 mm**: chosen |
| 4,000 | 0.002823 | 0.205 mm |
| 6,000 | 0.002703 | 0.205 mm |
| 8,000 | 0.002686 | 0.212 mm |
| 12,000 | 0.002585 | 0.211 mm |
| 16,000 | 0.002553 | 0.210 mm |
| 20,000 | 0.002528 | 0.210 mm |
| 24,000 | 0.002519 | 0.211 mm |

Persistence on the same seeds: 0.208 mm; on the validation recording: 0.005378, and shifted
persistence 0.003821.

Trained a second time, on 12 threads instead of 24, it chose the same step and wrote a file with
the same SHA-256: the runs of the arm it is chosen on are the same from one time to the next on
this machine. 1,191 s the first time, 49.6 ms a step with the twelve judgings in the loop.

The recordings it adds to those of version 4, and its command, to train a new version:

```bash
# after the recordings of version 4, below
i=0
for drift in 4:4 2:3 6:5 3:2 5:6 4:3 8:6 1:2; do
    i=$((i+1))
    build-gcc/app/worldbolt --source simulated --frames 200 --seed $i --robot --guide none --drift $drift --record drift$i.wbrec > /dev/null
done
for seed in 5 6 7 8; do
    build-gcc/app/worldbolt --source simulated --frames 200 --seed $seed --robot --guide observed --record armobs$seed.wbrec > /dev/null
done
build-gcc/app/worldbolt-train still[1-8].wbrec sweep[1-8].wbrec fast[1-4].wbrec slow[5-8].wbrec \
    inplace[1-4].wbrec arm[1-4].wbrec armobs[5-8].wbrec drift[1-8].wbrec synthetic[1-8].wbrec \
    --validation sweep101.wbrec --actions --loop --steps 24000 --report 2000 --output models/patch-predictor-v6.safetensors

# How any weights guide the arm, beside the reference predictors
build-gcc/app/worldbolt-train --judge models/patch-predictor-v4.safetensors models/patch-predictor-v5.safetensors --loop-runs 16
```

## Patch predictor, version 4: told the motion of the probe

Another format of weights (`worldbolt.patch-predictor.v2`), read by the same model
(`src/models/Learned.cppm`). Before anything is computed, the two frames are displaced across as
the probe moved, so that each is seen as from where the next frame will be taken; the predictor is
also given how far each was displaced. What is learned is what is left once the known motion is
taken out. Told nothing, or not what a column of the image covers, it displaces nothing.

Trained by `worldbolt-train` in 24,000 steps of 16 samples, seed 1: 684 s on the 24 threads of the
development machine, 28.5 ms a step. Its recordings, all of 200 frames:

| Recordings | Seeds | Tells the motion |
|---|---|---|
| Simulated, probe still | 1 to 8 | no |
| Simulated, probe swept 5 mm in 4 s | 1 to 8 | yes |
| Simulated, probe swept 8 mm in 3 s | 1 to 4 | yes |
| Simulated, probe swept 3 mm in 6 s | 5 to 8 | yes |
| Simulated, tissue that stays in place, probe swept 5 mm in 4 s | 1 to 4 | yes |
| Simulated, probe held by the simulated arm over tissue that drifts | 1 to 4 | yes, from the arm's joints |
| Synthetic | 1 to 8 | no |

The validation stream is the simulated source with the probe swept 5 mm in 4 s, seed 101.

**The training gave the same file twice, this time by design.** Run a second time from the same
recordings, on 12 threads instead of 24 and with the trainer built again in between, it wrote a
file with the same SHA-256. The trainer adds the samples of a batch in their order and draws its
numbers from a generator of its own (ADR-018). This was done on one machine and one compiler:
nothing is claimed for another.

The recordings and the command of version 4, to train a new version:

```bash
train() { build-gcc/app/worldbolt --source simulated --frames 200 "$@" > /dev/null; }
for seed in 1 2 3 4 5 6 7 8; do
    train --seed $seed --record still$seed.wbrec
    train --seed $seed --probe-sweep 5:4 --record sweep$seed.wbrec
    build-gcc/app/worldbolt --frames 200 --seed $seed --record synthetic$seed.wbrec > /dev/null
done
for seed in 1 2 3 4; do
    train --seed $seed --probe-sweep 8:3 --record fast$seed.wbrec
    train --seed $seed --probe-sweep 5:4 --pulsation 0 --record inplace$seed.wbrec
    train --seed $seed --robot --record arm$seed.wbrec
done
for seed in 5 6 7 8; do train --seed $seed --probe-sweep 3:6 --record slow$seed.wbrec; done
train --seed 101 --probe-sweep 5:4 --record sweep101.wbrec
build-gcc/app/worldbolt-train still[1-8].wbrec sweep[1-8].wbrec fast[1-4].wbrec slow[5-8].wbrec \
    inplace[1-4].wbrec arm[1-4].wbrec synthetic[1-8].wbrec \
    --validation sweep101.wbrec --actions --steps 24000 --output models/patch-predictor-v5.safetensors
```

A new training is a new file under a new name: `worldbolt-train` refuses to write over a file.

## Patch predictor, versions 2 and 3

The architecture and the training tool, the Python script, are those of version 1; the recordings
and the number of steps differ. Version 2: 16 recordings of the simulated source, seeds 1 to 8, each with the probe
still and with the probe swept 5 mm to each side in 4 s. Version 3: the same, and the 8 recordings
of the synthetic source version 1 was trained on. Both: 24,000 steps, about three minutes on the
development machine's card. The validation stream is the simulated source with seed 100, probe
still. Each file names the streams it was trained on in its metadata.

Two things were found on the way:
- **6,000 steps were not enough.** A first trial at the length of version 1 had a validation error
  of 0.0029 and, as a guide, left the cavity 0.72 mm off centre: worse than persistence, and worse
  than version 1. At 24,000 steps the validation error is 0.0025 and the guidance 0.20 mm. The
  image error alone would not have shown it.
- **The training gave the same file twice.** Run again with the same recordings and the same seed
  on the same machine, the training of version 3 wrote a file identical bit for bit, and that of
  version 2 the same weights. This was observed, not designed: nothing is claimed for another
  machine, driver or version of the framework.

## Patch predictor, version 1

A small latent predictor of the JEPA family with a decoder (`src/models/Learned.cppm`): about
95,000 weights, trained in 6,000 steps by `tools/train/train_patch_predictor.py` with PyTorch.

On 200 frames of the synthetic source with seed 100, which is not among the training seeds:

| Predictor | Mean squared error | PSNR |
|---|---|---|
| Linear extrapolation | 0.004073 | 23.90 dB |
| Persistence | 0.002837 | 25.47 dB |
| Patch predictor v1 | 0.001818 | 27.40 dB |

On a volume of another kind (a synthetic growing sphere, 64 x 64, 40 slices, read through the NIfTI
source), one try:

| Predictor | Mean squared error |
|---|---|
| Persistence | 0.0130 |
| Linear extrapolation | 0.0130 |
| Patch predictor v1 | 0.0188 |

The learned model did worse than repeating the last slice.

**What these figures do not say.** The model was trained and evaluated on one procedural
generator. Another seed changes the speckle texture and the noise, not the kind of image. Nothing
is known of this model on any other data, and nothing here is a statement about medical images.

The recordings and the command of version 3, as its record. New weights are no longer trained this
way (ADR-018); the script reads the recordings the workshop writes today, and is told no motion:

```bash
for seed in 1 2 3 4 5 6 7 8 100; do
    build-gcc/app/worldbolt --source simulated --frames 200 --seed $seed --record still$seed.wbrec
    build-gcc/app/worldbolt --source simulated --frames 200 --seed $seed --probe-sweep 5:4 --record sweep$seed.wbrec
    build-gcc/app/worldbolt --frames 200 --seed $seed --record synthetic$seed.wbrec
done
python3 tools/train/train_patch_predictor.py still[1-8].wbrec sweep[1-8].wbrec synthetic[1-8].wbrec \
    --validation still100.wbrec --steps 24000 --device cuda --output models/patch-predictor-v3.safetensors
```
