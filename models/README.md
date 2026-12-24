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

**Which one to use.** With a probe that moves and something that tells how, the simulated arm, a
swept probe or a recording that kept its actions, version 4: it is the only one told that motion,
and the only one below shifted persistence. With a probe that stays still, version 3 and version 4
are close on both sources, and version 2 is a little better on the simulated one and fails on the
synthetic one. None was trained on an acquired image.

**How they were trained.** Versions 1 to 3 by a Python script with PyTorch, kept in `tools/train/`
as their record. Version 4 by `worldbolt-train`, the workshop's own trainer, in C++ with no
framework ([ADR-018](../docs/adr/ADR-018-training-in-the-workshops-own-code.md)): new weights are
trained that way.

**Weights published by others** are not here and are never committed: `tools/weights/` finds and
fetches them into a folder Git ignores, with a record of where each came from
([its guide](../tools/weights/README.md)).

## The four versions side by side

Mean squared error over 200 frames that no training used, at 128 x 128, on the reference backend,
each stream recorded once and replayed to every model; and, with the simulated arm guided by what
each predicts, how far the cavity was from the centre of the frames over 240 frames (ADR-007).
Measured on 2026-12-24.

| Stream | Persistence | Shifted persistence | Linear extrapolation | v1 | v2 | v3 | v4 |
|---|---|---|---|---|---|---|---|
| Simulated, probe still, seed 100 | 0.004008 | the same: nothing moves the probe | 0.005966 | 0.007727 | **0.002549** | 0.002752 | 0.002709 |
| Simulated, probe swept 5 mm in 4 s, seed 101 | 0.005395 | 0.003833 | 0.008235 | 0.008964 | 0.003404 | 0.003663 | **0.002568** |
| Simulated, probe swept 8 mm in 3 s, seed 100 | 0.008693 | 0.003826 | 0.015635 | 0.012064 | 0.006206 | 0.006259 | **0.002601** |
| Simulated, tissue that stays in place, probe swept 5 mm in 4 s, seed 100 | 0.002776 | 0.001025 | 0.004226 | 0.006768 | 0.001990 | 0.002129 | **0.000949** |
| Synthetic, seed 100 | 0.002837 | the same | 0.004073 | 0.001818 | 0.086531 | **0.001781** | 0.001837 |
| Simulated arm, seed 100: cavity off centre, mean | **0.19 mm** | 0.31 mm | 0.50 mm | 0.64 mm | 0.20 mm | 0.21 mm | 0.21 mm |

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
- **As a guide for the arm, no learned model beats persistence**, version 4 no more than the
  others: 0.21 mm against 0.19 mm, though its worst frame is the best of all, 0.43 mm. There the
  arm follows the tissue: the image hardly moves, and what the arm says of its own motion is not
  how the image moves. Shifted persistence, which believes it, is the worst guide but two. Guided
  by the frame just acquired, with no delay, the arm with version 4 keeps the cavity at 0.18 mm:
  the delay is what limits the guidance (ADR-007).
- A lower mean squared error on the simulated source is partly a smoother image: what cannot be
  predicted, the speckle of what fills the cavity and the receiver's noise, is best answered by
  its mean. How much of the gain is that and how much is motion was not measured.
- The simulated source is one scene, a cavity, from a first-order model (ADR-016). Nothing here is
  a statement about ultrasound images of a patient.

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
