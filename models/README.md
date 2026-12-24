# Models

Weights the workshop ships, as configuration items ([ADR-013](../docs/adr/ADR-013-weights-as-configuration-items.md)).
A file here is never modified; a new training is a new version. Each file states its own provenance
in its metadata and carries a golden example that the engine must reproduce.

| File | SHA-256 | Model | Trained on | Licence |
|---|---|---|---|---|
| `patch-predictor-v1.safetensors` | `ad4fa03af5fa698c581aa43cc17d1e1e1384b127dcb7bbbfc9004b47247e9697` | Patch predictor | Recordings of the synthetic ultrasound source, seeds 1 to 8, 200 frames each, 128 x 128 | EUPL-1.2 |
| `patch-predictor-v2.safetensors` | `161f3be32005a9e37db82ac2c9cd4273be5b55b5c5e7c3837709fcfecaa7a3b4` | Patch predictor, same architecture | Recordings of the simulated ultrasound source, seeds 1 to 8, probe still and probe swept, 200 frames each, 128 x 128 | EUPL-1.2 |
| `patch-predictor-v3.safetensors` | `f52e18f148cc626f468d4651cd5576570cdc2209958603f8defafd7d290e70cc` | Patch predictor, same architecture | The recordings of version 2 and those of version 1 together | EUPL-1.2 |

**Which one to use.** Version 3 is the only one that does better than repeating the last frame on
both sources of the workshop. Version 2 is better by a little on the simulated source and fails on
the synthetic one; version 1 the other way round. None was trained on an acquired image.

**Weights published by others** are not here and are never committed: `tools/weights/` finds and
fetches them into a folder Git ignores, with a record of where each came from
([its guide](../tools/weights/README.md)).

## The three versions side by side

Mean squared error over 200 frames that no training used, at 128 x 128, on the reference backend;
and, with the simulated arm guided by what each predicts, how far the cavity was from the centre of
the frames over 240 frames (ADR-007). Measured on 2026-12-24.

| Stream | Persistence | Linear extrapolation | v1 | v2 | v3 |
|---|---|---|---|---|---|
| Simulated, probe still, seed 100 | 0.004008 | 0.005966 | 0.007727 | **0.002549** | 0.002752 |
| Simulated, probe swept 5 mm in 4 s, seed 101 | 0.005395 | 0.008235 | 0.008964 | **0.003404** | 0.003663 |
| Synthetic, seed 100 | 0.002837 | 0.004073 | 0.001818 | 0.086531 | **0.001781** |
| Simulated arm, seed 100: cavity off centre, mean | 0.19 mm | 0.50 mm | 0.64 mm | 0.20 mm | 0.21 mm |

What these figures say and do not say:
- **A model trained on one source alone is worse than doing nothing on the other.** Version 2 on
  the synthetic source has thirty times the error of persistence.
- **Training on both costs 8 % on the simulated source** against training on it alone, and gives a
  model that beats version 1 on the source version 1 was trained on.
- **As a guide for the arm, the best learned model equals persistence and does not beat it.** The
  arm's own delay is what limits the guidance (ADR-007), and none of these models is told how the
  arm moves.
- A lower mean squared error on the simulated source is partly a smoother image: what cannot be
  predicted, the speckle of what fills the cavity and the receiver's noise, is best answered by
  its mean. How much of the gain is that and how much is motion was not measured.
- The simulated source is one scene, a cavity, from a first-order model (ADR-016). Nothing here is
  a statement about ultrasound images of a patient.

## Patch predictor, versions 2 and 3

The architecture and the training tool are those of version 1; the recordings and the number of
steps differ. Version 2: 16 recordings of the simulated source, seeds 1 to 8, each with the probe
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

To train a new version, here the recordings and the command of version 3 (a new training is a new
file under a new name: a committed file is never replaced):

```bash
for seed in 1 2 3 4 5 6 7 8 100; do
    build-gcc/app/worldbolt --source simulated --frames 200 --seed $seed --record still$seed.wbrec
    build-gcc/app/worldbolt --source simulated --frames 200 --seed $seed --probe-sweep 5:4 --record sweep$seed.wbrec
    build-gcc/app/worldbolt --frames 200 --seed $seed --record synthetic$seed.wbrec
done
python3 tools/train/train_patch_predictor.py still[1-8].wbrec sweep[1-8].wbrec synthetic[1-8].wbrec \
    --validation still100.wbrec --steps 24000 --device cuda --output models/patch-predictor-v4.safetensors
```
