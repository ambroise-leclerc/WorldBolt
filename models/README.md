# Models

Weights the workshop ships, as configuration items ([ADR-013](../docs/adr/ADR-013-weights-as-configuration-items.md)).
A file here is never modified; a new training is a new version. Each file states its own provenance
in its metadata and carries a golden example that the engine must reproduce.

| File | SHA-256 | Model | Trained on | Licence |
|---|---|---|---|---|
| `patch-predictor-v1.safetensors` | `ad4fa03af5fa698c581aa43cc17d1e1e1384b127dcb7bbbfc9004b47247e9697` | Patch predictor | Recordings of the synthetic ultrasound source, seeds 1 to 8, 200 frames each, 128 x 128 | EUPL-1.2 |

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

To train a new version (it will not be bit-identical: training ran on a graphics card):

```bash
for seed in 1 2 3 4 5 6 7 8 100; do
    build-gcc/app/worldbolt --frames 200 --seed $seed --record seed$seed.wbrec
done
python3 tools/train/train_patch_predictor.py seed[1-8].wbrec --validation seed100.wbrec \
    --output models/patch-predictor-v2.safetensors
```
