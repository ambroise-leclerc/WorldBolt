# Examples of published models

Weights published by others are fetched, never committed
([ADR-013](../../docs/adr/ADR-013-weights-as-configuration-items.md), addendum). What is kept here
is not weights: it is, for a published model, **what the code of its publisher gave of it once**,
on an image or a video whose every number is a formula, so that the engine can be compared with it.

| File | Model | Weights it was computed from | Licence its repository states |
|---|---|---|---|
| `dinov2-small.example.safetensors` | DINOv2 ViT-S/14, an image encoder: 12 blocks, tokens of 384 numbers, 6 heads, patches of 14 pixels | `facebook/dinov2-small` at revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, `model.safetensors`, SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` | `apache-2.0`, as its repository said on 2026-12-24: quoted, not interpreted |
| `dinov2-small-images.example.safetensors` | The same, on four other images | The same file | The same |
| `vjepa2-vitl.example.safetensors` | V-JEPA 2 ViT-L/16, its video encoder: 24 blocks, tokens of 1,024 numbers, 16 heads, tokens of 2 frames of 16 x 16 pixels | `facebook/vjepa2-vitl-fpc64-256` at revision `b3c1679b7c34d3255ef3547f27c7b226aefab26f`, `model.safetensors`, SHA-256 `25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b` | `mit`, as its repository said on 2026-12-25: quoted, not interpreted |
| `vjepa2-vitl-predictor.example.safetensors` | The same, its encoder then its predictor: 12 blocks, tokens of 384 numbers inside, 12 heads | The same file | The same |
| `usfm.example.safetensors` | USFM, an encoder of ultrasound images, ViT-B/16: 12 blocks, tokens of 768 numbers, 12 heads, patches of 16 pixels | `Larxel/USFM` at revision `0a70731bcf51c73594f7151bf0a480ea13447451`, `model.safetensors`, SHA-256 `13c60f7d05ac946d53616d846be6db70c66d72289b070d290dce789c296064a0`: a port, which its authors did not publish | `cc-by-nc-4.0`, as that repository said on 2026-12-26: quoted, not interpreted |

An encoder alone is not a world model: it predicts nothing. DINOv2 is here as the smallest honest
test that the engine computes what someone else trained (roadmap, W3).

## DINOv2: what the example holds

The last hidden state the publisher's code gives for one image: the token of the image, the
tokens of five patches (the four corners but one, the middle, and one more), and the mean of the
tokens of all 1,369 patches, 2,688 numbers in all; and in its metadata what it is of, what
computed it, on what day, the formula of its image and the SHA-256 of that image.

The image is three channels of 518 x 518 numbers between -2 and 2. The number of channel c, row y
and column x is `(((7x + 13y + 101c + 3((xy) mod 97)) mod 256) / 255) * 4 - 2`: whole numbers, so
that the publisher's code and the workshop are given the same bytes, which the scenario checks.
It is a pattern, not a picture of anything.

It was computed once, on 2026-12-24, outside the workshop, with `transformers` 5.16.1 and PyTorch
2.13 on the processor, in 32-bit floats: a `Dinov2Model` built from the sizes its publisher states
(12 layers, tokens of 384 numbers, 6 heads, patches of 14 pixels, images of 518 pixels, 1e-6
added to a variance), given the fetched safetensors file and the image above, in evaluation mode;
what is kept is of its last hidden state. No serialised object was loaded and nothing was
downloaded. The script that did it is not kept: the workshop holds no code that needs those
libraries, and this paragraph and the metadata of the file are the record of how. Nothing in the
workshop builds, runs or needs them.

## DINOv2: what the engine gives

`VisionEncoder` (`worldbolt.models.vision`) assembled from the fetched weights, given the same
image, on the development machine on 2026-12-24 (MOD-VISION-004). The largest difference of any
number kept by the example, among numbers up to 12.9:

| Backend | Largest difference from the example | Time to encode the image, once |
|---|---|---|
| Reference | 1.60e-05 | 38.9 s |
| AVX2 | 1.72e-05 | 4.85 s |
| Vulkan, the card of the machine | 7.05e-05 | 0.16 s |
| Vulkan, the software rasteriser its drivers also show | 6.41e-05 | 12.6 s |

The stated tolerance is 5e-4. The times are one run each, with the weights already where the
backend computes: they say an order of size, not a rate. The scenario runs the reference backend
only where nothing faster exists.

`worldbolt --encoder-info` gives the encoder a plan on this machine and chooses its backend by
measuring one encoding. On the development machine, on 2026-12-25: 147 operations for an image,
84.1 MiB of weights placed once, 3.1 MiB placed and 2.0 MiB brought back for an image; the card
taken at 0.181 s for one image; the software rasteriser, AVX2 and the reference each told to stop
when they had not ended after twenty times that, and given up when their block ended: after 5, 9
and 2 of their 12 blocks, in 4.2, 3.7 and 6.9 s. The whole choice took 16.7 s. Each backend is
measured alone, its encoder given back before the next is made.

```bash
build-gcc/app/worldbolt --encoder-info .cache/weights/huggingface/facebook/dinov2-small/ed25f3a31f01632728cabb09d1542f84ab7b0056/model.safetensors
```

```bash
python3 tools/weights/worldbolt_weights.py fetch facebook/dinov2-small model.safetensors
ctest --preset gcc -R "publisher"   # compares where the weights were fetched, and says so where they were not
```

## DINOv2: on four other images

A pattern exercises an encoder in one way. On 2026-12-26 the same was done with four images of other
kinds, 518 x 518: the token of the image, the tokens of three patches and the mean of all, for each.
What each image is made of is in the metadata of the file. The engine on the card of the development machine
(MOD-VISION-009):

| Image | Largest difference from its publisher's code | Among numbers up to |
|---|---|---|
| A dark disc in a texture | 6.89e-05 | 11.8 |
| Squares of the two extremes, 0 and 255 | 4.74e-05 | 13.5 |
| One grey, 128 everywhere | 4.60e-05 | 30.9 |
| A frame of the simulated source, 74 x 74, each pixel repeated 7 x 7 | 2.46e-05 | 12.7 |

The scenario compares them on one backend, a card where there is one: the others take seconds an image and are
compared on the first. The example was computed as the first, with the same versions; this time the weights were loaded
by the library itself, which said that it found every tensor and none it did not know.

## DINOv2: what this says and does not say

- **The engine computes this published model as its publisher's code does**, to five parts in a
  million of its largest number, on every backend: the operations of a transformer, their order,
  and the way the weights are read are the publisher's.
- **Five images, none acquired.** Nothing was compared on a photograph, nor on a medical image.
- **Only where the weights were fetched.** Continuous integration does not fetch 84 MiB: there the
  scenario checks the example file and the image, says that the weights are absent, and compares
  nothing.
- **Images of 518 x 518 only.** The publisher's code stretches the positions it holds to another
  size of image; the engine does not, and refuses another size.
- What such an encoder is good for in the workshop, on an ultrasound image or as a part of a world
  model, is not measured here.

## USFM: an encoder of ultrasound images

USFM is by Jing Jiao and others, "USFM: A universal ultrasound foundation model generalized to
tasks and organs towards label efficient image analysis", Medical Image Analysis 96, 103202, 2024
([doi](https://doi.org/10.1016/j.media.2024.103202)). Its authors publish a `.pth` file, which
nothing in the workshop loads; the weights used here are a port to safetensors by someone else.
**The port was not compared with the authors' file.** Its licence is `cc-by-nc-4.0` by its card and
by the authors' repository: every command that uses the fetched file quotes it.

The example is made as that of DINOv2, of the same formula for an image of 224 x 224, on
2026-12-26, with `transformers` 5.16.1 (`BeitModel`, which said that it found every tensor and none
it did not know) and PyTorch 2.13 on the processor, in 32-bit floats: the token of the image, the
tokens of five patches and the mean of all 196, 5,376 numbers.

This encoder tells no token its position: each of its attentions adds to the product of two tokens
a number that depends on how far apart they are, read in a table of its weights.
`VisionEncoder` on the development machine on 2026-12-26, another training running beside
(MOD-VISION-008), among numbers up to 4.0:

| Backend | Largest difference from the example | Time to encode the image, once |
|---|---|---|
| AVX2 | 2.62e-06 | 1.51 s |
| Vulkan, the card of the machine | 2.98e-06 | 0.07 s |
| Vulkan, the software rasteriser its drivers also show | 5.60e-06 | 3.57 s |

```bash
python3 tools/weights/worldbolt_weights.py fetch --revision 0a70731bcf51c73594f7151bf0a480ea13447451 Larxel/USFM model.safetensors
build-gcc/app/worldbolt --encoder-info .cache/weights/huggingface/Larxel/USFM/0a70731bcf51c73594f7151bf0a480ea13447451/model.safetensors --encoder-heads 12
```

- **One pattern, not an ultrasound image**, though it was trained on them.
- What is compared is the engine with the library the port was made for, not with the authors' code.

**What its tokens hold of the simulated cavity.** The question asked below of V-JEPA 2, on the same
clips and at the same pace: a straight line is fitted from tokens to the phase of the cavity's
cycle on 60 clips and tried on 24 others, of other tissue; one that tells nothing is 90 degrees
away. An image encoder sees one image, so that it is asked from one and from two, 0.13 s apart. On
2026-12-26, on the card:

| From | USFM | DINOv2 small |
|---|---|---|
| The mean token of the patches of one image | 50.5 degrees | 45.6 degrees |
| The mean patch of the same image, its pixels | 45.7 degrees | 45.5 degrees |
| The mean tokens of two images | **1.7 degrees** | 6.7 degrees |
| The tokens of the whole of the two images | 2.8 degrees | 7.8 degrees |
| The mean patches of the two images | 4.3 degrees | 4.0 degrees |

```bash
build-gcc/app/worldbolt --encoder-info FILE --encoder-heads 12 --backend vulkan --source simulated --encoder-phase 60:24
```

- **From two images, the tokens of USFM tell the phase better than the pixels do**, the first of
  the models asked here of which that is said: those of DINOv2 small and of V-JEPA 2 do not (4.6
  degrees against 3.8). One set of 24 clips of one scene, and one way of fitting: how far this
  goes on others was not looked at.
- **Why is not known.** USFM was trained on ultrasound images; it also gives twice as many numbers
  as DINOv2 small, sees the image at another size, and has other weights in every way. Nothing here
  tells which of these counts.
- From one image nothing tells more than about 45 degrees: it says how large the cavity is, and not
  whether it grows.
- The cavity is simulated, and is a disc. Nothing is said of a heart.

## V-JEPA 2: the encoder and the predictor of a video world model

The example holds, for one video of 8 frames of 256 x 256, the tokens of six places (a time, a
column and a row each) and the mean of all 1,024 tokens, after the last normalisation. The number
of frame f, channel c, row y and column x is
`(((7x + 13y + 101c + 37f + 3((xy) mod 97)) mod 256) / 255) * 4 - 2`: a pattern, not a film of
anything. It was computed once, on 2026-12-25, outside the workshop, with `transformers` 5.16.1
(`VJEPA2Model`) and PyTorch 2.13 on the processor, in 32-bit floats, from the fetched safetensors
file and the `config.json` of its repository. As for DINOv2, the script is not kept and nothing in
the workshop needs those libraries.

`VideoEncoder` (`worldbolt.models.video`), its weights read part by part, on the development
machine on 2026-12-25, other tests running beside (MOD-VIDEO-004), among numbers up to 29.9:

| Backend | Largest difference from the example | Time to encode the 8 frames, once |
|---|---|---|
| Vulkan, the card of the machine | 8.73e-05 | 2.2 s |
| AVX2 | 1.59e-04 | 42.5 s |

The stated tolerance is 5e-4. At most 64 MiB of the 1.2 GiB of weights were held in host memory
while they were read. The reference backend and the software rasteriser were not run on it.

```bash
python3 tools/weights/worldbolt_weights.py fetch facebook/vjepa2-vitl-fpc64-256 model.safetensors
```

- **8 frames, where the model was trained on 64.** Its publisher's code takes any even number of
  them, and so does the engine; what the model makes of 8 was not looked at.
- Nothing was compared on a real video, nor on an ultrasound image, and nothing is said of what
  this encoder is good for in medicine.

**The predictor.** The second example is of 4 frames of the same formula, encoded alone, and of
what the predictor then gives for the 512 places of the two times that follow: the tokens of four
places and the mean of all. By default its publisher's code encodes the whole video, then predicts
a part of it from the rest: the tokens that are given have then already looked at what is
predicted. Here the encoder is given nothing of it. It was computed on the same day, by the same
code and libraries.

`VideoEncoder` then `VideoPredictor`, on the development machine on 2026-12-25 (MOD-VIDEO-007),
among numbers up to 5.7:

| Backend | Largest difference from the example | Time to predict the 512 tokens, once |
|---|---|---|
| Vulkan, the card of the machine | 1.29e-05 | 0.12 s |
| AVX2 | 2.34e-05 | 3.8 s |

- **The engine predicts what its publisher's code predicts. Whether the prediction is right is
  another question**, asked below on the workshop's own sources.
- What it gives is no image: nothing in the workshop turns such a token into one.

**What its predictions are worth on the workshop's own sources.** `worldbolt --video-ahead FILE
--backend vulkan --source ...` gives the model 8 frames, asks it for the tokens of the 8 that
follow, then encodes these and scores the prediction as the publisher does in training: the mean
magnitude of the differences, the tokens that came brought to a spread of 1. On 2026-12-25, 4 clips
of one frame in 4, of 128 x 128 stretched to 256 x 256:

| Source | Ahead | Predicted | Last tokens seen, again | Mean of the tokens seen |
|---|---|---|---|---|
| Simulated | 0.27 s | 0.514 | 0.647 | **0.480** |
| Simulated | 1.07 s | 0.526 | 0.617 | **0.496** |
| Synthetic | 0.27 s | 0.543 | 0.678 | **0.512** |
| Synthetic | 1.07 s | 0.551 | 0.642 | **0.520** |

It is nearer than the last tokens given again, at every time ahead, and further than the mean of
what it saw. The model was trained on videos of other things, and is used here as it was published:
this says what it does on these images, not what it is worth on others, nor what it would do once
trained on them. Four clips of one scene are few.

**What its tokens hold of the simulated cavity.** `worldbolt --video-ahead FILE --backend vulkan
--source simulated --video-phase 60:24` fits a straight line from tokens to the phase of the
cavity's cycle on 60 clips and tries it on 24 others, of other tissue. On 2026-12-25, a line that
tells nothing being 90 degrees away on average:

| From | Away from the phase |
|---|---|
| The mean token of a time that was seen | 4.6 degrees |
| The mean patch of the same frames, their pixels | 3.8 degrees |
| The mean token predicted for a time to come | 47.2 degrees |
| ... 0.27 s, 0.53 s, 0.80 s and 1.07 s ahead | 42, 61, 50 and 36 degrees |

The tokens of what was seen hold the phase, and no better than the pixels do. Those it predicts hold
it by half: it does not carry the cycle on, though the cavity has one pace in every clip. A straight
line is all that was fitted: what it does not read is not said to be absent.
