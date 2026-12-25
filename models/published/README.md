# Examples of published models

Weights published by others are fetched, never committed
([ADR-013](../../docs/adr/ADR-013-weights-as-configuration-items.md), addendum). What is kept here
is not weights: it is, for a published model, **what the code of its publisher gave of it once**,
on an image whose every number is a formula, so that the engine can be compared with it.

| File | Model | Weights it was computed from | Licence its repository states |
|---|---|---|---|
| `dinov2-small.example.safetensors` | DINOv2 ViT-S/14, an image encoder: 12 blocks, tokens of 384 numbers, 6 heads, patches of 14 pixels | `facebook/dinov2-small` at revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, `model.safetensors`, SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` | `apache-2.0`, as its repository said on 2026-12-24: quoted, not interpreted |

An image encoder is not a world model: it predicts nothing. It is here as the smallest honest
test that the engine computes what someone else trained (roadmap, W3).

## What the example holds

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

## What the engine gives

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

## What this says and does not say

- **The engine computes this published model as its publisher's code does**, to five parts in a
  million of its largest number, on every backend: the operations of a transformer, their order,
  and the way the weights are read are the publisher's.
- **One image, and a pattern.** Nothing was compared on a photograph, nor on a medical image.
- **Only where the weights were fetched.** Continuous integration does not fetch 84 MiB: there the
  scenario checks the example file and the image, says that the weights are absent, and compares
  nothing.
- **Images of 518 x 518 only.** The publisher's code stretches the positions it holds to another
  size of image; the engine does not, and refuses another size.
- What such an encoder is good for in the workshop, on an ultrasound image or as a part of a world
  model, is not measured here.
