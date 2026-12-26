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
| `patch-predictor-v6.safetensors` | `c037b6995d08a90d4221724d1d82eb8abe8e292a875aa5f363fe38c637c75edf` | Patch predictor told the motion of the probe, trained on many scenes | The recordings of version 4 and 48 more, each of another scene of the simulated source: 32 with the probe still, 16 with it swept | EUPL-1.2 |
| `patch-predictor-v7.safetensors` | `42e638336e418f9b0f43ee290009b11b030a43089243f6bc37be209491531cbc` | Patch predictor told the motion of the probe, trained three frames ahead in the latent space | The recordings of version 6 | EUPL-1.2 |

**Which one to use.** To predict images of the simulated source, version 6: it is the only one
below both persistences on every scene it was scored on that no training used, and it is a
little below version 4, by 2 % at most, on the scene version 4 was trained on. To guide the simulated
arm, version 5: it is the only one that guides it better than persistence, by little, and it
predicts images worse than versions 4 and 6. On the synthetic source, version 3 or version 4:
version 6 is 11 to 15 % above them there. With a probe that stays still over the scene of ADR-016,
version 2 is a little better than all of them, and fails on the synthetic source. To predict
more than one frame ahead under a probe that stays in place, version 7: three frames ahead it is
4 % below version 6, and one frame ahead 2 % above it. On acquired images, version 9, which
is also a little below version 6 on simulated ones, one frame ahead; it and version 8 are the only ones trained on some,
and below persistence on them, and a linear filter fitted on the sequence does better than both there ([restricted](restricted/README.md)).

**How they were trained.** Versions 1 to 3 by a Python script with PyTorch, kept in `tools/train/`
as their record. Versions 4 to 9 by `worldbolt-train`, the workshop's own trainer, in C++ with no
framework ([ADR-018](../docs/adr/ADR-018-training-in-the-workshops-own-code.md)): new weights are
trained that way.

**Weights trained on data under a restricted licence** go in [restricted](restricted/README.md),
apart, and state the limits of their use themselves
([ADR-022](../docs/adr/ADR-022-weights-under-restricted-terms.md)). Versions 8 and 9 are there: trained on
simulated and acquired images, under CC BY 4.0, which asks that whoever made them be credited. Versions 1 to 7
were committed before a file stated its terms: the workshop says that theirs state none, and the
table above does.

**Weights published by others** are not here and are never committed; what the code of their
publisher gave of one of them, once, is kept as an example the engine is compared with
([published](published/README.md)): `tools/weights/` finds and
fetches them into a folder Git ignores, with a record of where each came from
([its guide](../tools/weights/README.md)).

## The seven versions side by side

Mean squared error over 200 frames that no training used, at 128 x 128, on the reference backend,
each stream recorded once and replayed to every model; and, with the simulated arm guided by what
each predicts, how far the cavity was from the centre of the frames, on average over 16 runs of
240 frames, seeds 101 to 116 (ADR-007; `worldbolt-train --judge`). Measured on 2026-12-24.

| Stream | Persistence | Shifted persistence | Linear extrapolation | v1 | v2 | v3 | v4 | v5 | v6 | v7 |
|---|---|---|---|---|---|---|---|---|---|---|
| Simulated, probe still, seed 100 | 0.004008 | the same: nothing moves the probe | 0.005966 | 0.007727 | **0.002549** | 0.002752 | 0.002709 | 0.003226 | 0.002689 | 0.002768 |
| Simulated, probe swept 5 mm in 4 s, seed 101 | 0.005395 | 0.003833 | 0.008235 | 0.008964 | 0.003404 | 0.003663 | 0.002568 | 0.003071 | **0.002557** | 0.002655 |
| Simulated, probe swept 8 mm in 3 s, seed 100 | 0.008693 | 0.003826 | 0.015635 | 0.012064 | 0.006206 | 0.006259 | 0.002601 | 0.003108 | **0.002583** | 0.002679 |
| Simulated, tissue that stays in place, probe swept 5 mm in 4 s, seed 100 | 0.002776 | 0.001025 | 0.004226 | 0.006768 | 0.001990 | 0.002129 | 0.000949 | 0.001095 | **0.000929** | 0.001030 |
| Synthetic, seed 100 | 0.002837 | the same | 0.004073 | 0.001818 | 0.086531 | **0.001781** | 0.001837 | 0.002546 | 0.002043 | 0.001974 |
| Simulated arm, 16 seeds: cavity off centre, mean | 0.208 mm | 0.324 mm | 0.518 mm | 0.609 mm | 0.212 mm | 0.251 mm | 0.211 mm | **0.201 mm** | 0.216 mm | 0.212 mm |
| The same, against persistence seed by seed | | +0.116 ± 0.001 | +0.310 ± 0.005 | +0.401 ± 0.024 | +0.004 ± 0.004 | +0.043 ± 0.009 | +0.003 ± 0.002 | **-0.007 ± 0.002** | +0.008 ± 0.001 | +0.004 ± 0.001 |

Guided by the frame just acquired, with no delay, which no model can do better than by predicting
that frame: 0.195 mm, -0.013 ± 0.001 against persistence. What follows a ± is the standard error
of the mean difference over the 16 seeds.

### Against a filter fitted as the stream goes

Persistence repeats the noise of the last frame, so a model can be below it by averaging the noise away and predict
nothing. The fitted filter (`--model filter`, REQ-MOD-56) says what that gives: the next pixel as a weighted sum of the
7 x 7 around it in the last two frames, fitted on the frames of the stream already observed. The same streams, on the
198 frames both had predicted (`--compare filter`), measured on 2026-12-26:

| Stream | Fitted filter | v6 | v7 |
|---|---|---|---|
| Simulated, probe still, seed 100 | 0.003101 | 13 % under it | 11 % under it |
| Simulated, probe swept 5 mm in 4 s, seed 101 | 0.003717 | 31 % under it | 29 % under it |
| Simulated, probe swept 8 mm in 3 s, seed 100 | 0.004954 | 48 % under it | 46 % under it |
| Simulated, tissue that stays in place, probe swept 5 mm in 4 s, seed 100 | 0.001862 | 50 % under it | 45 % under it |
| Simulated, scene 401, probe still, seed 401 | 0.002257 | 11 % under it | 9 % under it |
| Synthetic, seed 100 | 0.002119 | 4 % under it | 7 % under it |

So on simulated images these versions do more than average the noise: on the first of them, about 0.7 of what they gain
on persistence is within reach of the filter, and the rest is not. Under a probe that moves they are told the motion, which
the filter is not. **On acquired images it is the other way round**: versions 8 and 9 are above the filter on every sequence
they were measured on ([restricted](restricted/README.md)).

### Against a filter fitted on the last frames

What moves does not go on for ever, nor everywhere alike. The recent filter (`--model recent`, REQ-MOD-60) is the same weighted
sum, fitted on the last two or three frames rather than on all, and by place, 3 x 3 in a frame. Its numbers were chosen on
acquired images, not on these. The same streams and frames, measured on 2026-12-26 on the AVX2 backend:

| Stream | Fitted filter | Recent filter | v6 | v6 above the recent filter by |
|---|---|---|---|---|
| Simulated, probe still, seed 100 | 0.003101 | **0.002300** | 0.002689 | 17 % |
| Simulated, probe swept 5 mm in 4 s, seed 101 | 0.003717 | **0.002356** | 0.002557 | 9 % |
| Simulated, probe swept 8 mm in 3 s, seed 100 | 0.004954 | **0.002512** | 0.002583 | 3 % |
| Simulated, tissue that stays in place, probe swept 5 mm in 4 s, seed 100 | 0.001862 | **0.000806** | 0.000929 | 15 % |
| Simulated, scene 401, probe still, seed 401 | 0.002257 | **0.001862** | 0.002005 | 8 % |
| Synthetic, seed 100 | 0.002119 | **0.001617** | 0.002043 | 26 % |

- **No learned version measured against it is below it**, on simulated images or on acquired ones, one frame ahead, although the learned ones are told how the probe
  moves and it is not. What the section above says of version 6 holds against the filter that forgets nothing, and no further: a weighted
  sum of a few pixels goes as far, when it goes by how the image moves now.
- The mean hides that the learned model is the closer of the two on about half of the frames under a moving probe (99 and 101 of 198), and on 83 of 198
  under a still one: they do not fail on the same frames.
- It is a poor guide of the simulated arm: told nothing of the arm, it carries the arm's own motion on. One run, seed 201: 0.74 mm off centre, where persistence leaves
  0.20 mm; with a guide that learns, one frame further, 0.18 mm and 0.11 mm.
- It says nothing of a cavity, of tissue or of a probe: it is a reference to do better than.

**Several frames ahead** it is given its own predicted images. On the eight unseen scenes of [Several frames ahead](#several-frames-ahead), probe still, the same
1,560 pairs of frames (`worldbolt-train --ahead`, reference backend, 2026-12-26):

| Frames ahead | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| The last frame | 0.003242 | 0.007009 | 0.010830 | 0.014323 |
| Recent filter | **0.002046** | **0.004032** | **0.006630** | 0.009586 |
| v7, carried in the latent space | 0.002437 | 0.004637 | 0.006872 | 0.009150 |
| v9, through its own images | 0.002346 | 0.004493 | 0.006723 | **0.009053** |

- **Four frames ahead the learned versions are below it**, by 5 and 6 %: the first distance at which one of them is, on average over streams.
- That is on simulated images. On acquired ones it stays below them ([the record](restricted/README.md)).

### What the figures of the versions say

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
- **On the scene they share, versions 4 and 6 are within 2 % of each other.** What version 6
  learned from other scenes cost it nothing there, and it is 11 % above version 4 on the
  synthetic source, whose recordings are 8 of its 88 where they were 8 of 40. As a guide of the
  arm it is worse than persistence, by 0.008 ± 0.001 mm: it was not chosen in the loop.
- The simulated streams of this table are one scene, the cavity of ADR-016, from a first-order
  model. Scenes no training used are in the next table. Nothing here is a statement about
  ultrasound images of a patient.

## On scenes no training used

Eight scenes of the simulated source, numbers 101 to 108 (`--scene N`, ADR-016), each with the
seed of its number, recorded once with the probe still and once with it swept 5 mm in 4 s: 16
recordings of 200 frames, 128 x 128, replayed with the actions they carry to every model, on the
reference backend (`worldbolt-train --score`). No training learned from them. Scene 101 swept is
the recording the trainings of versions 6 and 7 were watched on; nothing was chosen on it, their
weights are those of the last step. Mean squared error; measured on 2026-12-24.

| Scene | Probe | Persistence | Shifted persistence | v1 | v2 | v3 | v4 | v5 | v6 | v7 | Control |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 101 | still | 0.003596 | the same | 0.007323 | 0.002764 | 0.002847 | 0.002802 | 0.003154 | 0.002707 | 0.002778 | **0.002702** |
| 102 | still | 0.003608 | the same | 0.007591 | 0.002545 | 0.002691 | 0.002602 | 0.003063 | 0.002535 | 0.002628 | **0.002513** |
| 103 | still | 0.001327 | the same | 0.005627 | 0.001550 | 0.001473 | 0.001343 | 0.001397 | **0.001207** | 0.001264 | 0.001362 |
| 104 | still | 0.005877 | the same | 0.009218 | **0.004037** | 0.004171 | 0.004214 | 0.004751 | 0.004086 | 0.004063 | 0.004129 |
| 105 | still | 0.003197 | the same | 0.007015 | 0.002236 | 0.002362 | 0.002316 | 0.002642 | 0.002242 | 0.002294 | **0.002227** |
| 106 | still | 0.001684 | the same | 0.006013 | 0.001868 | 0.001794 | 0.001711 | 0.001757 | **0.001539** | 0.001581 | 0.001741 |
| 107 | still | 0.001913 | the same | 0.006135 | 0.001647 | 0.001620 | 0.001539 | 0.001666 | **0.001432** | 0.001485 | 0.001523 |
| 108 | still | 0.004695 | the same | 0.008378 | **0.003365** | 0.003457 | 0.003474 | 0.003877 | 0.003368 | 0.003372 | 0.003379 |
| 101 | swept | 0.005091 | 0.003428 | 0.008702 | 0.003695 | 0.003859 | 0.002689 | 0.003035 | **0.002605** | 0.002691 | 0.002613 |
| 102 | swept | 0.004651 | 0.003470 | 0.008521 | 0.003085 | 0.003300 | 0.002513 | 0.002956 | 0.002451 | 0.002554 | **0.002433** |
| 103 | swept | 0.003301 | 0.001387 | 0.007424 | 0.002599 | 0.002717 | 0.001443 | 0.001496 | **0.001317** | 0.001375 | 0.001470 |
| 104 | swept | 0.006527 | 0.005650 | 0.009779 | 0.004494 | 0.004635 | 0.004037 | 0.004563 | **0.003904** | 0.003907 | 0.003970 |
| 105 | swept | 0.004158 | 0.003096 | 0.007878 | 0.002792 | 0.002968 | 0.002253 | 0.002576 | 0.002186 | 0.002250 | **0.002179** |
| 106 | swept | 0.002664 | 0.001625 | 0.006885 | 0.002281 | 0.002316 | 0.001663 | 0.001715 | **0.001512** | 0.001559 | 0.001692 |
| 107 | swept | 0.003747 | 0.001938 | 0.007858 | 0.002727 | 0.002857 | 0.001610 | 0.001735 | **0.001515** | 0.001575 | 0.001601 |
| 108 | swept | 0.005576 | 0.004471 | 0.009190 | 0.003923 | 0.004065 | 0.003308 | 0.003699 | **0.003210** | 0.003244 | 0.003231 |
| Mean | | 0.003851 | | 0.007721 | 0.002851 | 0.002946 | 0.002470 | 0.002755 | **0.002363** | 0.002414 | 0.002423 |
| Below both persistences, of 16 | | | | 0 | 10 | 10 | 12 | 12 | **16** | **16** | 12 |

The control is not a version and is not kept: the training of version 6 with, in place of its 48
scenes, 48 recordings of the one scene of ADR-016 under other seeds, 201 to 248, 32 with the probe
still and 16 with it swept. It says what more recordings give without other scenes.

What these figures say and do not say:
- **Versions 6 and 7, trained on many scenes, are below both persistences on every one of the 16;
  no other is.** Version 4, trained on one scene, is on 12, and so is the control. Version 7, also
  trained for the frames after the next, is 2 % above version 6 on average.
- **What the scenes gave, more recordings of one scene did not.** Versions 4 and 5 and the
  control fail on the same two scenes, 103 and 106, with the probe still and with it swept: they
  are 1 to 8 % above the better persistence there, and version 6 is 5 to 9 % below it. These are
  the two scenes whose cavity changes least, by a tenth of its radius, and the two of the eight
  whose error under persistence is the smallest. Why these two was not measured.
- **On average the gain is small**: 4 % under version 4, of which the control has 2. On five of
  the 16 the control, which saw one scene only, is a little below version 6, by under 1 %. A
  model trained on one scene was already below both persistences on six scenes of eight it had
  never seen. It predicts patch by patch; where a cavity is changes which patches it is in, not
  what a patch looks like. That may be why one scene taught most of it: this was not measured.
- **The control is better on its own scene**: 0.002580, 0.002458 and 0.002500 on the first three
  streams of the table above, 3 to 4 % under version 6, and 0.001008 on the fourth, tissue that
  stays in place, 8 % above it. Scenes were paid for on the scene of ADR-016, by little.
- Version 2, told nothing and trained on one scene, is a little below version 6 on three scenes
  with the probe still, by 1.2 % at most, and far above it with the probe swept.
- **The unseen scenes are drawn from the same ranges as the scenes of the training**, by the same
  hand: one cavity each, the same first-order model. Nothing was measured outside those ranges,
  and how many scenes are needed was not measured either.

## With a second cavity

No version was trained on a scene with more than one cavity. The simulated source can now draw a
second one, which does not pulsate and is carried by the tissue (ADR-016, point 10). Do the
models hold on it? The unseen scenes 102 to 108, each recorded with the probe still and swept,
with and without a second cavity, the same seeds: 14 recordings each way. Scene 101 has no room
for a second cavity. Mean squared error, on the reference backend (`worldbolt-train --score`).
Measured on 2026-12-25.

| | Persistence | v4 | v6 | v7 |
|---|---|---|---|---|
| One cavity: mean over the 14 recordings | 0.003780 | 0.002430 | 0.002322 | 0.002368 |
| With a second cavity | 0.003919 | 0.002523 | 0.002424 | 0.002478 |
| What the second cavity adds, recording by recording, on average | +4.5 % | +4.5 % | +5.6 % | +5.7 % |
| At least and at most | +1.6 to +12.6 % | +1.8 to +8.7 % | +1.6 to +12.8 % | +2.2 to +12.2 % |
| One cavity: recordings below both persistences, of 14 | | 10 | 14 | 14 |
| With a second cavity | | 11 | 14 | 14 |

What these figures say and do not say:
- **Versions 6 and 7 stay below both persistences on every recording**, with a second cavity as
  without. Version 6 is under the better of the two persistences by 22.3 % on average without it
  and by 21.8 % with it; by 5.0 % and 4.5 % on the recording where it is nearest.
- **A second cavity makes every predictor a little worse, persistence included**: there is more
  edge in the image, and filling that changes at each frame. The learned models lose about one
  point more than persistence does.
- It is one kind of second structure: a hole that does not pulsate, of 3 to 5 mm, of the same
  first-order model. A model that predicts patch by patch has seen dark patches with a bright
  edge; it has not seen two things that move differently, and here the second barely moves.
- None of these versions was trained on such scenes, and the loop of the arm was not tried with
  two cavities: its guidance looks for one.

```bash
for n in 102 103 104 105 106 107 108; do
    build-gcc/app/worldbolt --source simulated --scene $n --seed $n --frames 200 --second-cavity --record two$n.wbrec > /dev/null
    build-gcc/app/worldbolt --source simulated --scene $n --seed $n --frames 200 --probe-sweep 5:4 --second-cavity --record twosweep$n.wbrec > /dev/null
done
build-gcc/app/worldbolt-train --score models/patch-predictor-v4.safetensors models/patch-predictor-v6.safetensors models/patch-predictor-v7.safetensors \
    --on two10[2-8].wbrec twosweep10[2-8].wbrec
```

### Does it help to have seen two? Not that these figures can tell

Two trainings, each on the 88 recordings of version 6 and 44 more, with the same steps, samples and
seed as version 6. The 44 are of scenes 1 to 48, 28 with the probe still and 16 swept; scenes 2, 16,
17 and 26 have no room for a second cavity and are left out of both. In the first training they have
a second cavity. In the other, its control, the same scenes have one, drawn from other seeds: it
says what 44 more recordings bring by themselves. Mean squared error on the unseen recordings, on
2026-12-25:

| | Version 6 | Trained with second cavities | Its control |
|---|---|---|---|
| 14 recordings with a second cavity | 0.002424 | 0.002411 | 0.002416 |
| 16 recordings with one cavity | 0.002363 | 0.002360 | 0.002356 |
| Recordings below both persistences | 14 and 16 | 14 and 16 | 14 and 16 |

Recording by recording, with the standard error of the mean of the differences:
- with two cavities, the first training is 4.3e-6 ± 3.3e-6 below its control, and is the lower of
  the two on 8 of 14: they cannot be told apart. Both are below version 6, by 13e-6 ± 5e-6 and
  8e-6 ± 2e-6, half a percent of its error at most: that is what more recordings bring;
- with one cavity, it is 4.4e-6 ± 2.4e-6 above its control.

**So no version was made of it**: the weights are not in the repository, and version 6 stays the one
to use. A model that has seen one cavity in many scenes predicts two about as well as one that has
seen two. What this does not say: each training was made with one seed, and another seed could move
these figures by as much as what separates them; and the second cavity is of the same kind as the
first, a hole that barely moves.

The first training was run twice, on 8 and on 10 threads, and wrote the same file, of SHA-256
`62c573bd31c2f9fc884da4eef78658de04d41d150a6fba40b1a51bf8992d85b3`; the control was run once, and
wrote `ac81641d96e540b139f53298e5e77811005c6ea3dd74401a3a8e5bc78338e8fa`. After the recordings of
version 6:

```bash
# With second cavities; for the control, --seed $((n + 400)) and no --second-cavity
for n in 1 $(seq 3 15) $(seq 18 25) $(seq 27 32); do
    build-gcc/app/worldbolt --source simulated --scene $n --seed $n --frames 200 --second-cavity --record twoscene$n.wbrec > /dev/null
done
for n in $(seq 33 48); do
    build-gcc/app/worldbolt --source simulated --scene $n --seed $n --frames 200 --probe-sweep 5:4 --second-cavity --record twoscenesweep$n.wbrec > /dev/null
done
build-gcc/app/worldbolt-train still[1-8].wbrec sweep[1-8].wbrec fast[1-4].wbrec slow[5-8].wbrec \
    inplace[1-4].wbrec arm[1-4].wbrec synthetic[1-8].wbrec scene[0-9]*.wbrec scenesweep*.wbrec \
    twoscene[0-9]*.wbrec twoscenesweep*.wbrec \
    --validation heldsweep101.wbrec --actions --steps 24000 --report 4000 --output with-second-cavities.safetensors
```

### With four

The same question with `--cavities 4`: one that pulsates and three the tissue carries. Of the unseen
scenes 101 to 116, seven have room for four. One recording each, the probe still, seed 5, 120 frames
of 128 x 128, on the AVX2 backend, against persistence only. Measured on 2026-12-25.

| Scene | 103 | 106 | 109 | 111 | 113 | 114 | 115 |
|---|---|---|---|---|---|---|---|
| Persistence | 0.001657 | 0.002150 | 0.002474 | 0.004360 | 0.003227 | 0.003551 | 0.004877 |
| v6 | 0.001541 | 0.002027 | 0.001965 | 0.003270 | 0.002595 | 0.002718 | 0.003603 |
| Version 6 under it by | 7.0 % | 5.7 % | 20.5 % | 25.0 % | 19.6 % | 23.5 % | 26.1 % |

Version 6 holds on the seven. The scenes are not those of the table above, but for 103 and 106: the
two say nothing of what a third and a fourth cavity add.

### With a second that pulsates

The second cavity given a cycle of its own (`--second-pulsates`, ADR-016, point 12). The unseen scenes
102 to 108, the probe still, 200 frames of 128 x 128, each scene with its number as seed, on the
reference backend, against persistence only. Measured on 2026-12-26.

| Scene | 102 | 103 | 104 | 105 | 106 | 107 | 108 |
|---|---|---|---|---|---|---|---|
| Second carried: persistence | 0.003713 | 0.001492 | 0.005960 | 0.003279 | 0.001748 | 0.002109 | 0.004837 |
| Second carried: v6 | 0.002628 | 0.001361 | 0.004153 | 0.002319 | 0.001633 | 0.001593 | 0.003472 |
| Second pulsates: persistence | 0.003743 | 0.002052 | 0.006064 | 0.003326 | 0.002027 | 0.002400 | 0.005386 |
| Second pulsates: v6 | 0.002646 | 0.001741 | 0.004214 | 0.002355 | 0.001840 | 0.001759 | 0.003788 |
| Version 6 under it by, second carried | 29.2 % | 8.7 % | 30.3 % | 29.3 % | 6.6 % | 24.5 % | 28.2 % |
| Version 6 under it by, second pulsates | 29.3 % | 15.1 % | 30.5 % | 29.2 % | 9.3 % | 26.7 % | 29.7 % |

Version 6, which never saw two things that move by themselves, holds on the seven. Both errors grow
when the second pulsates, and that of persistence by as much or more, but on scene 105, where the
two grow alike. It predicts patch by patch, and a patch at the edge of a cavity looks the same
whichever cavity it is of: that may be why, and it was not measured. The probe was not swept.

## On acquired images

This section is about versions 1 to 7. Versions 8 and 9, trained on acquired images as well, are with their figures in
[restricted](restricted/README.md).

Every one of the seven was trained on simulated and synthetic data. For the first time, the models were run on
images acquired by a probe: two sequences of a published set, "Freehand ultrasound without external
trackers" (Zenodo 7740734, version v2, CC BY 4.0 as stated, read on 2026-12-26), a forearm seen by a
probe that is moved along it by hand, 640 x 480, a frame every 81 and 82 ms on average by the times the files state. They
are the two smallest files of its 228. Mean squared error; versions 1 to 4 and 6 on the reference backend
(`worldbolt-train --score`), versions 5 and 7 on the Vulkan backend. Measured on 2026-12-26.

| Sequence | Frames | Persistence | Linear | v1 | v2 | v3 | v4 | v5 | v6 | v7 |
|---|---|---|---|---|---|---|---|---|---|---|
| `LH_Par_L_20220411_182023` | 137 | **0.000683** | 0.001395 | 0.010181 | 0.193680 | 0.007500 | 0.001896 | 0.000843 | 0.002461 | 0.001653 |
| `RH_Par_L_20220415_175630` | 153 | **0.000606** | 0.001242 | 0.015490 | 0.215560 | 0.010624 | 0.002409 | 0.000768 | 0.003433 | 0.002039 |

What these figures say and do not say:
- **No version is below persistence on them.** Every one is worse than showing the frame before: version
  5 has 1.2 and 1.3 times its error, version 7 has 2.4 and 3.4, version 6 has 3.6 and 5.7, version 2
  some 300. What holds on unseen simulated scenes does not hold here, and nothing measured on
  simulated data said that it would.
- **The order of the versions is another**: version 5 is the nearest by far, and below the linear
  extrapolation, where version 6 is the best of the table of unseen simulated scenes. Why was not
  measured.
- **Persistence is strong here**: 32 % of the pixels are the same in every tenth frame looked at, most of
  them outside the sector the probe sees.
- The probe moves, and the models are told nothing of it: the poses in the header were not
  read. How much of the error that makes was not measured.
- Two sequences, of two forearms, one kind of path. They were chosen for their size alone. Twelve more follow.
- The recordings, the files and any image made from them are not in the repository.

### On fourteen sequences

The same day, twelve more sequences of that set were read, one of each of twelve other volunteers: in turn
for the six kinds of path its publisher names, the smallest file. With the two above, fourteen sequences of
fourteen volunteers. The error of each model as a multiple of that of persistence, which is given itself;
no model was told how the probe moved, the motion having been taken out of the recordings. Every version on
the Vulkan backend.

| Sequence | Frames | Persistence | Linear | v1 | v2 | v3 | v4 | v5 | v6 | v7 |
|---|---|---|---|---|---|---|---|---|---|---|
| `LH_Par_C_20220418_134227` | 176 | 0.000669 | 1.86 | 26.3 | 325 | 16.2 | 3.89 | 1.22 | 5.36 | 3.28 |
| `LH_Par_C_20220420_172243` | 269 | 0.000460 | 1.82 | 29.5 | 465 | 21.3 | 4.57 | 1.24 | 6.73 | 3.85 |
| `LH_Par_L_20220411_182023` | 133 | 0.000700 | 2.04 | 13.8 | 274 | 10.4 | 2.65 | 1.22 | 3.42 | 2.33 |
| `LH_Par_S_20220408_122914` | 197 | 0.000568 | 1.96 | 42.4 | 390 | 22.4 | 5.14 | 1.45 | 7.38 | 4.40 |
| `LH_Par_S_20220420_175954` | 261 | 0.000508 | 1.77 | 43.4 | 421 | 21.9 | 5.38 | 1.41 | 6.41 | 4.35 |
| `LH_Ver_C_20220421_133108` | 320 | 0.000376 | 1.90 | 36.4 | 562 | 26.6 | 5.27 | 1.36 | 8.07 | 4.55 |
| `LH_Ver_S_20220421_101347` | 327 | 0.000378 | 1.97 | 26.6 | 496 | 19.6 | 3.87 | 1.36 | 5.59 | 3.62 |
| `LH_Ver_S_20220421_141539` | 312 | 0.000341 | 1.93 | 51.6 | 622 | 31.2 | 6.45 | 1.55 | 9.37 | 5.47 |
| `RH_Par_L_20220415_175630` | 150 | 0.000614 | 2.05 | 24.8 | 350 | 17.2 | 3.88 | 1.26 | 5.55 | 3.30 |
| `RH_Par_L_20220421_161058` | 257 | 0.000366 | 1.83 | 28.2 | 559 | 23.0 | 4.44 | 1.27 | 6.60 | 3.87 |
| `RH_Par_L_20220425_140700` | 267 | 0.000439 | 1.86 | 27.4 | 455 | 19.5 | 4.22 | 1.26 | 5.92 | 3.68 |
| `RH_Ver_C_20220420_185316` | 295 | 0.000420 | 1.83 | 31.2 | 472 | 20.8 | 4.24 | 1.32 | 6.14 | 3.84 |
| `RH_Ver_L_20220408_124932` | 232 | 0.000404 | 2.12 | 55.1 | 548 | 30.5 | 6.38 | 1.55 | 9.41 | 5.41 |
| `RH_Ver_L_20220421_151624` | 274 | 0.000322 | 2.01 | 39.3 | 646 | 28.6 | 5.49 | 1.44 | 8.33 | 4.73 |
| **Geometric mean** | | 1 | **1.92** | **32.2** | **457** | **21.3** | **4.59** | **1.35** | **6.53** | **3.96** |

- **None is below persistence on any of the fourteen**, the linear extrapolation included: what was seen on
  two sequences holds on the twelve others, for every kind of path.
- **The order is the same on all fourteen**: persistence, version 5 (1.22 to 1.55 times its error), the linear
  extrapolation, versions 7, 4, 6, 3, 1 and 2. On unseen simulated scenes, version 6 is the best.
- The recordings hold the frames whose pose is known, a few less than the files (ADR-020), so the figures of
  the first two sequences differ from those above by a little.
- Fourteen of 228 sequences, one apparatus, one part of the body: nothing about ultrasound images in general.

### Told how the probe moves

The set states the pose of its probe for each frame. Imported with the calibration it publishes, its
recordings tell how far the image went along its rows between two frames ([ADR-019](../docs/adr/ADR-019-metaimage-sequences.md), point 9),
which versions 4 to 7 were trained to use. The error on the same fourteen sequences as a multiple of
that of persistence: the geometric mean, the smallest and the largest.

| | Told nothing | Told the motion | Nearer when told, of 14 |
|---|---|---|---|
| Shifted persistence | 1 | 1.75 (1.21 to 4.11) | 0 |
| v4 | 4.59 (2.65 to 6.45) | 6.93 (4.29 to 27.5) | 0 |
| v5 | 1.35 (1.22 to 1.55) | 3.50 (1.89 to 12.9) | 0 |
| v6 | 6.53 (3.42 to 9.41) | 7.84 (4.76 to 19.2) | 0 |
| v7 | 3.96 (2.33 to 5.47) | 5.13 (3.17 to 18.6) | 5 |

**Told the motion, versions 4, 5 and 6 are worse on every sequence**, and so is persistence, moved by what is
told. Version 7 is worse on nine, and nearer on five, where the probe goes across the least, by 12 % at most. The reason was looked for, by hand and outside the scenarios:

- **The image does not follow the probe as far as the probe goes.** The shift across that best aligns two
  frames that follow each other was compared with what is told: it goes the same way (correlation 0.76 or more on eleven of the
  fourteen, 0.18 to 0.50 on the others), and is 0.03 to 0.78 of it, about a half in the middle of the fourteen. On a
  simulated sequence of the same size, over tissue that stays in place, the same measure gives 0.99, and 1.00 four frames apart.
- The versions learned from simulated images, in which the image follows the probe exactly. They displace
  the frames by what they are told, which is here about twice what is seen.
- Displaced by a quarter of what is told, persistence is nearer on eleven of the fourteen, by 6 % at most,
  looking only at the sector where there is an image; by a half, on six; by the whole, on none.

**Why the image goes half as far is not known.** The skin may go with the probe; the probe also goes out of its
plane, by more than across on six of the fourteen, and turns, which is not told; what stays in the
image whatever the probe sees pulls the measure towards zero. None of these was measured. The
calibration was compared with the images for its direction and its delay, not for its scale.

`worldbolt-train --score WEIGHTS... --on RECORDING... --untold` gives both errors, on the reference backend. On the first
twelve frames of two of the sequences, version 5 has the same errors by it as on the Vulkan backend, to
the sixth decimal; the table is from the Vulkan backend, the reference being too slow for images of this size.

### Why version 5 is the nearest

Two things were found, by hand and outside the scenarios, on 2026-12-26: it was stopped early, and what the
others get wrong first is the black around the image.

**It is step 2,000 of a training of 24,000.** The training of version 5 was run again without the arm, keeping a
candidate every 500 steps: its step 2,000 holds the very tensors of version 5. The errors below are
multiples of that of persistence, geometric means, the models told nothing of the motion.

| Step | Validation error, simulated | Whole images (6 sequences) | Cut to the sector (14) |
|---|---|---|---|
| 500 | 0.003512 | 1.03 | 0.93 |
| 1,000 | 0.003297 | 1.11 | 0.98 |
| 2,000 | 0.003071 | 1.30 | 1.22 |
| 4,000 | 0.002823 | 1.44 | 1.58 |
| 8,000 | 0.002686 | 2.01 | 1.45 |
| 12,000 | 0.002585 | 4.14 | 1.65 |
| 16,000 | 0.002553 | 12.3 | 1.93 |
| 24,000 | 0.002519 | 17.1 | 2.17 |

While the error on simulated images goes down, the error on whole acquired ones goes up, from the first
candidate on. The rule that chose version 5, how it guides the simulated arm, stopped it at step 2,000 for another reason.

**The black around the sector is what goes most wrong.** Nearly a third of each of these images is exactly black, outside
the sector the probe sees. None of the 52 recordings of the training has one patch that is black: the darkest mean of a patch is 0.09
on simulated frames and 0.01 on synthetic ones. On three sequences, at step 24,000:
- the model gives light to the black patches, which are 31 to 35 % of its error;
- every patch is predicted with the mean of the latents of its frame, and the black patches are in that mean. With the
  mean of the other patches in its place, and nothing else changed, the error on those other patches is 3 to 6 times smaller.

The same fourteen sequences, cut to 352 x 312 pixels where all of them have an image, tell the same:

| | v1 | v2 | v3 | v4 | v5 | v6 | v7 |
|---|---|---|---|---|---|---|---|
| Whole images | 32.2 | 457 | 21.3 | 4.59 | 1.35 | 6.53 | 3.96 |
| Cut to the sector | 1.63 | 191 | 2.10 | 1.55 | 1.22 | 1.61 | 1.41 |

Why version 2 stays far was not looked for: it learned from the simulated source alone. Told nothing, none is below persistence there either. Told the motion, versions 4 to 7 are still worse than told nothing.

**The first candidate is below persistence once the black is cut away** (0.93 on average, 0.90 to 0.98, on
all fourteen), having seen simulated and synthetic images only. This is not a model that predicts: the last frame smoothed over 3 x 3 pixels
has 0.92 (0.90 to 0.93). Below persistence, on acquired images, is a low bar: noise that
is smoothed passes it. That candidate was also picked by looking at these sequences, and it is not a version.

## The candidates of a training

A training measures its weights every so many steps, and writes those of its last step, or with
`--loop` those of the step that guided best. With `--candidates` it also keeps the weights of
each of those steps as a file of its own, `OUTPUT-stepN` beside `OUTPUT`, which says that it is a
candidate and what was measured of it. A candidate is a file to look at and compare, not a
version: committing weights follows ADR-013, whatever step they are of. From the window
(`--train-candidates`) each can be put in the session while the training still runs.

```bash
build-gcc/app/worldbolt-train scene*.wbrec --validation heldsweep101.wbrec --steps 24000 --report 2000 --candidates --output new-version.safetensors
build-gcc/app/worldbolt-train --score new-version-step*.safetensors --on held10[1-8].wbrec
```

## At two precisions

What does a model lose when its numbers are kept in 16-bit floats? The half-precision backend is
the reference backend with what it is given, weights and frames, and what each operation gives
rounded to the nearest 16-bit float (ADR-006, point 3; roadmap, E4). Each model is compared with
itself, on the 16 recordings of scenes no training used and, as a guide of the simulated arm, on
16 seeds (`worldbolt-train --score ... --half`, `--judge ... --half`). Measured on 2026-12-25.

| | v4 | v5 | v6 | v7 |
|---|---|---|---|---|
| Mean squared error on the 16 recordings, in 32-bit floats | 0.002470 | | 0.002363 | 0.002414 |
| What 16-bit floats add to it, on average | +1.6e-07 | | +6.5e-08 | +9.3e-08 |
| The same, as a part of the error | +0.006 % | | +0.003 % | +0.004 % |
| On the recording where it changes most | +4.8e-07 | | +2.0e-07 | +1.9e-07 |
| In the loop of the arm, 16 seeds: the cavity off centre, in 32-bit floats | | 0.201 mm | 0.216 mm | |
| What 16-bit floats change of it, seed by seed | | +0.00001 mm | -0.00004 ± 0.00001 mm | |

What these figures say and do not say:
- **Kept in 16-bit floats, these models predict and guide as they do in 32-bit floats**: the
  error on images moves in its fifth significant figure, and the arm by a hundredth of a
  micrometre, where two guides differ by micrometres. One pixel of one frame moves by 2e-3 of an
  intensity at most: the frames are not the same frames.
- **It is a lower bound of what the precision costs.** Only what each operation gives is rounded:
  the sums inside it are those of the reference, in 64-bit floats. A backend that summed in 16-bit
  floats would lose more, and none does.
- **Nothing is gained yet**: the half-precision backend is the reference, and no faster. What the
  measure says is that a backend that held these weights and frames in half the memory would have
  room to.
- A small model, whose numbers are of the order of 1. The image encoder, which adds up hundreds
  of terms in each attention, was not measured.

```bash
build-gcc/app/worldbolt --source simulated --scene 3 --model learned --weights models/patch-predictor-v6.safetensors --backend half
build-gcc/app/worldbolt-train --score models/patch-predictor-v6.safetensors --on held10[1-8].wbrec heldsweep10[1-8].wbrec --half
build-gcc/app/worldbolt-train --judge models/patch-predictor-v5.safetensors --half --loop-runs 16
```

## Several frames ahead

From two frames the model can give more than the next one: the latent its predictor gave stands
for the latent of the frame it predicted, and the predictor is asked again; no frame is encoded
after the first two (`PatchPredictor::ahead`). Version 7 was trained for that, three frames
ahead; the others were not. The other way to look ahead needs no training: give the model its own
predicted image as if it were a frame.

The eight unseen scenes of the table above, probe still, 1,560 pairs of frames: the mean squared
error against the frame that came, by how far ahead (`worldbolt-train --ahead`), on the reference
backend. Measured on 2026-12-24.

| Frames ahead | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| The last frame | 0.003242 | 0.007009 | 0.010830 | 0.014323 |
| v4, carried in the latent space | 0.002504 | 0.005018 | 0.007729 | 0.010510 |
| v4, through its own images | 0.002504 | 0.005044 | 0.007932 | 0.011093 |
| v6, carried in the latent space | **0.002393** | 0.004724 | 0.007229 | 0.009836 |
| v6, through its own images | **0.002393** | 0.004710 | 0.007173 | 0.009690 |
| v7, carried in the latent space | 0.002437 | **0.004637** | **0.006872** | **0.009150** |
| v7, through its own images | 0.002437 | 0.004691 | 0.007081 | 0.009557 |

What these figures say and do not say:
- **Trained three frames ahead, the model is nearer three frames ahead**: 4 % under the better
  way of version 6, and 6 % four frames ahead, one more than it was trained for. Two frames ahead
  the gain is under 2 %.
- **It costs the next frame**: 2 % above version 6 one frame ahead.
- **For the model trained ahead, the latent space is the better way to look ahead**; for the one
  that was not, its own images are, by little. A latent that was predicted is not quite the latent
  of a frame, unless the model has learned to be given it.
- **Every way, the error grows with how far ahead about as the last frame's does**: three frames
  ahead version 7 is 37 % under the last frame, where it is 25 % under it one frame ahead. Part of
  what is left cannot be predicted: the speckle of what fills the cavity and the noise of the
  receiver are drawn anew at each frame.
- **Under a probe that goes on moving**, the model has to be told every motion up to the frame. A
  latent cannot be displaced as a frame is, so everything is predicted as seen from where the
  first step left the probe, and what comes out is displaced (MOD-LEARNED-025). The same eight
  scenes under a probe swept 5 mm in 4 s, 1,560 pairs of frames, measured on 2026-12-26:

  | Frames ahead | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|
  | The last frame | 0.004469 | 0.010114 | 0.015348 | 0.019718 |
  | The last frame displaced as the probe moved | 0.003138 | 0.006741 | 0.010482 | 0.013942 |
  | v6, carried in the latent space | **0.002341** | 0.004557 | 0.007016 | 0.009612 |
  | v6, through its own images | **0.002341** | **0.004490** | 0.006742 | 0.009047 |
  | v7, carried in the latent space | 0.002398 | 0.004506 | **0.006720** | **0.009007** |
  | v7, through its own images | 0.002398 | 0.004519 | 0.006730 | **0.009007** |

  Version 7 is no worse than where the probe stays, but the two ways to look ahead are then worth
  the same, and version 6 through its own images is within 0.5 % of them. No version was trained ahead under a moving probe:
  `--latent-steps` carries a sample only where the probe stays.
- **A frame ahead guides the simulated arm better than the next one, when it is predicted for a
  probe that stays**: version 7 one frame further leaves the cavity 0.149 mm off centre, against
  0.212 mm. Predicted for a probe that goes on moving, it makes every guide worse; and a line
  through where the cavity was does better than any of them, with no learned model (ADR-007).

## What the latents hold

The model predicts in a latent space: its encoder turns each patch of 8 x 8 pixels into 64
numbers, and its predictor gives the 64 numbers of that patch in the frame to come. One question
was asked of them (roadmap, T5; `worldbolt-train --latents`): **can the phase of the cavity's
cycle be told from them?** The cavity of the simulated source pulsates 1.2 times a second, so the
phase of every frame is known. A straight line was fitted from the latents to that phase on 6
runs of 100 frames, seeds 1 to 6, and tried on 4 others, seeds 101 to 104. What follows is how far
what the line tells is from the phase, on average; a line that tells nothing is 90 degrees away.
Measured on 2026-12-24.

| From | Pixels | v1 | v2 | v3 | v4 | v5 | v6 | v7 |
|---|---|---|---|---|---|---|---|---|
| One frame: its mean latent, or its mean patch | 50.1 | 46.1 | 47.9 | 47.9 | 48.8 | 47.7 | 46.9 | 46.3 |
| Two frames that follow each other | 6.0 | 4.8 | 4.4 | 3.7 | 4.5 | 5.0 | 4.0 | 4.1 |
| The latent predicted for the next frame, alone, for the phase of that frame | | 6.7 | 4.5 | 5.8 | 4.8 | 5.0 | 6.0 | 4.7 |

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
  not read is not shown to be absent. One scene, that of ADR-016, and one pace of the cavity, for
  every version: version 6, which learned from cavities at other paces, was asked no more.
- Latents are for inspection: they are never what two models are compared on (ADR-006, point 9).

The probe stayed over the cavity in those runs. Asked again while it moves
(`--probe-sweep`), on 2026-12-25, with the same seeds, each run starting elsewhere in the cycle so
that where the probe is does not say the phase; versions 4 to 7 are told the motion, and the second
figure is of the same model told nothing:

| The probe goes | From | Pixels | v1 | v2 | v3 | v4 | v5 | v6 | v7 |
|---|---|---|---|---|---|---|---|---|---|
| 5 mm to each side and back in 4 s | Two frames | 5.8 | 4.6 | 3.9 | 3.9 | 4.0 / 3.9 | 4.6 / 4.4 | 4.2 / 3.9 | 4.2 / 4.2 |
| | The latent predicted, alone | | 6.1 | 4.3 | 4.9 | 4.9 / 5.7 | 4.4 / 4.2 | 4.9 / 4.8 | 4.5 / 4.4 |
| 10 mm to each side and back in 2 s | Two frames | 5.7 | 4.7 | 4.3 | 3.8 | 3.9 / 4.2 | 4.7 / 4.3 | 3.9 / 3.9 | 4.2 / 4.3 |
| | The latent predicted, alone | | 6.3 | 5.1 | 5.8 | 5.4 / 7.8 | 4.7 / 4.7 | 5.0 / 5.8 | 4.7 / 6.1 |

- **The phase is told as well while the probe moves as when it stays**, by every version. From one
  frame it still is not: 42 to 47 degrees.
- What is asked is the mean over the patches of a frame, and a mean does not say where in the frame
  the cavity is: that a displaced cavity gives the same phase is in good part the mean's doing, and
  is not shown of each patch.
- Being told the motion helps the latent predicted under the faster sweep for versions 4, 6 and 7,
  by 0.8 to 2.4 degrees, and does nothing for version 5. Each figure is from 4 runs: such
  differences are small beside what other seeds could give, which was not measured.

## Patch predictor, version 7: trained three frames ahead

The model, the format and the recordings of version 6, with the same 24,000 steps of 16 samples,
seed 1, and the weights of the last step. What differs is what it is asked (roadmap, T5): besides
the next frame, the two after it, each predicted in the latent space from the latent predicted
before it (`worldbolt-train --latent-steps 3`, ADR-018, point 8). Each further frame is asked for
the latent of its frame and, once every change up to it is added to the last frame, for that
frame; together the two further frames weigh as much as the first.

A sample is carried ahead only where the probe did not move after the next frame: 48 of its 88
recordings have a probe that never moves, the 40 others give samples of one frame ahead only. The
file says `latent_steps: 3` in its metadata.

Trained in 1,558 s on 12 threads of the development machine, while other work ran on it. Alone on
its 24 threads a step takes 64.6 ms, twice a step of one frame ahead (31.6 ms). Trained a second
time, it wrote a file with the same SHA-256.

What it does is in the tables above: several frames ahead, on scenes no training used; one frame
ahead, where it is 2 % above version 6 on those scenes and 3 to 4 % above it on the scene of
ADR-016; on tissue that stays in place under a swept probe it is just above shifted persistence
(0.001030 against 0.001025), where versions 4 and 6 are below. As a guide of the simulated arm it
is at 0.212 mm, 0.004 ± 0.001 mm worse than persistence: it guides with its next frame, as the
others do. Its predicted latent tells the phase of the cavity's cycle to 4.7 degrees, against 6.0
for version 6.

Its command, after the recordings of version 6, and how it was measured:

```bash
build-gcc/app/worldbolt-train still[1-8].wbrec sweep[1-8].wbrec fast[1-4].wbrec slow[5-8].wbrec \
    inplace[1-4].wbrec arm[1-4].wbrec synthetic[1-8].wbrec scene[0-9]*.wbrec scenesweep*.wbrec \
    --validation heldsweep101.wbrec --actions --latent-steps 3 --steps 24000 --report 2000 --output new-version.safetensors

# Any weights several frames ahead
build-gcc/app/worldbolt-train --ahead models/patch-predictor-v6.safetensors models/patch-predictor-v7.safetensors \
    --on held10[1-8].wbrec
```

## Patch predictor, version 6: trained on many scenes

The model, the format and the training of version 4: 24,000 steps of 16 samples, seed 1, the
weights of the last step. What differs is what it learned from (roadmap, T2): the 40 recordings of
version 4 and 48 more, each of another scene of the simulated source and with the seed of its
number (`--scene N`, ADR-016). Scenes 1 to 32 with the probe still, scenes 33 to 48 with the probe
swept 5 mm in 4 s; 200 frames each, 128 x 128. A scene is where its cavity is, its size and its
cycle, the frequency and the beam of the probe, and what tissue takes from the wave; every scene
is one cavity.

Trained in 757 s on the 24 threads of the development machine, 31.6 ms a step. Trained a second
time, on 12 threads, it wrote a file with the same SHA-256.

It is scored on scenes no training used: the 16 recordings of the table above, on each of which
it is below both persistences; and, in a scenario that is run with the others, on six more scenes,
301 to 306, a second each with the probe still and swept, where it is below both on the twelve
runs, with a mean error of 0.003955 against 0.004074 for version 4 and 0.006242 for persistence.
On those six, version 4 is below both too.

Where it is worse than another version is said with the tables: on the synthetic source, and as a
guide of the simulated arm (0.216 mm off centre against 0.208 mm with persistence). It was not
chosen in the loop, as version 5 was: a version that is both was not trained.

The recordings it adds to those of version 4, its command, and how it was scored:

```bash
# after the recordings of version 4, below
for n in $(seq 1 32); do
    build-gcc/app/worldbolt --source simulated --scene $n --seed $n --frames 200 --record scene$n.wbrec > /dev/null
done
for n in $(seq 33 48); do
    build-gcc/app/worldbolt --source simulated --scene $n --seed $n --frames 200 --probe-sweep 5:4 --record scenesweep$n.wbrec > /dev/null
done
# scenes no training uses
for n in $(seq 101 108); do
    build-gcc/app/worldbolt --source simulated --scene $n --seed $n --frames 200 --record held$n.wbrec > /dev/null
    build-gcc/app/worldbolt --source simulated --scene $n --seed $n --frames 200 --probe-sweep 5:4 --record heldsweep$n.wbrec > /dev/null
done
build-gcc/app/worldbolt-train still[1-8].wbrec sweep[1-8].wbrec fast[1-4].wbrec slow[5-8].wbrec \
    inplace[1-4].wbrec arm[1-4].wbrec synthetic[1-8].wbrec scene[0-9]*.wbrec scenesweep*.wbrec \
    --validation heldsweep101.wbrec --actions --steps 24000 --report 2000 --output new-version.safetensors

# Any weights on recordings no training used, beside the two persistences
build-gcc/app/worldbolt-train --score models/patch-predictor-v4.safetensors models/patch-predictor-v6.safetensors \
    --on held10[1-8].wbrec heldsweep10[1-8].wbrec
```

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
    --validation sweep101.wbrec --actions --loop --steps 24000 --report 2000 --output new-version.safetensors

# How any weights guide the arm, beside the reference predictors
build-gcc/app/worldbolt-train --judge models/patch-predictor-v4.safetensors models/patch-predictor-v5.safetensors --loop-runs 16
```

## Patch predictor, version 4: told the motion of the probe

Another format of weights (`worldbolt.patch-predictor.v2`), read by the same model
(`src/models/Learned.cppm`). Before anything is computed, the two frames are displaced across as
the probe moved, so that each is seen as from where the next frame will be taken; the predictor is
also given how far each was displaced. What is learned is what is left once the known motion is
taken out. Told nothing, or not what a column of the image covers, it displaces nothing.

A third format (`worldbolt.patch-predictor.v3`) is of the same model whose encoder also sees a margin of pixels around each
patch, as wide as its metadata say (`margin`): REQ-MOD-57. No committed version is of it. A first training with a margin of
4 pixels was stopped at 20,000 of its 24,000 steps because it did no better on the six recordings it was chosen on, and this page said so; on four
other volunteers, told the motion, that candidate did better than version 8 (0.000798 against 0.000844), so it was trained to its end and compared on more:
it came behind version 9 ([restricted](restricted/README.md)). A fourth
(`worldbolt.patch-predictor.v4`) starts from a filter, held in its tensor `filter`, instead of the last frame: REQ-MOD-58. Version 9 is of it.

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
