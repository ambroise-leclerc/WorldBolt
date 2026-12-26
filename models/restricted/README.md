# Weights under restricted terms

Weights trained by the workshop on data whose licence limits what may be done with it, its
commercial use for instance, or asks that what is made from it be shared under the same licence
([ADR-022](../../docs/adr/ADR-022-weights-under-restricted-terms.md)). **They are not under
EUPL-1.2**, the licence of the rest of the repository: each file is under the terms it states, and
the table below repeats them. Whoever takes the repository for a use those terms do not allow
leaves this folder out: nothing else in the workshop needs it.

A file here states, in its own metadata, its licence, what that licence limits, the data that
imposes it and the day it was read. Every command that uses its weights says so again. What is
written is a quotation, not advice: read the licence.

![The window with weights whose use is limited: under the origin of the data, their licence and each limit in words](../../docs/images/limits-of-the-weights.png)

<sub>Version 8, on the simulated source.</sub>

| File | SHA-256 | Licence | What it limits | Trained on | Read on |
|---|---|---|---|---|---|
| `patch-predictor-v8.safetensors` | `b5f5a4c3704928037903eb1a065164f4b00160043a7aa83cc630f966bf733bf9` | CC BY 4.0 | Whoever made the data is credited (below) | 48 recordings made from 8 sequences of "Freehand ultrasound without external trackers", version v2, with the 88 simulated and synthetic recordings of version 6 | 2026-12-26 |
| `patch-predictor-v9.safetensors` | `3050515476ae4fe842c5904e49a9ed93a6a7679ad7d80a770aadbf35ccbfb80e` | CC BY 4.0 | The same | The same recordings as version 8 | 2026-12-26 |

**Credit.** "Freehand ultrasound without external trackers", version v2, by Qi Li, Ziyi Shen, Qian Li,
Dean C. Barratt, Thomas Dowrick, Matthew J. Clarkson, Tom Vercauteren and Yipeng Hu,
[DOI 10.5281/zenodo.7740734](https://doi.org/10.5281/zenodo.7740734), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as its page stated on 2026-12-26. Its images were
cut into parts of 128 x 128 pixels, brought to [0, 1], and learned from; none is here. A few numbers of
the file are an example the engine is checked with: they come from a simulated frame. The authors of the set have
no part in this model and do not endorse it.

CC BY 4.0 limits less than the licences this folder was made for: it forbids neither a commercial use nor another
licence for what is made from it. It asks for the credit above, which has to follow the file: that is a limit in the
words of ADR-022, and the file is here for it.

## Patch predictor, version 9: starts from a filter

It learned from the recordings of version 8, by the same recipe. What differs is where its prediction starts: not from the last
frame, but from a weighted sum of the 7 x 7 pixels around each pixel in the last two frames, whose 99 numbers were fitted
once on those recordings and are in the file (`worldbolt-train --from-filter`, REQ-MOD-58). It learned what to add to that.

**How the design was chosen.** Three were trained and compared on 18 recordings, three parts of a sequence of each of six
volunteers: starting from the filter; seeing a margin of 4 pixels around each patch; both. As a part of the error of the better
persistence, averaged over the 18: 0.831, 0.855 and 0.848, where version 8 has 0.851. Four of the six volunteers are those version 8 was
judged on below: they chose this version, and say nothing of it any more.

**What it gives on volunteers nothing had used.** Five more sequences of the same set, one a volunteer, were fetched for this,
cut to the sector, and looked at once, after the version was fixed. Mean squared error, on the reference backend, told nothing of the motion.
Measured on 2026-12-26.

| Sequence | Persistence | v8 | v9 | v8 above the fitted filter by | v9 above it by |
|---|---|---|---|---|---|
| `LH_Par_C_20220421_164425` | 0.000606 | 0.000500 | **0.000488** | 10.5 % | 7.5 % |
| `LH_Par_S_20220503_114233` | 0.000640 | 0.000534 | **0.000519** | 16.6 % | 12.9 % |
| `LH_Ver_C_20220421_131219` | 0.000620 | 0.000543 | **0.000533** | 6.5 % | 4.4 % |
| `RH_Par_L_20220426_175758` | 0.000556 | 0.000469 | **0.000458** | 7.0 % | 4.5 % |
| `RH_Ver_L_20220426_140327` | 0.000618 | 0.000562 | **0.000550** | 8.0 % | 5.8 % |
| Mean | 0.000608 | 0.000522 | **0.000509** | | |

- **It is below version 8 on each of the five, by 2 to 3 %**, and below persistence by 11 to 20 %.
- **The filter fitted on the sequence itself as it comes is still better**, on each of the five (`--compare filter`, the first 300 frames, on those both had
  predicted, AVX2 backend). Starting from a filter fitted on other volunteers took away 22 to 36 % of what separated version 8 from it, not all.
  Nothing here shows that a learned model predicts what the tissue does.
- **What it lacks is how the image moves now.** The same filter fitted on the last frames only and place by place (`--model recent`, REQ-MOD-60), its numbers chosen on
  six other volunteers, has 0.000414, 0.000425, 0.000461, 0.000385 and 0.000492 on the five, in the order of the table: 5 to 12 % below the filter that forgets
  nothing, 20 to 34 % below persistence, and 10 to 18 % below version 9. On those six volunteers, by hand and outside the workshop, over 150 frames of each: a third and a fourth frame given
  to the filter change nothing (1.000 of its error); what version 9 says of a pixel, given to it beside the 98 around, takes 1.5 % off; forgetting, 7.8 %; and forgetting with version 9 beside, 8.4 %.
- **Several frames ahead that filter is further below it.** On the five, over the 1,615 pairs of frames that have four after them, 1, 2, 3 and 4 frames ahead:
  the last frame 0.000613, 0.001293, 0.001935, 0.002543; version 9 through its own images 0.000512, 0.001006, 0.001482, 0.001955; the filter 0.000436,
  0.000792, 0.001118, 0.001440. Six frames ahead, over 1,605 pairs, the filter has 0.002144 and the last frame 0.003708.
- **Trained to start from that filter, the model learned nothing that holds on other images.** Three trainings of 8,000 steps outside the workshop, on the recordings of version 9: the model as it
  is; given what the filter predicts in place of the frame before the last; and that with a margin of 4 pixels. On the 18 parts version 9 was chosen on, as a part of the better persistence, the filter
  alone has 0.7060; the best candidate of each 0.7074, 0.7066 and 0.7069; their last 0.7150, 0.7158 and 0.7081. No version was made of them.
- **Little seems left to gain in how the image moves.** By hand, on the six volunteers: the image displaced by place as its motion is foreseen, then filtered, does worse than the filter alone (0.740 of the error
  of persistence against 0.706), and displaced by the motion found with the frame to come, which nothing can know, 0.674.
- What it still lacks beside that filter is, as for version 8, where the image changes most: in that quarter of each frame 0.001156, where the filter
  has 0.001078 and version 8 0.001202 (`--where`, over the 1,630 frames together). At the edge of its patches it has 0.000513 and in the middle 0.000505, where version 8 has 0.000533 and 0.000508.
- Five sequences of five volunteers, one apparatus, a forearm: nothing about ultrasound images in general.

**On simulated images** it is, on average, the best version so far, one frame ahead:

| | Persistence | v6 | v8 | v9 |
|---|---|---|---|---|
| 16 recordings of unseen scenes, mean | 0.003851 | 0.002363 | 0.002387 | **0.002331** |
| Below both persistences, of 16 | | 16 | 16 | 16 |
| Probe still, seed 100 | 0.004008 | 0.002689 | 0.002733 | **0.002626** |
| Probe swept 5 mm in 4 s, seed 101 | 0.005395 | 0.002557 | 0.002597 | **0.002532** |
| Probe swept 8 mm in 3 s, seed 100 | 0.008693 | 0.002583 | 0.002624 | **0.002560** |
| Tissue that stays in place, probe swept, seed 100 | 0.002776 | 0.000929 | **0.000928** | 0.000944 |
| Synthetic, seed 100 | 0.002837 | **0.002043** | 0.002199 | 0.002234 |
| Three frames ahead, in the latent space | 0.010819 | 0.007224 | 0.007288 | **0.006797** |
| Three frames ahead, through its own images | 0.010819 | 0.007167 | 0.007340 | **0.006718** |
| Simulated arm, 16 seeds: cavity off centre | 0.208 mm | 0.216 mm | 0.210 mm | **0.201 mm** |

- **Three frames ahead it is 6 % below version 6**, in its latent space and through its own images, and never was trained for it. Until 2026-12-26 this
  record said 0.008250 in the latent space, 14 % above version 6. The weights are the same: the workshop applied their filter to the first frame ahead only,
  though the changes the model learned are those that are missing from the filter at every frame.
  On the five sequences above, over 1,615 pairs of frames, it went from 0.001620 to 0.001506 there, where version 8 has 0.001605 and the last frame 0.001935.
  Its own images remain the better way, by little: 0.001482.
- As a guide of the simulated arm it is 0.007 mm better than persistence, give or take 0.001, as version 5 is.
- The five streams under a seed are from the AVX2 backend.

**How it was made, and what is not explained.** With 9 threads in 1,606 s. The same training had been made before, chosen on other recordings, with 20 threads: it wrote the
same weights. A third, with 11 threads, did not: its weights are the same up to step 7,000, and from step 8,000 differ by 0.000002 at most, which changes none of the
figures a training prints. A training is meant to give the same weights on any number of threads. Its first 2,000 steps, repeated 28 times with 6 and
with 7 threads, gave the same weights each time, and the cause was not found. A training now says the digest of its weights at each measure, so that such a parting is seen when it happens.

```bash
build-gcc/app/worldbolt-train SIMULATED... ACQUIRED... --validation heldsweep101.wbrec --actions --from-filter \
    --choose-on PART... --steps 24000 --report 1000 --seed 1 --output new-version.safetensors
```

## Patch predictor, version 8: trained on simulated and acquired images

The model and the format of version 6. What differs is what it learned from (roadmap, T6): the 88 recordings of
version 6, and 48 more made from images acquired by a probe, six parts of 128 x 128 pixels of one sequence of
each of eight volunteers, all inside the sector where the probe sees something. The motion of the probe is not told
in those. It is the first version trained on an acquired image.

**How it was chosen.** A candidate every 1,000 of 24,000 steps of 16 samples, seed 1; the one kept has the smallest
error, as a part of that of the better persistence, on three parts of the sequences of two other volunteers. It is
the last, at 0.845. A control was trained in the same way, chosen on the same images, without the 48 recordings; it is no version and
is not kept.

**What it gives on volunteers neither the training nor the choice saw.** One sequence of each of four, cut to the
sector, 352 x 312 pixels; mean squared error, on the reference backend, the models told nothing of the motion.
Measured on 2026-12-26.

| Sequence | Persistence | v5 | v6 | v7 | v8 | Control |
|---|---|---|---|---|---|---|
| `LH_Par_C_20220418_134227` | 0.001305 | 0.001502 | 0.001980 | 0.001712 | **0.001040** | 0.001285 |
| `RH_Ver_C_20220420_185316` | 0.000755 | 0.000855 | 0.001133 | 0.001041 | **0.000638** | 0.000734 |
| `LH_Par_S_20220420_175954` | 0.000951 | 0.001058 | 0.002202 | 0.001670 | **0.000746** | 0.000886 |
| `LH_Ver_S_20220421_101347` | 0.000615 | 0.000770 | 0.000883 | 0.000839 | **0.000546** | 0.000630 |
| Mean | 0.000906 | 0.001046 | 0.001549 | 0.001316 | **0.000743** | 0.000884 |

- **It is the first version below persistence on acquired images**, on each of the four, by 11 to 22 %.
- **A linear filter does better.** The next pixel taken as a weighted sum of the 7 x 7 pixels around it in the last
  two frames, its 99 numbers fitted on the same eight volunteers, has 0.73 to 0.85 of the error of persistence on
  the four, 0.78 on average, where version 8 has 0.78 to 0.88, 0.82 on average, on the same frames; with 5 x 5 pixels, 0.80; with 3 x 3, 0.84. This was computed by hand,
  outside the workshop, on one pair of frames in four. So what version 8 learned of these images is less than
  what a weighted sum of a few pixels gives: **nothing here shows that it predicts what the tissue does.**
- **The workshop has that filter since**, fitted on the frames of the sequence itself as they come (`--model filter`): 0.74,
  0.80, 0.73 and 0.82 of the error of persistence, in the order of the table, and version 8, told nothing of the motion, is
  6 to 8 % above it on each; told the motion recorded, 16 to 28 % above (`--compare filter`, on the frames both had predicted, AVX2 backend).
- **About half of what it lacks is at the edge of its patches.** It sees each patch of 8 x 8 alone, so a pixel at the edge is
  predicted without half of what is around it. On the same four sequences, told nothing of the motion
  (`worldbolt-train --where`, 2026-12-26, over their 1,051 frames together, and the part it is of persistence):

  | Pixels from the edge of the patch | 0 | 1 | 2 | 3 |
  |---|---|---|---|---|
  | Fitted filter | 0.000665 (0.77) | 0.000663 (0.77) | 0.000663 (0.77) | 0.000663 (0.77) |
  | Version 8 | 0.000727 (0.84) | 0.000703 (0.82) | 0.000690 (0.80) | 0.000687 (0.80) |

  Were every pixel predicted as those in the middle, its error would still be 3 % above the filter, where it is 7 % above.
  So letting the model see around the patch is worth trying, and might not be enough.
- **What it lacks is where the image changes, not in the averaging of noise.** The same measure, by quarter of each frame, its pixels
  put in the order of how much the image changed around them (a mean over 5 x 5 pixels):

  | The image changed | Least | Less | More | Most |
  |---|---|---|---|---|
  | Persistence | 0.000188 | 0.000285 | 0.000567 | 0.002409 |
  | Fitted filter | 0.000208 (1.11) | 0.000281 (0.98) | 0.000485 (0.85) | 0.001682 (0.70) |
  | Version 8 | 0.000215 (1.15) | 0.000290 (1.02) | 0.000506 (0.89) | 0.001828 (0.76) |

  Four fifths of what separates version 8 from the filter is in the quarter that changed most, and nine tenths of what the
  filter gains on persistence is there too. An earlier version of this page said that the filter averages the noise away: on these
  images it hardly does, or it would gain where little changed, as it does on simulated images (0.83 to 0.85 in the three quarters
  that changed least of the stream of seed 100). What it gives here is a following of what moves from one pixel to the next,
  which a model that sees one patch alone cannot do across an edge. The quarters are made knowing the frame to come: they
  say where the errors are, not what could have been known.
- On the whole images of the same sequences, black border included, it has 0.85, 0.93, 0.86 and 0.97 of the error of
  persistence, where version 6 has 5.4 to 6.4 times it (Vulkan backend).
- **Told how the probe moves, it is worse than persistence**, 1.2 to 1.6 times its error on those whole images. The acquired
  recordings it learned from told it nothing of the motion, and the simulated ones a motion the image follows exactly.
- Four sequences of four volunteers, one apparatus, a forearm: nothing about ultrasound images in general.

**What it costs on simulated images.** Beside version 6, in the conditions of the tables of [models](../README.md):

| | Persistence | v6 | v8 | Control |
|---|---|---|---|---|
| 16 recordings of unseen scenes, mean | 0.003851 | **0.002363** | 0.002387 | 0.002789 |
| Below both persistences, of 16 | | 16 | 16 | 12 |
| Probe still, seed 100 | 0.004008 | **0.002689** | 0.002733 | |
| Probe swept 5 mm in 4 s, seed 101 | 0.005395 | **0.002557** | 0.002597 | |
| Probe swept 8 mm in 3 s, seed 100 | 0.008693 | **0.002583** | 0.002624 | |
| Tissue that stays in place, probe swept, seed 100 | 0.002776 | 0.000929 | **0.000928** | |
| Synthetic, seed 100 | 0.002837 | **0.002043** | 0.002199 | |
| Three frames ahead, in the latent space | 0.010830 | **0.007229** | 0.007293 | |
| Simulated arm, 16 seeds: cavity off centre | 0.208 mm | 0.216 mm | 0.210 mm | |

It is 1 % above version 6 on the unseen scenes, on average, and 8 % above it on the synthetic source. As a guide
of the simulated arm it is 0.002 mm worse than persistence, give or take 0.001. The five streams under a seed are from the
Vulkan backend for version 8. The control is the candidate of step 2,000 of 24,000, the acquired images it was chosen on
having stopped it there: it is behind on simulated ones.

**How it was made.** With 10 threads in 1,105 s; a second time with 13, in 859 s, it wrote a file with the same
SHA-256. The sequences are imported six times, once a part (`worldbolt-data --describe --region`), with the columns and rows
"184 128", "328 128", "184 280", "328 280", "64 64" and "448 344"; then:

```bash
build-gcc/app/worldbolt-train SIMULATED... ACQUIRED... --validation heldsweep101.wbrec --actions \
    --choose-on PART... --steps 24000 --report 1000 --candidates --seed 1 --output new-version.safetensors
```
