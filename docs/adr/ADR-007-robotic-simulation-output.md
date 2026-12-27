# ADR-007: A simulated arm holds the probe, simulated by MuJoCo

## Status
Accepted (2026-12-24). MuJoCo was chosen by the author of the workshop on that day. This text
replaces the proposal of 2026-12-23: what was built differs from it on three points, which the
decision states.

## Context
The workshop's outputs are to include robotic simulation. The use case the bibliography supports
is a probe holder: Cardiac Copilot gives probe-movement guidance for echocardiography, and
DreamReg treats ultrasound acquisition as action-dependent. In both, what the model sees next
depends on how the probe moves. That closes a loop the workshop did not have: an output whose
state feeds back into the source, and a model that may be told what was done.

The simulated source of ADR-016 renders what a probe sees from where it is. What it knows of the
probe is one number, its place along the surface: the image plane is the whole world of that
model.

What was measured when the loop was first closed, on the development machine: 240 frames at
128 x 128, the tissue drifting 4 mm to each side in 4 s under the arm.

| What guides the arm | Cavity off centre, mean | At worst |
|---|---|---|
| Nothing | 2.55 mm | 4.00 mm |
| The frame just acquired, with no delay | 0.19 mm | 0.46 mm |
| The frame persistence predicts | 0.21 mm | 0.62 mm |
| The frame shifted persistence predicts | 0.32 mm | 0.67 mm |
| The frame linear extrapolation predicts | 0.50 mm | 1.33 mm |
| The frame the patch predictor predicts | 0.64 mm | 1.83 mm |

Measured again when models were first judged in the loop (roadmap, T4), on 16 runs, seeds 101 to
116, each guide compared with persistence seed by seed:

| What guides the arm | Cavity off centre, mean | Against persistence |
|---|---|---|
| The frame just acquired, with no delay | 0.195 mm | -0.013 ± 0.001 mm |
| The frame persistence predicts | 0.208 mm | |
| The frame version 5 of the patch predictor predicts, chosen in the loop | 0.201 mm | -0.007 ± 0.002 mm |
| The frame version 4 predicts, told the motion of the probe | 0.211 mm | +0.003 ± 0.002 mm |
| The frame shifted persistence predicts | 0.324 mm | +0.116 ± 0.001 mm |

One seed does not tell two guides apart: what a seed changes, 0.005 mm, is as large as what
separates the best of them. And predicting the frame cannot do better than having it: 0.195 mm is
the floor of this loop, set by the arm's response and by a controller that follows what it sees
at once. A guide that does better has to anticipate, which this record does not describe.

*(added on 2026-12-25)* **A first way to anticipate was tried, and makes every guide worse.** The
guidance can be told to look further (`--anticipate N`): at the frame the model predicts N frames
after the one being acquired, so that the arm is commanded to where the cavity is expected to be.
On the same 16 seeds, each guide against itself looking at the frame being acquired
(`worldbolt-train --judge ... --anticipate`):

| What guides the arm | At the frame | 1 further | 2 further | 3 further | 5 further |
|---|---|---|---|---|---|
| Version 5, chosen in the loop | 0.201 mm | 0.293 mm | 0.404 mm | 1.15 mm | 31 mm |
| Version 6, trained on many scenes | 0.216 mm | 0.280 mm | 0.348 mm | 2.6 mm | 35 mm |
| Version 7, trained three frames ahead | 0.212 mm | 0.277 mm | 0.344 mm | 7.6 mm | 40 mm |
| Shifted persistence | 0.324 mm | 0.448 mm | 0.569 mm | 2.8 mm | 12 mm |
| Linear extrapolation | 0.518 mm | 0.826 mm | 1.08 mm | 1.27 mm | 1.53 mm |

One frame further costs a learned guide 0.065 to 0.092 mm, sixty times what a seed changes; from
three frames the arm no longer follows the cavity, and from five it is at the end of its reach.
Persistence predicts the same frame however far it is asked, and is unchanged. A likely reason,
which was not measured: a model asked for a frame further ahead takes the probe to go on moving as
it last did, and the arm is then commanded on top of a motion it is already making; with a
controller that corrects the whole of what it sees at once, that is a correction made twice. What
this says is that looking further with these models and this controller does not anticipate: a
guide that does has to know what the arm will do, or a controller that corrects less, and neither
existed then.

*(added on 2026-12-26)* **Anticipating from where the arm is does better than the frame just
acquired.** The likely reason above was the reason. The arm is commanded from where it is, so
where the cavity will be has to be found with the arm's own motion left out. Two ways do it
(`--anticipate-by`), and both go under the floor above:
- `staying`: the frame the model predicts for a probe that stays where the next frame finds it,
  which a learned model carries in its latent space (`WorldModel::predictHeld`);
- `tracking`: a straight line in time, by least squares, through where the cavity was seen in the
  frame of the arm over the last 8 frames. The model gives only the frame being acquired.

Each on 16 runs, seeds 101 to 116; then the same on seeds 201 to 216, which chose nothing:

| What guides the arm | Seeds 101 to 116 | Seeds 201 to 216 |
|---|---|---|
| The frame just acquired, with no delay | 0.195 mm | 0.193 mm |
| Version 7, at the frame being acquired | 0.212 mm | 0.211 mm |
| Version 7, `staying`, 1 frame further | 0.149 mm | 0.149 mm |
| Version 7, `staying`, 2 frames further | 0.150 mm | 0.150 mm |
| Version 5, `tracking`, 1 frame further | 0.121 mm | 0.121 mm |
| Version 5, `tracking`, 2 frames further | 0.139 mm | 0.137 mm |
| Shifted persistence, `tracking`, 2 frames further | 0.122 mm | 0.121 mm |

What these figures say and do not say:
- **A line does better than the latent space, and needs no learned model**: shifted persistence,
  which learns nothing, is with it as good a guide as version 5. What the world model brings here is
  not worth what a filter of eight positions brings.
- **The model has to be told the motion of the arm.** Persistence is told nothing: a line makes it
  worse, 0.344 mm against 0.217 mm over one run of 120 frames, since the motion of the arm is taken for that
  of the tissue (ROB-GUIDE-002).
- **How far to look was read on these runs**, for one drift, slow and regular, and one arm. From
  three frames further version 5 is worse again (0.230 mm along a line, four seeds). Other drifts
  were tried since: see below.
- Looking no further stays the default: it is what the figures above were measured with.

*(added on 2026-12-26)* **Under a drift that is not regular, the learned model is worth its place.** A sine is
the easiest motion to follow. The tissue can now drift otherwise (`--drift MM:SECONDS:resting|uneven`): resting
on one side and going to the other and back in less time, by the curve 1 - 2 cos⁶ used for breathing in
radiotherapy (Lujan et al., Medical Physics, 1999); or so with each cycle lasting, and going as far, up to 30 % more or less, drawn
from the seed of the run. It is a curve and not a recording: no breathing was measured. Each guide on 16 runs, seeds
201 to 216, along a line; the drifts are of 4 mm to each side (`worldbolt-train --judge ... --drift ...`):

| What guides the arm | Regular, 4 s | Resting, 4 s | Uneven, 4 s | Uneven, 2.5 s |
|---|---|---|---|---|
| The frame just acquired, with no delay | 0.193 mm | 0.203 mm | 0.215 mm | 0.321 mm |
| Shifted persistence, 2 frames further | **0.121 mm** | 0.165 mm | 0.180 mm | 0.347 mm |
| Version 5, 1 frame further | **0.121 mm** | **0.139 mm** | **0.142 mm** | **0.244 mm** |

- **What was said above of the line held for the regular drift only.** There shifted persistence is as good a guide as
  version 5; on the other three it is 0.026, 0.038 and 0.103 mm worse, and on the fastest it is worse than the frame just
  acquired. Shifted persistence takes the tissue to be still, and has to look two frames further to make up for it: a line
  looks far wrong where the motion turns. Version 5 predicts part of the motion, so it has to look less far.
- The same four drifts on seeds 101 to 108 give the same order: 0.120 and 0.121, 0.162 and 0.138, 0.149 and 0.127, 0.312
  and 0.230 mm.
- A faster drift leaves every guide farther: the arm needs about three frames to settle.

*(added on 2026-12-26)* **Learning how the tissue moves, as the frames come, does better than a line where the
drift is uneven and fast.** `--anticipate-by learning` goes by the same places as the line, and foresees each step of the
cavity as a weighted sum of the 12 before it, fitted by least squares on every step seen since the run began; until 24
were learned from, it is the line. The number of steps was taken from a trial outside the loop, on drawn curves with noise.
Same guides, same 16 seeds, 201 to 216:

| What guides the arm | Regular, 4 s | Resting, 4 s | Uneven, 4 s | Uneven, 2.5 s |
|---|---|---|---|---|
| Shifted persistence, 2 frames further, along a line | 0.121 mm | 0.165 mm | 0.180 mm | 0.347 mm |
| Shifted persistence, 2 frames further, learning | 0.121 mm | 0.141 mm | 0.154 mm | 0.226 mm |
| Version 5, 1 frame further, along a line | 0.121 mm | 0.139 mm | 0.142 mm | 0.244 mm |
| Version 5, 1 frame further, learning | 0.128 mm | 0.136 mm | 0.141 mm | **0.193 mm** |

- On the fastest drift it takes a fifth off what version 5 leaves along a line, and a third off for shifted persistence. On the
  regular one it is no better, and worse by 0.007 mm for version 5: a line has nothing to learn.
- **What the learned model brings shrinks**: 0.103 mm on the fastest drift along a line, 0.033 mm when the motion is learned.
  Part of what version 5 knew better was how the tissue was going, which twelve weights fitted on the run also say.
- **It runs away with a model that is not told the motion of the arm.** Persistence repeats a frame seen from where the arm
  was: the arm's own motion is taken for that of the tissue, then learned, and commanded again. It ends 5.6, 5.7, 6.3 and
  7.0 mm off centre on the four drifts one frame further, and 6 to 24 mm two frames further, where a line leaves 0.145 to 0.255 mm one frame
  further. *(corrected on the same day)* The guide was wrong, not the model: see below.
- The worst frame is early, before anything was learned: 1.43 mm on the fastest drift.

*(added on 2026-12-26)* **A model told nothing of the arm guides it too, once the guide knows from where it saw.** Such a
model shows the cavity as it was seen from where the probe was one frame before. The guide took it as seen from where the
probe is: the arm's own motion became that of the tissue. A model now says whether it uses what it is told
(`WorldModel::usesActions`); for one that does not, the guide that follows places takes the cavity as where it was one frame before, and
foresees one frame more. The other guides are as they were. Persistence, 16 runs, seeds 201 to 216, one frame further:

| Persistence | Regular, 4 s | Resting, 4 s | Uneven, 4 s | Uneven, 2.5 s |
|---|---|---|---|---|
| Along a line, before | 0.145 mm | 0.162 mm | 0.172 mm | 0.255 mm |
| Along a line, now | 0.121 mm | 0.165 mm | 0.180 mm | 0.348 mm |
| Learning, before | 5.6 mm | 5.7 mm | 6.3 mm | 7.0 mm |
| Learning, now | 0.121 mm | 0.141 mm | 0.154 mm | 0.226 mm |

- **It is now what shifted persistence gives two frames further**, on the four drifts, to 0.001 mm: the two hold the same frame, and
  differ only in who takes the arm's motion out. That is what says the guide is right.
- **Along a line, persistence does worse than before where the drift is uneven and fast**: the mistake made it look less far, and a line
  is wrong where the motion turns. It was right for a reason that was not one.
- So what is said above, that a model has to be told the motion of the arm, held for this guide and not for the task. The figures above of persistence and
  of linear extrapolation along a line are those of the guide as it was.
- Linear extrapolation and the versions told nothing (1 to 3) predict part of the motion of the arm with that of the tissue: for
  them one frame before is not quite where they saw from. None runs away, and version 2 left the cavity 0.3 mm off centre on the fastest drift, 4.4 mm at worst.

*(added on 2026-12-26)* **When a command takes time to reach the arm, foreseeing is worth more, up to a point.** Until here a
command reached the arm as soon as it was given. With `--command-delay N` it does N frames later, as over a link and a controller
that take time; the guide is not told. Persistence, 8 runs of 240 frames, seeds 101 to 108, frames 1/30 s apart, a guide that
looks as many frames further as the delay, and one more:

| Commands late by | Regular, 4 s: no further | along a line | learning | Uneven, 2.5 s: no further | along a line | learning |
|---|---|---|---|---|---|---|
| 0 frames | 0.21 mm | 0.12 mm | 0.12 mm | 0.33 mm | 0.31 mm | 0.21 mm |
| 1 frame | 0.33 mm | 0.16 mm | 0.16 mm | 0.52 mm | 0.47 mm | 0.30 mm |
| 2 frames | 0.46 mm | 0.22 mm | 0.20 mm | 0.73 mm | 0.65 mm | 0.41 mm |
| 4 frames | 0.74 mm | 0.35 mm | 0.29 mm | 1.19 mm | 1.05 mm | 0.69 mm |
| 8 frames | 1.25 mm | 0.70 mm | 0.58 mm | 1.96 mm | 2.00 mm | 1.91 mm |

- **Learning how the tissue moves takes off 42 to 61 % at every delay of the regular drift, and 35 to 44 % of the uneven one up to 4 frames.**
- **Eight frames late over the uneven drift, nothing tried here helps**: a quarter of a second is a tenth of a cycle that no two of are alike.
- How far to look was not chosen on these runs: it is the delay and one frame, as above without a delay. Another distance may do better.
- The learned versions are judged with a delay below.

*(added on 2026-12-26)* **A cavity that leaves the plane of the image is lost, and the arm waits.** Tissue does not move along the
line of the arm only. With `--out-of-plane MM:SECONDS` it also drifts across the plane of the image: the plane cuts less of the cavity, a
sphere of 8 mm of radius that pulsates (ADR-016, point 13), then none of it. The arm has no axis to follow it there. Persistence, 8 runs of 300
frames, seeds 101 to 108, the drift along the line regular (4 mm, 4 s), that across the plane regular in 5 s; a guide that looks further
looks 1 frame further; off centre along the line, on average, and at worst:

| Across the plane | Frames with no cavity | Not guided | No further | Along a line | Learning |
|---|---|---|---|---|---|
| none | 0 of 300 | 2.55 mm, 4.0 | 0.20 mm, 0.6 | 0.12 mm, 0.6 | 0.12 mm, 0.6 |
| 6 mm | 0 of 300 | 2.55 mm, 4.0 | 0.21 mm, 0.7 | 0.12 mm, 0.6 | 0.12 mm, 0.6 |
| 8 mm | 44 of 300 | 2.55 mm, 4.0 | 0.41 mm, 2.9 | 0.26 mm, 2.7 | 0.27 mm, 2.8 |
| 10 mm | 132 of 300 | 2.55 mm, 4.0 | 1.49 mm, 6.6 | 1.16 mm, 6.3 | 1.19 mm, 6.4 |
| 14 mm | 176 of 300 | 2.55 mm, 4.0 | 1.95 mm, 7.0 | 1.75 mm, 7.1 | 1.75 mm, 7.2 |

- **As long as the plane cuts the cavity, a smaller disc in other tissue is as good to guide by**: 6 mm out changes the mean by 0.005 mm at most.
- **What is lost is lost while nothing is seen.** The guidance finds no cavity where there is none, but for a few frames as it leaves, and
  keeps the last command: at worst the arm is then farther from the cavity than one that never moved.
- Looking further helps up to the frame where the cavity is lost, and no guide goes on from there. One that learned how the tissue moves could:
  **that was not tried** then, and is below.
- Over the uneven drift along the line (4 mm, 2.5 s) the same holds: learning, 0.22, 0.23, 0.50, 1.28 and 1.82 mm on the five rows.

*(added on 2026-12-26)* **Going on by what was learned is worth it over a regular drift, and not over an uneven one that is lost for long.** With
`--go-on-unseen` a guide that learns does not wait while it finds no cavity: it takes it to go on as it learned, and commands the arm there.
Persistence, 1 frame further, learning, 8 runs of 300 frames, seeds 201 to 208, which chose nothing; off centre on average, the arm waiting, then going on:

| Across the plane, in 5 s | Frames gone on | Regular, 4 s | Uneven, 4 s | Uneven, 2.5 s |
|---|---|---|---|---|
| none | 0 | 0.12, 0.12 mm | 0.15, 0.15 mm | 0.22, 0.22 mm |
| 8 mm | 47 to 49 | 0.28, **0.20** mm | 0.28, **0.23** mm | 0.55, **0.47** mm |
| 10 mm | 105 | 1.17, **0.73** mm | **0.91**, 0.96 mm | **1.27**, 1.32 mm |
| 14 mm | 89 | 1.76, **1.21** mm | **1.34**, 1.41 mm | 1.78, **1.65** mm |

- **A short loss is gone through on every drift**, a long one on the regular drift only. How an uneven drift goes on is not in what was seen of it.
- The differences of 0.05 to 0.13 mm over the uneven drifts with 10 and 14 mm go one way and the other: on seeds 101 to 108, on which it was made, one more of the
  four was for going on. None is a finding.
- **At worst it is no nearer**: 5.7 mm against 6.4 on the regular drift with 10 mm, 7.1 against 7.1 with 14 mm. The first time the cavity leaves, in the first second, nothing was learned yet, and
  the arm waits.
- **The first version ran away**: up to 55 mm off centre. Steps foreseen from steps foreseen grew without end, and the first command after the cavity
  came back rested on them. What is foreseen is now kept where the cavity was ever seen, and so are the commands until enough steps were seen again.
- It is off by default.

*(added on 2026-12-26)* **A learned model is worth its place when commands come late, and brings nothing clear when the cavity leaves the plane.** Versions 5, 7
and 9 are told the motion of the probe. Every guide here learns how the cavity moves (`--anticipate-by learning`) and goes on while it does not see it; 8 runs
of 240 frames, seeds 201 to 208 (`worldbolt-train --judge`). Off centre on average, with the standard deviation from run to run:

| Condition | Persistence | Shifted persistence | Version 5 | Version 7 | Version 9 |
|---|---|---|---|---|---|
| Commands 4 frames late, regular drift, 5 frames further | 0.302 ± 0.014 mm | 0.343 ± 0.014 mm | 0.299 ± 0.005 mm | 0.246 ± 0.009 mm | **0.231 ± 0.014 mm** |
| Commands 4 frames late, uneven drift of 2.5 s, 5 frames further | 0.758 ± 0.132 mm | 0.747 ± 0.113 mm | 0.656 ± 0.122 mm | 0.597 ± 0.109 mm | **0.587 ± 0.109 mm** |
| 10 mm out of the plane in 5 s, regular drift, 1 frame further | **0.824 ± 0.119 mm** | 0.876 ± 0.113 mm | 0.924 ± 0.046 mm | 0.887 ± 0.063 mm | 0.891 ± 0.069 mm |
| 10 mm out of the plane in 5 s, uneven drift of 2.5 s, 1 frame further | 1.241 ± 0.256 mm | 1.255 ± 0.256 mm | **1.115 ± 0.268 mm** | 1.194 ± 0.215 mm | 1.163 ± 0.214 mm |

- **With commands 4 frames late version 9 leaves 23 % less than persistence, on both drifts**, and version 7 nearly as much. On the regular drift
  that is five times the standard deviation from run to run; on the uneven one the runs differ by nearly as much, and the difference was not taken seed by seed.
- **Out of the plane no version is told apart from persistence**: the differences are about what runs differ by, and were not taken seed by seed. None was trained on a plane that moves away.
- Without learning how the cavity moves, looking at the frame being acquired, a delay leaves the three versions at 0.71 to 0.73 mm on the regular drift, and persistence at
  0.73 mm: which of these models it is hardly matters then.
- **Linear extrapolation runs away out of the plane**: 57 mm at worst on the regular drift, 41 mm on the uneven one. Why was not
  traced. The bound on what is foreseen is that of where the cavity was seen, truly or not: it does not hold a guide that sees it where it is not.

*(added on 2026-12-26)* **Seed by seed, on 32 other seeds.** `worldbolt-train --judge` now says of each guide that looks further how it differs from persistence
that looks as far, on the same seeds: the mean of the differences, give or take its standard error. Seeds 301 to 332, 240 frames, the conditions of the table above;
a negative figure is nearer than persistence:

| Condition | Persistence | Shifted persistence | Version 5 | Version 7 | Version 9 |
|---|---|---|---|---|---|
| Commands 4 frames late, regular drift | 0.287 mm | +0.043 ± 0.001 | +0.008 ± 0.003 | -0.047 ± 0.002 | **-0.061 ± 0.003** |
| Commands 4 frames late, uneven drift of 2.5 s | 0.702 mm | -0.015 ± 0.004 | -0.078 ± 0.006 | -0.137 ± 0.005 | **-0.159 ± 0.005** |
| 10 mm out of the plane, regular drift | **0.792 mm** | +0.043 ± 0.017 | +0.142 ± 0.027 | +0.075 ± 0.029 | +0.081 ± 0.025 |
| 10 mm out of the plane, uneven drift of 2.5 s | 1.213 mm | +0.002 ± 0.016 | -0.084 ± 0.037 | -0.074 ± 0.035 | **-0.090 ± 0.030** |

- **With late commands versions 7 and 9 are nearer than persistence on both drifts**, by 16 to 23 %, and by more than ten standard errors: what eight seeds left open on
  the uneven drift is settled.
- **Out of the plane, on the regular drift, the learned versions are farther than persistence**, by 9 to 18 %, by two and a half standard errors at least. Eight seeds did not tell it.
  *(corrected on the same day)* On 32 other seeds this did not show again for version 7: see below. Versions 5 and 9 were not judged again.
- Out of the plane on the uneven drift they are nearer by 6 to 7 %, by two to three standard errors: that is little, with this many comparisons made.
- Linear extrapolation out of the plane is at 10 to 11 mm on average.

*(added on 2026-12-26)* **Training on a cavity that leaves the plane was tried, and does not make a better guide out of it.** The training of version 7
(`models/README.md`) was run again with 16 recordings more, in which the cavity leaves the plane of the image: the candidate. A control was trained on as many
recordings more with the same drifts and seeds, in which it does not. One training each, of 24,000 steps, seed 1. Judged as above, against persistence that looks as
far, on seeds 401 to 432, which chose nothing:

| Condition | Persistence | Version 7 | Control | Candidate |
|---|---|---|---|---|
| Commands 4 frames late, regular drift | 0.298 mm | -0.057 ± 0.003 | -0.063 ± 0.003 | -0.068 ± 0.003 |
| Commands 4 frames late, uneven drift of 2.5 s | 0.755 mm | -0.141 ± 0.008 | -0.146 ± 0.007 | -0.152 ± 0.007 |
| 10 mm out of the plane, regular drift | 0.844 mm | +0.020 ± 0.020 | +0.013 ± 0.024 | +0.053 ± 0.023 |
| 10 mm out of the plane, uneven drift of 2.5 s | 1.191 mm | -0.110 ± 0.031 | -0.105 ± 0.033 | -0.078 ± 0.031 |

- **The candidate is no nearer than the control where it was meant to be**: out of the plane its mean is the farther of the two on both drifts. The two were not
  compared seed by seed, so that it is worse is not shown either.
- **Its images are better there all the same**: its mean squared error is 2 to 3 % below that of the control on the two recordings kept apart in which the cavity
  leaves the plane. As with the trial of roadmap T4, a lower image error did not make a better guide.
- **No version was made of it.** Its weights are not committed.
- **Version 7 is not told apart from persistence out of the plane on the regular drift**, on these seeds. The two sets of 32 seeds taken together leave
  it at +0.048 ± 0.018 mm, and the first of them is the one that raised the question: it is neither shown nor ruled out that it is a little farther.
- With late commands the gain of version 7 is found again on both drifts, by 19 %.

Two things in it were not expected. Guiding by the predicted frame of the simplest model costs
little against guiding with no delay: the arm takes about three frames to settle, and that, not
the frame of delay, is what limits it. And the model that is told the arm's motion guides *worse*
than the one that is not: it takes the scene to be still while the arm moves, and here the arm
moves with the tissue, so the image hardly moves. Over tissue that stays in place and a probe
that is swept, the same model predicts much better: a mean squared error of 0.0010 against 0.0027
for persistence.

## Medical Device Considerations
- **Scope.** A simulated arm moves nothing. Driving a physical robot is outside the workshop and
  outside ADR-009; it would be a different product with a different risk class. Every summary of
  a run with the arm says that nothing real is moved.
- **ISO 14971.** A result in simulation can be misread as evidence that a guidance is safe on a
  patient (hazard H-32). The simulation has no contact, no force on tissue, no patient who moves
  otherwise than as a sine, and an image model with one degree of freedom the arm can act on.
- **IEC 62304 (SOUP).** MuJoCo is a large SOUP item: a physics engine distributed as a binary. It
  is pinned by its version and by the digest of its archive, and it is linked, so a build that
  has the arm does not start without it.
- **IEC 81001-5-1.** The build fetches a binary from its publisher's release page and checks its
  SHA-256 digest before using it. The model of the arm is text compiled into the program, not a
  file read at run time.

## Decision
1. **The robot is simulated by MuJoCo**, driven through its C interface and confined to one
   translation unit. The pinned release is fetched by the build like the other pinned
   dependencies; a build without it has the same functions, which say why the arm is absent.
2. **The arm is two links and a wrist that turn about the vertical**, each joint with a position
   servo; its tip is commanded along the line the image plane cuts in the surface, by the closed
   solution of its geometry. *This differs from the proposal's holder of six degrees of freedom:*
   the image model has one, and an arm with more would be controlled on axes nothing can see.
   What the tip does off its line, and how far the probe turns, are measured and reported.
3. **The loop is a pair that shares the simulation.** The source asks where the probe is at each
   frame, which lets simulated time pass until that frame; a sink receives each step, finds the
   cavity in a frame, and commands the arm. The session and its order are unchanged: a model is
   still scored on a frame before it observes it.
4. **The tissue drifts under the arm**, back and forth as with breathing. The arm does not know
   the drift: following it from the images is the task.
5. **What guides the arm is a choice**: the frame just acquired, which no real system has in time;
   the frame the model predicted for that instant, which is what a system one frame late has; or
   nothing. The guidance is judged on the truth of the simulation, how far the cavity really was
   from the centre of each frame, not on its own estimate. This gives the workshop its first
   measure of a model by what it is used for.
6. **A model may be told what was done.** `WorldModel::act` receives, before each prediction, the
   action that led to the frame: how far the arm moved the probe, as its own joints tell it. A
   model that does not use actions ignores it. *This differs from the proposal, which changed
   `observe` and `predict`:* nothing that exists had to change. This amends ADR-005.
7. **The first model that uses an action is shifted persistence**: the last frame, displaced as
   the probe was. It is to action-conditioned models what persistence is to the others: the
   reference a learned one has to beat.
8. *Not built, against the proposal:* the page does not show the arm. The command line does.

## Alternatives Considered
- **Gazebo with ROS 2.** The standard for robotics integration; a much larger dependency and a
  process architecture of its own.
- **Bullet.** A physics library without the modelling format and tooling.
- **Kinematics only, no physics engine.** It would have been enough for this arm and this task;
  it has no dynamics, so no lag between a command and its effect, which is what the measures
  above turn on. MuJoCo also leaves room for contact with tissue.
- **Opening MuJoCo at run time**, as the Vulkan loader is. It would keep a build with the arm
  startable without MuJoCo; its interface is a large header of structures, not a handful of
  functions, and binding it by hand would be a liability.
- **An arm of six degrees of freedom**, as proposed. See point 2.

## Consequences
### Positive
- The workshop has a closed loop and a measure of a model by its use.
- It can show what an action-conditioned model is, with a reference predictor of that kind.

### Negative
- A binary dependency of 29 MB fetched by the build, for Linux on x86-64 only: elsewhere the
  workshop has no arm.
- A source that depends on what a sink did at the step before: the pull order of a session is no
  longer the whole story of a run with the arm.
- A build with the arm does not start without MuJoCo's library beside it.

### Risks
- **The gap to a real examination is large**: one degree of freedom, no contact, a cavity, a sine.
  Results must not be presented as transferable (hazard H-32).
- **MuJoCo ends the program on an error of its own.** The workshop checks what it can before and
  after each advance, and cannot catch what MuJoCo decides is fatal.
- A newer MuJoCo changes the arm's motion in its last digits, and every figure above with it. The
  version is pinned and named in every summary.

## Verification
`ROB-ACT-001`, `ROB-ACT-002`, `ROB-CAVITY-001`, `ROB-ARM-001`, `ROB-LOOP-001`, `MOD-SHIFT-001`,
`SES-ACT-001`. The proposal's condition is met: a commanded pose changes the next frame, and the
session's rule (a model is scored before it observes) still holds.
