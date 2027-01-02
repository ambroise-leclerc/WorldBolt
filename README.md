# WorldBolt

**A workshop for experimenting with world models, starting with medical imaging.**

WorldBolt takes a stream of images from a source, asks a predictive model what it expects next,
and shows and measures how far the prediction was from what came. Sources, models and outputs are
interchangeable, so that a model can be used, compared and demonstrated on the same frames as any
other. It is written in C++23 with named modules.

[Français](docs/README.fr.md)

> **WorldBolt is a research workshop. It is not a medical device**, it has no medical purpose, and
> nothing it shows may be used for the diagnosis or treatment of anyone. Its regulatory
> documentation is an exercise kept alongside the code; it claims no compliance and no
> certification ([ADR-009](docs/adr/ADR-009-regulatory-status.md)).

![The workshop's page: the observed frame, the frame the model had predicted, their difference, and the error over time](docs/images/workshop.png)

<sub>The synthetic ultrasound phantom with the persistence predictor, 128 x 128 at 30 frames per
second, as shown by `worldbolt --ui`.</sub>

## What it does today

| | Available | Planned |
|---|---|---|
| **Sources** | A synthetic ultrasound phantom with known dynamics; ultrasound simulated from a physical model, seen from a probe that can move, in scenes drawn from a number ([ADR-016](docs/adr/ADR-016-simulated-ultrasound.md)); the replay of a recording; a NIfTI-1 volume read slice by slice ([ADR-014](docs/adr/ADR-014-real-images-through-nifti.md)); a MetaImage sequence, compressed or not, read frame by frame ([ADR-019](docs/adr/ADR-019-metaimage-sequences.md)); uncompressed monochrome DICOM images, a multi-frame image or a folder of one series ([ADR-015](docs/adr/ADR-015-dicom-images.md)); PNG images of greys, one or a folder ([ADR-023](docs/adr/ADR-023-png-images.md)); a camera, on Linux, in greys ([ADR-024](docs/adr/ADR-024-a-camera-as-a-source.md)) | Compressed and colour DICOM; a richer physical model; anatomy |
| **Models** | Two reference predictors that learn nothing, persistence and linear extrapolation, and a filter fitted on the session itself, on all its frames or on the last ones, which is [what a weighted sum of a few pixels gives](models/README.md#against-a-filter-fitted-as-the-stream-goes). One learned predictor, the [patch predictor](models/README.md), assembled from bricks of WorldBolt's own compute engine ([ADR-006](docs/adr/ADR-006-compute-engine.md)), in nine versions, the last five told how the probe moves, the fifth chosen for how it guides the simulated arm, the sixth trained on many scenes of the simulated source the seventh to predict three frames ahead in its latent space the eighth on acquired images as well and the ninth starting from a filter, [under the terms of their licence](models/restricted/README.md); a trainer of the workshop's own, with no framework ([ADR-018](docs/adr/ADR-018-training-in-the-workshops-own-code.md)), which also judges a model in the loop of the arm. An image encoder made of the blocks of a transformer, which is no world model: assembled from the fetched weights of DINOv2 small, it gives what the code of its publisher gives of one image; so it does with a port of USFM, an encoder of ultrasound images under a licence that forbids commercial use. A video encoder made of the same blocks, with a predictor that works in its latent space, and the same check on V-JEPA 2 ViT-L and one video: scored in that space, its predictions do not beat the mean of what it saw ([the examples](models/published/README.md)) | Other learned models; faster backends; a guide that anticipates |
| **Outputs** | Measures (mean squared error, PSNR); recordings; a browser page; a simulated arm that holds the probe of the simulated source and is guided by the frames, with MuJoCo ([ADR-007](docs/adr/ADR-007-robotic-simulation-output.md)) | The arm in the page; more than one degree of freedom; contact with tissue |
| **Compute engine** | The inventory of the machine, with the cards the kernel and Vulkan drivers show, and the links measured on it: memory, storage, and host to card and back (`worldbolt --probe`); a tensor that knows its memory domain; the operations one model needs, on a scalar reference backend, and on an AVX2 backend and a Vulkan backend for graphics cards, each compared with it; a half-precision backend that keeps every tensor in 16-bit floats, to measure what that costs a model, and 16-bit floats on a card that computes in them, in less of its memory; the first operations of a transformer, normalisation of rows and attention with several heads, on the three backends, with the image encoder they enter for; an execution plan for each learned model, refused when it does not fit a memory or relies on a link that was not measured, and chosen by measuring a step; weights read through a lane, the mapping of the file or parallel direct reads | Plans across several executors, weights read straight into a card's memory ([ADR-012](docs/adr/ADR-012-placement-by-measurement.md)) |

![The first frame of eight scenes of the simulated source: one cavity each, at another place, of another size, seen by another probe](docs/images/scenes.png)

<sub>The first frame of scenes 0 to 7 of the simulated source, 256 x 256 (`--scene N`). Scene 0, top
left, is the scene of ADR-016. Every scene is one cavity, unless more are asked for
(`--cavities N`, up to 4): the tissue carries the others, and the second can
pulsate too (`--second-pulsates`).</sub>

![Scene 108 of the simulated source with a second cavity, as the source gives it and as version 6 of the patch predictor, which never saw two, predicts it](docs/images/second-cavity.png)

<sub>Scene 108 with a second cavity, in the window: the frame the source gave, the one version 6
predicted for it, and their difference, four times brighter. Simulated data.</sub>

The two reference predictors are there on purpose. A learned model's figures mean something only
next to those of a predictor that learns nothing, on the same frames; and the workshop scores a
model on each frame before the model sees it ([ADR-005](docs/adr/ADR-005-sources-models-sinks-session.md)).

On 200 frames of the synthetic phantom with a seed the learned model was not trained on:

| Predictor | Mean squared error | PSNR |
|---|---|---|
| Linear extrapolation | 0.0041 | 23.9 dB |
| Persistence | 0.0028 | 25.5 dB |
| Patch predictor (learned) | 0.0018 | 27.4 dB |

Extrapolating doubles the frame-to-frame noise, so it loses to doing nothing. The learned model's
first version also lost to persistence; the comparison is what showed it
([ADR-013](docs/adr/ADR-013-weights-as-configuration-items.md)). These figures are about one
procedural test pattern and say nothing about medical images.

## Where it is going

The main objective is a **native window application, rendered with Vulkan**, in which the bricks of
the use, the training and the applications of world models are assembled, and which shows what
happens: the processor, the disk and the graphics card with what moves between them, inference
and its latent space, the simulated outputs. Translucent panels are moved over the scene; a panel
that stands for a device, a probe or an arm, can be detached into a window of its own
([ADR-017](docs/adr/ADR-017-native-application.md)). **It is begun.** `worldbolt --view` shows a
session in a native window: the observed frame, the prediction and their difference, drawn on the
card from where they are, under a translucent panel, with a second window for the source when
asked. From its panels the session is paused, stepped, started again and given another model, and
its error is drawn over time. A small view of the machine floats over the session when its panel is
unfolded: a picture for the source, the processor, host memory, the card and the window, the links
between them as wide as what was measured on them, where the model is computed, what moves, and
what takes the time of a step. Another shows what each link gives by the size of a transfer, with the
size the session moves its bytes by marked on it. With a learned model, another panel shows its latents: the path of the mean latent of a frame
along the two directions it varies most along, and the patches of the last frame along the first;
a patch is picked with the pointer, in an image or among them, and followed. With `--train`, a training is started,
stopped and followed from the window, in a panel of its own: it is the training `worldbolt-train` runs, and the
weights it writes can be put in the session at once. A line of the
panel of the session, pressed, says where its value comes from: what counted or measured it, and when.
With `--record-as`, a control starts a recording from the next frame and ends it, as often as wanted.
The source, the simulated arm and, when the session is recorded or can be, the recorder are devices of the experiment:
each can be taken out into a window of its own and brought back, the session running. The view of
the arm puts the truth of the simulation beside what the guidance estimated: where the cavity is
and where it was seen, now and over the last four seconds.

![The window of the workshop with its two devices taken out: where the source was, its link; the simulated arm and the source each in a window of their own](docs/images/window-devices.png)

<sub>A session on the simulated source with the simulated arm, the patch predictor computed on the
card: `worldbolt --view --source simulated --robot --model learned --weights ... --frames 0`, the
source and the arm taken out from the first window.</sub>

![The window with the panel of the latents of a learned model: the path of the mean latent of a frame, and the patches of the last frame](docs/images/latent-view.png)

<sub>The latents of version 4 of the patch predictor on the simulated source, computed on the card:
`worldbolt --view --source simulated --model learned --weights models/patch-predictor-v4.safetensors --frames 0`,
the panel of the latents unfolded, and a patch of the cavity picked with the pointer: green, its
frame and the path of its own latent. Simulated data.</sub>

![The panel of the bricks of a learned model: two frames through one encoder, the predictor, the decoder and the frame predicted, with a map of the patches on each link, and under them a bar for where the time of a prediction goes](docs/images/where-a-prediction-goes.png)

<sub>Version 6 of the patch predictor as its bricks, for frames of 128 x 128: 256 patches of 64
numbers. Each map has one number for each patch, for the prediction just scored: how large its
latent is, or how the decoder changes it, green where it lightens and violet where it darkens. The
model computes that prediction a second time for this, only while the panel is open. The times of
the bricks are those of the card, on its own clock: 0.17 ms for the three. The bar is the whole
prediction, 1.43 ms, on the clock of the machine: the card was waited for 0.34 ms, and most of the
rest is the processor reserving memory, writing the operations down and giving the memory back.
Measured in this session, on the development machine. Simulated data.</sub>

![The guided path of a session with the simulated arm, at its fifth station, with the lines it speaks of and where one of them comes from](docs/images/guided-path.png)

<sub>The guided path of a session, at its last station: why a model that predicts well can guide
badly, with the error and the offset this session measured. Version 5 of the patch predictor
guiding the simulated arm: nothing real is moved. The words are written by the program; the
figures in them are lines of the session. Simulated data.</sub>

![A session as a graph placed on the hardware: the encoder on the processor, the predictor on the card, the decoder on the processor in 16-bit floats, and in red what goes from one to the other](docs/images/session-as-a-graph.png)

<sub>Version 7 of the patch predictor, each of its bricks where it was put by pressing a place. The
time of a brick is that of its operations: what is moved, in red when it goes from a backend to
another, is not in it. A step takes 8.2 ms here, and 1.3 to 1.5 ms with the three bricks on the card:
the graph shows what a placing costs, and this one is not worth it. Measured on the development machine. Simulated data.</sub>

![The panel of a session with two of its lines pressed: under each, where its value comes from](docs/images/explained-figures.png)

<sub>Each line of the panel says where its value comes from when it is pressed: here the error of
the last step and the mean error of version 6 of the patch predictor on scene 3 of the simulated
source. The words are written by the program beside the figure they explain. Simulated data.</sub>

![The window with the panel of a training: the loss of its batches, its candidates beside the two persistences with the best guide ringed, a sample of what goes in, and how far it is](docs/images/training-view.png)

<sub>A training started from the window and judged in the loop of the simulated arm, at its end:
amber, the mean loss of its batches; green, its candidates on a recording kept apart, under the
error of the last frame, white, and near that of the last frame displaced as the probe moved,
blue; ringed, the candidate that guided the arm best; to the right, a sample of what goes in, each
patch by its mean. `worldbolt --view --train scene1.wbrec ... --train-validation held.wbrec
--train-output new.safetensors --train-loop`. Simulated data: nothing real is moved.</sub>

![The view of the simulated arm: the line of its tip with the cavity and where the guidance saw it, their past under it, and the arm seen from above](docs/images/arm-view.png)

<sub>The view of the arm in the same session. Blue, where the cavity is; green, where the guidance
saw it in the frame the model predicted; white, the tip. Simulated: nothing real is moved.</sub>

![The simulated arm in three dimensions: under its probe, enlarged, the plane of the image, the cavity in it and where the guidance saw it; beside it, the whole arm](docs/images/arm-in-three-dimensions.png)

<sub>The same arm in three dimensions, from behind on the left. Brown: the surface of the tissue, a
stroke every 10 mm. Under the probe, the plane of the image, with the cavity in blue and, in green,
where along the line the guidance saw it. Simulated: nothing real is moved.</sub>
`worldbolt-native-trial` is the
trial that measured, on the development machine, that this route holds. The
[roadmap](docs/roadmap.md) gives the epics that lead to it, and [datasets](docs/datasets.md) lists
data that could improve the training.

## Build

You need Linux, **GCC 16**, **CMake 4.0 to 4.3**, Ninja and Git. With the Vulkan headers installed, the
probe also asks the graphics drivers; with `glslc` as well, a learned model can be computed on a
graphics card. Without them the workshop says so and computes on the processor. On Linux for
x86-64 the first configuration also fetches the pinned release of MuJoCo, 29 MB, for the simulated
robot; `-DWORLDBOLT_MUJOCO=OFF` builds without it. The first configuration downloads
the pinned dependencies (SpecLab for the tests, WebFront for the page).

```bash
git clone https://github.com/ambroise-leclerc/WorldBolt.git
cd WorldBolt
cmake --preset gcc
cmake --build --preset gcc
ctest --preset gcc
```

[cppmcache](https://github.com/ambroise-leclerc/cppmcache), the compiler cache for C++ modules, is
used when it is on your `PATH` ([ADR-003](docs/adr/ADR-003-cppmcache-compiler-cache.md)). The
`gcc-headless` preset builds without the page and without WebFront.

## Run

```bash
# A session on the synthetic source, summarised in the terminal
build-gcc/app/worldbolt --frames 120

# The same with the other reference predictor
build-gcc/app/worldbolt --frames 120 --model linear

# Every event the engine published during the run, in a text file: what moved, each kernel, each part of a step
build-gcc/app/worldbolt --frames 120 --model learned --weights models/patch-predictor-v3.safetensors --events-file run.events
# The same from a window: every session started from it, and what the window drew
build-gcc/app/worldbolt --view --model learned --weights models/patch-predictor-v6.safetensors --events-file window.events
# And tell a run again from that file, its longest step, or one step event by event: nothing is computed
build-gcc/app/worldbolt --events-read run.events
build-gcc/app/worldbolt --events-read run.events --events-step 82

# The same run in the window, beside a session: its steps, and one of them over its own time, played slowly
build-gcc/app/worldbolt --view --source simulated --events-read run.events

# Another scene of the simulated source, drawn from its number: the summary gives its figures
build-gcc/app/worldbolt --source simulated --scene 7 --frames 120

# The learned predictor: the summary names its weights, the backend and the time to predict a step
build-gcc/app/worldbolt --frames 120 --model learned --weights models/patch-predictor-v3.safetensors
build-gcc/app/worldbolt --frames 120 --model learned --weights models/patch-predictor-v3.safetensors --backend reference

# A learned predictor told how the probe moves, under a swept probe, beside the reference of its kind
build-gcc/app/worldbolt --source simulated --probe-sweep 8:3 --frames 200 --model learned --weights models/patch-predictor-v4.safetensors
build-gcc/app/worldbolt --source simulated --probe-sweep 8:3 --frames 200 --model shift

# Train a patch predictor on recordings, with the workshop's own trainer (models/README.md has the
# recordings and the command of version 4)
build-gcc/app/worldbolt-train --help

# Ask the latents of weights what they hold: can the phase of the cavity's cycle be told from them?
build-gcc/app/worldbolt-train --latents models/patch-predictor-v4.safetensors

# And while the probe goes 5 mm to each side and back in 4 seconds
build-gcc/app/worldbolt-train --latents models/patch-predictor-v6.safetensors --probe-sweep 5:4

# Judge weights by what they are used for: each guides the simulated arm on 16 seeds, beside the
# reference predictors. Nothing real is moved
build-gcc/app/worldbolt-train --judge models/patch-predictor-v4.safetensors models/patch-predictor-v5.safetensors --loop-runs 16
# The same, each also anticipating along a line through where the cavity was
build-gcc/app/worldbolt-train --judge models/patch-predictor-v5.safetensors --anticipate 1 --anticipate-by tracking

# Measure weights several frames ahead, carried in the latent space and through their own images
build-gcc/app/worldbolt --source simulated --scene 402 --seed 402 --frames 200 --record unseen-still.wbrec
build-gcc/app/worldbolt-train --ahead models/patch-predictor-v6.safetensors models/patch-predictor-v7.safetensors --on unseen-still.wbrec

# Save a session as an experiment, with what it measured; then run it again from its file
build-gcc/app/worldbolt --source simulated --scene 3 --model learned --weights models/patch-predictor-v6.safetensors --backend avx2 --frames 40 --save-experiment session.wbexp
build-gcc/app/worldbolt --experiment session.wbexp

# The same from the window: a button saves the session as it stands, to window.wbexp, then window-2.wbexp
build-gcc/app/worldbolt --view --source simulated --scene 3 --model learned --weights models/patch-predictor-v6.safetensors --save-experiment window.wbexp

# What a session is made of, as a Mermaid flowchart; no frame is run
build-gcc/app/worldbolt --experiment session.wbexp --graph

# The window can also open the experiments of a folder, and read its recordings, volumes, images and
# folders of one DICOM or PNG series
build-gcc/app/worldbolt --view --source simulated --experiments . --recordings .

# Record a part of a session from the window: to loop.wbrec, then loop-2.wbrec
build-gcc/app/worldbolt --view --source simulated --probe-sweep 5:4 --frames 0 --record-as loop.wbrec

# Score weights on recordings none of them learned from, beside the two persistences
build-gcc/app/worldbolt --source simulated --scene 401 --seed 401 --frames 200 --probe-sweep 5:4 --record unseen.wbrec
build-gcc/app/worldbolt-train --score models/patch-predictor-v4.safetensors models/patch-predictor-v6.safetensors --on unseen.wbrec

# Train, and write the weights of the step that does best on a scene the training does not see
build-gcc/app/worldbolt --source simulated --scene 1 --seed 1 --frames 200 --record learn.wbrec
build-gcc/app/worldbolt --source simulated --scene 2 --seed 2 --frames 200 --record apart.wbrec
build-gcc/app/worldbolt-train learn.wbrec --validation apart.wbrec --choose-on unseen-still.wbrec --output new.safetensors --steps 1000 --report 100

# The same on a graphics card: the summary also names the card and its driver
build-gcc/app/worldbolt --frames 120 --model learned --weights models/patch-predictor-v1.safetensors --backend vulkan

# Without --backend, a step is measured on every backend the machine can run and the fastest is taken.
# --plan prints the whole plan: what each memory keeps and what moves at each step
build-gcc/app/worldbolt --frames 120 --model learned --weights models/patch-predictor-v1.safetensors --plan

# --events adds what the engine published of the run: bytes moved, kernels and batches, the time
# of each part of a step, the memory held
build-gcc/app/worldbolt --frames 120 --model learned --weights models/patch-predictor-v1.safetensors --events

# What a weights file holds; and weights published by others: search the Hugging Face Hub, fetch a
# file pinned and checked, list where the models of the bibliography are (tools/weights/README.md)
build-gcc/app/worldbolt --weights-info models/patch-predictor-v3.safetensors
python3 tools/weights/worldbolt_weights.py search "vjepa2" --safetensors
python3 tools/weights/worldbolt_weights.py catalogue

# The weights by direct reads past the page cache, and what each way of reading a file measures
build-gcc/app/worldbolt --frames 120 --model learned --weights models/patch-predictor-v1.safetensors --lane direct
build-gcc/app/worldbolt --probe-read models/patch-predictor-v1.safetensors

# Ultrasound from a physical model, the probe sweeping 5 mm to each side in 4 seconds
build-gcc/app/worldbolt --frames 120 --source simulated --probe-sweep 5:4

# A simulated arm holds the probe over tissue that drifts, guided by the frame the model predicts.
# Nothing real is moved. --guide observed or --guide none to compare; --model shift for a model
# that is told how far the arm moved the probe
build-gcc/app/worldbolt --frames 240 --source simulated --robot

# The same over tissue that rests on one side as breathing does, no two cycles alike
build-gcc/app/worldbolt --frames 240 --source simulated --robot --drift 4:4:uneven

# Record a session, then replay the recording
build-gcc/app/worldbolt --frames 120 --record session.wbrec
build-gcc/app/worldbolt --source replay --input session.wbrec --frames 0

# A NIfTI volume, slice by slice (real data unless you say otherwise; orientation is not applied)
build-gcc/app/worldbolt --source nifti --input volume.nii --modality ct --window -160:240 --frames 0

# DICOM images: a multi-frame image, or the folder of one series. The workshop does nothing about
# the identity of the patient the files carry: whether you may process them is yours to establish
build-gcc/app/worldbolt --source dicom --input series/ --window -160:240 --frames 0

# PNG images: one, or a folder of them in the order of their names. Greys only: an image with a colour
# is refused (ADR-023)
build-gcc/app/worldbolt --source png --input frames/ --modality ultrasound --frames 0

# A camera joined to the machine, on Linux. It sees whoever is before it: that they agree is yours to
# establish. Nothing is kept without --record. The panel says how old its images are (ADR-024)
build-gcc/app/worldbolt --source camera --input /dev/video0 --view

# A real desktop arm at a serial port: where it says it is, and the moves it would be given to go
# elsewhere, which are not sent. Nothing here can move it; be beside it all the same (ADR-025)
build-gcc/app/worldbolt --read-arm /dev/ttyACM0 --arm-would-go 0,310,0

# The same beside a session, in the window: a view of its own, read again when you ask (ADR-025)
build-gcc/app/worldbolt --view --read-arm /dev/ttyACM0 --arm-would-go 0,310,0

# THIS CAN MOVE A REAL ARM. Only beside it, its power switch in reach: the switch is the emergency stop. The
# program that moves it is built with -DWORLDBOLT_ARM_MOVES=ON. The window opens on a screen for the arm alone:
# read, check, arm for one run, then one move of 4 mm at a time. One real arm made 44 such moves so far, and was stopped during two others, which were thirty times slower than now (ADR-025, ADR-026)
build-gcc/app/worldbolt --view --frames 0 --read-arm /dev/ttyACM0 \
    --arm-program build-gcc/mover/worldbolt-arm --arm-record arm-run.txt \
    --arm-camera /dev/video0 --card-side 20 # a camera that measures each move, with two printed cards (ADR-027); or without it
# With the camera, a control that you HOLD DOWN guides the arm to 50 mm above the card with a ring, and letting go stops it. No
# real arm was guided yet (ADR-028)

# The same without a terminal: adds "WorldBolt, real arm" to your applications, where you choose the arm and the camera
# by their names; nothing is opened before you press Connect (--choose-arm, ADR-025)
cmake --build --preset gcc --target worldbolt_menu

# How far a printed card went, seen by a camera, beside a card that stays: print docs/bench/measuring-cards.svg, and
# give what you measured on the paper between two neighbouring discs (ADR-027)
build-gcc/app/worldbolt --measure-card /dev/video0 --card-side 20

# The page, in your browser (press Enter in the terminal to stop); with weights, it offers the
# learned predictor too
build-gcc/app/worldbolt --ui --weights models/patch-predictor-v1.safetensors
```

```bash
# What the machine is made of, and the links measured on it
build-gcc/app/worldbolt --probe

# The same, with the storage of a file read directly (the file is only read)
build-gcc/app/worldbolt --probe-read path/to/weights.safetensors
```

```bash
# A session in a native window (Linux, with GTK 4 and WebKitGTK 6 installed, a display and a card
# with a Vulkan driver): the observed frame, the prediction and their difference, until you close it
build-gcc/app/worldbolt --view --source simulated --model learned --weights models/patch-predictor-v3.safetensors --frames 0

# With the simulated arm, which has a panel of its own and can be taken out into a window, as the
# source can, from the controls of the first window
build-gcc/app/worldbolt --view --source simulated --robot --frames 0

# The source in a window of its own from the start, the panel beside the scene, for twelve seconds,
# and what the engine published and what showing cost
build-gcc/app/worldbolt --view --source simulated --frames 0 --detach-source --beside --close-after 12 --events

# The trial that measured the window: two windows for twelve seconds, then its measures
build-gcc/app/worldbolt-native-trial
```

`worldbolt --help` lists the options. The page is served on the loopback address of your machine
and has no authentication: any program running on the machine can connect to it while it runs.

## How it is organised

```
src/        the library: C++23 modules (core, recording, sources, card, models, sinks, session)
            and the first parts of the compute engine (inventory, links, host, tensor)
app/        the application: command line, workbench, and the page served with WebFront
models/     the weights of learned models, with their provenance
tools/      the script that trained the first three, and the tool for weights published by others
mover/      worldbolt-arm, which moves a real arm: a program apart, not built by default (ADR-026)
tests/      the specifications, written with SpecLab; one CTest test per scenario
docs/adr/   architecture decision records
docs/bibliography.md   the reading the project starts from
software_development_file/   the regulatory documentation, kept with the code
```

- **Decisions** are recorded in [`docs/adr/`](docs/adr/README.md), each with its bearing on the
  regulatory file.
- **The regulatory file** in [`software_development_file/`](software_development_file/README.md)
  follows the layout of [MduX](https://github.com/Compliatory/MduX): development plan,
  requirements traced to scenarios, architecture, SOUP, risk management, usability, security, and
  what learned models will add. A test fails when the requirements and the scenarios stop naming
  each other.
- **The bibliography** in [`docs/bibliography.md`](docs/bibliography.md) indexes 48 documents on
  world models, the JEPA family, foundation models for medical imaging, simulation and
  reliability.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Contributions are attributed to the natural persons who
write and answer for them.

## Licence

[EUPL-1.2](LICENSE) ([ADR-001](docs/adr/ADR-001-licence-eupl-1-2.md)), except the weights under
[`models/restricted`](models/restricted/README.md), each under the terms it states: versions 8 and 9 of
the patch predictor ([ADR-022](docs/adr/ADR-022-weights-under-restricted-terms.md)).
Copyright (c) 2026 Ambroise Leclerc and the WorldBolt contributors.
