# Software detailed design

> IEC 62304 §5.4. Scope: see [`../../README.md`](../../README.md). Version described: 0.1.0.
>
> The detailed design of a unit is its module interface file: each `.cppm` states the role of the
> unit at its top and documents every exported declaration. This document gives what a reader
> needs before opening those files, and the design choices that are not visible in one file.

## 1. Units

| Unit | File | Verified by |
|---|---|---|
| `worldbolt.core` | `src/core/Core.cppm` | `core_spec` |
| `worldbolt.events` | `src/core/Events.cppm` | `core_spec`, `session_spec`, `compute_spec`, `app_spec`, `cli.events` |
| `worldbolt.compute.inventory` | `src/compute/Inventory.cppm` | `compute_spec` |
| `worldbolt.compute.links` | `src/compute/Links.cppm` | `compute_spec` |
| `worldbolt.compute.host` | `src/compute/Host.cppm` | `compute_spec` |
| `worldbolt.compute.tensor` | `src/compute/Tensor.cppm` | `compute_spec` |
| `worldbolt.compute.vulkan` | `src/compute/Vulkan.cppm`, `VulkanLoader.cpp` or `VulkanAbsent.cpp` | `compute_spec` |
| `worldbolt.compute.machine` | `src/compute/Machine.cppm` | `app_spec`, `cli.probe` |
| `worldbolt.compute.sha256` | `src/compute/Sha256.cppm` | `compute_spec` |
| `worldbolt.compute.lanes` | `src/compute/Lanes.cppm` | `compute_spec`, `app_spec`, `cli.learned_direct`, `cli.probe_read` |
| `worldbolt.compute.safetensors` | `src/compute/Safetensors.cppm` | `compute_spec` |
| `worldbolt.compute.backend` | `src/compute/Backend.cppm` | `compute_spec` |
| `worldbolt.compute.watched` | `src/compute/Watched.cppm` | `compute_spec` |
| `worldbolt.compute.bricks` | `src/compute/Bricks.cppm` | `compute_spec` |
| `worldbolt.compute.plan` | `src/compute/Plan.cppm` | `compute_spec`, `app_spec`, `cli.plan` |
| `worldbolt.compute.splitplan` | `src/compute/SplitPlan.cppm` | `compute_spec` (CMP-PLAN-007), `app_spec` (APP-ENCODER-005, APP-ENGINE-010, APP-EXPER-005) |
| `worldbolt.compute.avx2` | `src/compute/Avx2.cppm`, `Avx2Kernels.cpp`, `Avx2Kernels.hpp` | `compute_spec`, `models_spec` |
| `worldbolt.compute.half` | `src/compute/Half.cppm` | `compute_spec` (CMP-HALF-001, CMP-HALF-002), `models_spec` (MOD-LEARNED-017) |
| `worldbolt.compute.vulkan.backend` | `src/compute/VulkanBackend.cppm`, `VulkanBackendDriver.cpp` or `VulkanBackendAbsent.cpp`, `VulkanSession.hpp`, `shaders/*.comp` | `compute_spec`, `models_spec`, `cli.learned_vulkan` |
| `worldbolt.compute.measures` | `src/compute/Measures.cppm` | `compute_spec` (CMP-MEAS-001 to CMP-MEAS-003), `app_spec` (APP-MACHINE-002) |
| `worldbolt.events.file` | `src/core/EventsFile.cppm` | `core_spec` (CORE-EVT-003 to CORE-EVT-005), `app_spec` (APP-EVENTS-001) |
| `worldbolt.terms` | `src/core/Terms.cppm` | `models_spec` (MOD-TERMS-001 to MOD-TERMS-003), `recording_spec` (REC-TERMS-001), `app_spec` (APP-TERMS-001, APP-TRAIN-003) |
| `worldbolt.recording` | `src/recording/Recording.cppm` | `recording_spec` |
| `worldbolt.sources` | `src/sources/Sources.cppm` | `sources_spec` |
| `worldbolt.sources.nifti` | `src/sources/Nifti.cppm` | `sources_spec` |
| `worldbolt.sources.dicom` | `src/sources/Dicom.cppm` | `sources_spec` |
| `worldbolt.sources.simulated` | `src/sources/Simulated.cppm` | `sources_spec`, `cli.simulated` |
| `worldbolt.models` | `src/models/Models.cppm` | `models_spec` |
| `worldbolt.models.filter` | `src/models/Filter.cppm` | `models_spec` (MOD-FILTER-001, MOD-FILTER-002, MOD-FILTER-003) |
| `worldbolt.models.learned` | `src/models/Learned.cppm` | `models_spec`, `cli.learned` |
| `worldbolt.models.vision` | `src/models/Vision.cppm` | `models_spec` (MOD-VISION-001 to MOD-VISION-008) |
| `worldbolt.models.video` | `src/models/Video.cppm` | `models_spec` (MOD-VIDEO-001 to MOD-VIDEO-008) |
| `worldbolt.models.transformer` | `src/models/Transformer.cppm` | `models_spec`, by the two encoders made of it (MOD-VISION-001, MOD-VIDEO-001) |
| `worldbolt.sources.metaimage` | `src/sources/MetaImage.cppm` | `sources_spec` (SRC-MHA-001 to SRC-MHA-007) |
| `worldbolt.sources.png` | `src/sources/Png.cppm` | `sources_spec` (SRC-PNG-001 to SRC-PNG-003) |
| `worldbolt.sources.camera` | `src/sources/Camera.cppm`, `src/sources/CameraLinux.cpp`, `src/sources/CameraAbsent.cpp` | `sources_spec` (SRC-CAM-001 to SRC-CAM-004); the reading of a real camera by hand (ADR-024) |
| `worldbolt.card` | `src/card/Card.cppm`; the sheet to print, `docs/bench/measuring-cards.svg` | `card_spec`, on computed images (`tests/card/PaintedCards.hpp`) |
| `worldbolt.sources.inflate` | `src/sources/Inflate.cppm` | `sources_spec` (SRC-INFLATE-001, SRC-INFLATE-002) |
| `worldbolt.training` | `src/training/Training.cppm` | `training_spec` |
| `worldbolt.app.train`, `worldbolt-train` | `app/Train.cppm`, `app/TrainMain.cpp` | `app_spec` (APP-TRAIN-001, APP-TRAIN-002, APP-TRAIN-003, APP-TRAIN-004, APP-LOOP-001, APP-LOOP-002) |
| `worldbolt.app.errorplaces` | `app/ErrorPlaces.cppm` | `app_spec` (APP-PLACE-001 to APP-PLACE-003) |
| `worldbolt.app.dataset`, `worldbolt-data` | `app/Dataset.cppm`, `app/DataMain.cpp` | `app_spec` (APP-DATA-001 to APP-DATA-005) |
| `worldbolt.app.latentview` | `app/LatentView.cppm` | `app_spec` (APP-LATENTVIEW-001 to APP-LATENTVIEW-003) |
| `worldbolt.app.videoview` | `app/VideoView.cppm` | `app_spec` (APP-VIDEOVIEW-001, APP-VIDEOVIEW-002) |
| `worldbolt.app.trainingwatch` | `app/TrainingWatch.cppm` | `app_spec` (APP-TRAINWATCH-001, APP-TRAINWATCH-002) |
| `worldbolt.app.explained` | `app/Explained.cppm` | `app_spec` (APP-EXPLAIN-001) |
| `worldbolt.app.modelview` | `app/ModelView.cppm` | `app_spec` (APP-MODELVIEW-001 to APP-MODELVIEW-004) |
| `worldbolt.app.guided` | `app/GuidedPath.cppm` | `app_spec` (APP-PATH-001 to APP-PATH-003) |
| `worldbolt.app.experimentview` | `app/ExperimentView.cppm` | `app_spec` (APP-EXPVIEW-001, APP-EXPVIEW-002, APP-EXPVIEW-003, APP-EXPVIEW-004, APP-WINDOW-006, APP-WINDOW-007, APP-WINDOW-012) |
| `worldbolt.app.graphview` | `app/GraphView.cppm` | `app_spec` (APP-GRAPH-001 to 006, APP-WINDOW-018 to 024) |
| `worldbolt.app.graphtext` | `app/GraphText.cppm` | `app_spec` (APP-GRAPH-007) |
| `worldbolt.app.compared` | `app/Compared.cppm` | `app_spec` (APP-COMPARE-001, APP-COMPARE-002) |
| `worldbolt.app.videoahead` | `app/VideoAhead.cppm` | `app_spec` (APP-VIDEO-001) |
| `worldbolt.app.videophase` | `app/VideoPhase.cppm` | `app_spec` (APP-VIDEO-002) |
| `worldbolt.app.encoderphase` | `app/EncoderPhase.cppm` | `app_spec` (APP-ENCODER-011) |
| `worldbolt.app.encoder` | `app/Encoder.cppm` | `app_spec` (APP-ENCODER-001 to APP-ENCODER-009) |
| `worldbolt.app.eventsread` | `app/EventsRead.cppm` | `app_spec` (APP-EVREAD-001, APP-EVREAD-002) |
| `worldbolt.app.eventsview` | `app/EventsView.cppm` | `app_spec` (APP-EVVIEW-001, APP-WINDOW-013) |
| `worldbolt.app.linksview` | `app/LinksView.cppm` | `app_spec` (APP-LINKS-001, APP-WINDOW-014) |
| `worldbolt.app.experiment` | `app/Experiment.cppm` | `app_spec` (APP-EXPER-001 to APP-EXPER-005) |
| `worldbolt.app.loop` | `app/Loop.cppm` | `app_spec` (APP-LOOP-001 to APP-LOOP-003) |
| `worldbolt.app.latents` | `app/Latents.cppm` | `app_spec` (APP-LATENT-001 to APP-LATENT-003) |
| Training tool of versions 1 to 3 | `tools/train/train_patch_predictor.py` | by its golden examples, reproduced by `MOD-LEARNED-001` and `MOD-LEARNED-007`; kept as a record, not extended (ADR-018) |
| Weights tool | `tools/weights/worldbolt_weights.py`, `tools/weights/catalogue.json` | `cli.weights_tool_inspect`, `cli.weights_tool_catalogue`, `cli.weights_tool_decisions`, `cli.weights_tool_refusal`; its searches and downloads by hand |
| `worldbolt.sinks` | `src/sinks/Sinks.cppm` | `session_spec` |
| `worldbolt.robot` | `src/robot/Robot.cppm`, `RobotMujoco.cpp` or `RobotAbsent.cpp` | `robot_spec`, `app_spec`, `cli.robot` |
| `worldbolt.arm` | `src/arm/Arm.cppm`, `ArmLinux.cpp` or `ArmAbsent.cpp` | `arm_spec`, on an imitated arm at the other end of a pseudo-terminal; a real one by hand (ADR-025) |
| `worldbolt.mover`, `worldbolt-arm` | `mover/Mover.cppm`, `mover/MoverLinux.cpp`, `mover/MoverMain.cpp` | `mover_spec`, on imitated arms, one of them at the other end of a pseudo-terminal. The real arm was armed with it, made 44 moves and was stopped during two others (ADR-026), which no scenario repeats. `MoverMain.cpp` is not built by the continuous integration |
| `worldbolt.session` | `src/session/Session.cppm` | `session_spec` |
| `worldbolt.app.options` | `app/Options.cppm` | `app_spec` |
| `worldbolt.app.engine` | `app/Engine.cppm` | `app_spec`, `cli.learned`, `cli.learned_reference`, `cli.learned_vulkan` |
| `worldbolt.app.probe` | `app/Probe.cppm` | `app_spec`, `cli.probe`, `cli.probe_read` |
| `worldbolt.app.arm` | `app/Arm.cppm` | `app_spec` (APP-ARM-001) |
| `worldbolt.app.card` | `app/Card.cppm` | `app_spec` (APP-CARD-001), on a camera that gives computed images; the real camera by hand, with no card (ADR-027) |
| `worldbolt.app.armed` | `app/Armed.cppm`, `app/ArmedLinux.cpp` or `ArmedAbsent.cpp` | `app_spec` (APP-ARM-004, APP-ARM-005, APP-ARM-007): on a program that is imitated, then on the real gate with an imitated arm, in a process of its own (`tests/mover/ImitatedArmMain.cpp`). It was used on the real arm, by the author (ADR-026) |
| `worldbolt.app.cardwatch` | `app/CardWatch.cppm` | `app_spec` (APP-CARD-002, APP-WINDOW-027), on an imitated camera |
| `worldbolt.app.cardguide` | `app/CardGuide.cppm` | `app_spec` (APP-GUIDE-001 to 003), on computed images and an arm that is a few numbers |
| `worldbolt.app.armguide` | `app/ArmGuide.cppm` | `app_spec` (APP-GUIDE-004 to 006), with the real program on an imitated arm, and in the last a camera that is painted |
| `worldbolt.app.armdevices` | `app/ArmDevices.cppm` | `app_spec` (APP-ARM-008, APP-WINDOW-028), on a folder laid out as that of the system |
| `worldbolt.app.realarm` | `app/RealArm.cppm` | `app_spec` (APP-ARM-002, APP-ARM-003, APP-ARM-006, APP-WINDOW-025, APP-WINDOW-026) |
| `worldbolt.app.workbench` | `app/Workbench.cppm` | `app_spec` |
| Interface adapter and server | `app/Interface.cpp`, `app/InterfaceServer.cpp`, `app/InterfaceBridge.hpp` | by hand |
| Page | `app/ui/workshop.js` | by hand |
| `worldbolt.app.run` | `app/Run.cppm` | `app_spec` (APP-WINDOW-011 for a recording started and ended while the session runs), the `cli.*` tests |
| `worldbolt.app.shown` | `app/Shown.cppm` | `app_spec` |
| `worldbolt.app.conductor` | `app/Conductor.cppm` | `app_spec` |
| `worldbolt.app.places` | `app/Places.cppm` | `app_spec` |
| `worldbolt.app.machineview` | `app/MachineView.cppm` | `app_spec` |
| `worldbolt.app.devices` | `app/Devices.cppm` | `app_spec` (APP-DEVICE-001 to 003, 005 and 006, APP-WINDOW-003 and 010) |
| The scene of a session | `app/SessionScene.hpp` | `app_spec` (APP-WINDOW-001 to APP-WINDOW-003) |
| Native window | `app/NativeWindow.cpp`, `app/NativeWindow.hpp`, `app/SessionWindow.cpp`, `app/ui/window.js` | by hand, in a GNOME Shell without a screen and on a display (ADR-017); `app_spec` (APP-PAGE-001, APP-PAGE-002) for the contrast of the colours of its page |
| Trial of the native window | `app/NativeTrial.cpp` | by hand: a run prints what it measured (ADR-017) |

## 2. Design notes

**Frames.** A `Frame` owns `width * height` 32-bit floats in [0, 1]. It can only be created through
`Frame::create`, which refuses a side outside 1 to 8192: that bound is what keeps a hostile
recording header from asking for an arbitrary allocation. `at(x, y)` is unchecked by design and
says so.

**Synthetic phantom.** `SyntheticUltrasoundSource::render(config, index)` computes frame `index`
from the configuration alone. Echogenicity is a function of the normalised distance to an ellipse
whose radii follow a sine; it is multiplied by a Rayleigh-distributed speckle that is fixed in the
image for a seed, and by an attenuation with depth; Gaussian noise that changes at every frame is
added. Randomness comes from an integer mixing function (the SplitMix64 finaliser) of the seed,
the pixel and the frame, not from the standard library's distributions, whose sequences are
implementation-defined. The values are reproducible on one build; they go through `std::log`,
`std::sin` and `std::exp`, so identity across standard libraries is not claimed.

**NIfTI source.** The first field of the header, its size, tells the byte order: 348 read one way
or the other. The reader then checks the signature of a single-file volume, the number of
dimensions, the two sides of a slice against the largest frame, the data type against the voxel
size, the position of the voxels, and the size of the file against the volume it declares, before
it reads a voxel. Slices are read one at a time into one buffer; the file is never loaded whole.
Without a window, the volume is read once at opening to find its smallest and largest finite
values. A frame gets the rank of its slice as its sequence number and that many seconds as its
time, since slices are not instants. The orientation stored in the header is not read.

**DICOM source.** A file is read from its start, element by element, and never past its end: the
128 bytes and the mark, the first group, which is always written with explicit value
representations and gives the transfer syntax, then the elements in the form that syntax says. For
each element the reader takes its tag and its length; eighteen tags are kept, with a value of at
most 1024 bytes, and every other element is skipped by its length. A sequence that does not state
its length is walked item by item to its delimiter, to a depth of sixteen. Reading stops at the
pixel data, whose position and length are kept; a length that passes the end of the file, at any
level, is a format error. Nothing about the patient is among the eighteen tags. A folder is listed
once: files with the mark are read as above, those without pixels are left aside, and the images
are ordered by instance number when every one has it. Frames are read one at a time; the file of
a frame is opened when the frame is asked. A value is the stored bits masked to those the file
says are stored, sign-extended from them when it says two's complement, times the slope plus the
intercept of its image. The window of the first image is DICOM's linear one: a center c and a
width w show the values from c - 0.5 - (w - 1) / 2 to c - 0.5 + (w - 1) / 2. Without a window from
the user or from the file, the stream is read once at opening to find its range.

**PNG source.** The file is read whole, 1 GiB at most, and walked part by part: each length is checked
against what is left of the file, then the check of the part (CRC-32) against what it holds. The parts
that hold the pixels are kept as views of the file and given in turn to the zlib reader; the palette
becomes one grey a colour, with whether it is one and whether it is opaque; any other part is skipped,
or refuses the image when its name says that the image needs it. A row is read at a time, its filter
taken off with the row above, and its samples checked to be grey and opaque as they are kept. A folder
is listed once; of each file but the first only the head is read then, and its pixels when its frame
is asked.

The one real-world file at hand is compressed with lossless JPEG and is refused. With its header
kept, its transfer syntax declared uncompressed and synthetic pixels in place of its own, it was
read as four frames of 512 x 512, which is what an independent reading of the same bytes gives.

**Simulated source.** `renderEnvelope(config, index, pose)` is a pure function. It builds the pulse
on a grid as fine across as the image and finer in depth, with at least four samples in each
period of the echo of the carrier (five per row at 2.5 MHz for 128 rows of 4 cm). It asks the
tissue for every scatterer in reach and shares each one between the four samples around it; that
is the same as meeting each scatterer with the pulse joined by straight lines between its samples,
which is how the variance of the echo is computed to normalise it. It then filters across by the
beam and in depth by the pulse taken in phase and in quadrature, applies the loss there and back,
adds the receiver's noise, applies the depth gain, takes the envelope and averages it over the
samples of each row. `render` compresses the envelope over the dynamic range, with white 12 dB
above the mean of tissue. Randomness comes from an integer mixing function of the seed, the cell
and the frame, as for the synthetic source. A margin of one more column and one more sample is
kept around what the pulse reaches: without it, the scatterers just outside gave no share to the
samples inside, and the edge of the image depended on where the probe was by a thousandth.

The tissue fills the plane, above the first row too: with a free surface, tissue drawn towards
the cavity left a dark strip under the probe. The scenarios found a larger defect in the first
version, where scatterers were a field interpolated on the grid: see ADR-016.

Measured on the development machine, one core: 10 ms a frame at 128 x 128, 26 ms at 256 x 256,
72 ms at 512 x 512.

**Reference predictors.** Persistence keeps the last frame. Linear extrapolation keeps the last
two and predicts `last + (last - previous) * horizon`, clamped to [0, 1]. Both give the predicted
frame the sequence number `last + horizon` and a time extrapolated from the last period.

**A margin around the patch.** A patch predictor sees each patch alone, and on acquired images half of what
version 8 lacks beside a filter is at the edges of its patches (`worldbolt-train --where`). Weights of the third
format have an encoder that is given the pixels of a patch and those around it, the same for both frames; nothing
else changes, for the latent keeps its size. The rows the change is added to are then no longer those the encoder
was given: the last frame is placed once more for the decoder, even where one backend computes every brick, and the
plan, which is traced, counts it.

**Starting from a filter.** On acquired images a plain filter does better than version 8, which starts from the last
frame and has to learn what the filter does before it learns anything else. Weights of the fourth format hold a filter,
fitted by least squares on the recordings before the first step of the training, and the change is added to what that
filter predicts. The filter does not move in the training, so that no derivative was added. It is computed by the
program from the two frames once they are displaced, as the displacement itself is: the engine has no convolution, and
99 products a pixel did not ask for one. The fitted filter offered as a model is the same code, fitted as the stream
goes instead of before it.

**The fitted filter.** A third reference learns, from the session alone. Each frame that comes says, at
4,096 of its pixels spread over it, what a pixel became and what the 98 around it were in the two frames
before; the products are summed over the frames and the 99 weights solved for by Cholesky, held towards
none by a hair. A session scores a model before it observes, so the weights were never fitted on the frame
they predict. It is what averaging the noise and following a motion of a few pixels give: a learned model
that is not below it on a stream has not shown more than that.

**The recent filter.** The same sums, of which 0.6 is kept from one frame to the next, so that little more than the last
two or three count, and one set of them for each of 3 x 3 places. The sums of all the places, counted for 0.03, are added to
those of each before its weights are solved for: a place that says little is held by the others. The change a pixel is given
is shared between the four nearest places, by how near their middles are, so that no edge is drawn between two. The four
numbers were chosen on six sequences of acquired images; 1,024 pixels of a place are read at each frame, where 2,048 gave a
hundredth less at most, so that a frame of 352 x 312 pixels is learned from and predicted in less than the 33 ms between two.
Weights fitted on so few frames are free to go astray: applied again and again to what they predicted, they made an image
that left the true one. A second set, solved from the same sums and held a hundred times more towards none, is applied from
the second frame ahead on; the first is kept for the next frame, where holding the weights so costs up to 1.3 %.

**Actions.** An action says how far the probe was moved between two frames. The session asks its
`ActionSource` for the action that led to the frame it has just taken from the source, and tells
the model before asking it to predict that frame: an action says what was done, not what was seen,
so the rule that a model is scored before it observes is untouched. `ProbeShiftModel` keeps the
last frame and the last action; its prediction reads each column from where the scene was before
the probe moved, joining two columns by a straight line and repeating the edge.

**Simulated arm.** The model of the arm is text in `RobotMujoco.cpp`: a shoulder and an elbow
that turn about the vertical, 0.35 m behind the image plane, two links of 0.25 m, and a wrist
that keeps the probe facing the same way; a position servo on each joint, damping in the joints,
a time step of 1 ms. A command is a place of the tip along its line; the joint angles that put
it there come from the closed solution of two links, and become the targets of the servos. The
arm is not controlled off its line: what it does there is measured. On the development machine
a command of 20 mm is half done after one frame period and reached to a micrometre after two
seconds, with the tip at most 0.65 mm off its line and the probe turned by 0.007 rad on the way.

**The loop.** `HeldProbe` is what the simulated source asks for the pose of its probe: where the
arm holds it, less where the tissue has drifted to. Asking for a frame advances the simulation
to the time of that frame, once. `GuidanceSink` receives the step, finds the cavity in the frame
it is told to look at (`cavityOffsetColumns`: the centre of what is darker than a threshold, each
pixel weighted by how much darker), and commands the arm to where it is plus that offset. It also
keeps the truth: how far the cavity really was from the centre of each frame, known from the
simulation. So within a step: the source renders from where the arm is; the model is told how far
the arm moved, and predicts; the guidance commands; the model observes. The command acts on the
frames that follow.

Measured on the development machine, 240 frames at 128 x 128, drift of 4 mm in 4 s: see ADR-007.

**Session.** `Session` holds non-owning pointers to its source, model and sinks, which must
outlive it. `step` returns `false` at the end of the stream after finishing the sinks; an error of
the source other than `EndOfStream` is returned as it is and leaves the session unfinished.

**A real arm.** `ArmLink::ask` takes an `ArmQuestion` and `SerialArm` writes `wordsOf` it and a line feed: no function of the program takes a
text to an arm. `ArmReader` listens for a second when the port was opened, asks, and gathers lines until `ok`, within two seconds and 64 lines; at
anything else it lets its link go, which closes the port. The port is locked (`flock`) and made exclusive (`TIOCEXCL`), 115200 bauds, eight bits,
no parity, one stop bit; `HUPCL` is cleared, so that closing it says nothing on its control lines. `movesToward` gives `MoveShown`, whose words are
written for a person: nothing takes them.
In a window, `RealArm::read` starts a thread that opens the port, asks the five questions and closes it, and refuses while one runs. What it gave replaces the
reading before when it is over; the window draws a copy, with an age counted from the question that gave the place. Closing the window waits for a reading that runs, whose waits are bounded.

**Ages.** `Source::taken` gives when the last frame was taken, on the steady clock, for a source that does not wait. The session
reads that clock when the source returns and when the model does, and puts both ages in the step; `LatenessSink` keeps them. `ShownSession` reads it
once more when the scene that has the image was drawn for a window, once for an image. On Linux the time of the driver is of the monotonic clock,
which is the steady clock of the library; where the driver does not say so, the age is from when the image came.

**Metrics.** `MetricsSink` keeps a running sum of the per-step mean squared errors in a `double`.
The mean is over scored steps, so the first frames (before the model is ready) do not count.

**Workbench.** `Workbench` owns a source, a model, a metrics sink, a capture sink and their
session; `restart` rebuilds all of them, which for a replay reopens the file. Members are declared
so that the session is destroyed before what it points to. The capture sink converts each frame to
bytes by rounding `intensity * 255`, and the error image by multiplying the absolute difference by
4 first (`errorDisplayGain`).

**Interface.** Calls from the page arrive on the server's thread. `InterfaceServer.cpp` takes one
mutex around every call to the backend, so pages opened in several tabs share one session and
cannot interleave inside a step. The page asks for the next step only after it has drawn the
previous one, and paces itself on the frame rate of the stream.

**Inventory.** `catalogue` is a pure function of the processor, the host memory and a list of
adapter views. Two views are compared in a fixed order, which is the rule: a bus address on both
sides decides alone; then a different vendor, a different device or the same driver separates
them; then an identifier shared by two drivers merges them; otherwise nothing is known. Merged
views form one accelerator. Two accelerators that no pair of views separates are marked as maybe
the same, and `usableTogether` refuses them. The function is exercised by recorded cases;
`surveyMachine` gives it the views of the machine the program runs on, Vulkan's first.

**Vector units.** `vectorUnits` turns feature bits into the units a program may use. A unit needs
both the processor's feature and the system saving its registers, read from the extended control
register. Only x86-64 is covered: on another architecture the list is empty, which the probe
prints as such.

**Links.** A pass times one transfer; a size keeps the median and the nearest-rank 95th percentile
of its passes. The copy probe repeats a small transfer within a pass so that the clock does not
decide the result, runs one extra pass first to pay for the destination's pages, and starts its
threads together on a flag. The read probe opens the file with `O_DIRECT`, reads at positions
spread over the file into a block-aligned buffer, and compares its first read with the same range
read through the cache. Sizes that do not fit the memory budget, are not whole blocks or exceed
the file are left out of the result.

**Vulkan views.** `VulkanLoader.cpp` opens `libvulkan.so.1` with `dlopen`, creates an instance for
Vulkan 1.1 and asks each adapter for its properties, its identifier, its driver's name and version,
its bus address and its memory heaps with their budgets, each only when the driver supports the
corresponding extension. The answers leave the file as `VulkanAdapterFacts`; `viewOf` turns them
into a view. The kernel gives a second view of each card from `/sys/bus/pci/devices`; the two are
merged by their bus address. An adapter's index is that of one enumeration and is not kept.

**Card links.** The probe opens the adapter, allocates one buffer on the card and two in host
memory the driver can reach, and times a copy to the card from the first byte leaving host memory
to the driver's signal, then a copy back to the last byte arriving in host memory. What comes back
is compared with what was sent. *What the probe reads back comes through memory the processor
caches.* The first version read back through the same write-combined memory it wrote to, and on a
Radeon AI PRO R9700 with RADV measured the link from the card at about 190 MiB/s at 64 MiB; with
cached memory the same transfer measured 2.4 to 2.9 GiB/s. The slow figure was the probe's own
read of that memory, not the link.

**What the probe does not do yet.** Measures are at rest only; they are printed and not stored, so
nothing carries the identity of what was measured from one run to the next; a card is measured
through one staging path, with one queue, and not while it computes; no direct route between two
cards is looked for; an assembled device (RAID, mapper) is measured as one device.

**Tensor.** A `Tensor` records the memory domain that holds its elements, which are 32-bit floats.
They are either in host memory, owned by the tensor and readable, or *held* by the executor that
computes on them: the tensor then carries a shared reference to something only that executor
understands, and reading it directly is refused. The two questions are separate: an adapter that
draws from host memory holds its tensors in the host domain, and they are no more readable for it.
A held tensor is never modified after the operation that produced it, so its copies share its
elements. Creating a tensor in another domain than the host is refused: only the executor of a
domain puts something there, so no tensor claims to be on a card without being there.

**Placing and fetching.** `Backend::place` gives a tensor the backend can compute on, and
`Backend::fetch` gives its values back where the program reads them. For a backend that computes
in host memory both return the tensor as it is. A brick places its weights once, when a model is
assembled (`placedOn`); the patch predictor places the patches of the two frames at each step and
fetches the predicted patches. An operand that was not placed is refused, not moved silently: a
transfer is something a plan will have to count (ADR-012).

**Reference backend.** Each operation is a loop written to be read. Sums (a linear layer, a mean)
are accumulated in 64-bit floats in the order of the indices and rounded once to 32 bits: the
result is the nearest a 32-bit float can be to the exact value, which makes it a fair point of
comparison for backends that will sum in another order. Every operation returns a new tensor; none
modifies an operand. Nothing is optimised: one step of the patch predictor on a 128 x 128 frame
took about 24 ms on the development machine, with no margin for a source at 30 frames per
second.

**AVX2 backend.** Its linear layer computes each output as a dot product in four lanes of eight
32-bit floats with fused multiply-add, then adds the bias. The order of the sum and its precision
both differ from the reference, so the two are compared, not equated: an output may differ by
1e-6 of the sum of the magnitudes of its terms, and the largest fraction measured was 8.7e-8. The
other six operations are forwarded to the reference and are identical bit for bit. On the patch
predictor the two backends differ by at most 4.8e-7 on a pixel over five steps, and give the same
mean squared error to six digits over 200 frames. On the development machine a step took a mean of
6.9 ms on the AVX2 backend against 23.8 ms on the reference (one run each, machine not idle).
What remains is not the linear layer any more: the activation, the copies between frames and
patches, and an allocation per operation.

**Vulkan backend.** `VulkanBackend::create` opens one adapter: a device with one queue that
computes, one pipeline per kernel, all sharing one layout of four buffers and the same seven
parameters. A tensor is one buffer with its own allocation, in the adapter's own memory when it
has some. An operation checks its operands, allocates its result and *records* one kernel in the
batch of commands being prepared; nothing reaches the adapter until `fetch`, which adds a copy to
host memory, hands the batch over and waits for it. So a step of the patch predictor is one
batch: two copies to the adapter, twenty-two kernels, one copy back. A batch is also handed over when
it holds 256 kernels or 64 MiB waiting to be placed. Each command is followed by a barrier that
makes what it wrote visible to the next. The buffers a batch refers to are kept until it is done;
a buffer keeps its adapter open, so a tensor may outlive the backend that made it. One mutex
guards the batch. The last command of a batch writes its number in four bytes the processor reads once the driver says
that the batch is done: when the number is not there, the operation fails, and the buffers the batch was to write are
marked and refused wherever they are given. A prediction of version 7 took 1.09 to 1.24 ms on the R9700 without it and
1.09 to 1.22 ms with it, over eight runs of 600 frames each, the card being used by another program.

The kernels are GLSL compute shaders under `src/compute/shaders`, compiled to SPIR-V by `glslc`
when the project is built and included as words in `VulkanBackendDriver.cpp`; no compiled kernel
is committed. An invocation computes one element of the result. The linear layer and the mean of
rows add in four partial sums, in 32-bit floats. GLSL has no error function: the activation uses
formula 7.1.26 of Abramowitz and Stegun for the complementary error function, whose stated
absolute error is 1.5e-7, on the side where it does not cancel. Sums, concatenations, repetitions
and clamps only move or compare values.

Measured on the development machine (2026-12-24, Mesa 26.2.4), against the reference, largest
difference as a fraction of what the tolerance is stated in:

| Adapter | Linear layer | Mean of rows | Activation | Patch predictor, a pixel over five steps |
|---|---|---|---|---|
| Radeon AI PRO R9700, RADV | 1.2e-7 | 2.2e-7 | 1.7e-7 | 9.5e-7 |
| llvmpipe | 1.2e-7 | 1.2e-7 | 1.9e-7 | 7.8e-7 |

The stated tolerances are 2e-6 for each of the three operations, and for the model the 1e-5 of the
golden example. The other four operations gave the reference's values bit for bit on both
adapters. Changing one coefficient of the activation's polynomial by 1e-5 made the scenario of the
operations fail, and not the scenario of the model, whose tolerance is five times wider.

Time of a step of the patch predictor on the same machine, mean over 300 steps, three runs each,
machine not idle:

| Frame | Reference | AVX2 | Vulkan, R9700 | Vulkan, llvmpipe |
|---|---|---|---|---|
| 128 x 128 | 22 ms | 6.4 to 7.0 ms | 1.0 to 2.1 ms | 7.5 to 10 ms |
| 512 x 512 | not run | 115 ms (one run) | 7.8 ms (one run) | not run |

The mean squared error over 200 frames is the same to six digits on the four. These times are of
one model on one machine: the first step on an adapter, which pays for what the driver prepares,
is in the worst time and not shown apart.

**Turning pairs.** `Backend::turnPairs` is defined with a cosine and a sine for each column, and not
with an angle for each pair: the published model it enters the engine for (roadmap, W4) gives the
two columns of a pair two angles, which is not a rotation. Written with one angle the engine would
compute another model. `PlaceTurns` makes the cosines and the sines in 64-bit floats and rounds
them once; they are placed once, and serve every block.

**A bias in an attention.** `Backend::biasedAttention` adds its number after the product is divided by
the root of the columns of a head and before the softmax, as BEiT does; both processor backends have
one function for an attention with a bias and without, where the number is added in 64-bit floats.
`PlacesApart` reads the table of the weights for every pair of tokens once, where a publisher's code
keeps an index: for 197 tokens and 12 heads it is 1.8 MB for each block that has its own table.

**What the video predictor does otherwise than its publisher's code.** That code sorts the tokens
by their places before the blocks and puts them back after; `VideoPredictor` does not, since an
attention gives a token the same sum whatever the order of the others, up to rounding. It also
brings every token back to the width of the encoder, and keeps those that were asked for: the last
layer computes the others for nothing, which spares an operation that cuts rows out of a matrix.

**In 16-bit floats.** Each kernel that reads or writes tensors is compiled a second time with
`WORLDBOLT_HALF` (`shaders/precision.glsl`), for buffers of 16-bit floats; the kernels for 32-bit
floats were compiled to the same words before and after this was added. The linear layer, the
products of an attention and its sums multiply and add in 16-bit floats by runs of 64 products,
and add the runs in 32-bit floats: the error of a sum is bounded by that of a run, 0.02 of the
magnitude of its terms, and does not grow with its length. The softmax, the normalisation, the
mean and the activation compute in 32-bit floats and round once. `VulkanBackend::create` asks the
driver for `shaderFloat16` and `storageBuffer16BitAccess` and refuses an adapter without them.

The products of an attention are the exception: they are kept in 32-bit floats until their
softmax. One beyond 65,504 would be infinite in a 16-bit float, and two such could not be told
apart (CMP-VKB-008).

**A card that is shared.** A card runs a kernel it was given to its end, whatever else it is asked.
With `Pace::Yielding` a backend hands over parts of 2^26 multiplications at most, about, and cuts
a longer kernel between its groups with `vkCmdDispatchBase`: the shaders are the same, and so are the
bits of the results (CMP-VKB-010). What an element takes is counted for the linear layer and the three
kernels of an attention; the others are taken for one multiplication each. Placing a tensor is
not cut.

Measured on the development machine (2026-12-25, Radeon AI PRO R9700, RADV, Mesa 26.2.4), a session
with the learned model in a window for 30 s, once each, while a video encoder of 1.1 GiB computes one
clip after the other on the same card:

| The encoder computes | Images given to the window | A prediction of the session, mean | A clip |
|---|---|---|---|
| Nothing: there is none | 60.0 a second | 1.4 ms | |
| Whole kernels | 25.3 a second | 32.3 ms | 2.6 s |
| Parts of 2^28 | 59.7 a second | 2.1 ms | 2.2 s |
| Parts of 2^26, kept | 59.7 a second | 2.0 ms | 2.2 s |
| Parts of 2^24 | 59.6 a second | 2.2 ms | 2.3 s |

The longest time between two images stays near 0.2 s at any size of the parts: what it comes from was
not looked for. A queue that does not draw was tried first and changed little, 23.8 images a second
with whole kernels: it was not kept.

Measured on the development machine (2026-12-25, Radeon AI PRO R9700, RADV, Mesa 26.2.4), a
published image encoder of 84 MiB, one image of 518 x 518, machine not idle, three runs each in
turn: the backend held 129 MiB at most where it holds 215 MiB in 32-bit floats, 42.1 MiB of them
weights in place of 84.1; an image took 0.162 to 0.163 s where it takes 0.153 to 0.156 s. **It
takes three fifths of the memory and is no faster.** What bounds its time was not looked for.

**What the Vulkan backend does not do.** Every tensor is its own allocation, and drivers bound
their number (4096 is the least a driver must allow): a model of thousands of tensors would be
refused by the driver. Nothing is checked against the memory the adapter has left: a model that
does not fit fails when the driver refuses an allocation, not before. A tensor is at most what
the driver lets one buffer hold, 4 GiB at best. Placing goes through a staging buffer even on an
adapter whose memory the processor could write directly. The batch is handed over and waited for
in the calling thread: nothing else is computed meanwhile. One adapter per backend, and no
operation runs on several. Values too small to be normal 32-bit floats may come back as 0, which
Vulkan allows a driver.

**Choice of the adapter.** `--backend vulkan` surveys the machine and takes the accelerator named
by `--adapter`, numbered as `--probe` prints them, or the first one a Vulkan driver shows that is
not computed by the processor. The memory domain of the backend's tensors is the one the inventory
gives that accelerator.

**Program.** What a model asks of a backend is found by assembling it on a `TracingBackend` and
running one step: that backend computes nothing, gives tensors that hold no element, checks shapes
as the reference does, and records each operation with its shapes, what is placed when the model
is assembled (its weights), and what is placed, produced and fetched during the step. Tracing the
patch predictor costs the allocation of one frame. For a frame of 128 x 128 its program has 19
operations, 370 KiB of weights, 128 KiB placed and 64 KiB fetched per step, and 1.9 MiB of results.
A program depends on the geometry of the frames, and has a digest.

**Plan.** `planOn` is a pure function of a program, an executor, an inventory and the links
measured. It lists what each memory domain keeps, each allocation once: on the processor, the
weights, what a step is given and its results; on an executor that holds its tensors, those in its
domain, and in host memory what is on its way there, on its way back and fetched. The results of a
step are counted all together, which is what the Vulkan backend really keeps until a step is
fetched and an upper bound elsewhere. Each domain's total is compared with what the inventory says
is available: the host's available memory, a card's budget as its drivers give it. An executor
that holds its tensors moves two things per step, each over a link that must have a measure: its
own two links for a card, copies in host memory for an adapter that draws from it. The measure
relied on is the one whose transfer size is nearest on a logarithmic scale, and the plan names it;
the application measures the links at the very sizes the program moves, so the nearest is the
exact one up to 64 MiB. A plan has a text (`describe`) and an identity, the first 12 digits of the
digest of that text without what was available, so that the same model on the same executor of
the same machine keeps its identity from one run to the next.

**Choice by measurement.** With a backend named on the command line, the plan is that backend's,
or the reason it does not hold. Otherwise every backend the machine can run is a candidate: Vulkan
on each accelerator a driver shows, AVX2, the reference. For each one whose plan holds, the model
is assembled and `measureStep` times its prediction on two frames of the stream's geometry: one
step not counted, then up to nine, stopping after three once half a second is spent. The lowest
median wins (`chooseByMeasure`). The time the links predict for the transfers is printed with
`--plan` and decides nothing. A candidate whose first step alone takes twenty times the best
median so far is not tried further and is reported as such: without that bound the reference
backend would add seconds to every start on large frames. The workbench of the page makes the
choice once and keeps its backend across restarts.

Measured on the development machine (2026-12-24), the choice and what the session then measured:

| Frame | Vulkan, R9700 | Vulkan, llvmpipe | AVX2 | Reference | Mean in the session that followed |
|---|---|---|---|---|---|
| 128 x 128 | 1.3 ms | 9.2 ms | 6.3 ms | 22 ms | 1.1 ms |
| 512 x 512 | 6.5 ms | 85 ms | 108 ms | over 364 ms, first step | 4.9 ms |
| 1024 x 1024 | 12 ms | over 441 ms, first step | over 466 ms, first step | over 1477 ms, first step | 19 ms |

At 512 x 512 another run measured 3.1 ms for the card and the session 5.0 ms: steps run back to
back on a fixed pattern are not the steps of a session, and the two figures differ in both
directions. The choice was the same every time because the candidates are far apart; between
close candidates it could change from one start to the next (hazard H-25). The whole runs, of 60,
60 and 20 frames, took 0.7 s, 3.3 s and 4.9 s, most of it the choice.

**What the plan does not do.** One segment on one executor: no model is split, and nothing is
placed on two cards. The executors do not announce which operations they accept, since each
computes all seven. Links are measured at rest, at each start, and not stored; the memory
available is what it was when the plan was made, and is not looked at again. What placing the
weights keeps in host memory for a moment when a model is assembled is not counted. A plan is
printed, not read back: a past plan is replayed by naming its backend and its adapter.

**Time to predict.** The session times each call to the model's `predict` with the steady clock and
hands the duration to the sinks with the step. The metrics sink keeps the mean and the worst over
scored steps. The time is that of the prediction alone: not the source, not the sinks.

**Read lanes.** A lane takes requests, each a range of the file, a destination and a ticket, and
hands out completions. The *mapping lane* is the reference: the file is mapped and a read is a
copy out of the mapping, done when the request is accepted. The *direct lane* opens the file with
`O_DIRECT` and has a pool of threads, four unless told otherwise, each taking one request and
reading its range straight into the destination; its ranges are whole blocks of 4096 bytes at
aligned addresses. A range that crosses the end of the file arrives short and says how many bytes
came. A lane that is destroyed lets the reads it has started finish and starts no other, so no
destination is written after it is gone. `readThrough` brings the start of a file, or all of it,
as one contiguous range in aligned memory: requests of one chunk, 8 MiB unless told otherwise, at
most four pending. It checks each completion against what the file holds in its range; on a
failure, a short read or a refusal it asks for nothing more, waits for what it asked, and returns
the first error. The memory it reads into is not touched first: zeroing 256 MiB before reading
them halved the throughput it measured.

Measured on the development machine (2026-12-24), on the first 256 MiB of a file of 3.7 GiB, on
XFS over two NVMe disks assembled by the kernel, three runs, machine not idle:

| Lane | Throughput |
|---|---|
| Mapping, the file being in the page cache | 1.7 to 1.9 GiB/s |
| Direct, one read of 8 MiB at a time | 1.6 to 1.7 GiB/s |
| Direct, four reads of 8 MiB at a time | 5.3 to 5.7 GiB/s |

These figures include the first touch of the memory read into. The mapping was measured with the
file already in the page cache: it is a copy from memory, not a read of the disk, and nothing here
measures the mapping of a file that is not cached. The committed weights, 565 KiB, came in 0.35 ms
through the mapping and 16.5 ms through the direct lane, one run each: for a small file the
threads and the direct opening cost more than the read.

**What the lanes do not do.** No lane uses a fast path of a particular system (`io_uring`, or what
other systems offer): the interface is there for them, and each would be adopted on a measure like
the ones above. No lane is chosen by measurement: the mapping is used unless the command line says
otherwise. The whole file is brought into host memory and then parsed; nothing reads only the
tensors a plan needs, and nothing reads into the memory of a card. A file that is shortened while
it is mapped stops the program (hazard H-27).

**Weights reader.** The whole file is brought into memory through a read lane, its digest computed, and its header parsed
by a JSON reader written for it: objects, arrays, strings and non-negative whole numbers, with a
bound on nesting. A header longer than 16 MiB or than the file, a name given twice, an offset
outside the data, a size that does not match the shape and an element type other than 32-bit
floats are refused. Values are read byte by byte, so the file does not depend on the machine.

**Weights from elsewhere.** The reader takes tensors of 32-bit floats as they are and widens
those of 16-bit floats: a half by placing its exponent and its fraction in a 32-bit float, a
subnormal half by shifting its fraction up to its leading bit; a truncated 32-bit float by adding
sixteen zero bits. Neither changes a value, which a scenario checks for every half. Told to, the
reader leaves out the tensors of other types and names them, because files published by others
carry integer buffers the workshop's own files never have. `describeSafetensors` reads eight
bytes, then the header, through a lane, and nothing else: a file of several gigabytes is described
without being brought into memory. The whole file is still read into memory to be loaded, and its
tensors are then kept as 32-bit floats: a file of 16-bit floats takes twice its size once loaded.

The tool that fetches such files is not part of the executable (`tools/weights/README.md`). On
the development machine, a published file of 84 MiB and 223 tensors was fetched, described, and
read whole by the engine in 0.4 s. **No model of the workshop can be assembled from it**: the
engine has the seven operations of the patch predictor.

**Patch predictor.** A frame becomes one row per patch of 8 x 8 pixels, patches and pixels in
row-major order. The encoder gives a latent per patch for the last two frames; the mean latent of
each frame is repeated on every row; the predictor takes the four side by side and gives the next
latent; the decoder turns it into a change, which is added to the last frame's patches and clamped
to [0, 1]. A horizon beyond 1 feeds the model its own predictions. The model was first written to
decode the whole patch and scored worse than persistence (ADR-013); the comparison with the
reference predictors is what showed it.

**A compiler defect met here.** With GCC 16.1, comparison operators declared as defaulted friends
in `worldbolt.compute.inventory` stopped the compiler with an internal error in the files that
import the module. They are written as defaulted members.

## 3. Memory, concurrency, errors

- Allocation is unrestricted. A frame is copied when a model stores it and when a prediction is
  made. No performance requirement is set yet.
- MuJoCo ends the program when it meets an error it holds fatal; the arm reports the instabilities
  MuJoCo only warns about, and the session then stops with that error.
- The library is single-threaded and not thread-safe, with one exception: a Vulkan backend guards
  its batch with a mutex, because the tensors it made may be released from any thread. The only
  other concurrency is in the interface server, behind its mutex, and inside the copy probe, whose
  threads each own their two buffers.
- Fallible functions return `Result<T>`. Standard exceptions such as `std::bad_alloc` are not
  caught.
