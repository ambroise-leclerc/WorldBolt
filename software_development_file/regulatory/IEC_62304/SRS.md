# Software requirements specification

> IEC 62304 §5.2. Scope: see [`../../README.md`](../../README.md). Version described: 0.1.0.
>
> Each requirement names the scenarios that verify it. A scenario identifier in capitals is the
> identifier of a `speclab::Test` under `tests/`; one in lower case with a dot is a CTest test
> defined in `tests/CMakeLists.txt`. The test `docs.traceability` fails when the two sides
> disagree. Requirements marked *planned* have no scenario yet and name the ADR that proposes
> them.

## 1. Frames and measures

| Id | Requirement | Verified by |
|---|---|---|
| REQ-CORE-01 | A frame has a geometry of 1 to 8192 pixels per side, a sequence number, a time, and one intensity per pixel that starts at 0. Another geometry is refused. | CORE-FRAME-001, CORE-FRAME-002 |
| REQ-CORE-02 | The pixels of a frame are stored row by row. | CORE-FRAME-003 |
| REQ-CORE-03 | The mean squared error of two frames is the mean of their squared pixel differences. Frames of different geometries cannot be compared, even with the same number of pixels. | CORE-MSE-001, CORE-MSE-002 |
| REQ-CORE-04 | The peak signal-to-noise ratio is -10 log10 of the mean squared error, infinite for an error of 0. | CORE-PSNR-001 |
| REQ-CORE-05 | A stream of events gives each name one number, each event its place, from 0 and without a gap, and a time that does not go back. It keeps the latest events, as many as it was told to, and the totals of all of them: an event that was dropped is still counted. | CORE-EVT-001 |
| REQ-CORE-06 | The replay of a sequence of events is what it amounts to: for each executor the bytes placed and fetched, the kernels, the batches, the images handed over, the time computing and the longest single time; for each memory domain what is held and the most that was; for each part of a step its number of times, its total and its longest time. The replay of every event of a stream is the totals of the stream, the replay of its first events is the totals as they were then, and two totals give what happened between them. | CORE-EVT-002 |

## 2. Sources

| Id | Requirement | Verified by |
|---|---|---|
| REQ-SRC-01 | A source describes its stream: name, geometry, modality, provenance, origin, frame rate. | SRC-SYN-001 |
| REQ-SRC-02 | The synthetic source is reproducible: one configuration gives the same frames bit for bit, another seed gives other frames, and any frame can be computed without those before it. | SRC-SYN-002, SRC-SYN-003 |
| REQ-SRC-03 | The synthetic phantom has intensities in [0, 1], a cavity darker than the tissue around it, and a cavity whose size changes over time. | SRC-SYN-004 |
| REQ-SRC-04 | A bounded stream ends with `EndOfStream`, at every later call too. | SRC-SYN-005 |
| REQ-SRC-05 | The synthetic source refuses a configuration it cannot honour. | SRC-SYN-006 |
| REQ-SRC-06 | A replay returns the recorded frames with their sequence numbers and times, is described as replayed, and keeps the origin of the recorded data. | SRC-REPLAY-001 |
| REQ-SRC-07 | Replaying a file that cannot be opened is an input/output error. | SRC-REPLAY-002 |
| REQ-SRC-08 | A source reads a volume in the NIfTI-1 format as the stream of its slices: either byte order, voxels of 8, 16 or 32-bit integers or 32 or 64-bit floats, scaled as the file says. The stream is described as real data unless the user states another origin, with the modality the user gives. | SRC-NIFTI-001, SRC-NIFTI-002 |
| REQ-SRC-10 | Intensities of a volume are mapped to [0, 1] over its range, or over the window the user gives; a value that is not a number is black. | SRC-NIFTI-003 |
| REQ-SRC-11 | A file that is not a volume this source reads is refused before its voxels are read: what breaks the layout as a format error, what is outside the reader's scope as unsupported. | SRC-NIFTI-004 |
| REQ-SRC-12 | A source reads DICOM images in the two uncompressed little-endian transfer syntaxes, with pixels of one sample of 8 or 16 bits, MONOCHROME1 or MONOCHROME2. A multi-frame image is the stream of its frames, described from what the file states: geometry, modality, frame rate; the data is real unless the user says otherwise. | SRC-DICOM-001, SRC-DICOM-002 |
| REQ-SRC-13 | The DICOM reader keeps only the elements that describe the pixels. Every other element is skipped whatever its form, sequences with or without a stated length and the elements about the patient included, and nothing of them is in what describes the stream. | SRC-DICOM-002 |
| REQ-SRC-14 | A value of a DICOM image is its stored bits, signed or not, bits above the stored ones ignored, then the rescale its image states. Intensities are mapped to [0, 1] over the window the user gives, or else the one the first image states, or else the range of the stream; MONOCHROME1 is inverted. | SRC-DICOM-003 |
| REQ-SRC-15 | A folder that holds the DICOM images of one series is the stream of those images, in the order of their instance numbers, or of their file names when an image has none; each image has its own rescale. What is not DICOM, or holds no pixels, is left aside. Several series, images that differ in size, a multi-frame image among them and a DICOM file that cannot be read each refuse the folder. | SRC-DICOM-004 |
| REQ-SRC-16 | A DICOM file this reader cannot show is refused before its pixels are read: what breaks the layout or contradicts itself as a format error, and what is outside the reader (a compressed or big-endian transfer syntax, colour, another depth, an enhanced multi-frame object) as unsupported, with the reason. | SRC-DICOM-005 |
| REQ-SRC-09 | A source renders frames from a physical simulation of the imaging chain: a B-mode view of a pulsating cavity by the linear pulse-echo model. Its data is described as simulated; one configuration gives the same frames bit for bit, any frame can be computed alone, another seed is another tissue, and a bounded stream ends. | SRC-SIM-001, cli.simulated |
| REQ-SRC-17 | The simulated images have the properties the model claims: the envelope of uniform tissue has the mean and the contrast of fully developed speckle; a speckle has the size of the pulse, across and in depth; the echo loses with depth what the attenuation says, and the depth gain gives it back and lifts the noise; the cavity and its wall return what they are configured to; the cavity's area follows its radius; tissue moves as tissue that keeps its area. | SRC-SIM-002, SRC-SIM-003, SRC-SIM-004, SRC-SIM-005 |
| REQ-SRC-18 | What the simulated probe sees depends on where it is: a probe moved along the surface sees the same tissue displaced by as much, and the source takes the pose of each frame from the motion it is given, a sweep or none. | SRC-SIM-006 |
| REQ-SRC-19 | A configuration the model cannot honour is refused with the reason: sizes, a probe or a tissue that are not usable, and a carrier that needs more samples in depth than are taken. | SRC-SIM-007 |

## 3. Recordings

| Id | Requirement | Verified by |
|---|---|---|
| REQ-REC-01 | A recording is read back bit for bit: description, frames, end of stream. | REC-ROUNDTRIP-001 |
| REQ-REC-02 | The layout of a recording is the documented one and does not depend on the machine. | REC-LAYOUT-001 |
| REQ-REC-03 | A file that is not a recording is refused with a format error. | REC-REFUSE-001 |
| REQ-REC-04 | A header that declares an out-of-range size, an unknown modality, an invalid origin, an invalid frame rate or an oversized name is refused before any allocation that depends on it. | REC-REFUSE-002 |
| REQ-REC-05 | A recording cut in the middle of a frame is reported as a format error, not as the end of the stream. | REC-REFUSE-003 |
| REQ-REC-06 | The writer refuses an origin of `Replayed`, a name longer than 256 bytes and a frame of another geometry. | REC-WRITE-001 |

## 4. Models

| Id | Requirement | Verified by |
|---|---|---|
| REQ-MOD-01 | Persistence predicts the last observed frame, with the sequence number and the time of the frame to come. | MOD-PERSIST-001 |
| REQ-MOD-02 | A model that has not observed enough frames answers `NotReady`; a horizon of 0 is refused. | MOD-PERSIST-002, MOD-LINEAR-003 |
| REQ-MOD-03 | Linear extrapolation continues the change between the last two frames, and its result stays in [0, 1]. | MOD-LINEAR-001, MOD-LINEAR-002 |
| REQ-MOD-04 | A model refuses a frame whose geometry differs from the stream's and keeps its state. | MOD-SHAPE-001 |
| REQ-MOD-16 | A model may be told, before it predicts, what was done to the scene since the last frame it observed: how far the probe was moved. A model that does not use actions is not changed by them. Shifted persistence predicts the last frame displaced as the probe was, by whole columns or parts of one, and is persistence when it is told nothing; an action is forgotten once the frame it led to is observed. | MOD-SHIFT-001 |
| REQ-MOD-05 | A learned model runs behind the same interface as any other and is identified by the digest of its weights file. | MOD-LEARNED-002, cli.learned |
| REQ-MOD-06 | Every backend other than the reference agrees with it within the tolerance stated for each operation it computes differently, and a model gives the same frames on both within the tolerance stated for it. Today: the AVX2 backend, whose linear layer is within 1e-6 of the sum of the magnitudes it adds up; and the Vulkan backend, whose linear layer and mean of rows are within 2e-6 of the magnitudes they add up and whose activation is within 2e-6 times the larger of 1 and the magnitude of its operand, on every adapter the machine that runs the tests shows. | CMP-AVX-002, MOD-LEARNED-005, CMP-VKB-001, MOD-LEARNED-006 |
| REQ-MOD-07 | A result computed by the engine states the backend and the precision it was computed with, next to the digest of the weights; for a backend on an adapter, the adapter and the name and version of its driver too. | cli.learned, APP-BENCH-005, cli.learned_vulkan |
| REQ-MOD-08 | A weights file is read as untrusted input: every length and offset is checked before it is used, and a tensor of an element type the reader does not read refuses the file, unless the reader was told to leave such tensors out and name them. | CMP-ST-002, CMP-ST-003 |
| REQ-MOD-09 | The inventory counts a card once however many drivers show it, never adds up the memories its views announce, and never uses together two views it cannot tell apart. | CMP-CAT-002, CMP-CAT-003, CMP-CAT-004, CMP-CAT-005, CMP-CAT-009 |
| REQ-MOD-10 | A plan that keeps more in a memory domain than the domain has available, that has a tensor larger than its executor holds, or that relies on a link that was not measured, is refused with the reason. A memory whose available size is not given is neither assumed sufficient nor refused: the plan says that it holds only if its allocations are obtained. | CMP-PLAN-003 |
| REQ-MOD-11 | Every read lane gives the bytes of the reference lane, the mapping of the file, and exactly one completion, with its ticket, for each request it accepted; a request it refused gets none. A range that crosses the end of the file arrives short. The direct lane reads whole blocks at aligned addresses, several at a time, and refuses anything else. | CMP-LANE-001, CMP-LANE-002 |
| REQ-MOD-12 | A result computed by the engine names the plan it was computed with, by an identity that does not change from one run to the next, with its executor and what it moves at each step, and says how the plan was chosen. The whole plan is printed on request. | cli.learned, cli.learned_reference, cli.learned_vulkan, cli.plan, APP-BENCH-005 |
| REQ-MOD-13 | On the example stored with its weights, the patch predictor computed by the engine differs from the output of the framework that trained it by at most 1e-5 on any pixel. | MOD-LEARNED-001 |
| REQ-MOD-14 | Weights that are not those of a patch predictor, or whose layers do not fit, are refused. | MOD-LEARNED-003 |
| REQ-MOD-15 | On a stream kept out of its training, the committed patch predictor has a lower mean squared error than both reference predictors. | MOD-LEARNED-004 |
| REQ-MOD-17 | Every committed version of the patch predictor is computed by the engine as the framework that trained it computed it, on the example its file carries, to within 1e-5 on a pixel; each is identified by the digest of its own file. | MOD-LEARNED-007 |
| REQ-MOD-18 | On a simulated stream kept out of training, the versions trained on the simulated source (2 and 3) have a mean squared error below 0.8 times that of persistence, itself below linear extrapolation; version 1, which never saw that source, does worse than persistence. | MOD-LEARNED-008 |
| REQ-MOD-19 | On the synthetic stream, version 3, trained on both sources, is below 0.8 times persistence; version 2, trained on simulated frames only, is more than five times above it. The limit is a requirement so that it cannot change unnoticed. | MOD-LEARNED-009 |
| REQ-MOD-20 | The learned model keeps the last frame it computed where it was computed, when an executor holds it, for whoever shows it; a model computed in host memory keeps nothing more than the frame it gave. | APP-SHOWN-001, APP-SHOWN-002 |

## 5. Sessions and measures

| Id | Requirement | Verified by |
|---|---|---|
| REQ-SES-01 | Within a step the model predicts, the sinks receive the observed frame with that prediction, then the model observes the frame. Sinks are finished exactly once. | SES-ORDER-001 |
| REQ-SES-07 | A session that has actions tells the model, before each prediction, the action that led to the frame; the rest of the step is unchanged. | SES-ACT-001 |
| REQ-SES-02 | A run stops after the asked number of steps and leaves the session open; a finished session runs no more steps. | SES-RUN-001 |
| REQ-SES-03 | A failure of the source stops the session with that error and is not taken for the end of the stream. | SES-ERROR-001 |
| REQ-SES-04 | The measured error is the mean, over the scored steps, of the mean squared error of each step; the worst and the last step are kept. | SES-METRICS-001, SES-METRICS-002 |
| REQ-SES-05 | A recorded session replays to the same figures. | SES-REPLAY-001 |
| REQ-SES-06 | The time a model takes to predict is measured at each scored step; its mean and its worst are kept. | SES-TIME-001 |
| REQ-SES-07 | A session given a stream publishes what each part of a step took, in the order of the step: the source, the prediction when the model gave one, the sinks, the observation. It measures the same figures with a stream as without. | SES-EVT-001 |

## 6. Application

| Id | Requirement | Verified by |
|---|---|---|
| REQ-APP-01 | The command line has the documented options and defaults, and refuses what it cannot honour. | APP-OPT-001, APP-OPT-002, APP-OPT-003, cli.unknown_option |
| REQ-APP-02 | The application records a session and replays the recording, and prints the origin of the data with its summary. | cli.record, cli.replay |
| REQ-APP-03 | The workbench gives each step as 8-bit images that are the rounded intensities of the frames, with an error image that is the amplified absolute difference. | APP-BENCH-001, APP-BENCH-002 |
| REQ-APP-04 | A restart goes back to the first frame with the chosen model. | APP-BENCH-003 |
| REQ-APP-05 | A workbench on a source that cannot be opened is refused with the source's error. | APP-BENCH-004 |
| REQ-APP-06 | The interface shows the origin of the data and that the workshop is not a medical device, on every screen. | - (no automated test: checked by hand, see the usability file) |
| REQ-APP-07 | The interface listens on the loopback address only. | - (property of the pinned WebFront default; no test here) |
| REQ-APP-08 | A simulated robot is an output of a session: with the simulated source, `--robot` has a simulated arm hold the probe over tissue that drifts, guided by the frame the model predicts, by the frame just acquired or by nothing. The summary names what simulates the arm, says that nothing real is moved, and gives how far the cavity was from the centre of the frames. A build without MuJoCo says why it has no arm. | APP-ENGINE-008, cli.robot |
| REQ-APP-16 | With the simulated source, `--model shift` runs persistence told how far the probe moved, by a sweep or by the arm. | APP-ENGINE-008, cli.shift |
| REQ-APP-09 | `worldbolt --probe` prints the inventory of the machine, with each accelerator and the views that show it, and the links measured on it, and with a file the storage of that file. A size that was not measured, and a link that cannot be measured, are reported as unknown with the reason. | cli.probe, cli.probe_read, APP-PROBE-001, APP-PROBE-002, APP-PROBE-004 |
| REQ-APP-10 | A file with no block device behind it is not measured as storage. | APP-PROBE-003 |
| REQ-APP-11 | The interface offers the learned model only when the workshop was given its weights, under a label that names them and the engine. | APP-BENCH-005 |
| REQ-APP-13 | The source the command line names is the one opened, with the modality, origin and window given for a volume, the origin and window given for DICOM images, and the size, seed and sweep of the probe given for the simulated source. | APP-ENGINE-002 |
| REQ-APP-12 | The backend that computes a learned model is the one asked for; the reference is always available, and a backend the machine cannot run is refused with the reason. The Vulkan backend computes on the accelerator named by its number in the probe, or on the first card a Vulkan driver shows, the processor's own adapter coming last. Left to the workshop, the backend is the one on which a step of the model was measured to be the fastest when the workshop started, among the reference, AVX2 and Vulkan on each accelerator a driver shows; the summary names each candidate with its time. The summary states the backend and the time to predict a step. | APP-ENGINE-001, APP-ENGINE-003, APP-ENGINE-005, cli.learned, cli.learned_reference, cli.learned_vulkan |
| REQ-APP-14 | The weights of a learned model come through the read lane the command line names, the mapping unless told otherwise; the summary says the lane, the size and the time of the reading. A lane the file system refuses is refused, and the mapping is not taken in its place. | APP-ENGINE-007, cli.learned, cli.learned_direct |
| REQ-APP-15 | With a file, the probe reads its start once through each lane, prints the throughput of each or the reason it is unknown, says that the mapping reads through the page cache, and compares what the direct lane brings with what the mapping brings. | APP-PROBE-005, cli.probe_read |
| REQ-APP-17 | `worldbolt --weights-info FILE` prints what a safetensors file holds, from its header alone: its size, its tensors by element type, what the engine reads of them, its metadata and its first tensors. A file that cannot be opened or is not weights is refused with the reason. | APP-PROBE-006, cli.weights_info |
| REQ-APP-18 | The tool for weights published by others inspects a safetensors file (its tensors, their types, its digest) and lists its catalogue without a network, and refuses a file that is not one. Its searches and its downloads need the network and are not run by the tests. | cli.weights_tool_inspect, cli.weights_tool_catalogue, cli.weights_tool_refusal |
| REQ-APP-19 | `worldbolt --events` adds to the summary of a run what the engine published during it: for each executor what it moved and computed, the mean time of each part of a step, and what each memory domain holds at the end with the most it held. What was done to prepare the run, the weights placed and the steps measured to choose a backend, is not counted as the run's. It is refused with `--ui`. | APP-ENGINE-009, cli.events |
| REQ-APP-20 | `worldbolt --view` runs the session at the rate of its source and shows it in a native window until the window is closed, or for the seconds `--close-after` gives; `--beside` lays the page beside the scene, `--detach-source` opens a second window for the source. The session stops at its last frame and stays shown. The summary of the run is printed when the window is gone, with what the engine published. With `--weights`, the window offers the learned model whatever model the session starts with. These options are refused without `--view`, and `--view` with `--ui`; a build without the window says so. | APP-OPT-002, APP-OPT-003; the window by hand |
| REQ-APP-21 | A session a window shows runs beat by beat: a beat is one step while it runs, nothing while it is paused unless one step was asked, and nothing once its frames are run, its source ended or a step failed, which is told once and kept as the reason it stopped. It keeps the error of each of its last 300 steps scored. | APP-COND-001 |
| REQ-APP-22 | A session a window shows is started again from its first frame, with the same model or with another the session offers: the reference predictors, the learned one when weights were given, shifted persistence when the source says how far a pixel is. Its figures start again, it stays paused if it was, and how many times it was started is kept. A learned model is prepared once: started again, it is made from the same weights on the same backend, which goes on drawing. A restart that cannot be made leaves the session as it was and gives its reason; a session that is being recorded is not started again. | APP-COND-002 |
| REQ-APP-23 | Where the panels of a window were left is kept as one line for each kind of window, in `worldbolt/window-places` of the user's configuration, and given back at the next run. What is not one printable line of at most 4,096 characters is refused and changes nothing; a file that is missing, or that holds something else, is as if nothing had been kept. | APP-PLACES-001 |

## 7. Compute engine: inventory, links and tensors

The first parts of the engine of ADR-006 and ADR-012. The engine computes nothing yet: the planned
requirements on operations, backends, plans and read lanes are REQ-MOD-05 to REQ-MOD-12.

| Id | Requirement | Verified by |
|---|---|---|
| REQ-CMP-01 | The vector units reported for a processor are those it has and whose registers the system saves, each with its limits, narrowest first. | CMP-VEC-001, CMP-VEC-002, CMP-VEC-003 |
| REQ-CMP-02 | The host is the first memory domain of an inventory. An integrated or software adapter draws from it; a discrete card has a domain of its own and does not lose it because an integrated adapter is present. | CMP-CAT-001, CMP-CAT-006, CMP-CAT-007 |
| REQ-CMP-03 | A memory size that no view gives stays unknown, for the accelerator and for its domain. | CMP-CAT-008 |
| REQ-CMP-04 | A link measure keeps the median and the 95th percentile of the times of its passes, and refuses a measure with no pass or with an impossible time. | CMP-LINK-001, CMP-LINK-002 |
| REQ-CMP-05 | The copy probe measures the sizes that fit its memory budget and leaves the others absent, compares the bytes that arrived with those that left, and counts parallel copies together. | CMP-LINK-003 |
| REQ-CMP-06 | The read probe only reads. It measures whole blocks, within the file, read directly; a file system that refuses direct reads is reported, not read through the cache. | CMP-LINK-004, CMP-LINK-005 |
| REQ-CMP-07 | What the host reports of its processor, its memory and the storage of a file is coherent, and a value the machine does not give is absent. | CMP-HOST-001, CMP-HOST-002 |
| REQ-CMP-08 | A tensor knows its shape, its element type and the memory domain that holds it; it starts as zeros; a shape that cannot be honoured is refused. Its elements are in host memory, where the program reads them, or held by the executor that computes on them: then they cannot be read directly, whatever the domain, and its copies share them. A tensor of another domain is made by the executor that computes there and by nothing else. | CMP-TENSOR-001, CMP-TENSOR-002, CMP-TENSOR-003, CMP-TENSOR-004, CMP-TENSOR-005 |
| REQ-CMP-09 | The view made from a Vulkan driver's facts counts as the adapter's memory only the heaps the driver marks as the adapter's own, gives no memory to a software adapter, and gives an available memory only when the driver gives a budget for each of those heaps. | CMP-VK-001, CMP-VK-002 |
| REQ-CMP-10 | Vulkan drivers are asked at run time. A build without Vulkan support, a machine without a loader and a loader without a driver each give a reason or an empty list, never a failure to start. | CMP-VK-003 |
| REQ-CMP-11 | Transfers between host memory and an adapter are measured in both directions, and what comes back is compared with what was sent. | CMP-VK-003 |
| REQ-CMP-12 | The kernel's views of display adapters each carry the bus address of the card and the driver that holds it. | CMP-HOST-003 |
| REQ-CMP-13 | The digest that identifies a file is its SHA-256. | CMP-SHA-001 |
| REQ-CMP-14 | A safetensors file gives its tensors by name with their shapes and values, its metadata, and its digest. | CMP-ST-001 |
| REQ-CMP-15 | The reference backend defines each operation a model of the workshop uses: linear layer, Gaussian error linear unit, sum, concatenation of columns, mean of rows, repetition of a row, clamp. It sums without the loss of a 32-bit accumulation, and refuses operands that do not fit. | CMP-OP-001, CMP-OP-002, CMP-OP-003, CMP-OP-004 |
| REQ-CMP-16 | A brick reads its weights by name, checks that they fit, and computes through the backend it is given. | CMP-BRICK-001 |
| REQ-CMP-17 | The AVX2 backend exists only on a processor that has the unit with fused multiply-add and under a system that saves its registers. | CMP-AVX-001 |
| REQ-CMP-18 | A backend computes only on tensors that were placed on it or that it produced. A backend that computes in host memory places and fetches a readable tensor as it is; a tensor that was not placed, and one another executor holds, are refused. A backend on an adapter refuses operands that do not fit with the errors of the reference. | CMP-VKB-002 |
| REQ-CMP-19 | The Vulkan backend is opened at run time on an adapter a Vulkan driver shows, and names the adapter and its driver. A build without the Vulkan headers, without a shader compiler or with Vulkan switched off, a machine without a loader and an adapter that cannot compute each give a reason, not a failure. | CMP-VKB-001, CMP-VKB-002, cli.learned_vulkan |
| REQ-CMP-20 | The operations asked of the Vulkan backend between two fetches reach the adapter as one batch; a chain longer than one batch holds is still computed; what was placed and fetched is counted; a tensor keeps its adapter open after its backend is gone. A step of the patch predictor is one batch: two frames placed, one fetched. | CMP-VKB-003, MOD-LEARNED-006 |
| REQ-CMP-21 | The program of a model, what it asks of a backend when it is assembled and at each step, is recorded by a backend that computes nothing: each operation with the shapes of its operands and of its result, and the bytes placed, fetched and produced. What the reference refuses is refused and not recorded. | CMP-PLAN-001, APP-ENGINE-004 |
| REQ-CMP-22 | A plan puts a program on one executor and says what each memory domain keeps, each allocation counted once, and what moves at each step over which measured link. On the processor nothing moves; a card keeps weights and results in its own memory; an adapter that draws from host memory keeps them there and is reached by copies in host memory. A size that was not measured relies on the nearest measure, which the plan names. | CMP-PLAN-002 |
| REQ-CMP-23 | A plan has a text, and an identity that is the same for the same program on the same executor whatever memory was available, and differs for another program or another executor. | CMP-PLAN-004 |
| REQ-CMP-24 | Among several plans, the one preferred has the lowest median of the measured time of a whole step. A plan that was refused, or whose step was not measured, is never chosen, and when none can be the reasons are given. | CMP-PLAN-005, APP-ENGINE-005 |
| REQ-CMP-25 | The time of a step is measured on the model itself: one step that is not counted, then several that are, within a time budget; a first step slower than a given bound ends the measure and is reported as such; a step that fails is not a measure. | APP-ENGINE-006 |
| REQ-CMP-26 | A reader that brings a range of a file through a lane, by several requests pending at a time, gives the bytes in the order of the file whatever the order of the completions. When a read fails, arrives short of what the file holds or is refused, it asks for no other, waits for every request it made, and gives the first error: nothing is pending when it returns. | CMP-LANE-003 |
| REQ-CMP-27 | A weights file gives the same tensors, metadata and digest whichever lane brings it. | CMP-LANE-004, APP-ENGINE-007 |
| REQ-CMP-28 | Tensors stored as 16-bit floats, IEEE half precision or truncated 32-bit floats, are read as 32-bit floats of exactly the same values: each of the 65,536 halves widens to the value its bits define. | CMP-ST-003 |
| REQ-CMP-29 | A weights file is described from its header alone, read through a lane: every tensor with its name, its element type as the file names it, its shape and its size, whether the engine reads it or not, and the metadata. A header that does not fit the file is refused as when reading. | CMP-ST-004 |
| REQ-CMP-30 | The Vulkan backend draws a matrix it holds as an opaque grey image of a size asked, on the adapter: a value of 0 or less is black, 1 or more is white, the matrix keeps its proportions in the middle of the image and what it does not cover is black. It gives the image as pixels in host memory, or hands it over as a DMA-BUF in a format the adapter exports, with no byte brought back; an image handed over is not drawn again until it is released, at most eight are out at a time, and a driver that cannot export gives a reason. A matrix that was not placed, a tensor that is not a matrix and an image without pixels are refused. | CMP-VKB-004 |
| REQ-CMP-31 | A Vulkan backend given a stream publishes what it does as it does it: the bytes it places and fetches, each kernel by its name, each batch with the kernels handed over in it and the time waited for it, each image handed over, and the memory it takes and gives back, on the adapter and in host memory. The replay of what it published is its counters, and once the backend and its tensors are gone nothing is held. Without a stream it publishes nothing. | CMP-EVT-001 |
| REQ-CMP-32 | A backend that computes in host memory is watched without knowing it: the watched backend gives what the backend gives, and publishes each operation that succeeded as a kernel, by its name, with the elements of its result and the time it took. What is refused, and placing or fetching, which move nothing, publish nothing. | CMP-EVT-002 |
| REQ-CMP-33 | The Vulkan backend draws a scene: a ground of one colour, then tiles, each an image in a rectangle, from tensors it holds. A tensor holds its image row by row, or patch by patch as a model that works on patches holds a frame. An image keeps its proportions in its rectangle, and what it does not cover stays the ground. A tile can show the distance between two images of the same size, pixel by pixel, times a gain. The scene is given as pixels in host memory or handed over as an image with no byte brought back. A tile outside the scene, without a tensor, with a tensor that was not placed or that does not hold the image it says, is refused. | CMP-VKB-005 |

## 8. Simulated robot

The arm that holds the probe of the simulated source (ADR-007). Nothing real is moved.

| Id | Requirement | Scenarios |
|---|---|---|
| REQ-ROB-01 | A scripted probe tells how far it moved between two frames: the pose at a frame less the pose at the one before, and nothing before the first. | ROB-ACT-001 |
| REQ-ROB-02 | The cavity is found in a frame as the centre of what is dark, in columns from the centre of the image, and a frame that holds too little that is dark gives nothing. On simulated frames it is found where the pose of the probe puts it, to a column and a half. | ROB-CAVITY-001 |
| REQ-ROB-03 | The simulated arm rests with its tip over the origin of the tissue, reaches a commanded place along its line to a tenth of a millimetre and stays on the line, takes more than a frame period to get there, refuses a command beyond its reach and keeps the one before. The same commands at the same times give the same arm. A build without MuJoCo refuses the arm with the reason. | ROB-ARM-001 |
| REQ-ROB-04 | With the arm, what the source renders depends on where the arm holds the probe and on how far the tissue has drifted. Left alone, the cavity is off centre by the drift; guided by the frames, the arm keeps it within half of that at least. The guidance is judged on the truth of the simulation, not on its own estimate. | ROB-LOOP-001 |
| REQ-ROB-05 | Over tissue that stays in place and a probe that is swept, a model told the motion of the probe predicts with a lower error than persistence, and told nothing it is persistence. | ROB-ACT-002 |

## 9. Native application

The main objective of the workshop (ADR-017). **Most of this section does not exist yet**: a
requirement marked *planned* is one the application will be built against, written before it so
that it can be argued with; one marked *partly built* says what is. What a window shows is checked
by scenarios up to the image the card draws; the window itself is opened and looked at by hand.
Each requirement gains its scenarios when the part it describes is built ([roadmap](../../../docs/roadmap.md), track A).

| Id | Requirement | Scenarios |
|---|---|---|
| REQ-UI-01 | A session is shown in a window as its observed frame, the frame predicted for it and their difference, drawn on a card. A prediction computed on that card is drawn from where it was computed: drawing brings no frame back to host memory, and the only time a prediction crosses to it is for the session to score it. A frame that is elsewhere, each observed frame and a prediction computed by the processor, crosses once to the card. The scene is the frames of the session within one grey level. Where the window cannot import the card's image, the application says so and copies. | APP-SHOWN-001, APP-SHOWN-002 for the scene; the window by hand (ADR-017) |
| REQ-UI-02 | *Planned.* Every figure a view draws is a measure of the engine, with what it was measured on and when; what was not measured is drawn as unknown; what is drawn for the eye says what was done to make it. | - (ADR-017) |
| REQ-UI-03 | *Partly built.* Panels are translucent, and are moved, resized and hidden over the scene; where no panel is, the pointer goes to the scene. A display that cannot lay the page over the scene lays it beside, and says why. *Built:* three panels, each moved by its heading, resized by its corner and folded, brought above the others when it is moved and kept whole in the window when it is unfolded; where they were left is kept from one run to the next (REQ-APP-23); the page beside the scene, with its reason, when the display does not qualify or when asked. *Not built:* the pointer going to the scene, since nothing in the scene answers it yet. | APP-PLACES-001 for what is kept; the panels by hand, with real pointer events in a GNOME Shell without a screen (ADR-017) |
| REQ-UI-04 | *Partly built.* A panel can be detached into a window of its own when, and only when, it stands for a device of the experiment, a source or a sink; the scene keeps the link drawn between the machine and the detached device. *Built:* a second window that shows the source alone, opened from the command line. *Not built:* detaching from the interface, a sink, the link drawn in the scene. | APP-SHOWN-001 for the view of the source; the window by hand (ADR-017) |
| REQ-UI-05 | *Planned.* The machine is shown as its parts, a processor, host memory, storage, each card, and the links between them with their measured throughputs and their limits, with where a model is computed and what moves while it is. | - (ADR-017) |
| REQ-UI-06 | *Planned.* The latents of a model are shown, a frame's and a run's, with the correspondence between a place in the image and a point of the latent space in both directions. | - (ADR-017) |
| REQ-UI-07 | *Planned.* An experiment is a graph of sources, models, sinks and hardware that the user builds; it is data, and run again from its file it gives the same plan and the same figures. | - (ADR-017) |
| REQ-UI-08 | The statement of status and the origin of the data are on every window, detached ones included: in its title and in its page. | by hand (ADR-017) |
| REQ-UI-09 | The window lets the user do what the browser page does: pause the session and run it again, run one step of a paused session, start it again from its first frame, choose its model among those the session offers; and it draws the error of each of the last steps over time. A control is described by the scene and acted on by the scene: the page shows it and sends back which was used, and only the view the program mounted is listened to. The points of a chart are scaled by the scene, with what its top is worth in words. What cannot be done is answered with its reason, shown in the panel. | APP-COND-001, APP-COND-002 for what the controls do; the window by hand, with real pointer and key events in a GNOME Shell without a screen (ADR-017) |
