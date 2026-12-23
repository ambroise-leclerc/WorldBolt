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
| REQ-SRC-08 | *Planned.* A source reads real data from standard medical formats. | - (ADR-005) |
| REQ-SRC-09 | *Planned.* A source renders frames from a physical simulation of the imaging chain. | - (ADR-007) |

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
| REQ-MOD-05 | *Planned.* A learned model runs behind the same interface and is identified by the digest of its weights file. | - (ADR-006) |
| REQ-MOD-06 | *Planned.* Each operation of the compute engine has a reference implementation, and every other backend and precision agrees with it within the tolerance stated for that operation. | - (ADR-006) |
| REQ-MOD-07 | *Planned.* A result computed by the engine states the backend and the precision it was computed with. | - (ADR-006) |
| REQ-MOD-08 | *Planned.* A weights file is read as untrusted input: every size is bounded before it is used. | - (ADR-006) |
| REQ-MOD-09 | *Planned.* The inventory counts a card once however many drivers show it, never adds up the memories its views announce, and never uses together two views it cannot tell apart. | - (ADR-012) |
| REQ-MOD-10 | *Planned.* A plan that exceeds a memory domain or relies on a link that was not measured is refused with the reason. | - (ADR-012) |
| REQ-MOD-11 | *Planned.* Every read lane gives the bytes of the reference lane and exactly one completion per request. | - (ADR-012) |
| REQ-MOD-12 | *Planned.* A result computed by the engine names the plan it was computed with. | - (ADR-012) |

## 5. Sessions and measures

| Id | Requirement | Verified by |
|---|---|---|
| REQ-SES-01 | Within a step the model predicts, the sinks receive the observed frame with that prediction, then the model observes the frame. Sinks are finished exactly once. | SES-ORDER-001 |
| REQ-SES-02 | A run stops after the asked number of steps and leaves the session open; a finished session runs no more steps. | SES-RUN-001 |
| REQ-SES-03 | A failure of the source stops the session with that error and is not taken for the end of the stream. | SES-ERROR-001 |
| REQ-SES-04 | The measured error is the mean, over the scored steps, of the mean squared error of each step; the worst and the last step are kept. | SES-METRICS-001, SES-METRICS-002 |
| REQ-SES-05 | A recorded session replays to the same figures. | SES-REPLAY-001 |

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
| REQ-APP-08 | *Planned.* A simulated robot is an output of a session. | - (ADR-007) |
