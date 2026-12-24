# Risk management file

> ISO 14971:2019, and IEC 62304 §7. Scope: see [`../../README.md`](../../README.md). Version
> described: 0.1.0.
>
> WorldBolt has no clinical use, so no sequence of events here ends in harm to a patient through
> the software's intended use. The analysis is therefore about **foreseeable misuse** and about
> **wrong conclusions drawn from the workshop**, which are the ways a research tool contributes to
> harm, later and through other people's decisions. It is kept as a device's would be, so that it
> can grow when the software does.

## 1. Plan

- **Scope.** The workshop as described in the SAD, used for research, teaching and demonstration.
- **Responsibility.** The author of the repository. There is no independent reviewer: this is a
  gap of the whole file.
- **Acceptability.** With no clinical use there is no patient harm to grade, so the usual
  severity-probability matrix would be invented numbers. Each hazard is instead given a control
  and a statement of what remains. A manufacturer who reuses a part must redo the analysis with
  their own criteria.
- **Review.** At each change that the rules of the file's README list, and before each release.

## 2. Intended use and foreseeable misuse

- **Intended use.** Experimenting with predictive models on image streams, comparing them, and
  demonstrating them. Users: engineers and researchers.
- **Foreseeable misuse.** Running the workshop on a patient's images and letting what it shows
  weigh on a decision about that patient. Presenting a figure measured on a test pattern as
  evidence about clinical performance. Reusing a module in a device without re-analysis.

## 3. Hazards, controls and what remains

| Id | Hazardous situation | Cause | Control | Verified by | What remains |
|---|---|---|---|---|---|
| H-01 | The workshop's output informs a decision about a patient. | Misuse: it looks like a clinical tool, or its results are taken as validated. | Statement of status in the README, the interface (every screen) and the command line's documentation (ADR-009). No function addresses a patient: no identity, no report, no export in a clinical format. | REQ-APP-06 (by hand) | A notice does not stop a determined user. Accepted for a research tool; it is the reason the workshop must never gain patient-level features without a new analysis. |
| H-02 | A model is credited with a performance it does not have, because it was scored on frames it had already seen. | Leakage: observation before scoring. | The session fixes the order of a step (ADR-005). | SES-ORDER-001 | A model implementation could cheat through another channel (a source it holds a reference to). By review. |
| H-03 | A figure is taken as good when a trivial predictor does as well. | No point of comparison. | Persistence and linear extrapolation are part of the workshop and are shown beside any model (ADR-005). | MOD-PERSIST-001, MOD-LINEAR-001, SES-METRICS-002 | Mean squared error and PSNR do not measure clinical relevance; a model can beat persistence and be useless. Task-level measures are not there yet. |
| H-04 | The interface shows something other than what the experiment computed. | The page computes its own figures, or the bridge's fields are misordered. | The page displays what the workbench gives it (ADR-004); the workbench's output is specified against the frames. | APP-BENCH-001, APP-BENCH-002 | The page and the field order are checked by hand only. A regression there would not fail CI. |
| H-05 | Synthetic or simulated data is taken for clinical data, or a recording of real data is handled as harmless. | The images look alike; a file loses its label. | Origin and provenance carried by every stream, kept through a recording, shown on every screen (ADR-010). | REC-ROUNDTRIP-001, REC-WRITE-001, SRC-REPLAY-001, cli.replay | The origin is declared by the source, not proven. |
| H-06 | A measure is computed on fewer frames than the user believes. | A damaged recording is read as a shorter one; a source's failure is read as its end. | A cut frame is a format error; a source's failure stops the session with its error (ADR-011). | REC-REFUSE-003, SES-ERROR-001 | A recording cut exactly between two frames is indistinguishable from a complete one: the format has no frame count or checksum. |
| H-07 | The executable does not correspond to its sources. | A compiler cache returns a stale object. | The cache is optional; releases are built without it (ADR-003). | by procedure (SDP §5) | Development builds can be affected. No release has been made, so the procedure has not been exercised. |
| H-08 | A hostile recording makes the workshop allocate without bound, crash or read out of bounds. | Sizes taken from the file. | Sizes bounded before allocation; reads checked (ADR-011). | REC-REFUSE-001, REC-REFUSE-002 | No fuzzing has been run on the reader. |
| H-09 | The interface is reached by another machine or another site's page. | A port open beyond the local machine; a bridge accepted from any origin. | Loopback only; WebFront refuses a bridge from another origin (ADR-004). | REQ-APP-07 (no test) | Any local process or local user of the machine can connect: there is no authentication. |
| H-10 | A throughput is taken as a property of the machine when it was a property of one moment. | A measure disturbed by other activity, or made at rest and used for a loaded machine. | Several passes per size, with the median and the 95th percentile shown together; the bytes of every measure are verified; the output says the measure was made at rest; a size that was not measured is listed as unknown (ADR-012). | CMP-LINK-001, CMP-LINK-003, APP-PROBE-002 | Measures under load do not exist. Measures are not stored with the identity of what was measured, so nothing ties a figure to a machine or a date. |
| H-11 | A figure is reported for storage that was measured on something else. | A file system held in memory accepts direct reads; a read through the page cache measures memory. | No block device behind the file, or direct reads refused: the link is reported unknown with the reason (ADR-012). | APP-PROBE-003, CMP-LINK-004 | An assembled device (RAID, mapper), a network file system or a caching layer is measured as it appears, without saying what is underneath beyond the member names. |
| H-12 | A link is reported many times slower or faster than it is, because of how the probe moved the bytes. | A choice inside the probe: the kind of host memory read back from, a first pass that pays for page faults, a copy counted or not. | What a measure includes is written with the probe; a first pass is discarded where it pays for allocation; bytes are verified; reading back goes through memory the processor caches, after the first version measured its own slow read as the link (SDD). | CMP-VK-003 | Other such choices may remain unnoticed. A figure is trustworthy only against a second way of measuring the same thing, which does not exist yet. |

| H-13 | A hostile or damaged weights file makes the workshop crash, allocate without bound or compute with values from outside the file. | Lengths and offsets taken from the file. | The reader bounds the header, checks every offset against the data and every size against its shape, and refuses what it does not know (ADR-006). | CMP-ST-002 | The reader has not been fuzzed. The whole file is read in memory: a very large file is refused only by the lack of memory. |
| H-14 | A learned model is credited with a performance on data it was trained on, or its figures on one kind of data are read as figures on another. | No held-out data; one generator for training and evaluation. | Validation and the committed comparison use a seed kept out of training; the weights record the digests of what they were trained and validated on; what the figures do not say is written beside them (ADR-013). | MOD-LEARNED-004 | The held-out stream comes from the same generator: it has another texture and other noise, not another kind of image. Nothing is known of the model on any other data. |
| H-15 | The figures shown are not those of the model the user believes is running, or the engine does not compute what was trained. | Two weights files under one name; an engine that differs from the training framework. | Every result names the weights by their digest and the backend; the weights carry an example the engine must reproduce; committed weights are never modified (ADR-013). | MOD-LEARNED-001, cli.learned, APP-BENCH-005 | The example covers one input. |
| H-16 | A model that predicts more slowly than frames arrive is taken to keep up. | The reference backend is not optimised: about 25 ms a step for the patch predictor on the development machine, against 33 ms between frames, with no margin. | None in the software: the page asks for the next step only when the previous one is drawn, so a slow model slows the display and does not skip frames. | by design of the page | Nothing measures or shows the time of a step. It matters as soon as a model drives an action (ADR-007). |

Hazards that planned items will add, to be analysed when they arrive: two figures compared
although they were computed with different backends, precisions or plans, a low precision that
degrades a model unnoticed (ADR-006), a plan preferred on estimates that the measured step does
not confirm, and a prediction that arrives late in an action loop (ADR-012); a simulated result read as evidence of safe robot
guidance (ADR-007); personal data in a real-data source (REQ-SRC-08).

## 4. Overall residual risk

For the intended use, what remains is that the workshop can mislead its user about a model
(H-03, H-04) and that it can be misused (H-01). Both are accepted for a research tool whose status
is stated. Neither would be acceptable in a device.

## 5. Production and post-production

There is no production. Problems reported as issues are the only feedback channel; a problem that
shows a new way to be wrong or misused adds a row to section 3.
