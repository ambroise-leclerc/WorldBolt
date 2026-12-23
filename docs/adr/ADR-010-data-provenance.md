# ADR-010: Every stream states where its data comes from

## Status
Accepted (2026-12-23)

## Context
The workshop mixes data of very different standing: a procedural test pattern, the output of a
physical simulation, an acquisition from a device or a clinical dataset, and recordings of any of
these. On screen they can look alike. Two confusions matter: taking a synthetic image for a
clinical one, and losing track of the fact that a recording holds real data. The editorial by
Frangi, Tsaftaris and Prince in the bibliography separates mechanistic *simulation* from
data-driven *synthesis*; the workshop keeps the distinction.

## Medical Device Considerations
- **ISO 14971.** Misidentified data is a hazard of its own (hazards H-01 and H-05): a figure
  measured on a test pattern says nothing of a clinical image.
- **Data protection.** Real data may be personal data concerning health. A recording of real data
  is still real data, and must be recognisable as such by whoever handles the file.
- **IEC 62366-1.** The origin of the data is information the user must always see. It is a
  requirement on the interface (usability file).

## Decision
1. A stream description carries two values of the same enumeration:
   **`provenance`**, how the frames reach the workshop now (`Synthetic`, `Real`, `Simulated`,
   `Replayed`), and **`origin`**, what the data was when it was first produced (`Synthetic`,
   `Real` or `Simulated`, never `Replayed`).
2. A source sets both. For a live source they are equal. **A replay keeps the origin of what was
   recorded**; a recording stores the origin, not the provenance, and refuses to be written with
   an origin of `Replayed`.
3. The numeric values of the enumeration are part of the recording format (ADR-011): entries are
   appended, never renumbered.
4. The interface shows the origin on every screen, with a distinct notice for synthetic, simulated
   and real data. The command line prints it with every summary.
5. `Synthetic` means computed by a procedure with no physical model. `Simulated` means produced by
   a model of the physics of the imaging chain. A generative model's output is `Synthetic`.

## Alternatives Considered
- **One value.** A replay of real data would be labelled `Replayed` and its nature lost.
- **A free-text label.** Cannot be checked or acted on by the interface.
- **Provenance on every frame.** A stream does not change origin; one value per stream is enough
  and cannot disagree with itself.

## Consequences
### Positive
- The label follows the data through a recording and back.
- The interface can refuse or warn by origin, for instance when a sink that exports images is
  added.

### Negative
- The origin is a declaration by the source. Nothing proves that a file declared synthetic is.

### Risks
- A source for real data that mislabels its stream. Such a source must be reviewed against this
  record when it is written.

## Verification
`recording_spec` checks that the origin is written, read back, and that `Replayed` is refused as an
origin in both directions. `sources_spec` checks that a replay of synthetic data is `Replayed` with
origin `Synthetic`. `cli.replay` checks the printed line.
