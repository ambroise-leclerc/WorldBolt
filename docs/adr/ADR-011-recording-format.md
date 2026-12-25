# ADR-011: The recording file format

## Status
Accepted (2026-12-23). Amended on 2026-12-24: version 2 of the format, which keeps what a column
covers and the action that led to each frame (points 1, 3, 4 and 6). Amended on 2026-12-25: version
3, which keeps the terms of the data (points 1 and 7).

## Context
A prerecorded stream is one of the sources the workshop must offer, and a way to run the same
frames through several models. The workshop needs a file it can write while a session runs and
read back exactly. Standard medical formats (DICOM, NIfTI) are what a *real* source will read;
they are not a convenient container for the workshop's own streams of normalised frames, and
writing files that look like clinical objects for synthetic data would invite the confusion
ADR-010 exists to prevent.

## Medical Device Considerations
- **IEC 81001-5-1.** A recording is an input file and is treated as untrusted. The reader bounds
  every size it reads before allocating and distinguishes a file cut short from the end of a
  stream.
- **ISO 14971.** A reader that silently stopped at a damaged frame would give figures on fewer
  frames than the user thinks (hazard H-06).
- **Data protection.** The format has no field for patient identity. It stores the origin of the
  data (ADR-010). A recording of real data is as sensitive as its source.

## Decision
1. The format is `.wbrec`. What the workshop writes is version 2, identified by the eight bytes
   `WBREC002`, or version 3, `WBREC003`, for data that comes with terms (point 7); version 1,
   `WBREC001`, is still read. The layouts are documented at the top of
   `src/recording/Recording.cppm`.
2. Every integer is **little-endian** and every real an IEEE 754 value, written byte by byte: the
   file does not depend on the machine that wrote it.
3. The header holds the geometry, the modality, the origin, the frame rate, what one column covers
   across in metres (0 when the stream does not say) and the name of the stream. Each frame holds
   its sequence number, its time, the action that led to it and its intensities as 32-bit floats,
   uncompressed.
4. **The reader refuses** a wrong signature, a side outside 1 to 8192, an unknown modality, an
   origin of `Replayed` or beyond, a flag the version does not know, a frame rate or a width of a
   column that is not a finite non-negative number, a name longer than 256 bytes, and an action
   that is not a finite number. **A frame cut short is a `Format` error**, not an end of stream.
5. A change of layout takes a new signature. Version 1 files stay readable.
6. **A recording says whether it knows what was done.** An action is what a model may be told
   before it predicts (ADR-007): how far the probe was moved along the surface since the frame
   before. A flag of the header says whether the frames carry actions. A recording made by a
   session that was told nothing does not set it, and a reader gives no action for it: an unknown
   action is not written as a probe that stayed still, which the zero of a frame would otherwise
   mean. A model told nothing and a model told zero are not the same experiment (hazard H-45).
7. **A recording keeps the terms of its data** (ADR-022): its licence, what that limits, the set
   that imposes it and the day it was read, after the name of the stream. A file that holds them
   is of version 3, so that a program that does not know them refuses the file rather than leave
   them out without a word. A stream that states none is written as version 2, as before.

## Alternatives Considered
- **DICOM multi-frame or NIfTI.** Right for exchange with clinical tools, and they need a library
  (a SOUP item) and carry patient-level metadata the workshop does not want to invent.
- **HDF5 or a video container.** General and compressed; a dependency for what is today 100 lines.
  Lossy video compression would change the figures.
- **Raw frames with a side file.** Two files that can be separated.

## Consequences
### Positive
- A replay gives the same figures as the live run, bit for bit (checked by `session_spec`), and
  since version 2 for a model that is told the motion of the probe too (`app_spec`).
- Recordings are what a training reads: with the action of each frame in them, a model can be
  trained to use it (roadmap, T3).
- No dependency.

### Negative
- Large files: 120 frames at 128 x 128 are 7.9 MB. No compression and no index for seeking.
- Three versions to read. A recording of version 1 cannot be given actions afterwards.
- An action is one number. Another kind of action will take another version.
- One channel, 2D, one stream per file.

### Risks
- The format is used beyond the workshop and becomes hard to change. The signature carries the
  version for that reason.

## Verification
`recording_spec` checks a round trip bit for bit, with and without actions, the documented bytes
of a small file, a file of version 1 written byte by byte, and each refusal listed in point 4.
`session_spec` checks that the action of a step reaches a recording, and `app_spec` that a
replayed recording tells its actions again.
