# ADR-011: The recording file format

## Status
Accepted (2026-12-23)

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
1. The format is `.wbrec`, version 1, identified by the eight bytes `WBREC001`. Its layout is
   documented at the top of `src/recording/Recording.cppm`.
2. Every integer is **little-endian** and every real an IEEE 754 value, written byte by byte: the
   file does not depend on the machine that wrote it.
3. The header holds the geometry, the modality, the origin, the frame rate and the name of the
   stream. Each frame holds its sequence number, its time and its intensities as 32-bit floats,
   uncompressed.
4. **The reader refuses** a wrong signature, a side outside 1 to 8192, an unknown modality, an
   origin of `Replayed` or beyond, a frame rate that is not a finite non-negative number, and a
   name longer than 256 bytes. **A frame cut short is a `Format` error**, not an end of stream.
5. A change of layout takes a new signature. Version 1 files stay readable.

## Alternatives Considered
- **DICOM multi-frame or NIfTI.** Right for exchange with clinical tools, and they need a library
  (a SOUP item) and carry patient-level metadata the workshop does not want to invent.
- **HDF5 or a video container.** General and compressed; a dependency for what is today 100 lines.
  Lossy video compression would change the figures.
- **Raw frames with a side file.** Two files that can be separated.

## Consequences
### Positive
- A replay gives the same figures as the live run, bit for bit (checked by `session_spec`).
- No dependency.

### Negative
- Large files: 120 frames at 128 x 128 are 7.9 MB. No compression and no index for seeking.
- One channel, 2D, one stream per file.

### Risks
- The format is used beyond the workshop and becomes hard to change. The signature carries the
  version for that reason.

## Verification
`recording_spec` checks a round trip bit for bit, the documented bytes of a small file, and each
refusal listed in point 4.
