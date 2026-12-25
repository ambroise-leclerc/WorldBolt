# ADR-019: Sequences of acquired images enter through MetaImage, read by the workshop's own reader

## Status
Accepted (2026-12-25) by the author of the workshop. It was proposed the same day, with the
reader implemented and tried on files built in scenarios; no published set was read with it yet.

## Context
The workshop reads volumes (NIfTI, ADR-014) and DICOM images (ADR-015). A world model learns from
sequences: frames that follow each other in time. Several of the public sets of ultrasound
sequences surveyed in [datasets](../datasets.md) are distributed as MetaImage files, among them
the two the roadmap names first, the gastric cine loops and the tracked freehand forearm set
(track D). None was downloaded: this is the reader the import path needs before any of them is.

MetaImage is a header of text, one `Key = Value` a line, followed by the elements, in the same
file (`.mha`) or in another (`.mhd` with a raw file). The elements may be compressed with zlib.
A sequence is a file of three dimensions. Tools that record tracked ultrasound add lines of their
own to the header: a pose of the probe for each frame, among others.

## Medical Device Considerations
A MetaImage file can hold acquired images of a person, and its header can hold any line its
writer chose to put there. The rules of ADR-014 and ADR-015 hold: never commit such a file; what
the data is, real or not, is stated by whoever gives the file (ADR-010), real unless they say
otherwise; nothing here is de-identification. The workshop is not a medical device (ADR-009), and
reading a set says nothing of what may be done with it: its licence is read by a person (roadmap,
D6).

## Decision
1. **The workshop reads MetaImage with its own reader**, in C++, with no library: uncompressed
   elements that follow the header in the same file, of one channel, as integers of 8, 16 or 32
   bits or floats of 32 or 64 bits, in either byte order. Two dimensions are one frame; three, one
   frame for each plane along the last, in the order they are stored.
2. **What it does not read, it refuses with the reason**: compressed elements, elements in another
   file, several channels, elements as text, other dimensions, other element types. No zlib is
   linked for it: a runtime dependency is weighed against what it reads, and nothing was
   downloaded yet that needs it.
3. **It keeps the lines it needs to show pixels, and ignores every other line of the header.**
   Nothing of them is shown, recorded or logged.
4. **The pose of the probe that a tracked sequence states for each frame is not read**, and no
   action is made of it. It is the next thing this reader is for (roadmap, D3), and it needs its
   own care: a pose in the frame of a tracker is not the displacement along the surface that the
   workshop calls an action (ADR-007).
5. **Nothing is stated of what a column covers.** The format gives the spacing of the elements
   and no unit for it; by convention it is millimetres, and a convention is not what the file
   says. A stream from this reader states no metres per column.
6. **The file is untrusted**: the header is read up to a megabyte and has to be text; sizes are
   bounded before anything is allocated; a file shorter than the frames it declares is refused.
7. **Values are shown between the smallest and the largest of the file**, or in a window the user
   gives, as for a NIfTI volume. The file does not say when its frames were taken: no rate is
   stated, and a frame has the time of its rank.

## Alternatives Considered
- **ITK, or another library that reads the format whole**: a large runtime dependency for a format
  whose uncompressed form is a few lines of text and an array.
- **Linking zlib to read compressed files**: postponed until a set that is wanted needs it; then a
  pinned dependency with its own entry in the SOUP list.
- **A converter outside the workshop, in Python**: the workshop avoids Python dependencies, and a
  converter would be one more thing between a set and what is measured on it.

## Consequences
- A sequence of acquired images distributed as an uncompressed `.mha` file is a source like any
  other: the reference predictors and the learned ones are measured on it with no other step.
- A set distributed compressed, or as `.mhd` with a raw file, is not read: it has to be rewritten
  by another tool first, and that tool is then part of where the data came from.
- A model told the motion of the probe is told nothing on such a sequence, since the poses are not
  read.

## Verification
`sources_spec`: SRC-MHA-001 (frames, byte orders, a window, what the stream says), SRC-MHA-002
(every element type), SRC-MHA-003 (what is refused, with the reason). Every file is built in the
scenarios, byte by byte: no file of real data is used or needed. `app_spec`: a run on such a file
(APP-MHA-001). No public set was read with it: that is epic D2.
