# ADR-019: Sequences of acquired images enter through MetaImage, read by the workshop's own reader

## Status
Accepted (2026-12-25) by the author of the workshop. It was proposed the same day, with the
reader implemented and tried on files built in scenarios; no published set was read with it then.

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
1. **The workshop reads MetaImage with its own reader**, in C++, with no library: elements that
   follow the header in the same file, of one channel, as integers of 8, 16 or 32
   bits or floats of 32 or 64 bits, in either byte order. Two dimensions are one frame; three, one
   frame for each plane along the last, in the order they are stored.
2. **What it does not read, it refuses with the reason**: elements in another file, several
   channels, elements as text, other dimensions, other element types.
3. **It keeps the lines it needs to show pixels, and ignores every other line of the header.**
   Nothing of them is shown, recorded or logged.
4. **The pose of the probe that a tracked sequence states for each frame is not read**, and no
   action is made of it. It is the next thing this reader is for (roadmap, D3), and it needs its
   own care: a pose in the frame of a tracker is not the displacement along the surface that the
   workshop calls an action (ADR-007). *(Changed on 2026-12-26: point 9.)*
5. **Nothing is stated of what a column covers.** The format gives the spacing of the elements
   and no unit for it; by convention it is millimetres, and a convention is not what the file
   says. A stream from this reader states no metres per column.
6. **The file is untrusted**: the header is read up to a megabyte and has to be text; sizes are
   bounded before anything is allocated; a file shorter than the frames it declares is refused.
7. **Values are shown between the smallest and the largest of the file**, or in a window the user
   gives, as for a NIfTI volume. The file does not say when its frames were taken: no rate is
   stated, and a frame has the time of its rank.
8. *(added on 2026-12-26)* **Compressed elements are read, by a decoder of the workshop's own.** They
   are one stream in the zlib format (RFC 1950 and 1951) for all the frames. Until this day they were
   refused, and zlib was to be linked once a set needed it: the decoder is a few hundred lines that
   can be read, and spares a runtime dependency its place in the SOUP list. It only reads. It holds
   the last 32 KiB that came out and a part of the file, never the whole. The file is read once
   whole when it is opened, so that a damaged one is refused there and not in the middle of a
   session; a header that declares more than the format could draw from the bytes that are there is
   refused before anything is held for it. The gzip format is refused with its name.
9. *(added on 2026-12-26, in place of point 4)* **The poses of a tracked sequence are read when the
   calibration of its probe is given**, and ignored otherwise. A calibration says which tool the
   tracker follows on the probe, where a pixel of the stored image is in the frame of that tool, in
   millimetres, and how long after a frame its pose was taken. No file says it: whoever published
   the set does. The action of a frame is then how far the centre of the image went since the frame
   before, *along the rows of the image*: one number, which is what the workshop calls an action. What the
   probe went in depth and out of the plane of the image is not told to a model, and its mean is
   given beside it, since a probe moved by hand does both. Turns are not told at all. A column
   covers what the calibration says, and a frame has the time the file states. Between two poses the tool
   goes straight and turns evenly, and the image is placed on it after. A frame whose pose
   was not taken, at an end of the sequence, is not given. A tracker loses its tool now and then
   (four frames of 219, on one of fourteen published sequences): what the probe did meanwhile is
   not made up between two poses, and the longest stretch that was followed is given alone. A
   sequence with none, or with a pose turned by 60 degrees or more from the one before, is refused.

## Alternatives Considered
- **ITK, or another library that reads the format whole**: a large runtime dependency for a format
  whose uncompressed form is a few lines of text and an array.
- **Linking zlib to read compressed files**: a runtime dependency to identify, follow and answer
  for, where reading alone is a few hundred lines (point 8).
- **A converter outside the workshop, in Python**: the workshop avoids Python dependencies, and a
  converter would be one more thing between a set and what is measured on it.

## Consequences
- A sequence of acquired images distributed as a `.mha` file, compressed or not, is a source like any
  other: the reference predictors and the learned ones are measured on it with no other step.
- A set distributed as `.mhd` with a raw file is not read: it has to be rewritten
  by another tool first, and that tool is then part of where the data came from.
- A model told the motion of the probe can be told it on a tracked sequence whose probe is
  calibrated, and is told nothing on any other.
- What is told is one direction of three, and no turn: on a probe moved by hand, the rest of what
  changes the image is not said.

## Verification
`sources_spec`: SRC-MHA-001 (frames, byte orders, a window, what the stream says), SRC-MHA-002
(every element type), SRC-MHA-003 (what is refused, with the reason), SRC-MHA-004 (compressed
files), SRC-MHA-005 and SRC-MHA-006 (the poses of a tracked sequence: probes turned three ways that
move at a known speed, and a tracker that lost them or is not to be believed), SRC-MHA-007 (a part of each image), SRC-INFLATE-001 and SRC-INFLATE-002 (the decoder: streams made by zlib, and damaged ones). Every file is built in the
scenarios, byte by byte: no file of real data is used or needed. `app_spec`: a run on such a file
(APP-MHA-001). Two sequences of a published set were read with it on 2026-12-26 (ADR-020, Verification): both
are compressed, and their header holds a pose for each frame, which was ignored that day.

**Which way a published calibration goes was measured, not assumed.** The set of those two sequences
(Zenodo 7740734) publishes a calibration "from image coordinate system to tracking tool coordinate
system" and a delay of 0.2 s, and does not say which of its two image axes is a column. By hand, on
2026-12-26, each frame was matched with the next by the shift across that aligns them best, and that shift was
compared with the travel each axis gives, for delays from -0.3 to 0.3 s. Along its second axis the
correlation is -0.81 and -0.88 on the two sequences, highest at 0.2 s on both; along its first
it is never beyond -0.44. The second axis is the columns, and the pose is that of 0.2 s after.

Tried once by hand, outside the scenarios, on 2026-12-26, against zlib 1.3.2: 400
files compressed at four levels, with five strategies and two sizes of window and of memory, from
five kinds of content, each gave the same recording as the same file uncompressed; of 1,500 files
damaged at random, one was unharmed and the others were refused. A file of 105 MB of elements in
70 MB took 1.2 s to open and give its first frame, for 0.3 s uncompressed, on the development
machine.
