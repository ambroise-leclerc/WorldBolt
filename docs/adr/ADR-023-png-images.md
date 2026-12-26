# ADR-023: PNG images, read by the workshop's own decoder, greys only

## Status
Accepted (2026-12-26) by the author of the workshop.

## Context
Several of the public sets of [datasets](../datasets.md) that are not MetaImage hold single images or
sequences cut into one PNG file a frame. The workshop could not open one: a user had to convert it
first, with a program the workshop knows nothing of, and what the conversion did to the values was
lost on the way.

PNG (ISO/IEC 15948) is a list of parts, each with its length and a check, around rows of pixels
filtered one against the next and compressed in the zlib format. The workshop already reads that
format (ADR-019). What is left to write is short; what makes a PNG hard to read right is not the
decoding, it is what a pixel means: colours, opacity, a correction for the screen.

## Medical Device Considerations
An image can be of a person, and a part of the file can hold any text: a name, a date, a place. The
rules of ADR-014 and ADR-015 hold: never commit such a file; what the data is, real or not, is stated
by whoever gives it (ADR-010), real unless they say otherwise; nothing here is de-identification, and
what is written inside the picture itself, as scanners do, is part of its pixels and stays there. The
workshop is not a medical device (ADR-009).

## Decision
1. **`worldbolt.sources.png` decodes PNG itself**, over the workshop's own reader of the zlib format:
   no library is added to the list of those an analysis of the software has to cover.
2. **Greys only.** Images of one shade are read, of 1, 2, 4, 8 and 16 bits; so are images of colours or
   with a palette when every pixel is grey, which is how many programs write them. A pixel with a
   colour is refused, with its place: turning a colour into a grey is a choice, and the workshop would
   be making up what the image says. So is a pixel that is not opaque.
3. **Values are given as stored.** 0 is black and the largest value the format can hold is white, so
   that the images of a series are on one scale; a window replaces both. A correction for the screen
   that a file states is not applied.
4. **A folder is a series**: the files of it whose names end in `.png`, in the order of their names,
   the numbers in them compared as numbers, 2 before 10. All must have one size and one number of
   levels. No rate is known: each frame is given the time of its rank at one a second.
5. **What the format allows and is not read is refused with the reason**: interlaced images,
   animations, a part the image needs and that the reader does not know. The check of every part is
   verified, and a size the file could not stand for is refused before anything is held for it.
6. **Nothing but pixels is kept.** Every part that only says something is skipped.

## Alternatives Considered
- **libpng or another decoder.** Complete and well tested, and one more library that reads untrusted
  files in the program, to be followed for its vulnerabilities, for the few hundred lines that are
  needed here.
- **Ask the user to convert.** What the workshop did. The conversion is then outside what a recording
  can say of its origin.
- **Turn colours into their brightness.** There are several definitions of it. On a scanner's screen a
  colour is often a drawing over the image, a caliper or a Doppler map: its brightness is not a value
  of the image.
- **Stretch each image over its own range.** Frames of a sequence would each be on their own scale.

## Consequences
### Positive
- An image or a sequence of a set can be shown to a model without another program.
- A set of sequences cut into images can be imported (ADR-020, point 11).

### Negative
- An image with one coloured mark is refused whole. Whoever has such a set must cut it or convert it.
- The order of a series is that of its names: the workshop cannot know that a name lies.

### Risks
- A PNG has often been through another program, which may have stretched, cut or compressed the image
  before. The file does not say so, and neither can the workshop.
- The reader was not fuzzed.

## Verification
SRC-PNG-001 (images of another program and of every kind that is read), SRC-PNG-002 (damaged and refused
images), SRC-PNG-003 (a folder as a stream), APP-PNG-001 (a session), APP-DATA-005 (the import of a set), APP-EXPVIEW-003 and APP-EXPVIEW-004
(the window). By hand, on 2026-12-26, frames written by Pillow 12.2.0 and FFmpeg in twelve ways (8 and 16
bits, grey and colours that are grey, palettes of 1, 2, 4 and 8 bits, one bit): 37 million pixels, none
of which differed.
