# ADR-015: DICOM images, read by the workshop's own reader, the patient's identity left to the user

## Status
Accepted (2026-12-24)

## Context
ADR-014 let real images in through NIfTI and left DICOM to a record of its own, with two questions:
which transfer syntaxes, and what is done with the identity the file carries. DICOM is what
devices and archives produce; without it the workshop cannot take an examination as it comes.

A DICOM file is a list of elements, each a tag, a length and a value, some of them sequences that
nest. The pixels are one element among them. They may be stored as they are or compressed by one
of several codecs, which the transfer syntax of the file names. The same file carries the name of
the patient, identifiers, dates, and whatever private elements a device adds.

The author of the workshop decided the second question on 2026-12-24: **no particular treatment of
the patient's identity is made for now; it is the responsibility of the user.**

What was observed when this was written. The one real-world file at hand, an X-ray angiography
example distributed with the documentation of a DICOM library, is compressed with lossless JPEG:
the reader refuses it and names the codec. Declared uncompressed, with synthetic pixels in place
of its compressed ones, its header of real elements was read as an independent reading of the same
bytes gave it: four frames of 512 x 512 on 8 bits. No uncompressed real-world file was available.

## Medical Device Considerations
- **Data protection.** A DICOM file is data concerning an identified person's health. The workshop
  does not de-identify, does not check that the user may process a file, and does not refuse a
  file because it names a patient. The reader keeps the elements that describe the pixels and
  skips the others without keeping them, so nothing of the identity is shown or written to a
  recording; but text burned into the pixels by a device is pixels, and is shown and recorded as
  it is. The user answers for the files they give the workshop and for the recordings they make
  from them (hazard H-21).
- **ISO 14971.** The hazards of real images apply (H-19 orientation, H-20 window, H-21 personal
  data). DICOM adds: a series shown incomplete or in an order that is not the anatomical one
  (H-29), and values shown in other units than the user believes when a rescale is not where the
  reader looks (H-30).
- **IEC 81001-5-1.** A DICOM file is untrusted input, and a far richer one than a recording or a
  volume: lengths anywhere, sequences that nest without stating their length. Every length is
  checked against the file before it is used, nesting is bounded, and a value the reader keeps is
  bounded in size.
- **IEC 62304 (SOUP).** No library is added: the reader is the project's own.

## Decision
1. **The workshop has its own DICOM reader.** It takes files that carry the DICM mark, in the two
   uncompressed little-endian transfer syntaxes: implicit and explicit value representations.
   Every other transfer syntax is refused with its name: the compressed ones (JPEG, JPEG-LS,
   JPEG 2000, run-length, deflated, video) and the retired big-endian one.
2. **Pixels are one sample of 8 or 16 bits, MONOCHROME1 or MONOCHROME2**, stored from the low bit.
   Colour, palettes and other depths are refused with the reason.
3. **A stream is either a multi-frame image**, whose frames are the frames of the stream at the
   rate the file gives, **or a folder that holds the images of one series**, in the order of their
   instance numbers, and failing that of their file names; the name of the stream says which. A
   folder with several series is refused. A file of the folder that is not DICOM is left aside; a
   DICOM file that cannot be read refuses the folder, since a series with a missing image would be
   shown as complete.
4. **A value is the stored bits, signed or not, then the rescale of its image.** Intensities are
   mapped to [0, 1] over a window: the one the user gives (`--window LOW:HIGH`, in rescaled
   units), or else the one the first image states, or else the range of the whole stream.
   MONOCHROME1 is inverted.
5. **The modality is the one the file states**; the data is real unless the user says otherwise
   (`--origin`).
6. **The orientation and the position of the images are not applied**, and a series is not ordered
   by position. The name of the stream says that the orientation is not applied.
7. **Nothing is done about the patient's identity.** The reader keeps only what it needs to show
   pixels. It does not remove an identity from a file, does not look for one in the pixels, and
   does not judge whether the user may process the file.
8. **Enhanced multi-frame objects are refused**: they keep their rescale and their window per
   frame, in sequences this reader skips, and showing their stored values as if they were the
   rescaled ones would mislead.
9. No file of real data is committed (ADR-014, point 7). The scenarios build their files element by
   element.

## Alternatives Considered
- **A library** (GDCM, DCMTK). It would read the compressed transfer syntaxes, which is where most
  real files are. A very large SOUP item, and the practical route for whoever needs those files
  today: decompress them with such a tool first.
- **Converting to NIfTI beforehand.** Already possible, and it loses the frame rate of a loop and
  the modality; the provenance of the data then depends on a step the workshop does not see.
- **De-identifying on reading.** The workshop keeps nothing of the identity as it is; removing it
  from what it does not keep would change nothing, and claiming to de-identify would be a promise
  the pixels and the private elements can break.
- **Refusing a file that names a patient.** Every clinical file does.
- **Ordering a series by the position of its images.** It needs the orientation the workshop does
  not apply. The instance number is what the device gives, and it is stated in the stream's name.

## Consequences
### Positive
- An uncompressed examination can be run through any model as it comes from an archive.
- A cine loop keeps its frame rate, which a NIfTI volume cannot give.
- No dependency.

### Negative
- **Most ultrasound loops are compressed and in colour**: the modality the workshop started with
  is the one this reader serves least. A user has to decompress and convert them first.
- Enhanced CT and MR objects, which newer devices produce, are refused.
- The reader is several times the size of the NIfTI one, and DICOM has more corners than its
  scenarios visit.

### Risks
- A user takes the absence of a patient's name on screen for an anonymised display. It is not one:
  burned-in text and the image itself can identify a person (hazard H-21).
- The reader meets a real file that is valid and that it misreads. It was checked on files it
  built itself and on one real header; a file from each device a user brings is a new case.

## Verification
`SRC-DICOM-001` to `SRC-DICOM-005` read files built element by element: frames and their rate,
both transfer syntaxes, sequences with and without stated lengths, elements about a patient,
stored bits, rescales, the three origins of a window, a series in a folder, and each refusal.
`APP-ENGINE-002` opens the source from the command line's options.
