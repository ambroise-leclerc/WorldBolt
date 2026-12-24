# ADR-014: Real images enter through NIfTI first, read by the workshop's own reader

## Status
Accepted (2026-12-24)

## Context
The workshop must take real images as well as synthetic ones (REQ-SRC-08). Two formats carry most
medical images: DICOM, which is what devices and archives produce, and NIfTI, which is what
research datasets of volumes are usually distributed in. One had to come first, and with it the
first real data, which changes what the workshop has to be careful about.

NIfTI-1 is a header of 348 bytes followed by the voxels. DICOM is a large standard with many
transfer syntaxes, several of them compressed, and with the identity of the patient in the file.
The perspective by Lee and colleagues in the bibliography proposes to treat a 3D image as a video;
reading a volume slice by slice gives the workshop exactly that, with no new kind of frame.

What was observed with the first volume read: on a synthetic volume of a growing sphere, quite
unlike what it was trained on, the patch predictor scored a mean squared error of 0.0188 against
0.0130 for persistence. The learned model was worse than doing nothing on data of another kind.

## Medical Device Considerations
- **Data protection.** A real volume may be data concerning a person's health. NIfTI has no field
  for a name, but it has free-text fields that datasets sometimes fill. The reader reads none of
  them, the workshop shows none, and a recording made from a volume keeps the origin `Real`
  (ADR-010). Whether a user may process a given file is theirs to establish.
- **ISO 14971.** Two new ways to mislead: a slice shown mirrored or rotated, because the
  orientation of the volume is ignored (hazard H-19), and a default intensity range that hides
  what matters (hazard H-20). A third is not new but becomes real: a model's figures on a test
  pattern read as figures on real images (hazard H-14).
- **IEC 81001-5-1.** A volume is untrusted input: its dimensions, its data type and the position
  of its voxels are checked against the size of the file before anything is read.
- **IEC 62304 (SOUP).** No library is added: the reader is the project's own.

## Decision
1. **NIfTI-1 is the first format of real images.** The reader takes one uncompressed `.nii` file,
   of either byte order, with voxels of 8, 16 or 32-bit integers or 32 or 64-bit floats. It
   refuses, with the reason, compressed files, header and image in two files, colour and complex
   voxels and NIfTI-2.
2. **A volume is a stream of its slices**, in the order of the file, each slice a frame.
3. **The orientation of the volume is not applied.** Slices are shown as stored, and the name of
   the stream says so wherever the stream is described.
4. **A volume is real data unless the user says otherwise** (`--origin`), and its modality is what
   the user states (`--modality`), since the file does not say.
5. **Intensities are mapped to [0, 1] over a window**: the range of the whole volume by default,
   or the values the user gives (`--window LOW:HIGH`).
6. **No free-text field of the file is read.**
7. **No file of real data is ever committed**, for tests or for anything else. The scenarios build
   their volumes byte by byte. `*.nii`, `*.nii.gz` and `*.dcm` are ignored by Git.
8. DICOM is not decided here. It needs its own record: which transfer syntaxes, and what is done
   with the identity the file carries.

## Alternatives Considered
- **DICOM first.** Closer to devices and to ultrasound loops, and much larger: a reader of even
  the uncompressed syntaxes is several times this one, and the first question it raises is what to
  do with a patient's name.
- **A library** (the reference NIfTI library, ITK, GDCM). A SOUP item for 300 lines, and for ITK
  or GDCM a very large one.
- **Converting to the workshop's recordings beforehand, with an external tool.** The provenance of
  the data would then depend on a step the workshop does not see.
- **Applying the orientation.** It needs the affine transforms of the header and a decision on
  what "the right way up" is for each modality. Showing slices as stored and saying so is honest;
  showing them in a guessed orientation would not be.

## Consequences
### Positive
- Public research volumes can be brought to the workshop and run through any model.
- No dependency, and a reader small enough to be read.

### Negative
- Many distributed volumes are compressed (`.nii.gz`) and must be decompressed first.
- Slices of a volume are not instants: a "prediction of the next slice" is a prediction along an
  axis of space. The measures are the same; what they mean is not.
- Left and right, or top and bottom, may be exchanged on screen.

### Risks
- A user takes a screen of the workshop on a real volume for an image fit for reading. The notice
  for real data and the statement of status are the only controls (hazard H-01).
- A model's good figures on the synthetic source are assumed to carry over. The first try showed
  the opposite; it is recorded with the model.

## Verification
`SRC-NIFTI-001` to `SRC-NIFTI-004` read volumes built byte by byte: slices, scaling, both byte
orders, every accepted voxel type, windows, and each refusal. `APP-ENGINE-002` opens the source
from the command line's options.
