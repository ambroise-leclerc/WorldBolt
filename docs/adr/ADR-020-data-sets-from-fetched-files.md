# ADR-020: A published data set is imported from files already fetched, against a manifest

## Status
Accepted (2026-12-25) by the author of the workshop. It was proposed the same day, with the import
implemented and tried on files built for it; no published set was imported yet. Two
sequences of one were on 2026-12-26 (Verification).

## Context
When this was written the workshop had never read an acquired sequence that someone published. The roadmap asks for a
way in (track D, epic D1): "a tool like the one for weights: fetch a set at a pinned version,
check it, record its licence, convert it to recordings". The survey of what can be downloaded
([datasets](../datasets.md)) lists 34 sets, from 1.3 GB to hundreds, each behind its own host,
its own form or its own client.

Three things were decided before this record and bound it:
- the workshop avoids runtime dependencies that make its regulatory analysis hard, and writes
  its tools in its own C++ (ADR-018, and the author's direction of 2026-12-24);
- every stream states the origin of its data (ADR-010);
- a licence in a catalogue is what its publisher stated on the day it was read: it is quoted, not
  interpreted (ADR-013, point 6, for weights).

Fetching is the part that needs most of what the workshop avoids: a client for HTTP and TLS, the
tokens of each host, the resumption of a download of gigabytes. It is also the part that needs
the workshop least: a person who may use a set knows where it is and how to get it.

## Medical Device Considerations
- **IEC 62304 (SOUP).** No dependency is added. A network client would have been the largest
  item of the SOUP list and the one most exposed.
- **ISO 14971.** A set of acquired images is someone else's examinations. The import keeps what
  the reader keeps, pixels, and nothing about a patient (ADR-015, ADR-019); it is not
  de-identification, and whoever imports a set answers for the right to hold it (H-21). A
  recording made from a set can be used against the licence of that set, or taken for the set
  itself (H-69).
- **IEC 81001-5-1.** A manifest and the files it names are untrusted input: every line is
  bounded, a path may not leave the folder of the set, and a file that is not the one stated
  stops the import.
- **Data provenance.** A recording made from a set says which set, at which version, under which
  licence as stated; its data keeps the origin the manifest gives.

## Decision
1. **The workshop fetches nothing.** A set is brought by whoever may use it, with the tool they
   trust, into a folder.
2. **A manifest states the set**: its name and its version as its publisher gives them, where it
   was fetched from, its licence as its publisher stated it and the day that was read, the
   origin of its data, and for each file its path in the folder, the SHA-256 it must have and
   its modality. It is text, read whole or not at all, and ends with the count of its lines. It
   may say what the licence limits, in the words of ADR-022; each recording then states it, and so
   do the weights trained on it.
3. **Every file is checked before anything is written.** A file whose SHA-256 is not the one
   stated, or that is missing, stops the import: the set is this set at this version, or it is
   not imported.
4. **Each sequence becomes a recording** (`worldbolt-data MANIFEST --from FOLDER --into FOLDER`)
   whose stream names its set, its version, its file and its licence as stated, in the 256 bytes
   a recording keeps of a name. An index beside the recordings says, for each, its SHA-256, the
   file it was made from with its SHA-256, and what was lost on the way.
5. **Nothing is written over, and nothing is half imported**: a recording or an index that exists
   stops the import before it writes, and a file the reader cannot read leaves no recording of
   the set.
6. **A manifest is not a licence.** The workshop quotes what the publisher stated and does not
   say what it allows. Which sets may feed weights that are committed is another decision, the
   author's (roadmap, D6).
7. **What is read is what the workshop reads**: MetaImage sequences, compressed or not (ADR-019), and
   sequences of PNG images (point 11). A set in another format waits for its reader.
8. *(added on 2026-12-26)* **A manifest is written from the folder of a set** (`worldbolt-data
   --describe`): every sequence under it, with its SHA-256. The digests are the files'; the name, the
   version, the address, the licence, the day it was read and the origin are what whoever writes it
   states, and none has a default, so that no manifest says a licence nobody read. What is left out,
   files of other formats, links, and names that begin with a dot, is counted and said. A sequence
   the import would refuse stops it. Nothing is written over.
9. *(added on 2026-12-26)* **The calibration of a tracked probe is in the manifest**, as its publisher
   gives it: it is a statement about the set, like its licence, and the recordings depend on it as they
   depend on the files. The recordings then carry the motion of the probe (ADR-019, point 9), so that a
   session or a training reads it as it reads that of a simulated probe. The index says what is lost of
   it: the travel in depth and out of the plane, given as a mean, the turns, and the frames left out.
10. *(added on 2026-12-26)* **A manifest may state one part of the images**, the same for every file. The
   images of a scanner have a black border, and what a model makes of it can hide what it makes of the image
   (`models/README.md`); a training needs frames of one size. Several parts are several manifests, each
   imported into a folder of its own. The part is chosen by whoever writes the manifest: the workshop does not look for the image.
11. *(added on 2026-12-26)* **That the images of a folder are a sequence is a statement**, made by whoever writes
   the manifest (`--series png`; ADR-023). A folder of PNG files can as well hold one image of each person, and a model
   told that they follow each other would learn a motion that never was; nothing in the files tells the two
   apart. The manifest names every image, in their order. When they were taken is not known, so a recording
   made of them states no rate.

## Alternatives Considered
- **A fetch tool in the workshop**, as the one for weights (`tools/weights`, in Python). Not
  taken: it would add a network client to the workshop or one more Python tool, against the
  direction of 2026-12-24, for the one step a person does well with the tools of their system.
- **A script that calls `curl`.** It moves the client out of the build and keeps every problem
  of it: tokens, hosts, resumption. A manifest with digests gives what matters, that the files
  are the ones stated, whatever fetched them.
- **Reading the files of a set in place**, without recordings. The workshop already does, one
  file at a time (`--source mha`). A recording is what a training reads, and what says where its
  frames came from.
- **Trusting the names of the files.** Two versions of a set have files of the same names.

## Consequences
### Positive
- No dependency, no network, nothing that runs on what a host answers.
- A recording made from a published set says so, and an index keeps the digests of both ends.
- The same manifest imports the same recordings on any machine: byte for byte, since a recording
  holds nothing of the day or of the machine.

### Negative
- Fetching is by hand. A digest taken from the files that were fetched says that they did not
  change since, and not that they are what the publisher put there: where a publisher states
  digests of its own, comparing them is still by hand.
- Only MetaImage sequences. The first set the roadmap names (D2) is to be looked at
  for its format before anything is promised of it. It was, on 2026-12-26: it holds MP4 and PNG files,
  and is not read.
- The index is text for a person, not a format a tool reads back.

### Risks
- A manifest is written by whoever imports: it can state a licence its publisher never did. The
  workshop cannot check a sentence (H-69).
- A recording outlives its index when it is copied alone; its stream still names its set and its
  licence, and nothing more.

## Verification
- `APP-DATA-001`: a manifest written is the manifest read; cut short, with a path that leaves
  its folder, a digest that is none, a word twice or missing, or a wrong count, it is refused.
- `APP-DATA-002`: a set of two sequences built in the scenario is imported; a file that is not
  the one stated, or missing, stops the import with nothing written; each recording replayed
  names its set and gives the frames of its file; what exists is not written over; a file the
  reader cannot read leaves no recording.
- `APP-DATA-003`: the manifest of a folder built in the scenario names its sequences and is one the
  import takes; what is left out is given back, and what the import would refuse is refused.
- By hand, on 2026-12-26: two of the 228 sequences of a published set (Zenodo 7740734, version v2, CC BY
  4.0 as stated) were described and imported, 153 and 137 frames of 640 x 480. A recording of a file
  was the same as one of its elements decompressed by zlib. The set was not fetched whole.
- `APP-DATA-004`: a set whose probe moves at a known speed is imported with its calibration; the
  recording carries that motion, the index says what is lost, and a calibration that is not whole is refused.
- By hand, on 2026-12-26: fourteen sequences of that set, one of each of fourteen volunteers, were
  described with the calibration it publishes and imported, 133 to 327 frames each. The probe went 0.26 to
  2.96 mm across between two frames, and 0.18 to 2.14 mm out of the plane, which is not told: on six of
  the fourteen, more out of the plane than across.
