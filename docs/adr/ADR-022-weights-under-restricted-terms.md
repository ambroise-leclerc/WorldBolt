# ADR-022: Weights trained on restricted data are committed apart, and say their limits wherever they are used

## Status
Accepted (2026-12-25) by the author of the workshop, who decided that such weights may be committed
provided that the limits of their licence are stated explicitly when they are used.

## Context
Several of the largest sets of ultrasound sequences are published under licences that forbid a
commercial use, or ask that what is made from them be shared under the same licence
([datasets](../datasets.md)). No licence read for that survey says in so many words what it means
for weights trained on the data. [ADR-013](ADR-013-weights-as-configuration-items.md), point 6,
asked for a record before such weights are committed, and the roadmap (D6) left the decision to
the author.

The repository is under EUPL-1.2 ([ADR-001](ADR-001-licence-eupl-1-2.md)), which limits neither.
Whoever clones it expects that licence of everything in it. A file of weights is also copied out
of the repository, given to a program and forgotten: a sentence in a document does not follow it.

## Medical Device Considerations
- **IEC 62304 (configuration).** The terms are part of the configuration item: they are in the
  file, under its digest, and cannot be changed without making another file.
- **ISO 14971.** Using weights against the terms of the data they were trained on is a hazard of
  the workshop (H-72), as it is for weights published by others (H-35).
- **IEC 62366-1.** The limits are said in words, not by the abbreviation of a licence, at the
  moment the weights are used and not only where they are stored.

## Decision
1. **Weights trained by the workshop on data whose licence limits commercial use, or asks for the
   same licence, may be committed**, under every rule of ADR-013. This says nothing of weights
   published by others, which are still fetched and never committed; nor of data whose licence
   forbids derivatives, or that is given under an agreement signed by a person: each of those
   needs a decision of its own.
2. **They are kept apart, in `models/restricted/`**, with a table that repeats their terms. That
   folder is not under EUPL-1.2, and says so. Nothing in the workshop needs it: the repository can
   be taken without it. A licence that asks for a credit only, such as CC BY 4.0, limits a use too, in
   the words of point 3: its weights go there, with the credit in the document beside them, where it follows the file.
3. **A weights file states its terms in its own metadata**: `licence`, as whoever made the weights
   states it; `licence_limits`, what it limits, as words separated by commas (`attribution`,
   `non-commercial`, `share-alike`, `research-only`, or `none`); `licence_from`, the data that
   imposes them; `licence_read`, the day they were read.
4. **Every command that uses the weights says their licence and each limit, in words.** A file that
   states nothing is said to state nothing, and one that names a licence without its limits is
   said to be one to read: a silence is never told as a freedom. A limit that this version has no
   words for is quoted. In the native window they are beside the origin of the data, on every
   window, for as long as such weights predict.
   They are not written by hand: the manifest of a set states them, each recording made from it
   keeps them, and the trainer writes into the weights those of every recording it read, the one
   kept apart included, since the example of a weights file holds frames of it. Several licences
   are all stated, and none is weighed against another.
5. **Terms that cannot be told are refused**, and the model with them: limits with no licence, a
   text that is not one line.
6. **The workshop informs and does not judge.** It asks for no consent and refuses no use: whether
   a use is allowed is for its user to answer, from the licence itself.

## Alternatives Considered
- **No such weights in the repository.** The largest acquired sets could then feed no version that
  a scenario checks. The author decided otherwise.
- **Another repository for them.** Cleaner for whoever wants EUPL-1.2 only, but the scenarios that
  compare every version would depend on a download. A folder that can be left out gives most of it.
- **A file beside the weights.** It can be separated from them; the metadata cannot (ADR-013).
- **A confirmation before each use.** It is pressed without being read after the second time, and
  it would stop every run that nobody watches.
- **The name of the licence alone.** "CC BY-NC-SA 4.0" says what it limits to those who know it.

## Consequences
### Positive
- A model trained on acquired images can be a version like the others, compared like the others.
- The limits follow the file out of the repository, to anyone who uses it with the workshop.

### Negative
- The repository can hold files under several licences. A sentence beside the main one says where.
- Versions 1 to 7 of the patch predictor were committed before this record and are never modified:
  they state nothing, and the workshop says so. Their licence, EUPL-1.2, is in the table of
  [models](../../models/README.md).

### Risks
- A recording made before this record, or from a file that no manifest names, states no terms, and
  the trainer can only say how many of them there were.
- Another program that reads the file is not bound to show what its metadata say.
- The words are those of whoever made the file. A limit left out there is left out everywhere.
- Whether weights are bound by the licence of what they were trained on is not settled by this
  record. It takes the prudent reading: they are treated as if they were.

## Verification
MOD-TERMS-001 for what is read and what is refused; MOD-TERMS-002 checks every file committed under
`models/` against points 2 and 3; APP-TERMS-001 for what the commands say, APP-WINDOW-009 for what the
window states. REC-TERMS-001, MOD-TERMS-003 and APP-TRAIN-003 follow the terms from a recording to
the weights.
