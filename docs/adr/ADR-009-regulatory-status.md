# ADR-009: A research workshop, documented as a device would be

## Status
Accepted (2026-12-23)

## Context
WorldBolt experiments with world models for medical applications. Software with a medical purpose
is regulated (in the Union, Regulation (EU) 2017/745; software that is an AI system also falls
under Regulation (EU) 2024/1689). The project has to say what it is before it shows anything that
looks like a medical image, and it has to decide how much of a regulated development process it
follows while it is not a regulated product.

This record is the author's position. It is not legal advice and no notified body or authority
has reviewed it.

## Medical Device Considerations
This whole record is one. In short:
- **No intended medical purpose.** WorldBolt is a tool for research, teaching and demonstration.
  It is not intended for diagnosis, prevention, monitoring, prediction, prognosis, treatment or
  alleviation of disease, for any person.
- **Provisional IEC 62304 classification: Class A**, because with no clinical use no injury can
  result from a failure of the software. A manufacturer who reuses a part of it in a device must
  classify that part again in their own system: the classification does not travel.
- **Data.** The workshop ships no patient data. A user who feeds it real data is responsible for
  the lawful basis of that processing.

## Decision
1. **WorldBolt is not a medical device and must not be used as one.** The README, the interface
   and the command line's documentation say so. The interface shows it on every screen.
2. **The project keeps a software development file** under `software_development_file/`, organised
   by standard as MduX's is (IEC 62304, IEC 62366-1, IEC 81001-5-1, ISO 13485, ISO 14971, and a
   volume for AI-specific questions), and fills it as the software grows.
3. **The file describes what exists.** A section that has nothing to describe says so. No document
   claims compliance, certification or validation.
4. **A change that alters the architecture, a dependency, a hazard or the interface updates the
   corresponding document in the same commit.**
5. Words such as *validated*, *certified*, *compliant*, *clinical-grade* are not used about
   WorldBolt, in the repository or around it.

## Alternatives Considered
- **No regulatory documentation until there is a product.** Cheaper now. But the purpose of the
  project includes showing how such a file is kept alongside development, and writing it
  afterwards is known to produce documents that describe the intention, not the software.
- **Claiming alignment with IEC 62304.** There is no quality management system, no independent
  review, no release process behind such a claim.

## Consequences
### Positive
- Anyone can see what the project is and is not, and what a real device would still need.
- The file is exercised from the first commit, when it is small enough to be right.

### Negative
- Documentation work on every structural change.
- The file may be mistaken for evidence of compliance. Each document starts with its scope.

### Risks
- The workshop is used on patient images to inform a decision despite the notices (hazard H-01).
  The notices are the only control available to a research tool; the residual risk is stated in
  the risk management file.

## Verification
The notices exist in `README.md`, in `app/ui/workshop.js` and in each document of the file. A
review checks rule 4.
