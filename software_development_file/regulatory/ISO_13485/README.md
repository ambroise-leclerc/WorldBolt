# Quality management system

> ISO 13485:2016. Scope: see [`../../README.md`](../../README.md).

**WorldBolt has no quality management system.** It is a research project with one author. This
note exists so that the folder is not mistaken for a gap that was overlooked, and to say what a
manufacturer would have to bring.

## What exists that a quality system would build on

| Topic | What the project has |
|---|---|
| Design and development planning | `../IEC_62304/SDP.md` |
| Design inputs and outputs | `../IEC_62304/SRS.md`; module interfaces; ADRs |
| Design verification | Scenarios traced from the SRS; CI on every change |
| Design changes | Git history; pull requests; ADRs for decisions |
| Purchasing (suppliers of software) | `../IEC_62304/SOUP.md`, pins by commit |
| Risk management | `../ISO_14971/Risk_Management_File.md` |

## What does not exist

Management responsibility and review; a quality manual and document control with approval;
training records; independent design review; design validation; design transfer; supplier
evaluation; complaint handling, vigilance and corrective actions; internal audits. None of these
can be supplied by a repository.

## For a manufacturer who reuses a part of WorldBolt

The part enters your system as software of unknown provenance. Its documents here are information
for your own evaluation, not records of your quality system.
