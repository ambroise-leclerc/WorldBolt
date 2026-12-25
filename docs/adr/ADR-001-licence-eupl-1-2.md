# ADR-001: EUPL-1.2, and which licences a dependency may have

## Status
Accepted (2026-12-23)

## Context
WorldBolt is published as open source. It is developed in Europe, it aims at medical applications,
and it shares authorship and tooling with MduX and SpecLab, both under the European Union Public
Licence 1.2. The licence had to be chosen before the first commit, because it decides which
dependencies the project may link.

## Medical Device Considerations
- **IEC 62304 (SOUP).** Every dependency is a SOUP item with a licence; the licence is recorded in
  the SOUP list (`software_development_file/regulatory/IEC_62304/SOUP.md`) next to its version.
- **Reuse in a device.** A manufacturer who reuses a module of WorldBolt in a product must be able
  to tell what the licence asks. The EUPL has official versions in the languages of the Union and
  names the law that governs it, which makes that reading easier for a European manufacturer.
- No effect on risk management, usability or security.

## Decision
1. WorldBolt's own sources, documentation and build files are under **EUPL-1.2**. Each source file
   starts with `SPDX-License-Identifier: EUPL-1.2`.
2. A dependency **linked into a distributed binary** must have a licence that lets the result be
   distributed under the EUPL: permissive licences (MIT, BSD, Apache-2.0, zlib, CeCILL-B) and the
   EUPL itself. A copyleft licence that the EUPL's compatibility appendix lists is examined case by
   case and recorded in a new ADR before the dependency is added.
3. A **build tool** that is not linked into the result (compiler, CMake, CPM.cmake, cppmcache) may
   have any licence that allows its use.
4. A third-party file copied into the repository keeps its own licence header (today:
   `cmake/CPM.cmake`, MIT).

## Alternatives Considered
- **Apache-2.0 or MIT.** Simpler for consumers, but a modified workshop could then be distributed
  closed. For a tool meant to demonstrate and compare models openly, changes to the workshop
  itself should come back.
- **GPL-3.0 or AGPL-3.0.** Comparable copyleft; no official translations, no named governing law
  in the Union, and not the licence of the sibling projects.
- **CeCILL-2.1.** Designed for French law; less known outside France. The EUPL lists it as
  compatible.

## Consequences
### Positive
- One licence across WorldBolt, MduX and SpecLab: code can move between them.
- The dependencies chosen so far fit: WebFront (Apache-2.0 OR CeCILL-B), stdnet and stdexec
  (through WebFront), SpecLab (EUPL-1.2, tests only).

### Negative
- Each new dependency needs a licence check before it is added.
- Model weights and datasets are not software: their licences are a separate question, to be
  settled when the first learned model arrives (ADR-006). They are: by ADR-013, and by ADR-022 for
  weights trained on data under a restricted licence.

### Risks
- A dependency changes its licence in a later version. The pins by commit (ADR-008) mean that a
  change of version is a reviewed diff, where the licence is checked again.

## Verification
The SOUP list names the licence of every dependency. A review of a change that adds a dependency
checks it against point 2.
