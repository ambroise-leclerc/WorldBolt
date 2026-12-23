# ADR-008: SpecLab for the specifications, one CTest test per scenario

## Status
Accepted (2026-12-23)

## Context
The workshop needs a test framework that works with C++23 modules and `import std`, and whose
tests read as statements of what the software must do, since they are cited as verification in
the regulatory file. [SpecLab](https://github.com/Compliatory/SpecLab) is a named-modules framework
with Given/When/Then tests without macros, a registry of scenarios and a command-line contract
(`--list-tests`, `--run=<name>`). MduX uses it for the same purpose.

## Medical Device Considerations
- **IEC 62304 §5.5 to §5.7 (verification).** Each scenario has a stable identifier
  (`CORE-FRAME-001`, `SES-ORDER-001`…) that the software requirements cite.
- **Reproducibility.** A test framework that changes between two builds of the same commit
  weakens every result. SpecLab is pinned to a commit, not to a tag: SpecLab's history records a
  tag that was moved once.
- **SOUP.** SpecLab is not part of the delivered software; it is listed with the tools.
- SpecLab states that its compliance features are conceptual. Using it claims nothing by itself.

## Decision
1. Specifications are written with **SpecLab**, pinned to the commit of **v0.5.0**
   (`tests/CMakeLists.txt`), fetched with CPM. Nothing under `src/` or `app/` links it.
2. One executable per module under test; each scenario is a `speclab::Register` with a sentence
   as its name, labels, and a `speclab::Test` with a stable identifier.
3. After an executable is built, `tests/DiscoverSpecs.cmake` asks it for its scenarios and
   registers **one CTest test per scenario**, with its labels. An executable that registers no
   scenario fails the build.
4. The application's command line is tested as a program (`cli.*` tests): a recording made by one
   run is replayed by the next.
5. A hard requirement is `Assertions::require`; a scenario states the expected value, not only
   that a call succeeded.

## Alternatives Considered
- **Catch2 or GoogleTest.** Mature, and header- or macro-based; mixing their headers with
  `import std` is the kind of problem ADR-002 avoids.
- **A framework written here.** MduX did that first and then moved to SpecLab.
- **One CTest test per executable.** Simpler; a failure would name a binary and not a behaviour.

## Consequences
### Positive
- 43 tests on the first commit, 42 of them scenarios named by behaviour; a failure reads as a sentence.
- The same framework as MduX: scenarios can be moved between the projects.

### Negative
- SpecLab's build is most of a clean test build.
- SpecLab calls itself experimental; its API may change between versions. The pin makes an upgrade
  a deliberate change.

### Risks
- A scenario that passes for the wrong reason. A mutation was tried when the suite was written
  (removing the clamp of linear extrapolation): `MOD-LINEAR-002` failed as it should. This is not
  yet a systematic practice.

## Verification
`ctest --preset gcc` lists and runs every scenario. CI runs it on every push and pull request.
