# Software development plan

> IEC 62304 §5.1. Scope: see [`../../README.md`](../../README.md). Version of the software
> described: 0.1.0.

## 1. What is developed

WorldBolt, a workshop to use, manipulate and demonstrate world models, first on medical imaging:
a C++23 library of six modules, a command-line and browser application, and their specifications.
Provisional safety classification: **Class A** (ADR-009). The plan is nevertheless written with
the activities a Class B item would need, so that they are practised.
A part that would move a real arm cannot be in Class A (ADR-025). It is a separate program, `worldbolt-arm`, in Class B (ADR-026), which the window can start and which moved one real arm, on a bench, by a few millimetres (ADR-026).

## 2. Life cycle and deliverables

Incremental development. Each increment is a branch and a pull request that contains the code,
its scenarios and the updates of this file.

| Activity (clause) | Deliverable | Where |
|---|---|---|
| Planning (§5.1) | This plan | `SDP.md` |
| Requirements (§5.2) | Requirements with identifiers | `SRS.md` |
| Architecture (§5.3) | Items, interfaces, segregation | `SAD.md`, `docs/adr/` |
| Detailed design (§5.4) | Units and their interfaces | `SDD.md`, module interfaces (`*.cppm`) |
| Implementation and unit verification (§5.5) | Code and scenarios | `src/`, `app/`, `tests/` |
| Integration and system testing (§5.6, §5.7) | Integration scenarios, command-line tests | `tests/session`, `cli.*` |
| Release (§5.8) | Tagged version, changelog | `CHANGELOG.md` |
| Risk management (§7) | Hazards and controls | `../ISO_14971/Risk_Management_File.md` |
| Configuration management (§8) | Git history, pinned dependencies | repository, `SOUP.md` |
| Problem resolution (§9) | Issues | GitHub issues of the repository |

## 3. Standards, methods and tools

- Language and toolchain: ADR-002. Compiler cache: ADR-003. Tests: ADR-008.
- Coding rules: warnings as errors with the set of `cmake/CompilerWarnings.cmake`; no exception
  across a module boundary, fallible functions return `Result<T>` (ADR-005); every source file
  starts with its SPDX identifier, its author and its role.
- Decisions are recorded as ADRs before or with the change that applies them.

## 4. Verification

- Every requirement of the SRS names the scenarios that verify it. `docs.traceability` checks the
  identifiers in both directions at every test run.
- CI builds with GCC 16.1.0 and runs every test on each push and pull request.
- A change is merged through a pull request once CI passes. This is a practice: no branch
  protection rule enforces it.

**Gaps.** There is one author: no independent review takes place. The page of the interface has no
automated test. No coverage is measured. No static analysis beyond compiler warnings is run.

## 5. Configuration and change management

- The repository is the configuration. Dependencies are pinned by commit and fetched by the build
  (`SOUP.md`); none is vendored except `cmake/CPM.cmake`.
- Versions follow semantic versioning from 0.1.0. A release is a tag on `main` with its
  `CHANGELOG.md` entry.
- **A release build is made without a compiler cache** (`-DWORLDBOLT_COMPILER_CACHE=OFF`, ADR-003).
- No release has been made yet.

## 6. Problem resolution

Problems are reported as issues of the GitHub repository. Security problems follow `SECURITY.md`.
A fixed problem references the scenario added to catch it.

## 7. Authorship

Commits, pull requests and documents are attributed to the natural persons who wrote and answer
for them, and to nobody and nothing else. No tool is credited as an author.
