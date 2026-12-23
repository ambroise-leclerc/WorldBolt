# Contributing to WorldBolt

## Before you start

- WorldBolt is a research workshop, not a medical device
  ([ADR-009](docs/adr/ADR-009-regulatory-status.md)). A contribution must not give it a
  patient-level feature (an identity, a report, an export in a clinical format) without a new
  decision record and a new risk analysis.
- **Never commit patient data**, a recording of real data, or a copyrighted article. `*.wbrec`
  and `bibliography/` are ignored for that reason.

## Building and testing

See the [README](README.md#build). Before you open a pull request:

```bash
cmake --preset gcc
cmake --build --preset gcc
ctest --preset gcc
```

Warnings are errors for the project's own code.

## What a change contains

1. **The code**, in the module where it belongs. A module imports only the modules below it
   ([ADR-005](docs/adr/ADR-005-sources-models-sinks-session.md)). Fallible functions return
   `Result<T>`; no exception crosses a module boundary on purpose.
2. **Its scenarios**, written with SpecLab ([ADR-008](docs/adr/ADR-008-speclab-test-framework.md)):
   a sentence as the name, a stable identifier, and the expected value stated, not only that a
   call succeeded.
3. **The requirement** that the scenarios verify, in
   [`SRS.md`](software_development_file/regulatory/IEC_62304/SRS.md). The test `docs.traceability`
   fails otherwise.
4. **The documents of the regulatory file that the change makes untrue**: see the rules in
   [`software_development_file/README.md`](software_development_file/README.md).
5. **A decision record** when the change is a decision: a new dependency, a new interface, a new
   file format, a new platform ([`docs/adr/`](docs/adr/README.md)).

Each source file starts with its SPDX identifier, its author and its role.

## Dependencies

A new dependency is checked against [ADR-001](docs/adr/ADR-001-licence-eupl-1-2.md), pinned by
commit, and added to the [SOUP list](software_development_file/regulatory/IEC_62304/SOUP.md) in
the same commit.

## Authorship

Commits and pull requests are attributed to the natural persons who wrote them and answer for
them, with a name and a way to reach them. **Do not credit a tool**: no `Co-Authored-By` for an
assistant, no "generated with" line, in a commit, a pull request, an issue or a file. If you used
a tool, you are the author of what you submit and you are responsible for it.

By contributing you agree that your contribution is licensed under the EUPL-1.2.
