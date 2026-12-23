# Software development file

The regulatory documentation of WorldBolt, kept with the code and changed with it.

> **Scope.** WorldBolt is a research workshop. It is not a medical device, it has no intended
> medical purpose, and nothing here claims compliance with a standard, certification or
> validation ([ADR-009](../docs/adr/ADR-009-regulatory-status.md)). These documents describe the
> software as it is, organised the way a manufacturer's file would be, and they say where a
> section has nothing to describe yet.

```
software_development_file/
└── regulatory/
    ├── IEC_62304/   software life cycle
    │   ├── SDP.md   development plan
    │   ├── SRS.md   requirements, each traced to the scenarios that verify it
    │   ├── SAD.md   architecture
    │   ├── SDD.md   detailed design
    │   └── SOUP.md  software of unknown provenance, and tools
    ├── IEC_62366/   Usability_Engineering_File.md
    ├── IEC_81001/   Cybersecurity_SAD.md
    ├── ISO_13485/   README.md (what a quality management system would add)
    ├── ISO_14971/   Risk_Management_File.md
    └── AI/          AI_Considerations.md (what learned models add to the above)
```

The layout follows [MduX](https://github.com/Compliatory/MduX)'s `software_development_file/`.
MduX also ships blank templates for manufacturers who build on it; WorldBolt is not a kit to build
devices on, so it has the filled documents only.

## Rules

1. **A document describes what exists.** A planned item is marked *planned* and points to the ADR
   that proposes it.
2. **A structural change updates the file in the same commit**: a new module or interface (SAD,
   SDD), a new or upgraded dependency (SOUP), a new behaviour (SRS, with its scenario), a new way
   to be wrong or misused (risk file), a change to what the user sees (usability file), a new
   input, port or file format (security file).
3. **Requirements and scenarios stay in step.** The test `docs.traceability` fails when a scenario
   identifier in `tests/` is not cited by the SRS, or when the SRS cites one that does not exist.
4. Standards are cited by clause number only. Their text is not reproduced.

## Editions referred to

IEC 62304:2006+A1:2015, IEC 62366-1:2015+A1:2020, IEC 81001-5-1:2021, ISO 13485:2016,
ISO 14971:2019. The clause numbers in these documents were written from memory of those editions
and have not been checked against the purchased texts: check them before relying on one.
