# Architecture decision records

One record per decision that shapes the project. A record is written when the decision is taken
and is not rewritten afterwards: a decision that changes gets a new record that supersedes the old
one, and the old one says so in its status.

Each record has a *Medical Device Considerations* section. WorldBolt is not a medical device
([ADR-009](ADR-009-regulatory-status.md)), but its decisions are recorded as they would be for one,
and the regulatory file under [`software_development_file/`](../../software_development_file/README.md)
cites them.

| Record | Decision | Status |
|---|---|---|
| [ADR-001](ADR-001-licence-eupl-1-2.md) | EUPL-1.2, and which licences a dependency may have | Accepted |
| [ADR-002](ADR-002-cpp23-modules-and-toolchain.md) | C++23 named modules with `import std`, GCC 16, CMake 4.0 to 4.3 | Accepted |
| [ADR-003](ADR-003-cppmcache-compiler-cache.md) | cppmcache as the compiler cache | Accepted |
| [ADR-004](ADR-004-webfront-interface.md) | WebFront for the interface, behind a plain-header boundary | Accepted |
| [ADR-005](ADR-005-sources-models-sinks-session.md) | Sources, models, sinks and the session that connects them | Accepted |
| [ADR-006](ADR-006-compute-engine.md) | A compute engine of WorldBolt's own: dynamic, precision as a parameter, a reference backend | Accepted |
| [ADR-007](ADR-007-robotic-simulation-output.md) | A simulated arm holds the probe, simulated by MuJoCo | Accepted |
| [ADR-008](ADR-008-speclab-test-framework.md) | SpecLab for the specifications, one CTest test per scenario | Accepted |
| [ADR-009](ADR-009-regulatory-status.md) | A research workshop, documented as a device would be | Accepted |
| [ADR-010](ADR-010-data-provenance.md) | Every stream states where its data comes from | Accepted |
| [ADR-011](ADR-011-recording-format.md) | The recording file format | Accepted |
| [ADR-012](ADR-012-placement-by-measurement.md) | Placement by measurement: inventory, links, executors and execution plans | Accepted |
| [ADR-013](ADR-013-weights-as-configuration-items.md) | Weights are configuration items, committed with what proves them | Accepted |
| [ADR-014](ADR-014-real-images-through-nifti.md) | Real images enter through NIfTI first, read by the workshop's own reader | Accepted |
| [ADR-015](ADR-015-dicom-images.md) | DICOM images, read by the workshop's own reader, the patient's identity left to the user | Accepted |
| [ADR-016](ADR-016-simulated-ultrasound.md) | A first physical model of ultrasound: point scatterers and a linear pulse-echo model | Accepted |
| [ADR-017](ADR-017-native-application.md) | The workshop becomes a native application: a scene rendered by Vulkan under a web interface | Accepted; nothing of its route is built beyond the trial |
| [ADR-018](ADR-018-training-in-the-workshops-own-code.md) | New weights are trained by the workshop's own code, in C++, with no framework; the engine still computes inference only | Accepted |
| [ADR-019](ADR-019-metaimage-sequences.md) | Sequences of acquired images enter through MetaImage, read by the workshop's own reader | Accepted |
| [ADR-020](ADR-020-data-sets-from-fetched-files.md) | A published data set is imported from files already fetched, against a manifest | Accepted |
| [ADR-021](ADR-021-the-engine-does-not-learn-yet.md) | The engine does not learn yet; training stays in the workshop's own trainer | Accepted |
| [ADR-022](ADR-022-weights-under-restricted-terms.md) | Weights trained on restricted data are committed apart, and say their limits wherever they are used | Accepted |
| [ADR-023](ADR-023-png-images.md) | PNG images, read by the workshop's own decoder, greys only | Accepted |
| [ADR-024](ADR-024-a-camera-as-a-source.md) | A camera joined to the machine is a source, read through the interface of the kernel | Accepted |
| [ADR-025](ADR-025-a-real-arm.md) | A real arm moves only when the person beside it asks, within limits the workshop holds | Accepted |
| [ADR-026](ADR-026-the-part-that-moves-an-arm.md) | What moves the arm is a program of its own, in a higher safety class, and never sends it to its origin | Accepted; the program and the window that arms it are built, and the real arm was moved by them |
| [ADR-027](ADR-027-a-card-measures-what-an-arm-did.md) | Two printed cards and a camera measure what a real arm did | Accepted; the command and the window measured moves of the real arm |
| [ADR-028](ADR-028-a-camera-guides-a-real-arm.md) | A camera guides a real arm only while a person holds a control down, and no image means no move | Accepted; what the program that moves the arm holds and what chooses a move are built, nothing guides yet |

To add a record: copy [`template.md`](template.md), take the next number, add a line to this table,
and update the documents of the regulatory file that the decision changes in the same commit.
