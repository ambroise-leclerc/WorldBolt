# Changelog

Versions follow [semantic versioning](https://semver.org). No version has been released yet.

## Unreleased

### Added
- The library: frames and measures (`worldbolt.core`), the `.wbrec` recording format
  (`worldbolt.recording`), a synthetic ultrasound phantom and the replay of a recording
  (`worldbolt.sources`), two reference predictors (`worldbolt.models`), recording and metrics
  sinks (`worldbolt.sinks`), and the session that runs them (`worldbolt.session`).
- The `worldbolt` application: sessions from the command line, and a page served with WebFront
  that shows the observed frame, the prediction, their difference and the error over time.
- 42 scenarios written with SpecLab, registered one by one in CTest, and a test that keeps the
  requirements and the scenarios in step.
- Architecture decision records ADR-001 to ADR-012.
- The software development file: development plan, requirements, architecture, detailed design,
  SOUP, risk management, usability, security, and a note on what learned models will add.
- An index of the bibliography the project starts from.

### Changed
- ADR-006 now decides that learned models run on a compute engine of WorldBolt's own (dynamic,
  precision as a parameter, a scalar reference backend, then AVX2 and Vulkan), in place of the
  ONNX Runtime proposal. Nothing of it is implemented yet.
- ADR-012 decides how a model is placed on a machine: an inventory of the hardware, links
  measured on the machine, executors that announce what they accept, an execution plan that is
  data, and read lanes for streaming weights. Nothing of it is implemented yet.
