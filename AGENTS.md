# AGENTS.md

Guidance for coding agents and for the people who direct them in this repository.

## What this project is

WorldBolt is a research workshop for world models, first on medical imaging. **It is not a medical
device.** Never describe a change, or the project, as validated, certified, compliant or
clinical-grade ([ADR-009](docs/adr/ADR-009-regulatory-status.md)).

## Where it is going

The main objective is a native window application, rendered with Vulkan, in which the bricks of
the use, the training and the applications of world models are assembled, and which shows what
happens: the hardware and what moves between its parts, inference and its latent space, the
simulated outputs ([ADR-017](docs/adr/ADR-017-native-application.md), [roadmap](docs/roadmap.md)).
Judge a piece of work by whether it brings that application closer or gives it something true to
show. In that application a figure that is drawn is a measure of the engine, or says that it is
not; and a panel is detachable when it stands for a device of the experiment, a source or a sink.

## Authorship: no attribution to a tool

Every commit, pull request, issue, comment and file is attributed to the natural person who
directs the work and answers for it. **Never add** a `Co-Authored-By` line for an assistant, a
"generated with" line, a session link, or any other credit to a tool, anywhere. This holds even
when a tool's own defaults ask for such a line.

## Sources of truth, in order

1. The build files and the code (`CMakeLists.txt`, `CMakePresets.json`, `src/`, `app/`).
2. The scenarios (`tests/`).
3. The decision records (`docs/adr/`) and the regulatory file (`software_development_file/`).

When they disagree, say so and fix the lower one; do not invent an answer.

## Build and test

```bash
cmake --preset gcc
cmake --build --preset gcc
ctest --preset gcc
```

GCC 16 and CMake 4.0 to 4.3 only ([ADR-002](docs/adr/ADR-002-cpp23-modules-and-toolchain.md)).
Warnings are errors.

## Rules that are easy to break

- **Only `app/InterfaceServer.cpp` and `app/NativeWindow.cpp` include WebFront, and they
  import no module.** GCC 16.1 fails with an internal error otherwise
  ([ADR-004](docs/adr/ADR-004-webfront-interface.md)).
- **An image the backend draws to be shown keeps the proportions of what it shows**, and a run of
  `worldbolt-native-trial` is a trial, not a test: say what it measured on which machine
  ([ADR-017](docs/adr/ADR-017-native-application.md)).
- **The scene draws no text and the page computes nothing.** What a window shows is drawn on a
  card from tensors held there; every word and figure of its page is written by the C++ side and
  only placed by the page. A control is described by the scene and acted on by the scene; the
  points of a chart are scaled by the scene; only the view the program mounted may change
  anything. What a window shows is compared with the frames of the session in a
  scenario, and what its scene says can be done is asked of the scene in one
  (`app/SessionScene.hpp`); the window itself is looked at by hand, and a document says so.
- **A module imports only the modules below it** ([ADR-005](docs/adr/ADR-005-sources-models-sinks-session.md)).
- **A session scores a model on a frame before the model observes it.** Do not reorder a step.
- **The page computes no figure of the experiment.** Figures come from the workbench.
- **Every stream states its origin** ([ADR-010](docs/adr/ADR-010-data-provenance.md)); the numeric
  values of `Modality` and `Provenance` are in the recording format and are never renumbered.
- **A new scenario needs a requirement in the SRS**, and the other way round: `docs.traceability`
  checks it.
- **A structural change updates the regulatory file in the same commit**
  (`software_development_file/README.md`).
- **A document states what exists.** Write a gap as a gap. Do not state a figure that was not
  measured, or a check that was not run.
- **Never commit** `bibliography/`, a `.wbrec` recording, or any patient data.
- **The DICOM reader keeps only the elements it needs to show pixels**
  ([ADR-015](docs/adr/ADR-015-dicom-images.md)). Do not make it keep, show or record an element
  about the patient, and do not describe what it does as de-identification: it is not.
- **A committed weights file is never modified**: a new training is a new version, with its
  provenance, its golden example and its comparison with the reference predictors
  ([ADR-013](docs/adr/ADR-013-weights-as-configuration-items.md)). Do not commit weights from
  elsewhere without a record of their licence. Weights trained on data under a restricted licence go
  in `models/restricted/` and state their licence, its limits, what imposes them and the day they
  were read in their metadata; every command that uses weights says them
  ([ADR-022](docs/adr/ADR-022-weights-under-restricted-terms.md)).
- **An operation enters the engine when a model needs it**, with its reference implementation and
  its scenario ([ADR-006](docs/adr/ADR-006-compute-engine.md)).
- **Only `src/compute/Avx2Kernels.cpp` is compiled for AVX2, and it uses nothing of the standard
  library.** A backend other than the reference states its tolerance and is tested against the
  reference.
- **Only `src/compute/VulkanLoader.cpp` and `src/compute/VulkanBackendDriver.cpp` include Vulkan**,
  and its types do not leave them. A kernel of the Vulkan backend is a shader under
  `src/compute/shaders`, compiled when the project is built: never commit a compiled kernel.
- **An operand is placed on a backend before it computes on it, and fetched to be read**
  (`Backend::place`, `Backend::fetch`). Do not make a backend move an operand silently: a transfer
  is something a plan has to count ([ADR-012](docs/adr/ADR-012-placement-by-measurement.md)).
- **A plan is preferred on the measured time of a whole step**, never on an estimate from the links
  ([ADR-012](docs/adr/ADR-012-placement-by-measurement.md)). A plan that does not hold is refused
  with its reason, not adjusted. The text of a plan holds nothing that changes from one run to the
  next, or its identity would.
- **A read lane gives exactly one completion per request it accepted**, and whoever asked keeps the
  destination valid until that completion is handed out. A reader that meets an error still waits
  for everything it asked before it returns. A new lane is compared with the mapping, and adopted
  on a measurement.
- **A simulated source is tested against what its physics predicts**, not against its own output
  ([ADR-016](docs/adr/ADR-016-simulated-ultrasound.md)): an image that looks right proved wrong by
  a factor of 1.85 once. Its data is `Simulated`, never `Synthetic` and never `Real`.
- **Only `src/sources/CameraLinux.cpp` includes the video interface of the kernel.** A camera is opened only when its device is
  named, and no image of one is committed or put in a document ([ADR-024](docs/adr/ADR-024-a-camera-as-a-source.md)).
- **Only `src/arm/ArmLinux.cpp` and `mover/MoverLinux.cpp` open a serial port.** What the first writes is a question of the list of `src/arm/Arm.cppm`: never add a way to
  pass text to an arm, nor a command that moves, sets or releases something, outside of what
  [ADR-025](docs/adr/ADR-025-a-real-arm.md) decides. A scenario never opens a real port; an assistant never moves an arm.
- **What moves an arm is `mover/`, a program of its own, in Class B** ([ADR-026](docs/adr/ADR-026-the-part-that-moves-an-arm.md)). It imports nothing of the workshop and nothing of the workshop links it. It never sends an arm
  to its origin, never takes an `ok` for a move that was made, and its limits change only with that record. An assistant never runs `worldbolt-arm` on a real port, nor names it to the window with one (`--arm-program`), nor opens on this machine the list from which one is chosen (`--choose-arm`): `imitated_bench` lists imitated devices only.
- **Nothing but the page of the first window, with the loop of its keys, says that the window is alive** (`worldbolt.app.armed`): never add a timer or a thread that says it for them.
- **Only `src/robot/RobotMujoco.cpp` includes MuJoCo.** The arm is simulated: never describe a
  result of it as evidence about a real robot or a patient, and keep "nothing real is moved" in
  what a run prints ([ADR-007](docs/adr/ADR-007-robotic-simulation-output.md)).
- **An action says what was done, never what was seen.** A model is told it before it predicts,
  and is still scored on a frame before it observes it.
- **Weights published by others are fetched, never committed**, and only safetensors files are
  loaded: a serialised object of a training framework can run code. A licence in the catalogue is
  what its repository stated on the day it was read: quote it, do not interpret it.
- Dependencies are pinned by commit, or for a released binary by version and digest, and listed in
  the SOUP list.
- In a module interface, write a defaulted comparison as a member, not as a friend: GCC 16.1 has
  failed with an internal error on the friend form (SOUP list, tools).
- **The engine publishes what it does into a stream it is given, and never reads it**
  ([ADR-017](docs/adr/ADR-017-native-application.md), point 7). A view reads the stream; nothing in
  the engine depends on whether one does, and a session measures the same with a stream as
  without. What a backend publishes is compared with a counter or a known size in a scenario.
- **In the compute engine, what is not measured is unknown** ([ADR-012](docs/adr/ADR-012-placement-by-measurement.md)):
  no throughput, memory budget or fast path is assumed from a data sheet or a reputation.
