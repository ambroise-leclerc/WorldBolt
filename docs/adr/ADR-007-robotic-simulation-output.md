# ADR-007: Simulated robot as an output

## Status
Proposed (2026-12-23). Not decided: no robotic output exists yet.

## Context
The workshop's outputs are to include robotic simulation. The use case the bibliography supports
is a probe holder: Cardiac Copilot gives probe-movement guidance for echocardiography, and
DreamReg treats ultrasound acquisition as action-dependent. In both, what the model sees next
depends on how the probe moves. That closes a loop the workshop does not have yet: a sink whose
state feeds back into the source, and a model conditioned on an action.

## Medical Device Considerations
- **Scope.** A simulated robot moves nothing. Driving a physical robot is outside the workshop and
  outside ADR-009; it would be a different product with a different risk class.
- **ISO 14971.** Even in simulation, a result can be misread as evidence that a guidance policy is
  safe on a patient. The simulation's limits must be shown with its results (hazard H-01).
- **IEC 62304 (SOUP).** A physics engine is a large SOUP item.

## Decision
Proposed:
1. The robot is a **sink** that receives, at each step, a commanded pose of the probe, and a
   **source** that renders the frame seen from the resulting pose. The pair is created together
   and shares the simulation state.
2. `WorldModel` gains an optional action: `observe(frame, action)` and
   `predict(horizon, actions)`. Models that ignore actions keep working unchanged.
3. The first candidate for the physics is **MuJoCo**, driven through its C API and confined to one
   module.
4. The first scene is a rigid probe on a 6-degree-of-freedom holder over the synthetic phantom,
   before any anatomical model.

## Alternatives Considered
- **Gazebo with ROS 2.** The standard for robotics integration; a much larger dependency and a
  process architecture of its own.
- **Bullet.** A physics library without the modelling format and tooling.
- **Kinematics only, no physics engine.** Enough for a rigid probe in free space; no contact with
  tissue. A reasonable first step if the engine proves heavy to integrate.

## Consequences
### Positive
- The workshop can demonstrate an action-conditioned world model, which is where the recent JEPA
  work in the bibliography is going.

### Negative
- The `WorldModel` interface changes (a new ADR will supersede part of ADR-005).
- A source that depends on a sink breaks the simple pull order of a session.

### Risks
- The gap between a simulated probe over a procedural phantom and a real examination is large;
  results must not be presented as transferable.

## Verification
The decision is accepted when a prototype shows a closed loop: a commanded pose changes the next
frame, and the session's rule (a model is scored before it observes) still holds.
