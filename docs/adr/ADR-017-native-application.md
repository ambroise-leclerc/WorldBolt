# ADR-017: The workshop becomes a native application: a scene rendered by Vulkan under a web interface

## Status
Accepted for its objective, which the author of the workshop stated on 2026-12-24. The route to it
(points 2 to 9) is **proposed**: nothing of it is built, and its first step is a trial whose result
decides whether the route holds.

## Context
The workshop is, today, a command line and one page served to a browser (ADR-004): three images, a
few figures, a chart. It measures well and shows little. It cannot show where a model is computed,
what moves between a disk, memory and a card, what a latent is, or what a simulated arm does.

The objective, as stated: **a native window application, rendered with Vulkan, in which all the
bricks of the use, the training and the applications of world models are assembled and laid out.**
Its interface is to be modern and reactive, turned towards the graphical display of what inference
and the simulated outputs produce. It is to be **didactic**: a tool for understanding how the
models work. It shows the hardware that takes part, a processor, a disk, a graphics card, the
links between them with their throughputs and their limits, and where inference takes place.
Other panels show inference itself, and make notions such as the latent space visible.
Translucent panels can be moved above the visualisations, or detached into secondary windows when
the user needs to concentrate on one thing; **a panel that can be detached is one that stands for
something physical**, such as a simulated input or a simulated output.

What exists that this builds on:
- **The engine knows the machine.** The inventory, the measured links, the execution plan and the
  read lanes (ADR-012) are the facts a hardware view would draw. They are text today.
- **The engine has a Vulkan device** of its own, on which a model is computed (ADR-006).
- **WebFront 1.7.0**, to which the workshop was upgraded on the same day, has a contract for
  *native rendering surfaces*: an application presents its own scene, with its own GPU device and
  at its own rate, into a surface of a window, beside or under a web interface. On Linux the
  window is GTK 4 with a WebKitGTK view. The engine renders into images it owns and hands them
  over as DMA-BUF, with no copy by the processor when the display accepts it, and by a copy
  otherwise. The page can lie over the scene with a transparent background, pointer events being
  routed by regions between the page and the scene. A page can open secondary windows, and a
  secondary window can be a *satellite* that stays above the first.
- What WebFront's documentation says was validated, read on 2026-12-24: the import of the engine's
  images and the overlay, on GTK 4.22 and WebKitGTK 6 under Wayland with an AMD card and RADV,
  which is the development machine's configuration; no NVIDIA or Intel driver; touch, stylus and
  input methods not run. **None of it was tried in this project.**

## Medical Device Considerations
- **Scope.** A richer display invites more trust. The workshop stays a research tool (ADR-009):
  the statement of status and the origin of the data stay on every window, detached ones included.
- **IEC 62366-1.** The interface changes entirely. The usability file is rewritten with it:
  users, tasks, and above all what a display must never suggest. A latent space drawn as a map
  looks like knowledge; a hardware diagram with moving flows looks like a measurement. Each must
  say what is measured, what is computed for the eye, and what is unknown (hazard to add: a
  visualisation read as a measure).
- **ISO 14971.** "The page computes no figure of the experiment" (ADR-004) becomes harder to keep
  and matters more: with a scene rendered on the card, a drawing bug is a wrong figure.
- **IEC 62304 (SOUP).** GTK 4 and WebKitGTK enter at run time, opened by WebFront; WebFront's
  graphics component and its interface tooling enter the build. The page's own packages become
  SOUP to list.
- **IEC 81001-5-1.** A web view inside the application, loading pages of the application: the
  bridge and its origin rule stay; a view with no socket at all becomes possible.

## Decision
1. **The main objective of the workshop is the native application described above.** Every later
   piece of work is judged by whether it brings that application closer or feeds it with something
   true to show.
2. **A scene and an interface, each doing what it is good at.** The scene, everything that is
   drawn from data at frame rate (images, the hardware and its flows, latents, the arm), is
   rendered by the workshop with Vulkan. The interface, panels, controls, text, is a page.
   WebFront's native rendering contract joins them in one window.
3. **The scene is rendered on the engine's own device.** A frame computed on a card is drawn from
   the card without coming back to host memory. Presentation goes through what the window offers:
   the import of the engine's images where the display validates it, a copy otherwise. On Linux
   the window is GTK's; the workshop owns no swapchain there. This is what "native Vulkan window"
   means on that system, and the record says so plainly.
4. **Panels are translucent and movable.** The page lies over the scene with a transparent
   background; a panel is an element of the page. Where no panel is, the pointer goes to the
   scene. When a display does not qualify for the overlay, the page lies beside the scene, and
   the application says why.
5. **Detachable means physical.** A panel can be detached into a window of its own when it stands
   for a device of the experiment: a source (a probe and its image, a recording being replayed, a
   series being read) or a sink (the simulated arm, a recorder, a display). Detaching it is taking
   that device out of the machine: the scene keeps drawing the link between the machine and the
   detached window. Panels that only analyse (a latent map, a chart, a plan) are moved, resized
   and hidden, and are not detached.
6. **What is drawn is a fact, or says that it is not.** A throughput on a link is the measured
   one, with its size and its day; a flow that moves is a transfer the engine reported; a budget
   that the driver does not give is drawn as unknown (ADR-012). An element drawn for the eye, a
   projection of a latent space above all, carries what was done to make it and what it loses.
7. **The engine tells what it does.** Views are fed by a stream of events the engine publishes:
   bytes moved over which link, kernels run on which executor, the time of each part of a step.
   Views read that stream and nothing else; the engine does not know that it is watched.
8. **An experiment is assembled, not typed.** Sources, models, bricks, sinks, the trainer and the
   hardware they are placed on become a graph the user builds, and that graph is data: saved,
   compared, replayed. The command line stays, reading the same data.
9. **The page of ADR-004 stays until the application replaces it**, and the boundary of ADR-004
   holds: what includes WebFront stays apart from the modules, for as long as the compiler defect
   that made it necessary is there.
10. **First, a trial.** Before any of this is built: a window of WebFront's Linux adapter, a test
    scene rendered on the engine's device, a translucent panel over it, a second window detached.
    It is run on the development machine and measured: whether the import is validated, whether
    the overlay qualifies, at what rate frames are shown, what a detached window costs. Its
    result is written into this record, which is then accepted for its route, or changed.

## Alternatives Considered
- **An immediate-mode toolkit on a Vulkan swapchain** (Dear ImGui and its docking branch). A
  window the workshop owns entirely, panels that dock and detach, no web view. Text, layout,
  accessibility and a modern look would all have to be made by hand, and WebFront, which
  already does them and which the workshop already uses, would be set aside.
- **A game engine or a scene toolkit.** A very large dependency for drawing a few diagrams, and
  its own way of owning the device.
- **Everything in the page** (WebGL or WebGPU in the web view). The frames would leave the
  engine's device to be drawn by another one, through the bridge: the copy the objective wants to
  avoid, and the engine's work would be shown by something that is not the engine.
- **Keeping the browser page and adding charts.** It cannot show a frame without a copy, has no
  windows, and does not answer the objective.
- **A swapchain of the workshop's own beside a web view**, on systems that allow it. Not offered
  by GTK 4; it is what the other systems' adapters do, and the contract hides the difference.

## Consequences
### Positive
- What the engine measures becomes visible, which is what the workshop is for.
- One design for Linux now and the other desktop systems later, through WebFront's adapters.
- The detachable panels give the loop of ADR-007 a shape a user can see: a probe here, an arm
  there, the machine between them.

### Negative
- A second renderer to write and keep: the scene. It is code on the card that computes nothing of
  the experiment and can still show it wrongly.
- GTK 4 and WebKitGTK 6 at run time on Linux; elsewhere, nothing until an adapter is tried.
- A page written in TypeScript with its own tooling and packages: a second language in the
  repository, with its own dependencies to pin and list.
- The scenarios of today test what is computed. What is drawn needs its own tests, which do not
  exist.

### Risks
- **The trial fails on the development machine**: no import, no overlay, or a rate too low. The
  fallbacks are the copy and the adjacent layout; if those do not suffice, the route changes, and
  the alternatives above are where to look.
- **The application absorbs the project**, and what it shows stops being checked. Point 6 is the
  control, and every view arrives with what verifies the facts it draws.
- **A beautiful display of a weak model.** The reference predictors stay in every view that shows
  a model (ADR-005).
- **One configuration.** Everything known to work was validated by WebFront on one vendor's card.

## Verification
This record is accepted for its route when the trial of point 10 has run on the development
machine and its measures are written here. It is applied when: a frame computed on the card is
shown without passing through host memory, and a scenario proves it; every figure in a view can
be traced to a measure of the engine; a detached panel is a device of the experiment and the
scene draws its link; and the usability file describes the application that exists.
