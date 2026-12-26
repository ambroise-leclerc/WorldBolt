# ADR-017: The workshop becomes a native application: a scene rendered by Vulkan under a web interface

## Status
**Accepted**, objective and route. The author of the workshop stated the objective on 2026-12-24.
The route to it (points 2 to 9) was proposed with a trial as its first step (point 10); the trial
ran on the same day on the development machine and found nothing against the route, and the
author accepted it on that result. What the trial measured, and what it did not try, is in
[The trial](#the-trial-2026-12-24). Nothing of the route is built yet beyond that trial.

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
  input methods not run. None of it had been tried in this project when this record was written;
  the trial below tried the import, the overlay and two windows.

*(added on 2026-12-26)* **The page makes its link with the program again.** Once, a window went on
drawing images while its page answered nothing any more ("WebFront bridge is not connected"). The
scene is handed to the display and the page is linked by a socket: one can stop without the other.
WebFront makes a lost link again only when the page asks for it, and the page did not. Cutting the
socket from outside, on 2026-12-26, gave the same window; the page now asks, and after four cuts in
one run it showed the figures of the session and its controls acted. Why the link was lost the first
time is not known: the program now keeps the last error the server told of.

![A window whose link with its page was cut, six seconds later: above, before the change, the page says that the program no longer answers; below, after it, the figures go on](../images/link-found-again.png)

*(added on 2026-12-26)* **The session as a graph placed on the hardware.** The view of the model draws
its bricks in the order they compute, the view of the machine draws its devices: neither shows one on the
other. The graph has a row for each backend and a column for each brick, and a press puts a brick where
it is pressed. Its ends do not move: a source is read and a prediction scored by the program. What can
be joined is what the engine can compute, so nothing is drawn that a session could not run.
What can be joined then grew, by the same gesture: a source, a model, its weights, then what the session gives, each
with its place in the band of the program. A place is a control of the window under another form, so that what the graph joins is what the
command line takes, and a place that cannot be joined says why.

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
   *(added on 2026-12-25)* Each line of the panel of a session also says where its value comes
   from, in words the program writes beside the figure: what counted or measured it, and when
   (roadmap, A9). The page shows them under a line that is pressed.
   *(added on 2026-12-25)* A guided path walks the experiment that is shown, from its frames to
   its arm, in five stations. Its sentences are written in the code around the lines of the
   session: no figure in them is the path's own.
7. **The engine tells what it does.** Views are fed by a stream of events the engine publishes:
   bytes moved over which link, kernels run on which executor, the time of each part of a step.
   Views read that stream and nothing else; the engine does not know that it is watched.
8. **An experiment is assembled, not typed.** Sources, models, bricks, sinks, the trainer and the
   hardware they are placed on become a graph the user builds, and that graph is data: saved,
   compared, replayed. The command line stays, reading the same data.
   *(added on 2026-12-25)* The data came first: an experiment is a file of text that holds what
   defines a session as the command line takes it, the SHA-256 of each file it reads, and what
   the session measured (`--save-experiment`, `--experiment`). Run again from its file, a session
   says whether its figures are the same. The window saves the session it shows as such a file,
   up to the frame it has reached and with the backend that computes it; run again without a
   window, it measures the same. The window then changes some of what a session is made of, the
   scene of a simulated source, a second cavity, the motion of its probe, the backend of a
   learned model: each choice is one the command line takes, and starts the session again. It
   is a first assembly, not a graph: the kind of source, the weights and the arm are still
   chosen on the command line.
9. **The page of ADR-004 stays until the application replaces it**, and the boundary of ADR-004
   holds: what includes WebFront stays apart from the modules, for as long as the compiler defect
   that made it necessary is there.
10. **First, a trial.** Before any of this is built: a window of WebFront's Linux adapter, a test
    scene rendered on the engine's device, a translucent panel over it, a second window detached.
    It is run on the development machine and measured: whether the import is validated, whether
    the overlay qualifies, at what rate frames are shown, what a detached window costs. Its
    result is written into this record, which is then accepted for its route, or changed.

## The trial (2026-12-24)
**What was built.** A program of its own, `worldbolt-native-trial` (`app/NativeTrial.cpp`, with
the window and the page that became `app/NativeWindow.cpp` and `app/ui/window.js`), and what it
needed of the engine: the
Vulkan backend draws a matrix it holds as an image, on the adapter, with a kernel
(`src/compute/shaders/present.comp`), and hands that image over as a DMA-BUF
(`VulkanBackend::exportImage`), or brings its pixels back for a window that cannot import
(`drawToHost`). The scene is a loop of 75 frames of the simulated source (ADR-016), 256 by 256,
computed by the processor, placed once on the card and drawn from there at the size of the window.
The first window is 1280 by 800 with one translucent panel in its page; halfway through the run a
second window, 900 by 600, is opened for the source, its page beside its scene. Each window is
given images by a thread of its own, at 60 a second unless said otherwise.

**The machine.** Ryzen 9 3900X; Radeon AI PRO R9700 with RADV of Mesa 26.2.4; GTK 4.22.4, its
renderer `GskVulkanRenderer`; WebKitGTK 6 (2.52.6); GNOME Shell 50.1 under Wayland, on the session
in use, not at rest. Eight runs of 8 to 12 seconds on that display: with the import, with the
copy, at 240 images a second, with the page beside the scene, with frames of 512 by 512. The
figures below are the ranges over those runs.

| Question of point 10 | What was measured |
|---|---|
| Is the import validated? | **Yes.** GTK imported an image the engine's device drew (DRM modifier `0x200000000082305`) and its renderer read it back as drawn, in both windows. While the windows were given images by import, the adapter gave **0 bytes** back to host memory. With the software adapter (llvmpipe) holding the scene, a linear image was imported as well (in a GNOME Shell without a screen). GTK does not say whether it copies an image after importing it. |
| Does the display qualify for the page over the scene? | **Yes**, by a proof that takes 1.4 to 1.9 s when the window opens: the scene shows through the page, a control of the page is drawn over the scene, the page receives the inputs. **Refused once**: the screen of the session was blanked by the power saving, and the proof read something else than its control over the scene. The trial then puts the page beside the scene and says why. |
| At what rate are images given? | 60 a second asked, 59.8 to 60.2 given, over 4 to 8 s. Between two images: median 16.64 to 16.68 ms, 95 % under 16.8 to 17.8 ms, longest 17.4 to 21.4 ms. With one window, GTK painted 358 or 359 frames for 361 images, a frame every 16.8 to 16.9 ms (median). To draw a frame on the card and hand it over: median **0.43 to 0.46 ms**, 95 % under 0.5 to 1.4 ms. Asked 240 a second, 240.0 were given (4.17 ms apart, 0.24 ms each) and GTK went on painting about 60: the others are replaced before they are painted. |
| What does the copy cost, where the import is refused? | Median **5.3 to 6.0 ms** an image for the first window instead of 0.46 ms (two runs), 2.2 GB brought back from the card in 8 s, and still 60 images a second. |
| What does a detached window cost? | Open, validated and attached **54 to 87 ms** after it was asked (seven runs), its first image at most 3 ms later. The first window was given its images meanwhile, the longest interval between two being 16.9 to 20.6 ms. With both open each is given 60 images a second; the second, smaller, costs 0.26 to 0.31 ms an image. |

**Seen and not explained.** With both windows open, GTK painted fewer frames than one of the two
windows was given images, in four runs of six: 274 and 316 of 357, 189 and 141 of 236, 193 of
237. The
windows overlap on the screen; whether the compositor slows a window that is partly covered was
not established.

**Not measured, not tried.**
- When the display shows a frame, and so the delay between a frame and the screen: under Wayland
  GTK only estimates it.
- The memory a window costs.
- The panel moved by a person: the page receives the inputs according to the proof, and nobody
  dragged the panel during a measured run.
- The pointer going to the scene where no panel is (point 4): the trial gives every input to the
  page.
- A second window that stays above the first (a *satellite*): the trial's second window is an
  ordinary one.
- A frame computed on the card and drawn from it: the trial's frames are computed by the
  processor, placed once, and drawn from the card. Showing a prediction without bringing it back
  is epic A1.
- Another vendor's driver, X11, a display with a scale other than 1, several screens.
- A scenario of its own: the trial is run by hand. What it added to the engine has one
  (CMP-VKB-004), which also reads an exported image back through its descriptor where the driver
  allows it: llvmpipe does, RADV does not for an image in the card's own memory, where the
  window's validation is the check.

**What it means for the route.** Points 2, 3 and 4 hold on this machine: one window, the scene on
the engine's device, the page over it, no copy by the processor. Point 5 is possible: a second
window costs tens of milliseconds and nothing measurable afterwards. Two things the route must
carry: the proof of the overlay costs more than a second at each start and fails on a blanked
screen, so the layout beside the scene is not a rare fallback and has to be as good; and an image
drawn at the size of a window must keep the proportions of what it shows, which the first version
of the trial's kernel did not (a square image was stretched to the window; the kernel now keeps
them, and CMP-VKB-004 checks it).

## What is built of the route
- **The events in a file** (point 7): `--events-file` writes every event of a run to a text file,
  read from the stream between two steps as a view would read it, outside what the session
  measures, and once more when the run is taken down; a reader gives them back to be replayed into the same totals. Not written from a
  window.
- **The engine tells what it does** (point 7): a stream of events and its replay; `worldbolt
  --events` reads it, and so does the window.
- **A session in the window** (points 2 and 3): `worldbolt --view` shows the observed frame, the
  prediction and their difference, drawn on a card from tensors kept there. A prediction computed
  on that card is drawn from where it was computed. Measured on the development machine, one run
  of twelve seconds each, on the session in use: 60 images a second given, 0.53 ms to draw the
  three images and hand them over, no byte brought back to draw; a step of the model took 1.36 to
  1.56 ms under the window against 1.37 ms without one, which is within what two runs differ by.
- **Panels and controls** (point 4, in part): three panels are
  moved, resized and folded, and found where they were left; the session is paused, stepped,
  started again and given another model from the window, and its error is drawn over time.
- **The machine** (points 2, 4 and 6, in part): a small view that floats over the session, opened
  from the interface by unfolding its panel, moved and resized like any panel. The scene draws it
  where the page says the panel is; the page writes its words. It has a picture for the source,
  the processor, host memory, the card, the window and the storage of the weights, in the order
  the data of a step goes; links as wide as the throughput measured on them when the window
  opened; dots while something moves; a ring around where the model is computed and around the
  longest part of a step; and the time of a step against the time the source allows, with a
  sentence that names what limits the session when something does. Its first form, a diagram
  that took the whole scene and was asked on the command line, was replaced by this one at the
  author's request: smaller, with pictures, and open at any time over what is shown. On the
  development machine, one run of twelve seconds with the view open: 60 images a second, 0.76 ms
  to draw the session and the view over it and hand them over, against 0.53 ms for the session
  alone.
- **Devices taken out** (point 5): the source and the simulated arm are devices. A control of the
  first window takes each out into a window of its own, at any time, and the same control or the
  closing of that window brings it back; where its view was, the first window keeps a frame, a
  socket and a link towards the machine, with dots while the session runs. The panels that
  analyse, the machine and the chart, float and are not taken out. The link is drawn towards the
  machine inside the first window: a scene does not know where another window is.
- **The simulated output** (point 6, for the arm): the view of the arm is drawn from the state of
  its simulation after each step. It shows the tissue, which drifts, what the image covers of the
  line, where the cavity is, which is the truth of the simulation, and where the guidance saw it,
  which is its estimate; and the same over the last 120 frames, every one drawn. On the
  development machine that past showed what the figures of the guidance did not say: guided by a
  predicted frame, the tip swings about the cavity from one frame to the next. The view is drawn
  as seen from above, or *(added on 2026-12-25)* in three dimensions from three places, without
  perspective: what is under the probe enlarged, and the whole arm beside it.
- **The latents** (points 2 and 6, in part): with a learned model, a panel that floats shows the
  path of the mean latent of a frame over the last 120 steps, and of the latents predicted, along
  the two directions the two together varied most along over the first 50, and the patches of the last frame coloured along the first. On
  the simulated source the first direction held 93 % of that variation and went back and forth
  with the size of the cavity, whose patches stand out on the map. The latents are asked of the
  model only while the panel is open.
- **The pointer on the scene** (point 4): pressed where the page is clear, on the scene or on the
  clear part of a view that floats, the pointer is told to the scene by the page, as a place in
  fractions of the scene, and the scene decides what is there. Its first use: a patch is picked in
  an image or among the squares of the latents, framed on both, and the path of its own latent is
  drawn. On the simulated source a patch of what fills the cavity moves far more than the mean
  of the patches, and without order. Beside the scene the pointer does not reach it.
- Nothing of point 8.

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
- **The trial fails on the development machine**: no import, no overlay, or a rate too low. It
  did not. The fallbacks, the copy and the adjacent layout, were both run and both hold 60 images
  a second; on another machine, if they do not suffice, the alternatives above are where to look.
- **The overlay is refused on a machine where it works**: seen once, on a blanked screen. The
  application must be as usable with the page beside the scene.
- **The application absorbs the project**, and what it shows stops being checked. Point 6 is the
  control, and every view arrives with what verifies the facts it draws.
- **A beautiful display of a weak model.** The reference predictors stay in every view that shows
  a model (ADR-005).
- **One configuration.** Everything known to work was validated by WebFront, and tried here, on
  one vendor's card, with the software adapter as the only other driver.

## Verification
The trial of point 10 has run on the development machine and its measures are written above;
`worldbolt-native-trial` runs it again on any machine. The author accepted the route on those
measures. This record is applied when: a frame computed on the card is
shown without passing through host memory, and a scenario proves it; every figure in a view can
be traced to a measure of the engine; a detached panel is a device of the experiment and the
scene draws its link; and the usability file describes the application that exists.
