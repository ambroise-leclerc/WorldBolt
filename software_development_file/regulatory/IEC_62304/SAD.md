# Software architecture design

> IEC 62304 §5.3. Scope: see [`../../README.md`](../../README.md). Version described: 0.1.0.

## 1. Software items (§5.3.1)

```mermaid
flowchart TB
    subgraph app ["Application (app/)"]
        main["worldbolt (Main.cpp)"]
        options["worldbolt.app.options"]
        workbench["worldbolt.app.workbench"]
        iface["Interface.cpp"]
        server["InterfaceServer.cpp - includes WebFront"]
        run["worldbolt.app.run"]
        shown["worldbolt.app.shown"]
        conductor["worldbolt.app.conductor"]
        places["worldbolt.app.places"]
        devices["worldbolt.app.devices"]
        realarm["worldbolt.app.realarm"]
        armed["worldbolt.app.armed"]
        cardwatch["worldbolt.app.cardwatch"]
        cardguide["worldbolt.app.cardguide"]
        armguide["worldbolt.app.armguide"]
        armdevices["worldbolt.app.armdevices"]
        machineview["worldbolt.app.machineview"]
        sessionscene["SessionScene.hpp"]
        sessionwindow["SessionWindow.cpp"]
        trial["worldbolt-native-trial (NativeTrial.cpp)"]
        nativewindow["NativeWindow.cpp - includes WebFront"]
    end
    subgraph lib ["Library (src/)"]
        session["worldbolt.session"]
        robot["worldbolt.robot"]
        arm["worldbolt.arm"]
        sinks["worldbolt.sinks"]
        models["worldbolt.models"]
        sources["worldbolt.sources"]
        recording["worldbolt.recording"]
        learned["worldbolt.models.learned"]
        filter["worldbolt.models.filter"]
        vision["worldbolt.models.vision"]
        video["worldbolt.models.video"]
        transformer["worldbolt.models.transformer"]
        compute["worldbolt.compute.* (inventory, links, host, vulkan, machine; tensor, backend, watched, half, avx2, vulkan.backend, bricks, plan, lanes, safetensors, sha256)"]
        events["worldbolt.events"]
        terms["worldbolt.terms"]
        core["worldbolt.core"]
    end
    probe["worldbolt.app.probe"]
    main --> probe
    sessionscene --> realarm
    realarm --> arm
    realarm --> armed
    armed --> arm
    realarm --> cardwatch
    realarm --> armdevices
    realarm --> armguide
    armguide --> cardguide
    armguide --> cardwatch
    armguide --> armed
    cardwatch --> armed
    armed -. "starts, and asks by two files (Class B)" .-> mover["worldbolt-arm"]
    realarm --> devices
    probe --> compute
    learned --> models
    learned --> filter
    filter --> models
    learned --> compute
    learned --> terms
    terms --> core
    vision --> transformer
    video --> transformer
    transformer --> compute
    workbench --> learned
    main --> learned
    compute --> core
    main --> options
    main --> session
    main --> iface
    iface --> workbench
    iface -- "InterfaceBridge.hpp (standard types)" --> server
    workbench --> session
    main --> robot
    arm --> core
    main --> arm
    robot --> sinks
    robot --> models
    robot --> sources
    session --> sinks
    session --> models
    session --> sources
    sinks --> recording
    sources --> recording
    recording --> core
    recording --> terms
    models --> core
```

| Item | Role | Imports |
|---|---|---|
| `worldbolt.core` | Errors, stream description, frame, measures | standard library |
| `worldbolt.events` | What the engine does, told as it does it: the event, the stream a backend or a session publishes in and a view reads, the replay of events into totals (ADR-017, point 7) | core |
| `worldbolt.compute.inventory` | Processor, memory domains, accelerators; grouping of adapter views (ADR-012) | standard library |
| `worldbolt.compute.links` | Description and statistics of a measured link; probes of host copies and of direct reads | core |
| `worldbolt.compute.host` | What Linux and the processor say of the host and of the storage of a file | core, inventory |
| `worldbolt.compute.tensor` | The engine's operand, with its memory domain; its elements in host memory or held by an executor (ADR-006) | core, inventory |
| `worldbolt.compute.vulkan` | The views Vulkan drivers give of adapters; transfers between host memory and an adapter | core, inventory, links; the Vulkan loader, opened at run time |
| `worldbolt.compute.machine` | The inventory of the machine the program runs on, from the views of the system and of Vulkan | core, inventory, host, vulkan |
| `worldbolt.compute.sha256` | The digest that identifies a weights file | standard library |
| `worldbolt.compute.lanes` | Read lanes: how the bytes of a file reach memory, by its mapping or by direct reads, and the reader of a range or of the whole file (ADR-012) | core |
| `worldbolt.compute.safetensors` | Reading a weights file as untrusted input, through a read lane, whole or part by part, and the source a model takes its parts from | core, tensor, sha256, lanes |
| `worldbolt.compute.backend` | The operations of the engine; the reference backend that defines them | core, inventory, tensor |
| `worldbolt.compute.watched` | A backend in host memory, watched: each operation that succeeds is published as a kernel with its time; and a read lane, watched: each read that brought bytes is published with its time | core, events, inventory, tensor, backend, lanes |
| `worldbolt.compute.bricks` | Linear layer and two-layer perceptron, assembled into models | core, tensor, backend, safetensors |
| `worldbolt.compute.plan` | The program a model asks of a backend, the plan that puts it on an executor of a machine, and the choice among plans by measurement (ADR-012) | core, inventory, links, tensor, sha256, backend |
| `worldbolt.compute.splitplan` | A plan on one or two executors for a model made of blocks: who computes which, what moves at each step, its file, its identity and why it does not hold (ADR-012) | core, tensor, sha256, backend, plan |
| `worldbolt.compute.half` | A backend that keeps every tensor in 16-bit floats: the reference, with what it is given and what it gives rounded to the nearest half. No faster: there to measure what the precision costs | core, inventory, tensor, backend |
| `worldbolt.compute.avx2` | A backend whose linear layer uses 256-bit vector instructions | core, inventory, tensor, backend; `Avx2Kernels.cpp` through a plain header |
| `worldbolt.compute.vulkan.backend` | A backend that computes on an adapter a Vulkan driver shows; draws a matrix it holds and hands the image over; publishes what it does when given a stream | core, events, inventory, tensor, backend; the Vulkan loader, opened at run time |
| `src/compute/shaders/*.comp`, `precision.glsl` | The kernels of the Vulkan backend, compiled to SPIR-V when the project is built; those that read or write tensors are compiled twice, for 32-bit and for 16-bit floats (`precision.glsl`) | - |
| `worldbolt.events.file` | The events of a stream kept in a file: a writer that reads the stream a part at a time, as a view does, and a reader that gives the events back to be replayed | core, events |
| `worldbolt.terms` | The terms a weights file or a recording states for its use, read from its metadata, added up when several are used together, and told in words (ADR-022) | core |
| `worldbolt.recording` | Reading and writing `.wbrec` files (ADR-011) | core, terms |
| `worldbolt.sources` | `Source`; synthetic ultrasound phantom; replay | core, recording |
| `worldbolt.sources.nifti` | A NIfTI-1 volume as a stream of its slices (ADR-014) | core, sources |
| `worldbolt.sources.dicom` | A DICOM multi-frame image, or a folder of one series, as a stream (ADR-015) | core, sources |
| `worldbolt.sources.simulated` | Ultrasound frames from a physical model: point scatterers, a pulse, a receiver; the pose of the probe as an input (ADR-016) | core, sources |
| `worldbolt.models` | `WorldModel`; persistence; linear extrapolation; what a model may be told of an action, and shifted persistence, which uses one | core |
| `worldbolt.models.filter` | A reference predictor fitted as the stream goes: the next pixel as a weighted sum of those around it in the last two frames; and the same fitted on the last frames only, place by place | core, models |
| `worldbolt.sources.metaimage` | A source that reads a MetaImage file frame by frame: elements that follow a header of text, compressed or not (ADR-019) | core, sources, sources.inflate |
| `worldbolt.sources.png` | A source that reads a PNG image, or a folder of them as a series; greys only (ADR-023) | core, sources, sources.inflate |
| `worldbolt.sources.camera` | A camera joined to the machine as a stream: the newest image, its greys, its own numbers and times. The interface of the kernel is behind one function, in a file of its own; a build for another system refuses (ADR-024) It says when each image was taken and how many were missed | core, sources |
| `worldbolt.card` | Finds printed cards in a grey image, and tells in millimetres how far one went between two images (ADR-027). It opens no camera and knows no arm | core |
| `worldbolt.sources.inflate` | The decoder of the zlib format, for compressed MetaImage files and PNG images; it only reads (ADR-019, ADR-023) | core |
| `worldbolt.models.vision` | An image encoder made of the blocks of a transformer, assembled from bricks under the names its publisher gave its tensors, those of DINOv2 or those of BEiT, whose attentions add a number for two places apart: not a world model, the model the operations of a transformer enter the engine for | core, compute, models.transformer |
| `worldbolt.models.video` | A video encoder made of the same blocks, whose attentions are told the time, the row and the column of their tokens by turning queries and keys, and its predictor, which gives the tokens of places that were not seen from those of places that were: a world model of the latent space, whose predictions are no images and which is not scored as a `WorldModel` | core, compute, models.transformer |
| `worldbolt.models.transformer` | The block of a transformer and the normalisation of rows, with the names of their layers given: what the two encoders are made of | core, compute |
| `worldbolt.models.learned` | The patch predictor: a learned model assembled from bricks, in four formats of weights: told nothing; told the motion of the probe, by which it first displaces its frames; told it and seeing a margin around its patches; and told it and starting from what a filter predicts. Given a stream of events, it says what each of its bricks took, and never reads it. Each of its three bricks may be on a backend of its own: the model carries what passes from one to another | core, events, terms, models, models.filter, compute |
| `worldbolt.training` | The workshop's own trainer of the patch predictor (ADR-018): the model as plain arrays, the derivative of its loss written by hand, for one frame ahead or for several carried in the latent space, the optimiser, and a training that is the same for a seed on any number of threads. Not a part of the engine: no backend, no card | core, models, models.filter, models.learned, compute (tensors, to give its weights) |
| `models/patch-predictor-v1.safetensors` | The weights of the patch predictor: a configuration item (ADR-013) | - |
| `tools/weights/worldbolt_weights.py`, `tools/weights/catalogue.json` | A tool, outside the executable: finds, fetches and inspects weights published by others, with the catalogue of where the weights of the bibliography's models are (ADR-013) | Python's standard library; the Hugging Face Hub over HTTPS |
| `worldbolt.sinks` | `Sink`; recording sink; metrics sink; how old the frames of a source that does not wait are | core, recording |
| `worldbolt.robot` | The simulated arm that holds the probe, the probe as it holds it, and the guidance by the frames (ADR-007) | core, sources, sources.simulated, models, sinks; MuJoCo, linked |
| `worldbolt.arm` | A real arm on a bench, read and not moved (ADR-025): the list of what it may be asked, the way to it, which takes a question of that list and no text, the reading that stops for good at an answer amiss, and the moves it would be given, as words. The serial port is behind one function, in a file of its own; a build for another system refuses | core |
| `worldbolt.mover`, `worldbolt-arm` | What moves a real arm (ADR-026), **in Class B**: the only things that can be sent, the gate that holds the limits, the stop. It is a program of its own, built only with WORLDBOLT_ARM_MOVES, that is told lines on its input and says lines on its output | none: the standard library only |
| `worldbolt.session` | Runs a source, a model and sinks step by step | core, sources, models, sinks |
| `worldbolt.app.options` | Command line parsed into a value | core |
| `worldbolt.app.engine` | Prepares a learned model for the machine: its program, the plan of each backend allowed, a measured step on each when the choice is the workshop's | core, compute, models, models.learned, options |
| `worldbolt.app.probe` | The text of `worldbolt --probe` | core, compute |
| `worldbolt.app.arm` | What one reading of a real arm gave, and the text of `worldbolt --read-arm` and `--arm-would-go` | core, arm |
| `worldbolt.app.card` | The text of `worldbolt --measure-card`: measures when a person asks, and says none when the still card moved | core, sources.camera, card |
| `worldbolt.app.workbench` | A session driven step by step, each step as 8-bit images | library, options |
| `Interface.cpp` | Adapts a workbench to the interface boundary | workbench, `InterfaceBridge.hpp` |
| `InterfaceServer.cpp` | Serves the page and its three functions | WebFront, `InterfaceBridge.hpp` |
| `app/ui/workshop.js` | The page, embedded in the executable | - |
| `worldbolt.app.run` | What a run of the command line is made of, a source, a model, a session and its sinks, and its summary: driven to its end at once, or step by step under a window | library, options, engine |
| `worldbolt.app.shown` | What a window shows of a session: a sink that keeps the observed frame and the prediction on the adapter that draws, and the scene of three images drawn from them | core, compute, models.learned, sinks |
| `worldbolt.app.conductor` | Conducts a session a window shows: its beats, its pause, its single steps, its restarts with the same model or another, the recordings asked from the window; keeps what is shown and the errors of the last steps | run, shown, engine |
| `worldbolt.app.places` | Where the panels of a window were left, kept in a file of the user's configuration | core |
| `worldbolt.app.devices` | The devices of an experiment as a window shows them: the view of the simulated arm, that of the recorder of a session, and what stands in the first window for a device that was taken out into a window of its own | core, robot, compute, shown |
| `worldbolt.app.armed` | What the window does with the program that moves a real arm: starts it when a person arms the arm, asks it one move at a time, passes on that the window is alive, asks for the stop, keeps everything it says. It is in Class A and holds no limit: that program checks again what it is asked, and stops when it hears nothing | core, arm; `worldbolt-arm`, started as a process |
| `worldbolt.app.cardwatch` | A camera that watches two cards beside a real arm, on a thread of its own: reads what moves were made and tells what it saw of each. It commands nothing | core, sources.camera, card, app.card, app.armed |
| `worldbolt.app.cardguide` | How the directions of a real arm lie in the image of a camera, and which move brings its card above a printed target (ADR-028). It computes only, and reaches no arm and no camera | core, card |
| `worldbolt.app.armguide` | Leads a real arm above a printed target while a person holds a control down (ADR-028): told of each image and that the control is held, it asks for one move at a time and stops the arm. It has no thread and no timer | core, card, arm, armed, cardwatch, cardguide |
| `worldbolt.app.armdevices` | Which arms and cameras are plugged in, by the names that the system has read, and what a person chooses of these. It opens no device | core, sources.camera |
| `worldbolt.app.realarm` | A real arm in the window: its readings, on a thread of their own, and its view, armed or not. It is no part of the session, which does not know it | core, arm, compute, app.arm, armed, shown, devices |
| `worldbolt.app.experiment` | An experiment as data: what defines a session as options of the command line, its file, the digests of what it reads and what it measured; a session run again from it | core, sinks, compute (sha256, splitplan), options |
| `worldbolt.app.videoahead` | Scores a video model in its latent space on clips of a source, beside predictors that learn nothing | core, sources, terms, models.video, compute, options, engine, encoder |
| `worldbolt.app.videophase` | Asks the tokens of a video model for the phase of the simulated cavity, by a straight line, beside the pixels they are made from | core, sources, sources.simulated, terms, models.video, compute, options, engine, encoder, latents, videoahead |
| `worldbolt.app.encoderphase` | Asks the tokens of an image encoder for the phase of the simulated cavity, by a straight line, from one image and from two, beside the pixels they are made from | app.encoder, app.latents, models.vision, models.video, sources.simulated |
| `worldbolt.app.encoder` | Where an image encoder is computed on this machine: what it asks of a backend, a plan on each backend offered, and the choice on the measured time of one encoding; the same for a video encoder, for a video of a stated shape | core, events, models.vision, models.video, compute, options, engine |
| `worldbolt.app.explained` | The facts and the figures of a session as a window lists them, each with where it comes from: what counted or measured it, and when | core, events, sinks, engine, shown, devices, conductor |
| `worldbolt.app.trainingwatch` | A training that is watched: the trainer's own training on a thread of its own, started and stopped by whoever watches, what it tells as it goes, and its drawing | core, training, compute, shown, devices, train |
| `worldbolt.app.errorplaces` | Where the error of a model is: by how far a pixel is from the edge of its patch and by how much the image changed around it, beside the references | core, sinks, models.learned, compute.backend, app.options, app.run |
| `worldbolt.app.guided` | A guided path through the experiment a window shows: five stations from the frames to the arm, each explained with the lines of the session, and their drawing | core, events, sinks, compute, shown, devices, modelview, conductor, explained |
| `worldbolt.app.dataset`, `worldbolt-data` | A published set brought in as recordings: its manifest, the check of every file against its digest, a recording for each sequence whose stream names its set, and an index. It fetches nothing (ADR-020) | core, sources, sources.metaimage, sources.png, recording, compute (sha256) |
| `worldbolt.app.experimentview` | The experiment a window shows as what it is made of, the choices a window offers of it, and what each choice makes of the options | core, compute, sources.dicom, options, shown, devices, conductor, experiment |
| `worldbolt.app.graphview` | The session as a graph placed on the hardware: a row for each backend, each brick of a learned model where it is computed, what is moved between them, the sources, the models, the weights files, the trainer and the outputs that can be joined, the loop the arm closes, and the control of the window that each place stands for | core, compute, options, shown, devices, modelview, conductor, experimentview |
| `worldbolt.app.graphtext` | The same graph written as a Mermaid flowchart, less what could be joined and is not, for a session made ready with no frame run | core, options, run, modelview, conductor, graphview |
| `worldbolt.app.compared` | A second predictor, which learns nothing, run beside the model of a session as a sink of it, and what the two did on the frames both had predicted | core, models, sinks |
| `worldbolt.app.eventsread` | A run told again from the file of its events: its figures, its steps, the longest, and one step event by event | core, events, events.file, app.engine |
| `worldbolt.app.eventsview` | The view of a run told again: its steps as bars, one of them over its own time, whole or played | core, events, events.file, compute, app.engine, shown, devices, eventsread |
| `worldbolt.app.modelview` | The learned model as its bricks, with the size of what passes between them and, where the model said it, what each brick took, as a window shows it; and what passed between them for the last prediction, followed while someone looks | core, events, models.learned, compute, shown, devices, sinks, latentview |
| `worldbolt.app.latentview` | The latents of a learned model as a window shows them: the directions they vary most along, the trace a session keeps of them while someone looks, and their drawing | core, models.learned, sinks, compute, shown, devices |
| `worldbolt.app.videoview` | The tokens of a video model as a window shows them beside a session: the trace that follows it on a thread of its own while someone looks, and their drawing | core, sinks, terms, models.video, compute, options, engine, shown, devices, encoder, latentview, videoahead |
| `worldbolt.app.machineview` | The machine as a small view that floats over a session: its survey, with the links measured at rest when the window opens, and its drawing, a picture for each part, the way of the data of a step, links as wide as their measure, where the model is computed, what moves, and the time of a step with its longest part | core, events, compute, shown |
| `worldbolt.app.linksview` | The links of the machine by the size of a transfer: a curve through the measures of each, and the size the session moves its bytes by marked on it | core, events, compute, app.engine, shown, devices, machineview |
| `SessionScene.hpp` | The scene of a session as a window asks for it: its rows, its captions, its controls and what using one does, its chart, the views that float over it and what is drawn of them. A header, because `NativeWindow.hpp` is one; it needs no window, and the scenarios of the scene include it | conductor, explained, guided, experiment, places, machineview, trainingwatch, `NativeWindow.hpp` |
| `SessionWindow.cpp` | `worldbolt --view`: gives a conductor its beats from a thread, at the rate of the source, and gives the window the scene of that session | `SessionScene.hpp`, `NativeWindow.hpp` |
| `NativeWindow.cpp` | The native window, of WebFront's GTK adapter, for any scene: validates the import of the adapter's images, qualifies the page over the scene, gives each window images from a thread of its own, opens the window of the source, serves the page its rows; asked to, prints what that cost | WebFront, `NativeWindow.hpp` |
| `app/ui/window.js` | The page of the window: a panel over the scene or beside it, and the captions of the scene; embedded in the programs | - |
| `NativeTrial.cpp` | The trial of the native window (ADR-017), a program of its own: its command line and its scene, a loop of frames of the simulated source held on an adapter | core, sources, compute, engine, `NativeWindow.hpp` |

Of the compute engine (ADR-006, ADR-012), what exists: the inventory with the adapters the kernel
and Vulkan drivers show, the links of the host and of each card, the tensor, the operations one
model needs on the reference backend, on an AVX2 backend and on a Vulkan backend that computes on
a card, two bricks, the reading of weights, and the execution plan of one executor: a model's
program, what its plan keeps in each memory and moves over each measured link, the refusal of a
plan that does not hold, the choice among plans by the measured time of a step, and a plan on two
executors for an image encoder, kept and run again. What does not: plans across several cards,
or across executors for a model that predicts, executors that announce which operations they
accept. The links are measured for the view of the machine, at rest and under load, and kept from one
run to the next; no plan relies on one that was kept. Weights reach memory through a read lane, the
mapping of the file or direct reads; what is not there: a fast path of a particular operating
system, a lane chosen by measurement, reading only part of the weights, and reading them straight
into the memory of a card. The whole file is still brought into host memory. The one learned model runs on one
backend, in host memory or on one adapter, named on the command line or chosen by measurement when
the workshop starts.
The engine tells what it does (ADR-017, point 7): a backend on an adapter, a watched backend in
host memory and a session publish events into a stream they are given, and know nothing of who
reads it. The stream keeps the latest 65,536 events and the totals of all. Today its one reader is
the summary of `worldbolt --events`. A watched backend also
publishes the host memory of the tensors it was given and of those it computed, as it is taken
and given back. What is not published: the memory of anything else of the program, the file of
the weights as it was read and the frames of a session among them; the time of one kernel on an adapter, which is
only known for its batch; the links of ADR-012, which an event does not name: an event says the
memory domain bytes went to or came from. A run is replayed from its events in memory; they are
not written to a file.
The simulated robot is a sink paired with what the simulated source asks for the pose of its
probe (ADR-007): they share one simulation of the arm. The page does not show the arm.

The native application that is the workshop's main objective (ADR-017) is begun. What exists:
`worldbolt --view` shows a session in a window of WebFront's GTK adapter, its observed frame, its
prediction and their difference drawn on a card by the Vulkan backend (REQ-CMP-33) from tensors
kept there by a sink (`worldbolt.app.shown`), under a panel of a page that shows the figures of the
session and what the engine published of it. The same window serves `worldbolt-native-trial`,
which measures what showing costs. The window file includes WebFront and is compiled without
modules, as the server of the browser page is; neither knows the other, and each is reached
through a plain header. A conductor (`worldbolt.app.conductor`) runs the session beat by beat,
pauses it, steps it once and starts it again with the same model or another; the window's page
shows the controls the scene describes and sends back which was used, and draws the error of the
last steps from points the scene scaled. Where the panels were left is kept in a file of the
user's configuration (`worldbolt.app.places`). The window also shows the machine
(`worldbolt.app.machineview`), as a small view that floats over the session: the page has a
panel for it, which the user unfolds, moves and resizes, and tells the scene where the panel is;
the scene draws the view there, over its images, from boxes and lines (REQ-CMP-34), and the page
writes its words in the panel, at the places the scene gives in fractions of the view. The
machine is surveyed and its links measured when the window opens; what moves, where the model is
computed and what a step takes are what the engine publishes. A device of the experiment, the source, the simulated arm or the
recorder of a session (`worldbolt.app.devices`), is taken out of the first window into a window of its own and brought
back, from the interface: the scene says which views it wants in windows of their own, and the
window file opens and closes a window for each, telling the scene when its user closed one. A
view is named by a word, which is also the address of its page. What does not exist: the view of
the latents, the graph of an experiment, the pointer going to the scene. The window does what the browser page of `--ui` does, except that it does not
write the sequence number of a frame; the page stays until that is decided. The requirements are
in section 9 of the SRS.

## 2. Interfaces (§5.3.2)

| Interface | What crosses it | Contract |
|---|---|---|
| `Source::next` | One frame, or an error | Frames in order; `EndOfStream` after the last, at every later call |
| `WorldModel::observe` / `predict` | A frame in; a predicted frame out | `NotReady` until enough frames were observed; a prediction carries the sequence number and time of the frame it predicts |
| `Sink::consume` / `finish` | The observed frame and the prediction made for it, or none | References valid during the call only; `finish` once |
| `Session::step` | - | Predict, then consume, then observe (ADR-005) |
| File of link measures | The measures of the links of a machine, each under the digest of what was measured, with its day | Layout at the top of `src/compute/Measures.cppm`; `worldbolt/link-measures` in the user's cache; a file that is not sound is not believed |
| Events file | The events the engine and a session published during a run, one a line, as text, with the names their numbers stand for | Layout at the top of `src/core/EventsFile.cppm`; written by `--events-file`; treated as untrusted on reading |
| `.wbrec` file | A stream description and its frames, each with the action that led to it when the session was told one | ADR-011; version 3 when its data comes with terms (ADR-022), otherwise version 2 is written, versions 1 and 2 are read; treated as untrusted on reading |
| NIfTI-1 volume (`.nii`) | Voxels and their geometry; nothing of the file's text | ADR-014; treated as untrusted on reading; real data unless stated otherwise |
| DICOM image, or folder of one series | Pixels, and the few elements that describe them; nothing about the patient | ADR-015; treated as untrusted on reading; real data unless stated otherwise; the identity the file carries is the user's responsibility |
| `ProbeMotion` | The pose of the probe at each frame of the simulated source | A script, or the simulated arm: asking for a frame lets simulated time pass until that frame |
| `ActionSource`, `WorldModel::act` | What was done to the scene between two frames: how far the probe was moved | Told to the model before each prediction, after the source gave the frame; a model may ignore it (ADR-007) |
| MuJoCo | The model of the arm as text, commands, time steps; the place of the tip | Linked; confined to `RobotMujoco.cpp`; its version is named with every result of the arm |
| Weights file (safetensors) | Named tensors of 32-bit floats and text metadata | ADR-013; treated as untrusted on reading; identified by its SHA-256 |
| The Hugging Face Hub | Lists of repositories, their files and digests, their stated licences; the files themselves | Reached by the weights tool only, never by the executable; over HTTPS, with no account unless the user sets a token; a file is kept only when its digest is the one the Hub gives |
| Execution plan | A text, and an identity of 12 hexadecimal digits | The same for the same program on the same executor; printed with every result of a learned model (ADR-012) |
| `Backend` | Tensors in, a tensor out, for each operation; `place` and `fetch` between host memory and where the backend computes | Operands placed on the backend or produced by it, and of its element type; shapes checked; no operand is modified |
| `bridge::Backend` | Description, step reply, outcome, as standard types | One call at a time; the server serialises calls |
| Bridge to the page | Three functions: `workshop.describe`, `workshop.step`, `workshop.restart` | Field order documented in `InterfaceServer.cpp` and `workshop.js` |
| Command line | Options as text | `worldbolt --help`; anything else is refused with exit status 2 |
| Linux and the processor | CPUID, `/proc/meminfo`, `/sys/devices/system`, `/sys/dev/block`, `statfs` | Read only; a value that is absent or unreadable is left absent |
| File given to `--probe-read` | Bytes read directly, bypassing the page cache, and through its mapping | Only read, with the user's rights |
| `ReadLane` | Requests in, each a range of a file, a destination and a ticket; completions out | Exactly one completion per accepted request; the destination stays valid until its completion is handed out; a lane that goes away writes nothing afterwards |
| Vulkan loader and drivers | Adapter properties; buffers and copy commands for the transfer probe; for the backend, buffers, compute pipelines built from the kernels, and batches of commands | Opened at run time by name; absent or refusing, they give a reason. Their types stay in `VulkanLoader.cpp` and `VulkanBackendDriver.cpp` |
| `/sys/bus/pci/devices` | Class, vendor, device, driver and memory of display adapters | Read only |

Errors cross every C++ interface as `Result<T>` (`std::expected<T, Error>`). No interface of the
library throws on purpose.

## 3. Segregation (§5.3.5)

- **The interface is segregated from the experiment.** WebFront is included by one translation
  unit, compiled as a separate target without C++ modules, which imports no module of the workshop
  (ADR-004). What it shows comes through `bridge::Backend`. The experiment builds, runs and is
  tested with the interface switched off (`WORLDBOLT_BUILD_UI=OFF`).
- **The page computes no figure of the experiment** (ADR-004, hazard H-04).
- **Vulkan is confined to two translation units**: `src/compute/VulkanLoader.cpp` for the views
  and the transfer probe, `src/compute/VulkanBackendDriver.cpp` for the backend. They share
  `VulkanSession.hpp`, which opens the loader and is included by nothing else. The rest of the
  engine sees plain values (`VulkanAdapterFacts`, `Link`) and tensors whose elements it cannot
  read. A build without the Vulkan headers compiles `VulkanAbsent.cpp` and
  `VulkanBackendAbsent.cpp` in their place, with the same functions; a build with the headers and
  without a shader compiler has the views and the probe, and a backend that says why it is absent.
- **Code compiled for AVX2 is confined to one translation unit** (`src/compute/Avx2Kernels.cpp`),
  the only file built with `-mavx2 -mfma`. It uses nothing of the standard library, so that no
  inline function compiled for AVX2 can be picked by the linker for the rest of the program. It is
  reached through `Avx2Kernels.hpp`, and only by a backend that `Avx2Backend::create` has agreed
  to build after reading the inventory.
- **MuJoCo is confined to one translation unit** (`src/robot/RobotMujoco.cpp`). The rest of the
  workshop sees an arm that takes a command and says where its tip is. A build without MuJoCo
  compiles `RobotAbsent.cpp` in its place, with the same functions.
- **Tests are segregated from the product**: SpecLab is linked by test executables only.
- The layering of the library is a rule (ADR-005) visible in each module's imports. Nothing checks
  it mechanically yet beyond the build: a forbidden import that compiles would go unnoticed.

- **What moves a real arm is a separate program** (`mover/`, ADR-026). It imports no module of the library and links none of its dependencies; `worldbolt` links nothing of it. What it is asked comes
  as text through a pipe and is checked again. This segregation is what keeps the rest in Class A: a fault elsewhere cannot write in its memory, and one that asks for anything gets at most a move within the limits.
  Its code is also built into the program of its scenarios, `mover_spec`, which opens pseudo-terminals only.

No other segregation is required for risk control at Class A; the others are kept because the planned items
(an inference engine, a physics engine) will need the same pattern.

## 4. SOUP (§5.3.3, §5.3.4)

See [`SOUP.md`](SOUP.md) for what is asked of each item and what it needs. In the delivered executable: the C++ standard library, WebFront, stdnet
and stdexec. The last three are absent from a build without the interface. The Vulkan loader and
the graphics drivers are not in the executable: they are opened when the probe or a Vulkan backend
asks for them. MuJoCo is linked as a shared library when the build has the simulated robot: the
executable then needs it to start. The kernels of the Vulkan backend are in the executable, as the SPIR-V words the
shader compiler produced from the project's own sources.

## 5. Verification of the architecture (§5.3.6)

- The requirements of the SRS map to items: sections 1 to 5 to the library modules of the same
  names, section 6 to the application.
- The interfaces above are exercised by the scenarios of `tests/`, through fakes for `Source`,
  `WorldModel` and `Sink` in `session_spec`.
- The scene of a session, what it says can be done, what doing it does and what it draws of the
  views that float, is asked without a window by the scenarios APP-WINDOW-001 to APP-WINDOW-003,
  on a machine with a card.
- Not verified: the pages (by hand only), the order of the fields between the bridge or the
  scene and its page (by reading), the window itself (by hand, as the usability engineering file
  lists), the layering rule (see above).
