# Roadmap

Written on 2026-12-24. It says where the workshop is going, what stands between here and there,
and in what order. **It gives no dates**: nothing in the project measures how long its work
takes, and a date here would be invented.

## Where it is going

> A native window application, rendered with Vulkan, in which all the bricks of the use, the
> training and the applications of world models are assembled and laid out. A modern, reactive
> interface turned towards the graphical display of what inference and the simulated outputs
> produce. A didactic tool: it shows the hardware that takes part, a processor, a disk, a
> graphics card, the links between them with their throughputs and their limits, and where
> inference takes place; it makes notions such as the latent space visible. Translucent panels
> are moved above the visualisations, or detached into secondary windows; a panel that can be
> detached is one that stands for something physical, such as a simulated input or output.

This is the main objective ([ADR-017](adr/ADR-017-native-application.md)). Everything below is
judged by whether it brings that application closer, or gives it something true to show.

## Where it is

| | Exists today | Shown to the user as |
|---|---|---|
| Sources | Synthetic pattern, simulated ultrasound in many scenes with a probe that moves, recordings, NIfTI, DICOM, MetaImage sequences, PNG images, a camera | Three images in the native window, the source in a window of its own |
| Models | Persistence, linear extrapolation, shifted persistence, a filter fitted as the stream goes, on all its frames or on the last ones, a patch predictor in nine versions | A choice in the window, its error with where it comes from, its bricks, its latents |
| Engine | Its own: reference, AVX2, Vulkan and half-precision backends; the inventory of the machine, measured links, a plan of one executor, read lanes, a stream of events | A view of the machine in the window; a file of events |
| Outputs | Measures, recordings, a simulated arm guided by the frames, an experiment as a file | A view of the arm in the window, and a window of its own |
| Training | The workshop's own trainer, `worldbolt-train`, on the processor; a Python script for the first three versions | Started and followed from the window |
| Weights from elsewhere | Found, fetched and described; two image encoders, DINOv2 small and USFM, and a video model, V-JEPA 2 ViT-L, are computed by the engine | Text |

The distance to the objective is now in what the window cannot do yet: assemble an experiment,
show a model across several memories, and be followed by someone who never saw it.

## How the tracks depend on each other

```mermaid
flowchart LR
    subgraph A ["A. The native application"]
        A0["A0 Trial: one window"] --> A1["A1 Scene renderer"]
        A1 --> A2["A2 Panels"]
        A2 --> A3["A3 Device panels, detachable"]
        A2 --> A4["A4 Machine view"]
        A2 --> A5["A5 Inference view, latent space"]
        A3 --> A7["A7 Simulated outputs"]
        A4 --> A6["A6 Assembly"]
        A5 --> A6
        A6 --> A8["A8 Training view (done)"]
    end
    subgraph E ["E. Engine"]
        E1["E1 Events of the engine"] --> E2["E2 Stored measures, under load"]
        E2 --> E3["E3 Plans on several executors"]
    end
    subgraph T ["T. Training on the simulated source"]
        T1["T1 Versions 2 and 3 (done)"] --> T2["T2 Many scenes (done, one cavity each)"]
        T1 --> T3["T3 Actions in training"]
        T3 --> T4["T4 Judged in the loop"]
        T2 --> T5["T5 Latents that mean something (done, probe in place)"]
        T4 --> T7["T7 Training from the workshop (partly done)"]
    end
    subgraph D ["D. Data"]
        D1["D1 Import path"] --> D2["D2 A first real set"]
        D2 --> D3["D3 Real probe motion"]
    end
    subgraph W ["W. Weights from elsewhere"]
        W1["W1 Find, fetch, describe (done)"] --> W2["W2 Operations of a transformer (done)"]
        W2 --> W3["W3 A published model reproduced (done, one model, one image)"]
    end
    E1 --> A4
    T5 --> A5
    W2 --> A5
    T3 --> A7
    T7 --> A8
    D3 --> T3
    E3 --> W3
```

## Track T. Training on the simulated source

What was learned so far ([models](../models/README.md)): a model trained on the simulated source
beats persistence on it by a third; trained on one source alone it fails on the other; **as a
guide for the arm the best of them only equals persistence**; and a model can have a lower image
error than persistence and be a worse guide. The track follows from those four facts.

| Epic | Goal | Done when |
|---|---|---|
| **T1. Versions 2 and 3** | Train on the simulated source, alone and with the synthetic one | **Done.** Version 3 beats persistence on both sources |
| **T2. Many scenes** (done, with one cavity a scene: version 6 is below both persistences on each of 16 recordings of 8 scenes it never saw, where a model trained on one scene is on 12, and so is one trained on as many recordings of that one scene; the gain is 4 % on average. A second cavity, which does not pulsate and is carried by the tissue: drawn, tested against its physics, and measured on models that never saw one, which hold; a training that saw some, beside a control that saw as many recordings with one cavity, is not better by anything that can be told, and no version was made of it. Up to four cavities, one of which pulsates: drawn and tested against their physics, and version 6 holds on seven unseen scenes of four. Two that pulsate, each by its own cycle: drawn and tested against their physics, and version 6 holds on seven unseen scenes of it; no model was trained on any) | The simulated source has one scene, and seeds change only its texture. Vary what a scene is: the place, size and number of cavities, their motion, the probe's frequency and beam, the attenuation | A model trained on some scenes beats persistence on scenes it never saw. The held-out set is scenes, not seeds |
| **T3. Actions in training** (done) | No learned model is told how the probe moves. Recordings carry the action of each frame (a second version of the recording format, ADR-011); the predictor takes it as an input | On tissue that stays in place under a swept probe, the learned model beats shifted persistence, which is the reference of its kind (0.0010 today, against 0.0027 for persistence). **Done:** recordings of version 2 keep the action of each frame (ADR-011); version 4 of the patch predictor is told the motion of the probe and is at 0.00095 there, and a third below shifted persistence under a probe swept over a pulsating cavity (MOD-LEARNED-011). It was trained by the workshop's own trainer, with no framework (ADR-018). **Not done:** as a guide for the arm it does not beat persistence, which is T4 |
| **T4. Judged in the loop** (done; its criterion restated; a guide that anticipates goes under the floor, without a learned model where the drift is regular, better with one where it is not: ADR-007) | A trial of 6,000 steps looked better than persistence on images and guided worse. The training tool runs each candidate in the simulated loop and reports the task measure beside the image error; weights are chosen on both | A learned model guides the arm better than persistence: under 0.19 mm off centre in the conditions of ADR-007, which none does today. **Done:** `worldbolt-train --loop` judges each candidate in the loop and chooses on both measures; `--judge` judges any weights over several seeds. Version 5 guides better than persistence on average: 0.201 mm against 0.208 mm over 16 seeds, -0.007 ± 0.002 seed by seed, and -0.003 ± 0.002 over 16 others. **The criterion was restated:** 0.19 mm was one seed, which does not tell two guides apart; and over 16 seeds the frame just acquired, with no delay, guides at 0.195 mm, which is the floor of what predicting that frame can reach. Going under that floor takes a guide that anticipates from where the arm is: version 7 does at 0.149 mm with the frame it predicts for a probe that stays, and shifted persistence at 0.122 mm with a line through where the cavity was (`--anticipate-by`, ADR-007). Under a drift that is not regular the learned model does better than that line without one: 0.244 mm against 0.347 mm on the hardest tried. The arm can be made to face a command that comes late and a cavity that leaves the image plane, both measured in ADR-007: with commands 4 frames late version 9 leaves 23 % less than persistence, and out of the plane, on a regular drift, no learned version was shown to do better: versions 5, 7 and 9 did worse on 32 seeds, which 32 others did not show again for version 7, the only one judged twice; a training on recordings in which the cavity leaves the plane did not make a better guide there, and no version was made of it; a guide that learns can go on while the cavity is out of sight. **Not done:** a drift taken from a recording of breathing |
| **T5. Latents that mean something** (done; under a probe that moves, a prediction is carried but no version was trained so) | The predictor's latent is trained to serve a decoder. Train the prediction in the latent space over several steps, and expose the latents of a run: per patch, per frame | The latents of a run can be read by a view, and a measure says what they hold: the phase of the cavity's cycle can be told from them, or it cannot. **Done:** the model gives the latents of a step, per patch, to whoever asks (MOD-LEARNED-013), and `worldbolt-train --latents` asks them for the phase: from two frames it is told to about 5 degrees, from one it is not, and the latent the model predicts holds it by itself; the pixels tell nearly as much (APP-LATENT-002). The latents are shown (A5). The prediction is trained in the latent space over three frames (version 7, `worldbolt-train --latent-steps`): on scenes no training used it is 4 % nearer than version 6 three frames ahead, and 2 % further one frame ahead (`worldbolt-train --ahead`). Asked while the probe moves, the latents tell the phase as well as when it stays, whether the model is told the motion or not (`worldbolt-train --latents --probe-sweep`, APP-LATENT-003). Under a probe that moves, a prediction is carried as seen from where the first step left the probe, and what comes out is displaced (MOD-LEARNED-025): on eight swept scenes no training used, version 7 is 36 % under the last frame displaced, three frames ahead. A guide uses frames ahead (T4). **Not done:** a training ahead under a probe that moves |
| **T6. From simulation to acquired images** (done, with a result that is modest: version 8, trained on both, is below persistence on four volunteers it never saw, by 11 to 22 %, where the simulated-only control is on three of four, by 7 % at most; a linear filter fitted on the same images does better than both; version 9, which starts from such a filter, is below version 8 on five volunteers nothing had used, by 2 to 3 %, and still 4 to 13 % above a filter fitted on the sequence itself, `models/restricted/README.md`) | With track D: train on simulation, measure on real sequences, then train on both | The figures of a simulated-only model and of a mixed one on a real held-out set, whatever they are |
| **T7. Training from the workshop** (started, stopped and followed from the window: done; the record on training in the engine: ADR-021, accepted: the engine does not learn yet) | Training is a script run by hand. First the workshop launches it and shows it: the data, the loss, the candidates. Then a decision, with its own record: does the engine learn (differentiation, optimisers), or does training stay outside (ADR-006, point 8) | A training is started, followed and compared from the application; the record on training in the engine is written |

## Track D. Data

A survey of what can be downloaded is in [datasets](datasets.md): 34 sets, their access and their
licences as stated on the day. None was downloaded.

| Epic | Goal | Done when |
|---|---|---|
| **D1. Import path** (a reader of MetaImage sequences, compressed or not: done; one of PNG images, greys only: done, and a set of sequences of them imported (ADR-023); a set imported from files already fetched, each checked against the digest its manifest states, as recordings that name their set, its version and its licence, with an index, and its manifest written from its folder: done (ADR-020), and tried on two sequences of a published set; fetching, which the workshop leaves to its user, and the other formats: not done) | A tool like the one for weights: fetch a set at a pinned version, check it, record its licence, convert it to recordings. Formats to read: MHA, HDF5, video. A recording says what it was made from, the codec included | A set is fetched and converted by one command, and every recording made from it names its set, its licence and what was lost on the way |
| **D2. A first real set** (begun: fourteen sequences of the forearm set of D3, one a volunteer, were imported and measured, and none of versions 1 to 7 is below persistence on any, `models/README.md`; version 8 learned from eight of them; no set was imported whole) | The gastric cine loops (1.3 GB, CC BY 4.0, healthy volunteers) were named first: they are MP4 and PNG files, which the workshop does not read. The forearm set (D3) is in a format it reads | The three reference predictors and the patch predictor are measured on acquired images for the first time |
| **D3. Real probe motion** (done on fourteen sequences: told the motion, versions 4 to 6 are worse on every one and version 7 on nine, the image following the probe by about half of what it goes, for a reason that is not known, `models/README.md`) | The tracked freehand forearm set (8.5 GB, CC BY 4.0): real frames with the pose of the probe for each. Feeds T3 | An action-conditioned model is measured on real probe motion |
| **D4. Ultrasound with a robot** | The ultrasound part of Open-H-Embodiment (CC BY 4.0): video with a robot's state and actions. Its action conventions are mapped to the workshop's arm | A model trained in simulation is measured on a real robot's sequences |
| **D5. Physics against measurement** (the speckle of the source against the whole law that theory gives it: done, SRC-SIM-013; against a measurement: not done, it needs raw data and a step that forms images from it) | The raw carotid data of Open-H-RF: a pulsating vessel under a linear probe. Compare the simulated source's speckle and motion with it before learning anything from it | ADR-016 gains the comparison it lacks (hazard H-31) |
| **D6. A decision on restricted licences** (done: ADR-022; version 8 is the first such file, under a licence that asks for a credit only) | Several of the largest sets are non-commercial and share-alike. What that means for weights trained on them is for the author to decide, not for a tool | A rule, written down, on which sets may feed weights that are committed |

## Track P. Devices that are there

Everything above is computed or read from a file. This track joins the workshop to devices: a camera, which moves nothing, then a
small desktop arm. It is on a bench, with a printed target: no patient, no tissue, no ultrasound. **Until P5 nothing real is moved**,
and the simulated arm keeps saying so afterwards: the two are never drawn or named alike.

| Epic | Goal | Done when |
|---|---|---|
| **P1. A camera as a source** (done, on one camera: ADR-024) | Frames of a camera, in greys, with its own numbers and times, through the interface of the kernel and no library | A session runs on it in text and in the window, and can be recorded and replayed |
| **P2. What comes late, what is missed** (done, on one camera: ADR-024) | The age of each image when it reaches the session and when its prediction is ready, and the images that were not taken, measured and shown | The window says how old what it shows is, and the figure is compared with a clock in the image |
| **P3. A decision on real effectors** (done: ADR-025) | What an arm may be asked and by whom, its limits of place and of speed, how it is stopped and what stops it unasked, its hazards; written before any code that could move it | The record is accepted by the author |
| **P4. An arm that is read** (done on one arm: read from the command line and in a panel of its own, with the moves it would be given, which are not sent: ADR-025) | The arm is identified and says where it is; the commands it would be given are shown and not sent. What asks nothing of a motor only | Its state is in a panel of its own, and a scenario shows that no command that moves it can leave |
| **P5. First moves** (done on one arm, in a small part of its box: on moves of 4 mm, the lengths that the arm says and that a camera sees agree within 0.20 mm on two axes and 0.37 mm on the third, once it is counted, by hand, that the card was nearer to the base than the point the arm speaks of, ADR-026, ADR-027. Directions are not compared. A missing answer stops the arm; **a missing image does not**, since no move depends on the camera before P6) | Small, slow, in a box, each asked for by the person who is there; a missing answer or a missing image stops it | Where it says it is agrees with what the camera sees, within a distance that is measured |
| **P6. A loop that is real** (how is decided in ADR-028; its first stage, a target that stands still while the arm goes to it, is built and was tried on an imitated arm and a painted camera only) | The camera guides the arm to a printed target that moves, by the frame just acquired, then by a predicted one | How far the target is left from the centre is measured for each guide, on the same moves |
| **P7. The simulation against the bench** | The same task in both, and the distance between the two; then a training on what the bench recorded | A model trained in simulation is measured on the bench, whatever the result |

P6 meets on a bench what T4 studied in simulation: commands that take time, and a target that is lost from sight.

## Track W. Weights from elsewhere

The tool, the catalogue and what the engine reads are in [`tools/weights`](../tools/weights/README.md).
Eighteen of the bibliography's 48 documents have public weights. **Three models of the
catalogue can be run**: two image encoders, DINOv2 small and USFM, and one video world model,
V-JEPA 2 ViT-L.

| Epic | Goal | Done when |
|---|---|---|
| **W1. Find, fetch, describe** | A tool for the Hugging Face Hub and a catalogue of the bibliography's weights | **Done** |
| **W2. The operations of a transformer** (done: normalisation of rows and attention with several heads, on the reference, AVX2 and Vulkan backends, with the image encoder that needs them, which is given a plan and a backend chosen by measuring one encoding) | Normalisation of a layer, attention with several heads, a product of matrices, a softmax, the embedding of patches and of positions. Each enters the engine as ADR-006 asks: with the model that needs it, on the reference backend first, then on the others within a stated tolerance | Each operation has its scenario against values computed independently, on the reference, AVX2 and Vulkan backends |
| **W3. A published model reproduced** (done for DINOv2 small, on one image: the engine is within 7e-5 of its publisher's code on every backend, among numbers up to 13; and on four others on a card, a simulated ultrasound frame among them; compared only where the weights were fetched) | DINOv2 small: 22 million weights, 84 MiB, Apache-2.0, in safetensors, already fetched once. An image encoder, not a world model: it is the smallest honest test that the engine computes what someone else trained | On an example computed by the framework that published it, the engine gives the same output within a stated tolerance, as it does for the workshop's own weights |
| **W4. A video world model** (begun: the encoder of V-JEPA 2 ViT-L and its predictor are computed by the engine as their publisher's code computes them, within 9e-5 and 2e-5 on a card, on 8 and 4 frames of one pattern; its tokens of the last frames of a session, and those it predicts, are shown in a window beside it, where a block pressed on an image is followed among them, and the predictions are scored beside two references when it is asked; it is given a plan and a backend chosen by measuring one encoding; its predictions are scored in its latent space, where on the workshop's own sources it beats the last tokens seen given again and not the mean of those seen; the phase of the simulated cavity is told from its tokens of the frames seen, to about 5 degrees, and only half told from those it predicts) | A V-JEPA 2 encoder (1.3 GB at the smallest): frames in time, another embedding of positions, and weights that no longer fit a small card whole. This is where plans across memories and weights read straight to a card become necessary (track E) | Its latents are computed by the engine and shown; a plan says where its weights are |
| **W5. A model for ultrasound** (the decisions are written, one for each of eleven models: [the catalogue](../tools/weights/README.md); the first candidate, USFM, is computed by the engine as the library of its port computes it, within 3e-6 on a card, on one pattern; from two images, its tokens tell the phase of the simulated cavity to 1.7 degrees, where the pixels tell it to 4.3) | No world model and no general encoder is both permissively licensed and in a format the engine reads. The first candidate is an image encoder, USFM, by its port in safetensors, under cc-by-nc-4.0: it needed a bias of attention by relative position. The nearest to the subject, EchoJEPA, waits for a licence stated by its authors | A written decision per candidate, in the catalogue: **done**. Then the first candidate reproduced as DINOv2 small was: **done** |

## Track E. Engine

What the application draws, the engine must first know and say.

| Epic | Goal | Done when |
|---|---|---|
| **E1. Events of the engine** (done, from a run and from a window) | The engine publishes what it does as it does it: bytes moved over which link, kernels run on which executor, the time of each part of a step, what each memory holds. A view reads that stream; the engine does not know it is watched (ADR-017, point 7) | A run can be replayed from its events, and their totals agree with the counters the scenarios already check. **Done** for a backend on an adapter, a watched backend in host memory and the parts of a step, replayed in memory (`worldbolt --events` reads it). Written to a file, they are read back and the run is told again, step by step, with nothing computed (`worldbolt --events-read`). In the window, such a run is shown beside the session, its steps as bars and one of them over its own time, played slowly when it is asked (APP-WINDOW-013). Each transfer is counted on the link of ADR-012 it went over, by its size |
| **E2. Stored measures, and measures under load** (kept for the view of the machine: done; each link measured under a load of the workshop's own, from the probe: done, and it is up to fifteen times slower on the development machine; shown inside each link in the view of the machine, when it is asked: done; kept with the load it was made under: done; kept for a plan: not done, since no plan relies on a link) | Links are measured at rest at every start and forgotten. Keep them with the identity of what was measured; measure them while the machine computes (ADR-012) | A measure is reused when the machine has not changed and made again when it has; a link has a figure under load |
| **E3. Plans on several executors** (the image encoder computed by two backends that are named, its tokens fetched from one and placed on the other, counted and measured: done; where to split it chosen by measuring each way that keeps a card within a budget: done; a plan that says so, is kept and is run again: done; the weights of the encoder from the disk to a card part by part, never whole in host memory, tried on a model larger than what the process was allowed: done; the host memory that reading takes in a plan on one executor: done; a session by a plan that was kept: done; a session shared between two backends, kept as a plan and run again by it: done; two cards: not tried, the machine has one) | One model across the processor and a card, or two cards; weights that go from the disk to a card without resting in host memory | A model that does not fit one memory runs, and its plan says what each transfer costs |
| **E4. Lower precisions** (measured: with every tensor kept in 16-bit floats the patch predictor loses under 0.01 % on images and under 0.0001 mm in the loop of the arm; on a card a backend holds its tensors and sums in 16-bit floats, two bytes an element; it was not measured to be faster) | Compute in 16-bit floats where an experiment tolerates it (ADR-006, point 3) | A model runs at two precisions and the difference is measured, on images and on the task |

## Track A. The native application

| Epic | Goal | Done when |
|---|---|---|
| **A0. Trial: one window** (run on 2026-12-24) | Decide the route of ADR-017 on a measurement: a window of WebFront's Linux adapter, a test scene rendered on the engine's device, a translucent panel over it, a second window detached | Run on the development machine: whether the engine's images are imported without a copy, whether the page can lie over the scene, at what rate frames are shown. ADR-017 is accepted for its route, or changed. **Run:** the import is validated, the page lies over the scene, 60 images a second are given at 0.46 ms each, a second window opens in under 0.1 s; the measures and what was not tried are in ADR-017, whose route the author accepted on them |
| **A1. Scene renderer** (done) | Draw on the engine's device: images as textures, lines, shapes, text labels left to the page. A frame computed on the card is shown without coming back to host memory | The observed, predicted and error frames of a session are in the window, and a scenario shows that no frame crossed to host memory to be drawn. **Done** for images: `worldbolt --view`, APP-SHOWN-001. Boxes and lines came with the machine view (CMP-VKB-006) |
| **A2. Panels** (done) | The interface as a page over the scene: translucent panels that are moved, resized and hidden, whose places are kept between sessions; the pointer goes to the scene where no panel is | Everything the browser page does today is done in the window; the statement of status and the origin of the data are on it. **Done:** pause, one step, start again, the choice of a model, the error over time; three panels moved, resized, folded and found where they were left. The pointer goes to the scene where no panel is, to pick a patch or a station of the path (APP-WINDOW-002). The observed image is named by the number of its frame while the session does not step, and by the oldest frame it can be of while it runs (APP-WINDOW-017). **Not done:** its own number while it runs: images change between two readings of the words of the page, and the scene draws no text |
| **A3. Device panels, detachable** (done for the source, the simulated arm, the recorder and a real arm that is read) | A source or a sink is a device with a panel of its own: the probe and its image, a recording, the arm, a recorder. Such a panel detaches into a window; the scene keeps the link drawn between the machine and it. Panels that analyse do not detach (ADR-017, point 5) | A probe's image and the arm's view are detached, moved to another screen and brought back, the session running. **Done:** the source and the simulated arm are taken out into windows of their own from the first window and brought back, the session running, with what stands for them and their link left where they were (APP-DEVICE-001 to 003); the recorder of a session that is recorded, with the last frames it wrote, their actions and the room it has (APP-DEVICE-006, APP-WINDOW-010). A recording that is replayed is the source, and is taken out as such. A recording is started and ended from the window, the session running (APP-WINDOW-011). **Not done:** trying it across two screens |
| **A4. Machine view** (a first view: done; what the engine holds on the card and in host memory against what each has: done; the links under load, when it is asked: done; several cards: done, on a machine described and not on a real one; what each link gives at several sizes: done) | The processor with its vector units, host memory, the disk, each card with its memory, and the links between them: each link as wide as its measured throughput, with the size it was measured at; what each memory holds against what it has; where the model is computed. Flows move when the engine moves bytes | Every number in the view is a measure of the engine with its day, and what was not measured is drawn as unknown. **Done:** a small view that floats over the session, opened from the interface: a picture for the source, the processor, host memory, the card, the window and the storage of the weights; links as wide as their measure at rest, with its size and its day in the rows under the view, or thin with the reason; where the model is computed; dots while something moves; the time of a step and its longest part, and what limits the session when something does (APP-MACHINE-001, 002). The links under load, and measures kept from one run to the next (E2). What the engine holds in each memory (APP-MACHINE-003, 004). Each card of a machine of several (APP-MACHINE-005). Each link at four sizes of a transfer, with the size the session moves its bytes by marked on its curve (APP-LINKS-001, APP-WINDOW-014). What was read of files, by the lane it came through, and which operations ask for a vector unit (APP-MACHINE-006). **Not done:** a machine of two cards looked at |
| **A5. Inference view and latent space** (the latents: a view, and a patch picked and followed; the bricks of the model, with the size of what passes between them: a view; what passes between them, shown at each prediction as one number for each patch; the time of each brick, on a backend of the processor and on a card, and where the rest of a prediction goes: done) | The model as its bricks, with what passes between them; the latents of the patches of a frame, and their path over time, projected to be seen; a patch can be picked in the image and followed in the latent space, and back | A user can see that two frames of the same phase of the cycle are near each other in the latent space, or see that they are not. The projection says what it loses |
| **A6. Assembly** (an experiment as a file the command line writes and reads, run again with the same figures: done; saved from the window as the session stands: done; changed from the window, its source, its scene, the number of its cavities, the motion of its probe, the simulated arm and its guide, its weights and its backend, then saved and run again with the same figures: done; a recording, a volume or an image chosen in the window among those of a folder, with what it does not say of itself: done; a series of images kept as a folder chosen there: done; an experiment of a folder opened in the window and compared with the figures it was saved with: done; one computed by a plan that was kept holds it: done; each brick of the learned model computed by a backend of its own, named on the command line or chosen in the view of the model: done; the session as a graph placed on the hardware, whose bricks are put on another backend by pressing a place: done; a source, a model, its weights, one to compare it with, the simulated arm and the recorder joined by pressing their places there: done; the trainer joined there: not done) | Sources, models, sinks and the trainer as a graph the user builds and places on the hardware; the graph is data, saved and replayed, and the command line reads the same data | An experiment built in the window is run again from its file, with the same plan and the same figures |
| **A7. Simulated outputs** (done for the arm) | The arm drawn from the state of its simulation, the tissue, the image plane, the cavity and where the guidance thinks it is | A session with the arm is watched in the window; what the guidance estimated and the truth are both visible. **Done:** the view of the arm shows the tissue, what the image covers, where the cavity is and where the guidance saw it, now and over the last 120 frames (APP-DEVICE-001, APP-DEVICE-003, ROB-LOOP-001), and the arm, the tissue and the image plane in three dimensions (APP-DEVICE-005). **Not done:** a model told the arm's motion, which waits for T3 |
| **A8. Training view** (the loss, the candidates on images, a sample of the data: done; a candidate judged in the loop of the arm, and the weights a training wrote put in the session, from the window: done; the candidates of a training kept as files, each offered by the window and put in the session by hand: done; a rule to choose the weights on recordings the training does not learn from, beside that of the loop of the arm: done) | With T7: the data that goes in, the loss, each candidate measured on images and in the loop | A training is followed and its candidates compared without leaving the application |
| **A9. A tool for understanding** (each line of the panel of a session says where its value comes from: done; one guided path through the experiment shown, from its frames to its arm, in five stations: done; a station opens the views it names: done; a model compared on the same frames with a predictor that learns nothing, in the panel and in the chart: done; no one who had never seen the workshop was asked to follow it) | Each element says what it is and where its number comes from; guided paths through one experiment: where the weights travel, what a latent is, why a model that predicts well can guide badly | Someone who has never seen the workshop follows one experiment from disk to arm with no other help |
| **A10. Verified like the rest** (the scene of a session asked in scenarios, with what it draws read back from the card; the usability file rewritten around the application; the hazards of a display gathered by view: done; the page and the window themselves: by hand, and no person was observed) | Scenarios for what is drawn, not only for what is computed; the usability file rewritten for the application; the risks of a display that is taken for a measure | The regulatory file describes the application that exists |

## Order

1. **A0 first.** It is small and it decides the route. It has run: `worldbolt-native-trial`.
2. **E1 and A1 together**, then A2: a window that shows what the page shows today.
3. **A4**, fed by E1: the machine view is the part of the objective the engine is closest to.
4. **T3 and T4**, with A3 and A7: the loop of the arm, learned and seen.
5. **W2, T5 and A5**: the latent space needs models with latents worth looking at.
6. **D1 to D3**, as soon as someone wants figures on acquired images; they block nothing above.
7. **A6, T7, A8**: the assembly and the training come last because they rest on everything else.
8. **P1 to P4** move nothing and can go beside the rest. **P5 waits for P3**, and for the person at the bench.

## Decisions that are the author's

- **Restricted licences** (D6), decided: weights trained on non-commercial or share-alike data may
  be committed, apart from the others, and say the limits of their licence wherever they are used
  (ADR-022). Data that forbids derivatives, or that is given under a signed agreement, is not
  covered.
- **Training in the engine** (T7), decided: no framework, a trainer of the workshop's own for the
  patch predictor, on the processor, which is not the engine (ADR-018); and the engine does not
  learn yet, with what would reopen the question (ADR-021).
- **A way in for published sets** (D1), decided: the workshop fetches nothing, and a set is imported
  from files already fetched, against a manifest (ADR-020).
- **Real effectors** (P3), decided: a real arm moves only when the person beside it asks, within limits the workshop holds (ADR-025). What moves one is a program apart, not built by default, which made 44 moves of one real arm and stopped it during two others (ADR-026).
- **Other systems.** The application is Linux first. macOS and Windows need their own records
  (ADR-002).

## What this roadmap does not promise

Nothing here is a clinical tool, and no step leads to one (ADR-009). The scenes are simulated,
the arm is simulated, the arm of track P is a desktop one that touches no one, and a real data set, when one is read, is someone else's examination used
for research under its own licence.
