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
- The first parts of the compute engine (ADR-006, ADR-012), with 25 scenarios and 2 command-line
  tests: the inventory of a
  machine and the grouping of adapter views into accelerators and memory domains; the vector units
  of the processor; links measured on the host, for copies in memory and direct reads of a file; a
  tensor that knows its memory domain.
- `worldbolt --probe` and `--probe-read FILE`, which print the inventory of the machine and its
  measured links.
- The cards of the machine in the inventory: the views Vulkan drivers give, with the loader opened
  at run time, and the kernel's, merged by bus address. Transfers between host memory and each
  card measured in both directions.
- Architecture decision records ADR-001 to ADR-017.
- A roadmap (`docs/roadmap.md`): the main objective, a native application rendered with Vulkan
  that shows the hardware, inference and the simulated outputs (ADR-017), and the epics that lead
  to it, among them the training on the simulated source. A survey of data sets that could
  improve the training (`docs/datasets.md`).
- The trial of the native window (ADR-017): `worldbolt-native-trial` shows frames of the simulated
  source, held on a card and drawn there, in a window of WebFront's GTK adapter, under a
  translucent panel of a page, and opens a second window for the source. It prints whether the
  window imports the card's images, whether the page can lie over the scene, the rate at which
  images are given and what each costs. Run on the development machine; its measures are in the
  record.
- `worldbolt --view` shows a session in a native window (ADR-017): the observed frame, the
  prediction and their difference, drawn on a card from tensors kept there, under a translucent
  panel with the figures of the session; `--detach-source` opens a second window for the source,
  `--beside` lays the panel beside the scene. A prediction computed on the card is drawn from
  where it was computed.
- Version 8 of the patch predictor, the first trained on acquired images as well as simulated ones, in `models/restricted/`
  with the credit its licence asks for. On four volunteers it never saw it is below persistence, by 11 to 22 %; a linear filter
  fitted on the same images does better than it, and the document says so.
- `worldbolt-train --judge` compares each guide that looks further with persistence that looks as far, seed by seed. On 32 seeds, versions 7 and 9 are nearer than
  persistence with late commands, by 16 to 23 %. Out of the plane on a regular drift they were farther, which 32 other seeds did not show again for version 7; version 9 was not judged again (ADR-007).
- A batch of commands that the driver of a card says is done and that the card did not do to its end is an error, and nothing of it is used (hazard H-84). Until now its values, which
  were never computed, were taken for a result.
- How old the images of a camera are, when they reach the session, when their prediction is ready and when they are given to the window, and how many were missed: in the summary
  of a run and in the window (ADR-024). Compared with a clock in the image, on one camera:
  they are short by 2 to 10 ms for the newest light an image holds, and by some 35 ms for the oldest.
- A real arm is read, and not moved: `--read-arm DEVICE` asks it where it is and what it is, by four questions that are all the program can send to it, and prints every line sent and
  received; `--arm-would-go X,Y,Z` prints the moves it would be given, which are not sent. A DexArm was read; the module it names is the one it was set to, not the one mounted.
- A real arm that is read has a view in the window (`--view --read-arm DEVICE`), beside the session and apart from the simulated arm: where it said it was, how long ago, and the moves it would be
  given, which are not sent. It is read again only when a control is pressed.
- Setting the module of the DexArm that was read (`M888 P0`, sent by hand, by no program of the workshop) moved it against its own stop: a command that sets something is taken for one that moves (ADR-025).
- ADR-025: a real arm moves only when the person beside it asks, within limits the workshop holds.
- ADR-026: what moves the arm will be a program of its own, in Class B, that never sends it to its origin. It rests on the source of the firmware, which the maker publishes and which says otherwise than its manual on several points.
- `worldbolt-arm`, the program that would move a real arm, built only with `WORLDBOLT_ARM_MOVES`: moves of 2 to 5 mm in a box, one at a time, over when the sensors say so, and a stop when anything is amiss. It met imitated arms only.
- `--arm-program` and `--arm-record`: a person beside a real arm can arm it in the native window, for one run, ask one move of 4 mm at a time and stop it with Escape or a button that is above everything. A window that hangs stops it, and everything is kept with its time. It met imitated arms only.
- `--read-arm` and the view of a real arm also give the place its sensors say (`M895`), and how far it is from the place the arm says.
- `worldbolt-arm` judges a move from how far the sensors of the arm were from the place it plans from when it was armed: on the bench the two were 0.8 mm apart, which left too little of the 1 mm allowed.
- `worldbolt-arm` gives an arm two seconds to answer a stop, and no longer half of one: its firmware keeps that answer for about a second, so that every stop was said not to be known.
- With `--arm-program`, the window opens on a screen for the real arm alone, one step at a time: read, check, arm, move. It takes the place of the controls that were among those of the session.
- The screen of the real arm is dressed: its steps ticked, its place in large figures, its moves as a cross, how much of a move was made, and a drawing with a scale and the arm whole, as a sketch.
- The real arm made its first move, 4 mm up, asked by the author beside it: `F10` is 10 mm a minute, as the source of its firmware says and against its manual (ADR-026).
- The real arm was stopped while it moved, by the author beside it: `M410` was answered in a second, and a reading asked afterwards gave the height of the last one before the stop (ADR-026).
- Once 10 s after a run is over, the window asks a real arm where it is, by itself, and says how far it is from where it was just before the stop. One that went on has the window say to cut its power (ADR-026).
- `--measure-card`: a camera measures how far a printed card went between two moments, beside a second card that must not move (ADR-027). No library is added and no image is kept. It has measured two moves of the real arm (ADR-026).
- Closing the terminal of a window, or Ctrl+C in it, closes the window as its button does: the record of a real arm then says how its run ended.
- `worldbolt-arm` sends moves at 5 mm/s, `F300`, and no longer at 0.17 (ADR-026). The window looks 3 s after a stop, and allows for what the arm went between its last reading and the stop.
- `--arm-camera`: the screen of the real arm shows what a camera sees of two printed cards and measures each move by itself, beside what was asked and what the arm says (ADR-027). No second terminal, and no key to press.
- `--choose-arm`: the real arm and its camera are chosen in the window, by their names, and nothing is opened before Connect (ADR-025). `cmake --build --preset gcc --target worldbolt_menu` adds that screen to your applications: no terminal is needed any more.
- The real arm made 26 moves at 5 mm/s, asked by the author beside it, and a camera measured 22 of them along its three axes: the lengths agree within 0.20 mm on two axes, and within 0.37 mm on the third once the place of the card on the arm is counted (ADR-026). P5 of the roadmap is done, on one arm.
- The screen of the real arm asks for one thing before it is armed, what is on the arm: a pen holder or nothing. That gives the distance from the axis of its base to the card, which can be changed, and what the arm says is compared with the camera where the card is (ADR-025, ADR-027).
- A move of the real arm is counted from the place the arm plans from, and no longer from its sensors: on the bench the two were 0.92 mm apart, and each move took the arm aside by as much (ADR-026).
- `worldbolt-arm` can hold that a person keeps a control down while a camera guides the arm, for a minute at most, and how old the image of each move is (ADR-028).
- The screen of a real arm guides it above a printed target while its control is held down, from the image of the camera, and says what is left (ADR-028). The same control first teaches it, by one move up and one to a side, which `worldbolt-arm` takes only while it is held. Tried on an imitated arm only.
- A training on recordings in which the cavity leaves the plane of the image, beside a control: tried, no better as a guide there, and no version was made of it (ADR-007).
- A camera joined to the machine as a source, on Linux: `--source camera --input /dev/video0` (ADR-024). Grey frames of the middle of its images, always the
  newest, with its own numbers and times; no library is added.
- A track of the roadmap for devices that are there: a camera, then a desktop arm, with the decision to take before anything is moved.
- The panel of a session with the simulated arm says whether the cavity was found in the last frame, and what the arm does when it was not: until
  then only the view of the arm said it, which can be closed.
- Versions 5, 7 and 9 judged as guides with commands that come late and with a cavity that leaves the image plane (ADR-007): 23 % nearer than persistence for
  version 9 in the first case, nothing clear in the second.
- The view of the simulated arm says why the cavity is not seen and what the arm does meanwhile, and draws the cavity as the plane of the image cuts
  it: since the tissue can leave that plane, it had drawn it whole while nothing of it was in the image.
- A guide that learns how the tissue moves can go on while it finds no cavity: `--go-on-unseen`, in a session, in `worldbolt-train --judge`, in an
  experiment and from the window. Off by default: it helps over a regular drift, and over an uneven one for short losses only (ADR-007).
- The tissue under the simulated arm can leave the plane of the image: `--out-of-plane MM:SECONDS`, in a session, in `worldbolt-train --judge`, in an
  experiment and from the window. The plane cuts less of the cavity, then none of it, in other tissue (ADR-016); the arm, which cannot follow
  there, keeps its last command until the cavity is back (ADR-007).
- The commands of the simulated arm can reach it late: `--command-delay N`, in a session, in `worldbolt-train --judge`, in an experiment and from the
  window. A guide that learns how the tissue moves makes up for a part of it, and for none of 8 frames over an uneven drift (ADR-007).
- The recent filter no longer goes astray several frames ahead: six frames ahead, on five volunteers it was not chosen on, its error goes from 0.0078 to
  0.0021, where the last frame has 0.0037. `worldbolt-train --ahead` says it beside the weights it measures.
- A model that starts from a filter applies it at each frame when it looks ahead in its latent space, and not at the first only: three frames ahead, on
  scenes no training used, version 9 goes from 14 % above version 6 to 6 % below it, with the same weights.
- A session with an uneven drift no longer slows down as it goes on: the cycles gone through are kept.
- A predictor fitted on the last frames only, place by place (`--model recent`, `--compare recent`): below every learned version it was compared with, on simulated and on acquired images, one frame ahead. It is offered in the window, in its graph and in the page.
- A training says the digest of its weights at each measure, so that where two that should be the same part is read from what they print.
- The view of the bricks draws the filter a model starts from, as two maps of weights.
- A guide of the simulated arm that goes by places no longer takes the arm's own motion for that of the tissue with a model told nothing of the arm: persistence, which ran away when the motion was learned (5.6 to 7.0 mm off centre), leaves 0.121 to 0.226 mm.
- Version 9 of the patch predictor starts from a filter: on five volunteers nothing had used it is below version 8 by 2 to 3 %, and a filter fitted on the sequence itself is still 4 to 13 % below it.
- The window chooses how the tissue drifts under the simulated arm, and how far its guide looks and by what.
- A guide of the simulated arm can learn how the tissue moves as the frames come (`--anticipate-by learning`): 0.193 mm off centre on the hardest drift tried, against 0.244 mm along a line.
- The tissue under the simulated arm can drift as breathing goes, resting on one side, with no two cycles alike (`--drift 4:4:uneven`), and guides are judged on several drifts at once. A learned model is then a better guide than shifted persistence, which it was not under a regular drift.
- `worldbolt-train --from-filter` trains a patch predictor that starts from a filter fitted on the recordings instead of the last frame, and the engine computes it, from weights of a fourth format.
- `worldbolt-train --margin N` trains a patch predictor whose encoder sees N pixels around each patch, and `--latent N` one of another size.
- The engine computes a patch predictor whose encoder sees a margin of pixels around each patch, from weights of a third format.
- `worldbolt-train --where WEIGHTS... --on RECORDING...` says where the error of a model is, by how far a pixel is from the edge of
  its patch, beside persistence and the fitted filter, and by how much the image changed around it: half of what version 8 lacks on acquired images is
  at the edges, and four fifths of it where the image changes most.
- `--model filter` and `--compare filter`: a reference predictor fitted on the frames of the session as they come, which says
  what a weighted sum of a few pixels gives. Versions 6 and 7 are below it on simulated images; version 8 is above it on acquired ones.
- `worldbolt --graph` prints the graph of a session as a Mermaid flowchart, which GitHub and other pages draw.
- What was changed in a session from its window can be undone and made again, from the graph or by a button, and the graph
  says what each would change.
- The graph of a session shows the training the window was given, on the processor: it is started and stopped by a press,
  and the weights it writes are joined to the session there.
- The graph of a session has a row for the storage: the file its source reads, and the weights files beside its own, which
  are given to the learned model by pressing them.
- In the graph of a session, the predictors that learn nothing and the learned model are joined by pressing their places,
  and so is the predictor the model is compared with, which is drawn beside it. A view that is opened comes above the
  other panels, at a size it can be read at.
- In the graph of a session, the simulated arm and the recorder are joined and taken away by pressing their places, and
  the loop the arm closes, from the frame that guides it to the source whose probe it moves, is drawn.
- In the graph of a session, the sources it can be made of have a place each, and a source that is pressed is joined in the
  place of the one in force: the synthetic pattern, the simulated ultrasound, or a file of the folder the window was given.
- The window shows a session as a graph placed on the hardware, a row for each backend: a place that is pressed takes the
  brick of its column, and what then goes from one backend to another is drawn in red.
- The page of the window makes its link with the program again when it is lost. Lost once, it left the images going on under
  words that had stopped, and controls that did nothing.
- A guide of the simulated arm that anticipates from where the arm is (`--anticipate-by staying|tracking`): it goes under
  what the frame just acquired gives with no delay, 0.195 mm, to 0.149 mm with version 7 and 0.122 mm with a line and no learned model.
- A prediction carried in the latent space follows a probe that goes on moving, when it is told how; `worldbolt-train
  --ahead` measures it, beside the last frame displaced as the probe moved.
- A session whose learned model is shared between two backends can be kept as a plan and computed by it again
  (`--bricks` with `--save-plan`, then `--model-plan`, ADR-012).
- DINOv2 small is compared with its publisher's code on four more images, a frame of the simulated source among them:
  within 7e-5 on a card.
- The tokens of an image encoder can be asked for the phase of the simulated cavity (`--encoder-phase`): from two images,
  those of USFM tell it to 1.7 degrees, the pixels to 4.3, and those of DINOv2 small to 6.7 (`models/published`).
- An encoder of ultrasound images, USFM, is computed by the engine as the library of its port computes it, within 3e-6 on a
  card, on one pattern; its weights are fetched, never committed (`models/published`).
- Fetched weights that state no terms are used under the licence their repository stated, which every command that uses
  them quotes.
- The Vulkan backend computes an attention with a bias, at both precisions, within the tolerances of its attention.
- The engine computes an attention with a bias for each head, query and key, on the processor, and the bias of the places of
  the patches of an image, which the ultrasound encoder USFM needs (ADR-006, point 12).
- A set whose sequences are folders of PNG images can be imported, when whoever writes its manifest states that they are
  sequences (`worldbolt-data --describe --series png`, ADR-020, point 11).
- PNG images are a source, one or a folder of them (`--source png`), read by the workshop's own decoder: greys only, a colour
  is refused and not converted (ADR-023).
- A part of each image of a set can be brought in, without the black border of a scanner (`worldbolt-data --describe --region`,
  ADR-020, point 10).
- Why version 5 is the nearest on acquired images: it was stopped early, and the black around the image, which no training had, is what
  the others get most wrong (`models/README.md`).
- What telling a model the motion of a real probe changes is measured, with `worldbolt-train --score ... --untold`: versions 4 to 6 are
  worse for it on each of fourteen sequences and version 7 on nine, where the image follows the probe by about half (`models/README.md`).
- The models are measured on fourteen acquired sequences of fourteen volunteers (`models/README.md`): none is below persistence on any.
- A tracked set is imported with the motion of its probe, when its manifest gives the calibration (`worldbolt-data --describe
  --probe`, ADR-020, point 9): a model told the motion can be run on real probes.
- The motion of the probe is read from the poses of a tracked MetaImage sequence, when the calibration of its probe is given (ADR-019,
  point 9): how far the image went along its rows, at the delay the calibration states.
- The catalogue of published weights has a written decision for each of eleven models for ultrasound, listed by `catalogue decisions`. It no
  longer says that none is both permissively licensed and in safetensors: classifiers and a generator are. It says that EchoFM states two licences.
- The speckle of the simulated source is compared with the whole law theory gives it. The record of the source says how much contrast its
  images lose because a pixel averages several samples.
- `worldbolt-data --describe` writes the manifest of a published set from the folder it was fetched to. Two sequences of a published set were
  imported with it, the first acquired images the workshop read: no version of the patch predictor is below persistence on them.
- Compressed MetaImage sequences (`.mha`) are read, by a decoder of the zlib format written here: no dependency is added. A damaged file is
  refused when it is opened.
- While a session runs, the observed image of the window says the oldest frame it can be of, "frame N or later"; paused or over, it
  still names its frame.
- `--second-pulsates` has the second cavity of a scene pulsate by a cycle of its own, in tissue that keeps its area; the window has a
  button for it. The record of the source said that two such laws do not keep areas together: they do, and it is corrected.
- `--cavities N` gives a scene of the simulated source up to four cavities, one that pulsates and others the tissue carries;
  the window has a choice for it, in place of the button that added a second.
- The view of the model has a choice for each brick: the backend that computes it.
- `--bricks ENC:PRED:DEC` computes each brick of the learned predictor by a backend of its own, and the view of the model
  says who computes each and what crosses.
- The experiment of a session computed by a plan holds that plan, and is computed by it again.
- `--save-plan FILE` keeps the plan of a session of the learned predictor, and `--model-plan FILE` computes one by it,
  choosing nothing, or says why it does not hold.
- The view of a video model scores its predictions when it is asked: their error in the latent space by time ahead,
  beside those of keeping the last tokens and of the mean of those seen.
- In the view of a video model, a block pressed on an image is followed: where its own token is at each time seen,
  and where the model predicts it.
- `--view --video-latents FILE`: the window shows the tokens a video model gives of the last frames of the session
  and those it predicts, one clip after the other, beside a session that waits for none.
- The Vulkan backend can yield its card: what it computes is handed over in short parts, with the same bits. A
  window keeps drawing 60 images a second beside a video encoder on the same card, against 25.
- `--video-phase FIT:TEST`: the tokens of a video model asked for the phase of the simulated cavity by a straight
  line. V-JEPA 2 ViT-L holds it in the tokens of what it saw (4.6 degrees away, 3.8 from the pixels) and by half
  in those it predicts (47 degrees, chance being 90).
- `worldbolt --video-ahead FILE --backend NAME`: a video model scored in its latent space on clips of a source,
  beside two predictors that learn nothing. V-JEPA 2 ViT-L, as published, beats the last tokens seen given
  again and not the mean of those seen, on the simulated and the synthetic source.
- A video encoder can be computed by two backends, its first blocks on one and the others on the other
  (`--encoder-video FRAMES:SIDE --encoder-split N:BACKEND`), as an image encoder can.
- A video encoder is given a plan and a backend chosen by measuring one encoding, as an image encoder is, and
  the report says what each card held. A plan counts what an attention keeps between its kernels on a card,
  which it did not: an adapter that could not hold it was given a plan, then failed.
- `worldbolt --encoder-info FILE --encoder-video FRAMES:SIDE`: what a video encoder is and what it asks of a
  backend for a video of that shape. Counted, not computed; no plan is made for it yet.
- The predictor of V-JEPA 2 ViT-L computed by the engine: from the tokens of 4 frames encoded alone, those of
  the two times that follow, within 2e-5 of its publisher's code on a card. They are not scored yet.
- The encoder of V-JEPA 2 ViT-L computed by the engine from its published weights, read part by part, and
  compared with what its publisher's code gives of one video: within 9e-5 on a card, 1.6e-4 on AVX2.
- A video encoder made of the blocks of a transformer (`worldbolt.models.video`), told where its tokens
  are by turning queries and keys. It shares its blocks with the image encoder. No published weights yet.
- Two bricks for a video transformer: `Backend::turnPairs`, on every backend, and `PlaceTurns`, the
  cosines and sines that tell an attention the time, the row and the column of its tokens.
- `--backend vulkan-half`: a card that computes in 16-bit floats holds the tensors in them and sums in them,
  in two bytes an element there and over the link. It is not measured to be faster.
- A plan counts what reading the weights takes of host memory: the file read whole, or the most its parts
  took together, measured while the model is assembled once on a backend that computes nothing.
- Reads of the weights are events of the engine, counted from a file to host memory; the view of the
  machine says them, and which operations of the processor ask for a vector unit.
- The window has a view of the links of the machine by the size of a transfer: each is measured at four
  sizes when the window opens, and the size the session moves its bytes by is marked on its curve.
- What moves is said by link (ADR-012): how many transfers went from one memory to another, their bytes
  and the size most of them went by, in `--events`, `--events-read` and the view of the machine.
- `worldbolt --view --events-read FILE`: a run told again in the window, beside its session: a bar for
  each step, one step over its own time by executor, played slowly when it is asked.
- The window offers the folders that hold DICOM images among the files of `--recordings`, each as one
  series.
- `worldbolt --view --record-as FILE`: a recording is started and ended from the window, the session
  running, as many times as wanted; it holds the frames in between with their numbers and actions.
- `worldbolt --encoder-info FILE --by-parts` reads the weights of an image encoder one block at a time,
  through the lane of `--lane`, and gives each back once it is placed: a model larger than the host
  memory a process may take goes from the disk to a card.
- `worldbolt-train --choose-on RECORDING` (and `--train-choose-on` in the window) writes the weights of
  the step that does best on recordings the training does not learn from, against the best persistence
  of each.
- A session that is recorded has its recorder in the window, a device that can be taken out: the last
  frames written with their actions, the bytes given to the file and the room left for it.
- The window offers the volumes and images of the folder it is given (`--recordings`) beside its
  recordings: NIfTI, MetaImage and DICOM files. What a file does not say of itself, what produced it
  and whether its data is real, is chosen there and is said of that file only.
- The view of the machine draws every card: the one that shows the images in the row of the step,
  the others under it with their links, what they hold and a ring where the model is computed.
- The way an image encoder is shared out between two backends is a plan: `--save-plan` writes it,
  `--encoder-plan` runs it again without searching, and it is refused with its reason for other
  weights, another card or another driver.
- What a link gives under load is kept from one run to the next, with the load it was measured
  under: a second window opened with `--under-load` measures nothing again and says the day of
  each measure.
- `worldbolt --events-read FILE` tells a run again from the file of its events: what each executor
  did, how long its steps took, which was the longest and what it was made of; `--events-step N`
  tells one of them event by event.
- A prediction says where its time goes, in seven stages, and the view of the bricks shows them as
  a bar: on a card the three bricks are a small part of it, and most of the rest is what the
  processor does before and after. A fetch can say how long it was handed over, waited for and
  brought back.
- The terms of a published set follow its data: the manifest may say what the licence limits, each
  recording keeps it (version 3 of the recording format, written only then), and the trainer writes
  into the weights the terms of every recording it read.
- Every window states the limits of the weights that predict beside the origin of the data, when
  their file states some; folding the panel of the session no longer hides either.
- Weights trained on data under a restricted licence may be committed, apart from the others
  (`models/restricted/`), and state the limits of their use in their own metadata; every command
  that uses weights says those limits in words (ADR-022). None is there yet.
- The time of each brick of a learned model on a card, written by the card on its own clock
  (`Backend::startPart`, `endPart`): in the view of the bricks, and in what `--events` prints. A
  drawing asked meanwhile by the window is not in it.
- `worldbolt-train --latents --probe-sweep MM:SECONDS`: the latents are asked for the phase of the
  cavity's cycle while the probe moves too. They tell it as well as when it stays (`models/README.md`).
- The view of the bricks of a learned model shows what passes between them: at each prediction, a map
  of the patches on each link, for the latents of both frames, those predicted, and the change the
  decoder makes of them (`PatchPredictor::passesOfPrediction`).
- The simulated arm in three dimensions, from three places: the tissue, the plane of the image, the
  cavity and where the guidance saw it, enlarged under the probe and with the whole arm.
- `--view --experiments FOLDER`: the window opens an experiment file of a folder, runs it for the
  frames it was saved with, and says whether it gives the same figures.
- `--view --recordings FOLDER`: the window offers the recordings of a folder as the source of its
  session.
- `--encoder-within`: an image encoder is shared out between two backends so that the first stays
  within a budget of memory, the way that is measured to be the fastest.
- The window chooses the source that makes the frames, the simulated arm with its guide, and the
  weights among those of their folder.
- What a training on scenes with a second cavity brings, beside a control on as many recordings with
  one: nothing that can be told (`models/README.md`). No version of the weights was made of it.
- `--compare`: a predictor that learns nothing is run beside the model on the same frames, and both
  errors are given over the frames both had predicted; in the window, two lines on one scale.
- The view of the machine can draw each link under load inside the link at rest (`--view
  --under-load`).
- What the backends of the processor hold in host memory is published and drawn in the view of the
  machine: the weights of a model between two steps, and more while it predicts.
- ADR-021: the engine does not learn yet, and training stays in the workshop's own
  trainer; with what was measured, and what would reopen the question.
- The window shows what its session is made of, and changes some of it: the scene of a simulated
  source, a second cavity, the motion of its probe, the backend of a learned model. Saved and run
  again without a window, an experiment assembled this way gives the same figures.
- The image encoder can be computed by two backends, its tokens fetched from one and placed on the
  other (`--encoder-info ... --encoder-split N:BACKEND`). Measured on the published encoder: a
  split costs what its slower half costs.
- `--probe --under-load` measures each link of the machine a second time while its other logical
  processors compute. On the development machine a copy of 64 MiB is fifteen times slower.
- `worldbolt-data`: a published set is imported from files already fetched, each checked against
  the SHA-256 its manifest states, as recordings that name their set, its version and its licence
  as stated (ADR-020). The workshop fetches nothing.
- `worldbolt-train --candidates` keeps each candidate of a training as a weights file of its own;
  with `--train-candidates` the window lists them and puts the one that is chosen in the session.
- `--second-cavity`: a scene of the simulated source can have a second cavity, which does not
  pulsate and is carried by the tissue. Tested against what its physics predicts, and measured on
  models that never saw one: versions 6 and 7 stay below both persistences.
- The patch predictor says what each of its bricks took, in the stream of the engine, and the
  view of its bricks shows it: on a backend of the processor, where it can be read.
- The view of the machine has a gauge of what the engine holds in host memory and on the card,
  against what each has.
- The contrast of the words of the window is computed from its style in a scenario, for a white
  image under a panel. Its labels, its refusals and its statement of status did not hold: the
  panels let less of the scene through and the labels are paler.
- A station of the guided path opens the views it names, side by side along the foot of the
  window; folded, the views that float are one under the other.
- In the window, the line of the frames names the frame the figures are of, and the observed
  image names it once the session is paused or over; a line says what an experiment saved from
  the window covers.
- The scene of a session is asked in scenarios what a window would ask it, and what it draws of
  the guided path is read back from the card. The usability engineering file is rewritten around
  the native application, and the hazards of a display taken for a measure are gathered by view.
- A guided path through the experiment a window shows, in a panel that floats: five stations from
  the frames to the simulated arm, each explained with the figures of the session, and its lines
  with where they come from.
- An experiment as a file: `--save-experiment FILE` writes what a session is made of and what it
  measured; `--experiment FILE` runs it again and says whether the figures are the same. Weights
  or an input that changed since are refused, by their SHA-256. With `--view`, a button of the
  window saves the session as it stands, up to the frame it has reached.
- `--anticipate N`: the guidance of the simulated arm looks at the frame the model predicts N
  frames further. Tried as a way to anticipate, and measured: it makes every guide worse, by
  0.07 to 0.09 mm at one frame, and from three frames the arm no longer follows the cavity.
- `--source mha`: a MetaImage file read frame by frame by the workshop's own reader (ADR-019):
  uncompressed elements that follow the header, of one channel. No public set was read with it.
- `worldbolt --encoder-info FILE`: what an image encoder is, what it asks of a backend, the plan
  it is given on this machine, and the backend chosen by measuring one encoding.
- A half-precision backend, the reference with every tensor kept in 16-bit floats (`--backend
  half`), and `--half` for `worldbolt-train --score` and `--judge`: what the precision costs a
  model is measured, on images and in the loop of the arm. For the patch predictor: under 0.01 %.
- A panel shows a learned model as its bricks: the two frames, the encoder, the predictor, the
  decoder and the frame predicted, with the size of every tensor that passes between them.
- The weights a training of the window wrote are put in the session by a button: the session
  starts again with them.
- `--train-loop`: a training of the window judges each candidate as a guide of the simulated arm,
  and its view rings the best so far.
- `--events-file` with `--view`: one file for the life of the window, with every session started
  from it, what the window drew, and what was given back when it closed.
- Each line of the panel of a session says where its value comes from: what counted or measured
  it, and when. The words are written by the program beside the figure, and the page shows them
  under a line that is pressed.
- A published model reproduced: assembled from the fetched weights of DINOv2 small, the image
  encoder gives what the code of its publisher gives of one image, within 7e-5 on every backend
  among numbers up to 13. The example is kept under `models/published/`; the weights are not.
- The first operations of a transformer in the engine, on the reference, AVX2 and Vulkan backends:
  the normalisation of the rows of a matrix and attention with several heads, each backend within a
  stated tolerance of the reference; and the model they enter for, an image
  encoder made of blocks of attention and perceptrons (`worldbolt.models.vision`), read under the
  names its publisher gave its tensors and checked against its definition written out without the
  engine.
- A training started, stopped and followed from the window (`worldbolt --view --train RECORDING...
  --train-validation FILE --train-output FILE`): a panel shows the loss of its batches, each
  candidate beside the two persistences, and a sample of what goes in. It is the training
  `worldbolt-train` runs, by the same code, and writes the same file.
- Version 7 of the patch predictor, trained three frames ahead in the latent space: on scenes no
  training used it is 4 % nearer than version 6 three frames ahead, and 2 % further one frame
  ahead.
- A prediction several frames ahead, carried in the latent space: the model gives it
  (`PatchPredictor::ahead`), the trainer learns it (`worldbolt-train --latent-steps N`), and
  `worldbolt-train --ahead WEIGHTS... --on RECORDING...` measures it by how far ahead, beside the
  last frame and beside the same model carried through its own images.
- Version 6 of the patch predictor, trained on 48 scenes of the simulated source besides the
  recordings of version 4, and scored on scenes no training used: below both persistences on each
  of them. `worldbolt-train --score WEIGHTS... --on RECORDING...` scores any weights on
  recordings, beside the two persistences.
- `--scene N` has the simulated source render another scene, drawn from its number: where the
  cavity is, its size and its cycle, the frequency and the beam of the probe, what tissue takes
  from the wave. A seed is the grain of the tissue; a scene is what is looked at. A run prints the
  figures of its scene.
- The measures of the links of the machine are kept from one run to the next, in the user's cache,
  under the identity of what was measured: when a window opens, a link measured on this machine
  the same way is not measured again, and is shown with its day and as kept. `--measure-again`
  measures every link anew.
- `--events-file` writes every event the engine publishes during a run to a text file, one a
  line, with the names their numbers stand for; events the stream no longer kept are a gap, said
  as one.
- The pointer reaches the scene: pressed on an image, or on a square of the view of the latents,
  it picks a patch, which is framed on both and whose own latent is followed; pressed again, it
  lets it go. A page whose answer did not come asks again.
- The window shows the latents of a learned model, in a panel that floats: the path of the mean
  latent of a frame over the last steps, along the two directions it varies most along, and each
  patch of the last frame coloured along the first. They are asked of the model only while the
  panel is open.
- The patch predictor gives the latents of a step to whoever asks, and `worldbolt-train
  --latents` asks them one question: can the phase of the cavity's cycle be told from them? From
  two frames it can, to about 5 degrees; from one it cannot; the latent the model predicts holds
  it by itself; and the pixels tell nearly as much.
- A model is judged by what it is used for: `worldbolt-train --judge` has weights guide the
  simulated arm over several seeds, beside the reference predictors, and compares two guides seed
  by seed; `worldbolt-train --loop` judges each candidate of a training that way and chooses its
  weights on both measures.
- Version 5 of the patch predictor was chosen in the loop. It guides the simulated arm better
  than persistence, by little: 0.201 mm against 0.208 mm over 16 seeds. It predicts images worse
  than version 4: the better guide is not the better predictor.
- Version 4 of the patch predictor is told how the probe moves: it displaces its frames as the
  probe moved before it predicts, in another format of weights the same model reads. On tissue
  that stays in place under a swept probe it is below shifted persistence, and a third below it
  under a probe swept over a pulsating cavity. As a guide for the arm it does not beat
  persistence.
- New weights are trained by the workshop's own trainer, `worldbolt-train`, in C++ with no
  framework (ADR-018): the same recordings, options and seed give the same file on any number of
  threads. The Python script stays as the record of versions 1 to 3.
- `--pulsation` sets how much the cavity of the simulated source pulsates, down to tissue that
  stays in place; `--model shift` is accepted on a recording that tells its actions.
- Recordings are of version 2: a recording says what a column of its frames covers and, when the
  session was told how its probe moved, keeps with each frame the action that led to it. A
  replayed recording tells those actions again, so that a model told the motion of the probe
  scores the same on a recording as on the stream. Recordings of version 1 are still read. What a
  run prints says whether the model was told actions, and by what.
- The view of the simulated arm shows what the guidance estimated beside the truth of the
  simulation: on the line of the tip, the tissue, what the image covers, where the cavity is and
  where the guidance saw it; under the line, the same over the last 120 frames, enlarged to what
  they hold; beside them, the arm seen from above with its probe as wide as its image. The
  guidance keeps what it made of its last frame.
- The source and the simulated arm are devices of the experiment in the window: each is taken out
  into a window of its own by a control of the first window, the session running, and brought
  back by the same control or by closing its window; where its view was, the first window keeps
  its link to the machine. The arm has a view: the line of its tip enlarged, with the cavity, the
  place asked and the tip, and the arm seen from above.
- The window has a small view of the machine, which floats over the session when its panel is
  unfolded: a picture for the source, the processor, host memory, the card, the window and the
  storage of the weights, links as wide as the throughput measured on them when the window opens,
  dots while something moves, a ring around where the model is computed and around the longest
  part of a step, and the time of a step against the time the source allows, with what limits
  the session when something does.
- The Vulkan backend draws boxes and lines over a scene; the events tell a kernel that draws apart
  from one that computes.
- The window has controls and panels: the session is paused, run one step at a time, started again
  and given another model from it, and the error of the last steps is drawn over time; three
  panels are moved, resized and folded, and where they were left is kept from one run to the
  next. With `--view`, `--weights` offers the learned model whatever the session starts with.
- `worldbolt --events` and the window give the longest wait for one kernel or one batch.
- The Vulkan backend draws a scene of several images, held row by row or patch by patch, one of
  which can be the difference of two; the learned model keeps its prediction where it was computed.
- The engine tells what it does (ADR-017, point 7): a stream of events (`worldbolt.events`) in which
  a backend on an adapter, a watched backend in host memory and a session publish bytes moved,
  kernels, batches, memory taken and given back, and the time of each part of a step; a replay
  turns events back into totals. `worldbolt --events` prints what was published of a run.
- The Vulkan backend draws a matrix it holds as an image, keeping its proportions, and hands it
  over as a DMA-BUF or brings its pixels back (`exportImage`, `drawToHost`), with a kernel of its
  own and a scenario.
- The software development file: development plan, requirements, architecture, detailed design,
  SOUP, risk management, usability, security, and a note on what learned models will add.
- An index of the bibliography the project starts from.
- The first learned model, the patch predictor, with its weights (`models/`), the tool that trained
  them (`tools/train/`), and what it runs on: a safetensors reader, SHA-256, seven operations on
  the reference backend and two bricks. On a stream kept out of its training it scores a mean
  squared error of 0.0018 against 0.0028 for persistence. `--model learned --weights FILE` on the
  command line; the page offers it when given weights.
- An AVX2 backend, compared with the reference within a stated tolerance, and `--backend` to choose
  what computes a learned model. The time a model takes to predict is measured at each step and
  shown in the summary and in the page.
- A Vulkan backend: a learned model computed on a graphics card, with `--backend vulkan` and
  `--adapter N`. Its seven kernels are compared with the reference within stated tolerances on
  every adapter of the machine that runs the tests. Tensors can now be held by the executor that
  computes on them; weights are placed there once and a step reaches the card as one batch.
- Execution plans of one executor (ADR-012): the program of a model traced without computing it,
  a plan that says what each memory keeps and what moves over which measured link, refused when it
  does not hold. Every result of a learned model names its plan; `--plan` prints it whole.
- Read lanes (ADR-012): the weights reach memory through the mapping of their file, the reference,
  or through direct reads made several at a time, with `--lane`. `--probe-read FILE` now compares
  the lanes on that file.
- A source that reads a NIfTI-1 volume as the stream of its slices, the first way real images
  enter the workshop: `--source nifti --input FILE`, with `--modality`, `--origin` and `--window`.

- Weights published by others: a tool that searches the Hugging Face Hub, fetches a file pinned to
  a revision and checked against its publisher's digest, records where it came from, and lists a
  catalogue of where the weights of the bibliography's models are published and under which
  stated licence (`tools/weights/`). Nothing fetched is committed.
- The engine reads weights stored as 16-bit floats, widened without changing a value, and
  `worldbolt --weights-info FILE` describes a safetensors file from its header alone.
- Versions 2 and 3 of the patch predictor's weights: version 2 trained on the simulated source,
  version 3 on the simulated and the synthetic source together. Version 3 is the first that does
  better than persistence on both. The training tool records which streams it was given.
- A simulated robot (ADR-007, accepted with MuJoCo): an arm of two links and a wrist holds the
  probe of the simulated source over tissue that drifts, and is guided by the frame the model
  predicts, by the frame just acquired, or by nothing (`--robot`, `--guide`, `--drift`). A run
  reports how far the cavity was from the centre of the frames: the first measure of a model by
  what it is used for.
- Actions: a model may be told how far the probe was moved before it predicts. Shifted
  persistence (`--model shift`) is the reference predictor that uses one.
- A simulated source: ultrasound frames computed from a physical model, point scatterers attached
  to the tissue and a linear pulse-echo model, seen from a probe whose pose is an input
  (`--source simulated`, `--probe-sweep MM:SECONDS`). ADR-016 proposes it.
- A source that reads DICOM images, in the two uncompressed little-endian transfer syntaxes: a
  multi-frame image as the stream of its frames, or a folder that holds one series
  (`--source dicom --input PATH`). The workshop does nothing about the identity of the patient
  the files carry (ADR-015).

### Changed
- WebFront, which serves the page, is upgraded from v1.6.0 to v1.7.0.
- Without `--backend`, a learned model is now computed by the backend on which a step was measured
  to be the fastest when the workshop starts, a graphics card included. It was AVX2 when the
  processor had it. Name the backend to fix it.
- ADR-006 now decides that learned models run on a compute engine of WorldBolt's own (dynamic,
  precision as a parameter, a scalar reference backend, then AVX2 and Vulkan), in place of the
  ONNX Runtime proposal. Nothing of it is implemented yet.
- ADR-012 decides how a model is placed on a machine: an inventory of the hardware, links
  measured on the machine, executors that announce what they accept, an execution plan that is
  data, and read lanes for streaming weights. Nothing of it is implemented yet.
