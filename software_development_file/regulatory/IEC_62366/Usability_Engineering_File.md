# Usability engineering file

> IEC 62366-1. Scope: see [`../../README.md`](../../README.md). Version described: 0.1.0.
>
> No usability engineering process has been run: no user research, no formative or summative
> evaluation. **No person was observed using any interface of the workshop.** This file records
> the use specification, the user interfaces as they are, the use errors the design already
> answers, what was exercised and how, and the problems that are known.
>
> It was rewritten on 2026-12-25 around the native application, which is now the main interface
> (ADR-017). What it says of a view is what that view does; what was only looked at is said to
> have been only looked at.

## 1. Use specification (§5.1)

- **Intended use.** Research, teaching and demonstration of predictive models on image streams.
  No medical purpose.
- **Users.** Engineers and researchers in imaging or machine learning, who know what a mean
  squared error is. Not clinicians in a clinical role, not patients.
- **Use environment.** A workstation with a graphics card that Vulkan reaches, on Linux: a native
  window and a terminal. For the older page, a web browser on the same machine.
- **Operating principle.** The user chooses a source and a predictor; the workshop shows, for each
  frame, what was observed, what had been predicted and their difference, with the error over
  time, what the machine did to compute it and, with the simulated arm, what a guidance made of
  those frames. Nothing real is moved.
- **Interfaces.** The native window (`worldbolt --view`) is the main one. The command line starts
  it, and runs a session without it. The page served to a browser (`worldbolt --ui`, ADR-004)
  stays until the application replaces it.

## 2. User interfaces

### 2.1 The native window

A session in a window of the desktop (ADR-017). The scene is drawn on the card; a page laid over
it writes every word, at the places the scene gives, and computes nothing. Every window carries
the statement of status in its title and in its page, and the origin of the data in its page, where
it follows the source when another is chosen. When the weights that predict state limits to their
use, those are under it, in words. Folding the panel of the session leaves both in sight.

| Part | What it shows | What the user does | Requirement |
|---|---|---|---|
| The scene | The observed frame, the prediction and their difference side by side, each with its caption; the difference is brightened, and its caption says by how much | Presses a patch of an image to follow its latent, with a learned model | REQ-UI-01, REQ-UI-12 |
| The panel of the session | The model, the frames observed and scored, the error of the last step, the mean error, the time to predict, whether the session runs, is paused, over or stopped on an error, and how many times it was started. Each line says where its value comes from when it is pressed | Pauses, runs one step, starts again, chooses the model, takes a device out, saves the experiment, walks the path | REQ-UI-09, REQ-UI-14, REQ-APP-47 |
| The chart | The error of the last steps over time, against the largest shown, which its words state; compared with a predictor that learns nothing, two lines on one scale | Chooses what the model is compared with | REQ-UI-09, REQ-UI-20 |
| What is shown | The source, the engine of a learned model, what the engine computed and moved, what it holds in each memory: what explains rather than what is watched, folded when the panel lies over the scene | Unfolds it | REQ-UI-14 |
| Machine | A picture for each part in the order the data of a step goes; links as wide as what was measured on them; where the model is computed; a gauge of what the engine holds in host memory and on the card, against what each has; the time of a step against the time between two frames | Unfolds it, reads the conditions of each measure in its rows | REQ-UI-05 |
| Arm | The line of the tip enlarged, the tissue, what the image covers, where the cavity is and where the guidance saw it, now and over the last four seconds; the arm seen from above; or all of it in three dimensions | Unfolds it, chooses from where the arm is seen, or takes the arm out into a window of its own | REQ-UI-10, REQ-UI-21, REQ-UI-04 |
| Real arm, armed | A screen of its own: the step it is at among four, one sentence that says what to do, its place and where it is sent on a drawing, and six moves beside it, each with its end. Above everything, a band: that it is armed, that its switch is the emergency stop, and one stop | Reads it, chooses what is on it, arms it; asks one move at a time; stops it by the button or Escape; says that they cut its power | REQ-UI-46, REQ-UI-47, REQ-APP-92 |
| Latents | The path of the mean latent over the last steps along the two directions it varies most along, and the patches of the last frame coloured along the first | Unfolds it; presses a square to follow that patch | REQ-UI-11, REQ-UI-12 |
| Video latents | The mean token of each time of the last clips a video model was given, and of those it predicts, along two directions; the blocks of the last time seen | Unfolds it; presses an image or a square to follow that block; asks for the predictions to be scored, and then reads their errors beside those of two references | REQ-UI-28, REQ-UI-29, REQ-UI-30 |
| Model | The bricks of a learned model as boxes and links, with the sizes of what passes, what passed for the last prediction as a map of the patches on each link, and what each brick took at a step | Unfolds it; chooses the backend of a brick, which starts the session again | REQ-UI-15, REQ-UI-31, REQ-UI-32 |
| Graph | The session placed on the hardware: the sources it can be made of, each brick of a learned model on the backend that computes it, what the session gives, and what is moved between them | Unfolds it; presses a source, a model or a weights file to join it, or a place to put a brick there: the session starts again; presses the arm or the recorder to join it, and again to take it away | REQ-UI-34 to REQ-UI-40 |
| Training | With `--train`: the loss, each candidate beside the two persistences, a sample of what goes in, how far it is | Starts it, stops it, trains again, puts the weights it wrote in the session, or a candidate it kept | REQ-UI-13, REQ-APP-38, REQ-APP-50 |
| Experiment | What the session is made of: its source, its model with what computes it, what it gives; and the lines an experiment saved now would hold | Chooses the source that makes the frames, or a recording of the folder given, the scene of a simulated one, a second cavity, a swept probe or the simulated arm with its guide, the weights and the backend of a learned model | REQ-UI-19 |
| Guided path | Five stations from the frames to the arm; the explanation of one, with the figures of the session set in it, and the lines it speaks of | Presses a station, or walks it with two buttons | REQ-UI-16 |
| A device in its own window | The source alone, or the arm alone, the session running; the first window keeps a frame, a socket and a link where the device was | Brings it back with the same control, or by closing its window | REQ-UI-04 |

Each panel is moved by its heading, resized by its corner and folded, and is found where it was
left at the next run (REQ-UI-03, REQ-APP-23). The views named Machine, Arm, Latents, Model,
Experiment, Training and Guided path are folded when the window opens: unfolded, each floats over the
session, and the scene draws it under its panel. When the display does not qualify for a page
over the scene, the page is laid beside it, says why, and the words of a view are listed apart
from its picture.

The observed image is labelled with the number of its frame once the session is paused or over;
while it runs, with the oldest frame it can be of ("frame 187 or later"), where the browser page
labels each with its own. What the window cannot do: choose a file to read frames from but one of the folder it was given
(`--recordings`: recordings, NIfTI volumes, MetaImage files, DICOM and PNG images, folders of one
series of them), the values shown as black and as white, a first weights file or a file to save to, and open an experiment but one of the
folder it was given (`--experiments`): all are given on the command line.

### 2.2 The command line

`worldbolt --help`. Runs a session and prints a summary: the stream, the origin of its data, the
model, the number of frames observed and scored, the mean and worst error, the PSNR. A command
line it cannot honour is refused with the reason and the usage text.

- **The arm** (`--robot`). The summary gains four lines: what simulates the arm, with the words
  "simulated: nothing real is moved"; how the tissue drifts; what guides the arm; and how far the
  cavity was from the centre of the frames, on average and at worst.
- **An experiment** (`--save-experiment FILE`, `--experiment FILE`). A session is saved as a file
  of text with what it measured, and run again from it; the run says whether its figures are
  those it was saved with, and whether its plan is the same.
- **The probe** (`--probe`, `--probe-read FILE`). Prints what the machine is made of, with each
  accelerator, the drivers that show it and the memory domain it computes in, and the links
  measured on it, including both directions between host memory and each card. Each link says how
  it was measured (transfers at a time, at rest, bytes verified), gives the median and the 95th
  percentile side by side, and lists what was not measured as unknown with the reason. With
  `--under-load` each link between memories is measured again while the other logical processors
  compute, and printed under its measure at rest, with what the load is.
- **The trial of the window** (`worldbolt-native-trial`). Shows a loop of simulated frames in the
  same window and measures what showing costs. It is a trial, not a test.

### 2.3 The page served to a browser

`worldbolt --ui`. One screen, kept until the application replaces it:
- a header with the stream's name, modality, geometry and frame rate;
- a notice of the origin of the data, in a distinct colour for synthetic or simulated data and for
  real data;
- controls: run or pause, single step, restart, choice of the predictor. The learned predictor is
  offered only when the workshop was given its weights, under a label that names the first digits
  of their digest, the backend, the precision and the identity of the plan. The adapter of a Vulkan
  backend, and how the plan was chosen, are in the command line's summary and not in the page:
  **gap**;
- three images side by side: observed, predicted, absolute error amplified four times, each with a
  caption that says what it is;
- five figures: frame number, error of the step, mean error, PSNR of the mean error, mean time
  the model takes to predict a step;
- a chart of the error of the last 300 steps;
- a status line for messages and errors;
- a footer stating that the workshop is not a medical device.

The page does not show the arm, the machine, the latents, a training or the path: **gap**, which
the application answers and the page will not.

## 3. Characteristics related to safety, and use errors (§5.2, §5.3)

Errors of reading that hold whatever the interface:

| Use error | Consequence | What the interface does | Hazard |
|---|---|---|---|
| Taking a test pattern for a clinical image | A figure is given a meaning it does not have | The origin of the data is always visible, on every window, and names the data for what it is | H-05 |
| Taking the workshop for a clinical tool | Output weighs on a decision about a patient | The statement of status is on every window and every screen; nothing in an interface refers to a patient | H-01 |
| Reading the brightened difference as the true error | The model looks worse than it is | The caption says by how much the difference is brightened; the figures are never read from an image | H-04, H-40 |
| Comparing figures of two runs with different sources | A wrong ranking of two models | The stream is named; a restart replays the same stream with another model | H-03 |
| Not noticing that the stream ended or failed | Figures read as still updating | A line says that the session is over, or stopped with the reason; the control that runs it is disabled | H-06 |
| Believing a learned model is running when another is, or not knowing which weights | Figures attributed to the wrong model | The weights are named by their digest, with the engine that computes them, in the window, in the page and in the summary | H-15 |
| Taking a slice of a real volume for an image in its anatomical orientation | Left taken for right | The name of the stream says that the orientation is not applied | H-19 |
| Reading a probe's figure as a constant of the machine | A placement decided on a figure that does not hold | Each link states its conditions; the 95th percentile is beside the median; unknown is written, not left blank | H-10 |
| Reading a figure measured in memory as the disk's | A wrong idea of how fast weights can be streamed | The device behind the file is named; without one, no figure is given | H-11 |

Errors of reading that belong to the application: a display taken for a measure. The rule the
application is built on is that a figure that is drawn is a measure of the engine, or says that it
is not (ADR-017, point 6).

| Use error | Consequence | What the window does | Hazard |
|---|---|---|---|
| Reading the figures of a session that was started again as those of the whole time the window was open | Two models compared on figures that are not comparable | A line says how many times the session was started and that the figures are of the last; a restart begins at the first frame of the same stream | H-41 |
| Reading a figure as that of the images beside it | An error attributed to the wrong frame | The figures are the session's own, never read from an image. The line of the frames names the frame they are of; paused or over, the session shows that frame, and the observed image names it. That a running image can be of a later frame is said where the line is pressed | H-40 |
| Taking a line's explanation for a measure, or believing it after the code changed | A figure trusted for a reason that no longer holds | The words are kept beside the figure they explain in the code; the figures themselves are compared with a session run without a window | H-60 |
| Reading the view of the machine as more than what was measured: a link for a limit of the hardware, the dots for a speed | A placement decided on a drawing | The rows give each measure with its conditions and its day, or the reason it has none, and say that the dots are drawn for the eye | H-42 |
| Reading the curve of a link between two of its measures, or its highest point, as a limit of the hardware | A placement decided on a line drawn for the eye | A dot is a measure and a line says that nothing was measured between two; the lines give the passes, the conditions and the day of each | H-42, H-53 |
| Reading the view of the arm as that of a real arm, or one of its scales as another | A simulation taken for evidence | The view, its window and its rows say that the arm is simulated and that nothing real is moved; each enlarged line says that it is enlarged, and to how many millimetres | H-32, H-43 |
| Pressing a move without meaning to, as with a pointer pressed twice where the arm was armed | A move nobody expects | The buttons of the moves come up unusable for a second; each says where it ends; a move is 4 mm | H-91 |
| Believing that the arm is not armed, or that it stopped, when it is not so | A hand put within its reach | The band is above everything in every window, the heading of the view follows, and what is not known is said to be, with what to do: cut the power | H-91, H-94 |
| Taking what the guidance estimated for where the cavity is | A guide believed more accurate than it is | The truth of the simulation and the estimate have their own marks; a row gives how far from the truth the cavity was seen | H-44 |
| Taking the drawing of the latents for the latents, or for what the model understands | A projection read as a finding | The view says what part of the variation its two directions hold, that they were fitted once on the first 50 steps, and that what is drawn is a mean over the patches | H-50, H-51 |
| Taking the bricks of a model for where its time goes | A wrong idea of what is slow | A line says which figures are sizes and which are measured; the time of each brick is in its box where it is known, with whose clock it is in a line, and what the rest of a prediction takes | H-61 |
| Taking what the view of a training shows for the quality of the model | Weights trusted on a loss that goes down | Each candidate is drawn beside the two persistences, and one that is not below both is marked | H-57 |
| Taking the explanation of a station of the path for a measure, or the figures of one session for a result about models | A conclusion drawn from one run | Every figure of a station is a line of the session; a line says that the words are a statement about the code; the station of the arm says that none of it is evidence about a robot or a patient | H-66 |
| Taking an experiment saved from the window for the whole of what was shown | A session rerun that is not the one remembered | A line of the panel says which file, that it holds the frames since the last start, and how many once it is saved; where it comes from says that nothing shown before that start is in it | H-65 |
| Believing a view verified because its scene is | An error of display that no scenario sees | This file says what was looked at, how and when (section 4) | H-67 |

## 4. What was exercised, and how

Three ways, and no other:

- **Scenarios.** What a view draws, and what the scene of a session says can be done and does, are
  asked of the code without a window (`tests/app`). The image of a session is compared with the
  frames of that session, and the station of the path that is explained is found on the pixels
  read back from the card (REQ-UI-01, REQ-UI-17).
- **A pointer without a person.** The window was opened in a GNOME Shell without a screen, on the
  development machine, and real pointer and key events were sent to it; captures were looked at.
- **By reading.** The page, and the order of the fields between the scene and the page.

| What | Scenarios | With a pointer, without a person | Day recorded |
|---|---|---|---|
| The images of a session, their proportions, their captions | APP-SHOWN-001 to APP-SHOWN-003 | Captures looked at. One error of display was found on a capture and corrected: a square frame stretched to the shape of the window (H-37) | not recorded |
| The controls of the session: pause, one step, start again, the model | APP-COND-001, APP-COND-002, APP-WINDOW-001 | Pressed, with pointer and key events | not recorded |
| Moving, resizing and folding a panel; its place at the next run | APP-PLACES-001 for what is kept | Dragged and folded | not recorded |
| Taking a device out and bringing it back | APP-DEVICE-001 to APP-DEVICE-003, APP-WINDOW-001, APP-WINDOW-003 | Done with the pointer; never across two screens | not recorded |
| The view of the machine | APP-MACHINE-001 to APP-MACHINE-003 | Unfolded with the pointer, and a capture looked at; its gauges looked at on a capture on 2026-12-25 | not recorded |
| The view of the latents, and a patch picked | APP-LATENTVIEW-001 to APP-LATENTVIEW-003 | A patch pressed on an image and on a square | not recorded |
| The view of a video model | APP-VIDEOVIEW-001, APP-VIDEOVIEW-002, APP-WINDOW-015 | Opened with the published weights beside a session that ran: its paths, its blocks, and the pace of the images meanwhile; a block pressed on the observed image; the predictions scored, with the control | not recorded |
| The view of a training, started from the window | APP-TRAINWATCH-001, APP-TRAINWATCH-002 | Started with a pointer press | 2026-12-24 |
| The weights a training wrote put in the session | APP-COND-003 | Pressed | not recorded |
| A candidate of a training put in the session | APP-TRAIN-002, APP-WINDOW-005 | A training of 600 steps started with the pointer; its choice opened, twelve candidates listed, the one of step 550 pressed: the summary of the session names the digest of that file | 2026-12-25 |
| The bricks of a model | APP-MODELVIEW-001, APP-MODELVIEW-002, MOD-LEARNED-019, APP-MODELVIEW-003, APP-WINDOW-008, APP-MODELVIEW-005, APP-WINDOW-016 | A capture looked at; with the times of its bricks, on 2026-12-25; with what passes between them, on 2026-12-25; with the times of the card, the same day; with the bar of a prediction, the same day; a model whose predictor is on the processor and the rest on a card, the same day: each box names its backend, and the three links that cross are in their colour; its predictor put on the processor with a real pointer event in a GNOME Shell without a screen, the same day: the choice opens, the session starts again and the view names the new backend | not recorded |
| A line that says where its value comes from | APP-EXPLAIN-001 | Pressed | 2026-12-25 |
| The experiment saved from the window | APP-EXPER-004, APP-WINDOW-001 | Pressed once: a session at its frame 488, computed on the graphics card; its file, run again without a window on the same machine, gave the same error to its last digit and the same plan | 2026-12-25 |
| The experiment changed from the window | APP-EXPVIEW-001, APP-WINDOW-006 | Its view unfolded; a second cavity added with the pointer to scene 5, which the images and the view then showed. A capture of a scene of four cavities, with the choice of their number that took the place of that button; the choice was not pressed, nor the button that has the second cavity pulsate | 2026-12-25 |
| The machine with its links under load | APP-MACHINE-004 | A capture looked at: a thin line in each link, and both measures in words for copies in host memory; for the card, the measure under load is in its line only | 2026-12-25 |
| The window on a file of another format | APP-EXPVIEW-003, APP-WINDOW-006 | A capture of a session on a MetaImage file made for it, a test pattern: the choices of the file, of what produced it and of what its data is are beside that of the source, and the banner says the origin chosen. No NIfTI volume and no DICOM image was looked at in the window | 2026-12-25 |
| The recorder in the window | APP-DEVICE-006, APP-WINDOW-010 | Captures of its view over the session and in its own window, a real pointer event taking it out, in a GNOME Shell without a screen: the boxes, the strokes and the words are apart. A first capture showed its own window saying that the storage does not tell what is left while the bar was drawn from it: corrected, and in the scenario since | 2026-12-25 |
| A real arm in the window | APP-ARM-002, APP-ARM-003, APP-WINDOW-025 | Captures of its view beside that of the simulated arm in a GNOME Shell without a screen, on an arm imitated at a pseudo-terminal, a real pointer event reading it again. A first capture showed the box of its moves too small to be read, because the base was drawn with it: the base was taken out of the view. |
| A real arm armed in the window | APP-ARM-004, APP-ARM-005, APP-WINDOW-026, APP-PAGE-003 | In a GNOME Shell without a screen, with **an imitated arm**, real events of a pointer and of a keyboard: the three things said, the arming, a move to its end, the stop by Escape during another. The window held still, then its page alone, then the program killed: the arm was stopped, and in the last case the band said to cut the power. A first capture showed the heading of the view saying "not armed" above an arm that moved, which was put right. Nobody used it beside a real arm | 2026-12-27 |
| A real arm armed in the window, by the author beside it | REQ-UI-46, before REQ-UI-47 | The author armed the real arm, asked no move, and stopped it with Escape. They could not say whether the moves had been offered, and found the window **particularly confused and unreadable**. Captures showed why: what arms the arm was among the controls of the session, away from its view, panels were read through one another, and the view of the arm could be left partly out of the window. No move was to be tried with it, and it was replaced | 2026-12-27 |
| The screen of the real arm | APP-ARM-006, APP-WINDOW-026, APP-PAGE-004 | Captures at 1280 by 800 of each step, in a GNOME Shell without a screen, with **an imitated arm** and real events of a pointer and of a keyboard: read, ticked, armed, moved, stopped by Escape; the program killed, and the warning to cut the power; then the session, its panels where they were. Beside the scene, where the display does not let the page lie over it, a capture of the second step only: the words of the drawing are listed, and the control that arms is reached by scrolling. The author was shown a capture and found the screen clear, and crude; they had not used it then | 2026-12-27 |
| The screen of the real arm, by the author beside it | REQ-UI-46, REQ-UI-47 | The author read the arm, ticked, armed and stopped it, then did so again with one move of 4 mm up, with no help but the steps written to them before. They could not say whether the arm had moved: it goes at 0.17 mm/s, and the screen told them to look at it. The screen says since how long a move takes, that it is too slow to be seen, and that its place shows it. That was not tried beside the arm yet | 2026-12-27 |
| The screen of the real arm, dressed | APP-ARM-006, APP-WINDOW-026, APP-PAGE-001, APP-PAGE-004 | The author had found the screen clear and crude. A mock-up of three of its states was shown to them, and they accepted it. Captures at 1280 by 800, in a GNOME Shell without a screen, with **an imitated arm**: ready to be armed, armed, moving, stopped by Escape while it moved, the warning to cut the power, and the page beside the scene, where the control that arms is still reached by scrolling. Used beside the arm since: the row below | 2026-12-27 |
| The screen of the real arm, dressed, by the author beside it | REQ-UI-46, REQ-UI-47 | The author read the arm, ticked, armed it, asked one move of 4 mm down, stopped it with the stop of the window on its way, and read it again, with no help but the steps written to them before. They thought that it had stopped, and found it hard to see at that speed, even with a ruler beside it: **what tells them is the reading after**, which they have to ask for. They were asked whether the screen could be read during the move, and did not say | 2026-12-27 |
| The screen of the real arm, after a stop | APP-ARM-007, APP-WINDOW-026 | The author had to ask where the arm was to know that it had stopped. The window asks by itself since. Captures at 1280 by 800, in a GNOME Shell without a screen, with **an imitated arm** stopped while it moved, and another that is read: the wait, then what was found. Used beside the arm since, after four stops at rest: it found the arm where it was (ADR-026) | 2026-12-27 |
| The screen of the real arm, at 5 mm/s | REQ-UI-47, REQ-UI-48 | At 0.17 mm/s the author could not see whether the arm moved, and found the pace of the trials a loss of time. Moves are sent thirty times faster since; the screen says to look at the arm, and no longer that it is too slow to be seen. Used beside the arm since, for 39 moves (ADR-026) | 2026-12-28 |
| The screen of the real arm, with a camera | REQ-UI-49 | The author measured two moves with the command, from a second terminal, pressing Enter before and after each, and called it impractical: a graphical application must be pleasant and easy to use. The camera is now on the screen of the arm and measures by itself. A mock-up was shown to them and accepted first. Used beside the arm since (next lines) | 2026-12-28 |
| The arm and the camera chosen in the window | REQ-UI-50 | The author had to type both devices and three paths in a terminal. They are now chosen by their names, once, and the window is started from the menu of applications. In the mock-up they accepted. Used beside the arm since (next line) | 2026-12-28 |
| The arm, the camera and the moves in one window, by the author beside the arm | REQ-UI-47, REQ-UI-49, REQ-UI-50 | Five runs, 26 moves, with no help but the steps written to them before, and no second terminal. Asked after the second run, the author reported nothing that hindered them. **They asked two moves more than they meant to, by mistake**: nothing is asked again before a move, which is of 4 mm in the box, and nothing was changed for it. When the carried card was not recognised, the window said so and gave no figure; the author began again, and it was measured. **Along X the screen showed two lengths 13 % apart, and nothing on it told why**: the card was nearer to the base than the point the arm speaks of, which the author's own measure with a ruler showed. They asked twice how the window is started, the second time for its command: the entry of the menu was not enough to tell them | 2027-01-01 |
| What is on the arm, chosen once | REQ-UI-47, REQ-UI-49, REQ-APP-92 | The author asked for one choice in the place of the three boxes that were ticked before each run, with a distance to the card that it proposes and that they can change. Captures at 1280 by 800, in a GNOME Shell without a screen, with **an imitated arm** and an imitated camera: the choice, by the keyboard, the distance, a move that is measured, and the screen after a stop, whose sentence went to three lines and was made shorter. Used beside the arm since, for two runs, of seven and six moves. The author first did not find the choice: it comes once the arm is connected and read, which the steps written to them did not say. They kept the distance that was proposed | 2027-01-01 |
| A recording asked from the window | APP-WINDOW-011 | Captures before, during and after a recording, its control pressed with a real pointer event in a GNOME Shell without a screen: the words of the control and of the recorder change with it. Not tried: a storage that fills up | 2026-12-25 |
| A run told again in the window | APP-EVVIEW-001, APP-WINDOW-013 | Captures of the view beside a session, whole and played, its control pressed with a real pointer event in a GNOME Shell without a screen. A first capture put what a prediction is made of on the time of the step, where the events say only how long it took: it is in the lines now. While a step is played the words follow the drawing by up to half a second. Not tried: a run of more than a few hundred steps on a screen | 2026-12-25 |
| A training of the window that chooses its weights | APP-TRAINWATCH-002, APP-TRAIN-004 | A capture of a training started by a real pointer event, in a GNOME Shell without a screen: the ring is on the third candidate while the lowest error on the recording kept apart is that of a later one, and the words under the title say what the ring is of | 2026-12-25 |
| The machine with several cards | APP-MACHINE-005 | Captures of a trial build, not kept, that drew the software adapter of the development machine as a second card: at 760 by 460 the words, the links and the pictures are apart; at 620 by 420 the links of the second card touch the last line of words of the first. No machine of two cards was tried | 2026-12-25 |
| A session compared with persistence | APP-COMPARE-001, APP-COMPARE-002, APP-WINDOW-001 | A capture looked at: two lines, their words, and the line of the panel | 2026-12-25 |
| The source, the arm and the weights chosen from the window | APP-EXPVIEW-001, APP-WINDOW-006 | A capture looked at: the choices, on two rows of the panel. They were not used by hand | 2026-12-25 |
| The arm in three dimensions | APP-DEVICE-005 | From behind on the left and facing the image plane, chosen with the pointer in the list; captures looked at. From the right was not looked at | 2026-12-25 |
| The guided path | APP-PATH-001 to APP-PATH-003, APP-WINDOW-002 to APP-WINDOW-004 | Walked: the button that goes on, a press on a station, the fold of its lines and a press on one of them; the button that opens what a station names, pressed at the third station, which opened the bricks and the latents | 2026-12-25 |
| The colours of the page: the contrast of its words | APP-PAGE-001, a computation on the colours of the style | Captures looked at | 2026-12-25 |
| The statement of status, the origin of the data and the limits of the weights on every window | APP-WINDOW-001 for the origin the scene states, APP-WINDOW-009 for the limits | Looked at on captures | not recorded |
| The page served to a browser | none | Opened in one browser (Firefox, headless) at one window size | not recorded |
| The control that is held to guide the arm | APP-GUIDE-006, REQ-UI-51 | Captures at 1280 by 800, in a GNOME Shell without a screen, with **an imitated arm** and a painted camera: the two moves that teach it, the guide to a target 8 mm aside, and a press of about 90 ms, which stopped the arm. The control first moved down under the pointer when the bar of a move came above it, and the words of the moves were cut: no bar comes while it is held. What was left went away when it was let go: it stays. Not shown to the author yet, and not used beside the arm | 2027-01-02 |

What the roadmap asks of the application, that someone who has never seen the workshop follows
one experiment from disk to arm with no other help, was not tried.

## 5. Known usability problems

**Of the whole window.**
- English only. The French README is the only translated document.
- Nobody was observed using it. It was not tried with a screen reader; the choice of a model is
  drawn by the page and not by the toolkit. State is not conveyed by colour alone.
- The contrast of its words is computed from the colours of its style, for a white image under a
  panel: 4.5 to 1 at least (REQ-UI-18). It was not measured on a screen. Before this was computed,
  the labels of the lines had 2.9 to 1 over a white image, the reason of a refusal 2.9 and the
  statement of status 3.6: the panels now let less of the scene through, 18 parts in a hundred
  where they let 26, and the labels are paler. Words written over a shape of a view other than
  its backdrop and the mark of a station are not computed, nor is the size of any word.
- Over the scene, the panels cover part of the images until they are moved or folded.
- The views that float are folded when the window opens, one under the other, and nothing says
  what each holds but its title and a few words.
- Choosing the learned model for the first time stops the panel from answering while the model is
  prepared, a time that was not measured.
- A session started again shows the figures of the last start only (H-41), and the model can be
  changed while it runs, which starts it again without a question.
- A figure can be of an earlier frame than the images beside it (H-40): the line of the frames
  names the frame the figures are of, and the observed image says "frame N or later" while the
  session runs; no bound on how much later is enforced, and where the images are copied to the
  window none is named. Pausing is the way to read figures and images of one frame; after a control was used, the
  words on the screen are the ones last read, until the page has read them again.
- The page shows an answer only if it asked nothing since: an answer that comes back late does
  not undo a later one. This was read in the code and not tried.
- A page whose answer did not come asks again every second, where it used to stay blind: in the
  GNOME Shell without a screen an answer was lost once at a start slowed by the session itself.
- A window that opens for a device comes over the first one, and its place is the window
  manager's.
- No automated test covers the page (also recorded in ADR-004 and in the SAD).

**Of a comparison.** Asking for one starts the session again without a question. The two lines of
the chart are told apart by their colours, which its words name; a reader who does not tell blue
from amber has the figures of the panel only. The two often cross at the scale of the chart.

**Of the lines that explain.** Nothing on the screen says that a line can be pressed, but the
shape of the pointer over it and a word when the pointer rests. The words of one line widen its
whole row of the panel, which leaves a gap beside it. The page shows where a line of a view that
floats comes from when the scene gives it, which only the guided path does: the lines of the
machine, the latents and a training are not explained this way.

**Of the machine.** While its panel is dragged the pictures follow it with a delay, which was not
measured. Its rows are folded, so that the conditions of a measure are one click away from its
picture (H-42). Beside the scene, the pictures are drawn in a corner of the scene and their words
listed in the column, apart from them. One card only is drawn; with two cards of one model, what
each holds is told apart, what each computes is not: their kernels bear one name in the stream.
Links are drawn at rest unless `--under-load` asks for the other measure too, and nothing in the
view says that it exists. The gauge of a memory is small, and what a model of a few megabytes holds of a card of gigabytes
is two pixels of it; under host memory the word "counted" says little without the line that
explains it, which is folded.

**Of the arm.** The three scales of its view are told in words and by two faint strokes only
(H-43), and the scale of its past changes when the cavity, the tip or an estimate goes further.
The view shows that the tip swings about the cavity but not why (H-44).

**Of the latents.** The view shows nothing for the first 50 steps, while its directions are
fitted, and says so. What it draws is a projection, told in words only (H-51). It slows nothing
down that was measured, and costs a second computation of the latents at each step while it is
open. Nothing on the screen says that the images can be pressed, and beside the scene they cannot.

**Of the bricks of a model.** Its sizes do not move with the session; its times do, where there
are some: each brick says what it took at a step, on the clock of the machine or on that of the
card. On the card they are a small part of a prediction, and only a folded line says so. Its boxes are as large as their place, not as their weights or their time. Under 520
pixels of width it draws nothing and says so.

**Of a training.** The loss is drawn against its largest mean, the first, so that what follows
lies low in its plot. Two candidates whose errors differ in the fourth decimal are one line. The
session and the training share the processor, and each slows the other, which nothing on the
screen says. The window cannot choose the recordings. Closing the window stops a training that
runs, with nothing written and no question asked. With `--train-loop` a candidate takes seconds
to be judged in the loop of the arm, during which the bar of the steps does not move and nothing
says why. Putting the weights a training wrote in the session starts it again from its first
frame without a question: the figures of the session that ran are lost. With
`--train-candidates` a choice lists each candidate by its step and its error, and puts the one
that is chosen in the session, the training still running: the list grows while it is open, and
two candidates whose errors differ in the sixth decimal are told apart by nothing else. Putting
one starts the session again without a question, as above.

**Of the experiment saved.** The file is named on the command line, and the window cannot choose
another. The button says the name of the last file and not where it is. What was saved is the
session since its last start, so that a session whose model was just changed saves a few frames
only: a line of the panel now says how many, after the saving and not before, and says so when
what was saved is of an earlier start. A refusal, of a file that changed for one, is said under
the controls as any other and is easy to miss. The window cannot open an experiment.

**Of the experiment.** Its choices are in the panel of the session, away from its view, and exist
only while the view is open. A choice starts the session again without a question, and the
figures of the session that ran are lost. Nothing says what the session was before. A scene is a
number: nothing shows what a scene is before it is chosen. A choice that is refused says why
under the controls, where it is easy to miss. The choices take two rows of the panel, over the
images. Weights are known by the names of their files, and a file of the folder that is not a
patch predictor is offered as the others are, and refused once chosen.

**Of the guided path.** Nothing says that a path is there but its title. The buttons that walk
it are in the panel of the session, away from it, and exist only while it is open. Nothing on the
screen says that a station can be pressed. A station names other panels, and a button opens
them, side by side along the foot of the window: it puts them there whatever place the user had
given them, and they can hide the foot of the path. In a window too narrow for them in one row they are in
several, from the foot up, which was read in the code and tried at one width only. The button is
with those that walk the path,
and goes to a second row when the first is full.
Where its panel is too small for an explanation the text scrolls, and a thin bar at its right is
the only mark that more follows, as was seen on a capture. The figures in the text change at each
step while it is read.

**Of the page served to a browser.** It was checked in one browser at one window size. The images
have text labels; the chart has no text alternative beyond its caption and the four figures.

## 6. Evaluation

None performed. Before any evaluation, the first step would be to observe a few users of the
intended kind do two things without guidance: compare two predictors on the same stream in the
window, and follow the guided path of a session with the arm to its last station, then say what
the two figures of that station measure.
