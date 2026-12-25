# Usability engineering file

> IEC 62366-1. Scope: see [`../../README.md`](../../README.md). Version described: 0.1.0.
>
> No usability engineering process has been run: no user research, no formative or summative
> evaluation. This file records the use specification and the user interface as they are, and the
> use-related hazards the design already answers.

## 1. Use specification (§5.1)

- **Intended use.** Research, teaching and demonstration of predictive models on image streams.
  No medical purpose.
- **Users.** Engineers and researchers in imaging or machine learning, who know what a mean
  squared error is. Not clinicians in a clinical role, not patients.
- **Use environment.** A workstation; a terminal and a web browser on the same machine.
- **Operating principle.** The user chooses a source and a predictor; the workshop shows, for each
  frame, what was observed, what had been predicted and their difference, with the error over
  time.

## 2. User interfaces

**Command line** (`worldbolt --help`). Runs a session and prints a summary: the stream, the origin
of its data, the model, the number of frames observed and scored, the mean and worst error, the
PSNR. A command line it cannot honour is refused with the reason and the usage text.

**Probe** (`worldbolt --probe`, `--probe-read FILE`). Prints what the machine is made of, with each
accelerator, the drivers that show it and the memory domain it computes in, and the links measured
on it, including both directions between host memory and each card. Each link says how it was measured (transfers at a time, at rest, bytes
verified), gives the median and the 95th percentile side by side, and lists what was not measured
as unknown with the reason.

**The arm** (`--robot`). The summary gains four lines: what simulates the arm, with the words
"simulated: nothing real is moved"; how the tissue drifts; what guides the arm; and how far the
cavity was from the centre of the frames, on average and at worst. The page does not show the
arm: **gap**.

**Page** (`worldbolt --ui`). One screen:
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

## 3. Characteristics related to safety, and use errors (§5.2, §5.3)

| Use error | Consequence | What the interface does | Hazard |
|---|---|---|---|
| Taking a test pattern for a clinical image | A figure is given a meaning it does not have | The origin notice is always visible and names the data for what it is | H-05 |
| Taking the workshop for a clinical tool | Output weighs on a decision about a patient | The footer states the status on every screen; nothing in the interface refers to a patient | H-01 |
| Reading the amplified error image as the true error | The model looks worse than it is | The caption says the difference is shown four times brighter; the figures are not amplified | H-04 |
| Comparing figures of two runs with different sources | A wrong ranking of two models | The header shows the stream; restart replays the same stream with another model | H-03 |
| Not noticing that the stream ended or failed | Figures read as still updating | The status line says so; the run control is disabled | H-06 |
| Believing a learned model is running when another is, or not knowing which weights | Figures attributed to the wrong model | The choice in the page and the summary of the command line name the weights by their digest and the engine | H-15 |
| Taking a slice of a real volume for an image in its anatomical orientation | Left taken for right | The name of the stream, in the header of the page and in the summary, says that the orientation is not applied | H-19 |
| Reading a probe's figure as a constant of the machine | A placement decided on a figure that does not hold | Each link states its conditions; the 95th percentile is beside the median; unknown is written, not left blank | H-10 |
| Reading a figure measured in memory as the disk's | A wrong idea of how fast weights can be streamed | The device behind the file is named; without one, no figure is given | H-11 |

**What is planned.** The interface described above is to be replaced by a native application
(ADR-017): a scene rendered on the card, translucent panels over it, device panels that detach.
This file will be rewritten with it, starting from its use specification. Two errors of reading
are already foreseen and belong to its design: a visualisation made for the eye, a projection of
a latent space above all, taken for a measure; and a diagram of the hardware with moving flows
taken for more than what the engine reported.

**What exists of it.** `worldbolt --view` shows a session in a native window (ADR-017): the
observed frame, the prediction and their difference side by side, each with its caption, and a
panel with the frames observed and scored, the error of the last step, the mean error, the time to
predict and whether the session runs, is over or stopped on an error. What explains rather than
what is watched, the source, the model and its engine, what the engine moved and computed, is
folded away when the panel lies over the scene. Every window carries the statement of status and
the origin of the data in its title and in its page. A second window can show the source alone.
`worldbolt-native-trial` shows a loop of simulated frames in the same window and measures what
showing costs.

From the window the user pauses the session and runs it again, runs one step, starts it again and
chooses its model, and sees the error of the last steps drawn over time. There are three panels,
the session with its controls, the chart, and what is shown with what it cost; each is moved,
resized and folded, and is found where it was left at the next run. What the window lacks, against
the browser page: the frames are not each labelled with their sequence.

The window also has a small view of the machine, in a panel named Machine that is folded when
the window opens: unfolded, it floats over the session, is moved by its heading and resized by its
corner. It has a picture for each part, in the order the data of a step goes: the source, the
processor, host memory, the card, the window, and the storage of the weights under host memory.
Links are as wide as what was measured on them; dots move on a way while something moves over
it; an amber ring is around the picture where the model is computed, a red one around the picture
of the longest part of a step; a bar at the foot gives the time of a step against the time
between two frames, with a sentence that says whether anything limits the session. Rows folded
under the view say each measure with its conditions and its day. Known problems of this view:
while its panel is dragged the pictures follow it with a delay, which was not measured; its rows are folded, so
that the conditions of a measure are one click away from its picture (H-42); beside the scene,
when the display does not qualify for the page over it, the pictures are drawn in a corner of the
scene and their words listed in the column, apart from them; one card only is drawn.

The source and, when the session has one, the simulated arm are devices of the experiment: a
control of the first window takes each out into a window of its own, the session running, and
the same control, or closing that window, brings it back. Where the image of the source was, the
first window keeps a frame, a socket and a link towards the prediction, with dots while frames
enter, and says that the source is in a window of its own. The arm has a panel that floats like
the machine's: the line of its tip enlarged, with the tissue, what the image covers, where the
cavity is, where the guidance saw it, where the tip was asked to be and where it is; under the
line, the same over the last four seconds, so that what was estimated can be compared with the
truth and the delay of the arm be seen; beside them, the arm seen from above. Known problems of
the devices: a window that opens comes over the first one, and its place is the window manager's;
the three scales of the view of the arm are told in words and by two faint strokes only (H-43),
and the scale of its past changes when the cavity, the tip or an estimate goes further; the view shows that
the tip swings about the cavity but not why (H-44); taking a device out and bringing it back was done with
real pointer events in a GNOME Shell without a screen, not by a person, and never across two
screens.

With a learned model the window has a panel of the latents, which floats like the machine's: the
path of the mean latent of a frame over the last steps, along the two directions it varies most
along, and the patches of the last frame coloured along the first. Known problems of that view:
it shows nothing for the first 50 steps, while its directions are fitted, and says so; what it
draws is a projection, told in words only (H-51); it slows nothing down that was measured, and
costs a second computation of the latents at each step while it is open. A patch is picked by
pressing the pointer on an image or on a square of that view, and let go by pressing it again:
nothing on the screen says that the images can be pressed, and beside the scene they cannot. A
page whose answer did not come asks again every second, where it used to stay blind: in the
GNOME Shell without a screen an answer was lost once at a start slowed by the session itself.

With `--train` the window has a button that starts a training and a panel that shows it: the
loss of its batches, each candidate beside the two persistences, a sample of what goes in, and
how far it is. It was started with a real pointer press in the GNOME Shell without a screen, on
the development machine, on 2026-12-24: no person used it. Known problems of that view: the loss is drawn against its
largest mean, the first, so that what follows lies low in its plot; two candidates whose errors
differ in the fourth decimal are one line; the session and the training share the processor, and
each slows the other, which nothing on the screen says; the window cannot choose the recordings,
which are given on the command line; and closing the window stops a training that runs, with
nothing written and no question asked. With `--train-loop` a candidate takes seconds to be
judged in the loop of the arm, during which the bar of the steps does not move and nothing says
why. Once a training has written, a button puts its weights in the session, which starts again
from its first frame without a question: the figures of the session that ran are lost, as when
its model is changed.

With a learned model the window has a panel of its bricks: boxes and links, with the sizes of
what passes. Known problems: it does not move with the session, and could be taken for a view
that does; its boxes are as large as their place, not as their weights or their time; under 520
pixels of width it draws nothing and says so.

A line of the panel of the session says where its value comes from when it is pressed: words
appear under it, and stay while the figures are read again. It was pressed with a real pointer in
the GNOME Shell without a screen, on the development machine, on 2026-12-25: no person used it.
Known problems: nothing on the screen says that a line can be pressed, but the shape of the
pointer over it and a word when the pointer rests; the words of one line widen its whole row of
the panel, which leaves a gap beside it; and the lines of the panels that float, the machine, the
latents and a training, are not explained this way: their own fold says what they say and from
what. The page now shows where a line of a panel that floats comes from when the scene gives it,
which only the guided path does.

The window has a guided path, a panel that floats: five stations in a row, the frames, the
weights, a latent, the score and the arm, and under them the explanation of one, with the
figures of the session set in it. It was walked with a real pointer in the GNOME Shell without a
screen, on the development machine, on 2026-12-25: the button that goes to the next station, a
press on a station, the fold of its lines and a press on one of them. No person followed it,
and what the roadmap asks of it, that someone who never saw the workshop follows an experiment
with no other help, was not tried. Known problems: the panel is folded when the window opens,
and nothing says that a path is there but its title; the buttons that walk it are in the panel
of the session, away from it, and exist only while it is open; nothing on the screen says that
a station can be pressed; a station names other panels and does not open them; where its panel
is too small for an explanation the text scrolls, and a thin bar at its right is the only mark
that more follows, as was seen on a capture; the figures in the text change at each step while
it is read; and the path is in
English only, as the rest of the window.

With `--save-experiment` the window has a button that saves the session as it stands as an
experiment, and then says the name of the file it wrote. It was pressed with a real pointer in
the GNOME Shell without a screen, on the development machine, on 2026-12-25: no person used it.
The session was at its frame 488, computed on the graphics card; its file, run again without a
window on the same machine, gave the same error to its last digit and the same plan. Known
problems: the file is named on the command line, and the window cannot choose another; the
button says the name of the last file and not where it is; what was saved is the session since
its last start, which nothing on the screen says, so that a session whose model was just changed
saves a few frames only; a refusal, of a file that changed for one, is said under the controls as
any other and is easy to miss; and the window cannot open an experiment: it is given on the
command line.

Known problems: over the scene, the panels cover part of the images until they are moved or
folded; choosing the learned model for the first time stops the panel from answering while
the model is prepared, a time that was not measured; a session started again shows the figures of the last
start only (H-41); a figure can be half a second older than the images beside it (H-40); the
choice of a model is drawn by the page and not by the toolkit, and was not tried with a screen
reader; nobody was observed using the window, and its contrast was not measured. The controls and
the moving of a panel were exercised with real pointer and key events in a GNOME Shell without a
screen, not by a person. One error of display was found on a capture and corrected: a square frame stretched to
the shape of the window (H-37).

## 4. Known usability problems

- English only. The French README is the only translated document.
- The page was checked in one browser (Firefox, headless) at one window size.
- State is not conveyed by colour alone, but no contrast measurement was made, and the page was
  not tested with a screen reader. The images have text labels; the chart has no text
  alternative beyond its caption and the four figures.
- The predictor can be changed while running, which restarts the stream without asking.
- No automated test covers the page (also recorded in ADR-004 and in the SAD).

## 5. Evaluation

None performed. Before any evaluation, the first step would be to observe a few users of the
intended kind run a comparison of two predictors without guidance.
