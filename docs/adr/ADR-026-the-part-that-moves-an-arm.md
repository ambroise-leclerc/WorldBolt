# ADR-026: What moves the arm is a program of its own, in a higher safety class, and never sends it to its origin

## Status
Accepted (2026-12-27), as it was proposed the same day. It changes points 6, 12 and 17 of ADR-025; the rest of that record holds. Its acceptance is no agreement to move the arm: that is given by the author, beside it. The program is built, and the window arms it. The author armed the real arm and had it make one move of 4 mm, then stopped it on its way in a second one, on 2026-12-27. Nothing outside the arm has measured a move.

## Context
ADR-025 was written from the maker's manual. Two things were left to do before the first moves (P5): to classify again the part that moves something beside a
person, and to find what the commands really do, since `M888 P0`, which the manual describes as a setting, moved the arm against its stop.

The maker publishes the source of the firmware (github.com/Rotrics-Dev/Marlin_For_DexArm, branch `DexArm_Dev`, commit 4bc99b5 of 2024-12-09, GPL-3.0). It names itself
V2.4.4 for hardware V3.2, which is what the arm on the bench answers. It was read, on 2026-12-27; nothing of it is copied here. **That the arm runs exactly this
source is not shown.** One thing speaks for it: the geometry of the source, computed for the two places the arm gave, one set to a laser and one to a pen, gives the three angles it
gave with each, to the hundredth of a degree.

| Question | What the source does | What it changes |
|---|---|---|
| `M888 P…` | Changes the length of the tool, then moves the joints so that the tip keeps the same coordinates, without checking that the place can be reached. From laser to pen the tool is 13.3 mm longer: the arm has to fold by as much | It explains what happened on the bench. Setting a module is a move |
| Its place when power is given | Read from a sensor on each joint. Moves are accepted from then on | **The origin is not needed first**, against what the manual says |
| `M1112`, the origin | From wherever it is, turns the joints straight to those of X0 Y300 Z0, up to seven times over. The path is not checked | It can cross anything. It brings nothing that is needed |
| `M114` | While it moves, `Real position` comes from the sensors. **At rest it repeats the place that was asked for** | It cannot show that the arm arrived |
| `M895` | Gives the place from the sensors, at any time. Sets nothing, moves nothing | It can show it |
| `ok` after a move | Says that the move was taken, not that it is over | Time has to be left, and the place read |
| A place out of reach | The move is dropped, a line says `beyond limit`, **and `ok` follows** | `ok` alone proves nothing. A move can also stop on the way |
| `F` | Millimetres per minute, not per second as in the manual | `F10` is 0.17 mm/s: 5 mm would take 30 s |
| `G0` and `G1` | `G0` goes straight for the joints, not for the tip; `G1` cuts the line in pieces | Only `G1` keeps the tip on a line |
| `M410`, the stop | Watched for as bytes arrive, the USB port included, then run again in its turn, which reads the place from the sensors. The motors keep holding | The right stop. For about a second after it moves are dropped, and its `ok` is kept as long |
| `M112` | Stops everything until it is started again, **and releases the motors** | The arm may fall. Not a better stop |
| Nothing is heard any more | No time limit was found: what was taken is ended, and the motors hold | One move at a time is the only limit, as ADR-025 supposed |

The sensors have 4096 steps a turn in the usual variant of that source: 0.09 degree, which is about 0.5 mm sideways at 300 mm. The place they give is no finer than that.

## Medical Device Considerations
- **IEC 62304.** ADR-009 gives the workshop Class A because no injury can result from its failure. A part that moves an arm can fail in a way that pinches a finger, so Class A does not hold for it. Class B
  supposes that no serious injury is possible. That rests on what is not software: a small arm on a bench, a power switch in reach, no face near it. **The force of the arm was not measured**, and a pen in
  an eye is a serious injury. If either control cannot be kept, the class is C, and the arm does not move.
- **This is the author's position**, as in ADR-009. Nobody else reviewed it. It is not a claim of conformity, and it does not travel: whoever reuses the part classifies it again.
- **ISO 14971.** The hazards of ADR-025 enter the risk management file with the code. Two are added: *a move is taken for done* (`ok`, or `M114` at rest), and *the window hangs while the arm is armed*.

## Decision
1. **The part that moves the arm is a separate program**, small, that does nothing else. It alone holds the port while the arm is armed, and it holds the limits. The window asks it for a place; it refuses or
   sends. It loads no model, reads no recording, draws nothing and links no library beyond the standard one.
2. **It is Class B, and the rest of the workshop stays in Class A**, because of that separation: a fault of the window, of a driver or of a model cannot write in its memory, and what it asks is checked again.
3. **It stops when it no longer hears the window**, within a time that is stated: it sends `M410`, sends nothing after it, and disarms. *(added on 2026-12-27, as the author agreed)* **The window then asks the arm where it is, by itself, once, 10 s after** (3 s since moves are sent at 5 mm a second), with the five questions that set nothing: an answer to `M410` does not say that the arm stands still. Found more than 1 mm from where its sensors were just before the stop, it is said to have gone on, and its power is to be cut.
4. **The list of point 6 of ADR-025 becomes**: the four questions, `M895`, one straight move (`G1` with X, Y, Z and F, all four always there), and `M410`. **The origin leaves the list.** `M400`, `G0`, `M112` and every setting stay out.
5. **The arm starts from where it is.** The person puts it in the box by hand with its power off, then gives power. If it does not say that it is in the box, it is not armed. This replaces going to the origin first (points 12 and 17 of
   ADR-025), after a stop too.
6. **A move is done when the sensors say so** (`M895`), within a distance and a time that are stated. An `ok` never says it. Any line that is not expected, `beyond limit` first of all, stops everything. *(added on 2026-12-27)* The distance is counted from what the sensors were from the place the arm plans from when it was armed, which is itself held within 1 mm. The box holds for the sensors as they are.
7. **The unit of `F` is measured before it is believed.** The first moves are sent with `F10`: 5 mm in about 30 s if the source is right, in about half a second if the manual is. No other value is sent until that is written here. *(added on 2026-12-27)* **It was measured: `F10` is 10 mm a minute**, as the source says. No other value is sent for all that: that is another decision. *(added on 2026-12-28)* **That decision is taken: a move is sent with `F300`, which is 5 mm a second**, and nothing else is. The author took it: a move of 4 mm took 24 s, could not be seen, and a camera that measures it
   may drift meanwhile. It is half of what point 10 of ADR-025 allows. It rests on the unit that was measured, on this arm; the arm is armed only when it gives the firmware and the hardware that were on it.
8. The other limits of ADR-025 do not change: its box, 5 mm, 10 mm/s, one move at a time, a person beside the arm who arms it for one run.
9. *(added on 2027-01-02)* While a camera guides the arm, this program also holds that a control is held down, how old the image of each move is, and for how long it is guided ([ADR-028](ADR-028-a-camera-guides-a-real-arm.md), points 8, 9 and 12). It raises no limit. It is built; nothing asks for it yet.

## Alternatives Considered
- **The whole workshop in Class B.** Simple to state. Every view, every backend and the libraries under them would have to be verified as if an injury could come from them, which would not be done.
- **The mover as a module of the same program.** Less to write. A fault anywhere in the process could reach it, and a window that hangs would take the stop with it: the separation that keeps the rest in Class A would be words.
- **Going to the origin first, as the manual asks.** Its path is held by none of the limits, and the source shows that nothing needs it.
- **`M400`, to wait for the end of a move.** It answers when the move is over, but keeps other commands waiting meanwhile. Reading the place does as well and keeps the arm able to answer.
- **Changing the firmware**, to add a time after which it stops when it hears nothing. It would be the best answer to a lost cable. It is also a way to make the arm unusable, and it would no longer be the one that was read.

## Consequences
### Positive
- The one move that no limit held is gone from the plan.
- What has to be verified most carefully is small, and can be tried whole on an imitated arm.

### Negative
- A second program to build, to start and to speak with.
- With `F10` the first trials are very slow.

### Risks
- The source may not be what the arm runs. What rests on it is looked at on the bench before it is relied on: `M895` first, which only reads.
- The arm still ends the move it has when the cable is lost.
- One person is the author, the operator and the reviewer.

## Verification
On imitated arms that behave as the table says, one of them at the other end of a pseudo-terminal: the limits and the arming (ARM-MOVE-001), the end of a move, with an arm that says `ok` and does not move
(ARM-MOVE-002), the stops (ARM-MOVE-003), and the lines that reach a port when the window is gone, silent or deaf (ARM-MOVE-004). Six faults were put in the gate on purpose: two were not seen at first, the scenarios were
completed, and each is now seen. **No scenario shows that a real arm stops.** What was chosen while it was written:
- a move is 2 mm at least, twice the 1 mm allowed around its end: a shorter one could not be told from no move;
- a move is over when the arm is near its end **and** its motors made every step: `M114` counts the steps planned, then the steps made. Near its end and late, an arm may still move, which a review found;
- a stop is sent one second after the last word of the window, and at most half a second later when an answer of the arm is waited for just then. *(changed on 2027-01-02)* It no longer waits for that answer: who asks is looked at every 20 ms meanwhile;
- it is armed only for the firmware V2.4.4 and the hardware V3.2, whose source was read, and only for a pen;
- the program is built with `WORLDBOLT_ARM_MOVES`, off by default. Its code is always built into its scenarios.

The window arms it, asks it one move of 4 mm at a time, and keeps the record of the run (ADR-025, point 20), in `worldbolt.app.armed`. It passes on that it is alive only when its page asks and its loop turns. On 2026-12-27, on an imitated arm
and on one machine, the window was held still five times during a move: the arm was stopped 0.79 to 0.98 s later, for a limit of 1 s after the last word.

![An imitated arm, armed and moving, on the screen of its own: the step, what to look at, its place, where it is sent, its moves, and the band with the stop](../images/real-arm-armed.png)

**On the bench, on 2026-12-27**, the author asked the arm where it is with `worldbolt --read-arm`, in three places where it had been put by hand with its power off. It was seen not to move in the first; nothing was noted of the two others.

| `M114`, the place it plans from | `M895`, its sensors | Apart |
|---|---|---|
| X8.66 Y297.19 Z-92.87 | X8.19 Y296.60 Z-92.57 | 0.81 mm |
| X8.67 Y297.25 Z-4.98 | X8.22 Y297.65 Z-4.42 | 0.82 mm |
| X8.27 Y299.46 Z16.93 | X8.29 Y299.99 Z17.12 | 0.56 mm |

- `M895` answers as its source says. In the first place the tip of the pen was about 2 mm above the sheet: **the lowest place of the box is some 95 mm above the table**, not on it.
- **The two are not apart by a constant**: at the base, by one step of its sensor in the first two places and by nothing in the third. It is therefore measured at each arming, and no value is written in the program. The source has the arm take its place from its sensors just after it gives power to its motors: they may settle after that. This was read and not shown.
- With a tolerance of 1 mm counted from the place asked for, one more step of a sensor would have stopped a sound move. It is therefore counted from what was measured at the arming (point 6). The price is an arm that may be 2 mm from where it was sent. A tolerance of 2 mm would
  have been simpler, and would have seen an arm that goes aside later.

**Armed for the first time, on 2026-12-27**, by the author, in the window, some 40 s and with no move asked. The place its sensors give went back and forth by about 0.2 mm, one reading to the next. The author then pressed the stop. `M410` was sent, no answer
came in the 500 ms it was given, and the window said to cut the power. By the source the answer is kept for about a second, which had been read for the moves and missed for the `ok`. It is now given two seconds, and the window waits four for the
program to say that it stopped the arm. The warning comes up to a second and a half later when the arm does not answer.

The third place is well within the box. The author said that the base is fixed and that the instruments at its left were moved away.

**Armed again, then moved, on 2026-12-27**, by the author beside the arm, its power given again before, on the screen of its own:

- *Armed for 10 s with no move asked, then stopped.* The author saw nothing move. `M410` was answered in 1.00 s.
- *Its first move, 4 mm up.* The arm said Z17.12 and was sent `G1 X8.28 Y299.82 Z20.96 F10`.

| | From the source | Measured by the arm |
|---|---|---|
| Time for the 3.84 mm it had to go | 23.0 s at 10 mm a minute, 0.4 s at 10 mm a second | its motors had made every step when it was asked, 23.1 s after the move was sent |
| Its height, by its sensors | Z17.12 to Z20.96 | Z17.12 to Z20.71 |
| Where it ended, by its sensors | | 0.25 mm from where it was sent, and still for the 20 s that followed |

It was then stopped, at rest, and answered in 1.00 s. The author heard no noise, and **could not say whether it had moved**: 0.17 mm/s is too slow to be seen. The window now says how long a move takes, that its place is what shows it, and what the sensors say was made of the 4 mm that were asked. The two are not of one measure: the first move filled 0.94 of the bar.

**Stopped while it moved, on 2026-12-27**, by the author beside the arm, on the same screen, since dressed. The arm said Z20.71 and its sensors Z20.26 to Z20.38, one reading to the next. It was sent down, `G1 X8.27 Y299.48 Z16.38 F10`, and the author pressed the stop of the window on its way:

| Since the move was sent | | Its height, by its sensors |
|---|---|---|
| 13.9 s | the last reading before the stop | Z18.23 |
| 14.0 s | the stop is asked; at 10 mm a minute from Z20.71 it would be at Z18.37 | |
| 15.0 s | `M410` is answered, 1.00 s after; the program closes the port | not read |
| some 26 s | it would have come to its end, had it gone on | Z16.38, where it was sent |
| later, at a time that was not noted | the author reads the arm again, and gives what the window shows | Z18.23 |

It stopped on its way, 1.85 mm above its end, and the reading after gives the height of the last one before the stop. In this move its sensors told its height by steps of 0.12 to 0.29 mm: a way shorter than that, made after the stop, would not show. The author thought that it had stopped, and could hardly see it, with a ruler beside it, at that speed.

**What this does not show.** Every figure is of the arm's own sensors: nothing outside the arm measured a move. It is two moves, one up and one down, in one place, and one stop on the way, at the slowest speed: how far an arm that goes faster runs on is not known. The program reads nothing after a stop: where the arm stopped was known because the author asked it again.

**Since then the window asks by itself** (point 3). At 10 mm a minute an arm that went on is 1.7 mm further after 10 s, and its sensors go by steps of up to 0.3 mm: 1 mm lies between the two. What this does not see: an arm stopped less than about 1 mm from its end, which has no further to go; one that went on by less than 1 mm, whose distance is said and nothing more; and one that is armed again within the 10 s, which its program looks at instead. Nothing is asked when the window is closed, nor when the power is to be cut already. It was tried on imitated arms only.

**Three moves more, on 2026-12-27**, by the author beside the arm, in one run at `F10`:

| Sent to | Where its sensors said it ended | |
|---|---|---|
| Y303.52, away from its base | Y303.30 | near its end after 18.7 s |
| Z22.16, up | Z21.81 | near its end after 18.1 s |
| Z25.81, up | Z23.43 at the last reading | stopped by the author on its way; `M410` answered in 1.00 s |

**Up then down, seen by a camera, on 2026-12-28**, by the author beside the arm, at `F10`, both cards at 3.1 pixels a millimetre (ADR-027):

| | Asked | By its sensors | By the camera |
|---|---|---|---|
| Up | 4.00 mm | 3.87 mm | 3.88 mm |
| Down | 4.13 mm | 4.01 mm | 3.94 mm |
| There and back | 0.15 mm | 0.23 mm | 0.17 mm |

The still card moved by 0.05 mm at most meanwhile. **For these two moves, what the arm says and what the camera sees agree within 0.07 mm**, which is less than one step of its sensors (0.12 to 0.29 mm). It is one axis, one place, one pace, and the millimetre of the camera is the one the author measured on the paper.

The record of that run has no end. A window whose terminal was closed left such a record, on an imitated arm: the program that moves the arm stops it by itself then, but nobody writes that it did. How the author ended this one is not known. The window now takes such an end for its closing, and the record says so.

**Its three axes at 5 mm/s, seen by a camera, on 2026-12-28 and 2027-01-01**, by the author beside the arm, in five runs at `F300` from the screen of the window. Twenty-six moves were asked, each of some 4 mm, and all were made. The camera measured twenty-two. Lengths of the way, in millimetres, in the order of the moves:

| Axis | By its sensors | By the camera | Apart, at most |
|---|---|---|---|
| Up and down (Z), eleven moves | 3.87, 3.87, 3.81, 3.94, 4.09, 3.68, 4.24, 4.01, 3.98, 4.00, 4.00 | 3.84, 3.95, 3.82, 3.85, 3.93, 3.66, 4.22, 3.97, 3.96, 3.97, 3.97 | 0.16 |
| Away and towards (Y), three moves | 3.84, 3.98, 4.16 | 3.93, 3.78, 3.99 | 0.20 |
| To one side and back (X), eight moves | 4.13, 3.69, 4.14, 4.14, 4.16, 4.14, 4.14, 3.68 | 3.89, 3.25, 3.46, 3.43, 3.54, 3.26, 3.52, 3.56 | 0.88 |
| The same, for a card 260 mm from the axis of the base | 3.58, 3.20, 3.59, 3.59, 3.61, 3.59, 3.59, 3.19 | the same | 0.37 |

**Along X the camera saw 87 % of what the sensors say, and the card was not where the arm says that it is.** To go to one side the arm turns about its base. What it says is the way of a point that it holds to be 300 mm from that axis. The author measured the middle of the card at about 260 mm from it, with a ruler: such a card goes 260/300 of that way, which is 87 %. The eight ways make 27.91 mm for the camera, 32.22 mm for the sensors and 27.92 mm once that is counted. A ruler read to 5 mm leaves 2 % on it: that the two sums are so near is partly chance.

**Once the place of the card is counted, what the arm says and what the camera sees agree within 0.20 mm on two axes and 0.37 mm on the third.** What that is worth:

- The correction was made by hand, afterwards. The window did not make it then, and does since (ADR-027, point 10).
- That the point the arm speaks of is 300 mm from the axis is what the arm says. It was not measured.
- On 2027-01-01 the pen holder was taken off for the card to face the camera, and the card was on the arm itself. The record of these runs says that a pen was mounted, which is what the window wrote when "a pen, or an empty holder" was ticked: neither was there. What is on the arm is chosen since, and nothing is one of the choices.
- The card and the glass of the camera were not quite parallel, by the author's eye, 250 mm apart. The distance is not used: the scale is that of the card. A card or a camera that is aslant does make a way wrong, by how much was not measured.
- What is left along X is under one step of the sensors, which are some 0.45 mm apart there. That it is the cause was not shown.
- These are lengths. In which direction the arm went is not compared (ADR-027, point 9), nor is the place where it ended.
- It is one arm, in a small part of its box: X from -2.74 to 11.51, Y from 294.07 to 301.72, Z from 1.06 to 8.25 by its sensors, when it was at rest or nearly.
- Four moves along X gave no figure of the camera, and the window said why: in two the card went towards the camera or from it, seen from the side, and in two others the carried card was not recognised at one end, the camera then facing the arm. Why it was not is not known.
- The author asked two moves more than they meant to, by mistake, in one run. Each was checked as any other, and the arm stayed in its box.

Each run was ended by the stop of the window with the arm at rest: `M410` was answered in 1.0 s. 4 s after four of them its sensors were 0.00 mm from where they were; the window was closed before that in the fifth. **No move at 5 mm/s was stopped on its way.** The author heard nothing unusual in the second run, the only one they were asked about.

**An arm that went aside by 0.9 mm at each move, on 2027-01-01**, by the author beside the arm, in a sixth run at `F300`, nothing mounted, the card supposed 40 mm nearer to the axis than the point the arm speaks of. Seven moves were asked and made, and the camera measured the seven:

| | By its sensors | The same, where the card is | By the camera | Apart, at most |
|---|---|---|---|---|
| Up three times, down once | 4.10, 4.23, 4.25, 3.96 | 4.07, 4.21, 4.23, 3.93 | 4.01, 4.06, 4.13, 4.01 | 0.15 |
| To +X, three times | 3.23, 3.21, 2.76 | 2.80, 2.78, 2.39 | 2.62, 2.70, 2.67 | 0.28 |

The lengths agree. **The arm did not go where the window meant it to**: each of the four moves up and down also took it 0.92 mm towards -X by its sensors, and each move towards +X ended 0.78 to 1.24 mm short.

- *Why.* When it was armed the arm planned from X0.92 and its sensors gave X0.00: 0.92 mm, under the 1 mm beyond which it is not armed. The window took the place of the sensors, added 4 mm along one axis, and sent the arm there. An arm takes a place in its own measure: it was sent 0.92 mm aside each time, and again at the next. In the five runs before, the two were at most 0.58 mm apart at the arming, and it was not seen.
- *Was it the camera, aslant?* The author asked. It is turned by some 5 degrees in the plane of its image, from the directions in which the cards went in the last three runs. That makes a move up seem to go to one side and a move down to the other; here the card went to the same side both times. With the 5 degrees taken out, the camera gives 0.77, 0.83, 0.77 and 0.98 mm aside where the sensors give 0.80 for the card. **The arm did go aside.**
- *(corrected on 2027-01-02)* **Those 5 degrees are not those of the camera.** A way is given in the plane of the card the arm carries, and a camera that is turned turns the card as much as its way: computed images show that it changes nothing. They are between the card and the arm: the card was fixed aslant, or the arm does not go straight up. Which of the two was not looked at. They are taken out in the same way, and the arm did go aside.
- *What was changed.* The window adds the 4 mm to the place the arm says that it plans from, which its program reads before each move, and asks nothing of an arm that did not say it. The sensors still judge each move, as before (points 5 and 6). `worldbolt-arm` and its limits are as they were.
- Why the two were 0.92 mm apart that day is not known.

**The same with what was changed, on 2027-01-02**, by the author beside the arm, nothing mounted, at `F300`: up three times, then down three times. When it was armed the arm planned from X2.28 Y296.68 and its sensors gave X2.74 Y297.21, 0.72 mm apart in all, so that the
fault would have shown again. **It did not**: its sensors gave X2.74 after each of the six moves, and after the last the very place they gave at the arming. The camera measured the six, 3.84 to 3.97 mm, at most 0.14 mm from the sensors. It saw the card go 0.50 mm
to the right in all on the way up and 0.50 mm to the left on the way down: that is what is seen of a card that sits some 2.5 degrees aslant on the arm, and no longer an arm that goes aside. It was 5 degrees in the runs before: nobody noted whether the card had been fixed again. The stop, at rest, was answered in 1.0 s, and 4 s later the sensors were 0.00 mm from where they were.

**What 5 mm a second changes** *(2026-12-28)*. It was written before the runs above.

- A move of 4 mm takes some 0.8 s, and what the arm needs to gather its speed. **Hardly anybody stops one on its way**: what holds is that a move is of 5 mm at most, that none waits behind it, and the power switch.
- A window that hangs is found out after a second: the move is over by then.
- The place is read every 0.2 s, in which the arm goes 1 mm. An arm that goes aside is found out that much later than it was.
- The window asks where the arm is 3 s after a stop, and no longer 10. An arm that was stopped on its way may be found 2.5 mm from its last reading, 1 mm when it was at rest, before it is said to have gone on: most moves have less than that left to go, and **an arm that ignored the stop then ends its move without being told from one that obeyed**.
