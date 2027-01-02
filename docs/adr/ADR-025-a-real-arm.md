# ADR-025: A real arm moves only when the person beside it asks, within limits the workshop holds

## Status
Accepted (2026-12-27), as it was proposed on 2026-12-26. The first trials that move the arm also wait for the explicit agreement of the author, given while beside it. Points 6, 12 and 17 are changed by [ADR-026](ADR-026-the-part-that-moves-an-arm.md) (2026-12-27): the arm is never sent to its origin.

## Context
Track P of the roadmap goes from a camera to a small desktop arm on a bench, with a printed target. Everything the workshop has
commanded so far is simulated (ADR-007), and a mistake there costs a figure. Here it can cost a pinched finger, a broken
arm or a camera knocked off its stand.

The arm that is joined to the development machine is believed to be a Rotrics DexArm. This was not confirmed: the machine sees a USB serial port
of a general kind (STMicroelectronics, 0483:5740), which other devices have too, and the workshop never opened it.

What follows was read in its maker's manual (manual.rotrics.com) and in the maker's own Python client, on 2026-12-26. **None of it was tried.**

| Question | What the maker says |
|---|---|
| Commands | G-code compatible with Marlin, over a serial link; `ok` after a command, `unknown command` when it is not one |
| Where it is | `M114` gives the position in mm. That it means something before the arm went to its origin is not said |
| Origin | `M1112` goes to X0 Y300 Z0, and is to be sent first after power is given. By what path and how fast is not said |
| Speed | The manual gives `F` in mm/s, 40 by default; it is in mm a minute on the arm of the bench, as was measured since (ADR-026). The maker's client sends 2000 by default and states no unit |
| Limits of place, of speed | No figure was found, nor what the arm does when asked to go out of reach |
| Stopping | `M410` stops the motors at once, and their position is then not to be trusted. `M112` stops it until it is started again |
| Motors released | `M18` lets the arm be moved by hand. Whether it falls is not said, nor what it does when power is cut |
| Link lost | Nothing was found: no time after which an arm that hears nothing stops, and nothing on moves already accepted |

Two things follow. **The arm cannot be counted on to stop by itself** when the workshop, the machine or the cable fails. And **the limits have to be held by the workshop**,
since none is known to be held by the arm.

## Medical Device Considerations
- **Scope.** ADR-007 says that driving a physical robot is outside the workshop. This record changes that for one case only: a desktop arm on a bench,
  with a printed target. No person, animal, tissue or ultrasound probe is in its reach. Anything else stays outside, and needs a record of its own.
- **IEC 62304.** ADR-009 gives Class A because no injury can result from a failure of the software. That reason does not hold for a part that moves
  something beside a person. The classification of that part is to be made again before P5.
- **ISO 14971.** The hazards are below. They enter the risk management file with the code that brings them, each with what verifies its control.
- **IEC 62366-1.** What says that an arm is real, armed or stopped is an interface that safety rests on, for the first time in the workshop.
- **IEC 81001-5-1.** Whoever can send bytes to the port can move the arm, by the workshop or without it. The workshop protects only its own way to it.

## Decision

### Who may ask
1. **Only a person who is beside the arm, sees it, and can reach its power switch.** They name the device on the command line; nothing looks for one. *(changed on 2026-12-28)* Or they choose it in the window (`--choose-arm`), among the serial ports on USB that are plugged in, listed by the names that the system has read: choosing it and pressing Connect is naming it. **Nothing is opened before.** The author asked for an application that is easy to use, started from the menu and not from a terminal. A name is no proof of what is at the other end: what the arm answers is still compared before anything else.
2. **They arm it, for one run, in the native window.** Arming is never a default, is not kept, and ends with the run, at any stop, and when the window closes. *(changed on 2027-01-01)* Before, three things were ticked each time: a pen or an empty holder, nobody and nothing within reach, the power switch within reach. **The author asked for one choice instead**: what is on the arm. The other two hold as before and are no longer confirmed: the sentence above the button that arms says them, and the record no longer says that a person did. What is on the arm is asked once, and again after another arm is chosen or its power was cut.
3. **Nothing else can arm it or ask it to move**: not an experiment file, a recording, a training, a scenario, the browser page, a program that drives the workshop, or an
   assistant that writes code in this repository.
4. **A model never commands.** It gives an estimate of where a target is. What is sent is made by one gate, which holds the limits below whatever it is asked.

### What may be sent
5. **One file talks to the arm, and it knows a list of commands.** What is not in the list cannot be sent: there is no way to pass text through.
6. **The list has two parts, and the first is all there is until P5.** Reading: the version of the firmware and of the hardware, the position, the module that is mounted. Moving: going to the origin, a
   straight move, and stopping. A build has the second part only when it was configured for it, which is off by default.
7. **Never in either part**: releasing the motors, writing or resetting settings, changing the calibration, restarting into the loader, and any command of a laser, a heater, a pump or a conveyor. If the module that is mounted is a laser or a heater, or is not known, the arm is not armed. *(added on 2026-12-27)* The arm only says which module it was set to: the person looks at what is mounted, says it, and the arm is armed only if both agree. *(changed on 2027-01-01)* They choose between a pen holder, with a pen or empty, and nothing; what is neither is not to be armed. With nothing mounted the arm is still set to a pen, and is armed so.

### Limits
8. **Of place**: a box in the coordinates of the arm, set by the person at the bench, no larger at first than 30 mm to each side of the origin, and never under it. A move is refused, not cut short, when its end is out of the box.
9. **Of a move**: 5 mm at most at first. **One at a time**: the next is sent only when the arm said that it received the last one, and when the position it gives says that it arrived. No move ever waits in the arm behind another, so that an arm that is no longer
   talked to has at most one short move to end.
10. **Of speed**: 10 mm/s at most at first. Until the unit of `F` is measured on the arm, the value sent is one that respects the limit in both readings, mm/s and mm/min. *(added on 2026-12-28)* It was measured, and moves are sent at 5 mm/s (ADR-026, point 7).
11. **These figures are choices of prudence and not measures.** They are raised only by a change to this record, on what P5 measured.
12. **Going to the origin is a case apart**: its path and its speed are the arm's own, and no limit above holds it. It is asked for by itself, each time, after the person said that all the space the arm can reach is clear. It is never sent by the workshop of its own accord, nor to
    recover from a stop.

### Stopping
13. **The emergency stop is the power switch of the arm, or its plug, within reach of the person.** What the arm does when power is cut is to be seen before the first move, the person holding it or with nothing under it. *(added on 2026-12-27)* The author cut the power, at the place the arm was in, with an inert pen holder: it stayed where it was, and gave less resistance when it was moved by hand. It did so in a second place, some 90 mm higher. How it holds elsewhere, or with a load, was not looked at.
14. **The stop of the workshop is a convenience and is said to be one.** It is one key and one place in the window, always there while the arm is armed. It sends `M410`, sends nothing after it, and disarms.
15. **It stops unasked** when any of these happens, and says which:
    - an answer is missing after a time that is stated, is `unknown command`, or cannot be read;
    - the arm says that it is out of the box, or not where it was sent by more than a distance that is stated;
    - the port gives an error or disappears;
    - while images guide it: no new image came within a time that is stated, the image is too old, or the target is not found in it;
    - the window is closed, the session is paused, ends or fails.
16. **While images guide it (P6), a person holds a control down.** Released, the arm stops. A run lasts one minute at most at first. *(added on 2027-01-02)* How, and what stops it besides, is in [ADR-028](ADR-028-a-camera-guides-a-real-arm.md): released at rest, it is sent nothing more and stays armed.
17. **After a stop nothing starts again by itself.** Where the arm says it is may be wrong after `M410`: it is armed again only by the person, who looked at it, and it goes to the origin before anything else.
18. **A real arm never goes on without seeing.** `--go-on-unseen` (ADR-007) is refused with it.

*(added on 2026-12-27)* **The moves the arm would be given are shown in every build, as words for a person**, within points 8 to 10. They are no part of the list of point 6: the way to the arm takes a question
of the list and no text, so that nothing can take them there.

### What is said
19. **A real arm is never drawn or named as the simulated one.** Its panel says that it is real and whether it is armed, and what is only shown and not sent is said to be so. *(added on 2026-12-27)* It is armed and moved from a screen that shows nothing else. The author found the first interface, whose controls were among those of the session, too confused to move an arm with. The arm drawn whole on that screen is a sketch, and says so: the arm gives the place of its tip, not its shape, and it does not know how high its table is.
20. **Everything that is sent and received is kept for the run**, with its time: what was refused and why, and what stopped it.

## Hazards
To be entered in the risk management file with the code (P4 for those that reading brings, P5 for the others).

| Hazardous situation | Cause | Control proposed | What remains |
|---|---|---|---|
| A hand or a finger is caught, or struck | The person is near, by decision 1 | Short, slow moves in a small box; one at a time; power switch in reach | The force of the arm is not known. Going to the origin is held by no limit |
| The arm goes on when the workshop, the machine or the cable fails | It is not known to stop when it hears nothing | No move waits behind another | The end of one move of 5 mm; or whatever the arm does of itself |
| The arm goes faster than asked | The unit of `F` is in doubt | A value that is slow enough in both readings, then a measure | A third reading |
| The arm goes where it was not sent | Its position is wrong: before the origin, after a stop, after it was pushed | Origin first; the position is read after each move; the camera is compared with it (P5) | A position that is wrong and agrees with itself |
| The arm falls on something | Power cut, or motors released | Motors are never released by the workshop; what power does is looked at first | Not known until it is seen |
| A stop is trusted that does not stop | `M410` is late, is not read, or the port is lost | The switch is the emergency stop, and the window says so | A person who reaches for the key first |
| The arm forces against its own stop, or strikes, on a command that was taken for a setting | The maker's words do not say that it moves: `M888 P0` did | No command that sets anything is in the list; what a command does is looked at with the arm unfolded, the hand on the switch, before it enters the list | It was heard to force at its stop, once; joints that feel right by hand do not show that nothing in it was worn |
| A laser or a heater is turned on | A module is mounted, and the arm says another | No such command is in the list; not armed with such a module, nor when the person and the arm do not say the same | A module that turns on by itself; a person who does not look |
| Another device is commanded | The port is of a general kind | The device is named; its answers are compared with those of the arm expected before anything else; otherwise it is closed | What a stranger does with the question that is asked to know it |
| The arm moves with no one there | A script, a scenario, a file, a program that drives the workshop | Decisions 2, 3 and 6 | Someone who arms it and leaves |
| Another program sends to the port at the same time | A serial port is not reserved by itself | It is asked for alone, and refused if it cannot be | A program that ignores this, or has more rights |
| The real arm is taken for the simulated one, or its results for those of a medical robot | They do the same task | Decision 19; ADR-009 | A picture quoted without its words |

## Alternatives Considered
- **Trust the arm to hold its limits.** None was found in its documents.
- **Send a path and let the arm follow it.** Smoother and faster; what was accepted goes on when nothing speaks to it any more.
- **`M112` as the stop.** It leaves the arm deaf until it is started again, which is safer, but what the motors do then is not said. To be looked at in P5; this record changes if it is better.
- **A relay that cuts power, held by the workshop or by the person.** Better than a key on a keyboard. It is hardware to choose and to test: wanted before the arm is ever larger or faster.
- **The maker's Python client.** It waits for `ok` without end, rounds positions to whole millimetres, and adds Python and a library to what has to be analysed.
- **Refusing commands on a list rather than allowing those on one.** A command that nobody thought of would pass.
- **Stay in simulation.** Nothing is risked, and nothing says what the simulation is worth.

## Consequences
### Positive
- What can go wrong is written before anything can.
- P4 can be built and verified with nothing that moves in the program.

### Negative
- Small, slow moves one at a time, each one waited for: a loop that follows a target will be late. P6 will measure how much, and it may be too much for a target that moves fast.
- No scenario can show that the arm stops: a scenario shows what is sent. The rest is looked at on the bench, by a person.

### Risks
- The table of the maker's words is from its manual and not from the arm: any line of it may be wrong for this firmware.
- One person is at once the author, the operator and the reviewer of these limits.

## Verification
*(added on 2026-12-27)* `arm_spec`, on an arm imitated at the other end of a pseudo-terminal: the bytes that reach it are the questions of the reading list (ARM-READ-001), four then and five since `M895` (ADR-026), and nothing after an answer amiss
(ARM-STOP-001). The first question is where the arm is (`M114`), because the only name the maker's client is known to look for is in its answer; the module is asked with `M888`, without a letter after it, since one would set it.

*(added on 2026-12-27)* **One arm was read**, by `--read-arm`, three times, on the bench, the author beside it. It is a DexArm: firmware V2.4.4, hardware V3.2, position X35.09 Y291.83 Z-19.24 the first two times, which is out of the box of point 8, as it may be
before it went to its origin. Each answer came within about a millisecond. What this says of the table above:
- its answers have the form the maker's client expects, and `wait` comes unasked when it has nothing to do;
- opening its port did not start it again: nothing was said of a start, and the machine did not see it leave;
- `M880`, which the manual gives to ask what is mounted, is an unknown command to it. The first reading stopped there; the second asked `M888`;
- **what it says is mounted is what it was set to, and not what is there**: it said `The current module is LASER`, with a pen holder on it. So its answer cannot show that no laser is mounted, nor that one is. By point 7
  an arm that is set so is not armed. The workshop does not set it, by the same point: that is done with the maker's own means, and read again;
- **setting the module moves the arm.** The author, beside it, sent `M888 P0` by hand, by no program of the workshop, to set it to a pen holder. The maker describes a setting and names no move. The arm folded at once, though it was folded
  already, and was heard to force against its stop; the author then cut its power, and later moved each joint by hand: nothing out of the ordinary was felt. So a command that sets something is a command that moves until it was seen not to, and it is sent only with the arm unfolded and its space clear;
- read a third time after it was started again, it said `The current module is PEN`: the setting is kept, and what it says is right once it is set. The same pen holder was there when it said a laser. It was at X-8.11 Y311.01 Z12.05;
- on images taken before and after each reading, the arm is at the same place, to what a camera shows.

*(added on 2026-12-27)* **In the window** (point 19): the view of a real arm says that it is real, not moved and not armed, and is not that of the simulated one (APP-WINDOW-025). Its place is that of the last
reading, whose age is said. It was looked at on an imitated arm, then on the real one, by the author beside it: it showed a place and the module `PEN`, and the arm did not move.

*(added on 2026-12-27)* **The source of the firmware was read**, and says otherwise than the maker's manual on several lines of the table above: the origin, the unit of `F`, what `ok` and `M114` are worth. What was found, and what it changes
in points 6, 12 and 17, are in [ADR-026](ADR-026-the-part-that-moves-an-arm.md).

No option of the build adds a command that moves to `worldbolt`. The program that has them is that of ADR-026, built only when it is asked for. With P5, before the first move: every line of
decisions 8 to 10 and 15 has a scenario on the imitated arm, and what is looked at by hand on the bench is written with its day and the version of the firmware.
