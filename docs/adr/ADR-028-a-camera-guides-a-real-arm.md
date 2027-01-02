# ADR-028: A camera guides a real arm only while a person holds a control down, and no image means no move

## Status
Accepted (2027-01-02), as it was proposed the same day. Its first stage is built, and was tried on imitated devices only: no real arm was guided yet. Its acceptance lets it be built and tried on imitated devices; it is no agreement to move the arm, which the author gives beside it. It adds to points 15 and 16 of
[ADR-025](ADR-025-a-real-arm.md) and to what `worldbolt-arm` takes ([ADR-026](ADR-026-the-part-that-moves-an-arm.md)). It raises no limit of either.

## Context
P6 of the roadmap has the camera guide the arm to a printed target that moves, by the frame just acquired, then by a predicted one. Until now each move was asked by a person, who pressed a button
and waited. In a loop **the program chooses each move**, and what it chooses rests on an image.

What the bench gave so far, and what it means for a loop:

| Measured or decided | What follows |
|---|---|
| A move is of 2 to 5 mm, at 5 mm/s, one at a time (ADR-026) | **What is left under 2 mm cannot be corrected.** A target further than 5 mm takes several moves |
| A move of 4 mm is said to be over after 0.66 to 0.89 s, in the last run | The loop follows slowly: some 4 to 5 mm a second at best, less with the time to look |
| The sensors and the place the arm plans from were up to 0.92 mm apart at the arming (ADR-026) | The arm cannot be sent to a place that the camera gives: only by a way, from where it is |
| The card sits 2.5 to 5 degrees aslant on the arm, from one run to another, and the directions of the arm in the image were never told to the program (ADR-026) *(corrected on 2027-01-02: this was written of the camera)* | They have to be learned before the first guided move, and again when the card or the camera was touched |
| Everything in the image drifts together, by 0.3 mm in some minutes (ADR-027) | What guides is where one card is **from the other, in the same image**, and not where either is in it |
| A missing image stops nothing today | It has to, before anything is guided |

## Medical Device Considerations
- **Scope.** As in ADR-025: a desktop arm on a bench and a printed target. No person, animal, tissue or ultrasound probe. It is no step towards guiding anything on a patient.
- **IEC 62304.** What holds the limits stays in `worldbolt-arm`, in Class B. What looks at images and chooses a move is in the window, in Class A: **it can be wrong**, and what it asks is held by the same gate as before.
- **ISO 14971.** The hazards below enter the risk management file with the code.
- **IEC 62366-1.** A control that is held has to be let go without thinking. Whether it is, is looked at with the author beside the arm.

## Decision

### The bench
1. **Two cards, in one plane that faces the camera.** The arm carries the card with a disc. The target is the card with a ring, which is then no longer a witness that stands still.
2. **The arm never goes to the target but to a place 50 mm above it**: the cards are 32 mm high, which leaves 18 mm between them, less what holds them. The target is under the arm, and goes to the side only.
3. **First stage: the target moves while the arm does not.** It stands on a rack with a tooth every 4 mm, and is put by hand from one tooth to another, **the control released and no move under way**. The person takes their hand away, then holds the
   control down, and the arm goes to the target. Nobody has a hand near an arm that is guided.
4. **Second stage: the target moves while the arm follows it**, by a crank or a small motor, for the predicted guide. **This record does not allow it.** It asks for an addition here, on what the first stage measured: who turns the crank, when
   one hand holds the control and the other has to reach the switch, is not solved.

### Learning the directions
5. **Two moves asked by a person, as today, one up and one to the side**, give the directions of the arm in the image. They are made in each run, after it was armed, and kept for that run only. *(added on 2027-01-02)* The control of point 7 makes them too: until both are known, holding it asks for the one that is missing, and letting it go on the way stops the arm. That is the stop by release on a move that a person asked, tried before any guided move. `worldbolt-arm` takes such a move, `go X Y Z by hand`, only while the control is held, and holds it as a guided one but for the age of an image, since no image chose it. It believes the window that a person asked it, as for every move before this record.
6. **They are refused** when the way seen is more than 15 % off in length, when the two directions are more than 10 degrees from a right angle, or when the camera is turned by more than 20 degrees: nothing is then guided, and the window says which. *(made clear on 2027-01-02, when it was written as code)* What turns is counted from the card the arm carries, since ways are: it is the card that may sit 20 degrees aslant, from upright or **from upside down**, since the camera of the bench sees the arm so. A camera that is turned changes nothing, as long as it finds the cards, which it does within some 30 degrees. The length is compared with the one that was asked.

### Holding
7. **The arm is guided only while a person holds one control down**, a key or the button of the window. Released while it moves, it is stopped with `M410` and disarmed. Released while it is at rest, nothing more is sent and it stays armed: the target can then be moved.
   A window that loses the keyboard or the pointer counts as a release.
8. **`worldbolt-arm` holds this too.** While it is guided it has to be told that the control is held, and stops the arm when it was not told for 300 ms, in place of 1 s: some 1.5 mm at 5 mm/s. Only the page that has the control says so; no timer and no thread does.
9. **One minute of guiding at most in a run**, counted by `worldbolt-arm`.

### Choosing a move
10. **One move at a time, from a new image.** It is taken after the last move is over and both cards are at rest. The way is that from the carried card to its place above the target, turned into the directions of the arm, cut to 5 mm. Under 2 mm nothing is asked, and the window says that it is there. *(made clear on 2027-01-02)* It is cut to 4 mm, as the moves of today: `worldbolt-arm` counts the 5 mm from the sensors too, which may be 1 mm from the place the arm plans from. Between 4 and 6 mm it is made in two halves, since what one move would leave could not be corrected. When the sensors are such that the program would refuse a move as too short, nothing is asked either: a little more than 2 mm can then be left.
11. **The arm goes up, down and to the sides only.** How near to the camera it is does not change, and the camera is not asked about it.
12. **Each guided move says when its image was taken, and `worldbolt-arm` refuses one older than 250 ms**, by its own clock. Everything else it refuses today it still refuses: out of the box, too long, a move under way.

### What stops it
13. Besides what stops it today, **the arm is stopped and disarmed, moving or not, while the control is held**, when:
    - no new image came for 250 ms, or the images that come are the same one;
    - either card was not found for 250 ms, or two of one kind are seen;
    - the two cards come nearer than 42 mm from middle to middle;
    - one card looks more than 2 % larger than the other for its measured side: they are no longer in one plane;
    - a move ended more than 1.5 mm from where the image said that it would, or what is left grew twice in a row with the target still.
14. **Nothing starts again by itself**, as in point 17 of ADR-025.

### What is measured
15. **How far the arm is left from its place above the target**, in millimetres, at the end of each approach; how many moves and how long it took; how old each image was when its move was asked. On the same teeth, in the same order, three times over. All are kept, those that were stopped too.
16. **The places are recorded, never the images.** The figures that guide and those that judge come from the same camera: the sensors of the arm are printed beside them, as they do not depend on it.
17. **The predicted guide will be compared on the same moves of the target.** By hand no two are the same. The places recorded in one trial can be played again to both guides in a computation, with an arm that is imitated: it would say which choice each makes, **and not what the real arm would have done**.

The figures of points 2, 6, 8, 12 and 13 are choices made before any trial, and not measures. They are looked at again on what the first stage gives.

## Hazards
| Hazardous situation | Cause | Control proposed | What remains |
|---|---|---|---|
| The arm goes where nobody meant it to | The wrong thing is taken for a card; the directions were learned badly; the camera was pushed | Cards told apart by their mark; points 6 and 13; the box and the 5 mm of ADR-025 | One wrong move of 5 mm, in the box |
| The arm goes on from an image that is old | The camera or the window hangs, and the last image stays | The age is checked by the program that moves the arm; the same image again is no new one | A camera that gives old images with new times |
| A hand is at the target when the arm starts | The target is moved by hand, near the arm | The target moves only with the control released; a handle keeps the hand away; the hand that moves the target cannot be at the control by habit, which the steps on the screen say | A second person, or somebody in a hurry |
| The control stays down with nobody at it | A key that sticks, something put on it, a release that the window did not see | 300 ms without being told; loss of the keyboard counts as a release; one minute at most | A weight on a key, for a minute, in the box |
| The arm strikes the target or what holds it | The two come near in the plane, or one is in front of the other | 50 mm between their middles, a stop at 42; the same size asked of both | What is not on a card is not seen: a handle, a cable, the stand |

## Alternatives Considered
- **Sending the arm to the place that the camera gives.** One move in place of several. It needs a camera calibrated against the arm, and the two places the arm gives of itself already differ by up to 0.92 mm.
- **Arming once and letting the loop run.** Easier for the author, who found other rules of the arm too careful. Here a program chooses the moves: letting go is the one stop that needs no decision. What is asked of the person is one key.
- **Guiding with the witness card still there**, as a third card. It would show that the camera moved. What guides is the way between two cards of one image, which a camera that drifts hardly changes.
- **A target carried by a machine at once.** Its moves could be made again, which the comparison wants. It puts a second machine that moves beside the arm, before the loop has made one approach.
- **Following without waiting for rest.** Faster, and needed one day for a target that moves. An image taken while the arm moves is late by what is not measured yet: point 15 measures it.

## Consequences
### Positive
- A missing image stops the arm, which P5 left open.
- The first stage needs paper, two printed parts and no motor.

### Negative
- Small teeth and slow moves: the first stage shows that a loop closes, and **little of what time costs**, which is what P6 is for. That is the second stage.
- `worldbolt-arm`, the part in Class B, grows: a control that is held, an age, a minute.
- The pen holder is needed to carry the card; a card on it was never measured with the distance that is supposed for it (ADR-027, point 10). The directions learned in point 5 count it, whatever it is.

### Risks
- Up to 2 mm may be left by construction, and the arm may be 1 mm from where it was sent: a small figure would be luck.
- One person is the author, the operator and the reviewer.

## Verification
`worldbolt-arm`: ARM-MOVE-005, on an imitated arm with its time, and ARM-MOVE-004 through a port. What chooses a move, and what it refuses to see (points 2, 5, 6, 10, 11 and the cards of point 13), is `worldbolt.app.cardguide`: APP-GUIDE-001 to 003, on computed images and an arm that is a few numbers, which misses its ends by up to 0.4 mm. It went from each tooth to another and ended less than 2.9 mm from its place above the target. **That is no measure of a real arm.** The lines of `worldbolt-arm` are `held`, said again and again, `released`, `go X Y Z seen T` and `go X Y Z by hand`. Seven faults were put in it on purpose. One was not seen at first, a control said to be held counted from when that was read and not from when it came; the first scenario added for it did not see it either, the second does, and each is now seen.

What joins them is `worldbolt.app.armguide`: APP-GUIDE-004 to 006, with the real `worldbolt-arm` program on an imitated arm, and in the last a painted camera, from the control of the screen to the place above the target. The screen was looked at by hand on the same imitated devices. In a scenario the window waits 1 s and not 250 ms for an image where it is not the wait that is looked at, since a machine that runs the whole suite paints them late. Eight faults were put in the loop on purpose: five were seen at once or as soon as they compiled, and three, a late word of a control that was let go, a card that trembles and a guide that goes on while a person teaches it, only once the scenarios were made stricter. No scenario shows that a real arm stops; the
first guided move is made by the author beside it, after a stop by release was tried on a move that a person asked.
