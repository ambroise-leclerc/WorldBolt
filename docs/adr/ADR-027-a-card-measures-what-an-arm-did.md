# ADR-027: Two printed cards and a camera measure what a real arm did

## Status
Accepted (2026-12-28), as it was proposed the same day. Its acceptance is no agreement to move the arm. The command is written and was tried on
computed images; two moves of the real arm were measured with it since, and twenty-nine by the window (ADR-026).

## Context
P5 of the roadmap ends when where the arm says it is agrees with what a camera sees, within a distance that is measured. So far every
figure of a move comes from the arm's own sensors ([ADR-026](ADR-026-the-part-that-moves-an-arm.md)), and the author, beside it, could
not see a move of 4 mm at 10 mm a minute, even with a ruler.

The camera of [ADR-024](ADR-024-a-camera-as-a-source.md) gives 640 x 480 pixels. When it sees 120 mm across, a pixel is 0.19 mm and a
move of 4 mm is some 21 pixels: the middle of a printed disc has to be placed to a part of a pixel.

## Medical Device Considerations
- **IEC 62304.** No library is added: discs are found and measured by `worldbolt.card`, in Class A. It commands nothing.
- **ISO 14971.** A figure in millimetres is believed. What makes it wrong without a sign is H-96.
- **Data protection.** The camera sees the bench and who is there. No image is written, and none is kept but the newest, which the window of the arm shows when it was given a camera (point 8).

## Decision
1. **Two printed cards** (`docs/bench/measuring-cards.svg`): four discs of 6 mm at the corners of a square of 20 mm, and a mark between them that
   says which card it is. The **carried** card, a disc, is on the pen holder; the **still** card, a ring, stands beside it on what does not move.
2. **The scale is that of the card itself.** A person measures its side on the paper and gives it; none is supposed. The camera is not calibrated, and
   nothing is asked of its lens.
3. **What is measured is a way between two moments of rest**, each the mean of some seconds of images, in the plane the carried card had at the first. How slow
   the arm goes changes nothing to it. A person says when.
4. **The still card is the witness.** When one of its marks seems to have moved by more than 0.2 mm since the first measure, the camera, its focus or the table changed, and
   no way is said. That figure is a choice, to be looked at again on what the bench gives.
5. **What the method is worth is measured first**, with everything at rest: how far an image is from the mean, and how far apart the means of one second are.
6. **The command says no figure of an arm and reaches none.** It prints the time of each measure, UTC, which the record of a run of the arm also has: the two are compared by a person.
7. **The still card stands at 60 mm at least from the carried one**, to the side, out of the box of the first moves, on a light support. It and the camera may then be
   within reach of the arm. The person beside it judges whether anything is in the way of its moves, which are of a few millimetres.

8. *(added on 2026-12-28)* **The window measures each move by itself** (`--arm-camera DEVICE`), and nobody has to say when. The author found a second terminal and a key to press
   before and after each move impractical. The camera looks all the time: the way of the card is that from the second before the move was asked to a second taken 0.2 s after its program
   said that it was over. The move waits for nothing; the next one is not taken before this one is measured, for 3 s at most. The window shows the newest image, with the marks it found.
   What was asked, what the sensors say and what the camera saw are side by side, and in the record of the run. **It commands nothing**: it reads what the arm did, and no move depends on what it sees.
9. Nothing is said of a way when the still card seems to have gone by more than 0.2 mm between the two seconds, when the card still moves in either (more than 0.05 mm of spread, where 0.014 mm was the most at rest), when either goes 0.25 s without an image, when either has fewer than five images or shows both cards in fewer than four of five, or when the carried card
   looks more than 0.5 % larger or smaller after the move: it then came nearer to the camera or went further, which this view does not measure. The 0.5 %, the 0.05 mm, the 0.25 s and the 0.2 s are choices. What is compared on the screen is the length of the way, and it says so: the camera is not told how the axes of the arm lie in its image, so an arm that went as far another way would show no difference. The record says which way the card went in the image. No run begins while a move is measured.

10. *(added on 2027-01-01)* **The window counts where the card is on the arm.** What a person chooses to be on the arm gives a distance from the axis of the base to the card, which they can change: with nothing mounted, 40 mm less than the place the arm says, since a card fixed there was measured at about 260 mm when the arm said 300 (ADR-026); with a pen holder, the place the arm says, **which was not measured**. Until a person types a distance, the screen and the record say that it is supposed. The distance is that of the place where the arm was last read, and follows the arm as it goes away or comes back.
   The card is taken to be on the line from the axis to the point the arm speaks of. The way the sensors give is then also given for the card, and that is what the camera is compared with; what the arm says of itself stays beside it, on the screen and in the record. A card beside that line, or that the arm tilts, is not counted.

## Alternatives Considered
- **A ruler, by eye.** Tried: the author could tell nothing.
- **A dial gauge.** Better than any camera for one axis, and nobody has one here. It would also touch the arm.
- **A library of markers (ArUco, AprilTag).** They bring a large item, or its code, to analyse; two cards that are told apart by one mark need none.
- **Calibrating the camera.** It would give the axis towards the camera too, with a lens to model. Moving the camera to the side does it for one axis at a time.
- **One card only.** A camera that is pushed would then look like an arm that moved.

## Consequences
### Positive
- The first figure of a move that does not come from the arm.
- The same cards are a printed target for P6.

### Negative
- One view measures two axes. The third asks for the camera to be moved.
- The author has to print, measure, cut and fix two cards, upright and facing the camera.
- The carried card is on the holder, and not at the tip of the pen: when the holder turns, the two do not go by the same way. How much the card turned in its plane is said. *(added on 2027-01-01)* It was met on the bench: a card 260 mm from the axis of the base goes 87 % of the way that the arm gives for its point at 300 mm, to one side or the other (ADR-026). The window counts it since (point 10).

### Risks
- A side that is measured wrong makes every way wrong in the same proportion: 0.2 mm on 20 is 1 %, 0.04 mm on 4.
- The lens bends straight lines, and by how much is not known. A way of 4 mm is measured near the card that gives its scale, which leaves little of it; that was reasoned, not measured.
- A card that comes nearer to the camera while it moves looks larger, and its way is then not in the plane it is told in. By how much it looks larger is said.
- A drift that the still card shows and that stays under 0.2 mm is in the figures. What the still card did is printed beside them.

## What it is worth, at rest
Measured on 2026-12-28, by the author, the power of the arm off, both cards at 3.1 pixels a millimetre, three measures of 60 s:

| | Spread of one image | Means of one second, apart at most | The still card, from the first measure | The carried card, from the first |
|---|---|---|---|---|
| First | 0.014 mm | 0.046 mm | | |
| 1.5 min later | 0.012 mm | 0.044 mm | 0.11 mm | 0.07 mm |
| 5.5 min later | 0.007 mm | 0.026 mm | 0.31 mm | not said: the still card seemed to move |

An image places a card to a hundredth of a millimetre, and **the whole drifts**: both cards seemed to go the same way, without a change of size. It is probably the camera or what holds it; that was not shown.
A way is therefore measured just before and just after it, and the first measure is made again when minutes have gone by.

## Verification
APP-CARD-002 has a move measured without being asked, and six ways of not measuring it, on an imitated camera and a program that moves nothing; APP-WINDOW-027 the image, where it is drawn, and the three figures. The window was looked at with both imitated (`tests/app/ImitatedBenchMain.cpp`). It has watched the real arm since, in thirty-three moves: it measured twenty-nine, along its three axes, and said for the four others why it did not (ADR-026).

CARD-WAY-001 compares the ways that are found with those of cards placed in space, seen by a computed camera of one point: within 0.01 mm for ways of 2.8 and 4 mm, in front, turned, 15 degrees aside, in noise
and in an uneven light. **That is not what a real camera and real paper give**: no blur, no bend of a lens and no compression by the camera is in these images. CARD-FIND-001 has what is no card refused,
CARD-SHEET-001 the sheet, and APP-CARD-001 the command. The command was run on the camera of ADR-024 on 2026-12-28, with no card before it: 151 images in 5 s, and no card seen in any.
