# ADR-016: A first physical model of ultrasound: point scatterers and a linear pulse-echo model

## Status
Accepted (2026-12-25) by the author of the workshop, as its first physical model. It was proposed
on 2026-12-24 with the model implemented, so that it could be judged on what it gives. Accepting
it does not close what it says it lacks: it was never compared with a measurement (roadmap, D5;
hazard H-31).

## Context
The workshop was to have simulated sources beside synthetic, real and replayed ones (REQ-SRC-09):
frames that come from a physical simulation of the imaging chain. Its synthetic source is a test
pattern and says so: a texture multiplied by a shape, with a speckle that is a random pattern
fixed in the image. It teaches a model nothing about how an ultrasound image forms, and it cannot
answer the question the robotic output asks (ADR-007): what does the probe see when it is moved?

The usual physical models of B-mode imaging, from the lightest to the heaviest: the *linear
pulse-echo model*, where the tissue is a field of point scatterers and the echo is that field
filtered by the pulse of the probe (Bamber and Dickinson, *Phys Med Biol* 25:463, 1980; Meunier
and Bertrand, *IEEE Trans Med Imaging* 14:293, 1995; both found in PubMed on 2026-12-24, neither
is in the project's bibliography folder); the
*spatial impulse response* of each element of the array (Field II and its relatives), which gives
a beam that changes with depth and steering; and solvers of the wave equation (k-Wave and its
relatives), which give refraction, shadows and reverberation and take minutes to hours per frame.

What was found while writing it. The first version drew the scatterers as a field interpolated on
a grid and normalised to keep its variance. Its images looked right. Its scenarios said otherwise:
uniform tissue returned 1.85 times the echo the theory of speckle gives, and the cavity was 5 dB
darker against it than configured. The interpolation made the echo depend on how the tissue fell
on the grid, so a probe moved by half a pixel would have seen the tissue change brightness. The
scatterers are now points at places of their own, and the same scenarios give the theory's values.

## Medical Device Considerations
- **Scope.** A simulated image is not a clinical image, and a model that does well on it has shown
  nothing about a patient. The stream says that its data is simulated wherever it is described
  (ADR-010), and the limits of the model are written with it.
- **ISO 14971.** A physical model invites more trust than a test pattern, and deserves little more
  (hazard H-31). What it leaves out is what makes real images hard: shadows, reverberation,
  anatomy.
- **IEC 62304 (SOUP).** No library is added.

## Decision
1. **The first simulated source is the linear pulse-echo model in two dimensions.** Tissue is a
   set of point scatterers. The probe's pulse is separable: a Gaussian beam across, and in depth
   a carrier under a Gaussian envelope. The echo is the sum of what each scatterer returns.
2. **Scatterers are attached to the tissue.** At rest there is one per cell of a grid, at a place
   of its own inside the cell. When the tissue deforms they move with it, so speckle follows the
   tissue and changes as the tissue strains, which is what real speckle does.
3. **The scene is a pulsating cavity in tissue that keeps its area**: a point at a distance rho of
   the centre at rest is at the distance r with r^2 - radius^2 = rho^2 - rest^2. The cavity is
   filled with weak scatterers that change at every frame; a brighter wall surrounds it.
4. **The receiver is modelled**: loss with depth there and back, noise, a depth gain that gives
   the loss back and lifts the noise with it, the envelope of the echo from its two quadratures,
   and logarithmic compression over a dynamic range.
5. **The pose of the probe is an input of every frame.** The tissue has its own frame; the probe is
   somewhere along its surface. A script or a simulated robot says where (ADR-007).
6. **Parameters are physical quantities in SI units**: frequency, speed of sound, pulse length,
   beam width, attenuation in dB/cm/MHz.
7. **The model is tested against what physics predicts of it**, not against its own output: the
   mean and the contrast of fully developed speckle, the size of a speckle against the size of the
   pulse, the loss with depth, the echo of each part, the displacement of tissue.
8. Its data is `Simulated` (ADR-010), and the name of its stream names the model.

9. *(added on 2026-12-24)* **A scene is drawn from a number; a seed is the grain of the tissue.**
   The scene of points 3 to 6 is scene 0. Any other number draws another, the same for the same
   number: where the cavity is, across and in depth, its radius (5 to 9 mm), how much it pulsates
   (8 to 28 %), how fast (0.8 to 1.8 times a second) and where it is in its cycle at the first
   frame; the frequency of the probe (2 to 3.5 MHz) and the width of its beam (1 to 1.8 mm); what
   tissue takes from the wave (0.3 to 0.7 dB per cm and per MHz). Every scene keeps its cavity
   whole in the image. A stream says which scene it is, and a run prints its figures. The seed
   still chooses the scatterers and the noise: two seeds of one scene are the same thing looked
   at through another grain, and a model has to be judged on scenes it never saw, not on seeds
   (roadmap, T2). **Every scene is one cavity**, unless a second is asked for (point 10): more,
   or another kind of tissue, are not drawn.

10. *(added on 2026-12-25)* **A scene can have a second cavity, which does not pulsate.** It is a
    hole of the tissue at rest, with a wall, and the tissue carries it as the first cavity changes,
    by the same law that keeps the area of the tissue: it moves away from the first and back, and
    keeps its own area. The second is drawn from
    the number of the scene when it is asked for (`--second-cavity`), where the scene has room.

11. *(added on 2026-12-25)* **There can be up to four cavities, of which one pulsates**
    (`--cavities N`). The third and the fourth are what the second is, holes the tissue carries, each
    clear of the others at rest: tissue that keeps its area keeps apart what is apart. They change
    nothing of the second, whose frames are those of before. Of the scenes 1 to 200, 13 have room for
    one cavity only, 29 for two, 61 for three and 97 for four; a scene with less room than what is
    asked is refused, and says how much it has.

12. *(added on 2026-12-26)* **The second cavity can pulsate too** (`--second-pulsates`), by a cycle
    drawn from the number of the scene. The law of the first cavity is applied to the tissue, then
    that of the second around where the first carried it. Each law keeps every area, so the two one
    after the other do: point 10 said until this day that they do not, and that was wrong. Each hole
    has the area of its radius at every instant, and tissue comes back where it was. Which law comes
    first is a choice, and not physics: against the flow of two sources, integrated step by step,
    where neither comes first, a point of the tissue is 0.025 mm away at most in the case tested,
    where tissue moves by up to 1.5 mm. A hole that the other pushes is no longer quite round. Tissue
    here has no stiffness: two cavities push each other by the area they gain, and by nothing else.

13. *(added on 2026-12-26)* **The probe can be out of the plane of the cavity.** The cavity and its wall are then
    spheres, and the frame shows the discs its plane cuts, at rest and at each instant; tissue keeps its area in
    each plane, as in point 3, and not its volume: a sphere that swells would also push tissue across the plane, which
    is left out. Every slice of 3 mm has scatterers of its own, at the same places, and between two slices what a scatterer returns turns
    from the one to the other, so that tissue is as bright everywhere: half a slice away, 0.45 of the intensity is in common on the
    frame tested, where 0.5 is expected; a slice away, nothing. The 3 mm are a choice: the thickness of the beam of no probe was
    taken for it. The beam itself has no thickness: at the edge of the cavity the image does not mix what is
    on both sides, as a real one does. With several cavities the probe stays in their plane.

## Alternatives Considered
- **Making the synthetic source depend on a probe pose.** It would answer the robot's question
  with a pattern whose speckle obeys no law.
- **The spatial impulse response of an array.** The beam would widen away from its focus and the
  image would have the geometry of a real probe. Several orders of magnitude more computation, or
  a dependency; the right second model if this one proves too plain.
- **A wave solver.** Hours per frame: not a source for a workshop that runs models at frame rate.
- **Calling an existing simulator** (Field II is closed; k-Wave is MATLAB or a large C++ code).
  The frames would then come from outside what the build controls.
- **A real probe geometry (sector, convex).** A linear array gives a rectangular image, which is
  what a frame is; scan conversion would add an interpolation whose artefacts the model would
  learn.

## Consequences
### Positive
- Speckle with the statistics and the size that theory gives it, and that moves with the tissue, from a model small enough
  to be read and checked.
- The image follows the probe exactly, to any fraction of a pixel.
- Fast enough to be a live source at the default size: about 10 ms a frame at 128 x 128 on the
  development machine.

### Negative
- **Harder for every predictor of the workshop, and the learned one is the worst on it.** Over 200
  frames at 128 x 128, probe still: persistence 0.0040, linear extrapolation 0.0058, the patch
  predictor 0.0077 (mean squared error). With the probe sweeping 5 mm in 4 s: 0.0053, 0.0082,
  0.0090. The patch predictor was trained on the synthetic source only (ADR-013).
- No shadow, no reverberation, no refraction, no change of the beam with depth, no thickness of
  the image plane (point 13).
- 26 ms a frame at 256 x 256 and 72 ms at 512 x 512: below 30 frames a second there.
- One scene, a cavity: no anatomy.

- **The images have less contrast than fully developed speckle, the more so the smaller they are**
  *(measured on 2026-12-26)*. A pixel is the mean of the envelope over the height of its row, several
  samples of it at 2.5 MHz. The table is under Verification. A model trained at 64 x 64 learned from
  smoother speckle than one that sees 256 x 256.

### Risks
- Results on this source are quoted as results "on ultrasound". They are results on a first-order
  model of one cavity (hazard H-31).
- A parameter is set outside what the sampling can carry. A carrier too fast for the rows of the
  image is refused; a beam or a pulse narrower than a pixel is accepted and undersampled.

## Verification
`SRC-SIM-001` to `SRC-SIM-007`. On the development machine: the envelope of uniform tissue has a
mean of 1.258 for the 1.2533 of a Rayleigh law and a mean over deviation of 1.915 for 1.913; a
speckle is 0.60 mm across for half a beam of 0.60 mm and 0.66 mm in depth for half a pulse of
0.62 mm; the cavity returns 30.3 dB less than tissue for 30 configured; a probe moved by ten
columns sees the same image ten columns away to 2.4e-7.

`SRC-SIM-013`, the whole law and not its first moments only (2026-12-26). With one sample a pixel, the
distribution of the envelope is within 0.003 of that of Rayleigh, the second and the third moment of
the intensity are 1.99 and 5.90 for 2 and 6, and the deviation in decibels is 5.56 for 5.57. At the
2.5 MHz of the source a pixel averages its samples, and its contrast is compared with the one computed
from the correlation of the pulse for that average:

| Image | Samples a pixel | Mean over deviation | Computed | Deviation in decibels |
|---|---|---|---|---|
| 32 x 32 | 17 | 2.959 | 2.932 | 3.05 |
| 64 x 64 | 9 | 2.322 | 2.306 | 3.98 |
| 128 x 128 | 5 | 2.036 | 2.028 | 4.75 |
| 256 x 256 | 3 | 1.950 | 1.942 | 5.22 |
| No average | 1 | | 1.913 | 5.57 |

This is the source against theory. It was not compared with the signal of a real probe: that needs raw
channel data and a step that forms images from it (roadmap, D5). The acquired sequences that were read
(ADR-020) do not serve: their publisher says that a level of speckle reduction was applied, and the
curve that brought the echo to grey levels is not known.
