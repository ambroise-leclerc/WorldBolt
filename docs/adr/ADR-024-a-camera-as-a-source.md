# ADR-024: A camera joined to the machine is a source, read through the interface of the kernel

## Status
Accepted (2026-12-26)

## Context
Every source of the workshop so far is computed or read from a file: each can wait, and gives the same
frames twice. The roadmap now goes towards devices that are really there (track P): a camera first,
because it moves nothing, then an arm. A world model of what a camera sees is also the shortest way
to a loop that is not simulated.

What was observed on one camera of the shelf, on the development machine, on 2026-12-26: it gives images of
640 x 480 that are not compressed, and larger ones as Motion-JPEG only. It states 30 images a second; in a
dark room its images came about 50 ms apart. Each reached the program about 30 ms after the time the
driver gives it. When the program stopped reading for 0.3 s, the driver's count went on, and what waited in its
buffers was old.

## Medical Device Considerations
- **Data protection.** A camera sees whoever is before it, who may not have been asked. Its images are real
  data, of people possibly.
- **ISO 14971.** A camera image shown under a predictor trained on ultrasound looks like a use of it. It is not one (H-81, H-82).
- **IEC 62304.** No library is added: the interface is that of the kernel, reached by its system calls.

## Decision
1. **`worldbolt.sources.camera` reads a camera through V4L2**, the video interface of the Linux kernel, with no
   library. `src/sources/CameraLinux.cpp` is the only file that includes its header. On another system the
   same function says that the build cannot read a camera.
2. **Only images that are not compressed are asked for** (YUYV, 640 x 480), and only their greys are read. No decoder of JPEG
   enters the workshop for this.
3. **A frame is made of the middle of the image**: the largest part with the proportions asked, each pixel the mean of what
   it covers. A frame larger than what the camera sees is refused.
4. **The newest image is given, never one that waited.** The camera goes on whether it is read or not. A frame bears the number and
   the time the driver gave its image, from the first one taken, or the time it came when the driver does not say on what clock its times are; an image nobody took is a gap in the numbers, and a run says how many.
5. **Its data is `Real`, of the new modality `Camera`** (5 in a recording; a workshop older than this record refuses such a file, as
   it does any modality it does not know).
6. **A camera is opened only when its device is named** (`--source camera --input /dev/video0`), or chosen in the window beside a real arm (`--choose-arm`, 2026-12-28), which lists the names of the cameras without opening one. Nothing looks for one, and nothing is kept
   unless a recording is asked for.
7. **An experiment is not saved from a camera**: the same frames never come twice. They are recorded, and the experiment is that of the recording.
8. **No image of a camera is committed**, nor put in a document or a pull request.
9. *(added on 2026-12-26)* **A source of what goes on by itself says when its last frame was taken and what it missed** (`Source::taken`), and a session says how old each
   frame was when it reached it and when the prediction of it was ready. This adds to the interfaces of ADR-005; no source that existed had to change.

## Alternatives Considered
- **OpenCV or FFmpeg.** Either reads any camera, and either is a large item to analyse for one format.
- **Every image, in order.** A session slower than the camera would fall ever further behind what is there: of no use to guide anything.
- **Motion-JPEG**, for larger images. The models are given 128 x 128: 640 x 480 is enough, until something needs more.
- **Colour.** A frame of the workshop is one grey a pixel; colour is a change of every model.

## Consequences
### Positive
- Every predictor, view and recording of the workshop works on what a camera sees, with no change to them.
- The numbers and times of the frames are those a delay can be measured with.

### Negative
- A session is not reproducible, unless it is recorded.
- The learned predictors were trained on ultrasound: nothing says they are of any use here.
- The predictors take one frame as one step of time. The images of a camera are not evenly spaced, and no model is told so.

- *(added on 2026-12-26)* **A prediction comes after what it predicts.** It is made without having seen the image it is of, but the session asks for it once that image is there. Measured
  on the development machine, 128 x 128, 200 images each, while other programs used it: an image reached the session 31 to 32 ms after the time the driver gives it,
  33 ms at worst; the prediction of it was ready at 31 ms with persistence, and at 39 ms with version 7 on the AVX2 backend, 42 ms at worst. In the window, drawn by the card, an image was first given to it at 49 ms on average, 91 ms at worst, over 290 images. No image was missed. To guide
  something by what will be there, a prediction has to look further than that.

### Risks
- *(added on 2026-12-27)* **The time the driver gives is that of the end of what the image holds, within 10 ms, on this camera.** It was compared with a clock in the image: a window on a screen
  that the camera sees turned white and black 46 times each, at irregular times, each turn dated by the desktop on the same clock as the images, by when it was presented. The white is
  in no image whose time is less than 2.1 ms after the turn, and in every one from 9.4 ms on. The black starts to show from 35 to 37 ms after it: until then an image still holds light of
  before. So the ages of the workshop are short by 2 to 10 ms for the newest light in an image, and by some 35 ms for the oldest. The delay of the screen is in these figures and was not told
  apart from that of the camera. One run of 50 s, in the light of that day, which the exposure depends on; another camera, or another light, has to be looked at again.
- **The images of that comparison were not read by the workshop**, but by `ffmpeg`, which gives the times of the same driver.
- Greys are taken as going from 0 to 255. A camera whose blacks are at 16 gives frames a little pale.
- A camera whose driver gives no uncompressed image is refused.

## Verification
`sources_spec` checks the frames and their numbers on images given as numbers, and that what is no camera is refused (SRC-CAM-001 to SRC-CAM-004), and SES-LATE-001 the ages. **The reader
of the kernel's interface is verified by no scenario**: it was tried by hand, on one camera, on the development machine, on 2026-12-26: sessions of
90 and 60 frames in text (and, for the ages, of 200 frames in text and 290 in a window of a desktop without a screen), a session in the window started again from its panel, and its second device path refused with the reason.
