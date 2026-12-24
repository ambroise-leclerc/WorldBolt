# ADR-004: WebFront for the interface, behind a plain-header boundary

## Status
Accepted (2026-12-23)

## Context
The workshop needs an interface that shows images at the rate of the source, with controls, and
that can later sit beside or over a native rendering. [WebFront](https://github.com/BareNative/WebFront)
is a header-only C++23 library that serves a page and connects it to C++ functions over a typed
binary bridge. Its documentation measures sending images over that bridge
(`docs/IMAGE_STREAMS.md`).

Two facts found while integrating version 1.6.0 shaped the decision:
- **GCC 16.1 fails with an internal compiler error** in stdexec, a dependency of WebFront, when
  the translation unit that includes it is compiled with module support. WebFront's own build
  warns about it and tells consumers to disable module scanning for such targets.
- **WebFront accepts the bridge only from the origin it listens on** (`http://127.0.0.1:<port>`).
  A page opened as `http://localhost:<port>` or embedded in a frame of another origin loads and
  then fails to connect.

What was verified: the page of the workshop was loaded in a headless Firefox, ran at the 30 frames
per second of the synthetic source over six seconds, and showed the same error figures as the
command line for both reference predictors.

## Medical Device Considerations
- **IEC 62304 §5.3.5 (segregation).** The interface is the largest SOUP of the workshop. It is
  confined to one translation unit and reached through an interface made of standard types, so
  that nothing of the experiment (frames, models, measures) depends on it.
- **IEC 62366-1.** The page is the user interface. What it must always show (the origin of the
  data, that the workshop is not a medical device) is recorded in the usability file.
- **IEC 81001-5-1.** The interface opens a network port. It listens on the loopback address only,
  and WebFront refuses a bridge from another origin. Recorded in the security file.
- **ISO 14971.** A page that showed figures it computed itself could disagree with the experiment.
  The page computes nothing about the experiment (hazard H-04).

## Decision
1. The interface is a WebFront application, pinned to the commit of a release and fetched with
   CPM: **v1.6.0** when this was decided, **v1.7.0** since 2026-12-24. The pin in force is the one
   in `app/CMakeLists.txt` and in the SOUP list.
2. **Only `app/InterfaceServer.cpp` includes WebFront.** It is a target of its own, compiled
   without C++ modules (`CXX_SCAN_FOR_MODULES OFF`), and it imports nothing. Since 2026-12-24 a
   second file does, under the same rule and for the same reason: `app/NativeTrialWindow.cpp`, the
   window of the trial of ADR-017, which reaches the engine through `app/NativeTrial.hpp`.
3. The rest of the application reaches it through **`app/InterfaceBridge.hpp`**, a plain header
   whose types are standard library types: an abstract `Backend` and the three replies it gives.
4. The page (`app/ui/workshop.js`) is embedded in the executable at build time. It **displays what
   the workbench gives it and computes no figure of the experiment**, except the conversion of the
   mean error to decibels for display.
5. The workshop builds and runs without the interface (`WORLDBOLT_BUILD_UI=OFF`): the command line
   runs the same sessions.
6. The server listens on the loopback address. Listening on another address needs a new ADR.

## Alternatives Considered
- **Importing the workshop's modules in the file that includes WebFront.** The straightforward
  design, and the first one tried: it does not compile with GCC 16.1 (see Context).
- **Dear ImGui, Qt or a native toolkit.** A second rendering stack to maintain; WebFront is already
  planned to carry native rendering, and its page is easy to change.
- **A separate web server and a browser front end.** Two processes and a protocol to design, where
  WebFront gives a typed bridge.

## Consequences
### Positive
- The experiment does not depend on the interface, and is tested without it.
- A WebFront upgrade touches one file and one pin.

### Negative
- The boundary duplicates the shape of a step in three places (`StepView`, `bridge::StepReply`,
  the tuple on the wire) that must change together. The order of the tuple is the contract with
  the page and is written in both files.
- With the system browser, the page is opened in the user's browser; there is no native window
  yet.

### Risks
- The page is not covered by an automated test: it was verified by hand in a headless browser. A
  regression in `workshop.js` would not fail CI. Tracked as a gap in the usability file.

## Verification
`app_spec` drives the `Workbench` the way the page does. The build fails if `InterfaceServer.cpp`
is compiled with modules, because the compiler does. The page was checked as described in Context.
