# Software detailed design

> IEC 62304 §5.4. Scope: see [`../../README.md`](../../README.md). Version described: 0.1.0.
>
> The detailed design of a unit is its module interface file: each `.cppm` states the role of the
> unit at its top and documents every exported declaration. This document gives what a reader
> needs before opening those files, and the design choices that are not visible in one file.

## 1. Units

| Unit | File | Verified by |
|---|---|---|
| `worldbolt.core` | `src/core/Core.cppm` | `core_spec` |
| `worldbolt.recording` | `src/recording/Recording.cppm` | `recording_spec` |
| `worldbolt.sources` | `src/sources/Sources.cppm` | `sources_spec` |
| `worldbolt.models` | `src/models/Models.cppm` | `models_spec` |
| `worldbolt.sinks` | `src/sinks/Sinks.cppm` | `session_spec` |
| `worldbolt.session` | `src/session/Session.cppm` | `session_spec` |
| `worldbolt.app.options` | `app/Options.cppm` | `app_spec` |
| `worldbolt.app.workbench` | `app/Workbench.cppm` | `app_spec` |
| Interface adapter and server | `app/Interface.cpp`, `app/InterfaceServer.cpp`, `app/InterfaceBridge.hpp` | by hand |
| Page | `app/ui/workshop.js` | by hand |

## 2. Design notes

**Frames.** A `Frame` owns `width * height` 32-bit floats in [0, 1]. It can only be created through
`Frame::create`, which refuses a side outside 1 to 8192: that bound is what keeps a hostile
recording header from asking for an arbitrary allocation. `at(x, y)` is unchecked by design and
says so.

**Synthetic phantom.** `SyntheticUltrasoundSource::render(config, index)` computes frame `index`
from the configuration alone. Echogenicity is a function of the normalised distance to an ellipse
whose radii follow a sine; it is multiplied by a Rayleigh-distributed speckle that is fixed in the
image for a seed, and by an attenuation with depth; Gaussian noise that changes at every frame is
added. Randomness comes from an integer mixing function (the SplitMix64 finaliser) of the seed,
the pixel and the frame, not from the standard library's distributions, whose sequences are
implementation-defined. The values are reproducible on one build; they go through `std::log`,
`std::sin` and `std::exp`, so identity across standard libraries is not claimed.

**Reference predictors.** Persistence keeps the last frame. Linear extrapolation keeps the last
two and predicts `last + (last - previous) * horizon`, clamped to [0, 1]. Both give the predicted
frame the sequence number `last + horizon` and a time extrapolated from the last period.

**Session.** `Session` holds non-owning pointers to its source, model and sinks, which must
outlive it. `step` returns `false` at the end of the stream after finishing the sinks; an error of
the source other than `EndOfStream` is returned as it is and leaves the session unfinished.

**Metrics.** `MetricsSink` keeps a running sum of the per-step mean squared errors in a `double`.
The mean is over scored steps, so the first frames (before the model is ready) do not count.

**Workbench.** `Workbench` owns a source, a model, a metrics sink, a capture sink and their
session; `restart` rebuilds all of them, which for a replay reopens the file. Members are declared
so that the session is destroyed before what it points to. The capture sink converts each frame to
bytes by rounding `intensity * 255`, and the error image by multiplying the absolute difference by
4 first (`errorDisplayGain`).

**Interface.** Calls from the page arrive on the server's thread. `InterfaceServer.cpp` takes one
mutex around every call to the backend, so pages opened in several tabs share one session and
cannot interleave inside a step. The page asks for the next step only after it has drawn the
previous one, and paces itself on the frame rate of the stream.

## 3. Memory, concurrency, errors

- Allocation is unrestricted. A frame is copied when a model stores it and when a prediction is
  made. No performance requirement is set yet.
- The library is single-threaded and not thread-safe; the only concurrency is in the interface
  server, behind its mutex.
- Fallible functions return `Result<T>`. Standard exceptions such as `std::bad_alloc` are not
  caught.
