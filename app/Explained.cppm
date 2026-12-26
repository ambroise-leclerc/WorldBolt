// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the workshop application
// Role: the facts and the figures of a session as a window lists them, each with where it comes
//       from (ADR-017; roadmap, A9). A figure on a screen is believed more than it should be
//       when nothing says what measured it: here every line says what it is, what counted or
//       measured it, and when. The words are written here; a page only places them.
//
// What a line says of where it comes from is a statement about the code, not a measure: it is
// kept beside the line it explains so that changing one without the other is seen, and a
// scenario compares the figures themselves with a session run without a window.

export module worldbolt.app.explained;

import std;
import worldbolt.core;
import worldbolt.events;
import worldbolt.sinks;
import worldbolt.app.engine;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.compared;
import worldbolt.app.conductor;
import worldbolt.app.run;

export namespace worldbolt::app {

/// A line of a panel: what is told, its value, whether it explains rather than is watched, and
/// where it comes from.
struct Explained {
    std::string label;
    std::string value;
    bool detail{false};
    std::string from;
    /// What tells this line from every other of its list, when its label does not: the lines of
    /// two executors, or of two memories, bear the same labels. Empty: its label does.
    std::string id{};
};

/// Where the figures the engine published come from, for every line made of them.
constexpr std::string_view fromTheEvents =
    "counted from the events the engine published since the session was last started: each kernel, each batch and each byte moved is an "
    "event it wrote into a stream; this view reads that stream, and the engine never does (ADR-017, point 7)";

/// How old the images of a source that does not wait are, and how many were missed. No line for the other sources.
[[nodiscard]] std::vector<Explained> explainedLateness(const Conducted& state) {
    if (!state.late || state.late->session.received.count == 0) {
        return {};
    }
    const LatenessStatistics& late = state.late->session;
    const auto now = [](double seconds) { return std::format("{:.0f} ms", seconds * 1e3); };
    const std::string since = late.untimed == 0 ? "from the time the camera's driver gives the image, on the clock of the machine; what the camera did before that time is not in it"
                                                : "from when the image came to the workshop, since the camera's driver does not say when it was taken: the image is older than that, by what is not known";
    std::vector<Explained> rows{{"Image age", std::format("{} when it reached the session ({})", now(late.received.last), agesInWords(late.received)), false,
                                 "how old the last image was when the source gave it to the session, then the mean and the largest since it was last started; " + since}};
    if (late.predicted.count != 0) {
        rows.push_back({"Prediction ready", std::format("{} after the image it is of ({})", now(late.predicted.last), agesInWords(late.predicted)), false,
                        "how old the last image was when the prediction of it was ready: the model predicts it without having seen it, but only once it is there, so that this "
                        "prediction is never ahead of what it predicts; " + since});
    }
    if (state.late->standing) {
        rows.push_back({"Shown", std::format("an image of {:.1f} s ago, which stays", *state.late->standing), false,
                        "the session does not step: how long ago the image that stays shown was taken, when this line was read; " + since});
    } else if (state.late->given.count != 0) {
        rows.push_back({"Shown", std::format("{} after it was taken ({})", now(state.late->given.last), agesInWords(state.late->given)), false,
                        "how old the observed image was when it was given to the window, drawn, the first time it was: what the window and the screen take after that is not in it, "
                        "nor how long it stays there until the next; " + since});
    }
    rows.push_back({"Images missed", std::format("{} of the {} the camera took", late.missed, late.counted()), false,
                    "the images the camera counted between the first and the last given to the session, and that it did not take: the newest is always taken, and those that waited are left. "
                    "The camera goes on while the session is paused: what it takes then is missed too"});
    return rows;
}

/// What a session is, for a view of the window: the whole session, its source alone, or its arm.
[[nodiscard]] std::vector<Explained> explainedFacts(const Conducted& state, const ConductedWith& with, std::string_view view) {
    if (view == "arm") {
        const auto& arm = state.arm;
        return {{"Arm", arm ? std::format("{} (simulated: nothing real is moved)", arm->simulator) : std::string{"this session has none"}, false,
                 "the simulator that computes the arm, as it names itself: every figure of the arm is of that simulation, not of a robot (ADR-007)"}};
    }
    if (view == "recorder") {
        return {{"Recorder", !state.recorder                             ? std::string{"this session has none"}
                             : state.recorder->is == RecorderIs::Waiting ? std::format("writes nothing yet; to {} when it is asked", state.recorder->file.string())
                                                                         : state.recorder->file.string(),
                 false, "the file the session writes its frames to, or last wrote them to: the one the command line named, or the first of its numbered names that was free; a recording is never committed"}};
    }
    const StreamDescription& stream = with.stream;
    return {{"Source", std::format("{} ({}x{}, {})", stream.name, stream.geometry.width, stream.geometry.height, toString(stream.modality)), false,
             "what the source says of itself: its name, the columns and rows of its frames, and what kind of image they are; the origin of its data "
             "is stated above, and is the stream's own statement too (ADR-010)"}};
}

/// Where a session stands and what it measured, for a view of the window, each line with where it
/// comes from. `events` is the stream the engine published into, or nothing; `during` what it
/// published since the session was last started.
[[nodiscard]] std::vector<Explained> explainedFigures(const Conducted& state, const ConductedWith& with, const EventStream* events, const Totals& during,
                                                      std::string_view view) {
    const std::string running = !state.stopped.empty() ? "stopped: " + state.stopped
                                : state.over           ? std::string{"over: the last step stays shown"}
                                : state.paused         ? std::string{"paused"}
                                                       : std::string{"running"};
    const Explained session{"Session", running, false,
                            "where the session stands, as its conductor says: running at the rate of its source, paused, over when its frames are run or "
                            "its source ended, or stopped by a step that failed, with the reason"};
    if (view == "source") {
        // The window of the source: what it gave, and whether the session takes it.
        std::vector<Explained> rows{{"Frames", std::format("{} given to the session", state.statistics.frames), false,
                                     "counted by the session: one for each frame it took from the source since it was last started"}};
        rows.append_range(explainedLateness(state));
        rows.push_back(session);
        return rows;
    }
    if (view == "arm") {
        std::vector<Explained> rows{session};
        if (state.arm) {
            for (auto& [label, value] : drawArm({0.0F, 0.0F, 620.0F, 400.0F}, *state.arm).rows) {
                rows.push_back({std::move(label), std::move(value), false,
                                "from the simulated arm and from the guidance, as they were at the last step of the session: where the simulation puts the "
                                "tip and the cavity is its truth, where the guidance saw the cavity is its estimate from a frame; nothing real is moved"});
            }
        }
        return rows;
    }
    if (view == "recorder") {
        std::vector<Explained> rows{session};
        if (state.recorder) {
            for (auto& [label, value] : recorderRows(*state.recorder)) {
                rows.push_back({std::move(label), std::move(value), false,
                                "from the recorder of the session at its last step: it counts the frames it wrote and the bytes it gave to the file, and the storage "
                                "of the file says what is left when the view asks it"});
            }
        }
        return rows;
    }
    const PredictionStatistics& measured = state.statistics;
    std::vector<Explained> rows{
        {"Model", state.model, false, "the name the model gives itself; choosing another starts the session again from its first frame"},
        {"Frames",
         state.lastFrame ? std::format("{} observed, {} scored, at frame {}", measured.frames, measured.scoredFrames, *state.lastFrame)
                         : std::format("{} observed, {} scored", measured.frames, measured.scoredFrames),
         false,
         "counted by the session since it was last started: a frame is observed when the source gave it, and scored when the model had predicted it "
         "before; the first frames have no prediction to be compared with. The frame named here, by the number it carries, is the one the frames, "
         "the errors and the time to predict listed with it are of: they are read together. The images are drawn as their frames come, many times between two readings "
         "of these lines, so that an image can be of a later frame than these figures: while the session runs, the observed image names a frame it is not "
         "before, the oldest the window still held when its words were read. Paused or over, the session shows the frame named here, and "
         "the observed image then names it too"}};
    if (measured.scoredFrames > 0) {
        rows.push_back({"Error of the last step", std::format("{:.6f} (mean squared)", measured.lastSquaredError), false,
                        "the mean, over the pixels of the last frame, of the square of the difference between the frame the model had predicted and the frame "
                        "the source then gave, intensities between 0 and 1; computed by the session in host memory, before the model observes that "
                        "frame (ADR-005)"});
        rows.push_back({"Mean error", std::format("{:.6f} (mean squared)", measured.meanSquaredError), false,
                        "the mean of the error of a step over the frames scored since the session was last started: every model is compared on this, "
                        "next to a predictor that learns nothing"});
        if (state.compared) {
            const Compared& other = *state.compared;
            const auto under = other.under();
            rows.push_back({"Compared with", other.frames == 0 ? std::format("{}: no frame both had predicted yet", other.name)
                                             : !under ? std::format("{}: {:.6f}, no error to compare with", other.name, other.otherError)
                                                    : std::format("{}: {:.6f}, the model {:.1f} % {}", other.name, other.otherError, 100.0 * std::abs(*under), *under >= 0.0 ? "under" : "above"),
                            false,
                            std::format("a second predictor, which learns nothing, run on the same frames beside the model and scored as it is, before it sees them: the means are over "
                                        "the {} frames both had predicted, where the model has {:.6f} and is the closer of the two on {}. The session measures what it would "
                                        "have measured without it",
                                        other.frames, other.modelError, other.closer)});
        }
        rows.push_back({"To predict", std::format("{:.3f} ms a step (mean), {:.3f} ms at worst", measured.meanPredictionSeconds * 1e3,
                                                  measured.worstPredictionSeconds * 1e3),
                        false,
                        "the time the model took to give its prediction, read by the session on the clock of the machine around that call alone: the "
                        "mean and the largest over the frames scored. Drawing and the source are not in it"});
    }
    rows.append_range(explainedLateness(state));
    if (state.arm) {
        // Said here too: the view of the arm can be closed, and an arm that no longer sees what it follows is not to be missed.
        if (std::string found = whetherFound(*state.arm); !found.empty()) {
            rows.push_back({"Cavity", std::move(found), false,
                            "whether the guidance of the simulated arm found the cavity in the last frame it looked at, how far the simulation puts it out of the image when "
                            "the image cuts none of it, and what is asked of the arm meanwhile; the view of the arm says more. Nothing real is moved"});
        }
    }
    rows.push_back(session);
    if (state.starts > 1) {
        rows.push_back({"Started", std::format("{} times: the figures are of the last", state.starts), false,
                        "counted by the conductor: once when the window opened, and once more each time the session was started again or its model changed"});
    }

    // What explains: the engine of a learned model, then what the engine published since the
    // session was last started.
    std::size_t said = 0;
    for (const auto part : std::views::split(std::string_view{with.engine}, '\n')) {
        const std::string_view line{part};
        const std::size_t space = line.find(' ');
        if (line.empty() || line.starts_with(' ') || space == std::string_view::npos) {
            continue; // the lines of a whole plan are for the terminal
        }
        const std::size_t value = line.find_first_not_of(' ', space);
        const std::string_view label = line.substr(0, space);
        // Two lines of what the engine said may bear one label: each is told from the others by its place among them.
        rows.push_back({std::string{line.substr(0, space)}, value == std::string_view::npos ? std::string{} : std::string{line.substr(value)}, true,
                        label == "licence" || label == "limits"
                            ? "what the weights file states of its own use, in its metadata: quoted, not interpreted. The licence itself decides, and whoever uses the "
                              "weights answers for it (ADR-022)"
                            : "what the engine said when the model was assembled: the file of its weights, what computes it, and the plan it was given, "
                              "preferred on the measured time of a whole step (ADR-012)",
                        std::format("said {}: {}", said++, line.substr(0, space))});
    }
    if (!with.robot.empty()) {
        rows.push_back({"Robot", std::format("{} (simulated: nothing real is moved)", with.robot), true,
                        "the simulator that computes the arm, as it names itself (ADR-007)"});
    }
    rows.push_back({"Prediction drawn", state.predictionOnAdapter ? "from the card, where the model computed it" : "after being placed on the card", true,
                    "whether the frame drawn as the prediction was left on the card by the model that computed it there, or computed in host memory and "
                    "placed on the card to be drawn: told by what shows the session, at the last step"});
    if (events != nullptr) {
        for (const auto& [executor, did] : during.executors) {
            if (did.kernels == 0 && did.drawn == 0 && did.bytesPlaced == 0 && did.imagesHandedOver == 0) {
                continue;
            }
            const std::string who{events->nameOf(executor)};
            rows.push_back({"Engine", who, true, std::format("who computed, as it names itself in the stream of the engine; {}", fromTheEvents), "engine: " + who});
            rows.push_back({"  computed",
                            did.batches != 0 ? std::format("{} kernels in {} batches", did.kernels, did.batches) : std::format("{} kernels", did.kernels), true,
                            std::string{fromTheEvents}, "computed: " + who});
            rows.push_back({"  longest", std::format("{} for one kernel or one batch, since the engine started", milliseconds(std::chrono::duration<double>(did.longest).count())),
                            true, std::format("the longest time one event of this executor says it took; {}", fromTheEvents), "longest: " + who});
            if (did.bytesPlaced != 0 || did.bytesFetched != 0) {
                rows.push_back({"  moved",
                                std::format("{} placed, {} brought back", byteCount(static_cast<std::int64_t>(did.bytesPlaced)),
                                            byteCount(static_cast<std::int64_t>(did.bytesFetched))),
                                true, std::format("the bytes of the operands placed where this executor computes and of the results fetched back; {}", fromTheEvents),
                                "moved: " + who});
            }
            if (did.imagesHandedOver != 0) {
                rows.push_back({"  shown", std::format("{} images handed over, no byte moved, made of {} images and shapes drawn", did.imagesHandedOver, did.drawn), true,
                                std::format("the images this executor drew and gave to a window as they were, with no copy; {}", fromTheEvents), "shown: " + who});
            }
        }
        for (const auto& [domain, held] : events->totals().held) {
            rows.push_back({"Held", std::format("{} in {}", byteCount(held), events->domainName(domain)), true,
                            "the bytes the engine holds in this memory now: what it said it took less what it said it gave back, since it started. It is "
                            "the engine's own count, not a reading of the card",
                            std::format("held: {}", events->domainName(domain))});
        }
    }
    return rows;
}

/// The facts of a conducted session.
[[nodiscard]] std::vector<Explained> explainedFacts(const Conductor& conductor, std::string_view view) {
    return explainedFacts(conductor.state(), conductor.with(), view);
}

/// The figures of a conducted session, with what its engine published since it was last started.
[[nodiscard]] std::vector<Explained> explainedFigures(const Conductor& conductor, std::string_view view) {
    const auto& events = conductor.events();
    return explainedFigures(conductor.state(), conductor.with(), events.get(), events ? conductor.publishedSinceStart() : Totals{}, view);
}

} // namespace worldbolt::app
