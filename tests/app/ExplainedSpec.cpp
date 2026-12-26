// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the facts and the figures of a session as a window lists them: that every
//       line says where it comes from, and that the figures are those of the session, computed
//       again here from its frames.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.app.options;
import worldbolt.app.devices;
import worldbolt.app.conductor;
import worldbolt.app.explained;

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;

/// The line of a label, which has to be there once.
const Explained& lineOf(const std::vector<Explained>& lines, std::string_view label) {
    const auto found = std::ranges::find_if(lines, [&](const Explained& line) { return line.label == label; });
    Assertions::require(found != lines.end() && std::ranges::count_if(lines, [&](const Explained& line) { return line.label == label; }) == 1,
                        "the line '{}' is listed once", label);
    return *found;
}

/// A sink that keeps every frame a session observed and every frame it had predicted for it.
class Kept final : public Sink {
public:
    [[nodiscard]] Result<void> consume(const Step& step) override {
        observed.push_back(step.observed);
        predicted.push_back(step.predicted != nullptr ? std::optional<Frame>{*step.predicted} : std::nullopt);
        return {};
    }
    std::vector<Frame> observed;
    std::vector<std::optional<Frame>> predicted;
};

const speclab::Register figuresAreTheSessions{"Every line of a session says where it comes from, and its figures are the session's", "app,integration", [] {
    return speclab::Test("APP-EXPLAIN-001")
        .Then("the errors listed are those computed again from the frames the session observed and those it had predicted; every line of the session, of its source and of its arm has words on where it comes from; and what the engine published is listed from its stream, with that said", [] {
            // A session run without a window: the synthetic source and the predictor that repeats the last frame.
            auto source = SyntheticUltrasoundSource::create({.geometry = {64, 64}, .frameCount = 12, .seed = 5});
            Assertions::require(source.has_value(), "the synthetic source must be creatable");
            PersistenceModel model;
            MetricsSink metrics;
            Kept kept;
            Session session{**source, model};
            session.attach(metrics);
            session.attach(kept);
            Assertions::require(session.run().has_value(), "the session must run");

            Conducted state;
            state.kind = ModelKind::Persistence;
            state.model = std::string{model.name()};
            state.steps = 12;
            state.statistics = metrics.statistics();
            ConductedWith with;
            with.stream = (*source)->description();
            const std::vector<Explained> figures = explainedFigures(state, with, nullptr, Totals{}, "");

            // The errors, again, from the frames: the mean over the pixels of the squared difference, for each frame that had a prediction.
            std::vector<double> errors;
            for (std::size_t index = 0; index < kept.observed.size(); ++index) {
                if (!kept.predicted[index]) {
                    continue;
                }
                double squares = 0.0;
                const auto a = kept.observed[index].pixels();
                const auto b = kept.predicted[index]->pixels();
                for (std::size_t i = 0; i < a.size(); ++i) {
                    const double difference = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                    squares += difference * difference;
                }
                errors.push_back(squares / static_cast<double>(a.size()));
            }
            Assertions::require(errors.size() == 11, "twelve frames, the first with no prediction");
            const double mean = std::accumulate(errors.begin(), errors.end(), 0.0) / static_cast<double>(errors.size());
            Assertions::assertEqual(std::string{"12 observed, 11 scored"}, lineOf(figures, "Frames").value);
            {
                // With the number of its last frame, the line names the frame every figure of the panel is of.
                Conducted numbered = state;
                numbered.lastFrame = 11;
                const auto withFrame = explainedFigures(numbered, with, nullptr, Totals{}, "");
                Assertions::assertEqual(std::string{"12 observed, 11 scored, at frame 11"}, lineOf(withFrame, "Frames").value);
                Assertions::assertTrue(lineOf(withFrame, "Frames").from.contains("the errors and the time to predict listed with it are of: they are read together"), "and says that they are read together");
            }
            Assertions::assertEqual(std::format("{:.6f} (mean squared)", mean), lineOf(figures, "Mean error").value);
            Assertions::assertEqual(std::format("{:.6f} (mean squared)", errors.back()), lineOf(figures, "Error of the last step").value);
            Assertions::assertTrue(mean > 0.0, "the session predicted something that was not the frame");
            Assertions::assertEqual(std::string{model.name()}, lineOf(figures, "Model").value);
            Assertions::assertEqual(std::string{"running"}, lineOf(figures, "Session").value);
            Assertions::assertTrue(lineOf(figures, "To predict").value.contains("ms a step (mean)"), "the time to predict is listed");

            // Every line says where it comes from; and the lines whose provenance matters most say what matters.
            for (const Explained& line : figures) {
                Assertions::assertTrue(line.from.size() > 20 && !line.label.empty(), std::format("the line '{}' says where it comes from", line.label));
            }
            Assertions::assertTrue(lineOf(figures, "Error of the last step").from.contains("before the model observes") &&
                                       lineOf(figures, "Error of the last step").from.contains("between 0 and 1"),
                                   "an error says that a frame is scored before the model sees it, and on what scale");
            Assertions::assertTrue(lineOf(figures, "Mean error").from.contains("frames scored") && lineOf(figures, "Frames").from.contains("no prediction"),
                                   "a mean says over what, and a count what is not counted");
            Assertions::assertTrue(lineOf(figures, "To predict").from.contains("clock of the machine") && lineOf(figures, "To predict").from.contains("not in it"),
                                   "a time says what clock read it, and what is not in it");
            Assertions::assertTrue(lineOf(figures, "Prediction drawn").detail && !lineOf(figures, "Mean error").detail, "what explains is told apart from what is watched");

            // Before a frame is scored, no error is listed: nothing is shown that was not measured.
            Conducted fresh;
            fresh.model = "persistence";
            const std::vector<Explained> none = explainedFigures(fresh, with, nullptr, Totals{}, "");
            Assertions::assertTrue(std::ranges::none_of(none, [](const Explained& line) { return line.label == "Mean error" || line.label == "To predict"; }) &&
                                       lineOf(none, "Frames").value == "0 observed, 0 scored",
                                   "a session that scored nothing lists no error and no time");
            // What stands for the session: stopped with its reason, over, paused; and started again.
            Conducted stopped = state;
            stopped.stopped = "the source failed";
            Assertions::assertEqual(std::string{"stopped: the source failed"}, lineOf(explainedFigures(stopped, with, nullptr, Totals{}, ""), "Session").value);
            Conducted paused = state;
            paused.paused = true;
            paused.starts = 3;
            const std::vector<Explained> again = explainedFigures(paused, with, nullptr, Totals{}, "");
            Assertions::assertTrue(lineOf(again, "Session").value == "paused" && lineOf(again, "Started").value.starts_with("3 times") &&
                                       lineOf(again, "Started").from.contains("counted by the conductor"),
                                   "paused, and started three times");

            // The facts: the source says what it is, in its own words.
            const std::vector<Explained> facts = explainedFacts(state, with, "");
            Assertions::assertTrue(facts.size() == 1 && facts[0].label == "Source" && facts[0].value.contains(with.stream.name) && facts[0].value.contains("64x64") &&
                                       facts[0].from.contains("what the source says of itself"),
                                   "the source is listed with its name and its geometry, as its own statement");
            // The window of the source lists what it gave; that of an arm that is not there says so.
            const std::vector<Explained> ofSource = explainedFigures(state, with, nullptr, Totals{}, "source");
            Assertions::assertTrue(ofSource.size() == 2 && lineOf(ofSource, "Frames").value == "12 given to the session" && !lineOf(ofSource, "Frames").from.empty(),
                                   "the source's own window lists the frames it gave");
            Assertions::assertTrue(explainedFacts(state, with, "arm")[0].value == "this session has none" && explainedFigures(state, with, nullptr, Totals{}, "arm").size() == 1,
                                   "a session without an arm says so");

            // With an arm: every line of it says that it is of a simulation.
            Conducted withArm = state;
            ArmShown arm;
            arm.simulator = "a simulator";
            arm.reachMetres = 0.02;
            arm.imageMetres = 0.04;
            withArm.arm = arm;
            const std::vector<Explained> ofArm = explainedFigures(withArm, with, nullptr, Totals{}, "arm");
            Assertions::require(ofArm.size() > 1, "an arm has lines of its own");
            for (std::size_t index = 1; index < ofArm.size(); ++index) {
                Assertions::assertTrue(ofArm[index].from.contains("nothing real is moved") && ofArm[index].from.contains("estimate"),
                                       std::format("the line '{}' of the arm says it is of a simulation, and what is truth and what is estimate", ofArm[index].label));
            }
            Assertions::assertTrue(explainedFacts(withArm, with, "arm")[0].value == "a simulator (simulated: nothing real is moved)", "the arm is named by its simulator");

            // The panel of the session says whether the cavity is found, as the view of the arm can be closed; nothing before a frame was looked at.
            const auto labelled = [](const std::vector<Explained>& lines) { return std::ranges::count(lines, std::string{"Cavity"}, &Explained::label); };
            Assertions::assertTrue(labelled(explainedFigures(withArm, with, nullptr, Totals{}, "")) == 0 && labelled(figures) == 0, "no frame was looked at, or there is no arm");
            withArm.arm->guided = true;
            withArm.arm->looksAtPrediction = true;
            withArm.arm->seenMetres = 0.001;
            withArm.arm->tracking.frames = 12;
            withArm.arm->tracking.guided = 9;
            const Explained found = lineOf(explainedFigures(withArm, with, nullptr, Totals{}, ""), "Cavity");
            Assertions::assertEqual(std::string{"found in the predicted frame; found in 9 of 12 frames"}, found.value);
            Assertions::assertTrue(!found.detail && found.from.contains("othing real is moved"), "it is watched, and said to be of a simulation");
            withArm.arm->seenMetres.reset();
            withArm.arm->cut = false;
            withArm.arm->cavityAwayMetres = -0.0092;
            Assertions::assertEqual(std::string{"not found in the predicted frame; 9.2 mm out of the image: the arm keeps its last command; found in 9 of 12 frames"},
                                    lineOf(explainedFigures(withArm, with, nullptr, Totals{}, ""), "Cavity").value);

            withArm.arm->unlooked = true;
            Assertions::assertEqual(std::string{"not looked for yet: the model has predicted no frame to look at"}, lineOf(explainedFigures(withArm, with, nullptr, Totals{}, ""), "Cavity").value);

            // What the engine published: listed from its stream, each line saying so.
            EventStream events;
            const std::uint32_t executor = events.name("processor (reference backend)");
            const std::uint32_t kernel = events.name("linear");
            for (int count = 0; count < 3; ++count) {
                events.publish({.kind = EventKind::Kernel, .executor = executor, .what = kernel, .count = 24, .took = std::chrono::microseconds{100 * (count + 1)}});
            }
            with.engine = "weights  a file\nbackend  the reference backend\n    a line of a plan, for the terminal";
            const std::vector<Explained> published = explainedFigures(state, with, &events, events.totals(), "");
            Assertions::assertTrue(lineOf(published, "Engine").value == "processor (reference backend)" && lineOf(published, "  computed").value == "3 kernels" &&
                                       lineOf(published, "  longest").value.starts_with("0.30 ms"),
                                   std::format("three kernels of one executor, the longest of 0.3 ms: {} / {}", lineOf(published, "  computed").value,
                                               lineOf(published, "  longest").value));
            for (const std::string_view label : {"Engine", "  computed", "  longest"}) {
                Assertions::assertTrue(lineOf(published, label).from.contains("the engine never does") && lineOf(published, label).detail,
                                       std::format("the line '{}' says it is read from the stream the engine writes and never reads", label));
            }
            Assertions::assertTrue(lineOf(published, "weights").value == "a file" && lineOf(published, "backend").value == "the reference backend" &&
                                       lineOf(published, "backend").from.contains("ADR-012") &&
                                       std::ranges::none_of(published, [](const Explained& line) { return line.value.contains("for the terminal"); }),
                                   "what the engine said when the model was assembled is listed, without the lines of a whole plan");
            for (const Explained& line : published) {
                Assertions::assertTrue(!line.from.empty(), std::format("the line '{}' says where it comes from", line.label));
            }
            // Two executors, two memories and two lines of one label: their lines bear the same labels, and each is told
            // from the others, so that a page that shows the words of one does not show those of another.
            const std::uint32_t card = events.name("a card");
            events.publish({.kind = EventKind::Kernel, .executor = card, .what = kernel, .count = 8, .took = std::chrono::microseconds{50}});
            events.publish({.kind = EventKind::Reserved, .domain = 0, .bytes = 4096});
            events.publish({.kind = EventKind::Reserved, .domain = 1, .bytes = 8192});
            with.engine = "plan  the first\nplan  the second";
            const std::vector<Explained> several = explainedFigures(state, with, &events, events.totals(), "");
            Assertions::assertTrue(std::ranges::count_if(several, [](const Explained& line) { return line.label == "Engine"; }) == 2 &&
                                       std::ranges::count_if(several, [](const Explained& line) { return line.label == "Held"; }) == 2 &&
                                       std::ranges::count_if(several, [](const Explained& line) { return line.label == "plan"; }) == 2,
                                   "two executors, two memories and two lines of a plan are listed");
            std::set<std::string> told;
            for (const Explained& line : several) {
                Assertions::assertTrue(told.insert(line.id.empty() ? line.label : line.id).second, std::format("the line '{}' ({}) is told from every other", line.label, line.id));
            }
            const auto engineOf = [&](std::string_view who) {
                return std::ranges::find_if(several, [&](const Explained& line) { return line.label == "Engine" && line.value == who; });
            };
            Assertions::assertTrue(engineOf("a card") != several.end() && engineOf("a card")->id == "engine: a card" &&
                                       engineOf("processor (reference backend)")->id == "engine: processor (reference backend)",
                                   "an executor's lines are told by its name, which does not change when another appears");
        })
        .Execute();
}};

const speclab::Register agesAreSaid{"A window says how old the images of a camera are, and how many it missed", "app,unit", [] {
    return speclab::Test("APP-EXPLAIN-002")
        .Then("when they reached the session, when their prediction was ready and when they were given to the window; how long ago when they stay; whether the time is the camera's; and nothing of it for a source that waits", [] {
            using namespace std::chrono_literals;
            Conducted state;
            const ConductedWith with;
            const auto lists = [&](std::string_view view, std::string_view label) {
                return std::ranges::any_of(explainedFigures(state, with, nullptr, Totals{}, view), [&](const Explained& line) { return line.label == label; });
            };
            for (const std::string_view label : {"Image age", "Prediction ready", "Shown", "Images missed"}) {
                Assertions::assertTrue(!lists("", label) && !lists("source", label), std::format("'{}' is not said of a source that waits", label));
            }
            state.late.emplace();
            LatenessStatistics& late = state.late->session;
            late.received.add(30ms);
            late.received.add(50ms);
            late.received.add(34ms);
            late.predicted.add(52ms);
            late.predicted.add(36ms);
            late.missed = 2;
            state.late->given.add(70ms);
            state.late->given.add(48ms);
            for (const std::string_view view : {"", "source"}) {
                const auto rows = explainedFigures(state, with, nullptr, Totals{}, view);
                Assertions::assertEqual(std::string{"34 ms when it reached the session (mean 38 ms, 50 ms at worst)"}, lineOf(rows, "Image age").value);
                Assertions::assertEqual(std::string{"36 ms after the image it is of (mean 44 ms, 52 ms at worst)"}, lineOf(rows, "Prediction ready").value);
                Assertions::assertEqual(std::string{"48 ms after it was taken (mean 59 ms, 70 ms at worst)"}, lineOf(rows, "Shown").value);
                Assertions::assertEqual(std::string{"2 of the 5 the camera took"}, lineOf(rows, "Images missed").value);
                Assertions::assertTrue(lineOf(rows, "Image age").from.contains("the camera's driver gives the image") && lineOf(rows, "Shown").from.contains("the screen take after that is not in it") &&
                                           lineOf(rows, "Prediction ready").from.contains("never ahead of what it predicts") && lineOf(rows, "Images missed").from.contains("while the session is paused"),
                                       "and each says what it leaves out");
            }
            late.untimed = 1;
            Assertions::assertTrue(lineOf(explainedFigures(state, with, nullptr, Totals{}, ""), "Image age").from.contains("does not say when it was taken"), "an age from when it came is said to be one");
            state.late->standing = 12.34;
            Assertions::assertEqual(std::string{"an image of 12.3 s ago, which stays"}, lineOf(explainedFigures(state, with, nullptr, Totals{}, ""), "Shown").value);
        })
        .Execute();
}};

} // namespace
