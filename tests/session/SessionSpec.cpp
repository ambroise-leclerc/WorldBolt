// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/session
// Role: scenarios for worldbolt.session: the order of a step, the end of a session and the
//       figures a whole pipeline gives on streams whose answer is known.

import std;
import speclab;
import worldbolt.core;
import worldbolt.events;
import worldbolt.sources;
import worldbolt.models;
import worldbolt.sinks;
import worldbolt.session;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

/// A source whose frame `i` is uniformly values[i].
class ScriptedSource final : public Source {
public:
    explicit ScriptedSource(std::vector<float> values) : values_{std::move(values)} {}

    [[nodiscard]] const StreamDescription& description() const noexcept override { return description_; }

    [[nodiscard]] Result<Frame> next() override {
        if (failAt_ && index_ == *failAt_) {
            return fail(ErrorCode::Io, "the scripted source was told to fail");
        }
        if (index_ >= values_.size()) {
            return fail(ErrorCode::EndOfStream, "the script is over");
        }
        auto frame = Frame::create(description_.geometry, index_, Timestamp{std::chrono::milliseconds{10} * index_});
        if (frame) {
            std::ranges::fill(frame->pixels(), values_[index_]);
            ++index_;
        }
        return frame;
    }

    void failAt(std::size_t index) { failAt_ = index; }

private:
    std::vector<float> values_;
    StreamDescription description_{.name = "scripted", .geometry = {2, 2}, .framesPerSecond = 100.0};
    std::size_t index_{0};
    std::optional<std::size_t> failAt_;
};

/// Writes what happens to it in a shared journal, so the order of a step can be read back.
class JournalModel final : public WorldModel {
public:
    explicit JournalModel(std::vector<std::string>& journal) : journal_{&journal} {}

    [[nodiscard]] std::string_view name() const noexcept override { return "journal"; }
    [[nodiscard]] Result<void> observe(const Frame& frame) override {
        journal_->push_back(std::format("observe {}", frame.sequence()));
        return inner_.observe(frame);
    }
    [[nodiscard]] Result<Frame> predict(std::uint32_t horizon) const override {
        journal_->push_back("predict");
        return inner_.predict(horizon);
    }
    void act(const Action& action) override { journal_->push_back(std::format("act {:.1f}", action.probeLateralMetres * 1e3)); }
    void reset() noexcept override { inner_.reset(); }

private:
    std::vector<std::string>* journal_;
    PersistenceModel inner_;
};

/// Says, for the frame of each rank, that the probe was moved by that many millimetres.
class RankActions final : public ActionSource {
public:
    [[nodiscard]] Action actionBefore(std::uint64_t frame) override { return {.probeLateralMetres = static_cast<double>(frame) * 1e-3}; }
};

class JournalSink final : public Sink {
public:
    explicit JournalSink(std::vector<std::string>& journal) : journal_{&journal} {}

    [[nodiscard]] Result<void> consume(const Step& step) override {
        journal_->push_back(std::format("consume {} {}", step.observed.sequence(),
                                        step.predicted != nullptr ? "with prediction" : "without prediction"));
        return {};
    }
    [[nodiscard]] Result<void> finish() override {
        journal_->push_back("finish");
        return {};
    }

private:
    std::vector<std::string>* journal_;
};

const speclab::Register stepOrder{"A model is scored on a frame before it sees it", "session,unit", [] {
    return speclab::Test("SES-ORDER-001")
        .Then("each step is predict, consume, observe, and the sinks are finished once at the end", [] {
            std::vector<std::string> journal;
            ScriptedSource source{{0.1F, 0.2F}};
            JournalModel model{journal};
            JournalSink sink{journal};
            Session session{source, model};
            session.attach(sink);

            const auto steps = session.run();
            Assertions::require(steps.has_value(), "the session must run");
            Assertions::assertEqual(2, *steps);
            Assertions::assertTrue(session.finished(), "the source ended, so the session is finished");
            const auto again = session.step();
            Assertions::require(again.has_value() && !*again, "a step after the end does nothing");
            Assertions::require(session.finish().has_value(), "finishing again is allowed");

            const std::vector<std::string> expected{
                "predict", "consume 0 without prediction", "observe 0",
                "predict", "consume 1 with prediction",    "observe 1",
                "finish"};
            Assertions::require(journal == expected, "unexpected order: {}", journal);
        })
        .Execute();
}};

const speclab::Register actionsComeFirst{"A model is told what was done before it predicts what will be seen", "session,unit", [] {
    return speclab::Test("SES-ACT-001")
        .Then("with actions, each step is act, predict, consume, observe; without, a model is told nothing", [] {
            std::vector<std::string> journal;
            ScriptedSource source{{0.1F, 0.2F, 0.3F}};
            JournalModel model{journal};
            JournalSink sink{journal};
            RankActions actions;
            Session session{source, model};
            session.attach(sink);
            session.setActions(actions);
            Assertions::require(session.run().has_value(), "the session must run");
            const std::vector<std::string> expected{
                "act 0.0", "predict", "consume 0 without prediction", "observe 0",
                "act 1.0", "predict", "consume 1 with prediction",    "observe 1",
                "act 2.0", "predict", "consume 2 with prediction",    "observe 2",
                "finish"};
            Assertions::require(journal == expected, "unexpected order: {}", journal);

            // A model that does not use actions is not disturbed by them.
            PersistenceModel plain;
            ScriptedSource again{{0.1F, 0.2F}};
            MetricsSink metrics;
            Session ignoring{again, plain};
            ignoring.attach(metrics);
            ignoring.setActions(actions);
            Assertions::require(ignoring.run().has_value(), "a session with a model that ignores actions must run");
            Assertions::assertNear(0.01, metrics.statistics().meanSquaredError, 1e-7, "the error of persistence, as without actions");
        })
        .Execute();
}};

/// Keeps the action each step came with, or nothing.
class ActionsSeen final : public Sink {
public:
    [[nodiscard]] Result<void> consume(const Step& step) override {
        seen.push_back(step.action != nullptr ? std::optional{step.action->probeLateralMetres} : std::nullopt);
        return {};
    }
    [[nodiscard]] Result<void> finish() override { return {}; }

    std::vector<std::optional<double>> seen;
};

const speclab::Register actionsReachTheSinks{"The action that led to a frame goes to the sinks with it, and into a recording", "session,integration", [] {
    return speclab::Test("SES-ACT-002")
        .Then("with actions each step carries its own, a recording keeps them and a replay gives them back; without, a step carries none", [] {
            const TempFile file{"actions.wbrec"};
            ScriptedSource source{{0.1F, 0.2F, 0.3F}};
            PersistenceModel model;
            ActionsSeen seen;
            RankActions actions;
            auto recording = RecordingSink::create(file.path(), source.description(), true);
            Assertions::require(recording.has_value(), "the recording must be creatable");
            Session session{source, model};
            session.attach(seen);
            session.attach(**recording);
            session.setActions(actions);
            Assertions::require(session.run().has_value(), "the session must run");
            Assertions::assertTrue(seen.seen == std::vector<std::optional<double>>{0.0, 1e-3, 2e-3}, "each step carries the action that led to its frame");

            auto replay = ReplaySource::open(file.path());
            Assertions::require(replay.has_value() && (*replay)->carriesActions(), "the recording says that it carries actions");
            Assertions::assertTrue(!(*replay)->actionOfLast().has_value(), "before its first frame a replay has no action");
            for (const double expected : {0.0, 1e-3, 2e-3}) {
                Assertions::require((*replay)->next().has_value(), "a frame must be read");
                Assertions::require((*replay)->actionOfLast().has_value(), "the frame has its action");
                Assertions::assertEqual(expected, (*replay)->actionOfLast()->probeLateralMetres);
            }

            // Without actions a step carries none, and a recording that was to keep them says so instead of inventing them.
            ScriptedSource again{{0.1F, 0.2F}};
            ActionsSeen none;
            Session untold{again, model};
            untold.attach(none);
            Assertions::require(untold.run().has_value(), "the session must run");
            Assertions::assertTrue(none.seen == std::vector<std::optional<double>>{std::nullopt, std::nullopt}, "a session without actions gives none");
            ScriptedSource third{{0.1F}};
            auto wanting = RecordingSink::create(file.path(), third.description(), true);
            Assertions::require(wanting.has_value(), "the recording must be creatable");
            Session missing{third, model};
            missing.attach(**wanting);
            const auto refused = missing.run();
            Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument,
                                "a recording with actions refuses a step that has none");
            // And a recording created without actions does not drop those of a session that has them.
            ScriptedSource fourth{{0.1F}};
            auto dropping = RecordingSink::create(file.path(), fourth.description());
            Assertions::require(dropping.has_value(), "the recording must be creatable");
            Session told{fourth, model};
            told.attach(**dropping);
            told.setActions(actions);
            const auto lost = told.run();
            Assertions::require(!lost.has_value() && lost.error().code == ErrorCode::InvalidArgument,
                                "a recording without actions refuses to lose those of a session that has them");
        })
        .Execute();
}};

const speclab::Register boundedRun{"A run stops after the asked number of steps", "session,unit", [] {
    return speclab::Test("SES-RUN-001")
        .Then("run(2) runs two steps, leaves the session open, and finish closes the sinks once", [] {
            std::vector<std::string> journal;
            ScriptedSource source{{0.1F, 0.2F, 0.3F, 0.4F}};
            PersistenceModel model;
            JournalSink sink{journal};
            Session session{source, model};
            session.attach(sink);

            const auto first = session.run(2);
            Assertions::require(first.has_value(), "the session must run");
            Assertions::assertEqual(2, *first);
            Assertions::assertTrue(!session.finished(), "the source has frames left");
            Assertions::assertEqual(0, std::ranges::count(journal, std::string{"finish"}));

            Assertions::require(session.finish().has_value(), "the session must finish");
            Assertions::require(session.finish().has_value(), "finishing twice is allowed");
            Assertions::assertEqual(1, std::ranges::count(journal, std::string{"finish"}));
            const auto after = session.run();
            Assertions::require(after.has_value(), "running a finished session is not an error");
            Assertions::assertEqual(0, *after);
            Assertions::assertEqual(2, session.steps());
        })
        .Execute();
}};

const speclab::Register sourceFailureStops{"A source that fails stops the session with its error", "session,unit", [] {
    return speclab::Test("SES-ERROR-001")
        .Then("the error is returned as it is and is not taken for the end of the stream", [] {
            ScriptedSource source{{0.1F, 0.2F, 0.3F}};
            source.failAt(1);
            PersistenceModel model;
            MetricsSink metrics;
            Session session{source, model};
            session.attach(metrics);

            const auto steps = session.run();
            Assertions::require(!steps.has_value(), "the failure must be reported");
            Assertions::assertTrue(steps.error().code == ErrorCode::Io, "Io");
            Assertions::assertTrue(!session.finished(), "a failure is not an end of stream");
            Assertions::assertEqual(1, metrics.statistics().frames);
        })
        .Execute();
}};

const speclab::Register metricsOnKnownStream{"The measured error of persistence on a known stream is the expected one", "session,integration", [] {
    return speclab::Test("SES-METRICS-001")
        .Then("steps of 0.1, 0.3 and 0 give a mean squared error of (0.01 + 0.09 + 0) / 3", [] {
            ScriptedSource source{{0.2F, 0.3F, 0.6F, 0.6F}};
            PersistenceModel model;
            MetricsSink metrics;
            Session session{source, model};
            session.attach(metrics);
            Assertions::require(session.run().has_value(), "the session must run");

            const PredictionStatistics& statistics = metrics.statistics();
            Assertions::assertEqual(4, statistics.frames);
            Assertions::assertEqual(3, statistics.scoredFrames);
            Assertions::assertNear(0.1 / 3.0, statistics.meanSquaredError, 1e-7, "mean squared error");
            Assertions::assertNear(0.09, statistics.worstSquaredError, 1e-7, "worst step");
            Assertions::assertNear(0.0, statistics.lastSquaredError, 1e-12, "last step");
            Assertions::assertNear(-10.0 * std::log10(0.1 / 3.0), statistics.peakSignalToNoiseRatio(), 1e-4, "PSNR");
        })
        .Execute();
}};

const speclab::Register linearBeatsPersistenceOnARamp{"Linear extrapolation is exact on a ramp where persistence is not", "session,integration", [] {
    return speclab::Test("SES-METRICS-002")
        .Then("on 0.125, 0.25, 0.375, 0.5 linear extrapolation scores 0 and persistence 1/64", [] {
            const std::vector<float> ramp{0.125F, 0.25F, 0.375F, 0.5F};
            ScriptedSource forLinear{ramp};
            LinearExtrapolationModel linear;
            MetricsSink linearMetrics;
            Session linearSession{forLinear, linear};
            linearSession.attach(linearMetrics);
            Assertions::require(linearSession.run().has_value(), "the linear session must run");

            ScriptedSource forPersistence{ramp};
            PersistenceModel persistence;
            MetricsSink persistenceMetrics;
            Session persistenceSession{forPersistence, persistence};
            persistenceSession.attach(persistenceMetrics);
            Assertions::require(persistenceSession.run().has_value(), "the persistence session must run");

            Assertions::assertEqual(2, linearMetrics.statistics().scoredFrames);
            Assertions::assertEqual(0.0, linearMetrics.statistics().meanSquaredError);
            Assertions::assertEqual(3, persistenceMetrics.statistics().scoredFrames);
            Assertions::assertEqual(1.0 / 64.0, persistenceMetrics.statistics().meanSquaredError);
        })
        .Execute();
}};

/// A model that takes a known time to predict.
class SlowModel final : public WorldModel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "slow"; }
    [[nodiscard]] Result<void> observe(const Frame& frame) override { return inner_.observe(frame); }
    [[nodiscard]] Result<Frame> predict(std::uint32_t horizon) const override {
        auto prediction = inner_.predict(horizon);
        if (prediction) {
            std::this_thread::sleep_for(std::chrono::milliseconds{3});
        }
        return prediction;
    }
    void reset() noexcept override { inner_.reset(); }

private:
    PersistenceModel inner_;
};

const speclab::Register predictionTime{"The time a model takes to predict is measured at each scored step", "session,unit", [] {
    return speclab::Test("SES-TIME-001")
        .Then("a model that takes 3 ms is reported at 3 ms or more, mean and worst, and a step without prediction counts for nothing", [] {
            ScriptedSource source{{0.1F, 0.2F, 0.3F, 0.4F}};
            SlowModel model;
            MetricsSink metrics;
            Session session{source, model};
            session.attach(metrics);
            Assertions::require(session.step().has_value(), "the first step must run");
            Assertions::assertEqual(0.0, metrics.statistics().meanPredictionSeconds);
            Assertions::require(session.run().has_value(), "the session must run");
            const PredictionStatistics& statistics = metrics.statistics();
            Assertions::assertEqual(3, statistics.scoredFrames);
            Assertions::require(statistics.meanPredictionSeconds >= 0.003, "the mean is {} s", statistics.meanPredictionSeconds);
            Assertions::require(statistics.worstPredictionSeconds >= statistics.meanPredictionSeconds, "the worst is at least the mean");
            Assertions::require(statistics.meanPredictionSeconds < 1.0, "and it is the time of one step, not of the session");
        })
        .Execute();
}};

/// A source of what goes on by itself: each frame was taken 20 ms before it is given, and two images were missed before the third.
class LiveSource final : public Source {
public:
    [[nodiscard]] const StreamDescription& description() const noexcept override { return inner_.description(); }
    [[nodiscard]] Result<Frame> next() override {
        auto frame = inner_.next();
        if (frame) {
            ++given_;
            taken_ = Taken{.at = std::chrono::steady_clock::now() - std::chrono::milliseconds{20}, .byTheDevice = given_ != 2, .missed = given_ >= 3 ? 2U : 0U};
        }
        return frame;
    }
    [[nodiscard]] std::optional<Taken> taken() const noexcept override { return taken_; }

private:
    ScriptedSource inner_{{0.1F, 0.2F, 0.3F, 0.4F}};
    std::uint64_t given_{0};
    std::optional<Taken> taken_;
};

/// Keeps how late each step was, and the most it can have been: its age when the step reached the sinks.
class LateSink final : public Sink {
public:
    [[nodiscard]] Result<void> consume(const Step& step) override {
        late.push_back(step.late);
        most.push_back(step.late ? std::chrono::steady_clock::now() - step.late->taken.at : std::chrono::nanoseconds{0});
        return {};
    }
    std::vector<std::optional<Lateness>> late;
    std::vector<std::chrono::nanoseconds> most;
};

const speclab::Register howLate{"A session on a source that does not wait says how old its frames are", "session,unit", [] {
    return speclab::Test("SES-LATE-001")
        .Then("the age of a frame is counted from when it was taken to when it reached the session, and to when the prediction of it was ready; the images missed are those the source says; "
              "and a source whose frames wait has none of it", [] {
            using namespace std::chrono_literals;
            LiveSource source;
            SlowModel model; // 3 ms for a prediction
            LatenessSink lateness;
            LateSink each;
            Session session{source, model};
            session.attach(lateness);
            session.attach(each);
            Assertions::require(session.run().has_value() && each.late.size() == 4, "four steps");
            std::chrono::nanoseconds sum{0};
            std::chrono::nanoseconds worst{0};
            for (std::size_t step = 0; step < 4; ++step) {
                Assertions::require(each.late[step].has_value(), "every step says how late it is");
                const Lateness& late = *each.late[step];
                Assertions::assertTrue(late.received >= 20ms && late.received <= each.most[step], "a frame is as old as it was made, and no older than when the sinks had it");
                Assertions::assertTrue(late.predicted.has_value() == (step != 0), "the first has no prediction");
                if (late.predicted) {
                    Assertions::assertTrue(*late.predicted >= late.received + 3ms && *late.predicted <= each.most[step], "the time the model takes is added");
                }
                sum += late.received;
                worst = std::max(worst, late.received);
            }
            const LatenessStatistics& kept = lateness.statistics();
            Assertions::assertTrue(kept.received.count == 4 && kept.predicted.count == 3 && kept.missed == 2 && kept.counted() == 6 && kept.untimed == 1, "four frames, three predictions, two images missed of six, one not timed");
            Assertions::assertNear(std::chrono::duration<double>{sum}.count() / 4.0, kept.received.mean(), 1e-9, "the mean");
            Assertions::assertNear(std::chrono::duration<double>{worst}.count(), kept.received.worst, 1e-12, "the worst");
            Assertions::assertNear(std::chrono::duration<double>{each.late[3]->received}.count(), kept.received.last, 1e-12, "the last");

            ScriptedSource waits{{0.1F, 0.2F}};
            PersistenceModel repeats;
            LatenessSink none;
            Session still{waits, repeats};
            still.attach(none);
            Assertions::assertTrue(still.run().has_value() && none.statistics().received.count == 0 && none.statistics().counted() == 0 && !none.statistics().lastTaken, "a frame that waits to be asked for has no age");
        })
        .Execute();
}};

const speclab::Register recordThenReplay{"A recorded session replays to the same figures", "session,integration", [] {
    return speclab::Test("SES-REPLAY-001")
        .Then("persistence scores the same on the synthetic stream and on its recording", [] {
            const TempFile file{"session.wbrec"};
            auto live = SyntheticUltrasoundSource::create({.geometry = {32, 32}, .frameCount = 12, .seed = 3});
            Assertions::require(live.has_value(), "the synthetic source must be creatable");
            PersistenceModel liveModel;
            MetricsSink liveMetrics;
            auto recording = RecordingSink::create(file.path(), (*live)->description());
            Assertions::require(recording.has_value(), "the recording must be creatable");
            Session liveSession{**live, liveModel};
            liveSession.attach(liveMetrics);
            liveSession.attach(**recording);
            Assertions::require(liveSession.run().has_value(), "the live session must run");
            Assertions::assertEqual(12, (*recording)->frameCount());

            auto replay = ReplaySource::open(file.path());
            Assertions::require(replay.has_value(), "the recording must open");
            PersistenceModel replayModel;
            MetricsSink replayMetrics;
            Session replaySession{**replay, replayModel};
            replaySession.attach(replayMetrics);
            Assertions::require(replaySession.run().has_value(), "the replayed session must run");

            Assertions::assertEqual(11, replayMetrics.statistics().scoredFrames);
            Assertions::require(liveMetrics.statistics().meanSquaredError > 0.0, "the phantom moves, so the error is not 0");
            Assertions::assertEqual(liveMetrics.statistics().meanSquaredError, replayMetrics.statistics().meanSquaredError);
            Assertions::assertEqual(liveMetrics.statistics().worstSquaredError, replayMetrics.statistics().worstSquaredError);
        })
        .Execute();
}};

const speclab::Register tellsItsParts{"A session says what each part of a step took", "session,unit", [] {
    return speclab::Test("SES-EVT-001")
        .Then("each step publishes its source, its prediction when there is one, its sinks and its observation, in that order, and nothing changes in what is computed", [] {
            ScriptedSource source{{0.1F, 0.2F, 0.4F, 0.3F}};
            PersistenceModel model;
            MetricsSink metrics;
            Session session{source, model};
            session.attach(metrics);
            const auto events = std::make_shared<EventStream>();
            session.publishTo(events);
            const auto steps = session.run();
            Assertions::require(steps.has_value() && *steps == 4, "the four frames must be run");

            const auto published = events->from(0);
            std::vector<std::string> parts;
            for (const Event& event : published) {
                Assertions::assertTrue(event.kind == EventKind::Part, "a session publishes parts of steps only");
                Assertions::assertTrue(event.took >= std::chrono::nanoseconds{0}, "a part has a time");
                parts.push_back(events->nameOf(event.what));
            }
            // The first frame has no prediction; after the last, the source is asked once more and says it is over.
            const std::vector<std::string> expected{"source", "sinks",   "observe", "source", "predict", "sinks",   "observe", "source",
                                                    "predict", "sinks",   "observe", "source", "predict", "sinks",   "observe", "source"};
            Assertions::assertTrue(parts == expected, "the parts are those of the steps, in the order of a step");
            const Totals totals = events->totals();
            Assertions::assertEqual(5U, totals.parts.at(events->name("source")).times);
            Assertions::assertEqual(3U, totals.parts.at(events->name("predict")).times);
            Assertions::assertEqual(4U, totals.parts.at(events->name("observe")).times);

            // The same session without a stream gives the same figures.
            ScriptedSource again{{0.1F, 0.2F, 0.4F, 0.3F}};
            PersistenceModel plain;
            MetricsSink silent;
            Session quiet{again, plain};
            quiet.attach(silent);
            Assertions::require(quiet.run().has_value(), "the session without a stream must run");
            Assertions::assertEqual(silent.statistics().scoredFrames, metrics.statistics().scoredFrames);
            Assertions::assertTrue(silent.statistics().meanSquaredError == metrics.statistics().meanSquaredError,
                                   "telling what it does changes nothing of what a session measures");
        })
        .Execute();
}};

const speclab::Register detachesASink{"A sink joins a session and leaves it between two steps", "session,unit", [] {
    return speclab::Test("SES-DETACH-001")
        .Then("it is told the steps made while it was there and no other, the session does not finish it once it left, and the other sinks are told every step", [] {
            std::vector<std::string> journal;
            std::vector<std::string> whole;
            ScriptedSource source{{0.1F, 0.2F, 0.3F, 0.4F}};
            PersistenceModel model;
            JournalSink sink{journal};
            JournalSink always{whole};
            Session session{source, model};
            session.attach(always);
            session.detach(sink); // a sink that is not there: nothing happens
            Assertions::require(session.run(1).has_value(), "a step without it");
            session.attach(sink);
            Assertions::require(session.run(2).has_value(), "two steps with it");
            session.detach(sink);
            Assertions::require(session.run().has_value() && session.finished(), "and the last without it");
            Assertions::assertTrue(journal == std::vector<std::string>{"consume 1 with prediction", "consume 2 with prediction"}, "it knows the steps made while it was there, and was not finished");
            Assertions::assertTrue(whole == std::vector<std::string>{"consume 0 without prediction", "consume 1 with prediction", "consume 2 with prediction", "consume 3 with prediction", "finish"},
                                   "the other was told all of them, and the end");
        })
        .Execute();
}};

} // namespace
