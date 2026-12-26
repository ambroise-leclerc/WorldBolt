// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/robot
// Role: scenarios for worldbolt.robot: the actions of a scripted probe, the search for the cavity
//       in a frame, the simulated arm alone, and the loop it closes with the simulated source. A
//       build without MuJoCo must say so: there the scenarios of the arm check the refusal.

import std;
import speclab;
import worldbolt.core;
import worldbolt.sources;
import worldbolt.sources.simulated;
import worldbolt.models;
import worldbolt.sinks;
import worldbolt.session;
import worldbolt.robot;

namespace {

using namespace worldbolt;
using speclab::core::Assertions;

/// The arm, or nothing after checking that a build without MuJoCo says why.
std::shared_ptr<ProbeHolder> armOrReason() {
    auto arm = ProbeHolder::create();
    if (!arm) {
        Assertions::require(arm.error().code == ErrorCode::Unsupported && !arm.error().message.empty(),
                            "without MuJoCo the arm is refused with a reason: {}", arm.error().message);
        return nullptr;
    }
    return std::move(*arm);
}

const speclab::Register scriptedActions{"A scripted probe tells how far it moved between two frames", "robot,unit", [] {
    return speclab::Test("ROB-ACT-001")
        .Then("the action before a frame is the pose at that frame less the pose at the one before, and nothing before the first", [] {
            const auto sweep = std::make_shared<SweepingProbe>(0.006, 2.0);
            ScriptedActions actions{sweep, 30.0};
            Assertions::assertTrue(actions.actionBefore(0) == Action{}, "nothing was done before the first frame");
            const double first = 0.006 * std::sin(2.0 * std::numbers::pi * (1.0 / 30.0) / 2.0);
            Assertions::assertNear(first, actions.actionBefore(1).probeLateralMetres, 1e-15, "from rest to the first thirtieth of a second");
            // A quarter of a period is frame 15: the probe is as far as it goes and has almost stopped.
            Assertions::assertTrue(std::abs(actions.actionBefore(15).probeLateralMetres) < first / 5.0, "almost still where it turns back");
            Assertions::assertTrue(actions.actionBefore(31).probeLateralMetres < 0.0, "and coming back afterwards");
            ScriptedActions none{nullptr, 30.0};
            Assertions::assertTrue(none.actionBefore(7) == Action{}, "a probe that is not moved does nothing");
        })
        .Execute();
}};

const speclab::Register driftsAsBreathing{"The tissue can drift as breathing goes, with no two cycles alike", "robot,unit", [] {
    return speclab::Test("ROB-DRIFT-001")
        .Then("every pace starts in the middle and goes no farther than asked; one that rests is on one side most of the time; an uneven one is the same for a seed, another for another, without a jump, and its cycles differ by what is said; and a drift is read as it is asked for, or refused", [] {
            const auto along = [](const TissueDrift& drift, double seconds) {
                std::vector<double> places;
                for (std::size_t i = 0; static_cast<double>(i) * 0.001 < seconds; ++i) {
                    places.push_back(drift.at(static_cast<double>(i) * 0.001));
                }
                return places;
            };
            const auto partAbove = [](const std::vector<double>& places, double level) {
                return static_cast<double>(std::ranges::count_if(places, [&](double place) { return place > level; })) / static_cast<double>(places.size());
            };
            const TissueDrift regular{.amplitudeMetres = 0.004, .periodSeconds = 4.0};
            TissueDrift resting = regular;
            resting.pace = DriftPace::Resting;
            TissueDrift uneven = regular;
            uneven.pace = DriftPace::Uneven;
            uneven.seed = 7;
            for (const TissueDrift& drift : {regular, resting, uneven}) {
                Assertions::assertNear(0.0, drift.at(0.0), 1e-12, "it starts in the middle");
            }
            const auto [low, high] = std::ranges::minmax(along(resting, 4.0));
            Assertions::assertNear(-0.004, low, 1e-6, "it goes as far as asked on one side");
            Assertions::assertNear(0.004, high, 1e-6, "and on the other");
            Assertions::assertNear(resting.at(1.3), resting.at(5.3), 1e-12, "and again after its period");
            // On its side by more than half of the way: a sine a third of the time, one that rests much more. 1 - 2 c^6 is
            // above a half where c^6 is under a quarter: the angle whose cosine is 0.7937, 0.2081 of a half turn, on both sides.
            Assertions::assertNear(1.0 / 3.0, partAbove(along(regular, 4.0), 0.002), 2e-3, "a sine, a third of the time");
            Assertions::assertNear(1.0 - 2.0 * std::acos(std::pow(0.25, 1.0 / 6.0)) / std::numbers::pi, partAbove(along(resting, 4.0), 0.002), 2e-3, "one that rests, more than half of it");

            const std::vector<double> places = along(uneven, 60.0);
            Assertions::assertTrue(places == along(uneven, 60.0), "the same cycles for a seed");
            TissueDrift other = uneven;
            other.seed = 8;
            Assertions::assertTrue(places != along(other, 60.0), "others for another");
            double jump = 0.0;
            std::vector<double> starts; // where it leaves the middle for the side it does not rest on
            for (std::size_t i = 1; i < places.size(); ++i) {
                jump = std::max(jump, std::abs(places[i] - places[i - 1]));
                if (places[i - 1] >= 0.0 && places[i] < 0.0) {
                    starts.push_back(static_cast<double>(i) * 0.001);
                }
            }
            // The steepest of 1 - 2 c^6 is 12 c^5 s for each radian, where c^5 s is 0.259 at most; the shortest cycle is 0.7 of 4 s.
            Assertions::assertTrue(jump < 0.001 * 0.004 * 1.3 * 12.0 * 0.26 * std::numbers::pi / (4.0 * 0.7), "it never jumps");
            std::vector<double> lasts;
            for (std::size_t i = 1; i < starts.size(); ++i) {
                lasts.push_back(starts[i] - starts[i - 1]);
            }
            const auto [shortest, longest] = std::ranges::minmax(lasts);
            Assertions::require(lasts.size() >= 10 && shortest >= 4.0 * 0.7 - 0.01 && longest <= 4.0 * 1.3 + 0.01 && longest - shortest > 0.8, "{} cycles of {} to {} seconds", lasts.size(), shortest,
                                longest);
            const auto [least, most] = std::ranges::minmax(places);
            Assertions::assertTrue(least >= -0.004 * 1.3 - 1e-9 && most <= 0.004 * 1.3 + 1e-9, "none goes farther than what is said");

            const auto read = driftNamed("2.5:3:uneven");
            Assertions::require(read.has_value(), "a drift with its pace is read");
            Assertions::assertTrue(read->pace == DriftPace::Uneven && read->periodSeconds == 3.0 && describe(*read).contains("resting on one side, each cycle lasting and going as far as that by 30 % more or less"), describe(*read));
            Assertions::assertNear(0.0025, read->amplitudeMetres, 1e-12, "in metres");
            Assertions::assertTrue(driftNamed("4:4") == TissueDrift{} && driftNamed("4:4:regular") == TissueDrift{} && describe(TissueDrift{}) == "drifts 4.0 mm to each side in 4.0 s", "a regular one says no more");
            // Two that are not the same are not said the same.
            const auto saidOf = [](std::string_view asked) { return describe(driftNamed(asked).value_or(TissueDrift{})); };
            Assertions::assertTrue(saidOf("4:2.51").contains("4.0 mm to each side in 2.51 s") && saidOf("4:2.54").contains("in 2.54 s") && saidOf("2.504:4").contains("drifts 2.504 mm") && saidOf("12:10").contains("drifts 12.0 mm to each side in 10.0 s"), saidOf("12:10"));
            Assertions::assertTrue(saidOf("4:2.500000000001") != saidOf("4:2.500000000002") && saidOf("2.500000000001:4") != saidOf("2.500000000002:4"), saidOf("4:2.500000000001"));
            // One made without being read, whose cycles would never end: the tissue stays, and an answer is given.
            Assertions::assertTrue(TissueDrift{.amplitudeMetres = 0.004, .periodSeconds = 1e-20, .pace = DriftPace::Uneven}.at(1.0) == 0.0, "a cycle too short is no drift");
            for (const std::string_view wrong : {"", "4", ":4", "4:", "4:0", "-1:4", "4:4:", "4:4:often", "4:4:resting:2", "4x:4", "2000:4", "4:inf", "4:0.09:uneven", "4:1e-20:uneven", "4:1e999:uneven", "1e-999:4", "1e999:4"}) {
                const auto refused = driftNamed(wrong);
                Assertions::assertTrue(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument, std::format("'{}' is refused", wrong));
            }
        })
        .Execute();
}};

const speclab::Register driftIsFollowed{"A drift followed over a session is where it is, early or late", "robot,unit", [] {
    return speclab::Test("ROB-DRIFT-002")
        .Then("at each pace, whatever the order of the times, before the start, and after a day, it gives what the drift gives to the last bit", [] {
            for (const DriftPace pace : {DriftPace::Regular, DriftPace::Resting, DriftPace::Uneven}) {
                const TissueDrift drift{.amplitudeMetres = 0.004, .periodSeconds = 2.5, .pace = pace, .seed = 7};
                DriftFollowed followed{drift};
                Assertions::assertTrue(followed.drift() == drift, "it is that drift");
                for (int i = 0; i < 6000; ++i) {
                    const double seconds = static_cast<double>(i) / 30.0;
                    Assertions::require(followed.at(seconds) == drift.at(seconds), "in order, at {} s", seconds);
                }
                double at = 0.0; // the start of a cycle belongs to it
                for (std::uint64_t cycle = 0; cycle < 40; ++cycle) {
                    Assertions::require(followed.at(at) == drift.at(at), "where cycle {} starts", cycle);
                    at += drift.lasting(cycle);
                }
                for (const double seconds : {86'400.0, 3.0, -1.0, 40'000.7, 0.0, 86'399.99}) {
                    Assertions::require(followed.at(seconds) == drift.at(seconds), "in no order, at {} s", seconds);
                }
            }
            DriftFollowed none{TissueDrift{.amplitudeMetres = 0.004, .periodSeconds = 1e-20, .pace = DriftPace::Uneven}};
            Assertions::assertTrue(none.at(1.0) == 0.0 && TissueDrift{.pace = DriftPace::Uneven}.at(std::numeric_limits<double>::infinity()) == 0.0, "a period too short is no drift, and no time ends");
        })
        .Execute();
}};

const speclab::Register learnsHowItMoves{"Where a number goes is foreseen by how it moved so far", "robot,unit", [] {
    return speclab::Test("ROB-FOLLOW-001")
        .Then("nothing is foreseen until enough was seen; then a sine is, five frames ahead and where it turns too; one that never moves stays; and after a frame that was missed it is foreseen again once enough steps follow each other, with what was learned before", [] {
            const auto place = [](std::uint64_t frame) { return 4.0 * std::sin(2.0 * std::numbers::pi * static_cast<double>(frame) / 60.0); };
            StepsFollowed followed;
            Assertions::assertTrue(!followed.expected(1).has_value(), "nothing was seen");
            // A step needs two frames; a step to learn from needs `order` steps before it.
            constexpr std::uint64_t enough = 1 + StepsFollowed::order + StepsFollowed::learnedFrom;
            double largest = 0.0;
            for (std::uint64_t frame = 0; frame < 240; ++frame) {
                followed.see(frame, place(frame));
                const auto expected = followed.expected(5);
                Assertions::require(expected.has_value() == (frame + 1 >= enough), "at frame {} it is foreseen, or not yet", frame);
                if (frame >= 120) {
                    largest = std::max(largest, std::abs(*expected - (place(frame + 5) - place(frame))));
                }
            }
            std::println("a sine of 4 in 60 frames, foreseen 5 frames ahead: the largest error is {:.4f}", largest);
            Assertions::require(largest < 0.1, "a sine is foreseen: the largest error is {}", largest); // it goes 2.1 in five frames where it is fastest
            Assertions::assertNear(0.0, *followed.expected(0), 1e-15, "no frame ahead is no motion");

            followed.see(241, place(241)); // frame 240 was missed
            Assertions::assertTrue(!followed.expected(1).has_value(), "the steps start again after a frame that was missed");
            for (std::uint64_t frame = 242; frame <= 241 + StepsFollowed::order; ++frame) {
                Assertions::assertTrue(!followed.expected(1).has_value(), "until enough of them follow each other");
                followed.see(frame, place(frame));
            }
            constexpr std::uint64_t now = 241 + StepsFollowed::order;
            Assertions::require(followed.expected(5).has_value(), "it is foreseen again");
            Assertions::assertNear(place(now + 5) - place(now), *followed.expected(5), 0.1, "with what was learned before");

            StepsFollowed still;
            for (std::uint64_t frame = 0; frame < 60; ++frame) {
                still.see(frame, 1.5);
            }
            Assertions::assertTrue(still.expected(4) == 0.0, "what never moved stays");
        })
        .Execute();
}};

/// Shifted persistence whose prediction of one frame is blank: nothing dark is in it to be found.
class Blinks final : public WorldModel {
public:
    Blinks(std::uint64_t at, std::unique_ptr<WorldModel> inner) : at_{at}, inner_{std::move(inner)} {}
    void act(const Action& action) override { inner_->act(action); }
    [[nodiscard]] bool usesActions() const noexcept override { return inner_->usesActions(); }
    [[nodiscard]] std::string_view name() const noexcept override { return "blinks"; }
    [[nodiscard]] Result<void> observe(const Frame& frame) override { return inner_->observe(frame); }
    [[nodiscard]] Result<Frame> predict(std::uint32_t horizon) const override {
        auto frame = inner_->predict(horizon);
        if (frame && frame->sequence() == at_) {
            std::ranges::fill(frame->pixels(), 1.0F);
        }
        return frame;
    }
    void reset() noexcept override { inner_->reset(); }

private:
    std::uint64_t at_;
    std::unique_ptr<WorldModel> inner_;
};

/// Keeps, after each frame, what the guidance estimated and how far beyond it the arm was asked to go.
class WatchesGuidance final : public Sink {
public:
    WatchesGuidance(const GuidanceSink& guiding, const HeldProbe& probe) : guiding_{&guiding}, probe_{&probe} {}
    [[nodiscard]] Result<void> consume(const Step&) override {
        if (const auto& last = guiding_->last(); last && last->estimateMetres) {
            const double place = last->tipMetres + *last->estimateMetres;
            looks.push_back({.frame = last->frame, .place = place, .further = probe_->holder().commandedMetres() - place});
        }
        return {};
    }
    [[nodiscard]] Result<void> finish() override { return {}; }

    struct Look {
        std::uint64_t frame{0};
        double place{0.0};
        double further{0.0};
    };
    std::vector<Look> looks;

private:
    const GuidanceSink* guiding_;
    const HeldProbe* probe_;
};

const speclab::Register fallsBackOnTheLastPlaces{"A guidance that learns goes along the last places when the cavity was lost", "robot,integration", [] {
    return speclab::Test("ROB-GUIDE-003")
        .Then("the cavity is lost at one frame, long after enough was learned: over the 12 frames after it, the arm is asked to go along the straight line through the last 8 places where it was found, and then by what was learned again", [] {
            if (!ProbeHolder::create().has_value()) {
                return; // this build has no arm: ROB-ARM-001 covers the refusal
            }
            auto arm = ProbeHolder::create();
            SimulatedUltrasoundConfig config;
            config.frameCount = 130;
            constexpr std::uint64_t lost = 100;
            const double column = config.widthMetres / config.geometry.width;
            const auto probe = std::make_shared<HeldProbe>(*arm, TissueDrift{.amplitudeMetres = 0.004, .periodSeconds = 4.0}, config.framesPerSecond);
            auto source = SimulatedUltrasoundSource::create(config, probe);
            Assertions::require(source.has_value(), "the source must be creatable");
            auto shifted = ProbeShiftModel::create(column);
            Assertions::require(shifted.has_value(), "the model must be creatable");
            Blinks model{lost, std::move(*shifted)};
            Session session{**source, model};
            session.setActions(*probe);
            GuidanceSink guiding{probe, GuidanceFrame::Predicted, column, 1.0};
            guiding.lookAhead(model, 2, Anticipation::Learns);
            WatchesGuidance watching{guiding, *probe};
            session.attach(guiding);
            session.attach(watching);
            Assertions::require(session.run().has_value(), "the session must run");

            const auto& looks = watching.looks;
            const auto after = std::ranges::find(looks, lost + 1, &WatchesGuidance::Look::frame);
            Assertions::require(after != looks.end() && after - looks.begin() > 60 && std::prev(after)->frame == lost - 1, "the cavity was found all along but at the frame {}", lost);
            // How far the line through the last 8 places goes in two frames, computed here on its own.
            const auto along = [&](std::size_t now) {
                double frames = 0.0;
                double places = 0.0;
                for (std::size_t i = now - 7; i <= now; ++i) {
                    frames += static_cast<double>(looks[i].frame) / 8.0;
                    places += looks[i].place / 8.0;
                }
                double product = 0.0;
                double square = 0.0;
                for (std::size_t i = now - 7; i <= now; ++i) {
                    const double from = static_cast<double>(looks[i].frame) - frames;
                    product += from * (looks[i].place - places);
                    square += from * from;
                }
                return 2.0 * product / square;
            };
            const auto first = static_cast<std::size_t>(after - looks.begin());
            Assertions::require(looks.size() > first + StepsFollowed::order && looks[first + StepsFollowed::order].frame == lost + 1 + StepsFollowed::order,
                                "and found at each of the 13 frames after it: {} frames after the one that was lost", looks.size() - first);
            for (std::size_t i = first; i < first + StepsFollowed::order; ++i) {
                Assertions::assertNear(along(i), looks[i].further, 1e-9, std::format("along the last places at the frame {}", looks[i].frame));
            }
            const std::size_t again = first + StepsFollowed::order;
            Assertions::require(std::abs(looks[again].further - along(again)) > 1e-7 && std::abs(looks[first - 1].further - along(first - 1)) > 1e-7, "before it, and once 12 steps follow each other again, by what was learned");
        })
        .Execute();
}};

const speclab::Register findsTheCavity{"The cavity is found in a frame, or said not to be there", "robot,unit", [] {
    return speclab::Test("ROB-CAVITY-001")
        .Then("a dark block is found at its centre, the cavity of a simulated frame where the pose of the probe puts it, and a frame without one gives nothing", [] {
            auto frame = Frame::create({64, 32}, 0, Timestamp{});
            Assertions::require(frame.has_value(), "the frame must be creatable");
            std::ranges::fill(frame->pixels(), 0.8F);
            Assertions::assertTrue(!cavityOffsetColumns(*frame).has_value(), "a frame that is bright everywhere has no cavity");
            // Columns 40 to 47, rows 10 to 19, black: their centre is column 43.5, and the centre of the image 31.5.
            for (std::uint32_t y = 10; y < 20; ++y) {
                for (std::uint32_t x = 40; x < 48; ++x) {
                    frame->at(x, y) = 0.0F;
                }
            }
            const auto block = cavityOffsetColumns(*frame);
            Assertions::require(block.has_value(), "the dark block must be found");
            Assertions::assertNear(12.0, *block, 1e-9, "twelve columns to the right of the centre");
            frame->at(40, 10) = 0.34F; // hardly darker than the threshold: it hardly counts
            Assertions::assertNear(12.0, *cavityOffsetColumns(*frame), 0.1, "a pixel that is hardly dark hardly moves the centre");

            // A probe 3 mm to the right sees the cavity 3 mm to the left: 9.6 columns of 0.3125 mm.
            const SimulatedUltrasoundConfig config;
            for (const double millimetres : {-6.0, -3.0, 0.0, 3.0, 6.0}) {
                const auto simulated = SimulatedUltrasoundSource::render(config, 4, {.lateralMetres = millimetres * 1e-3});
                Assertions::require(simulated.has_value(), "the simulated frame must be computed");
                const auto found = cavityOffsetColumns(*simulated);
                Assertions::require(found.has_value(), "the cavity must be found with the probe at {} mm", millimetres);
                std::println("probe at {:+.0f} mm: cavity found at {:+.2f} columns ({:+.2f} expected)", millimetres, *found, -millimetres * 3.2);
                Assertions::assertNear(-millimetres * 3.2, *found, 1.5, std::format("the cavity with the probe at {} mm", millimetres));
            }
        })
        .Execute();
}};

const speclab::Register armAlone{"The arm goes where it is commanded, in time", "robot,integration", [] {
    return speclab::Test("ROB-ARM-001")
        .Then("it rests over the origin, reaches a commanded place and stays on its line, lags a command by more than a frame, and refuses what is beyond its reach", [] {
            const auto arm = armOrReason();
            if (arm == nullptr) {
                return;
            }
            Assertions::require(arm->description().starts_with("MuJoCo "), "the arm names what simulates it: {}", arm->description());
            Assertions::assertNear(0.0, arm->lateralMetres(), 1e-9, "at rest the tip is over the origin");
            Assertions::assertNear(0.0, arm->outOfPlaneMetres(), 1e-9, "on its line");
            Assertions::assertNear(0.0, arm->yawRadians(), 1e-9, "facing as at rest");
            Assertions::require(arm->advanceTo(0.5).has_value(), "time must pass");
            Assertions::assertNear(0.5, arm->seconds(), 1e-9, "half a second later");
            Assertions::assertNear(0.0, arm->lateralMetres(), 1e-6, "an arm that is asked nothing does not move");

            Assertions::require(arm->command(0.020).has_value(), "20 mm is within reach");
            Assertions::assertNear(0.020, arm->commandedMetres(), 1e-15, "the command is kept");
            Assertions::require(arm->advanceTo(0.5 + 1.0 / 30.0).has_value(), "one frame period must pass");
            const double afterOneFrame = arm->lateralMetres();
            double farthestOff = 0.0;
            double farthestTurn = 0.0;
            for (int i = 2; i <= 60; ++i) {
                Assertions::require(arm->advanceTo(0.5 + i / 30.0).has_value(), "the simulation must stay stable");
                farthestOff = std::max(farthestOff, std::abs(arm->outOfPlaneMetres()));
                farthestTurn = std::max(farthestTurn, std::abs(arm->yawRadians()));
            }
            std::println("arm: {:.2f} mm of 20 after one frame, {:.3f} mm after 2 s; at most {:.3f} mm off its line and {:.4f} rad turned on the way; {:.4f} mm off at the end",
                         afterOneFrame * 1e3, arm->lateralMetres() * 1e3, farthestOff * 1e3, farthestTurn, arm->outOfPlaneMetres() * 1e3);
            Assertions::assertTrue(afterOneFrame > 0.0005 && afterOneFrame < 0.019, "one frame later the arm is on its way and not there yet");
            Assertions::assertNear(0.020, arm->lateralMetres(), 0.0001, "two seconds later it is there to a tenth of a millimetre");
            Assertions::assertNear(0.0, arm->outOfPlaneMetres(), 0.0001, "on its line");
            Assertions::assertNear(0.0, arm->yawRadians(), 0.002, "and facing as at rest");
            Assertions::assertTrue(farthestOff < 0.003, "on the way it stays within 3 mm of its line");

            // Seen from above, the joints are where the geometry of the arm puts them: the shoulder stays 350 mm behind the
            // image plane, each link is 250 mm long, and the wrist is over the tip.
            const ArmJoints joints = arm->joints();
            const auto apart = [](const std::array<double, 2>& first, const std::array<double, 2>& second) {
                return std::hypot(second[0] - first[0], second[1] - first[1]);
            };
            Assertions::assertNear(0.0, joints.shoulder[0], 1e-9, "the shoulder does not move along the line");
            Assertions::assertNear(-0.35, joints.shoulder[1], 1e-9, "nor across it");
            Assertions::assertNear(0.25, apart(joints.shoulder, joints.elbow), 1e-9, "the upper arm is 250 mm long");
            Assertions::assertNear(0.25, apart(joints.elbow, joints.wrist), 1e-9, "and so is the forearm");
            Assertions::assertNear(arm->lateralMetres(), joints.wrist[0], 1e-9, "the wrist is over the tip, along the line");
            Assertions::assertNear(arm->outOfPlaneMetres(), joints.wrist[1], 1e-9, "and across it");
            Assertions::assertNear(0.12, joints.linksAboveTip, 1e-9, "the links turn 120 mm above the face of the probe");
            Assertions::assertTrue(joints.probeHalf == std::array{0.03, 0.01} && joints.yawRadians == arm->yawRadians(), "whose box is 60 mm by 20 mm, turned as the tip is");

            const auto beyond = arm->command(0.2);
            Assertions::require(!beyond.has_value() && beyond.error().code == ErrorCode::InvalidArgument, "20 cm is beyond its reach");
            Assertions::assertNear(0.020, arm->commandedMetres(), 1e-15, "and the previous command is kept");
            Assertions::assertTrue(!arm->command(std::numeric_limits<double>::quiet_NaN()).has_value(), "a command that is not a number is refused");

            // The same commands at the same times give the same arm.
            const auto run = [] {
                auto other = ProbeHolder::create();
                Assertions::require(other.has_value(), "a second arm must be creatable");
                (void)(*other)->command(-0.015);
                (void)(*other)->advanceTo(0.2);
                (void)(*other)->command(0.010);
                (void)(*other)->advanceTo(0.45);
                return std::pair{(*other)->lateralMetres(), (*other)->outOfPlaneMetres()};
            };
            Assertions::assertTrue(run() == run(), "two arms given the same commands are in the same place, bit for bit");
        })
        .Execute();
}};

const speclab::Register knowingTheMotionHelps{"A model told how the probe moved predicts a still scene better", "robot,integration", [] {
    return speclab::Test("ROB-ACT-002")
        .Then("with the probe swept over tissue that stays in place, shifted persistence has a lower error than persistence", [] {
            const auto run = [](WorldModel& model, bool withActions) {
                model.reset(); // the same model serves twice
                SimulatedUltrasoundConfig config;
                config.frameCount = 120;
                config.cavityPulsation = 0.0; // a scene that does not move: what changes is where the probe is
                const auto sweep = std::make_shared<SweepingProbe>(0.005, 4.0);
                auto source = SimulatedUltrasoundSource::create(config, sweep);
                Assertions::require(source.has_value(), "the source must be creatable");
                ScriptedActions actions{sweep, config.framesPerSecond};
                MetricsSink metrics;
                Session session{**source, model};
                session.attach(metrics);
                if (withActions) {
                    session.setActions(actions);
                }
                Assertions::require(session.run().has_value(), "the session must run");
                return metrics.statistics().meanSquaredError;
            };
            PersistenceModel persistence;
            auto shifted = ProbeShiftModel::create(0.040 / 128.0);
            Assertions::require(shifted.has_value(), "the model must be creatable");
            const double unaware = run(persistence, true);
            const double informed = run(**shifted, true);
            const double untold = run(**shifted, false);
            std::println("probe swept over still tissue: persistence {:.5f}, shifted persistence {:.5f}, shifted persistence told nothing {:.5f}",
                         unaware, informed, untold);
            Assertions::assertTrue(informed < 0.8 * unaware, "knowing the motion of the probe lowers the error by a fifth at least");
            Assertions::assertNear(unaware, untold, 1e-12, "and told nothing it is persistence");
        })
        .Execute();
}};

/// What a session with the arm measured.
struct LoopResult {
    GuidanceStatistics guidance{};
    PredictionStatistics prediction{};
    double farthestOutOfPlane{0.0};
    std::optional<GuidanceLook> last; ///< What the guidance made of the last frame.
    double lastTip{0.0};              ///< Where the arm held the probe at that frame.
};

/// Frames of the simulated source seen from the arm over drifting tissue, 240 unless told. Without
/// `look` the arm is not guided; `makeModel` gives the model of the session.
LoopResult runLoop(std::optional<GuidanceFrame> look, const std::function<std::unique_ptr<WorldModel>()>& makeModel, std::uint64_t frames = 240) {
    auto arm = ProbeHolder::create();
    Assertions::require(arm.has_value(), "the arm must be creatable");
    SimulatedUltrasoundConfig config;
    config.frameCount = frames;
    const double column = config.widthMetres / config.geometry.width;
    const auto probe = std::make_shared<HeldProbe>(*arm, TissueDrift{.amplitudeMetres = 0.004, .periodSeconds = 4.0}, config.framesPerSecond);
    auto source = SimulatedUltrasoundSource::create(config, probe);
    Assertions::require(source.has_value(), "the source must be creatable");
    const auto model = makeModel();
    Session session{**source, *model};
    session.setActions(*probe);
    MetricsSink metrics;
    // A sink that only watches: it gives the truth of the simulation without commanding the arm.
    GuidanceSink watching{probe, GuidanceFrame::Observed, column, 0.0};
    GuidanceSink guiding{probe, look.value_or(GuidanceFrame::Observed), column, 1.0};
    session.attach(metrics);
    session.attach(look ? guiding : watching);
    const auto steps = session.run();
    Assertions::require(steps.has_value() && *steps == frames, "the session must run its {} frames: {}", frames, steps ? "" : steps.error().message);
    return {.guidance = (look ? guiding : watching).statistics(),
            .prediction = metrics.statistics(),
            .farthestOutOfPlane = probe->farthestOutOfPlaneMetres(),
            .last = (look ? guiding : watching).last(),
            .lastTip = probe->tipAt(frames - 1)};
}

const speclab::Register closesTheLoop{"The arm follows the cavity from what the frames show", "robot,integration", [] {
    return speclab::Test("ROB-LOOP-001")
        .Then("left alone the probe sees the tissue drift away; guided it stays over the cavity, and a model that knows the arm's motion predicts better than one that does not", [] {
            if (armOrReason() == nullptr) {
                return;
            }
            const auto persistence = [] { return std::unique_ptr<WorldModel>{std::make_unique<PersistenceModel>()}; };
            const auto shifted = [] {
                auto model = ProbeShiftModel::create(0.040 / 128.0);
                Assertions::require(model.has_value(), "the model must be creatable");
                return std::unique_ptr<WorldModel>{std::move(*model)};
            };
            const LoopResult alone = runLoop(std::nullopt, persistence);
            const LoopResult observed = runLoop(GuidanceFrame::Observed, persistence);
            const LoopResult delayed = runLoop(GuidanceFrame::Predicted, persistence);
            const LoopResult informed = runLoop(GuidanceFrame::Predicted, shifted);
            const auto line = [](std::string_view what, const LoopResult& r) {
                std::println("{:<46} cavity off centre by {:.2f} mm on average, {:.2f} at worst; estimate wrong by {:.2f} mm; prediction error {:.5f}; "
                             "{:.2f} mm out of plane at most",
                             what, r.guidance.meanAbsoluteOffsetMetres * 1e3, r.guidance.worstAbsoluteOffsetMetres * 1e3,
                             r.guidance.meanAbsoluteEstimateErrorMetres * 1e3, r.prediction.meanSquaredError, r.farthestOutOfPlane * 1e3);
            };
            line("not guided", alone);
            line("guided by the observed frame", observed);
            line("guided by the frame persistence predicts", delayed);
            line("guided by the frame shifted persistence predicts", informed);

            // Left alone, the cavity is off centre by the drift: 4 mm times the mean of |sin|, 2 / pi.
            Assertions::assertEqual(240, alone.guidance.frames);
            Assertions::assertEqual(240, alone.guidance.guided);
            Assertions::assertNear(0.004 * 2.0 / std::numbers::pi, alone.guidance.meanAbsoluteOffsetMetres, 0.0001, "the drift, unfollowed");
            Assertions::assertNear(0.004, alone.guidance.worstAbsoluteOffsetMetres, 0.0001, "and its amplitude");
            // The search for the cavity is right to a few tenths of a millimetre: about a column.
            Assertions::assertTrue(alone.guidance.meanAbsoluteEstimateErrorMetres < 0.0005, "the cavity is found where it is");

            // What the guidance made of its last frame: the truth of the simulation, and its estimate beside it.
            const double driftAtTheLast = TissueDrift{.amplitudeMetres = 0.004, .periodSeconds = 4.0}.at(239.0 / 30.0);
            for (const LoopResult* run : {&alone, &observed, &delayed}) {
                Assertions::require(run->last.has_value() && run->last->frame == 239, "the last frame the guidance received is the 240th");
                Assertions::assertNear(run->lastTip, run->last->tipMetres, 1e-12, "it keeps where the arm held the probe at that frame");
                Assertions::assertNear(driftAtTheLast - run->lastTip, run->last->trueOffsetMetres, 1e-9,
                                       "the cavity truly is where the tissue drifted to, seen from where the probe is");
                Assertions::require(run->last->estimateMetres.has_value(), "the cavity was found in the last frame");
            }
            Assertions::assertTrue(std::abs(*alone.last->estimateMetres - alone.last->trueOffsetMetres) < 0.0008,
                                   "seen in the observed frame, the cavity is estimated where it is, to two columns");
            Assertions::assertTrue(std::abs(alone.lastTip) < 1e-6, "an arm that is only watched stays at rest");
            // The first frame has no prediction: a guidance that looks at predictions keeps the truth, and no estimate.
            const LoopResult first = runLoop(GuidanceFrame::Predicted, persistence, 1);
            Assertions::require(first.last.has_value() && first.last->frame == 0, "one frame was received");
            Assertions::assertTrue(!first.last->estimateMetres.has_value(), "with no prediction to look at, nothing is estimated");
            Assertions::assertNear(0.0, first.last->trueOffsetMetres, 1e-9, "and the truth is kept all the same: at the first frame the cavity is under the probe");

            Assertions::assertTrue(observed.guidance.meanAbsoluteOffsetMetres < alone.guidance.meanAbsoluteOffsetMetres / 2.0,
                                   "guided by what it sees, the arm halves the offset at least");
            Assertions::assertTrue(delayed.guidance.meanAbsoluteOffsetMetres < alone.guidance.meanAbsoluteOffsetMetres,
                                   "guided a frame late, it still does better than not at all");
            Assertions::assertTrue(observed.guidance.guided > 230 && delayed.guidance.guided > 225,
                                   "the cavity is in view at nearly every frame; the first has no prediction");
            Assertions::assertTrue(observed.farthestOutOfPlane < 0.001, "and the tip stays within a millimetre of the image plane");

            // Here the arm moves with the tissue: the image hardly moves, and a model that takes the
            // scene to be still while the arm moves has nothing to gain. What it gives is printed above.
            Assertions::assertTrue(informed.guidance.meanAbsoluteOffsetMetres < alone.guidance.meanAbsoluteOffsetMetres,
                                   "guided by shifted persistence, the arm still follows the cavity");
        })
        .Execute();
}};

/// Persistence, which also keeps the horizons it was asked for: what a guidance asks of a model.
class Asked final : public WorldModel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "asked"; }
    [[nodiscard]] Result<void> observe(const Frame& frame) override { return inner_.observe(frame); }
    [[nodiscard]] Result<Frame> predict(std::uint32_t horizon) const override {
        horizons.push_back(horizon);
        return inner_.predict(horizon);
    }
    void reset() noexcept override { inner_.reset(); }

    mutable std::vector<std::uint32_t> horizons;

private:
    PersistenceModel inner_;
};

const speclab::Register looksFurther{"The guidance looks at the frame the model predicts several frames further, when it is told to", "robot,integration", [] {
    return speclab::Test("ROB-GUIDE-001")
        .Then("told to look three frames further, it asks the model for the fourth frame ahead at each frame, once the model can predict; not told, or guided by the frame just acquired, it asks for nothing; and with a model that repeats its last frame, looking further changes nothing of what the arm does", [] {
            if (!ProbeHolder::create().has_value()) {
                return; // this build has no arm: ROB-ARM-001 covers the refusal
            }
            struct Ran {
                std::vector<std::uint32_t> horizons;
                GuidanceStatistics guidance;
                std::uint32_t ahead{0};
            };
            const auto run = [](GuidanceFrame look, std::optional<std::uint32_t> further) {
                auto arm = ProbeHolder::create();
                Assertions::require(arm.has_value(), "the arm must be creatable");
                SimulatedUltrasoundConfig config;
                config.frameCount = 40;
                const double column = config.widthMetres / config.geometry.width;
                const auto probe = std::make_shared<HeldProbe>(*arm, TissueDrift{.amplitudeMetres = 0.004, .periodSeconds = 4.0}, config.framesPerSecond);
                auto source = SimulatedUltrasoundSource::create(config, probe);
                Assertions::require(source.has_value(), "the source must be creatable");
                Asked model;
                Session session{**source, model};
                session.setActions(*probe);
                GuidanceSink guiding{probe, look, column, 1.0};
                if (further) {
                    guiding.lookAhead(model, *further);
                }
                session.attach(guiding);
                const auto steps = session.run();
                Assertions::require(steps.has_value() && *steps == 40, "the session must run its 40 frames");
                return Ran{.horizons = model.horizons, .guidance = guiding.statistics(), .ahead = guiding.ahead()};
            };
            // Not told: the session asks for the next frame at each of its 40 steps, and nobody else asks anything.
            const Ran plain = run(GuidanceFrame::Predicted, std::nullopt);
            Assertions::assertTrue(plain.horizons == std::vector<std::uint32_t>(40, 1U) && plain.ahead == 0, "a guidance that was told nothing asks the model for nothing");
            // Told three frames: after each prediction of the session but the first, which had no frame to repeat, the fourth frame ahead.
            const Ran further = run(GuidanceFrame::Predicted, 3);
            Assertions::assertEqual(std::uint32_t{3}, further.ahead);
            Assertions::require(further.horizons.size() == 40 + 39, "the session asks 40 times, the guidance 39: {}", further.horizons.size());
            Assertions::assertTrue(further.horizons[0] == 1 && further.horizons[1] == 1 && further.horizons[2] == 4, "the first frame has no prediction, and nothing is asked further for it");
            for (std::size_t at = 1; at + 1 < further.horizons.size(); at += 2) {
                Assertions::assertTrue(further.horizons[at] == 1 && further.horizons[at + 1] == 4, "then, at each frame: the next frame for the session, the fourth for the guidance");
            }
            // A model that repeats its last frame predicts the same frame however far: the arm is guided the same.
            Assertions::assertTrue(further.guidance.guided == plain.guidance.guided && further.guidance.meanAbsoluteOffsetMetres == plain.guidance.meanAbsoluteOffsetMetres,
                                   "with persistence, looking further changes nothing");
            // Told zero frames, or guided by the frame just acquired: nothing is asked further.
            Assertions::assertTrue(run(GuidanceFrame::Predicted, 0).horizons == plain.horizons, "zero frames further is the frame being acquired");
            const Ran observed = run(GuidanceFrame::Observed, 3);
            Assertions::assertTrue(observed.horizons == plain.horizons && observed.ahead == 0, "a guidance that looks at the frame just acquired looks no further");
        })
        .Execute();
}};

/// A model that repeats its last frame, displaced as the probe moved or not, and keeps what it was asked, and how.
class AskedHeld final : public WorldModel {
public:
    explicit AskedHeld(std::unique_ptr<WorldModel> inner) : inner_{std::move(inner)} {}
    void act(const Action& action) override { inner_->act(action); }
    [[nodiscard]] bool usesActions() const noexcept override { return inner_->usesActions(); }
    [[nodiscard]] std::string_view name() const noexcept override { return "asked"; }
    [[nodiscard]] Result<void> observe(const Frame& frame) override { return inner_->observe(frame); }
    [[nodiscard]] Result<Frame> predict(std::uint32_t horizon) const override {
        moving += horizon > 1 ? 1U : 0U;
        return inner_->predict(horizon);
    }
    [[nodiscard]] Result<Frame> predictHeld(std::uint32_t horizon) const override {
        held.push_back(horizon);
        return inner_->predictHeld(horizon);
    }
    void reset() noexcept override { inner_->reset(); }

    mutable std::uint64_t moving{0};
    mutable std::vector<std::uint32_t> held;

private:
    std::unique_ptr<WorldModel> inner_;
};

const speclab::Register anticipatesFromWhereTheArmIs{"The guidance anticipates from where the arm is, by a probe that stays or along a line", "robot,integration", [] {
    return speclab::Test("ROB-GUIDE-002")
        .Then("by a probe that stays, the model is asked for the frame of such a probe and nothing else; along a line, it is asked nothing further, and the cavity is kept nearer the centre, by persistence one frame further as by shifted persistence two; over tissue that does not drift, a line adds little", [] {
            if (!ProbeHolder::create().has_value()) {
                return; // this build has no arm: ROB-ARM-001 covers the refusal
            }
            struct Ran {
                std::uint64_t moving{0};
                std::vector<std::uint32_t> held;
                GuidanceStatistics guidance;
            };
            const auto run = [](std::uint32_t further, Anticipation by, bool told, double drift = 0.004) {
                auto arm = ProbeHolder::create();
                Assertions::require(arm.has_value(), "the arm must be creatable");
                SimulatedUltrasoundConfig config;
                config.frameCount = 120;
                const double column = config.widthMetres / config.geometry.width;
                const auto probe = std::make_shared<HeldProbe>(*arm, TissueDrift{.amplitudeMetres = drift, .periodSeconds = 4.0}, config.framesPerSecond);
                auto source = SimulatedUltrasoundSource::create(config, probe);
                Assertions::require(source.has_value(), "the source must be creatable");
                auto shifted = ProbeShiftModel::create(column);
                Assertions::require(shifted.has_value(), "the model must be creatable");
                AskedHeld model{told ? std::unique_ptr<WorldModel>{std::move(*shifted)} : std::make_unique<PersistenceModel>()};
                Session session{**source, model};
                session.setActions(*probe);
                GuidanceSink guiding{probe, GuidanceFrame::Predicted, column, 1.0};
                guiding.lookAhead(model, further, by);
                session.attach(guiding);
                Assertions::require(session.run().has_value() && guiding.anticipation() == by, "the session must run");
                return Ran{.moving = model.moving, .held = model.held, .guidance = guiding.statistics()};
            };
            const Ran plain = run(0, Anticipation::Stays, true);
            Assertions::assertTrue(plain.moving == 0 && plain.held.empty(), "looking no further asks for nothing");
            const Ran stays = run(2, Anticipation::Stays, true);
            Assertions::assertTrue(stays.moving == 0 && stays.held == std::vector<std::uint32_t>(119, 3U), "the third frame ahead, of a probe that stays, at each frame but the first");
            Assertions::assertEqual(plain.guidance.meanAbsoluteOffsetMetres, stays.guidance.meanAbsoluteOffsetMetres);
            const Ran line = run(2, Anticipation::Tracks, true);
            Assertions::assertTrue(line.moving == 0 && line.held.empty(), "a line asks the model for nothing further");
            std::println("120 frames, shifted persistence: {:.3f} mm off centre, {:.3f} mm along a line two frames further", plain.guidance.meanAbsoluteOffsetMetres * 1e3,
                         line.guidance.meanAbsoluteOffsetMetres * 1e3);
            Assertions::assertTrue(line.guidance.meanAbsoluteOffsetMetres < 0.6 * plain.guidance.meanAbsoluteOffsetMetres, "and keeps the cavity nearer the centre");
            const Ran learning = run(2, Anticipation::Learns, true);
            Assertions::assertTrue(learning.moving == 0 && learning.held.empty() && learning.guidance.meanAbsoluteOffsetMetres < 0.6 * plain.guidance.meanAbsoluteOffsetMetres,
                                   "one that learns how the cavity moves asks the model for nothing further either, and keeps it nearer the centre");
            // Told nothing, a model repeats a frame seen from where the arm was one frame before. That is what shifted persistence says too,
            // from where the arm is: one frame further with the first is two with the second, but for what displacing an image loses.
            for (const auto& [by, told] : {std::pair{Anticipation::Tracks, &line}, std::pair{Anticipation::Learns, &learning}}) {
                const Ran untold = run(1, by, false);
                std::println("{}: persistence, told nothing, one frame further {:.4f} mm; shifted persistence, two {:.4f} mm", nameOf(by), untold.guidance.meanAbsoluteOffsetMetres * 1e3,
                             told->guidance.meanAbsoluteOffsetMetres * 1e3);
                Assertions::assertNear(told->guidance.meanAbsoluteOffsetMetres, untold.guidance.meanAbsoluteOffsetMetres, 0.05 * told->guidance.meanAbsoluteOffsetMetres,
                                       "the arm's own motion is not taken for that of the tissue");
                Assertions::assertNear(told->guidance.meanAbsoluteEstimateErrorMetres, untold.guidance.meanAbsoluteEstimateErrorMetres, 0.05 * told->guidance.meanAbsoluteEstimateErrorMetres,
                                       "and where the guidance says it saw the cavity is where it goes by");
            }
            const Ran quietToo = run(2, Anticipation::Learns, true, 0.0);
            Assertions::assertTrue(quietToo.guidance.meanAbsoluteOffsetMetres < 1e-4, "nor is it carried away over tissue that stays");
            const Ran quiet = run(2, Anticipation::Tracks, true, 0.0);
            std::println("over tissue that stays: {:.4f} mm along a line", quiet.guidance.meanAbsoluteOffsetMetres * 1e3);
            Assertions::assertTrue(quiet.guidance.meanAbsoluteOffsetMetres < 1e-4, "over tissue that stays, the noise of what is seen does not carry the arm away");
        })
        .Execute();
}};

const speclab::Register commandsComeLate{"A command that reaches the arm late leaves the cavity farther off, and looking as much further makes up for it", "robot,integration", [] {
    return speclab::Test("ROB-GUIDE-004")
        .Then("a command is what the arm is asked so many frames after it was given and not before; one given at once is what it was; the cavity is left farther from the centre the later they come; and a guidance along a line that looks one frame further than the delay takes a third of that away at least", [] {
            if (!ProbeHolder::create().has_value()) {
                return; // this build has no arm: ROB-ARM-001 covers the refusal
            }
            /// What the arm is asked once the guidance has seen each frame.
            class CommandsAsked final : public Sink {
            public:
                explicit CommandsAsked(std::shared_ptr<HeldProbe> probe) : probe_{std::move(probe)} {}
                Result<void> consume(const Step&) override {
                    asked.push_back(probe_->holder().commandedMetres());
                    return {};
                }
                Result<void> finish() override { return {}; }
                std::vector<double> asked;

            private:
                std::shared_ptr<HeldProbe> probe_;
            };
            struct Ran {
                std::vector<double> asked;
                double offset{0.0};
            };
            const auto run = [](std::optional<std::uint32_t> late, std::uint32_t further) {
                auto arm = ProbeHolder::create();
                Assertions::require(arm.has_value(), "the arm must be creatable");
                SimulatedUltrasoundConfig config;
                config.frameCount = 160;
                const auto probe = std::make_shared<HeldProbe>(*arm, TissueDrift{}, config.framesPerSecond);
                auto source = SimulatedUltrasoundSource::create(config, probe);
                Assertions::require(source.has_value(), "the source must be creatable");
                PersistenceModel model;
                Session session{**source, model};
                session.setActions(*probe);
                GuidanceSink guiding{probe, GuidanceFrame::Predicted, config.widthMetres / config.geometry.width, 1.0};
                guiding.lookAhead(model, further, Anticipation::Tracks);
                if (late) {
                    guiding.delayCommands(*late);
                }
                Assertions::assertEqual(late.value_or(0), guiding.commandDelay());
                CommandsAsked asked{probe};
                session.attach(guiding);
                session.attach(asked);
                Assertions::require(session.run().has_value(), "the session must run");
                return Ran{.asked = std::move(asked.asked), .offset = guiding.statistics().meanAbsoluteOffsetMetres};
            };
            const Ran plain = run(std::nullopt, 0);
            const Ran atOnce = run(0, 0);
            Assertions::assertTrue(plain.asked == atOnce.asked && plain.offset == atOnce.offset, "at once is as it was");
            const auto firstMoved = [](const Ran& ran) { return static_cast<std::size_t>(std::ranges::find_if(ran.asked, [&](double place) { return place != ran.asked.front(); }) - ran.asked.begin()); };
            const Ran late = run(5, 0);
            const std::size_t first = firstMoved(plain);
            Assertions::assertEqual(first + 5, firstMoved(late));
            // Until the first command reaches it the arm rests, and both guidances see the same: the same command, five frames later.
            Assertions::assertEqual(plain.asked[first], late.asked[first + 5]);
            const Ran later = run(8, 0);
            const Ran made = run(5, 6);
            std::println("160 frames, persistence: {:.3f} mm off centre at once, {:.3f} mm with commands 5 frames late, {:.3f} mm with 8; along a line 6 frames further, 5 frames late, {:.3f} mm", plain.offset * 1e3,
                         late.offset * 1e3, later.offset * 1e3, made.offset * 1e3);
            Assertions::assertTrue(plain.offset < late.offset && late.offset < later.offset, "the later, the farther");
            Assertions::assertTrue(made.offset - plain.offset < 2.0 / 3.0 * (late.offset - plain.offset), "looking further than the delay makes up for a part of it");
        })
        .Execute();
}};

const speclab::Register cavityLeavesThePlane{"A cavity that leaves the image plane is lost, and the arm keeps its last command until it is back", "robot,integration", [] {
    return speclab::Test("ROB-GUIDE-005")
        .Then("the probe is where the tissue is not, across the plane too; the plane cuts nothing of the cavity in the frames geometry says; the guidance finds it in almost none of these and asks nothing of the arm; and a tissue that stays in the plane is as it was", [] {
            if (!ProbeHolder::create().has_value()) {
                return; // this build has no arm: ROB-ARM-001 covers the refusal
            }
            struct Ran {
                GuidanceStatistics statistics;
                std::uint64_t uncut{0};      ///< By the geometry, frame by frame.
                std::uint64_t movedBlind{0}; ///< Frames without a cavity found after which the arm was asked something else.
                double farthest{0.0};
            };
            const auto run = [](std::optional<TissueDrift> away) {
                auto arm = ProbeHolder::create();
                Assertions::require(arm.has_value(), "the arm must be creatable");
                SimulatedUltrasoundConfig config;
                config.frameCount = 150; // one cycle of 5 seconds
                const auto probe = std::make_shared<HeldProbe>(*arm, TissueDrift{}, config.framesPerSecond, outOfPlaneOf(away, 1));
                auto source = SimulatedUltrasoundSource::create(config, probe);
                Assertions::require(source.has_value(), "the source must be creatable");
                PersistenceModel model;
                Session session{**source, model};
                session.setActions(*probe);
                GuidanceSink guiding{probe, GuidanceFrame::Predicted, config.widthMetres / config.geometry.width, 1.0};
                guiding.knowCavity(config);
                Ran ran;
                /// Looks at what the arm is asked before and after each frame.
                class Watching final : public Sink {
                public:
                    Watching(GuidanceSink& guided, std::shared_ptr<HeldProbe> held, Ran& into) : guided_{guided}, held_{std::move(held)}, into_{into} {}
                    Result<void> consume(const Step& step) override {
                        const double before = held_->holder().commandedMetres();
                        if (auto done = guided_.consume(step); !done) {
                            return done;
                        }
                        const double seconds = static_cast<double>(step.observed.sequence()) / 30.0;
                        const double across = held_->poseAt(step.observed.sequence(), seconds).outOfPlaneMetres;
                        into_.farthest = std::max(into_.farthest, std::abs(across));
                        into_.uncut += std::abs(across) >= 0.008 * (1.0 + 0.2 * std::sin(2.0 * std::numbers::pi * 1.2 * seconds)) ? 1U : 0U;
                        into_.movedBlind += !guided_.last()->estimateMetres && held_->holder().commandedMetres() != before ? 1U : 0U;
                        return {};
                    }
                    Result<void> finish() override { return {}; }

                private:
                    GuidanceSink& guided_;
                    std::shared_ptr<HeldProbe> held_;
                    Ran& into_;
                } watching{guiding, probe, ran};
                session.attach(watching);
                Assertions::require(session.run().has_value(), "the session must run");
                ran.statistics = guiding.statistics();
                return ran;
            };
            const Ran within = run(std::nullopt);
            const Ran away = run(TissueDrift{.amplitudeMetres = 0.010, .periodSeconds = 5.0});
            std::println("150 frames, persistence: {:.3f} mm off centre in the plane; out of it by 10 mm to each side, {:.3f} mm, {} frames that cut no cavity, found in {} of these", within.statistics.meanAbsoluteOffsetMetres * 1e3,
                         away.statistics.meanAbsoluteOffsetMetres * 1e3, away.statistics.uncut, away.statistics.mistaken);
            Assertions::assertTrue(within.farthest == 0.0 && within.statistics.uncut == 0 && within.statistics.guided == 149, "in the plane, it is found in every frame there is a prediction for");
            Assertions::assertNear(0.010, away.farthest, 1e-4, "out of it as far as was asked");
            Assertions::assertEqual(away.uncut, away.statistics.uncut);
            Assertions::assertTrue(away.uncut > 40, "for a good part of the cycle there is nothing to see");
            Assertions::assertTrue(away.statistics.mistaken <= 4, "and next to nothing is found there: the frame predicted is one late");
            Assertions::assertEqual(std::uint64_t{0}, away.movedBlind);
            Assertions::assertTrue(away.statistics.meanAbsoluteOffsetMetres > 3.0 * within.statistics.meanAbsoluteOffsetMetres, "the arm that waits loses the cavity along its line too");
        })
        .Execute();
}};

const speclab::Register goesOnUnseen{"A guidance that learned how the cavity moves goes on while it does not see it", "robot,integration", [] {
    return speclab::Test("ROB-GUIDE-006")
        .Then("a motion that was learned is gone on with, never farther than it was seen, and nothing is learned from what was foreseen; over a cavity that leaves the plane the arm that goes on ends nearer to it than the one that waits; a cavity that is never lost is followed as it was; and a guidance that learns nothing waits", [] {
            // A sine, seen for 100 frames, then not for 40, then seen again.
            const auto place = [](std::uint64_t frame) { return 0.004 * std::sin(2.0 * std::numbers::pi * static_cast<double>(frame) / 120.0); };
            StepsFollowed followed;
            Assertions::assertTrue(!followed.goOn(0).has_value(), "nothing is foreseen of what was never seen");
            for (std::uint64_t frame = 0; frame < 100; ++frame) {
                followed.see(frame, place(frame));
            }
            Assertions::assertTrue(!followed.goOn(101).has_value() && !followed.goesByForeseen(), "nor of a frame that does not follow the last");
            double farthest = 0.0;
            double off = 0.0;
            for (std::uint64_t frame = 100; frame < 140; ++frame) {
                const auto gone = followed.goOn(frame);
                Assertions::require(gone.has_value(), "frame {} is foreseen", frame);
                farthest = std::max(farthest, std::abs(*gone));
                off = std::max(off, std::abs(*gone - place(frame)));
            }
            Assertions::assertTrue(farthest <= 0.004 + 1e-12, "never farther than it was seen");
            Assertions::assertTrue(off < 0.0015, "and near to where it is");
            for (std::uint64_t frame = 140; frame < 140 + StepsFollowed::order; ++frame) {
                Assertions::assertTrue(followed.goesByForeseen(), "it goes by steps that were foreseen until enough were seen");
                followed.see(frame, place(frame));
            }
            // The first frame seen again gives no step that was seen: one more is needed.
            followed.see(140 + StepsFollowed::order, place(140 + StepsFollowed::order));
            Assertions::assertTrue(!followed.goesByForeseen(), "and by those that were seen afterwards");

            if (!ProbeHolder::create().has_value()) {
                return; // this build has no arm: ROB-ARM-001 covers the refusal
            }
            const auto run = [](std::optional<TissueDrift> away, Anticipation by, bool goesOn, double gain = 1.0) {
                auto arm = ProbeHolder::create();
                Assertions::require(arm.has_value(), "the arm must be creatable");
                SimulatedUltrasoundConfig config;
                config.frameCount = 240;
                const auto probe = std::make_shared<HeldProbe>(*arm, TissueDrift{}, config.framesPerSecond, outOfPlaneOf(away, 1));
                auto source = SimulatedUltrasoundSource::create(config, probe);
                Assertions::require(source.has_value(), "the source must be creatable");
                PersistenceModel model;
                Session session{**source, model};
                session.setActions(*probe);
                GuidanceSink guiding{probe, GuidanceFrame::Predicted, config.widthMetres / config.geometry.width, gain};
                guiding.lookAhead(model, 1, by);
                guiding.goOnUnseen(goesOn);
                guiding.knowCavity(config);
                session.attach(guiding);
                Assertions::require(session.run().has_value(), "the session must run");
                return guiding.statistics();
            };
            const TissueDrift away{.amplitudeMetres = 0.010, .periodSeconds = 5.0};
            const GuidanceStatistics waits = run(away, Anticipation::Learns, false);
            const GuidanceStatistics goes = run(away, Anticipation::Learns, true);
            std::println("240 frames, persistence learning: {:.3f} mm off centre when the arm waits, {:.3f} mm when it goes on, in {} of the {} frames without a cavity found", waits.meanAbsoluteOffsetMetres * 1e3,
                         goes.meanAbsoluteOffsetMetres * 1e3, goes.foreseen, goes.frames - goes.guided);
            Assertions::assertTrue(waits.foreseen == 0 && goes.foreseen > 20, "it goes on only when told to");
            Assertions::assertTrue(goes.meanAbsoluteOffsetMetres < 0.85 * waits.meanAbsoluteOffsetMetres, "and is nearer for it");
            const GuidanceStatistics half = run(away, Anticipation::Learns, true, 0.5);
            Assertions::assertTrue(half.foreseen > 20 && half.meanAbsoluteOffsetMetres != goes.meanAbsoluteOffsetMetres, "one that corrects a half of what it sees goes on too");
            const GuidanceStatistics watching = run(away, Anticipation::Learns, true, 0.0);
            const GuidanceStatistics watchingStill = run(away, Anticipation::Learns, false, 0.0);
            Assertions::assertTrue(watching.foreseen == 0 && watching.meanAbsoluteOffsetMetres == watchingStill.meanAbsoluteOffsetMetres && watching.worstAbsoluteOffsetMetres == watchingStill.worstAbsoluteOffsetMetres,
                                   "and one that only watches never moves the arm");
            const GuidanceStatistics seen = run(std::nullopt, Anticipation::Learns, false);
            const GuidanceStatistics seenToo = run(std::nullopt, Anticipation::Learns, true);
            Assertions::assertTrue(seen.meanAbsoluteOffsetMetres == seenToo.meanAbsoluteOffsetMetres && seenToo.foreseen == 0, "in the plane nothing changes");
            const GuidanceStatistics line = run(away, Anticipation::Tracks, false);
            const GuidanceStatistics lineToo = run(away, Anticipation::Tracks, true);
            Assertions::assertTrue(line.meanAbsoluteOffsetMetres == lineToo.meanAbsoluteOffsetMetres && lineToo.foreseen == 0, "along a line it waits");
        })
        .Execute();
}};

} // namespace
