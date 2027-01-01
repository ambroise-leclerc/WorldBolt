// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for worldbolt.app.arm, on a link that answers from a list: no port is opened.

import std;
import speclab;
import worldbolt.core;
import worldbolt.arm;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.arm;
import worldbolt.app.shown;
import worldbolt.app.devices;
import worldbolt.app.armed;
import worldbolt.app.realarm;

namespace {

using namespace worldbolt;
using speclab::core::Assertions;

/// Gives a list of lines for each question, in turn.
class ListedLink final : public ArmLink {
public:
    explicit ListedLink(std::map<ArmQuestion, std::vector<std::string>> answers) : answers_{std::move(answers)} {}
    [[nodiscard]] Result<void> ask(ArmQuestion question) override {
        for (const std::string& line : answers_[question]) {
            pending_.push_back(line);
        }
        return {};
    }
    [[nodiscard]] Result<std::optional<std::string>> line(std::chrono::milliseconds) override {
        if (pending_.empty()) {
            return std::nullopt;
        }
        std::string next = pending_.front();
        pending_.pop_front();
        return next;
    }

    [[nodiscard]] bool midLine() const noexcept override { return false; }

private:
    std::map<ArmQuestion, std::vector<std::string>> answers_;
    std::deque<std::string> pending_;
};

const speclab::Register theReport{"What an arm said is printed with everything that was sent, and its moves are said not to be sent", "app,unit", [] {
    return speclab::Test("APP-ARM-001")
        .Then("the text says that the arm is real and not moved, gives each answer and each line, and marks each move of the dry run as not sent", [] {
            const std::map<ArmQuestion, std::vector<std::string>> answers{{ArmQuestion::Position, {"X:0.00 Y:300.00 Z:0.00 E:0.00", "DEXARM Theta A:1 B:2 C:3", "ok"}},
                                                                         {ArmQuestion::Firmware, {"V9.9", "ok"}},
                                                                         {ArmQuestion::Hardware, {"V8.8", "ok"}},
                                                                         {ArmQuestion::Module, {"PEN", "ok"}},
                                                                         {ArmQuestion::Sensors, {"X:0.03 Y:300.04 Z:0.00", "ok"}}};
            const auto read = app::armReport("/dev/imitated", ArmReader{std::make_shared<ListedLink>(answers), std::chrono::milliseconds{0}}, ArmPlace{0.0, 308.0, 0.0});
            Assertions::require(!read.stopped, "nothing stops it: {}", read.stopped ? read.stopped->message : "");
            for (const std::string_view said : {"/dev/imitated, a real one, read and not moved", "X0.00 Y300.00 Z0.00 mm, as it says", "firmware    V9.9", "hardware    V8.8", "module      PEN: what it was set to, and not what is mounted. Look at it", "sent        M114", "sensors     X0.03 Y300.04 Z0.00 mm, 0.05 mm from where it says it is", "sent        M895",
                                                "DEXARM Theta A:1 B:2 C:3", "nothing below is sent", "not sent    G1 X0.00 Y304.00 Z0.00 F300\n", "not sent    G1 X0.00 Y308.00 Z0.00 F300\n"}) {
                Assertions::require(read.text.contains(said), "'{}' is said in:\n{}", said, read.text);
            }
            Assertions::assertTrue(!read.text.contains("sent        G"), "no move is among what was sent");

            const auto amiss = app::armReport("/dev/imitated", ArmReader{std::make_shared<ListedLink>(std::map<ArmQuestion, std::vector<std::string>>{{ArmQuestion::Position, {"hello", "ok"}}}), std::chrono::milliseconds{0}}, ArmPlace{0.0, 308.0, 0.0});
            Assertions::assertTrue(amiss.stopped.has_value() && amiss.text.contains("stopped") && amiss.text.contains("hello") && !read.text.contains("no whole answer") && !amiss.text.contains("G1"), "what is not the arm is said to be, with what it answered, and no move is given for it");
        })
        .Then("an arm that does not know where its sensors are, or says it otherwise, has answered the rest, and no move is shown for it", [] {
            for (const std::string_view said : {"echo:Unknown command: \"M895\"", "here"}) {
                const auto read = app::armReport("/dev/imitated", ArmReader{std::make_shared<ListedLink>(std::map<ArmQuestion, std::vector<std::string>>{{ArmQuestion::Position, {"X:0.00 Y:300.00 Z:0.00 E:0.00", "DEXARM", "ok"}},
                                                                                                                                                     {ArmQuestion::Firmware, {"V9.9", "ok"}},
                                                                                                                                                     {ArmQuestion::Hardware, {"V8.8", "ok"}},
                                                                                                                                                     {ArmQuestion::Module, {"PEN", "ok"}},
                                                                                                                                                     {ArmQuestion::Sensors, {std::string{said}, "ok"}}}), std::chrono::milliseconds{0}}, ArmPlace{0.0, 308.0, 0.0});
                Assertions::require(read.stopped && read.text.contains("module      PEN") && read.text.contains(said) && !read.text.contains("sensors     ") && !read.text.contains("G1"), "'{}' in:\n{}", said, read.text);
            }
        })
        .Then("a place is three numbers, and anything else is refused", [] {
            Assertions::assertTrue(app::armPlaceNamed("0,310.5,-5").value_or(ArmPlace{}) == ArmPlace{0.0, 310.5, -5.0}, "it is read");
            for (const std::string_view wrong : {"", "0", "0,1", "0,1,", "0,1,2,3", "0,1,2 ", "a,1,2", "0,,2", "nan,1,2", "inf,1,2"}) {
                Assertions::require(!app::armPlaceNamed(wrong).has_value(), "'{}' is not a place", wrong);
            }
        })
        .Execute();
}};

/// What an arm said, at a place, with the sentences of its answers.
app::ArmRead readAt(ArmPlace place) {
    return {.place = place, .firmware = "V9.9", .hardware = "V8.8", .module = "PEN", .exchanges = {{.sent = "", .received = {"wait"}}, {.sent = "M114", .received = {"X:0", "ok"}, .answered = true}}};
}

const speclab::Register theView{"The view of a real arm shows where it says it is, and moves that are not sent, on one scale", "app,unit", [] {
    return speclab::Test("APP-ARM-002")
        .Then("the place is drawn from above and from the side where its millimetres put it against the box; the moves are hollow and said not to be sent; the lines hold everything that was sent and received", [] {
            const app::Area where{10.0F, 20.0F, 620.0F, 380.0F};
            const app::RealArmShown arm{.port = "/dev/imitated", .toward = ArmPlace{0.0, 308.0, 0.0}, .readings = 1, .last = readAt({0.0, 300.0, 0.0}), .secondsAgo = 3.4};
            const app::DeviceDrawing drawn = app::drawRealArm(where, arm);
            std::vector<compute::VulkanBackend::Shape> tips;
            std::vector<compute::VulkanBackend::Shape> hollow;
            std::vector<compute::VulkanBackend::Shape> boxes;
            for (const auto& shape : drawn.shapes) {
                Assertions::require(std::min(shape.x0, shape.x1) >= where.x && std::max(shape.x0, shape.x1) <= where.x + where.width && std::min(shape.y0, shape.y1) >= where.y && std::max(shape.y0, shape.y1) <= where.y + where.height, "nothing leaves the view");
                if (shape.colour == app::DeviceColours::tip) {
                    tips.push_back(shape);
                } else if (shape.colour == app::DeviceColours::commanded) {
                    hollow.push_back(shape);
                } else if (shape.colour == app::DeviceColours::line) {
                    boxes.push_back(shape);
                }
            }
            Assertions::require(tips.size() == 2 && boxes.size() == 2 && hollow.size() == 4, "a place and a box in each view, and two moves in each");
            Assertions::assertTrue(std::ranges::all_of(hollow, [](const auto& shape) { return shape.outline > 0.0F; }), "a move that is not sent is hollow");
            // From above, the place is the middle of a box of 60 mm; the last move is 8 mm in front of it, on the same scale.
            const auto middleX = [](const auto& shape) { return 0.5F * (shape.x0 + shape.x1); };
            const auto middleY = [](const auto& shape) { return 0.5F * (shape.y0 + shape.y1); };
            const float millimetre = (boxes[0].x1 - boxes[0].x0) / 60.0F;
            Assertions::assertTrue(std::abs(middleX(tips[0]) - middleX(boxes[0])) < 0.01F && std::abs(middleY(tips[0]) - middleY(boxes[0])) < 0.01F, "it is in the middle of the box from above");
            Assertions::assertTrue(std::abs(middleY(tips[1]) - boxes[1].y1) < 0.01F && std::abs(middleX(tips[1]) - middleX(boxes[1])) < 0.01F && std::abs((boxes[1].x1 - boxes[1].x0) - 60.0F * millimetre) < 0.01F, "and at the foot of it from the side, on the same scale");
            Assertions::assertTrue(std::abs((middleY(tips[0]) - middleY(hollow[2])) - 8.0F * millimetre) < 0.01F, "the last move is 8 mm in front");
            const auto says = [](const app::DeviceDrawing& drawing, std::string_view label, std::string_view part) {
                return std::ranges::any_of(drawing.rows, [&](const auto& line) { return line.first == label && line.second.contains(part); });
            };
            const auto told = [](const app::DeviceDrawing& drawing, std::string_view part) { return std::ranges::any_of(drawing.captions, [&](const app::Caption& caption) { return caption.text.contains(part); }); };
            Assertions::assertTrue(told(drawn, "a real arm at /dev/imitated: read, not moved, not armed") && told(drawn, "where it said it was, 3 s ago") && told(drawn, "moves that are not sent"), "its words say what it is, when it was read, and what is not sent");
            Assertions::assertTrue(says(drawn, "Arm", "a real one. It is read and not moved") && says(drawn, "Module", "PEN: what it was set to, and not what is mounted") && says(drawn, "Dry run", "2 moves, none of which is sent") && says(drawn, "Not sent", "G1 X0.00 Y308.00") &&
                                       says(drawn, "Heard", "wait") && says(drawn, "Sent", "M114, answered in 0 ms: X:0 / ok") && says(drawn, "Box", "in the box") && !says(drawn, "Sent", "G"),
                                   "and its lines everything that was sent, and nothing else");

            // Wherever it says it is, it stays in the view: that of the arm that was read is under the box.
            const app::DeviceDrawing out = app::drawRealArm(where, {.port = "p", .toward = ArmPlace{0.0, 308.0, 0.0}, .readings = 1, .last = readAt({35.09, 291.83, -19.24})});
            Assertions::assertTrue(std::ranges::all_of(out.shapes, [&](const auto& shape) { return std::min(shape.x0, shape.x1) >= where.x && std::max(shape.y0, shape.y1) <= where.y + where.height; }), "it is drawn");
            Assertions::assertTrue(told(out, "out of the box") && says(out, "Dry run", "refused") && !says(out, "Not sent", "G1") && std::ranges::none_of(out.shapes, [](const auto& shape) { return shape.colour == app::DeviceColours::commanded; }), "it is said to be out of the box, and no move is shown");
        })
        .Then("a reading that was stopped, or that is not over, draws no place it does not have, and says so", [] {
            const app::Area where{0.0F, 0.0F, 620.0F, 380.0F};
            app::ArmRead amiss{.exchanges = {{.sent = "M114", .received = {"hello"}, .whole = false}}};
            amiss.stopped = Error{ErrorCode::Io, "the port is gone"};
            const auto stopped = app::drawRealArm(where, {.port = "p", .readings = 1, .last = amiss});
            Assertions::assertTrue(stopped.shapes.size() == 1 && stopped.captions.front().text.contains("was stopped: its lines say why") && stopped.rows[2].second.contains("the port is gone. Nothing more was sent to it") && stopped.rows.back().second == "M114, in part or not at all", "the reason is said and nothing is drawn");
            // What was sent whole and was not answered to its end is not said to be answered.
            for (const auto& [lines, part] : {std::pair{std::vector<std::string>{"Error:hot"}, "M2010, no whole answer in 0 ms: Error:hot"}, std::pair{std::vector<std::string>{}, "M2010, no whole answer in 0 ms: nothing came"}}) {
                app::ArmRead cut{.exchanges = {{.sent = "M2010", .received = lines}}};
                cut.stopped = Error{ErrorCode::Io, "it stopped"};
                Assertions::assertEqual(std::string{part}, app::drawRealArm(where, {.port = "p", .readings = 1, .last = cut}).rows.back().second);
            }
            const auto first = app::drawRealArm(where, {.port = "p", .reading = true});
            Assertions::assertTrue(first.shapes.size() == 1 && first.captions.front().text.contains("it is being asked where it is") && first.rows.size() == 2, "before its first answer, nothing is known");
            const auto small = app::drawRealArm({0.0F, 0.0F, 200.0F, 100.0F}, {.port = "p", .readings = 1, .last = readAt({0.0, 300.0, 0.0})});
            Assertions::assertTrue(small.shapes.size() == 1 && small.captions.front().text.contains("a real arm, read and not moved") && small.captions.front().text.contains("enlarge it"), "too small, it says so, and what it is");
        })
        .Execute();
}};

/// An arm that says where it is at once, and takes its time for the rest.
class SlowLink final : public ArmLink {
public:
    static constexpr std::chrono::milliseconds each{100};
    [[nodiscard]] Result<void> ask(ArmQuestion question) override {
        if (question != ArmQuestion::Position) {
            std::this_thread::sleep_for(each);
        }
        lines_ = question == ArmQuestion::Position ? std::deque<std::string>{"X:1.00 Y:300.00 Z:0.00 E:0.00", "DEXARM", "ok"} : question == ArmQuestion::Sensors ? std::deque<std::string>{"X:1.00 Y:300.00 Z:0.00", "ok"} : std::deque<std::string>{"V", "ok"};
        return {};
    }
    [[nodiscard]] Result<std::optional<std::string>> line(std::chrono::milliseconds) override {
        if (lines_.empty()) {
            return std::nullopt;
        }
        std::string next = lines_.front();
        lines_.pop_front();
        return next;
    }
    [[nodiscard]] bool midLine() const noexcept override { return false; }

private:
    std::deque<std::string> lines_;
};

const speclab::Register oneAtATime{"A real arm is asked once at a time, by whoever does not wait for it", "app,unit", [] {
    return speclab::Test("APP-ARM-003")
        .Then("the age of a place is counted from when the arm was asked for it, and not from the end of its other answers", [] {
            app::RealArm arm{"/dev/imitated", std::nullopt, []() -> Result<ArmReader> { return ArmReader{std::make_shared<SlowLink>(), std::chrono::milliseconds{0}}; }};
            Assertions::require(arm.read(), "it is asked");
            for (int i = 0; i < 10000 && arm.shown().reading; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds{1});
            }
            const auto shown = arm.shown();
            Assertions::require(shown.last && shown.last->place && !shown.last->stopped, "it answered");
            Assertions::assertTrue(shown.secondsAgo >= std::chrono::duration<double>(4 * SlowLink::each).count(), "the four answers that follow the place are in its age");
        })
        .Then("asking again while it is being asked does nothing; what was read stays shown until the next is over; an arm whose port does not open is said not to have", [] {
            std::atomic<int> opened{0};
            std::binary_semaphore go{0};
            app::RealArm arm{"/dev/imitated", std::nullopt, [&]() -> Result<ArmReader> {
                                 go.acquire();
                                 if (++opened == 2) {
                                     return fail(ErrorCode::Io, "it was unplugged");
                                 }
                                 return ArmReader{std::make_shared<ListedLink>(std::map<ArmQuestion, std::vector<std::string>>{{ArmQuestion::Position, {"X:1.00 Y:300.00 Z:0.00 E:0.00", "DEXARM", "ok"}},
                                                                                                                              {ArmQuestion::Firmware, {"V9.9", "ok"}},
                                                                                                                              {ArmQuestion::Hardware, {"V8.8", "ok"}},
                                                                                                                              {ArmQuestion::Module, {"PEN", "ok"}},
                                                                                                                              {ArmQuestion::Sensors, {"X:1.00 Y:300.00 Z:0.00", "ok"}}}),
                                                  std::chrono::milliseconds{0}};
                             }};
            const auto over = [&](std::uint64_t readings) {
                for (const auto end = std::chrono::steady_clock::now() + std::chrono::seconds{10}; std::chrono::steady_clock::now() < end;) {
                    if (const auto shown = arm.shown(); !shown.reading && shown.readings == readings) {
                        return shown;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds{1});
                }
                Assertions::require(false, "a reading ends");
                return arm.shown();
            };
            Assertions::assertTrue(!arm.shown().reading && !arm.shown().last, "nothing is asked before it is asked for");
            Assertions::require(arm.read() && !arm.read() && arm.shown().reading, "it is asked once");
            go.release();
            const auto first = over(1);
            Assertions::assertTrue(first.last && first.last->place == ArmPlace{1.0, 300.0, 0.0} && first.last->module == "PEN" && !first.last->stopped && opened == 1, "what it said is kept");
            Assertions::require(arm.read(), "and it is asked again");
            Assertions::assertTrue(arm.shown().last && arm.shown().last->place.has_value(), "what it said stays shown meanwhile");
            go.release();
            const auto second = over(2);
            Assertions::assertTrue(second.secondsAgo < 5.0, "its age is that of its end, since it said no place");
            Assertions::assertTrue(second.last && !second.last->place && second.last->stopped && second.last->stopped->message == "it was unplugged", "and is not kept for a reading that failed");
        })
        .Execute();
}};

const speclab::Register oneStepAtATime{"The screen of a real arm says what to do now, one step at a time, and why it is not armed", "app,unit", [] {
    return speclab::Test("APP-ARM-006")
        .Then("a reading that would not let it be armed keeps it at its first step, with what to do; a good one asks what the person sees, then offers to arm; armed, only moves are offered, each under the end it leads to; nothing is offered while it moves", [] {
            const auto read = [](ArmPlace place, ArmPlace sensed, std::string module) {
                app::RealArmShown shown{.port = "/dev/imitated", .readings = 1, .last = app::ArmRead{}, .armed = app::ArmedShown{}};
                shown.last->place = place;
                shown.last->sensed = sensed;
                shown.last->module = std::move(module);
                return shown;
            };
            const auto offered = [](const app::ArmBench& bench, std::string_view id) {
                const auto found = std::ranges::find(bench.controls, id, &app::ArmBenchControl::id);
                return found != bench.controls.end() && found->enabled;
            };
            const ArmPlace good{8.28, 299.82, 16.96};
            const std::string pen = "The current module is PEN";
            struct Amiss {
                app::RealArmShown arm;
                std::string_view said;
            };
            app::RealArmShown failed = read(good, good, pen);
            failed.last->stopped = Error{ErrorCode::Io, "the port is gone"};
            app::RealArmShown never = read(good, good, pen);
            never.last.reset();
            for (const auto& [arm, said] : {Amiss{never, "Read where the arm is"}, Amiss{failed, "the port is gone"}, Amiss{read({8.67, 297.25, -4.98}, {8.22, 297.65, -4.42}, pen), "out of the box"},
                                            Amiss{read({8.0, 300.0, 0.2}, {8.0, 300.0, -0.2}, pen), "out of the box"}, Amiss{read(good, {8.28, 301.02, 16.96}, pen), "1.20 mm from where it says"},
                                            Amiss{read(good, good, "The current module is LASER"), "another module"}}) {
                app::RealArmShown said3 = arm;
                said3.armed->declared = app::ArmDeclared::with(app::ArmTool::PenHolder);
                const app::ArmBench bench = app::armBench(said3, false, false);
                Assertions::require(bench.step == 0 && bench.told.contains(said) && offered(bench, "realarm:read") && !offered(bench, "realarm:arm") && !bench.live && bench.state == "Not armed", "'{}' in '{}'", said, bench.told);
            }
            app::RealArmShown arm = read(good, {8.28, 300.0, 17.12}, pen);
            app::ArmBench bench = app::armBench(arm, false, false);
            Assertions::require(bench.step == 1 && !offered(bench, "realarm:arm") && std::ranges::count(bench.controls, "check", &app::ArmBenchControl::place) == 1, "what is on it is chosen first, and nothing else");
            arm.armed->declared = app::ArmDeclared::with(app::ArmTool::PenHolder);
            Assertions::require(app::armBench(arm, false, false).step == 2 && offered(app::armBench(arm, false, false), "realarm:arm"), "then it is offered to arm it");
            Assertions::assertTrue(!offered(app::armBench(arm, true, false), "realarm:arm") && app::armBench(arm, false, true).told.contains("--frames 0"), "not while the session is paused or over");
            arm.reading = true;
            Assertions::assertTrue(!offered(app::armBench(arm, false, false), "realarm:read"), "nor is it read twice at once");
            arm.reading = false;

            arm.armed->is = app::ArmedIs::Armed;
            arm.armed->place = good;
            bench = app::armBench(arm, false, false);
            Assertions::require(bench.live && bench.step == 3 && bench.controls.size() == 6 && std::ranges::all_of(bench.controls, [](const app::ArmBenchControl& control) { return control.enabled && control.id == "realarm:go:" + control.place; }), "armed: its moves, and nothing else");
            const auto up = std::ranges::find(bench.controls, std::string{"up"}, &app::ArmBenchControl::place);
            const auto back = std::ranges::find(bench.controls, std::string{"back"}, &app::ArmBenchControl::place);
            Assertions::assertTrue(up->label == "Up\nto Z20.96" && back->label == "Towards\nto Y295.82" && bench.each == "4 mm\neach" && bench.way.empty(), up->label + " / " + back->label);
            arm.armed->is = app::ArmedIs::Moving;
            arm.armed->toward = ArmPlace{8.28, 299.82, 20.96};
            bench = app::armBench(arm, false, false);
            Assertions::assertTrue(std::ranges::none_of(bench.controls, &app::ArmBenchControl::enabled) && bench.told.contains("It takes about 1 s: look at the arm") && bench.told.contains("If it goes elsewhere, goes on or makes a noise, cut its power"), "one move at a time");
            Assertions::assertTrue(bench.way.empty(), "how far it is of a move whose start is not known is not said");
            arm.armed->from = ArmPlace{8.28, 299.82, 16.96};
            const auto made = [&](ArmPlace at) {
                arm.armed->place = at;
                return app::armBench(arm, false, false);
            };
            bench = made({8.28, 299.82, 17.96});
            Assertions::require(bench.way == "Up" && bench.made == "1.0 mm made, 4.0 asked" && bench.place.contains("up to 2 mm off its target") && std::abs(bench.part - 0.25) < 1e-9 && bench.axes.size() == 3 && bench.axes.back().second == "17.96", "{} {} {}", bench.way, bench.made, bench.part);
            Assertions::assertTrue(made({12.28, 299.82, 16.96}).part == 0.0 && made({8.28, 299.82, 15.0}).part == 0.0 && made({8.28, 299.82, 25.0}).part == 1.0, "an arm that goes aside or back has made none of its way, and none is made twice");
            Assertions::assertTrue(made({8.28, 299.80, 20.71}).live && app::armBench(arm, false, false).step == 3 && app::armBench(arm, false, false).state == "Armed, moving", "how full the bar is does not say that a move is over");
            // Its drawing: where it is and where it is sent, at the scale of the lines.
            using Shape = compute::VulkanBackend::Shape;
            arm.armed->place = ArmPlace{8.28, 299.82, 16.96};
            constexpr app::Area where{0.0F, 0.0F, 820.0F, 480.0F};
            const auto drawing = app::drawArmBench(where, arm);
            const auto centres = [&](float radius) {
                std::vector<std::pair<float, float>> found;
                for (const Shape& shape : drawing.shapes) {
                    if (shape.kind == Shape::Kind::Box && shape.radius == radius) {
                        found.emplace_back(0.5F * (shape.x0 + shape.x1), 0.5F * (shape.y0 + shape.y1));
                    }
                }
                return found;
            };
            const auto at = centres(6.0F);
            const auto sent = centres(11.0F);
            const float perMillimetre = 0.5F * (820.0F - 96.0F) / 60.0F;
            Assertions::require(at.size() == 2 && sent.size() == 2, "both are drawn in both views: {} {}", at.size(), sent.size());
            Assertions::assertTrue(std::abs(sent[0].first - at[0].first) < 0.01F && std::abs(sent[0].second - at[0].second) < 0.01F && std::abs(at[1].second - sent[1].second - 4.0F * perMillimetre) < 0.01F, "a move up is seen from the side only, 4 mm above");
            const auto says = [](const app::DeviceDrawing& drawn, std::string_view part) { return std::ranges::any_of(drawn.captions, [&](const app::Caption& caption) { return caption.text.contains(part); }); };
            Assertions::assertTrue(says(drawing, "sent to Z 20.96") && says(drawing, "a sketch, not a measure") && says(drawing, "whose height it does not know"), "where it is sent is said, and what is not a measure");
            app::RealArmShown away{.port = "p", .last = readAt({8.66, 297.19, -92.87})};
            const auto far = app::drawArmBench(where, away);
            Assertions::assertTrue(says(far, "out of the box") && std::ranges::all_of(far.shapes, [&](const Shape& shape) { return std::min(shape.x0, shape.x1) >= 0.0F && std::max(shape.x0, shape.x1) <= where.width && std::min(shape.y0, shape.y1) >= 0.0F && std::max(shape.y0, shape.y1) <= where.height; }), "one that is far out of the box is still drawn, with the box");
            away.last.reset();
            Assertions::assertTrue(says(app::drawArmBench(where, away), "Where it is: not read") && says(app::drawArmBench({0.0F, 0.0F, 300.0F, 200.0F}, away), "enlarge the window"), "with no place none is drawn, and too small it says so");
            Assertions::assertTrue(app::armBench(away, false, false).axes.empty(), "nor is a figure shown");
            arm.armed = app::ArmedShown{.stopped = "it does not answer", .cutPower = true, .runs = 1};
            bench = app::armBench(arm, false, false);
            Assertions::assertTrue(bench.alert && bench.state == "CUT ITS POWER" && bench.told.starts_with("Cut the power") && std::ranges::none_of(bench.controls, &app::ArmBenchControl::enabled), "a stop that is not known leaves nothing to press but the band that says it");
        })
        .Execute();
}};

} // namespace
