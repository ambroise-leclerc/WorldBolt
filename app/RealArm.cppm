// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.realarm
// Role: a real arm in the window of a session (ADR-025, points 19 and 20). It is read beside the
//       session, on a thread of its own, once when the window opens and again each time a person
//       asks: its port is opened, the questions of the list are asked, and its port is closed. Its
//       view shows where it says it is, seen from above and from the side, the box its first moves
//       will have to stay in, and the moves that would lead to a place, which are not sent.
//
// Nothing here moves an arm: what reaches it is what `ArmReader` asks. When a program that moves it was named, the
// view also shows what that program says of it (`worldbolt.app.armed`), and it is not read while that program has its port.
// The view is never that of the simulated arm (`worldbolt.app.devices`), and says at its head that this one is real.

export module worldbolt.app.realarm;

import std;
import worldbolt.core;
import worldbolt.arm;
import worldbolt.compute.vulkan.backend;
import worldbolt.app.arm;
import worldbolt.app.armed;
import worldbolt.app.shown;
import worldbolt.app.devices;

export namespace worldbolt::app {

/// A real arm as the window shows it.
struct RealArmShown {
    std::string port;
    std::optional<ArmPlace> toward{}; ///< Where its moves would lead, when it was asked on the command line.
    bool reading{false};              ///< It is being asked now: what follows is of the reading before.
    std::uint64_t readings{0};        ///< Those that are over, whether they went to their end or not.
    std::optional<ArmRead> last{};    ///< What the last one that is over gave.
    double secondsAgo{0.0};           ///< Since it was asked where it is, or since the reading was over when it did not say.
    std::optional<ArmedShown> armed{}; ///< What the program that moves it says, when one was named.

    [[nodiscard]] bool live() const noexcept { return armed && armed->live(); }
};

/// Reads a real arm when it is asked, and keeps what the last reading gave. The one who asks does not wait.
class RealArm {
public:
    /// Opens the way to the arm for one reading, which closes it.
    using Opens = std::function<Result<ArmReader>()>;

    /// `armed` is what moves it, or nothing: it then cannot be armed.
    RealArm(std::string port, std::optional<ArmPlace> toward, Opens opens, ArmedArm* armed = nullptr) : opens_{std::move(opens)}, armed_{armed} {
        shown_.port = std::move(port);
        shown_.toward = toward;
    }
    RealArm(const RealArm&) = delete;
    RealArm& operator=(const RealArm&) = delete;
    /// A reading that runs ends first: each of its waits is bounded.
    ~RealArm() = default;

    [[nodiscard]] ArmedArm* moves() const noexcept { return armed_; }

    /// Arms it, by the program that moves it. Not while it is read: its port is for one alone.
    [[nodiscard]] Result<void> arm() {
        const std::lock_guard asking{asking_};
        if (armed_ == nullptr) {
            return fail(ErrorCode::InvalidArgument, "no program that moves the arm was named: it cannot be armed");
        }
        if (shown().reading) {
            return fail(ErrorCode::InvalidArgument, "the real arm is being read: it is armed after that");
        }
        auto armed = armed_->arm();
        if (armed) {
            const std::lock_guard lock{mutex_};
            shown_.last.reset(); // where it was before it was armed says nothing of where it is after
        }
        return armed;
    }

    /// Starts a reading. False when one runs, or when it is armed: the arm is not asked twice at once.
    bool read() {
        const std::lock_guard asking{asking_};
        if (armed_ != nullptr && armed_->shown().live()) {
            return false;
        }
        {
            const std::lock_guard lock{mutex_};
            if (shown_.reading) {
                return false;
            }
            shown_.reading = true;
        }
        thread_ = std::jthread{[this] {
            ArmRead gave;
            if (auto reader = opens_(); reader) {
                gave = readOf(*std::move(reader));
            } else {
                gave.stopped = reader.error();
            }
            const std::lock_guard lock{mutex_};
            since_ = gave.place ? gave.placeAsked : std::chrono::steady_clock::now();
            shown_.last = std::move(gave);
            ++shown_.readings;
            shown_.reading = false;
        }};
        return true;
    }

    [[nodiscard]] RealArmShown shown() const {
        const std::lock_guard lock{mutex_};
        RealArmShown now = shown_;
        if (armed_ != nullptr) {
            now.armed = armed_->shown();
        }
        if (now.last) {
            now.secondsAgo = std::chrono::duration<double>(std::chrono::steady_clock::now() - since_).count();
        }
        return now;
    }

private:
    Opens opens_;
    ArmedArm* armed_;
    std::mutex asking_;
    mutable std::mutex mutex_;
    RealArmShown shown_;                          ///< Under the mutex.
    std::chrono::steady_clock::time_point since_{}; ///< What the age of the last reading is counted from. Under the mutex.
    std::jthread thread_;                         ///< Last: it is joined before what it uses goes.
};

/// "3 s ago", "2 min ago"
[[nodiscard]] std::string agoInWords(double seconds) { return seconds < 120.0 ? std::format("{:.0f} s ago", std::floor(seconds)) : std::format("{:.0f} min ago", std::floor(seconds / 60.0)); }

/// The lines of a real arm: what it said, when, and everything that was sent to it.
[[nodiscard]] std::vector<std::pair<std::string, std::string>> realArmRows(const RealArmShown& arm) {
    std::vector<std::pair<std::string, std::string>> rows;
    if (!arm.armed) {
        rows.emplace_back("Arm", std::format("at {}: a real one. It is read and not moved, and it is not armed: this program has no command that moves it", arm.port));
    } else {
        const ArmedShown& armed = *arm.armed;
        rows.emplace_back("Arm", std::format("at {}: a real one, {}. What moves it is another program, which holds the limits; this one asks it", arm.port, armedInWords(armed.is)));
        if (armed.live()) {
            rows.emplace_back("Place", armed.place ? std::format("X{:.2f} Y{:.2f} Z{:.2f} mm, as its sensors last said", armed.place->x, armed.place->y, armed.place->z) : std::string{"not said yet"});
            if (armed.toward) {
                rows.emplace_back("Going to", std::format("X{:.2f} Y{:.2f} Z{:.2f}, sent with F10: 10 mm a minute, as was measured on the bench (ADR-026)", armed.toward->x, armed.toward->y, armed.toward->z));
            }
        }
        if (!armed.last.empty()) {
            rows.emplace_back("Last move", armed.last);
        }
        if (!armed.live() && armed.runs != 0) {
            rows.emplace_back("Stopped", armed.stopped + (armed.cutPower ? ". CUT ITS POWER: that it stopped is not known" : ""));
        }
        rows.emplace_back("Kept in", armed.record + ": everything that is sent, received, refused or asked, with its time");
        if (armed.live()) {
            return rows; // what a reading gave before is of no use while it moves
        }
    }
    if (!arm.last) {
        rows.emplace_back("Read", arm.reading ? "it is being asked" : arm.armed && arm.armed->runs != 0 ? "not since it was armed: where it is now is not known" : "not yet");
        return rows;
    }
    const ArmRead& read = *arm.last;
    rows.emplace_back("Read", std::format("{}{}; its port is closed between two readings, and where it went since is not known", agoInWords(arm.secondsAgo), arm.reading ? ", and it is being asked again" : ""));
    if (read.stopped) {
        rows.emplace_back("Stopped", std::format("{}. Nothing more was sent to it", read.stopped->message));
    }
    if (read.place) {
        rows.emplace_back("Place", std::format("X{:.2f} Y{:.2f} Z{:.2f} mm, as it says: it may not know before it went to its origin", read.place->x, read.place->y, read.place->z));
    }
    if (read.sensed) {
        rows.emplace_back("Sensors", sensedInWords(*read.sensed, *read.place));
    }
    if (!read.firmware.empty()) {
        rows.emplace_back("Firmware", read.firmware);
    }
    if (!read.hardware.empty()) {
        rows.emplace_back("Hardware", read.hardware);
    }
    if (!read.module.empty()) {
        rows.emplace_back("Module", read.module + ": what it was set to, and not what is mounted. Look at it");
    }
    if (read.place) {
        rows.emplace_back("Box", std::format("{} the box of its first moves: {:.0f} mm to each side of X{:.0f} Y{:.0f}, and from Z{:.0f} to Z{:.0f}", ArmLimits::holds(*read.place) ? "in" : "out of", ArmLimits::sideMillimetres,
                                             ArmLimits::origin.x, ArmLimits::origin.y, ArmLimits::origin.z, ArmLimits::origin.z + ArmLimits::sideMillimetres));
    }
    if (arm.toward && read.place && !read.stopped) {
        const std::string to = std::format("X{:.2f} Y{:.2f} Z{:.2f}", arm.toward->x, arm.toward->y, arm.toward->z);
        if (const auto moves = movesToward(*read.place, *arm.toward); !moves) {
            rows.emplace_back("Dry run", std::format("to {}: refused: {}", to, moves.error().message));
        } else {
            rows.emplace_back("Dry run", moves->empty() ? std::format("to {}: it is there, no move", to) : std::format("to {}: {} moves, none of which is sent", to, moves->size()));
            for (const MoveShown& move : *moves) {
                rows.emplace_back("Not sent", move.words);
            }
        }
    }
    for (const ArmExchange& exchange : read.exchanges) {
        std::string lines;
        for (const std::string& line : exchange.received) {
            lines += (lines.empty() ? "" : " / ") + line;
        }
        if (exchange.sent.empty()) {
            if (!lines.empty()) {
                rows.emplace_back("Heard", "unasked: " + lines);
            }
        } else {
            rows.emplace_back("Sent", !exchange.whole ? std::format("{}, in part or not at all", exchange.sent)
                                                      : std::format("{}, {} {:.0f} ms: {}", exchange.sent, exchange.answered ? "answered in" : "no whole answer in", std::chrono::duration<double, std::milli>(exchange.took).count(),
                                                                    lines.empty() ? "nothing came" : lines));
        }
    }
    return rows;
}

/// What can be pressed or ticked on the screen of a real arm, and where it is on it.
struct ArmBenchControl {
    std::string id;
    std::string place; ///< "main", "check", "again", "leave", or the name of a move: up, down, away, back, plus, minus.
    std::string label; ///< Its second line, after a line feed, says more.
    bool enabled{false};
    bool check{false}; ///< It is ticked, and not pressed.
    bool ticked{false};
};

/// The screen from which a real arm is armed and moved: one step at a time, and what to do now.
struct ArmBench {
    static constexpr std::array<std::string_view, 4> steps{"Read", "Check", "Arm", "Move"};
    std::size_t step{0};
    std::string state; ///< "NOT ARMED"
    bool live{false};  ///< It is armed, or being stopped.
    bool alert{false}; ///< Its power has to be cut.
    std::string told;  ///< What to do now, or what goes on.
    std::string place; ///< Where the arm is, and since when that is known.
    std::vector<ArmBenchControl> controls;
};

/// Why what was read of an arm does not let it be armed, and what to do; nothing when it does. The program that moves it looks at all of it
/// again, and at more, when it is armed (ADR-026, point 5): this only says it before.
[[nodiscard]] std::optional<std::string> readingAmiss(const ArmRead& read) {
    constexpr double near = 1.0; // as the program that moves it has it
    if (read.stopped || !read.place || !read.sensed) {
        return std::format("The reading was stopped: {}. Look at its power and at its cable, wait a few seconds, and read it again.", read.stopped ? read.stopped->message : "the arm did not say where it is");
    }
    if (!ArmLimits::holds(*read.sensed) || !ArmLimits::holds(*read.place)) {
        return std::format("The arm is out of the box of its first moves: X{:.0f} to X{:.0f}, Y{:.0f} to Y{:.0f}, Z{:.0f} to Z{:.0f}. Cut its power, put it by hand well within the box, give it its power again, wait a few seconds, and read it.", ArmLimits::origin.x - ArmLimits::sideMillimetres,
                           ArmLimits::origin.x + ArmLimits::sideMillimetres, ArmLimits::origin.y - ArmLimits::sideMillimetres, ArmLimits::origin.y + ArmLimits::sideMillimetres, ArmLimits::origin.z, ArmLimits::origin.z + ArmLimits::sideMillimetres);
    }
    if (const double apart = std::hypot(read.sensed->x - read.place->x, read.sensed->y - read.place->y, read.sensed->z - read.place->z); apart > near) {
        return std::format("Its sensors are {:.2f} mm from where it says it is, and {:.0f} mm is the most. Cut its power, give it again, wait a few seconds, and read it.", apart, near);
    }
    if (!read.module.contains("PEN")) {
        return std::format("It is set to another module than a pen: \"{}\". It is not armed so.", read.module);
    }
    return std::nullopt;
}

/// The screen of an arm that a program can move. `paused` and `over` are those of the session, without which it is not armed.
[[nodiscard]] ArmBench armBench(const RealArmShown& arm, bool paused, bool over) {
    ArmBench bench;
    const ArmedShown armed = arm.armed.value_or(ArmedShown{});
    const auto at = [](const ArmPlace& place) { return std::format("X {:.2f}   Y {:.2f}   Z {:.2f} mm", place.x, place.y, place.z); };
    bench.live = armed.live();
    bench.alert = !bench.live && armed.cutPower;
    bench.state = bench.alert ? "CUT ITS POWER" : bench.live ? armedInWords(armed.is) : "NOT ARMED";
    if (bench.live) {
        bench.step = armed.is == ArmedIs::Arming ? 2 : 3;
        bench.place = armed.place ? at(*armed.place) : "";
        const std::string last = armed.last.empty() ? "" : std::format("Last move: {}. ", armed.last);
        switch (armed.is) {
        case ArmedIs::Arming: bench.told = "It is being armed. The arm must not move: if it does, cut its power."; break;
        case ArmedIs::Moving:
            bench.told = armed.toward ? std::format("It goes to X{:.2f} Y{:.2f} Z{:.2f}, in about {:.0f} s: too slowly to be seen, but its place below changes. If it goes elsewhere, moves fast or makes a noise, cut its power.", armed.toward->x, armed.toward->y, armed.toward->z,
                                                  armWayMillimetres / (ArmLimits::feed / 60.0)) : "It moves. Look at the arm.";
            break;
        case ArmedIs::Stopping: bench.told = "It is being stopped. Wait: this screen will say whether the arm answered."; break;
        default: bench.told = last + "A hand on the power switch, your eyes on the arm: press one move, and wait until it is over.";
        }
        if (armed.place) {
            struct Named {
                std::string_view id;
                std::string_view label;
                char axis;
            };
            constexpr std::array<Named, 6> names{{{"up", "Up", 'Z'}, {"down", "Down", 'Z'}, {"away", "Away from its base", 'Y'}, {"back", "Towards its base", 'Y'}, {"plus", "To +X", 'X'}, {"minus", "To -X", 'X'}}};
            for (const ArmWay& way : waysFrom(armed.toward.value_or(*armed.place))) {
                const Named& named = *std::ranges::find(names, way.id, &Named::id);
                const double end = named.axis == 'X' ? way.to.x : named.axis == 'Y' ? way.to.y : way.to.z;
                bench.controls.push_back({.id = std::format("realarm:go:{}", way.id), .place = std::string{way.id}, .label = std::format("{}, {:.0f} mm\nto {}{:.2f}", named.label, armWayMillimetres, named.axis, end),
                                          .enabled = armed.is == ArmedIs::Armed && !armed.fresh && way.offered});
            }
        }
        return bench;
    }
    const std::string before = armed.runs == 0 ? "" : std::format("The last run is over: {}. ", armed.stopped);
    if (arm.last && arm.last->place) {
        bench.place = std::format("{}, {}", at(arm.last->sensed.value_or(*arm.last->place)), agoInWords(arm.secondsAgo));
    }
    const std::optional<std::string> amiss = arm.last ? readingAmiss(*arm.last) : std::nullopt;
    if (bench.alert) {
        bench.told = "Cut the power of the arm, then press the button below.";
    } else if (arm.reading) {
        bench.told = "It is being asked where it is. Nothing moves.";
    } else if (!arm.last) {
        bench.told = before + "Read where the arm is: this moves nothing.";
    } else if (amiss) {
        bench.told = *amiss;
    } else if (paused || over) {
        bench.step = 1;
        bench.told = over ? "The session is over, and an arm is armed only while one runs: open the window again with --frames 0." : "The session is paused, and an arm is armed only while it runs: show the session, and let it run.";
    } else if (!armed.declared.whole()) {
        bench.step = 1;
        bench.told = before + "Look at the arm, then tick what you see. Nothing is armed before.";
    } else {
        bench.step = 2;
        bench.told = "Put a hand on the power switch. Arming moves nothing: if the arm moves, cut its power.";
    }
    if (bench.step == 0) {
        bench.controls.push_back({.id = "realarm:read", .place = "main", .label = arm.reading ? "The arm is being read" : "Read where the arm is\nnothing moves", .enabled = !arm.reading && !bench.alert});
    } else {
        // Said by the person each time: nothing of it is kept from one run to the next.
        const bool runs = !paused && !over;
        bench.controls.push_back({.id = "realarm:pen", .place = "check", .label = "On the arm, I see a pen or an empty holder", .enabled = runs, .check = true, .ticked = armed.declared.pen});
        bench.controls.push_back({.id = "realarm:clear", .place = "check", .label = "Nobody and nothing is within its reach", .enabled = runs, .check = true, .ticked = armed.declared.clear});
        bench.controls.push_back({.id = "realarm:power", .place = "check", .label = "I am beside it, and can reach its power switch", .enabled = runs, .check = true, .ticked = armed.declared.power});
        bench.controls.push_back({.id = "realarm:arm", .place = "main", .label = "ARM THE REAL ARM\nit does not move yet", .enabled = bench.step == 2});
        bench.controls.push_back({.id = "realarm:read", .place = "again", .label = "Read it again", .enabled = true});
    }
    bench.controls.push_back({.id = "realarm:session", .place = "leave", .label = "Show the session", .enabled = !bench.alert});
    return bench;
}

/// The view of a real arm: on the left from above, what is in front of its base towards the top; on
/// the right from the side. Its base is out of both, or the box would be too small to be read. The box of its first moves is drawn in both, on one
/// scale, with where it says it is, in white, and the moves that would lead to a place, in hollow
/// amber. A reading that was stopped before it said where it is has no drawing of a place.
[[nodiscard]] DeviceDrawing drawRealArm(Area where, const RealArmShown& arm) {
    using Shape = compute::VulkanBackend::Shape;
    DeviceDrawing drawing;
    drawing.rows = realArmRows(arm);
    if (where.width <= 0.0F || where.height <= 0.0F) {
        return drawing;
    }
    std::vector<Shape>& shapes = drawing.shapes;
    shapes.push_back({.x0 = where.x, .y0 = where.y, .x1 = where.x + where.width, .y1 = where.y + where.height, .radius = 10.0F, .colour = DeviceColours::backdrop});
    const auto words = [&](std::string text, float left, float top, float right, float bottom) {
        drawing.captions.push_back({.text = std::move(text),
                                    .x = static_cast<double>((left - where.x) / where.width),
                                    .y = static_cast<double>((top - where.y) / where.height),
                                    .width = static_cast<double>((right - left) / where.width),
                                    .height = static_cast<double>((bottom - top) / where.height),
                                    .place = CaptionPlace::Inside});
    };
    const float pad = 14.0F;
    if (where.width < 380.0F || where.height < 240.0F) {
        words("a real arm, read and not moved\nthis view is too small to draw it: enlarge it", where.x + 8.0F, where.y + 8.0F, where.x + where.width - 8.0F, where.y + where.height - 8.0F);
        return drawing;
    }
    const bool live = arm.live();
    const std::optional<ArmPlace> place = live ? arm.armed->place : arm.last ? arm.last->place : std::nullopt;
    const bool stopped = arm.last && arm.last->stopped;
    words(live ? std::format("a real arm at {}: {}\n{}", arm.port, armedInWords(arm.armed->is), arm.armed->toward ? "where its sensors say it is, and where it is sent" : "where its sensors say it is")
               : std::format("a real arm at {}: read, {}not armed\n{}", arm.port, arm.armed ? "" : "not moved, ",
                      !arm.last     ? arm.reading ? std::string{"it is being asked where it is"} : arm.armed && arm.armed->runs != 0 ? "it was stopped: " + arm.armed->stopped : std::string{"not read yet"}
                      : arm.reading ? std::format("read {}; it is being asked again", agoInWords(arm.secondsAgo))
                      : stopped     ? std::format("the reading of {} was stopped: its lines say why", agoInWords(arm.secondsAgo))
                                    : std::format("where it said it was, {}", agoInWords(arm.secondsAgo))),
          where.x + pad, where.y + 6.0F, where.x + where.width - pad, where.y + 40.0F);
    if (!place) {
        return drawing;
    }
    std::vector<ArmPlace> path;
    if (live) {
        if (arm.armed->toward) {
            path.push_back(*arm.armed->toward);
        }
    } else if (arm.toward && !stopped) {
        if (const auto moves = movesToward(*place, *arm.toward); moves) {
            for (const MoveShown& move : *moves) {
                path.push_back(move.to);
            }
        }
    }
    // One scale for both, which holds the box and the place, wherever it says it is.
    constexpr ArmPlace origin = ArmLimits::origin;
    constexpr double side = ArmLimits::sideMillimetres;
    const double left = std::min(origin.x - side, place->x);
    const double right = std::max(origin.x + side, place->x);
    const double back = std::min(origin.y - side, place->y);
    const double front = std::max(origin.y + side, place->y);
    const double low = std::min(origin.z, place->z);
    const double high = std::max(origin.z + side, place->z);
    const float top = where.y + 50.0F;
    const float bottom = where.y + where.height - 42.0F;
    const float split = where.x + 0.55F * where.width;
    const double scale = std::min({static_cast<double>(bottom - top - 24.0F) / std::max(front - back, high - low), static_cast<double>(split - where.x - 2.0F * pad - 24.0F) / (right - left),
                                   static_cast<double>(where.x + where.width - split - 2.0F * pad - 24.0F) / (front - back)});
    const float middleOfAbove = 0.5F * (where.x + pad + split);
    const float middleOfSide = 0.5F * (split + where.x + where.width - pad);
    const float middle = 0.5F * (top + bottom);
    using Point = std::pair<float, float>;
    const auto above = [&](double x, double y) -> Point {
        return {middleOfAbove + static_cast<float>((x - 0.5 * (left + right)) * scale), middle - static_cast<float>((y - 0.5 * (back + front)) * scale)};
    };
    const auto beside = [&](double y, double z) -> Point {
        return {middleOfSide + static_cast<float>((y - 0.5 * (back + front)) * scale), middle - static_cast<float>((z - 0.5 * (low + high)) * scale)};
    };
    const auto box = [&](Point a, Point b) {
        shapes.push_back({.x0 = std::min(a.first, b.first), .y0 = std::min(a.second, b.second), .x1 = std::max(a.first, b.first), .y1 = std::max(a.second, b.second), .radius = 2.0F, .outline = 1.4F, .colour = DeviceColours::line});
    };
    const auto dot = [&](Point at, float radius, float outline, std::uint32_t colour) {
        shapes.push_back({.x0 = at.first - radius, .y0 = at.second - radius, .x1 = at.first + radius, .y1 = at.second + radius, .radius = radius, .outline = outline, .colour = colour});
    };
    box(above(origin.x - side, origin.y - side), above(origin.x + side, origin.y + side));
    box(beside(origin.y - side, origin.z), beside(origin.y + side, origin.z + side));
    for (const ArmPlace& to : path) {
        dot(above(to.x, to.y), 4.0F, 1.4F, DeviceColours::commanded);
        dot(beside(to.y, to.z), 4.0F, 1.4F, DeviceColours::commanded);
    }
    dot(above(place->x, place->y), 5.0F, 0.0F, DeviceColours::tip);
    dot(beside(place->y, place->z), 5.0F, 0.0F, DeviceColours::tip);
    words("from above: its base is further down", where.x + pad, bottom + 2.0F, split - 4.0F, bottom + 20.0F);
    words("from the side: its base is further left", split + 4.0F, bottom + 2.0F, where.x + where.width - pad, bottom + 20.0F);
    words(std::format("white: the place, {}{}", ArmLimits::holds(*place) ? "in the box of its first moves" : "out of the box of its first moves", path.empty() ? "" : live ? "; hollow amber: where it is sent" : "; hollow amber: moves that are not sent"), where.x + pad, bottom + 20.0F,
          where.x + where.width - pad, where.y + where.height - 4.0F);
    return drawing;
}

} // namespace worldbolt::app
