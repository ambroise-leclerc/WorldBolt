// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.mover
// Role: what moves a real arm (ADR-025, ADR-026). It is the part of the workshop in Class B, and uses nothing
//       of the rest of it: only the standard library.
//
//         Question, Step   everything that can be sent to an arm, with the stop; no text can be
//         Port             the way to an arm; `openPort` gives the one through a serial port
//         Mover            the gate: it arms, sends one move at a time, looks where the arm is, and stops for good
//         serve            joins a gate to the program that asks, by two files
//
//       The serial port and the files are in MoverLinux.cpp.

export module worldbolt.mover;

import std;

export namespace worldbolt::mover {

/// A place in the coordinates of the arm, in millimetres.
struct Place {
    double x{0.0};
    double y{0.0};
    double z{0.0};
};

[[nodiscard]] double apart(const Place& a, const Place& b) noexcept { return std::hypot(a.x - b.x, a.y - b.y, a.z - b.z); }

/// The limits of the first moves (ADR-025, points 8 to 10; ADR-026, points 6 and 7): choices of prudence, not measures.
struct Limits {
    static constexpr Place middle{.x = 0.0, .y = 300.0, .z = 0.0};
    static constexpr double side = 30.0;     ///< From the middle to each side of the box, which does not go under it.
    static constexpr double longest = 5.0;   ///< Of a move.
    static constexpr double shortest = 2.0;  ///< Of a move: twice `near`, so that an arm that stays where it is never passes for one that arrived.
    static constexpr double near = 1.0;      ///< How far from where it should be the arm may say it is. Its sensors tell about 0.5 mm apart. When it is armed, it is how
                                             ///< far they may be from the place it plans from; after that it is counted from there, that distance taken off.
    static constexpr int feed = 300;         ///< The number after F, in mm a minute: as in the source of the firmware, and as measured on the bench with F10, against the manual (ADR-026, point 7).
    static constexpr double speed = feed / 60.0; ///< In mm/s.
    static_assert(speed <= 10.0, "ADR-025, point 10");
    static constexpr std::chrono::milliseconds silence{1000};  ///< The longest the program that asks may say nothing.
    static constexpr std::chrono::milliseconds holding{300};   ///< The longest it may not say that the control is held, while a camera guides the arm (ADR-028).
    static constexpr std::chrono::milliseconds seen{250};      ///< The oldest the image of a guided move may be.
    static constexpr std::chrono::milliseconds guided{60000}; ///< The longest the arm is guided in a run, all the times the control was held together.
    static constexpr std::chrono::milliseconds answer{500};    ///< The longest for the whole of an answer of the arm.
    static constexpr std::chrono::milliseconds stopped{2000};  ///< The longest for its answer to the stop, which its firmware keeps for about a second (ADR-026).
    static constexpr std::chrono::milliseconds watching{200};  ///< Between two looks at an arm that moves.
    static constexpr std::chrono::milliseconds resting{1000};  ///< Between two looks at an arm that does not.

    [[nodiscard]] static constexpr bool holds(const Place& at) noexcept { // nor does it hold what is not a number
        const auto beside = [](double value, double from) { return value >= from - side && value <= from + side; };
        return beside(at.x, middle.x) && beside(at.y, middle.y) && at.z >= middle.z && at.z <= middle.z + side;
    }
};

/// What the arm may be asked. None sets or moves anything.
enum class Question : std::uint8_t { Place, Firmware, Hardware, Module, Sensors };

[[nodiscard]] constexpr std::string_view wordsOf(Question question) noexcept {
    switch (question) {
    case Question::Place: return "M114";     // at rest, the place that was asked for
    case Question::Firmware: return "M2010";
    case Question::Hardware: return "M2011";
    case Question::Module: return "M888";    // a letter after it would set the module, and move the arm
    case Question::Sensors: return "M895";   // the place the sensors of the joints give
    }
    return "";
}

inline constexpr std::string_view stopWords = "M410";

/// One move that was checked. There is no other way to make one, and a port takes nothing else that moves.
class Step {
public:
    /// The straight move between two places, or why it is refused. It is not cut short.
    [[nodiscard]] static std::expected<Step, std::string> between(const Place& from, const Place& asked) {
        const auto written = [](double value) { return std::round(value * 100.0) / 100.0 + 0.0; }; // no "-0.00"
        const Place to{.x = written(asked.x), .y = written(asked.y), .z = written(asked.z)};
        if (!Limits::holds(from)) {
            return std::unexpected(std::string{"the arm is out of the box"});
        }
        if (!Limits::holds(to)) {
            return std::unexpected(std::string{"the place asked for is out of the box"});
        }
        const double far = apart(from, to);
        if (far > Limits::longest) {
            return std::unexpected(std::format("a move of {:.2f} mm is longer than {:.0f} mm", far, Limits::longest));
        }
        if (far < Limits::shortest) {
            return std::unexpected(std::format("a move of {:.2f} mm is shorter than {:.0f} mm: whether it was made could not be told", far, Limits::shortest));
        }
        return Step{from, to};
    }

    [[nodiscard]] std::string words() const { return std::format("G1 X{:.2f} Y{:.2f} Z{:.2f} F{}", to_.x, to_.y, to_.z, Limits::feed); }
    [[nodiscard]] const Place& to() const noexcept { return to_; }
    /// The time it takes at the speed it is sent with, without what the arm needs to gather it.
    [[nodiscard]] std::chrono::milliseconds takes() const {
        return std::chrono::ceil<std::chrono::milliseconds>(std::chrono::duration<double>{apart(from_, to_) / Limits::speed});
    }
    /// How far a place is from the way.
    [[nodiscard]] double aside(const Place& at) const noexcept {
        const Place way{.x = to_.x - from_.x, .y = to_.y - from_.y, .z = to_.z - from_.z};
        const double along = ((at.x - from_.x) * way.x + (at.y - from_.y) * way.y + (at.z - from_.z) * way.z) / (way.x * way.x + way.y * way.y + way.z * way.z);
        const double part = std::clamp(along, 0.0, 1.0);
        return apart(at, {.x = from_.x + part * way.x, .y = from_.y + part * way.y, .z = from_.z + part * way.z});
    }

private:
    Step(const Place& from, const Place& to) : from_{from}, to_{to} {}
    Place from_;
    Place to_;
};

/// The way to an arm. It takes a question, a checked move or the stop, and no text.
class Port {
public:
    Port() = default;
    Port(const Port&) = delete;
    Port& operator=(const Port&) = delete;
    virtual ~Port() = default;

    [[nodiscard]] virtual std::expected<void, std::string> ask(Question question) = 0;
    [[nodiscard]] virtual std::expected<void, std::string> move(const Step& step) = 0;
    [[nodiscard]] virtual std::expected<void, std::string> stop() = 0;
    /// The next line of the arm that is not empty, or nothing when none was whole in that time, whatever else comes.
    [[nodiscard]] virtual std::expected<std::optional<std::string>, std::string> line(std::chrono::milliseconds patience) = 0;
};

/// Opens the serial port of an arm for this program alone, at 115200 bauds. Nothing is sent. None is looked for.
[[nodiscard]] std::expected<std::unique_ptr<Port>, std::string> openPort(const std::filesystem::path& path);

/// The three numbers of a line such as "X:0.00 Y:300.00 Z:0.00", each finite, or nothing.
[[nodiscard]] std::optional<Place> placeIn(std::string_view line) {
    const auto after = [line](std::string_view name) -> std::optional<double> {
        const std::size_t at = line.find(name);
        if (at == std::string_view::npos || (at != 0 && line[at - 1] != ' ')) {
            return std::nullopt;
        }
        double value = 0.0;
        const char* const last = line.data() + line.size();
        const auto [end, wrong] = std::from_chars(line.data() + at + name.size(), last, value);
        return wrong == std::errc{} && std::isfinite(value) && (end == last || *end == ' ') ? std::optional{value} : std::nullopt;
    };
    const auto x = after("X:");
    const auto y = after("Y:");
    const auto z = after("Z:");
    return x && y && z ? std::optional{Place{.x = *x, .y = *y, .z = *z}} : std::nullopt;
}

/// Whether the motors made every step of what the arm took, in its answer to `Question::Place`: that answer counts the steps twice, those that were
/// planned, then those that were made. Nothing when it does not hold the two.
[[nodiscard]] std::optional<bool> stepsMade(const std::vector<std::string>& answer) {
    std::vector<std::array<std::int64_t, 3>> counts;
    for (const std::string_view line : answer) {
        const std::size_t start = line.find("Count A:");
        if (start == std::string_view::npos) {
            continue;
        }
        std::string_view rest = line.substr(start);
        std::array<std::int64_t, 3> steps{};
        for (const auto& [name, value] : std::views::zip(std::array<std::string_view, 3>{"Count A:", " B:", " C:"}, steps)) {
            if (!rest.starts_with(name)) {
                return std::nullopt;
            }
            rest.remove_prefix(name.size());
            const auto [end, wrong] = std::from_chars(rest.data(), rest.data() + rest.size(), value);
            if (wrong != std::errc{}) {
                return std::nullopt;
            }
            rest.remove_prefix(static_cast<std::size_t>(end - rest.data()));
        }
        if (!rest.empty()) {
            return std::nullopt;
        }
        counts.push_back(steps);
    }
    return counts.size() == 2 ? std::optional{counts[0] == counts[1]} : std::nullopt;
}

/// The gate. It is told lines by the program that asks, and says lines back:
///
///     arm pen       arms, once in its life, when the arm says it is set to a pen and is in the box
///     go X Y Z      one move, refused when it is out of the limits or when another is not over
///     alive         nothing, but that the program that asks is there
///     held          a person holds down the control of the guide: the arm is guided from the first on, and has to be told again and again
///     released      they let it go: an arm that moves is stopped, one at rest stays armed and is no longer guided
///     go X Y Z by hand  one move while the control is held, that the person who holds it asks: no image chose it
///     go X Y Z seen T   one move while the arm is guided, and no other then but the one before: T is when its image was taken, in milliseconds of the steady clock
///     stop          stops
///
/// Any other line stops too. After a stop nothing is ever sent again: another gate has to be made, and armed by the person.
class Mover {
public:
    using Clock = std::chrono::steady_clock;
    using Say = std::function<bool(const std::string&)>; ///< False when the line was not taken: nobody listens, and the arm is stopped.

    /// The program that asks, as it is now.
    struct Asker {
        std::string amiss;       ///< Why the arm must not be sent anything more, or nothing.
        Clock::time_point last;  ///< When a line last came from it, which is not when it was looked at.
        Clock::time_point held{}; ///< The same of the last that says that the control is held.
        bool released{false};    ///< It said that the control was let go, in a line that was not taken yet.
    };
    /// It is looked at before each line that is sent, the move above all: what happens while the arm answers a question is seen before the next.
    using Look = std::function<Asker()>;

    Mover(std::unique_ptr<Port> port, Say say, Look asker, std::function<Clock::time_point()> now = [] { return Clock::now(); })
        : port_{std::move(port)}, say_{std::move(say)}, asker_{std::move(asker)}, now_{std::move(now)}, last_{now_()} {}

    /// A line of the program that asks.
    void heard(std::string_view line) {
        // What it said before it fell silent for too long is not acted on.
        if (halted()) {
            return;
        }
        if (line == "alive") {
            return;
        }
        if (line == "stop") {
            stop("it was asked to");
        } else if (line == "arm pen") {
            arm();
        } else if (line == "held") {
            hold();
        } else if (line == "released") {
            release();
        } else if (const auto asked = moveAsked(line)) {
            preparing_ = true;
            go(*asked);
            preparing_ = false;
        } else {
            stop("what it was told is not understood");
        }
    }

    /// Looks at the arm when it is time to, and at the silence of the program that asks. To be called often.
    void tick() {
        if (halted() || !armed_ || now_() < look_) {
            return;
        }
        const auto at = sensed();
        if (!at) {
            return;
        }
        look_ = now_() + (step_ ? Limits::watching : Limits::resting);
        if (!step_) {
            if (apart(*at, at_) > Limits::near) {
                stop(std::format("the arm is {:.2f} mm from where it was left", apart(*at, at_)));
            }
            return;
        }
        if (step_->aside(planned(*at)) > Limits::near) {
            stop(std::format("the arm is {:.2f} mm aside from its way", step_->aside(planned(*at))));
            return;
        }
        const auto since = std::chrono::duration_cast<std::chrono::milliseconds>(now_() - left_);
        const bool there = apart(planned(*at), step_->to()) <= Limits::near;
        if (there && !reached_) {
            reached_ = since;
        }
        // The next move is only taken once this one had its time, even if the arm seems to be there sooner: none waits behind it.
        if (there && since >= step_->takes()) {
            // Near its end and late is not over: the motors have made every step.
            const auto made = still();
            if (!made) {
                return;
            }
            if (!*made) {
                if (since > step_->takes() * 3 / 2 + std::chrono::seconds{2}) {
                    stop("the arm did not end its move in time");
                }
                return;
            }
            at_ = *at;
            step_.reset();
            tell(std::format("arrived X{:.2f} Y{:.2f} Z{:.2f}, near its end after {} ms", at_.x, at_.y, at_.z, reached_->count()));
        } else if (since > step_->takes() * 3 / 2 + std::chrono::seconds{2}) {
            stop(std::format("the arm did not arrive: it is {:.2f} mm from where it was sent", apart(planned(*at), step_->to())));
        }
    }

    /// Stops the arm if it was armed, and ends.
    void stop(const std::string& why) {
        if (over_) {
            return;
        }
        over_ = true;
        std::string how = "nothing had been armed, and no stop was sent";
        if (armed_) {
            const auto sent = port_->stop();
            how = !sent ? std::format("THE STOP COULD NOT BE SENT, cut the power: {}", sent.error())
                  : acknowledged() ? std::format("{} was sent and answered", stopWords) : std::format("{} WAS SENT, and that it was answered IS NOT KNOWN, cut the power", stopWords);
        }
        armed_ = false;
        step_.reset();
        port_.reset(); // before anything is said: nothing waits for who listens
        tell(std::format("stopped: {}; {}", why, how));
    }

    [[nodiscard]] bool over() const noexcept { return over_; }
    [[nodiscard]] bool armed() const noexcept { return armed_; }
    [[nodiscard]] bool moving() const noexcept { return step_.has_value(); }
    [[nodiscard]] bool guided() const noexcept { return since_.has_value(); }

private:
    void tell(const std::string& line) { listened_ = say_(line) && listened_; }

    /// A place its sensors give, in the coordinates it plans in. The box is never looked at with it: it holds for the sensors as they are.
    [[nodiscard]] Place planned(const Place& at) const noexcept { return {.x = at.x - off_.x, .y = at.y - off_.y, .z = at.z - off_.z}; }

    /// Whether nothing more may be sent: it stopped, or does now.
    [[nodiscard]] bool halted() {
        if (over_) {
            return true;
        }
        if (!listened_) {
            stop("the program that asks does not listen");
            return true;
        }
        const Asker asker = asker_();
        // A silence that ended meanwhile was one all the same.
        const bool silent = asker.last - last_ > Limits::silence || now_() - std::max(last_, asker.last) > Limits::silence;
        last_ = std::max(last_, asker.last);
        if (!asker.amiss.empty()) {
            stop(asker.amiss);
        } else if (silent) {
            stop("the program that asks was silent for too long");
        } else if (since_) {
            watchHold(asker);
        }
        return over_;
    }

    /// While the arm is guided: that the control is held, and not for too long.
    void watchHold(const Asker& asker) {
        if (asker.released) {
            if (step_ || preparing_) {
                stop("the control was released while the arm was sent somewhere");
            }
            return; // at rest, that line ends the guide when it is taken
        }
        const bool lost = asker.held - held_ > Limits::holding || now_() - std::max(held_, asker.held) > Limits::holding;
        held_ = std::max(held_, asker.held);
        if (lost) {
            stop("it was not said that the control is still held");
        } else if (guidedFor_ + (now_() - *since_) > Limits::guided) {
            stop(std::format("the arm was guided for {} s, the longest in a run", std::chrono::duration_cast<std::chrono::seconds>(Limits::guided).count()));
        }
    }

    void hold() {
        if (!armed_) {
            stop("the control is held, and the arm is not armed");
        } else if (!since_) {
            since_ = now_();
            held_ = asker_().held;
            tell("guided: the control is held");
        }
    }

    void release() {
        if (!since_) {
            return;
        }
        if (step_) {
            stop("the control was released while the arm was sent somewhere");
            return;
        }
        guidedFor_ += now_() - *since_;
        since_.reset();
        tell(std::format("no longer guided: the control was released, after {} ms in all", std::chrono::duration_cast<std::chrono::milliseconds>(guidedFor_).count()));
    }

    /// Whether an image taken then may still send the arm somewhere. One that is not taken yet may not.
    [[nodiscard]] bool fresh(const std::optional<Clock::time_point>& seen) {
        if (!seen) {
            return true;
        }
        const auto old = now_() - *seen;
        if (old >= Clock::duration::zero() && old <= Limits::seen) {
            return true;
        }
        tell(std::format("refused: the image of this move is {:.1f} ms old, and at most {} are allowed", std::chrono::duration<double, std::milli>{old}.count(), Limits::seen.count()));
        return false;
    }

    /// The first place of an answer to `Question::Place`: the one that was asked for last, from which the firmware plans the next move.
    [[nodiscard]] static std::optional<Place> toldIn(const std::vector<std::string>& answer) {
        for (const std::string& line : answer) {
            if (const auto place = placeIn(line)) {
                return place;
            }
        }
        return std::nullopt;
    }

    /// Whether the motors made every step; it stopped when the arm does not say.
    [[nodiscard]] std::optional<bool> still() {
        const auto said = answerTo(Question::Place);
        if (!said) {
            return std::nullopt;
        }
        const auto made = stepsMade(*said);
        if (!made) {
            stop("the arm does not say which steps its motors made");
        }
        return made;
    }

    /// A move that is asked, and when its image was taken or that a person asks it while they hold the control, if it says so.
    struct Asked {
        Place to;
        std::optional<Clock::time_point> seen;
        bool byHand{false};
    };
    [[nodiscard]] static std::optional<Asked> moveAsked(std::string_view line) {
        std::optional<Clock::time_point> seen;
        constexpr std::string_view hand = " by hand";
        const bool byHand = line.ends_with(hand);
        if (byHand) {
            line.remove_suffix(hand.size());
        }
        if (const std::size_t at = line.find(" seen "); at != std::string_view::npos) {
            const std::string_view when = line.substr(at + 6);
            std::int64_t count = 0;
            const auto [end, wrong] = std::from_chars(when.data(), when.data() + when.size(), count);
            // Not so far that the clock could not count it.
            if (wrong != std::errc{} || end != when.data() + when.size() || count < 0 || count > std::chrono::duration_cast<std::chrono::milliseconds>(Clock::duration::max()).count()) {
                return std::nullopt;
            }
            seen = Clock::time_point{std::chrono::milliseconds{count}};
            line = line.substr(0, at);
        }
        const auto to = placeAsked(line);
        return to && !(byHand && seen) ? std::optional{Asked{.to = *to, .seen = seen, .byHand = byHand}} : std::nullopt;
    }

    [[nodiscard]] static std::optional<Place> placeAsked(std::string_view line) {
        if (!line.starts_with("go ")) {
            return std::nullopt;
        }
        line.remove_prefix(3);
        std::array<double, 3> values{};
        const char* at = line.data();
        const char* const last = line.data() + line.size();
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i != 0 && (at == last || *at++ != ' ')) {
                return std::nullopt;
            }
            const auto [end, wrong] = std::from_chars(at, last, values[i]);
            if (wrong != std::errc{} || !std::isfinite(values[i])) {
                return std::nullopt;
            }
            at = end;
        }
        return at == last ? std::optional{Place{.x = values[0], .y = values[1], .z = values[2]}} : std::nullopt;
    }

    /// The next line of the arm, or nothing once the time is over, whatever still comes.
    [[nodiscard]] std::expected<std::optional<std::string>, std::string> lineBefore(Clock::time_point until) {
        const auto left = std::chrono::ceil<std::chrono::milliseconds>(until - Clock::now());
        return left.count() <= 0 ? std::expected<std::optional<std::string>, std::string>{std::nullopt} : port_->line(left);
    }

    /// Whether the arm answered the stop. When it still owed an answer to the line before, one "ok" may be that one: two have to come.
    [[nodiscard]] bool acknowledged() {
        const auto until = Clock::now() + Limits::stopped;
        for (int count = 0; count <= mostLines; ++count) {
            const auto line = lineBefore(until);
            if (!line || !*line) {
                return false;
            }
            tell("received " + **line);
            if (**line == "ok" && !std::exchange(owed_, false)) {
                return true;
            }
        }
        return false;
    }

    void arm() {
        if (armed_) {
            stop("it was asked to arm twice");
            return;
        }
        if (!quiet(true)) { // what an arm says when it is given power answers nothing
            return;
        }
        const auto named = answerTo(Question::Place);
        if (!named) {
            return;
        }
        if (!std::ranges::any_of(*named, [](const std::string& line) { return line.contains("DEXARM"); })) {
            stop("what answers does not say that it is the arm expected");
            return;
        }
        if (const auto made = stepsMade(*named); !made || !*made) {
            stop("the arm does not say that its motors are still");
            return;
        }
        const auto told = toldIn(*named);
        // What is known of its commands was read in the source of this version, and holds for no other.
        for (const auto& [question, expected] : {std::pair{Question::Firmware, "Firmware V2.4.4"}, std::pair{Question::Hardware, "Hardware V3.2"}, std::pair{Question::Module, "The current module is PEN"}}) {
            const auto said = answerTo(question);
            if (!said) {
                return;
            }
            if (said->size() != 1 || said->front() != expected) {
                stop(std::format("the arm does not answer '{}' to {}", expected, wordsOf(question)));
                return;
            }
        }
        const auto at = sensed();
        if (!at) {
            return;
        }
        // It takes its place from its sensors when it is given power, before its motors settle, and keeps it: the two stay a little apart.
        if (!told || apart(*told, *at) > Limits::near) {
            stop("the place the arm gives is not the one of its sensors");
            return;
        }
        if (!Limits::holds(*at)) {
            stop(std::format("the arm is at X{:.2f} Y{:.2f} Z{:.2f}, out of the box: it is put there by hand, with its power off", at->x, at->y, at->z));
            return;
        }
        at_ = *at;
        off_ = {.x = at->x - told->x, .y = at->y - told->y, .z = at->z - told->z};
        armed_ = true;
        look_ = now_() + Limits::resting;
        tell(std::format("armed X{:.2f} Y{:.2f} Z{:.2f}, {:.2f} mm from the place it plans from", at_.x, at_.y, at_.z, apart(*told, at_)));
    }

    void go(const Asked& asked) {
        const auto& [to, image, byHand] = asked;
        if (!armed_ || step_) {
            tell(step_ ? "refused: the last move is not over" : "refused: the arm is not armed");
            return;
        }
        if (since_.has_value() != (image.has_value() || byHand)) {
            tell(since_ ? "refused: the arm is guided, and this move does not say when its image was taken" : byHand ? "refused: this move is of a control that is held, and it is not held" : "refused: this move has an image, and the control is not held");
            return;
        }
        if (!fresh(image)) {
            return;
        }
        const auto from = sensed(); // where it is now, not where it was
        if (!from) {
            return;
        }
        if (apart(*from, at_) > Limits::near) {
            stop(std::format("the arm is {:.2f} mm from where it was left", apart(*from, at_)));
            return;
        }
        // The firmware goes from where it believes to be, which the sensors may not quite agree with: the limits hold from both.
        const auto said = answerTo(Question::Place);
        if (!said) {
            return;
        }
        const auto start = toldIn(*said);
        if (const auto made = stepsMade(*said); !start || !made || !*made || apart(*start, planned(*from)) > Limits::near) {
            stop("the arm does not say that it is still, where its sensors are");
            return;
        }
        const auto step = Step::between(*start, to);
        const auto seen = Step::between(*from, to);
        if (!step || !seen) {
            tell("refused: " + (step ? seen.error() : step.error()));
            return;
        }
        // It will be judged by this place: were it already near the end, an arm that stays would pass for one that arrived.
        if (const double left = apart(planned(*from), step->to()); left < Limits::shortest) {
            tell(std::format("refused: {:.2f} mm are left to go by the sensors, less than {:.0f} mm: whether the move was made could not be told", left, Limits::shortest));
            return;
        }
        if (!Limits::holds({.x = step->to().x + off_.x, .y = step->to().y + off_.y, .z = step->to().z + off_.z})) {
            tell("refused: the arm would end out of the box, by what its sensors are from the place it plans from");
            return;
        }
        if (!quiet() || !fresh(image)) { // the image aged while the arm answered
            return;
        }
        tell("sending " + step->words());
        if (halted() || !fresh(image)) { // the last things that are looked at before a move; refused here, it was not sent
            return;
        }
        left_ = now_();
        owed_ = true;
        if (const auto sent = port_->move(*step); !sent) {
            stop(sent.error());
            return;
        }
        const auto taken = answer(step->words());
        if (!taken) {
            return;
        }
        if (!taken->empty()) { // "beyond limit" among others, which "ok" follows
            stop(std::format("the arm answers '{}' to a move", taken->front()));
            return;
        }
        step_ = *step;
        reached_.reset();
        look_ = now_() + Limits::watching;
    }

    /// Where the sensors of the arm say it is; it stopped when there is none.
    [[nodiscard]] std::optional<Place> sensed() {
        const auto said = answerTo(Question::Sensors);
        if (!said) {
            return std::nullopt;
        }
        const auto at = said->size() == 1 ? placeIn(said->front()) : std::nullopt;
        if (!at) {
            stop("the arm did not say where it is in a way that is understood");
        } else if (armed_ && !Limits::holds(*at)) {
            stop(std::format("the arm is out of the box, at X{:.2f} Y{:.2f} Z{:.2f}", at->x, at->y, at->z));
            return std::nullopt;
        }
        return at;
    }

    [[nodiscard]] std::optional<std::vector<std::string>> answerTo(Question question) {
        if (!quiet()) {
            return std::nullopt;
        }
        tell(std::format("sending {}", wordsOf(question)));
        owed_ = true;
        if (const auto sent = port_->ask(question); !sent) {
            stop(sent.error());
            return std::nullopt;
        }
        return answer(wordsOf(question));
    }

    /// Nothing but "wait" may have come since the last answer, unless nothing was asked yet.
    [[nodiscard]] bool quiet(bool first = false) {
        if (halted()) {
            return false;
        }
        const auto until = Clock::now() + emptying;
        for (int lines = 0; lines <= mostLines && Clock::now() < until; ++lines) {
            const auto line = port_->line(std::chrono::milliseconds{0});
            if (!line) {
                stop(line.error());
                return false;
            }
            if (!*line) {
                return true;
            }
            if (first || **line != "wait") {
                tell("received " + **line);
            }
            if (!first && **line != "wait") {
                owed_ = true; // what else is on its way is not known
                stop(std::format("the arm says '{}' unasked", **line));
                return false;
            }
        }
        stop("the arm does not stop talking");
        return false;
    }

    /// The lines before "ok", without "wait"; it stopped when there is no "ok" or when one of them is amiss.
    [[nodiscard]] std::optional<std::vector<std::string>> answer(std::string_view words) {
        std::vector<std::string> lines;
        const auto until = Clock::now() + Limits::answer; // of the port, which waits by itself
        for (int count = 0; count <= mostLines; ++count) {
            // Who asks is looked at while the arm is waited for: a stop, or a control that is let go, does not wait for its answer.
            auto line = lineBefore(std::min(until, Clock::now() + glance));
            while (line && !*line && Clock::now() < until) {
                if (halted()) {
                    return std::nullopt;
                }
                line = lineBefore(std::min(until, Clock::now() + glance));
            }
            if (!line || !*line) {
                stop(line ? std::format("the arm did not end its answer to {} within {} ms", words, Limits::answer.count()) : line.error());
                return std::nullopt;
            }
            const std::string& said = **line;
            tell("received " + said);
            if (said == "ok") {
                owed_ = false;
                return lines;
            }
            std::string low = said;
            std::ranges::transform(low, low.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; });
            if (low.starts_with("error") || low.starts_with("!!") || low.contains("unknown command") || low.contains("beyond limit")) {
                stop(std::format("the arm answers '{}' to {}", said, words));
                return std::nullopt;
            }
            if (said != "wait") {
                lines.push_back(said);
            }
            if (halted()) { // lines that come one behind the other do not hide it either
                return std::nullopt;
            }
        }
        stop(std::format("the arm does not end its answer to {}", words));
        return std::nullopt;
    }

    static constexpr int mostLines = 64;
    static constexpr std::chrono::milliseconds glance{20};    ///< Between two looks at who asks, while the arm answers.
    static constexpr std::chrono::milliseconds emptying{100}; ///< The longest to take what an arm said unasked.

    std::unique_ptr<Port> port_;
    Say say_;
    Look asker_;
    std::function<Clock::time_point()> now_;
    Clock::time_point last_;  ///< When something last came from the program that asks.
    Clock::time_point look_;  ///< When to look at the arm next.
    Clock::time_point left_;  ///< When the move was sent.
    std::optional<std::chrono::milliseconds> reached_; ///< How long after it the arm was first near its end.
    std::optional<Step> step_; ///< The move that is not over.
    Place at_;                 ///< Where the arm was last left, by its sensors.
    Place off_;                ///< From the place it plans from to that of its sensors, when it was armed. It does not change after that.
    std::optional<Clock::time_point> since_; ///< When the control began to be held, while the arm is guided.
    Clock::time_point held_;   ///< When it was last said to be.
    Clock::duration guidedFor_{0}; ///< The times before this one.
    bool preparing_{false};    ///< A move was asked, and was not sent yet.
    bool armed_{false};
    bool owed_{false};         ///< The arm did not end its answer to the last line it was sent.
    bool listened_{true};      ///< Every line it said was taken.
    bool over_{false};
};

/// Joins a gate to the program that asks, which writes lines to `in` and reads them from `out`, each behind its time, until the gate is over. The end of
/// `in`, too much at once, an `out` that takes nothing more, and the signals that end a program stop it.
void serve(std::unique_ptr<Port> port, int in, int out);

} // namespace worldbolt::mover
