// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.armed
// Role: what the window does with the program that moves a real arm (ADR-026): it starts it when a person arms the
//       arm, gives it one place at a time, tells it that the window is alive, asks it to stop, and keeps everything it says.
//
// Nothing here reaches an arm, holds a limit or is trusted by the program that does: it checks everything again, and stops
// when it hears nothing. The arm is named by the person, and so is that program: without it nothing can be armed.
// The system's side, a program and its files, is in ArmedLinux.cpp.

export module worldbolt.app.armed;

import std;
import worldbolt.core;
import worldbolt.arm;

export namespace worldbolt::app {

/// The program that moves an arm, once started.
class ArmProgram {
public:
    ArmProgram() = default;
    ArmProgram(const ArmProgram&) = delete;
    ArmProgram& operator=(const ArmProgram&) = delete;
    virtual ~ArmProgram() = default;

    struct Said {
        std::optional<std::string> line{}; ///< A whole line, or none came in that time.
        bool ended{false};                 ///< It will say nothing more.
    };
    /// Gives it a line, without waiting: false when it was not taken whole.
    [[nodiscard]] virtual bool tell(std::string_view line) = 0;
    [[nodiscard]] virtual Said said(std::chrono::milliseconds patience) = 0;
    /// Lets go of the way to it, which stops the arm: it says so by `said`.
    virtual void leave() = 0;
};

/// Starts the program that moves an arm, on the serial port of the arm.
[[nodiscard]] Result<std::unique_ptr<ArmProgram>> startArmProgram(const std::filesystem::path& program, const std::filesystem::path& port);

enum class ArmedIs : std::uint8_t { Off, Arming, Armed, Moving, Stopping };

/// What can be on the arm. Anything else is not to be armed (ADR-025, point 7).
enum class ArmTool : std::uint8_t { Unsaid, PenHolder, Nothing };

[[nodiscard]] constexpr std::string_view toolInWords(ArmTool tool) noexcept { return tool == ArmTool::PenHolder ? "a pen holder" : tool == ArmTool::Nothing ? "nothing" : "not said"; }

/// What the person says before the arm is armed (ADR-025, point 7): what is on it, and where the card that a camera watches is. It holds until another arm is chosen.
struct ArmDeclared {
    ArmTool tool{ArmTool::Unsaid};
    /// How much nearer to the axis of the base the card is than the point whose place the arm gives, in millimetres. Nothing: what was typed is no distance.
    std::optional<double> nearer{0.0};
    bool supposed{true}; ///< A person did not say it: it comes with the tool, and was not measured there.

    [[nodiscard]] bool whole() const noexcept { return tool != ArmTool::Unsaid && nearer; }
    /// Before the person says otherwise. With nothing mounted, a card on the arm was 260 mm from the axis when the arm said 300 (ADR-026); on a pen holder it was not measured, and is supposed to be where the arm says.
    [[nodiscard]] static constexpr ArmDeclared with(ArmTool tool) noexcept { return {.tool = tool, .nearer = tool == ArmTool::Nothing ? 40.0 : 0.0}; }
};

/// How far a place is from the axis its base turns about, in millimetres.
[[nodiscard]] double reachOf(const ArmPlace& place) noexcept { return std::hypot(place.x, place.y); }

struct ArmedShown {
    ArmedIs is{ArmedIs::Off};
    ArmDeclared declared{};
    std::optional<ArmPlace> place{};  ///< Where the program last said the arm was, in this run.
    /// The place the arm plans its next move from: the last one it was sent to. Its sensors may be up to 1 mm from it, and it takes a place in this measure.
    std::optional<ArmPlace> plans{};
    std::optional<ArmPlace> toward{}; ///< Where the move that is not over leads, by its sensors,
    std::optional<ArmPlace> sent{};   ///< and the place it was sent to for that.
    std::optional<ArmPlace> from{};   ///< Where the arm was when it was asked.
    std::string last{};               ///< What the last move came to, or why it was refused.
    std::string stopped{};            ///< Why the last run ended, in the words of the program.
    bool cutPower{false};             ///< That the arm stopped is not known: the person has to cut its power.
    bool guided{false};               ///< A person holds the control of the guide down (ADR-028).
    bool fresh{false};                ///< It was armed less than `ArmedArm::settling` ago: no move is taken yet.
    std::uint64_t runs{0};
    std::uint64_t forgotten{0};       ///< Those of them that were of another arm.
    std::optional<ArmPlace> left{};   ///< Where its sensors last said it was in the run that is over: just before the stop.
    bool leftMoving{false};           ///< A move was not over then: the arm went on between that reading and the stop.
    double secondsOver{0.0};          ///< Since that run was over.
    std::string record{};             ///< The file everything is kept in.

    [[nodiscard]] bool live() const noexcept { return is != ArmedIs::Off; }
    /// Whether this arm was armed since it was chosen.
    [[nodiscard]] bool ran() const noexcept { return runs != forgotten; }
};

/// A move that was made: its program said that the arm arrived.
struct ArmMade {
    std::uint64_t number{0};  ///< The first is 1; they go on from one run to the next.
    std::uint64_t run{0};
    std::string way{};        ///< The word of `waysFrom` it was asked by.
    ArmPlace from{};          ///< Where the sensors of the arm said it was when it was asked,
    ArmPlace to{};            ///< where it was sent,
    ArmPlace end{};           ///< and where they said it was when it was over.
    std::chrono::steady_clock::time_point asked{};
    std::chrono::steady_clock::time_point over{};
    double nearer{0.0};       ///< `ArmDeclared::nearer`,
    bool supposed{true};      ///< and `ArmDeclared::supposed`.
    bool guided{false};       ///< A camera chose it, and no person.

    [[nodiscard]] static double between(const ArmPlace& a, const ArmPlace& b) noexcept { return std::hypot(b.x - a.x, b.y - a.y, b.z - a.z); }
    [[nodiscard]] double wanted() const noexcept { return between(from, to); }
    [[nodiscard]] double far() const noexcept { return between(from, end); }
    /// How far the card went, if the sensors are right: it is on the same line from the axis as the point they speak of, nearer to it or further.
    [[nodiscard]] double cardFar() const noexcept {
        const auto card = [this](const ArmPlace& place) {
            const double reach = reachOf(place);
            const double part = reach > 0.0 ? (reach - nearer) / reach : 1.0;
            return ArmPlace{part * place.x, part * place.y, place.z};
        };
        return between(card(from), card(end));
    }
};

/// One move that can be asked from where the arm is.
struct ArmWay {
    std::string_view id;
    std::string_view words;
    ArmPlace to;
    bool offered{false}; ///< It ends well within the box.
};

/// A move of the window: 4 mm, between the 2 and the 5 the program takes, from the place it gives as well as from the one it planned.
inline constexpr double armWayMillimetres = 4.0;
/// The sensors tell about 0.5 mm apart, and an arm that reads beyond the edge is stopped: no move is offered that ends nearer to it.
inline constexpr double armEdgeMillimetres = 1.0;

[[nodiscard]] std::array<ArmWay, 6> waysFrom(const ArmPlace& at) {
    constexpr double far = armWayMillimetres;
    std::array<ArmWay, 6> ways{{{"up", "up", {at.x, at.y, at.z + far}},
                                {"down", "down", {at.x, at.y, at.z - far}},
                                {"away", "away from its base", {at.x, at.y + far, at.z}},
                                {"back", "towards its base", {at.x, at.y - far, at.z}},
                                {"plus", "to +X", {at.x + far, at.y, at.z}},
                                {"minus", "to -X", {at.x - far, at.y, at.z}}}};
    for (ArmWay& way : ways) {
        constexpr double edge = armEdgeMillimetres;
        way.offered = ArmLimits::holds({way.to.x - edge, way.to.y - edge, way.to.z - edge}) && ArmLimits::holds({way.to.x + edge, way.to.y + edge, way.to.z + edge});
    }
    return ways;
}

/// The arm as the window arms it. Every call returns at once.
class ArmedArm {
public:
    using Clock = std::chrono::steady_clock;
    using Starts = std::function<Result<std::unique_ptr<ArmProgram>>()>;

    /// How long ago the loop of the window, which takes its keys, may have turned for the window to be said alive.
    static constexpr std::chrono::milliseconds turning{500};
    /// How long after it is armed no move is taken: its buttons come where others were, under a pointer that may press twice.
    static constexpr std::chrono::milliseconds settling{1000};
    /// How long the program may take to say that it stopped, and may say nothing at all: it looks at an armed arm every second,
    /// may wait half a second for its port to take the stop, and two for the arm to answer it.
    static constexpr std::chrono::milliseconds stopping{4000};

    /// `record` is the file everything is kept in: it is added to, and nothing is armed without it.
    ArmedArm(std::filesystem::path record, Starts starts) : record_{std::move(record)}, starts_{std::move(starts)} { shown_.record = record_.string(); }
    ArmedArm(const ArmedArm&) = delete;
    ArmedArm& operator=(const ArmedArm&) = delete;
    /// The arm is stopped if it was armed, and what is still said of it is kept.
    ~ArmedArm() { end("the window was closed"); }

    [[nodiscard]] ArmedShown shown() const {
        const std::lock_guard lock{mutex_};
        ArmedShown now = shown_;
        now.fresh = fresh();
        now.secondsOver = now.left ? std::chrono::duration<double>(Clock::now() - overAt_).count() : 0.0;
        return now;
    }

    /// What the person says of the arm. It cannot be changed once it is armed.
    [[nodiscard]] Result<void> declare(const ArmDeclared& declared) {
        const std::lock_guard lock{mutex_};
        if (shown_.live()) {
            return fail(ErrorCode::InvalidArgument, "the arm is armed: it is stopped first");
        }
        shown_.declared = declared;
        return {};
    }

    /// Another arm may be chosen: nothing of the runs of this one is said of it. The record keeps them. Not of an arm that is armed, or whose power is to be cut.
    void forget() {
        const std::lock_guard running{running_};
        const std::lock_guard lock{mutex_};
        if (shown_.live() || shown_.cutPower) {
            return;
        }
        shown_ = {.runs = shown_.runs, .forgotten = shown_.runs, .record = shown_.record};
        made_.clear();
    }

    /// Arms it, for one run.
    [[nodiscard]] Result<void> arm() {
        const std::lock_guard running{running_};
        {
            const std::lock_guard lock{mutex_};
            if (shown_.live()) {
                return fail(ErrorCode::InvalidArgument, "the arm is armed already");
            }
            if (shown_.cutPower) {
                return fail(ErrorCode::InvalidArgument, "that the arm stopped is not known: its power is cut first");
            }
            if (!shown_.declared.whole()) {
                return fail(ErrorCode::InvalidArgument, "choose first what is on the arm, and where the card is");
            }
        }
        if (listening_.joinable()) {
            listening_.join(); // of the run before, which is over
        }
        const std::lock_guard lock{mutex_};
        file_ = std::ofstream{record_, std::ios::app};
        keep(std::format("window: armed by a person, who chose what is on the arm: {}. A card on it is {} to be {:.2f} mm nearer to the axis of its base than the point whose place it gives", toolInWords(shown_.declared.tool), shown_.declared.supposed ? "supposed" : "said", *shown_.declared.nearer));
        if (!file_) {
            return fail(ErrorCode::Io, std::format("nothing is armed without its record, and '{}' cannot be written to", record_.string()));
        }
        auto program = starts_();
        if (!program) {
            keep("window: the program was not started: " + program.error().message);
            return std::unexpected(program.error());
        }
        program_ = *std::move(program);
        ++shown_.runs;
        made_.clear();
        shown_.is = ArmedIs::Arming;
        shown_.guided = false;
        shown_.place.reset();
        shown_.plans.reset();
        shown_.sent.reset();
        awaitsPlans_ = false;
        shown_.toward.reset();
        shown_.from.reset();
        shown_.left.reset();
        shown_.last.clear();
        shown_.stopped.clear();
        shown_.cutPower = false;
        begun_ = false;
        told_ = false;
        asked_.clear();
        other_.clear();
        turned_ = Clock::now();
        heard_ = turned_;
        listening_ = std::jthread{[this] { listen(); }};
        give("arm pen");
        return {};
    }

    /// The person cut its power, after a stop that is not known to have been made. Nothing is armed before that.
    void powerCut() {
        const std::lock_guard lock{mutex_};
        if (!shown_.live() && std::exchange(shown_.cutPower, false)) {
            shown_.stopped += "; a person said that they cut its power";
            shown_.left.reset(); // it may be put elsewhere by hand from now on,
            shown_.declared = {}; // and what is on it changed
            keepAfter("window: a person said that they cut its power");
        }
    }

    /// The arm was read again after the run `run`, and this is what was found, in words. One that `wentOn` was not stopped: its power is to be cut.
    void foundAfter(std::uint64_t run, std::string_view found, bool wentOn) {
        const std::lock_guard lock{mutex_};
        if (shown_.live() || shown_.runs != run) {
            return;
        }
        keepAfter(std::format("window: {}{}", found, wentOn ? ". THE ARM WENT ON AFTER THE STOP" : ""));
        if (wentOn) {
            shown_.cutPower = true;
            shown_.stopped += std::format(". THE ARM WENT ON: {}", found);
        }
    }

    /// The moves of the last run that were made, in their order.
    [[nodiscard]] std::vector<ArmMade> made() const {
        const std::lock_guard lock{mutex_};
        return made_;
    }

    /// Adds to the record what something else than the arm says of the run `run`. Nothing when another was begun since.
    void note(std::uint64_t run, std::string_view words) {
        const std::lock_guard lock{mutex_};
        if (shown_.runs != run) {
            return;
        }
        const std::string line = std::format("window: {}", words);
        if (shown_.live()) {
            keep(line);
        } else {
            keepAfter(line);
        }
    }

    /// Asks for one move, one of those of `waysFrom` the place the arm is at.
    [[nodiscard]] Result<void> go(std::string_view way) {
        const std::lock_guard lock{mutex_};
        return goes(way);
    }

    /// The same, that a person asks by holding down the control of the guide: let go on the way, it stops the arm.
    [[nodiscard]] Result<void> goHeld(std::string_view way) {
        const std::lock_guard lock{mutex_};
        if (Clock::now() - turned_ > turning) {
            return fail(ErrorCode::InvalidArgument, "the window does not take its keys");
        }
        return goes(way, true); // said to be held first: let go while the move is prepared, nothing is sent
    }

    /// The page says that a person holds down the control of the guide. Passed on as a sign of life is: when the loop turns too, and by nothing else.
    [[nodiscard]] Result<void> hold() {
        const std::lock_guard lock{mutex_};
        if (!shown_.guided && (shown_.is != ArmedIs::Armed || fresh())) {
            return fail(ErrorCode::InvalidArgument, shown_.is == ArmedIs::Armed ? "it was only just armed: ask again" : "the arm is guided once it is armed, and at rest");
        }
        if (!shown_.live() || shown_.is == ArmedIs::Stopping) {
            return fail(ErrorCode::InvalidArgument, "the arm is stopped");
        }
        if (Clock::now() - turned_ <= turning) {
            const bool first = !std::exchange(shown_.guided, true);
            give("held", first);
        }
        return shown_.guided ? Result<void>{} : fail(ErrorCode::InvalidArgument, "the window does not take its keys");
    }
    /// They let it go. The program stops an arm that moves.
    void release() {
        const std::lock_guard lock{mutex_};
        if (std::exchange(shown_.guided, false) && shown_.live() && shown_.is != ArmedIs::Stopping) {
            give("released");
        }
    }
    /// Asks for a move that a camera chose, as a way along X and Z from where the arm is, from an image that was taken then.
    [[nodiscard]] Result<void> goGuided(double x, double z, Clock::time_point image) {
        const std::lock_guard lock{mutex_};
        if (!shown_.guided || shown_.is != ArmedIs::Armed || !shown_.place || !shown_.plans) {
            return fail(ErrorCode::InvalidArgument, "the arm is not guided, or is not at rest");
        }
        const auto well = [&](const ArmPlace& from) {
            constexpr double edge = armEdgeMillimetres;
            return ArmLimits::holds({from.x + x - edge, from.y - edge, from.z + z - edge}) && ArmLimits::holds({from.x + x + edge, from.y + edge, from.z + z + edge});
        };
        if (!well(*shown_.place) || !well(*shown_.plans)) {
            return fail(ErrorCode::InvalidArgument, "the target leads out of the box of the arm");
        }
        const ArmPlace sent = sends("guided", {shown_.place->x + x, shown_.place->y, shown_.place->z + z});
        going_.guided = true;
        give(std::format("go {:.2f} {:.2f} {:.2f} seen {}", sent.x, sent.y, sent.z, std::chrono::floor<std::chrono::milliseconds>(image.time_since_epoch()).count()));
        return {};
    }

    /// Stops it. Nothing happens when it is not armed.
    void stop(std::string_view why) {
        const std::lock_guard lock{mutex_};
        stopIt(why);
    }

    /// The loop of the window that takes its keys has turned.
    void turned() {
        const std::lock_guard lock{mutex_};
        turned_ = Clock::now();
    }

    /// The page of the window has asked, which it does several times a second. It is only passed on when the loop turns too: a page
    /// that goes on in a window that takes no key any more is no sign of life. Nothing else says to the program that the window is alive.
    void seen() {
        const std::lock_guard lock{mutex_};
        if (shown_.live() && shown_.is != ArmedIs::Stopping && Clock::now() - turned_ <= turning) {
            give("alive", false);
        }
    }

    /// Stops it and waits until its program said the last of it.
    void end(std::string_view why) {
        const std::lock_guard running{running_};
        {
            const std::lock_guard lock{mutex_};
            stopIt(why);
        }
        if (listening_.joinable()) {
            listening_.join(); // it waits for the program, for a bounded time
        }
    }

private:
    // What follows is called under the mutex.

    /// Asks for one of the moves of the window. Under the mutex.
    [[nodiscard]] Result<void> goes(std::string_view way, bool held = false) {
        if (shown_.is != ArmedIs::Armed || !shown_.place) {
            return fail(ErrorCode::InvalidArgument, shown_.is == ArmedIs::Moving ? "the last move is not over" : "the arm is not armed");
        }
        if (!shown_.plans) {
            return fail(ErrorCode::InvalidArgument, "the arm did not say which place it plans from");
        }
        if (fresh()) {
            return fail(ErrorCode::InvalidArgument, "it was only just armed: ask again");
        }
        if (shown_.guided) {
            return fail(ErrorCode::InvalidArgument, "the arm is guided: the control is let go first");
        }
        const auto ways = waysFrom(*shown_.place);
        const auto chosen = std::ranges::find(ways, way, &ArmWay::id);
        if (chosen == ways.end() || !chosen->offered) {
            return fail(ErrorCode::InvalidArgument, "this move is not offered from where the arm is");
        }
        const ArmPlace sent = sends(chosen->id, chosen->to);
        if (held) {
            shown_.guided = true;
            give("held", true);
        }
        give(std::format("go {:.2f} {:.2f} {:.2f}{}", sent.x, sent.y, sent.z, held ? " by hand" : ""));
        return {};
    }

    /// A move begins, to a place by its sensors. Gives the one it is sent to for that.
    [[nodiscard]] ArmPlace sends(std::string_view way, const ArmPlace& to) {
        going_ = {.run = shown_.runs, .way = std::string{way}, .from = *shown_.place, .to = to, .asked = Clock::now(), .nearer = shown_.declared.nearer.value_or(0.0), .supposed = shown_.declared.supposed};
        shown_.is = ArmedIs::Moving;
        shown_.toward = to;
        shown_.from = shown_.place;
        // From the place it plans from, and not from its sensors: sent to what these say, it would go aside by what they are apart, at each move again.
        const ArmPlace& plans = *shown_.plans;
        const ArmPlace& at = *shown_.place;
        const ArmPlace sent{plans.x + (to.x - at.x), plans.y + (to.y - at.y), plans.z + (to.z - at.z)};
        shown_.sent = sent;
        shown_.last.clear();
        return sent;
    }

    [[nodiscard]] bool fresh() const { return shown_.live() && Clock::now() - armedAt_ < settling; }

    void keep(std::string_view line) { file_ << std::format("{:%FT%TZ} {}", std::chrono::floor<std::chrono::milliseconds>(std::chrono::system_clock::now()), line) << std::endl; }

    /// The same, when the run is over and its record closed.
    void keepAfter(std::string_view line) {
        std::ofstream file{record_, std::ios::app};
        std::swap(file, file_);
        keep(line);
        std::swap(file, file_);
    }

    void give(std::string_view line, bool kept = true) {
        if (kept) {
            keep(std::format("window: asks '{}'", line));
        }
        if (!file_ || !program_->tell(line)) {
            // The one sure way to stop it that is left.
            shown_.is = ArmedIs::Stopping;
            since_ = Clock::now();
            program_->leave();
        }
    }

    void stopIt(std::string_view why) {
        if (!shown_.live() || shown_.is == ArmedIs::Stopping) {
            return;
        }
        keep(std::format("window: stops it: {}", why));
        shown_.is = ArmedIs::Stopping;
        since_ = Clock::now();
        if (!program_->tell("stop")) {
            program_->leave();
        }
    }

    void heard(const std::string& whole) {
        // A line of the program begins with its time; what else it writes, such as why it did not start, does not.
        const bool dated = whole.size() > 25 && whole[10] == 'T' && whole[23] == 'Z' && whole[24] == ' ';
        if (dated) {
            file_ << whole << std::endl;
        } else {
            keep("program: " + whole);
            other_ = whole;
        }
        if (!file_) {
            stopIt("its record cannot be written any more");
        }
        if (!dated) {
            return;
        }
        begun_ = true;
        const std::string_view line = std::string_view{whole}.substr(25);
        if (line.starts_with("sending ")) {
            asked_ = line.substr(8);
            awaitsPlans_ = asked_ == "M114";
        } else if (line.starts_with("received ") && awaitsPlans_) {
            // The first place of that answer is the one it plans from; the second repeats it, or comes from the sensors while it moves (ADR-026).
            if (const auto place = placeOf(line.substr(9))) {
                shown_.plans = place;
                awaitsPlans_ = false;
            }
        } else if (line.starts_with("received ") && asked_ == "M895") {
            if (const auto place = placeOf(line.substr(9))) {
                shown_.place = place;
            }
        } else if (line.starts_with("armed ")) {
            armedAt_ = Clock::now();
            if (shown_.is == ArmedIs::Arming) {
                shown_.is = ArmedIs::Armed;
            }
        } else if (line.starts_with("arrived ") || line.starts_with("refused: ")) {
            shown_.last = line;
            if (line.starts_with("arrived ") && shown_.toward && shown_.place) {
                going_.number = ++numbered_;
                going_.end = placeOf(line.substr(8)).value_or(*shown_.place);
                going_.over = Clock::now();
                made_.push_back(going_);
            }
            shown_.toward.reset();
            shown_.sent.reset();
            shown_.from.reset();
            if (shown_.is == ArmedIs::Moving) {
                shown_.is = ArmedIs::Armed;
            }
        } else if (line.starts_with("stopped: ")) {
            told_ = true;
            shown_.stopped = line.substr(9);
            shown_.cutPower = line.contains("cut the power");
        }
    }

    /// "X:0.00 Y:300.00 Z:0.00"
    [[nodiscard]] static std::optional<ArmPlace> placeOf(std::string_view line) {
        std::array<double, 3> values{};
        for (std::size_t i = 0; i < values.size(); ++i) {
            const std::size_t at = line.find(std::array{"X:", "Y:", "Z:"}[i]);
            if (at == std::string_view::npos) {
                return std::nullopt;
            }
            const auto [end, wrong] = std::from_chars(line.data() + at + 2, line.data() + line.size(), values[i]);
            if (wrong != std::errc{} || !std::isfinite(values[i])) {
                return std::nullopt;
            }
        }
        return ArmPlace{values[0], values[1], values[2]};
    }

    /// Keeps what the program says until it is over. On a thread of its own.
    void listen() {
        for (;;) {
            const ArmProgram::Said said = program_->said(std::chrono::milliseconds{50});
            const std::lock_guard lock{mutex_};
            const auto now = Clock::now();
            if (said.line) {
                heard_ = now;
                heard(*said.line);
            }
            const bool mute = now - heard_ > stopping;
            const bool late = mute || (shown_.is == ArmedIs::Stopping && now - since_ > stopping);
            if (!said.ended && !late) {
                continue;
            }
            if (!told_) {
                // It ended, or does not end, without a word of the stop.
                shown_.cutPower = begun_ || late;
                shown_.stopped = mute     ? "its program says nothing any more"
                                 : late   ? "its program does not say that it stopped it"
                                 : begun_ ? "its program ended without saying that it stopped it"
                                          : "its program ended before anything was sent to the arm" + (other_.empty() ? std::string{} : ": " + other_);
            }
            keep(std::format("window: the run is over: {}{}", shown_.stopped, shown_.cutPower ? ". THAT THE ARM STOPPED IS NOT KNOWN" : ""));
            shown_.is = ArmedIs::Off;
            shown_.guided = false;
            shown_.left = shown_.place;
            shown_.leftMoving = shown_.toward.has_value();
            overAt_ = now;
            shown_.place.reset(); // where it is after a stop is not known
            shown_.toward.reset();
            shown_.from.reset();
            program_.reset();
            file_.close();
            return;
        }
    }

    std::filesystem::path record_;
    Starts starts_;
    std::mutex running_;       ///< Held to arm and to end: one at a time.
    mutable std::mutex mutex_; ///< Of all that follows. `program_` is only replaced when nothing listens.
    ArmedShown shown_;
    std::vector<ArmMade> made_;    ///< Of the last run.
    bool awaitsPlans_{false};      ///< The arm was asked which place it plans from, and did not say yet.
    ArmMade going_;                ///< The move that was asked last.
    std::uint64_t numbered_{0};
    std::ofstream file_;
    std::unique_ptr<ArmProgram> program_;
    Clock::time_point turned_{};
    Clock::time_point since_{}; ///< When the stop was asked for.
    Clock::time_point heard_{}; ///< When the program last said something.
    Clock::time_point armedAt_{};
    Clock::time_point overAt_{}; ///< When the last run was over.
    std::string asked_;         ///< What the program last sent to the arm.
    std::string other_;         ///< What it last said that is no line of a run.
    bool begun_{false};         ///< The program gave a line of this run, which it does before it sends anything: from then on the arm may be armed.
    bool told_{false};          ///< It said that it stopped.
    std::jthread listening_;    ///< Last: it is joined before what it uses goes.
};

/// "armed", in the words of the panel of the real arm.
[[nodiscard]] std::string_view armedInWords(ArmedIs is) noexcept {
    switch (is) {
    case ArmedIs::Off: return "not armed";
    case ArmedIs::Arming: return "BEING ARMED";
    case ArmedIs::Armed: return "ARMED, still";
    case ArmedIs::Moving: return "ARMED, MOVING";
    case ArmedIs::Stopping: return "BEING STOPPED";
    }
    return "";
}

} // namespace worldbolt::app
