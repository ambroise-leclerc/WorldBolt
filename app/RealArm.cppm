// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.realarm
// Role: a real arm in the window of a session (ADR-025, points 19 and 20). It is read beside the
//       session, on a thread of its own, once when the window opens, again each time a person asks,
//       and once some time after a run that moved it was stopped: its port is opened, the questions of the list are asked, and its port is closed. Its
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
import worldbolt.app.cardwatch;
import worldbolt.app.cardguide;
import worldbolt.app.armguide;
import worldbolt.app.armdevices;
import worldbolt.card;
import worldbolt.app.shown;
import worldbolt.app.devices;

export namespace worldbolt::app {

/// What can be chosen, and what is. Nothing is opened of it.
struct ArmChoosing {
    PluggedDevices plugged;
    ArmChoice choice;
    std::string cameraGone{}; ///< The name of the camera that was chosen and is not plugged in: that is no choice of having none.

    /// What is missing before it can be connected, or nothing.
    [[nodiscard]] std::string missing() const {
        return plugged.arms.empty()                                   ? "No arm is plugged in, or its power is off. It appears here once it is."
               : choice.arm.path.empty()                              ? "Choose the arm. Nothing is opened before you press Connect."
               : !cameraGone.empty()                                  ? "The camera that was chosen is not plugged in: plug it in, choose another, or choose to have none."
               : !choice.camera.path.empty() && !cardSideOf(choice.side) ? "Type what you measured on the paper between the middles of two neighbouring discs, or choose no camera."
                                                                      : "";
    }
};

/// A real arm as the window shows it.
struct RealArmShown {
    std::string port;
    std::optional<ArmPlace> toward{}; ///< Where its moves would lead, when it was asked on the command line.
    bool reading{false};              ///< It is being asked now: what follows is of the reading before.
    std::uint64_t readings{0};        ///< Those that are over, whether they went to their end or not.
    std::optional<ArmRead> last{};    ///< What the last one that is over gave.
    double secondsAgo{0.0};           ///< Since it was asked where it is, or since the reading was over when it did not say.
    std::optional<ArmedShown> armed{}; ///< What the program that moves it says, when one was named.
    std::optional<double> looksIn{};   ///< It was stopped, and is asked where it is, by itself, in so many seconds.
    std::string after{};               ///< What that reading found, in words, or nothing.
    std::vector<ArmMade> made{};       ///< The moves of its last run.
    std::optional<GuideShown> guide{};      ///< What leads it to a target, when a camera watches it (ADR-028),
    std::string guideLacks{};               ///< what has to be before it can, or nothing,
    std::string_view guideLearns{};         ///< and the move by which it learns, when that is what it lacks.
    std::optional<CardWatchShown> camera{}; ///< The camera that watches it, when one was named.
    std::optional<ArmChoosing> choosing{}; ///< It is still to be chosen: nothing is opened.
    bool fromList{false};                  ///< It is chosen in the window, and not on the command line.

    [[nodiscard]] bool live() const noexcept { return armed && armed->live(); }
};

/// Reads a real arm when it is asked, and keeps what the last reading gave. The one who asks does not wait.
class RealArm {
public:
    /// Opens the way to the arm for one reading, which closes it.
    using Opens = std::function<Result<ArmReader>()>;

    /// How long after a run it is asked where it is: an arm that was not stopped has then ended its move, which takes a second.
    static constexpr std::chrono::milliseconds lookingAfter{3000};
    /// How far from where it was at the stop it may be found. The sensors go by steps of up to 0.3 mm, and this is what the program that moves it allows an arm at rest.
    static constexpr double stillMillimetres = 1.0;
    /// How much further when it was stopped while it moved: its place is read every 0.2 s, and a stop may come 0.3 s after the last one was, the time of its answer in it.
    static constexpr double onItsWayMillimetres = 0.3 * ArmLimits::feed / 60.0;

    /// `armed` is what moves it, or nothing: it then cannot be armed.
    RealArm(std::string port, std::optional<ArmPlace> toward, Opens opens, ArmedArm* armed = nullptr, std::chrono::milliseconds after = lookingAfter) : opens_{std::move(opens)}, armed_{armed}, wait_{after} {
        shown_.port = std::move(port);
        shown_.toward = toward;
    }
    RealArm(const RealArm&) = delete;
    RealArm& operator=(const RealArm&) = delete;
    /// A reading that runs ends first: each of its waits is bounded.
    ~RealArm() = default;

    [[nodiscard]] ArmedArm* moves() const noexcept { return armed_; }

    /// A camera that watches it, told before anything is shown of it.
    void watchedBy(const CardWatch& camera) { camera_ = std::shared_ptr<const CardWatch>{std::shared_ptr<void>{}, &camera}; }

    /// What may guide it, told before anything is shown of it. The camera tells it of each image.
    void guidedBy(ArmGuide& guide) { guide_ = &guide; }

    /// A person holds down the control of the guide: said several times a second by the page. Each time it is pressed has a number, larger than the one
    /// before: what is said of one that was let go, and comes late, guides nothing.
    [[nodiscard]] Result<void> hold(std::uint64_t press) {
        const std::lock_guard holding{holding_};
        if (guide_ == nullptr || press <= let_) {
            return fail(ErrorCode::InvalidArgument, guide_ == nullptr ? "nothing guides this arm" : "the control was let go");
        }
        if (held_ != 0 && press != held_) { // that the one before was let go is still on its way
            let_ = held_;
            guide_->lets();
        }
        auto held = holdsOrTeaches();
        held_ = held ? press : 0;
        if (!held) {
            let_ = press; // it is pressed again to begin again
        }
        return held;
    }
    void letGoOfGuide(std::uint64_t press) {
        const std::lock_guard holding{holding_};
        let_ = std::max(let_, press);
        if (guide_ != nullptr && press >= held_) { // not that of a time before, which comes late
            held_ = 0;
            guide_->lets();
        }
    }

    /// Gives what is plugged in.
    using Lists = std::function<PluggedDevices()>;
    /// Told what a person chose, once they press Connect: gives the camera that then watches the arm, or nothing.
    using Connects = std::function<std::shared_ptr<const CardWatch>(const ArmChoice&)>;

    /// The arm is chosen in the window, told before anything is shown of it. `last` is what was chosen the last time.
    void chooses(Lists lists, Connects connects, std::optional<ArmChoice> last) {
        const std::lock_guard asking{asking_};
        lists_ = std::move(lists);
        connects_ = std::move(connects);
        cameraSaid_ = last && last->camera.path.empty();
        wanted_ = std::move(last).value_or(ArmChoice{});
        const std::lock_guard lock{mutex_};
        shown_.fromList = true;
        shown_.port = "nothing is opened yet";
        shown_.choosing.emplace();
    }
    /// Looks at what is plugged in while it is to be chosen. To be called often, by the page.
    void lookAround() {
        const std::lock_guard asking{asking_};
        if (!shown().choosing) {
            return;
        }
        PluggedDevices plugged = lists_();
        const std::lock_guard lock{mutex_};
        ArmChoosing& now = *shown_.choosing;
        if (lookedAround_ && plugged == now.plugged) {
            return;
        }
        // One that was chosen and is no longer there may come back; no other is taken for it.
        if (!std::ranges::contains(plugged.arms, now.choice.arm)) {
            if (!now.choice.arm.path.empty()) {
                wanted_.arm = now.choice.arm;
            }
            now.choice.arm = firstOf(plugged.arms, wanted_.arm);
        }
        // No camera is an answer too, once it was given.
        const bool none = now.choice.camera.path.empty() && cameraSaid_;
        if (!none && !std::ranges::contains(plugged.cameras, now.choice.camera)) {
            if (!now.choice.camera.path.empty()) {
                wanted_.camera = now.choice.camera;
            }
            now.choice.camera = firstOf(plugged.cameras, wanted_.camera);
        }
        now.cameraGone = !none && now.choice.camera.path.empty() ? wanted_.camera.name : "";
        if (now.choice.side.empty() && !lookedAround_) {
            now.choice.side = wanted_.side;
        }
        lookedAround_ = true;
        now.plugged = std::move(plugged);
    }
    /// `what` is "arm", "camera" or "side".
    [[nodiscard]] Result<void> choose(std::string_view what, const std::string& value) {
        const std::lock_guard asking{asking_};
        const std::lock_guard lock{mutex_};
        if (!shown_.choosing) {
            return fail(ErrorCode::InvalidArgument, "nothing is to be chosen now");
        }
        ArmChoosing& now = *shown_.choosing;
        if (what == "side") {
            now.choice.side = cardSideOf(value) ? value : "";
            return {};
        }
        if (what != "arm" && what != "camera") {
            return fail(ErrorCode::InvalidArgument, std::format("nothing to choose is named '{}'", what));
        }
        const auto& among = what == "arm" ? now.plugged.arms : now.plugged.cameras;
        const auto found = std::ranges::find(among, value, &PluggedDevice::path);
        if (found == among.end() && (what == "arm" || !value.empty())) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' is not plugged in", value));
        }
        (what == "arm" ? now.choice.arm : now.choice.camera) = found == among.end() ? PluggedDevice{} : *found;
        if (what == "camera") {
            now.cameraGone.clear();
        }
        cameraSaid_ = what == "camera" ? found == among.end() : cameraSaid_;
        return {};
    }
    /// What was chosen is used from now on: what was given, for the next time. The arm is then read, by the one who asks.
    [[nodiscard]] Result<ArmChoice> connect() {
        const std::lock_guard asking{asking_};
        const auto choosing = shown().choosing;
        if (!choosing) {
            return fail(ErrorCode::InvalidArgument, "nothing is to be chosen now");
        }
        if (const std::string missing = choosing->missing(); !missing.empty()) {
            return fail(ErrorCode::InvalidArgument, missing);
        }
        // What was unplugged since it was listed is not opened: another device may have its place.
        if (const PluggedDevices now = lists_(); !std::ranges::contains(now.arms, choosing->choice.arm) || (!choosing->choice.camera.path.empty() && !std::ranges::contains(now.cameras, choosing->choice.camera))) {
            return fail(ErrorCode::InvalidArgument, "what was chosen is no longer plugged in: choose again");
        }
        auto camera = connects_(choosing->choice);
        wanted_ = choosing->choice;
        const std::lock_guard lock{mutex_};
        camera_ = std::move(camera);
        shown_.port = choosing->choice.arm.path;
        shown_.choosing.reset();
        shown_.last.reset();
        shown_.after.clear();
        return choosing->choice;
    }
    /// Lets go of both, to choose again. Not of an arm that is armed, read, or about to be read by itself.
    [[nodiscard]] Result<void> letGo() {
        std::shared_ptr<const CardWatch> camera; // it ends while what is shown is not locked: its last image is waited for
        const std::lock_guard asking{asking_};
        if (const RealArmShown now = shown(); !now.fromList || now.choosing || now.live() || now.reading || now.looksIn || (now.armed && now.armed->cutPower)) {
            return fail(ErrorCode::InvalidArgument, "the real arm is armed or being read, or was not chosen here: another is not chosen now");
        }
        {
            const std::lock_guard lock{mutex_};
            camera.swap(camera_);
            shown_.choosing.emplace().choice = wanted_;
            shown_.port = "nothing is opened yet";
            shown_.last.reset();
            shown_.after.clear();
        }
        camera.reset(); // it says in the record what it had still to say, before the moves are forgotten
        if (armed_ != nullptr) {
            armed_->forget();
        }
        return {};
    }

    /// What is on the arm: "holder", "nothing" or, not said, "". Where the card is goes back to what is supposed of it.
    [[nodiscard]] Result<void> mount(std::string_view tool) {
        const std::lock_guard asking{asking_};
        if (armed_ == nullptr || shown().choosing) {
            return fail(ErrorCode::InvalidArgument, "what is on an arm is said once it is connected");
        }
        if (tool != "holder" && tool != "nothing" && !tool.empty()) {
            return fail(ErrorCode::InvalidArgument, std::format("nothing that can be on the arm is named '{}'", tool));
        }
        return armed_->declare(ArmDeclared::with(tool == "holder" ? ArmTool::PenHolder : tool == "nothing" ? ArmTool::Nothing : ArmTool::Unsaid));
    }
    /// How far the card is from the axis of the base, in millimetres, as it was measured where the arm is now: once it was read.
    [[nodiscard]] Result<void> cardAt(std::string_view text) {
        const std::lock_guard asking{asking_};
        const RealArmShown now = shown();
        if (armed_ == nullptr || now.choosing || !now.last || !now.last->sensed || now.armed->declared.tool == ArmTool::Unsaid) {
            return fail(ErrorCode::InvalidArgument, "where the card is is said once the arm was read, and what is on it chosen");
        }
        double far = 0.0;
        const auto [end, wrong] = std::from_chars(text.data(), text.data() + text.size(), far);
        const bool is = wrong == std::errc{} && end == text.data() + text.size() && far >= 50.0 && far <= 500.0;
        return armed_->declare({.tool = now.armed->declared.tool, .nearer = is ? std::optional{reachOf(*now.last->sensed) - far} : std::nullopt, .supposed = false});
    }

    /// Arms it, by the program that moves it. Not while it is read: its port is for one alone.
    [[nodiscard]] Result<void> arm() {
        const std::lock_guard asking{asking_};
        if (armed_ == nullptr) {
            return fail(ErrorCode::InvalidArgument, "no program that moves the arm was named: it cannot be armed");
        }
        if (shown().choosing) {
            return fail(ErrorCode::InvalidArgument, "no real arm was chosen: it cannot be armed");
        }
        if (shown().reading) {
            return fail(ErrorCode::InvalidArgument, "the real arm is being read: it is armed after that");
        }
        if (const auto now = shown(); now.camera && now.camera->measuring) {
            return fail(ErrorCode::InvalidArgument, "the camera still measures the last move: a run that begins would leave it without a measure");
        }
        auto armed = armed_->arm();
        if (armed) {
            const std::lock_guard lock{mutex_};
            shown_.last.reset(); // where it was before it was armed says nothing of where it is after
            shown_.after.clear();
        }
        return armed;
    }

    /// Starts a reading. False when one runs, or when it is armed: the arm is not asked twice at once.
    bool read() { return read(std::nullopt); }

    /// An answer to the stop does not say that the arm stands still: once, some time after each run, it is asked where it is. To be called often, by
    /// the page: it returns at once. Nothing is asked of an arm whose power is to be cut, which says so already, nor of one that was not heard in that run.
    void lookAfterStop() {
        if (armed_ == nullptr) {
            return;
        }
        const ArmedShown run = armed_->shown();
        if (due(run) && run.secondsOver >= std::chrono::duration<double>(wait_).count()) {
            read(run);
        }
    }

private:
    /// Guides, once the moves of the run taught the directions of the arm in the image. Until then, what is held is a move that teaches them.
    [[nodiscard]] Result<void> holdsOrTeaches() {
        if (guide_->shown().held) {
            return guide_->holds(fail(ErrorCode::InvalidArgument, "it is held already"));
        }
        std::shared_ptr<const CardWatch> camera;
        {
            const std::lock_guard lock{mutex_};
            camera = camera_;
        }
        if (camera == nullptr || armed_ == nullptr) {
            return fail(ErrorCode::InvalidArgument, "no camera watches the arm");
        }
        const CardWatchShown seen = camera->shown();
        if (seen.measuring) {
            return fail(ErrorCode::InvalidArgument, "the camera still measures the last move");
        }
        const GuideTaught taught = taughtBy(armed_->made(), seen.moves);
        const ArmedShown arm = armed_->shown();
        const std::string_view way = arm.place ? toTeach(taught, *arm.place) : std::string_view{};
        return way.empty() ? guide_->holds(directionsFrom(taught)) : guide_->teaches(way);
    }

    [[nodiscard]] bool due(const ArmedShown& run) const { return !run.live() && !run.cutPower && run.left && run.runs != looked_; }

    /// `run` is the one after which the arm is looked at, or nothing when a person asks.
    bool read(std::optional<ArmedShown> run) {
        const std::lock_guard asking{asking_};
        if (armed_ != nullptr) {
            const ArmedShown now = armed_->shown();
            // Two pages may have found the same run due: it is looked at again here, where one asks at a time.
            if (now.live() || (run && (now.runs != run->runs || !due(now)))) {
                return false;
            }
        }
        {
            const std::lock_guard lock{mutex_};
            if (shown_.reading || shown_.choosing) {
                return false;
            }
            shown_.reading = true;
            if (run) {
                looked_ = run->runs;
            }
        }
        thread_ = std::jthread{[this, run = std::move(run)] {
            ArmRead gave;
            if (auto reader = opens_(); reader) {
                gave = readOf(*std::move(reader));
            } else {
                gave.stopped = reader.error();
            }
            std::string after;
            if (run) {
                // Said before the reading is: until then the arm cannot be armed.
                const double seconds = armed_->shown().secondsOver;
                const double apart = gave.sensed ? std::hypot(gave.sensed->x - run->left->x, gave.sensed->y - run->left->y, gave.sensed->z - run->left->z) : 0.0;
                after = gave.sensed ? std::format("{:.0f} s after the stop, its sensors were {:.2f} mm from where they were just before it", seconds, apart)
                                    : std::format("{:.0f} s after the stop, it did not say where its sensors were: that it stands still is not known", seconds);
                armed_->foundAfter(run->runs, after, apart > stillMillimetres + (run->leftMoving ? onItsWayMillimetres : 0.0));
            }
            const std::lock_guard lock{mutex_};
            if (run) {
                shown_.after = std::move(after);
            }
            since_ = gave.place ? gave.placeAsked : std::chrono::steady_clock::now();
            shown_.last = std::move(gave);
            ++shown_.readings;
            shown_.reading = false;
        }};
        return true;
    }

public:
    [[nodiscard]] RealArmShown shown() const {
        const std::lock_guard lock{mutex_};
        RealArmShown now = shown_;
        if (armed_ != nullptr) {
            now.armed = armed_->shown();
            now.made = armed_->made();
            if (due(*now.armed) && !now.reading) {
                now.looksIn = std::max(std::chrono::duration<double>(wait_).count() - now.armed->secondsOver, 0.0);
            }
        }
        if (camera_ != nullptr) {
            now.camera = camera_->shown();
            if (guide_ != nullptr && now.armed) {
                now.guide = guide_->shown();
                const GuideTaught taught = taughtBy(now.made, now.camera->moves);
                const auto directions = directionsFrom(taught);
                now.guideLearns = now.armed->place ? toTeach(taught, *now.armed->place) : std::string_view{};
                now.guideLacks = !directions ? directions.error().message : !now.camera->both() ? "both cards have to be seen" : "";
            }
        }
        if (now.last) {
            now.secondsAgo = std::chrono::duration<double>(std::chrono::steady_clock::now() - since_).count();
        }
        return now;
    }

private:
    Opens opens_;
    ArmedArm* armed_;
    ArmGuide* guide_{nullptr};
    std::mutex holding_;
    std::uint64_t let_{0};           ///< The last time the control was pressed that is over, and
    std::uint64_t held_{0};          ///< the one that is not, or none. Under `holding_`.
    std::shared_ptr<const CardWatch> camera_; ///< Under the mutex.
    Lists lists_;                    ///< Under `asking_`, as the three that follow.
    Connects connects_;
    ArmChoice wanted_;               ///< What was chosen last, here or the last time: it is shown as chosen as soon as it is plugged in.
    bool cameraSaid_{false};         ///< The person chose to have no camera.
    bool lookedAround_{false};
    std::chrono::milliseconds wait_;
    std::atomic<std::uint64_t> looked_{0}; ///< The last run after which it was asked where it is.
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
            if (armed.plans) {
                rows.emplace_back("Plans from", std::format("X{:.2f} Y{:.2f} Z{:.2f}: the place it was sent to last, in its own measure", armed.plans->x, armed.plans->y, armed.plans->z));
            }
            if (armed.sent) {
                rows.emplace_back("Going to", std::format("X{:.2f} Y{:.2f} Z{:.2f} in its own measure, sent with F{:.0f}: {:.0f} mm/s (ADR-026)", armed.sent->x, armed.sent->y, armed.sent->z, ArmLimits::feed, ArmLimits::feed / 60.0));
            }
        }
        if (!armed.last.empty()) {
            rows.emplace_back("Last move", armed.last);
        }
        if (!armed.live() && armed.ran()) {
            rows.emplace_back("Stopped", armed.stopped + (armed.cutPower ? ". CUT ITS POWER: that it stopped is not known" : ""));
        }
        if (!armed.live() && !arm.after.empty()) {
            rows.emplace_back("After it", arm.after);
        }
        rows.emplace_back("Kept in", armed.record + ": everything that is sent, received, refused or asked, with its time");
        if (armed.live()) {
            return rows; // what a reading gave before is of no use while it moves
        }
    }
    if (!arm.last) {
        rows.emplace_back("Read", arm.reading ? "it is being asked" : arm.armed && arm.armed->ran() ? "not since it was armed: where it is now is not known" : "not yet");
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
    std::string place; ///< "main", "check", "choose", "again", "leave", or the name of a move: up, down, away, back, plus, minus.
    std::string label; ///< Its second line, after a line feed, says more.
    bool enabled{false};
    bool check{false}; ///< It is ticked, and not pressed.
    bool ticked{false};
    std::string value{}; ///< Of what is chosen among `choices`, or typed.
    std::vector<std::pair<std::string, std::string>> choices{}; ///< Each with the words that stand for it.
    bool number{false}; ///< It is typed, a number.
    bool held{false};   ///< It acts for as long as it is held down.
};

/// The screen from which a real arm is armed and moved: one step at a time, and what to do now.
struct ArmBench {
    static constexpr std::array<std::string_view, 4> steps{"Read", "Tool", "Arm", "Move"};
    std::size_t step{0};
    std::string state; ///< "Not armed"
    bool live{false};  ///< It is armed, or being stopped.
    bool alert{false}; ///< Its power has to be cut.
    std::string told;  ///< What to do now, or what goes on.
    std::vector<std::pair<std::string, std::string>> axes; ///< Where the arm is, by its sensors, in millimetres.
    std::string place; ///< Since when that is known, and how far its sensors are from what it says.
    std::string way;   ///< "Up, 4 mm", while it moves.
    std::string made;  ///< "1.4 mm made, 4.0 asked": the first by its sensors.
    double part{0.0};  ///< The first over the second, from 0 to 1.
    std::vector<std::array<std::string, 6>> moves; ///< The last three of the run, the last one first: its way, then what was asked, what the arm says, what that makes where the card is, what the camera saw and how far apart those two are.
    std::string each;  ///< The length of each move that is offered.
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

/// The word of a move on its button, and the axis it goes along.
struct ArmWayNamed {
    std::string_view id;
    std::string_view label;
    char axis;
};
inline constexpr std::array<ArmWayNamed, 6> armWaysNamed{{{"up", "Up", 'Z'}, {"down", "Down", 'Z'}, {"away", "Away", 'Y'}, {"back", "Towards", 'Y'}, {"plus", "To +X", 'X'}, {"minus", "To -X", 'X'}}};

/// What the camera saw of a move, or nothing when it did not say yet.
[[nodiscard]] const CardMove* seenOf(const RealArmShown& arm, std::uint64_t number) {
    if (!arm.camera) {
        return nullptr;
    }
    const auto found = std::ranges::find(arm.camera->moves, number, &CardMove::number);
    return found != arm.camera->moves.end() ? &*found : nullptr;
}

/// The screen of an arm that a program can move. `paused` and `over` are those of the session, without which it is not armed.
[[nodiscard]] ArmBench armBench(const RealArmShown& arm, bool paused, bool over) {
    ArmBench bench;
    const ArmedShown armed = arm.armed.value_or(ArmedShown{});
    const auto shows = [&bench](const ArmPlace& place) { bench.axes = {{"X", std::format("{:.2f}", place.x)}, {"Y", std::format("{:.2f}", place.y)}, {"Z", std::format("{:.2f}", place.z)}}; };
    // "ARMED, MOVING" shouts where it is read among other things. Here it has a place of its own.
    const auto sentence = [](std::string_view words) {
        std::string said{words};
        std::transform(said.begin() + 1, said.end(), said.begin() + 1, [](unsigned char letter) { return static_cast<char>(std::tolower(letter)); });
        return said;
    };
    // Its last moves, and what the camera saw of them.
    const bool measuring = arm.camera && arm.camera->measuring;
    const auto told = [](double value) { return std::format("{:.2f}", value); };
    for (const ArmMade& move : arm.made | std::views::reverse | std::views::take(3)) {
        const CardMove* const seen = seenOf(arm, move.number);
        const bool saw = seen != nullptr && seen->way;
        const auto named = std::ranges::find(armWaysNamed, move.way, &ArmWayNamed::id);
        bench.moves.push_back({std::string{named == armWaysNamed.end() ? "Guided" : named->label}, told(move.wanted()), told(move.far()), told(move.cardFar()), saw ? told(seen->way->far()) : "-",
                               saw ? told(std::abs(seen->way->far() - move.cardFar())) : "-"});
    }
    bench.live = armed.live();
    bench.alert = !bench.live && armed.cutPower;
    bench.state = bench.alert ? "CUT ITS POWER" : bench.live ? sentence(armedInWords(armed.is)) : "Not armed";
    if (bench.live) {
        bench.step = armed.is == ArmedIs::Arming ? 2 : 3;
        if (armed.place) {
            shows(*armed.place);
            bench.place = armed.is == ArmedIs::Moving ? "By its sensors: up to 2 mm off its target at the end." : "By its sensors.";
        }
        const bool guided = arm.guide && arm.guide->held;
        const bool teaching = guided && arm.guide->teaching;
        if (arm.guide && !teaching && (guided || (!arm.made.empty() && arm.made.back().guided))) {
            bench.axes = {{"Left to go", arm.guide->left ? told(*arm.guide->left) : "-"}};
            bench.place = guided && !arm.guide->done ? std::format("By the newest image. {} move{} so far.", arm.guide->moves, arm.guide->moves == 1 ? "" : "s") : arm.guide->said + ".";
        } else if (arm.camera && !arm.made.empty() && armed.is == ArmedIs::Armed) {
            // What was asked, what the arm says and what the camera saw, side by side: the figures of its place are beside its moves.
            const auto& [way, wanted, far, card, saw, between] = bench.moves.front();
            const CardMove* const seen = seenOf(arm, arm.made.back().number);
            bench.axes = {{"Asked", wanted}, {"Arm", far}, {"Camera", saw}};
            bench.place = measuring ? std::format("{}: the camera measures.", way)
                          : seen == nullptr ? std::format("{}: the camera said nothing of it.", way)
                          : seen->way ? std::format("{}: where the card is {}, the arm gives {} mm: {} apart from the camera. Directions are not compared.", way, arm.made.back().supposed ? "supposed" : "said to be", card, between)
                                      : std::format("{}: not measured {}.", way, seen->amiss);
        }
        const double seconds = armWayMillimetres / (ArmLimits::feed / 60.0);
        const std::string last = armed.last.empty() ? "" : std::format("Last move: {}. ", armed.last);
        switch (armed.is) {
        case ArmedIs::Arming: bench.told = "It is being armed. The arm must not move: if it does, cut its power."; break;
        case ArmedIs::Moving:
            bench.told = std::format("It takes about {:.0f} s: look at the arm. If it goes elsewhere, goes on or makes a noise, cut its power.", seconds);
            break;
        case ArmedIs::Stopping: bench.told = "It is being stopped. Wait: this screen will say whether the arm answered."; break;
        default: bench.told = measuring ? "The arm arrived. The camera measures how far it went." : arm.camera ? "A hand on the power switch: ask one move. The camera measures it by itself." : last + std::format("A hand on the power switch: ask one move, and wait until it is over, about {:.0f} s.", seconds);
        }
        if (teaching) {
            bench.told = armed.is == ArmedIs::Moving ? "Let go on the way to stop it: the arm is then no longer armed." : "The arm arrived. Let go.";
        } else if (guided) {
            bench.told = arm.guide->done ? "Let go. The target can then be moved, the control released." : "The camera guides the arm. Let go to stop it. Nobody near the target.";
        }
        if (armed.place) {
            for (const ArmWay& way : waysFrom(armed.toward.value_or(*armed.place))) {
                const ArmWayNamed& named = *std::ranges::find(armWaysNamed, way.id, &ArmWayNamed::id);
                const double end = named.axis == 'X' ? way.to.x : named.axis == 'Y' ? way.to.y : way.to.z;
                bench.controls.push_back({.id = std::format("realarm:go:{}", way.id), .place = std::string{way.id}, .label = std::format("{}\nto {}{:.2f}", named.label, named.axis, end),
                                          .enabled = armed.is == ArmedIs::Armed && !armed.fresh && way.offered && !measuring && !guided});
            }
            if (arm.guide) {
                // It stays as it is while it is held: a button that is put out lets go of the pointer.
                const auto learns = std::ranges::find(armWaysNamed, arm.guideLearns, &ArmWayNamed::id);
                const bool teaches = learns != armWaysNamed.end();
                const auto ways = waysFrom(*armed.place);
                const auto way = std::ranges::find(ways, arm.guideLearns, &ArmWay::id);
                const bool ready = armed.is == ArmedIs::Armed && !armed.fresh && !measuring && (teaches ? way != ways.end() && way->offered : arm.guideLacks.empty());
                const std::string what = teaches ? std::format("Hold to teach the guide: {}\n", learns->label) : std::string{"Hold to guide to the target\n"};
                bench.controls.push_back({.id = "realarm:guide", .place = "hold", .label = guided ? std::string{teaching ? "Held: let go to stop\n" : "Guided: let go to stop\n"} + "Stops the arm if it moves."
                                                                                                         : what + (measuring ? "The camera measures." : teaches ? "One move. Let go on the way: it stops." : arm.guideLacks.empty() ? "Hands away from the target." : "Not yet: " + arm.guideLacks + "."),
                                          .enabled = ready || guided, .held = true});
            }
            bench.each = std::format("{:.0f} mm\neach", armWayMillimetres);
            if (armed.toward && armed.from && !guided) { // a control that is held stays where it is: no bar comes above it
                // What its sensors say it made, along the way that was asked: an arm that goes aside, or back, has made none of it by that. The two are
                // not of one measure: what it is sent to is of the place it plans from, and its sensors are up to 1 mm from that one, with 1 mm more at its end (ADR-026). A move
                // that is over may therefore have filled less than the bar, or have filled it before: that it is over is said by its program.
                const ArmPlace way{armed.toward->x - armed.from->x, armed.toward->y - armed.from->y, armed.toward->z - armed.from->z};
                const double length = std::hypot(way.x, way.y, way.z);
                const double along = length > 0.0 ? ((armed.place->x - armed.from->x) * way.x + (armed.place->y - armed.from->y) * way.y + (armed.place->z - armed.from->z) * way.z) / length : 0.0;
                bench.part = length > 0.0 ? std::clamp(along / length, 0.0, 1.0) : 0.0;
                bench.made = std::format("{:.1f} mm made, {:.1f} asked", std::max(along, 0.0), length);
                const bool vertical = std::abs(way.z) > std::max(std::abs(way.x), std::abs(way.y));
                const bool ahead = std::abs(way.y) > std::abs(way.x);
                bench.way = vertical ? (way.z > 0.0 ? "Up" : "Down") : ahead ? (way.y > 0.0 ? "Away from its base" : "Towards its base") : (way.x > 0.0 ? "To +X" : "To -X");
            }
        }
        return bench;
    }
    if (arm.choosing) {
        const auto& [plugged, choice, gone] = *arm.choosing;
        const std::string missing = arm.choosing->missing();
        bench.told = missing.empty() ? "Check what is chosen. Nothing is opened before you press Connect." : missing;
        const auto listed = [](const std::vector<PluggedDevice>& devices, std::string none) {
            std::vector<std::pair<std::string, std::string>> choices{{"", std::move(none)}};
            for (const PluggedDevice& device : devices) {
                choices.emplace_back(device.path, std::format("{}, {}", device.name, device.path));
            }
            return choices;
        };
        bench.controls.push_back({.id = "realarm:choose:arm", .place = "choose", .label = "Arm", .enabled = !plugged.arms.empty(), .value = choice.arm.path, .choices = listed(plugged.arms, plugged.arms.empty() ? "None is plugged in" : "Choose the arm")});
        auto cameras = listed(plugged.cameras, "No camera: the arm alone");
        if (!gone.empty()) { // a line of its own, so that having none can be chosen
            cameras.insert(cameras.begin(), {"gone", std::format("{}: not plugged in", gone)});
        }
        bench.controls.push_back({.id = "realarm:choose:camera", .place = "choose", .label = "Camera that measures", .enabled = cameras.size() > 1, .value = gone.empty() ? choice.camera.path : "gone", .choices = std::move(cameras)});
        if (!choice.camera.path.empty()) {
            bench.controls.push_back({.id = "realarm:choose:side", .place = "choose", .label = "Between two discs of a card, in mm", .enabled = true, .value = choice.side, .number = true});
        }
        bench.controls.push_back({.id = "realarm:connect", .place = "main", .label = "Connect\nThe arm is asked where it is. Nothing moves.", .enabled = missing.empty()});
        bench.controls.push_back({.id = "realarm:session", .place = "leave", .label = "Show the session", .enabled = true});
        return bench;
    }
    const std::string before = !armed.ran() ? "" : std::format("The last run is over: {}. {}", armed.stopped, arm.after.empty() ? "" : arm.after + ". ");
    if (arm.last && arm.last->place) {
        shows(arm.last->sensed.value_or(*arm.last->place));
        bench.place = arm.last->sensed ? std::format("Read {}. Its sensors are {:.2f} mm from the place it says.", agoInWords(arm.secondsAgo),
                                                     std::hypot(arm.last->sensed->x - arm.last->place->x, arm.last->sensed->y - arm.last->place->y, arm.last->sensed->z - arm.last->place->z))
                                       : std::format("Read {}, without its sensors.", agoInWords(arm.secondsAgo));
    }
    const std::optional<std::string> amiss = arm.last ? readingAmiss(*arm.last) : std::nullopt;
    if (bench.alert) {
        bench.told = "Cut the power of the arm, then press the button below.";
    } else if (arm.reading) {
        bench.told = "It is being asked where it is. Nothing moves.";
    } else if (!arm.last && arm.looksIn) {
        bench.told = before + std::format("That does not say that it stands still. It is asked where it is, by itself, in {:.0f} s: this moves nothing. If it still moves, cut its power.", std::ceil(*arm.looksIn));
    } else if (!arm.last) {
        bench.told = before + "Read where the arm is: this moves nothing.";
    } else if (amiss) {
        bench.told = *amiss;
    } else if (paused || over) {
        bench.step = 1;
        bench.told = over ? "The session is over, and an arm is armed only while one runs: open the window again with --frames 0." : "The session is paused, and an arm is armed only while it runs: show the session, and let it run.";
    } else if (!armed.declared.whole()) {
        bench.step = 1;
        bench.told = before + (armed.declared.tool == ArmTool::Unsaid ? "Look at the arm, then choose what is on it." : "Type how far the card is from the axis of the base: between 50 and 500 mm.");
    } else {
        bench.step = 2;
        bench.told = before + "Nobody within its reach, a hand on its power switch: then arm it." + (before.empty() ? " Arming moves nothing; if the arm moves, cut its power." : "");
    }
    if (bench.step == 0) {
        bench.controls.push_back({.id = "realarm:read", .place = "main", .label = arm.reading ? "The arm is being read" : "Read where the arm is\nNothing moves.", .enabled = !arm.reading && !bench.alert});
    } else {
        const bool runs = !paused && !over;
        bench.controls.push_back({.id = "realarm:tool", .place = "check", .label = "On the arm", .enabled = runs, .value = armed.declared.tool == ArmTool::PenHolder ? "holder" : armed.declared.tool == ArmTool::Nothing ? "nothing" : "",
                                  .choices = {{"", "Choose what is on it"}, {"holder", "A pen holder, with a pen or empty"}, {"nothing", "Nothing"}}});
        if (arm.camera && armed.declared.tool != ArmTool::Unsaid && arm.last && arm.last->sensed) {
            bench.controls.push_back({.id = "realarm:card", .place = "check", .label = armed.declared.supposed ? "Axis of its base to the card, in mm: supposed" : "Axis of its base to the card, in mm: as you said", .enabled = runs,
                                      .value = armed.declared.nearer ? std::format("{:.1f}", reachOf(*arm.last->sensed) - *armed.declared.nearer) : "", .number = true});
        }
        bench.controls.push_back({.id = "realarm:arm", .place = "main", .label = "Arm the real arm\nArming does not move it.", .enabled = bench.step == 2});
        bench.controls.push_back({.id = "realarm:read", .place = "again", .label = "Read it again", .enabled = true});
    }
    if (arm.fromList) {
        bench.controls.push_back({.id = "realarm:choose:again", .place = "leave", .label = "Choose another", .enabled = !bench.alert && !arm.reading && !arm.looksIn});
    }
    bench.controls.push_back({.id = "realarm:session", .place = "leave", .label = "Show the session", .enabled = !bench.alert});
    return bench;
}

/// What the camera that watches an arm sees, with its marks ringed, and the place of its image, whose proportions are kept. No image: no place.
struct CardsDrawing {
    DeviceDrawing drawing;
    std::optional<Area> image;
};

[[nodiscard]] CardsDrawing drawCards(Area where, const CardWatchShown& camera) {
    using Shape = compute::VulkanBackend::Shape;
    constexpr float foot = 34.0F;
    constexpr float pad = 24.0F;
    CardsDrawing drawn;
    if (where.width < 200.0F || where.height < 160.0F) {
        return drawn;
    }
    const auto words = [&](std::string text, float top) {
        drawn.drawing.captions.push_back({.text = std::move(text),
                                          .x = static_cast<double>(pad / where.width),
                                          .y = static_cast<double>((top - where.y) / where.height),
                                          .width = static_cast<double>((where.width - 2.0F * pad) / where.width),
                                          .height = static_cast<double>(24.0F / where.height),
                                          .place = CaptionPlace::Told});
    };
    if (!camera.image) {
        words(camera.amiss.empty() ? std::format("The camera {} is being opened.", camera.camera) : std::format("The camera gives no image: {}. It is tried again.", camera.amiss), where.y + 0.4F * where.height);
        return drawn;
    }
    const FrameGeometry geometry = camera.image->geometry;
    const float wide = static_cast<float>(geometry.width);
    const float high = static_cast<float>(geometry.height);
    const float scale = std::min((where.width - 2.0F * pad) / wide, (where.height - foot) / high);
    const Area image{where.x + pad, where.y, std::floor(scale * wide), std::floor(scale * high)};
    drawn.image = image;
    for (const auto& [card, colour] : {std::pair{&camera.image->cards.carried, DeviceColours::commanded}, std::pair{&camera.image->cards.still, 0xFF58A6FFU}}) {
        if (!*card) {
            continue;
        }
        const auto& marks = (*card)->marks;
        const double side = std::hypot(marks[1].x - marks[0].x, marks[1].y - marks[0].y);
        const float radius = scale * static_cast<float>(side * (0.5 * CardShape::mark / CardShape::side)) + 3.0F;
        for (const CardPoint& mark : marks) {
            const float x = image.x + scale * (static_cast<float>(mark.x) + 0.5F);
            const float y = image.y + scale * (static_cast<float>(mark.y) + 0.5F);
            drawn.drawing.shapes.push_back(Shape{.x0 = x - radius, .y0 = y - radius, .x1 = x + radius, .y1 = y + radius, .radius = radius, .outline = 2.0F, .colour = colour});
        }
    }
    const CardsSeen& cards = camera.image->cards;
    words(camera.both() ? camera.measuring ? "Both cards are seen: measuring, keep still." : "Both cards are seen: the one that is carried in yellow, the one that stays in blue."
          : cards.several ? "Two cards of one kind are seen: one with a disc in its middle, and one with a ring."
          : cards.carried ? "The card that stays, with a ring in its middle, is not seen."
          : cards.still   ? "The card on the arm, with a disc in its middle, is not seen."
                          : "No card is seen: put both whole in the image, upright, facing the camera.",
          image.y + image.height + 8.0F);
    return drawn;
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
                      !arm.last     ? arm.reading ? std::string{"it is being asked where it is"} : arm.armed && arm.armed->ran() ? "it was stopped: " + arm.armed->stopped : std::string{"not read yet"}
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

/// The drawing of the screen of a real arm: from above, from the side, on one scale with a line every 10 mm, and under them the arm whole. The
/// arm gives the place of its tip and not its shape: that last one is a sketch, which says so, and only its tip is where the arm says it is.
[[nodiscard]] DeviceDrawing drawArmBench(Area where, const RealArmShown& arm) {
    using Shape = compute::VulkanBackend::Shape;
    using Point = std::pair<float, float>;
    constexpr std::uint32_t inside = 0xFF11161DU;
    constexpr std::uint32_t grid = 0xFF26303BU;
    constexpr std::uint32_t edge = 0xFF5B6775U;
    constexpr std::uint32_t reach = 0xFF2A4868U;
    constexpr std::uint32_t limb = 0xFF2B3542U;
    constexpr std::uint32_t rim = 0xFF6D7A89U;
    constexpr std::uint32_t joint = 0xFF8B98A7U;
    constexpr std::uint32_t boxed = 0xFF58A6FFU;
    DeviceDrawing drawing;
    drawing.rows = realArmRows(arm);
    if (where.width <= 0.0F || where.height <= 0.0F) {
        return drawing;
    }
    std::vector<Shape>& shapes = drawing.shapes;
    const auto words = [&](std::string text, float left, float top, float width, CaptionPlace place = CaptionPlace::Inside) {
        drawing.captions.push_back({.text = std::move(text),
                                    .x = static_cast<double>((left - where.x) / where.width),
                                    .y = static_cast<double>((top - where.y) / where.height),
                                    .width = static_cast<double>(width / where.width),
                                    .height = static_cast<double>(20.0F / where.height),
                                    .place = place});
    };
    const float pad = 24.0F;
    const float gap = 48.0F;
    const float head = 32.0F;
    const float foot = 26.0F;
    const float size = std::min(0.5F * (where.width - 2.0F * pad - gap), where.height - head - foot);
    if (size < 190.0F) {
        words("This drawing is too small to be read: enlarge the window.", where.x + 8.0F, where.y + 8.0F, where.width - 16.0F);
        return drawing;
    }
    const auto line = [&](Point from, Point to, float half, std::uint32_t colour) { shapes.push_back({.kind = Shape::Kind::Line, .x0 = from.first, .y0 = from.second, .x1 = to.first, .y1 = to.second, .radius = half, .colour = colour}); };
    const auto box = [&](Point a, Point b, float radius, float outline, std::uint32_t colour) {
        shapes.push_back({.x0 = std::min(a.first, b.first), .y0 = std::min(a.second, b.second), .x1 = std::max(a.first, b.first), .y1 = std::max(a.second, b.second), .radius = radius, .outline = outline, .colour = colour});
    };
    const auto dot = [&](Point at, float radius, float outline, std::uint32_t colour) { box({at.first - radius, at.second - radius}, {at.first + radius, at.second + radius}, radius, outline, colour); };

    const bool live = arm.live();
    const std::optional<ArmPlace> place = live ? arm.armed->place : arm.last ? (arm.last->sensed ? arm.last->sensed : arm.last->place) : std::nullopt;
    const std::optional<ArmPlace> toward = live ? arm.armed->toward : std::nullopt;
    // One scale for both, which holds the box and the place, wherever it says it is.
    constexpr ArmPlace origin = ArmLimits::origin;
    constexpr double side = ArmLimits::sideMillimetres;
    const ArmPlace seen = place.value_or(origin);
    const double left = std::min(origin.x - side, seen.x);
    const double right = std::max(origin.x + side, seen.x);
    const double back = std::min(origin.y - side, seen.y);
    const double front = std::max(origin.y + side, seen.y);
    const double low = std::min(origin.z, seen.z);
    const double high = std::max(origin.z + side, seen.z);
    const double wide = static_cast<double>(size);
    const double scale = std::min({wide / (right - left), wide / (front - back), 0.5 * wide / (high - low)});
    const float x0 = where.x + pad;
    const float x1 = x0 + size + gap;
    const float y0 = where.y + head;
    const auto above = [&](double x, double y) -> Point {
        return {x0 + 0.5F * size + static_cast<float>((x - 0.5 * (left + right)) * scale), y0 + 0.5F * size - static_cast<float>((y - 0.5 * (back + front)) * scale)};
    };
    const auto beside = [&](double y, double z) -> Point {
        return {x1 + 0.5F * size + static_cast<float>((y - 0.5 * (back + front)) * scale), y0 + 0.25F * size - static_cast<float>((z - 0.5 * (low + high)) * scale)};
    };
    const Point nearLeft = above(origin.x - side, origin.y - side);
    const Point farRight = above(origin.x + side, origin.y + side);
    const Point lowBack = beside(origin.y - side, origin.z);
    const Point highFront = beside(origin.y + side, origin.z + side);
    box(nearLeft, farRight, 4.0F, 0.0F, inside);
    box(lowBack, highFront, 4.0F, 0.0F, inside);
    for (double at = 10.0; at < 2.0 * side; at += 10.0) {
        line(above(origin.x - side + at, origin.y - side), above(origin.x - side + at, origin.y + side), 0.5F, grid);
        line(above(origin.x - side, origin.y - side + at), above(origin.x + side, origin.y - side + at), 0.5F, grid);
        line(beside(origin.y - side + at, origin.z), beside(origin.y - side + at, origin.z + side), 0.5F, grid);
        if (at < side) {
            line(beside(origin.y - side, origin.z + at), beside(origin.y + side, origin.z + at), 0.5F, grid);
        }
    }
    const bool within = place && ArmLimits::holds(*place);
    if (within) {
        line(above(place->x, origin.y - side), above(place->x, origin.y + side), 0.5F, reach);
        line(above(origin.x - side, place->y), above(origin.x + side, place->y), 0.5F, reach);
        line(beside(place->y, place->z), beside(place->y, origin.z), 0.5F, reach);
    }
    box(nearLeft, farRight, 4.0F, 1.2F, edge);
    box(lowBack, highFront, 4.0F, 1.2F, edge);
    if (toward) {
        const ArmPlace from = arm.armed->from.value_or(seen);
        line(above(from.x, from.y), above(toward->x, toward->y), 1.5F, DeviceColours::commanded);
        line(beside(from.y, from.z), beside(toward->y, toward->z), 1.5F, DeviceColours::commanded);
        dot(above(toward->x, toward->y), 11.0F, 2.5F, DeviceColours::commanded);
        dot(beside(toward->y, toward->z), 11.0F, 2.5F, DeviceColours::commanded);
    }
    if (place) {
        dot(above(place->x, place->y), 6.0F, 0.0F, DeviceColours::tip);
        dot(beside(place->y, place->z), 6.0F, 0.0F, DeviceColours::tip);
    }

    // The arm whole, from the side: 450 mm across. Its base and its limbs are a sketch.
    const float unit = size / 360.0F;
    const float ys = y0 + 0.5F * size;
    const auto sketch = [&](float x, float y) -> Point { return {x1 + x * unit, ys + y * unit}; };
    const auto placed = [](const ArmPlace& at) -> Point { return {51.0F + 0.8F * static_cast<float>(at.y), 104.0F - 0.8F * static_cast<float>(at.z)}; };
    constexpr float table = 180.0F;
    box(sketch(20.0F, 120.0F), sketch(82.0F, table), 8.0F * unit, 0.0F, limb);
    box(sketch(20.0F, 120.0F), sketch(82.0F, table), 8.0F * unit, 1.2F, rim);
    line(sketch(0.0F, table), sketch(360.0F, table), 1.0F, edge);
    const Point shoulder{51.0F, 110.0F};
    if (place) {
        constexpr float upper = 94.0F;
        constexpr float fore = 148.0F;
        const Point tip = placed(*place);
        const Point wrist{tip.first - 38.0F, tip.second - 33.0F};
        const float across = wrist.first - shoulder.first;
        const float down = wrist.second - shoulder.second;
        const float apart = std::hypot(across, down);
        // Where no such limbs would reach, none are drawn.
        if (apart > fore - upper + 1.0F && apart < fore + upper - 1.0F && tip.second < table && tip.first < 355.0F) {
            const float along = (upper * upper - fore * fore + apart * apart) / (2.0F * apart);
            const float off = std::sqrt(upper * upper - along * along);
            const Point elbow{shoulder.first + (along * across + off * down) / apart, shoulder.second + (along * down - off * across) / apart};
            const std::array<std::pair<Point, Point>, 2> limbs{{{shoulder, elbow}, {elbow, wrist}}};
            for (const auto& [half, colour] : {std::pair{8.0F, rim}, std::pair{6.6F, limb}}) {
                for (const auto& [from, to] : limbs) {
                    line(sketch(from.first, from.second), sketch(to.first, to.second), half * unit, colour);
                }
            }
            line(sketch(wrist.first, wrist.second), sketch(tip.first, wrist.second), 3.0F * unit, rim);
            line(sketch(tip.first, wrist.second), sketch(tip.first, tip.second), 3.0F * unit, rim);
            for (const Point& at : {shoulder, elbow, wrist}) {
                dot(sketch(at.first, at.second), 5.0F * unit, 0.0F, joint);
            }
        }
    }
    const Point inner = placed({.x = 0.0, .y = origin.y - side, .z = origin.z});
    const Point outer = placed({.x = 0.0, .y = origin.y + side, .z = origin.z + side});
    box(sketch(inner.first, inner.second), sketch(outer.first, outer.second), 2.0F, 1.4F, boxed);
    if (place && placed(*place).second < table && placed(*place).first < 355.0F) {
        const Point tip = placed(*place);
        dot(sketch(tip.first, tip.second), 4.0F, 0.0F, DeviceColours::tip);
    }

    words(std::format("From above, {:.0f} by {:.0f} mm", 2.0 * side, 2.0 * side), x0, where.y + 6.0F, size, CaptionPlace::Told);
    words(std::format("From the side, {:.0f} by {:.0f} mm", 2.0 * side, side), x1, where.y + 6.0F, size, CaptionPlace::Told);
    words("\u2193 its base is this way; one square is 10 mm", x0, y0 + size + 6.0F, size);
    words("\u2190 its base is this way", x1, y0 + 0.5F * size + 4.0F, 0.42F * size);
    words("The arm: a sketch, not a measure", x1 + 0.42F * size, y0 + 0.5F * size + 4.0F, 0.58F * size);
    words("the box above", x1 + 0.66F * size, ys + (inner.second + 5.0F) * unit, 0.33F * size);
    words("its table, whose height it does not know", x1 + 0.24F * size, y0 + size + 6.0F, 0.76F * size);
    if (place) {
        const Point at = beside(place->y, place->z);
        // Beside the place, on the side that has room, and apart from the word on where it is sent.
        const bool turned = at.first + 190.0F > x1 + size + pad;
        const auto start = [&](float length) { return turned ? at.first - 14.0F - length : at.first + 18.0F; };
        const bool under = toward && beside(toward->y, toward->z).second <= at.second;
        words(std::format("Z {:.2f}", place->z), start(58.0F), at.second + (toward ? under ? 2.0F : -20.0F : -10.0F), 80.0F, CaptionPlace::Told);
        if (toward) {
            const Point to = beside(toward->y, toward->z);
            const bool vertical = std::abs(toward->z - arm.armed->from.value_or(seen).z) > 1.0;
            words(vertical ? std::format("sent to Z {:.2f}", toward->z) : std::format("sent to X {:.2f} Y {:.2f}", toward->x, toward->y), start(vertical ? 104.0F : 172.0F), to.second + (under ? -20.0F : 2.0F), 190.0F, CaptionPlace::Told);
        }
        if (!within) {
            words("The arm is out of the box of its first moves.", x0, y0 + 6.0F, size);
        }
    } else {
        words(arm.reading ? "It is being asked where it is." : "Where it is: not read.", x0, y0 + 0.5F * size - 10.0F, size);
    }
    return drawing;
}

} // namespace worldbolt::app
