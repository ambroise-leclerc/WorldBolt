// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.arm
// Role: a real arm on a bench, that is read and not moved (ADR-025, roadmap P4). What can be sent to
//       it is a list of questions, and nothing here takes a text to send.
//
//         ArmQuestion   what the arm may be asked: the whole list
//         ArmLink       the way to an arm; `openArm` gives the one through a serial port
//         ArmReader     asks, one question at a time, and stops for good at the first answer amiss
//         movesToward   the moves the arm would be given, as words to be shown
//
//       The serial port is in ArmLinux.cpp, the only file that opens one, and in ArmAbsent.cpp
//       for a system the workshop has no way to reach an arm on.

export module worldbolt.arm;

import std;
import worldbolt.core;

export namespace worldbolt {

/// What an arm may be asked. This is the first part of the list of ADR-025, point 6, and there is no
/// second one here: a command that moves, sets or releases something is not in the program.
enum class ArmQuestion : std::uint8_t {
    Position, ///< Where it says it is.
    Firmware, ///< The version of its firmware.
    Hardware, ///< The version of its hardware.
    Module,   ///< The module it was set to have at its end, which may not be the one that is there.
    Sensors,  ///< Where the sensors of its joints say it is. `Position` repeats, at rest, the place that was asked for.
};

/// Every question, in the order they are asked: the first is the one whose answer names the arm.
inline constexpr std::array armQuestions{ArmQuestion::Position, ArmQuestion::Firmware, ArmQuestion::Hardware, ArmQuestion::Module, ArmQuestion::Sensors};

/// The words that are sent. M888 sets what is mounted when a letter follows it: it is sent as it stands here, with none. Its
/// maker gives M880 for the same question, which the arm that was read does not know (ADR-025).
[[nodiscard]] constexpr std::string_view wordsOf(ArmQuestion question) noexcept {
    switch (question) {
    case ArmQuestion::Position: return "M114";
    case ArmQuestion::Firmware: return "M2010";
    case ArmQuestion::Hardware: return "M2011";
    case ArmQuestion::Module: return "M888";
    case ArmQuestion::Sensors: return "M895"; // by the source of its firmware, it reads and sets nothing (ADR-026)
    }
    return "";
}

/// A place in the coordinates of the arm, in millimetres.
struct ArmPlace {
    double x{0.0};
    double y{0.0};
    double z{0.0};
    bool operator==(const ArmPlace&) const = default;
};

/// The way to an arm. It takes a question and not a text: there is no way through it for anything else.
class ArmLink {
public:
    ArmLink() = default;
    ArmLink(const ArmLink&) = delete;
    ArmLink& operator=(const ArmLink&) = delete;
    virtual ~ArmLink() = default;

    /// Sends the words of a question.
    [[nodiscard]] virtual Result<void> ask(ArmQuestion question) = 0;
    /// The next line the arm sent, without its end, or nothing when none was whole within `patience`.
    [[nodiscard]] virtual Result<std::optional<std::string>> line(std::chrono::milliseconds patience) = 0;
    /// Whether something came after the last line given: the start of one that is not whole, once `line` gave nothing.
    [[nodiscard]] virtual bool midLine() const noexcept = 0;
};

/// Opens the serial port of an arm, at 115200 bauds, for this program alone. Nothing is sent. The port has to be named: none is
/// looked for. Opening one can start some devices again: whether it does this arm is not known.
/// Nobody opens it after that. A program of another user that had it open before is not seen, and is not refused.
/// Fails with Io when it cannot be opened or another program of this user has it, and with Unsupported when it is no serial port, or on a
/// system the workshop cannot reach one on.
[[nodiscard]] Result<std::shared_ptr<ArmLink>> openArm(const std::filesystem::path& port);

/// Something that was sent, or nothing when the arm spoke unasked, and what was received after it.
struct ArmExchange {
    std::string sent;
    std::vector<std::string> received;
    std::chrono::steady_clock::duration took{};
    bool whole{true}; ///< False: the port took a part of it, or nothing, and how much reached the arm is not known.
    bool answered{false}; ///< The arm ended its answer. Otherwise what was received is a part of one, or an error.
};

/// Where the arm says it is, in a line such as "X:0.00 Y:300.00 Z:0.00 E:0.00 Count A:1 B:2 C:3". Nothing when the line does not
/// give the three, each a finite number.
[[nodiscard]] std::optional<ArmPlace> placeIn(std::string_view line) {
    const auto after = [line](std::string_view name) -> std::optional<double> {
        const std::size_t at = line.find(name);
        if (at == std::string_view::npos || (at != 0 && line[at - 1] != ' ')) {
            return std::nullopt;
        }
        std::size_t start = at + name.size();
        while (start < line.size() && line[start] == ' ') {
            ++start;
        }
        double value = 0.0;
        const auto [end, wrong] = std::from_chars(line.data() + start, line.data() + line.size(), value);
        if (wrong != std::errc{} || !std::isfinite(value) || (end != line.data() + line.size() && *end != ' ')) {
            return std::nullopt;
        }
        return value;
    };
    const auto x = after("X:");
    const auto y = after("Y:");
    const auto z = after("Z:");
    if (!x || !y || !z) {
        return std::nullopt;
    }
    return ArmPlace{.x = *x, .y = *y, .z = *z};
}

/// Whether a line is one in which firmware of that kind says that something is wrong: "Error:..." or "!!", whatever comes after it, an "ok" included.
[[nodiscard]] bool saysAnError(std::string_view line) {
    static constexpr std::string_view error = "error";
    return line.starts_with("!!") || (line.size() >= error.size() && std::ranges::equal(line.substr(0, error.size()), error, {}, [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }));
}

/// Asks an arm the questions of the list, one at a time. The first is where it is: its answer names the arm, and no other question
/// is sent before one did. After an answer that is missing, refused or not understood, nothing more is ever sent.
class ArmReader {
public:
    static constexpr std::chrono::milliseconds listened{1000};  ///< To what it says when its port is opened, before anything is sent.
    static constexpr std::chrono::milliseconds patience{2000};  ///< For the whole of an answer.
    static constexpr std::size_t mostLines = 64;                ///< Of one answer.
    static constexpr std::string_view itsName = "DEXARM";       ///< What its answer to the first question holds.

    /// `listening` and `answering` are given by scenarios, which do not wait.
    explicit ArmReader(std::shared_ptr<ArmLink> link, std::chrono::milliseconds listening = listened, std::chrono::milliseconds answering = patience)
        : link_{std::move(link)}, listening_{listening}, answering_{answering} {}

    /// Where the arm says it is.
    [[nodiscard]] Result<ArmPlace> place() {
        const auto lines = answerTo(ArmQuestion::Position);
        if (!lines) {
            return std::unexpected(lines.error());
        }
        if (!std::ranges::any_of(*lines, [](const std::string& line) { return line.contains(itsName); })) {
            return stop(ErrorCode::Unsupported, "what answers does not say that it is the arm expected: nothing more is sent to it");
        }
        for (const std::string& line : *lines) {
            if (const auto place = placeIn(line)) {
                known_ = true;
                return *place;
            }
        }
        return stop(ErrorCode::Format, "the arm did not say where it is in a way that is understood: nothing more is sent to it");
    }

    /// What the arm says of itself, as it says it.
    [[nodiscard]] Result<std::string> says(ArmQuestion question) {
        if (!known_) {
            return fail(ErrorCode::NotReady, "the arm is asked where it is before anything else: its answer says that it is the arm expected");
        }
        const auto lines = answerTo(question);
        if (!lines) {
            return std::unexpected(lines.error());
        }
        std::string all;
        for (const std::string& line : *lines) {
            if (line == "wait") {
                continue; // what an arm that has nothing to do says now and then
            }
            all += all.empty() ? line : " / " + line;
        }
        if (all.empty()) {
            return stop(ErrorCode::Format, std::format("the arm ended its answer to {} and gave none", wordsOf(question)));
        }
        return all;
    }

    /// Everything that was sent and received, in its order.
    [[nodiscard]] const std::vector<ArmExchange>& exchanges() const noexcept { return exchanges_; }

private:
    [[nodiscard]] std::unexpected<Error> stop(ErrorCode code, std::string why) {
        stopped_ = why;
        known_ = false;
        link_.reset(); // the port is closed
        return fail(code, std::move(why));
    }

    [[nodiscard]] Result<std::vector<std::string>> answerTo(ArmQuestion question) {
        if (!stopped_.empty() || link_ == nullptr) {
            return fail(ErrorCode::Io, std::format("nothing more is sent to the arm, since: {}", stopped_.empty() ? "it has no port" : stopped_));
        }
        // What was left in the port, what an arm says when it starts and what it says unasked between two questions are the answer to none.
        const bool first = exchanges_.empty();
        const auto heard = receive("", first ? listening_ : std::chrono::milliseconds{0}, false);
        if (!heard) {
            return std::unexpected(heard.error());
        }
        if (!first && heard->empty()) {
            exchanges_.pop_back();
        }
        if (const auto asked = link_->ask(question); !asked) {
            exchanges_.push_back({.sent = std::string{wordsOf(question)}, .received = {}, .took = {}, .whole = false});
            return stop(asked.error().code, asked.error().message);
        }
        return receive(wordsOf(question), answering_, true);
    }

    /// The lines that come until "ok", which has to come, or until the time is over when nothing was asked. A line that is not whole
    /// by then is waited for: its end would be taken for the start of the next answer.
    [[nodiscard]] Result<std::vector<std::string>> receive(std::string_view sent, std::chrono::milliseconds most, bool asked) {
        const auto start = std::chrono::steady_clock::now();
        const auto sinceStart = [start] { return std::chrono::ceil<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start); };
        const auto longest = most + 2 * answering_; // for what was not asked for
        bool finishing = false; // nothing was asked, the time is over, and a line had started
        exchanges_.push_back({.sent = std::string{sent}, .received = {}, .took = {}, .whole = true});
        while (true) {
            const auto spent = std::chrono::steady_clock::now() - start;
            exchanges_.back().took = spent;
            const auto left = std::max(std::chrono::milliseconds{0}, std::chrono::duration_cast<std::chrono::milliseconds>(most - spent));
            const auto line = link_->line(left);
            if (!line) {
                return stop(line.error().code, line.error().message);
            }
            if (!*line) {
                exchanges_.back().took = std::chrono::steady_clock::now() - start;
                if (!asked && !link_->midLine()) {
                    return exchanges_.back().received; // the port is empty, and no line is started: the only way to a question
                }
                if (!asked && finishing) {
                    return stop(ErrorCode::Io, "the arm started a line before it was asked anything, and did not end it");
                }
                if (!asked) {
                    finishing = true;
                    most = sinceStart() + answering_;
                    continue;
                }
                return stop(ErrorCode::Io, std::format("the arm did not end its answer to {} within {} ms", sent, most.count()));
            }
            exchanges_.back().received.push_back(**line);
            exchanges_.back().took = std::chrono::steady_clock::now() - start;
            if (asked && line->value().contains("nknown command")) {
                return stop(ErrorCode::Unsupported, std::format("the arm does not know {}", sent));
            }
            if (saysAnError(**line)) {
                return stop(ErrorCode::Io, std::format("the arm says an error{}: {}", asked ? std::format(" when it is asked {}", sent) : " before anything was asked", **line));
            }
            if (asked && (**line == "ok" || line->value().starts_with("ok "))) {
                std::vector<std::string> answer = exchanges_.back().received;
                answer.pop_back();
                exchanges_.back().answered = true;
                return answer;
            }
            if (finishing) {
                finishing = false; // it ended: what came behind it is read too, without waiting for more
                most = sinceStart();
            }
            if (!asked && sinceStart() > longest) {
                return stop(ErrorCode::Format, "the arm does not stop talking: it was asked nothing");
            }
            if (exchanges_.back().received.size() >= mostLines) {
                return stop(ErrorCode::Format, std::format("the arm sent {} lines and no end{}", mostLines, asked ? std::format(" to its answer to {}", sent) : " before anything was asked"));
            }
        }
    }

    std::shared_ptr<ArmLink> link_;
    std::chrono::milliseconds listening_;
    std::chrono::milliseconds answering_;
    std::vector<ArmExchange> exchanges_;
    std::string stopped_; ///< Why nothing more is sent. Empty: it may be.
    bool known_{false};   ///< It answered as the arm expected.
};

/// The limits of the first moves (ADR-025, points 8 to 10): choices of prudence, not measures.
struct ArmLimits {
    static constexpr ArmPlace origin{.x = 0.0, .y = 300.0, .z = 0.0}; ///< Where the maker says that the arm goes when it is sent to its origin.
    static constexpr double sideMillimetres = 30.0;   ///< From the origin to each side of the box. It does not go under it.
    static constexpr double moveMillimetres = 5.0;    ///< The longest move.
    static constexpr double feed = 300.0;             ///< The number after F, in mm a minute, which is 5 mm/s: the unit was measured on the arm of the bench (ADR-026), against its manual, which says mm/s.

    [[nodiscard]] static constexpr bool holds(const ArmPlace& place) noexcept {
        const auto beside = [](double value, double middle) { return value >= middle - sideMillimetres && value <= middle + sideMillimetres; };
        return beside(place.x, origin.x) && beside(place.y, origin.y) && place.z >= origin.z && place.z <= origin.z + sideMillimetres;
    }
};

/// A move the arm would be given: its words, to be shown. Nothing takes them to an arm: `ArmLink` is asked questions of the list.
struct MoveShown {
    std::string words;
    ArmPlace to;
};

/// The moves from a place to another, straight, each within the limits. Fails with InvalidArgument, and gives none, when either place
/// is out of the box: a move is refused and not cut short.
[[nodiscard]] Result<std::vector<MoveShown>> movesToward(const ArmPlace& from, const ArmPlace& to) {
    for (const auto& [place, what] : {std::pair{from, "the arm is"}, std::pair{to, "the place asked for is"}}) {
        if (!ArmLimits::holds(place)) { // nor does it hold what is not a number
            return fail(ErrorCode::InvalidArgument,
                        std::format("{} at X{:.2f} Y{:.2f} Z{:.2f}, out of the box: {:.0f} mm to each side of X{:.0f} Y{:.0f}, and from Z{:.0f} to Z{:.0f}", what, place.x, place.y, place.z,
                                    ArmLimits::sideMillimetres, ArmLimits::origin.x, ArmLimits::origin.y, ArmLimits::origin.z, ArmLimits::origin.z + ArmLimits::sideMillimetres));
        }
    }
    const double far = std::hypot(to.x - from.x, to.y - from.y, to.z - from.z);
    // The words hold hundredths: a length just at the limit is cut once more, so that no move is longer than it once rounded.
    const auto pieces = static_cast<int>(std::ceil(far / (ArmLimits::moveMillimetres - 0.02)));
    std::vector<MoveShown> moves;
    for (int piece = 1; piece <= pieces; ++piece) {
        const double part = static_cast<double>(piece) / pieces;
        const ArmPlace at{.x = std::lerp(from.x, to.x, part), .y = std::lerp(from.y, to.y, part), .z = std::lerp(from.z, to.z, part)};
        moves.push_back({.words = std::format("G1 X{:.2f} Y{:.2f} Z{:.2f} F{:.0f}", at.x, at.y, at.z, ArmLimits::feed), .to = at});
    }
    return moves;
}

} // namespace worldbolt
