// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.arm
// Role: the text `worldbolt --read-arm DEVICE` prints: what a real arm says of itself, everything
//       that was sent to it and received, and the moves it would be given, which are not sent (ADR-025).

export module worldbolt.app.arm;

import std;
import worldbolt.core;
import worldbolt.arm;

export namespace worldbolt::app {

/// What was read of an arm, in words, and what stopped the reading when something did.
struct ArmReport {
    std::string text;
    std::optional<Error> stopped;
};

/// What one reading of an arm gave: its answers, what stopped it when something did, and everything that was sent and received.
struct ArmRead {
    std::optional<ArmPlace> place{};
    std::chrono::steady_clock::time_point placeAsked{}; ///< When it was asked where it is, which is before its other answers. Of no meaning without a place.
    std::string firmware{};
    std::string hardware{};
    std::string module{}; ///< The one it was set to, which may not be the one that is mounted.
    std::optional<ArmPlace> sensed{}; ///< Where its sensors say it is.
    std::optional<Error> stopped{};
    std::vector<ArmExchange> exchanges{};
};

/// Asks an arm every question of the list, until its end or an answer amiss. The way to it goes with the reader: its port is then closed.
[[nodiscard]] ArmRead readOf(ArmReader reader) {
    ArmRead read;
    if (const auto place = reader.place(); place) {
        read.place = *place;
        read.placeAsked = std::chrono::steady_clock::now() - reader.exchanges().back().took;
        for (const auto& [question, into] : {std::pair{ArmQuestion::Firmware, &read.firmware}, std::pair{ArmQuestion::Hardware, &read.hardware}, std::pair{ArmQuestion::Module, &read.module}}) {
            const auto said = reader.says(question);
            if (!said) {
                read.stopped = said.error();
                break;
            }
            *into = *said;
        }
        if (!read.stopped) {
            // The last: an arm that does not know this question has answered the others.
            if (const auto said = reader.says(ArmQuestion::Sensors); !said) {
                read.stopped = said.error();
            } else if (read.sensed = placeIn(*said); !read.sensed) {
                read.stopped = Error{ErrorCode::Format, "the arm did not say where its sensors are in a way that is understood"};
            }
        }
    } else {
        read.stopped = place.error();
    }
    read.exchanges = reader.exchanges();
    return read;
}

/// Where the sensors of an arm say it is, beside where it says it is: "X0.00 Y300.00 Z0.00 mm, 0.02 mm from where it says it is".
[[nodiscard]] std::string sensedInWords(const ArmPlace& sensed, const ArmPlace& place) {
    return std::format("X{:.2f} Y{:.2f} Z{:.2f} mm, {:.2f} mm from where it says it is", sensed.x, sensed.y, sensed.z, std::hypot(sensed.x - place.x, sensed.y - place.y, sensed.z - place.z));
}

/// Reads the place asked for: X,Y,Z in millimetres, in the coordinates of the arm. Fails with InvalidArgument.
[[nodiscard]] Result<ArmPlace> armPlaceNamed(std::string_view text) {
    std::array<double, 3> read{};
    std::string_view left = text;
    for (std::size_t i = 0; i < read.size(); ++i) {
        const std::string_view number = left.substr(0, left.find(','));
        const auto [end, wrong] = std::from_chars(number.data(), number.data() + number.size(), read[i]);
        const bool last = i + 1 == read.size();
        if (wrong != std::errc{} || end != number.data() + number.size() || !std::isfinite(read[i]) || (last != (number.size() == left.size()))) {
            return fail(ErrorCode::InvalidArgument, std::format("'{}' is not a place such as 0,310,5 (X,Y,Z in millimetres)", text));
        }
        left.remove_prefix(last ? number.size() : number.size() + 1);
    }
    return ArmPlace{.x = read[0], .y = read[1], .z = read[2]};
}

/// The moves that would lead to a place, each said not to be sent.
[[nodiscard]] ArmReport movesReport(const ArmPlace& from, std::string_view fromWhat, const ArmPlace& to) {
    ArmReport report;
    report.text = std::format("dry run     from {} to X{:.2f} Y{:.2f} Z{:.2f}: nothing below is sent, and this program has no way to send it\n", fromWhat, to.x, to.y, to.z);
    const auto moves = movesToward(from, to);
    if (!moves) {
        report.text += std::format("            refused: {}\n", moves.error().message);
        report.stopped = moves.error();
        return report;
    }
    if (moves->empty()) {
        report.text += "            it is there: no move\n";
    }
    for (const MoveShown& move : *moves) {
        report.text += std::format("            not sent    {}\n", move.words);
    }
    return report;
}

/// Asks an arm every question of the list and says what it answered. With `toward`, the moves that would lead there from where it is.
[[nodiscard]] ArmReport armReport(std::string_view port, ArmReader reader, const std::optional<ArmPlace>& toward) {
    const ArmRead read = readOf(std::move(reader));
    ArmReport report;
    report.text = std::format("arm         {}, a real one, read and not moved\n", port);
    report.stopped = read.stopped;
    if (read.place) {
        report.text += std::format("place       X{:.2f} Y{:.2f} Z{:.2f} mm, as it says: it may not know before it went to its origin\n", read.place->x, read.place->y, read.place->z);
    }
    for (const auto& [what, said] : {std::pair{"firmware", &read.firmware}, std::pair{"hardware", &read.hardware}, std::pair{"module", &read.module}}) {
        if (!said->empty()) {
            report.text += std::format("{:<12}{}{}\n", what, *said, said == &read.module ? ": what it was set to, and not what is mounted. Look at it" : "");
        }
    }
    if (read.sensed) {
        report.text += std::format("sensors     {}\n", sensedInWords(*read.sensed, *read.place));
    }
    if (read.stopped) {
        report.text += std::format("stopped     {}\n", read.stopped->message);
    } else if (toward) {
        const ArmReport moves = movesReport(*read.place, "where it says it is", *toward);
        report.text += moves.text;
        report.stopped = moves.stopped;
    }
    for (const ArmExchange& exchange : read.exchanges) {
        report.text += exchange.sent.empty() ? std::format("heard       {} lines it was not asked for\n", exchange.received.size())
            : !exchange.whole                ? std::format("sent        {}, in part or not at all\n", exchange.sent)
                                             : std::format("sent        {}, {} {:.0f} ms\n", exchange.sent, exchange.answered ? "answered in" : "no whole answer in", std::chrono::duration<double, std::milli>(exchange.took).count());
        for (const std::string& line : exchange.received) {
            report.text += std::format("            {}\n", line);
        }
    }
    return report;
}

} // namespace worldbolt::app
