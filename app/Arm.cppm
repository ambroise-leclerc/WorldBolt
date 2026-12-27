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
    ArmReport report;
    report.text = std::format("arm         {}, a real one, read and not moved\n", port);
    const auto stoppedBy = [&](const Error& error) {
        report.stopped = error;
        report.text += std::format("stopped     {}\n", error.message);
    };
    const auto place = reader.place();
    if (!place) {
        stoppedBy(place.error());
    } else {
        report.text += std::format("place       X{:.2f} Y{:.2f} Z{:.2f} mm, as it says: it may not know before it went to its origin\n", place->x, place->y, place->z);
        for (const auto& [question, what] : {std::pair{ArmQuestion::Firmware, "firmware"}, std::pair{ArmQuestion::Hardware, "hardware"}, std::pair{ArmQuestion::Module, "module"}}) {
            const auto said = reader.says(question);
            if (!said) {
                stoppedBy(said.error());
                break;
            }
            report.text += std::format("{:<12}{}{}\n", what, said->empty() ? "it says nothing of it" : *said,
                                       question == ArmQuestion::Module ? ": what it was set to, and not what is mounted. Look at it" : "");
        }
    }
    if (toward && !report.stopped) {
        const ArmReport moves = movesReport(*place, "where it says it is", *toward);
        report.text += moves.text;
        report.stopped = moves.stopped;
    }
    for (const ArmExchange& exchange : reader.exchanges()) {
        report.text += exchange.sent.empty() ? std::format("heard       {} lines it was not asked for\n", exchange.received.size())
            : !exchange.whole                ? std::format("sent        {}, in part or not at all\n", exchange.sent)
                                             : std::format("sent        {}, answered in {:.0f} ms\n", exchange.sent, std::chrono::duration<double, std::milli>(exchange.took).count());
        for (const std::string& line : exchange.received) {
            report.text += std::format("            {}\n", line);
        }
    }
    return report;
}

} // namespace worldbolt::app
