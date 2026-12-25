// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.events.file
// Role: the events of the engine kept in a file (ADR-017, point 7; roadmap, E1). A stream of
//       events keeps the latest and forgets the others; a file keeps what it was given. The
//       writer reads the stream, as any view does, and adds to the file what is new since it last
//       read; the engine does not know it is written down. The reader gives the events back with
//       the names their numbers stand for, so that they can be replayed into the same totals.
//
// Layout: text, UTF-8, one line for each thing, its fields separated by tabs.
//
//   WBEVENTS 1
//   n  <number>    <text>       a name the stream gave that number: of an executor, a kernel, a part of a step
//   d  <domain>    <text>       what a memory domain is
//   e  <sequence>  <at>  <kind>  <executor>  <what>  <domain>  <bytes>  <count>  <took>
//                               one event: its place in the stream, when it was published in
//                               nanoseconds since the stream was opened, the word of its kind, the
//                               numbers of its executor and of what it did, its memory domain, and
//                               its bytes, count and time in nanoseconds
//   l  <sequence>  <count>      `count` events before `sequence` were no longer kept by the stream
//                               when the file was written: a gap, said as one
//
// A name or a domain is written before the first event that carries its number. A reader treats
// the file as untrusted: a line is bounded before it is read whole, every number is checked, and
// the events follow each other without a hole that a gap does not account for exactly, so that a
// file that misses events cannot pass for the whole stream.

export module worldbolt.events.file;

import std;
import worldbolt.core;
import worldbolt.events;

namespace worldbolt {

constexpr std::string_view eventsSignature = "WBEVENTS 1";
constexpr std::size_t longestEventsLine = 4096;

/// A text on one line of the file: what would end the line or the field is replaced by a space.
[[nodiscard]] std::string onOneLine(std::string_view text) {
    std::string result{text.substr(0, 1024)};
    for (char& character : result) {
        if (static_cast<unsigned char>(character) < 0x20) {
            character = ' ';
        }
    }
    return result;
}

} // namespace worldbolt

export namespace worldbolt {

/// The kind a word of an events file stands for, or nothing for a word that is none.
[[nodiscard]] std::optional<EventKind> eventKindOf(std::string_view word) noexcept {
    for (const EventKind kind : {EventKind::Placed, EventKind::Fetched, EventKind::Kernel, EventKind::Drawn, EventKind::Batch, EventKind::Reserved,
                                 EventKind::Released, EventKind::HandedOver, EventKind::Part, EventKind::Read}) {
        if (toString(kind) == word) {
            return kind;
        }
    }
    return std::nullopt;
}

/// Writes the events of a stream to a file, a part at a time.
class EventsWriter {
public:
    /// Creates (or replaces) the file and writes its first line.
    [[nodiscard]] static Result<EventsWriter> create(const std::filesystem::path& path) {
        std::ofstream file{path, std::ios::binary | std::ios::trunc};
        if (!file) {
            return fail(ErrorCode::Io, std::format("cannot create '{}'", path.string()));
        }
        file << eventsSignature << '\n';
        if (!file) {
            return fail(ErrorCode::Io, std::format("cannot write to '{}'", path.string()));
        }
        return EventsWriter{std::move(file), path};
    }

    /// Adds to the file the events the stream published since the last time, with the names and
    /// domains they are the first to carry. Events the stream no longer keeps are a gap: it is
    /// written as one, and counted.
    [[nodiscard]] Result<void> drain(const EventStream& stream) {
        const std::vector<Event> events = stream.from(next_);
        if (events.empty()) {
            return {};
        }
        std::string text;
        if (events.front().sequence > next_) {
            lost_ += events.front().sequence - next_;
            text += std::format("l\t{}\t{}\n", events.front().sequence, events.front().sequence - next_);
        }
        for (const Event& event : events) {
            for (const std::uint32_t number : {event.executor, event.what}) {
                if (number != 0 && names_.insert(number).second) {
                    text += std::format("n\t{}\t{}\n", number, onOneLine(stream.nameOf(number)));
                }
            }
            const bool ofADomain = event.kind == EventKind::Placed || event.kind == EventKind::Fetched || event.kind == EventKind::Reserved ||
                                   event.kind == EventKind::Released || event.kind == EventKind::HandedOver || event.kind == EventKind::Read;
            if (ofADomain && domains_.insert(event.domain).second) {
                text += std::format("d\t{}\t{}\n", event.domain, onOneLine(stream.domainName(event.domain)));
            }
            text += std::format("e\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", event.sequence, event.at.count(), toString(event.kind), event.executor, event.what,
                                event.domain, event.bytes, event.count, event.took.count());
        }
        next_ = events.back().sequence + 1;
        written_ += events.size();
        file_.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!file_) {
            return fail(ErrorCode::Io, std::format("cannot write to '{}'", path_.string()));
        }
        return {};
    }

    /// Gives what was written so far to the system, so that the file can be read while it is still written.
    [[nodiscard]] Result<void> flush() {
        file_.flush();
        if (!file_) {
            return fail(ErrorCode::Io, std::format("cannot write to '{}'", path_.string()));
        }
        return {};
    }

    /// Flushes the file. A file that was not closed may miss its last events.
    [[nodiscard]] Result<void> close() {
        if (file_.is_open()) {
            file_.close();
            if (file_.fail()) {
                return fail(ErrorCode::Io, std::format("cannot close '{}'", path_.string()));
            }
        }
        return {};
    }

    [[nodiscard]] std::uint64_t written() const noexcept { return written_; }
    /// Events the stream had dropped before they could be written.
    [[nodiscard]] std::uint64_t lost() const noexcept { return lost_; }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    EventsWriter(std::ofstream file, std::filesystem::path path) : file_{std::move(file)}, path_{std::move(path)} {}

    std::ofstream file_;
    std::filesystem::path path_;
    std::uint64_t next_{0}; ///< The sequence of the first event not written yet.
    std::uint64_t written_{0};
    std::uint64_t lost_{0};
    std::set<std::uint32_t> names_;
    std::set<std::uint32_t> domains_;
};

/// What an events file holds.
struct EventsRead {
    std::vector<Event> events;                     ///< In the order of their sequence.
    std::map<std::uint32_t, std::string> names;    ///< The names the numbers of the events stand for.
    std::map<std::uint32_t, std::string> domains;  ///< What the memory domains are.
    std::uint64_t lost{0};                         ///< Events the file says it does not have.

    /// What a memory domain is, in the words of the file; the host's when no event of the file was about it.
    [[nodiscard]] std::string domainName(std::uint32_t domain) const {
        const auto found = domains.find(domain);
        return found != domains.end() ? found->second : domain == hostMemory ? std::string{"host memory"} : domain == fileEnd ? std::string{"a file"} : std::format("memory domain {}", domain);
    }
};

/// Reads an events file. Fails with Format, and the number of the line, when the file is not one
/// or when a line cannot be honoured.
[[nodiscard]] Result<EventsRead> readEvents(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return fail(ErrorCode::Io, std::format("cannot open '{}'", path.string()));
    }
    EventsRead read;
    std::uint64_t number = 0;
    std::uint64_t expected = 0; // the sequence the next event has to have
    bool afterAGap = false;     // a gap was read, and the event that follows it was not yet
    const auto bad = [&](std::string_view what) {
        return fail(ErrorCode::Format, std::format("'{}', line {}: {}", path.string(), number, what));
    };
    // A line is read into a place of a fixed size: one that does not fit is refused before more of it is read.
    std::vector<char> buffer(longestEventsLine + 2);
    for (;;) {
        file.getline(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        if (file.bad()) {
            return fail(ErrorCode::Io, std::format("'{}' could not be read to its end", path.string()));
        }
        if (file.gcount() == 0 && file.eof()) {
            break;
        }
        ++number;
        if (file.fail() && !file.eof()) {
            return bad("a line longer than an events file has");
        }
        // The line is the bytes that were read, less the end of line when there was one: a byte of zero in it is no
        // end, and what follows it is not left unread.
        const auto taken = static_cast<std::size_t>(file.gcount());
        const std::string_view line{buffer.data(), file.eof() ? taken : taken - 1};
        if (line.contains('\0')) {
            return bad("a byte of zero, which an events file does not have");
        }
        if (number == 1) {
            if (line != eventsSignature) {
                return fail(ErrorCode::Format, std::format("'{}' is not an events file of WorldBolt", path.string()));
            }
            continue;
        }
        std::vector<std::string_view> fields;
        for (const auto field : std::views::split(line, '\t')) {
            fields.emplace_back(field.begin(), field.end());
        }
        const auto whole = [](std::string_view text) -> std::optional<std::uint64_t> {
            std::uint64_t value = 0;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
            return error == std::errc{} && end == text.data() + text.size() && !text.empty() ? std::optional{value} : std::nullopt;
        };
        const auto small = [&](std::string_view text) -> std::optional<std::uint32_t> {
            const auto value = whole(text);
            return value && *value <= std::numeric_limits<std::uint32_t>::max() ? std::optional{static_cast<std::uint32_t>(*value)} : std::nullopt;
        };
        const auto time = [&](std::string_view text) -> std::optional<std::chrono::nanoseconds> {
            const auto value = whole(text);
            return value && *value <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
                       ? std::optional{std::chrono::nanoseconds{static_cast<std::int64_t>(*value)}}
                       : std::nullopt;
        };
        if (fields.empty() || fields[0].size() != 1) {
            return bad("a line that says nothing an events file says");
        }
        switch (fields[0][0]) {
        case 'n':
        case 'd': {
            const auto key = fields.size() == 3 ? small(fields[1]) : std::nullopt;
            if (!key) {
                return bad("a name or a domain without its number");
            }
            (fields[0][0] == 'n' ? read.names : read.domains)[*key] = std::string{fields[2]};
            break;
        }
        case 'l': {
            // A gap starts where the events stop and says where they go on: it accounts for every event between.
            const auto before = fields.size() == 3 ? whole(fields[1]) : std::nullopt;
            const auto count = fields.size() == 3 ? whole(fields[2]) : std::nullopt;
            if (!before || !count || *count == 0 || *count > *before || afterAGap || *before - *count != expected) {
                return bad("a gap that is not of the events missing there");
            }
            read.lost += *count;
            expected = *before;
            afterAGap = true;
            break;
        }
        case 'e': {
            if (fields.size() != 10) {
                return bad("an event without its nine fields");
            }
            const auto sequence = whole(fields[1]);
            const auto at = time(fields[2]);
            const auto kind = eventKindOf(fields[3]);
            const auto executor = small(fields[4]);
            const auto what = small(fields[5]);
            const auto domain = small(fields[6]);
            const auto bytes = whole(fields[7]);
            const auto count = whole(fields[8]);
            const auto took = time(fields[9]);
            if (!sequence || !at || !kind || !executor || !what || !domain || !bytes || !count || !took) {
                return bad("an event with a field that is not what it should be");
            }
            if (*sequence != expected) {
                return bad("an event that does not follow the one before it, with no gap that says so");
            }
            ++expected;
            afterAGap = false;
            read.events.push_back({.sequence = *sequence,
                                   .at = *at,
                                   .kind = *kind,
                                   .executor = *executor,
                                   .what = *what,
                                   .domain = *domain,
                                   .bytes = *bytes,
                                   .count = *count,
                                   .took = *took});
            break;
        }
        default: return bad("a line that says nothing an events file says");
        }
    }
    if (number == 0) {
        return fail(ErrorCode::Format, std::format("'{}' is not an events file of WorldBolt", path.string()));
    }
    if (afterAGap) {
        return bad("a gap with no event after it");
    }
    return read;
}

} // namespace worldbolt
