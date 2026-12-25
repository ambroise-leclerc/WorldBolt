// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.compute.splitplan
// Role: a plan on one or two executors, for a model made of blocks computed one after the other
//       (ADR-012; roadmap, E3): which blocks each computes, the weights it is given, what goes
//       from where to where at each step, and the most the first may hold in its memory. A plan is
//       data. It is written to a file, read back, and refused with the reason when what it is
//       asked for is not what it was made for: other weights, another program, another device or
//       driver. It is never adjusted.
//
// It holds nothing that changes from one run to the next, and so no time: the plan was the
// fastest measured when it was made, and says nothing of how fast it is now.
//
// Layout of the file: text, a line for each thing, its fields separated by tabs.
//
//   WBPLAN 1
//   w  <sha256 of the weights file>
//   p  <digest of the program>  <blocks>  <heads>
//   b  <bytes>                                 only with a budget: the most the first segment may hold
//   s  <first block>  <last block>  <backend>  <accelerator, or ->  <precision>  <weight bytes>  <device>
//   t  <from>  <to>  <bytes>                   a transfer of each step, in their order
//   z  <digest of the lines above>             the last line

export module worldbolt.compute.splitplan;

import std;
import worldbolt.core;
import worldbolt.compute.tensor;
import worldbolt.compute.sha256;
import worldbolt.compute.backend;
import worldbolt.compute.plan;

export namespace worldbolt::compute {

/// The blocks one executor computes, and what it is.
struct PlanSegment {
    std::size_t firstBlock{1}; ///< Counted from 1, as a report says them.
    std::size_t lastBlock{0};
    std::string backend{};     ///< The backend's name: "reference", "AVX2", "Vulkan".
    std::optional<std::size_t> accelerator{}; ///< As the inventory numbers it. Absent: the processor.
    std::string precision{};
    std::uint64_t weightBytes{0};
    std::string device{}; ///< The adapter and its driver. Empty for the processor.
    bool operator==(const PlanSegment&) const = default;
};

/// Bytes that go from one memory to another at each step: "host", or "accelerator 0".
struct StepTransfer {
    std::string from{};
    std::string to{};
    std::uint64_t bytes{0};
    bool operator==(const StepTransfer&) const = default;
};

struct SplitPlan {
    std::string weights{}; ///< The SHA-256 of the weights file it was made for.
    std::string program{}; ///< The digest of what the model asks of a backend for a step.
    std::size_t blocks{0};
    std::size_t heads{0};
    std::optional<std::uint64_t> budget{}; ///< The most the executor of the first segment may hold in its memory.
    std::vector<PlanSegment> segments{};   ///< One or two, which hold every block once.
    std::vector<StepTransfer> transfers{};
    bool operator==(const SplitPlan&) const = default;

    /// The bytes placed on an accelerator, and brought back from one, at each step.
    [[nodiscard]] std::pair<std::uint64_t, std::uint64_t> movedPerStep() const noexcept {
        std::pair<std::uint64_t, std::uint64_t> moved{0, 0};
        for (const StepTransfer& transfer : transfers) {
            (transfer.to == "host" ? moved.second : moved.first) += transfer.bytes;
        }
        return moved;
    }
};

/// A text as a field of the file holds it: what is not printed is a space.
[[nodiscard]] std::string onePlanField(std::string_view text) {
    std::string result{text.substr(0, 512)};
    for (char& character : result) {
        if (static_cast<unsigned char>(character) < 0x20) {
            character = ' ';
        }
    }
    return result;
}

/// The segment a backend is in a plan.
[[nodiscard]] PlanSegment segmentOn(const Backend& backend, std::optional<std::size_t> accelerator, std::size_t firstBlock, std::size_t lastBlock, std::uint64_t weightBytes) {
    return {.firstBlock = firstBlock,
            .lastBlock = lastBlock,
            .backend = onePlanField(backend.name()),
            .accelerator = accelerator,
            .precision = std::string{toString(backend.precision())},
            .weightBytes = weightBytes,
            .device = onePlanField(backend.device())};
}

/// What moves at each step: what is given to the step goes to the first segment, what the first
/// gives goes to host memory and from there to the second, and what the last gives comes back.
/// An executor of the processor computes where these already are, and nothing moves for it.
/// The three are sizes in 32-bit floats: to and from an accelerator that holds its tensors in
/// 16-bit ones, half of that moves.
[[nodiscard]] std::vector<StepTransfer> transfersOf(std::span<const PlanSegment> segments, std::uint64_t given, std::uint64_t between, std::uint64_t result) {
    std::vector<StepTransfer> transfers;
    for (std::size_t i = 0; i < segments.size(); ++i) {
        if (!segments[i].accelerator) {
            continue;
        }
        const std::string there = std::format("accelerator {}", *segments[i].accelerator);
        const auto moved = [&](std::uint64_t bytes) { return segments[i].precision == toString(ElementType::Float16) ? bytes / sizeof(float) * elementSize(ElementType::Float16) : bytes; };
        transfers.push_back({.from = "host", .to = there, .bytes = moved(i == 0 ? given : between)});
        transfers.push_back({.from = there, .to = "host", .bytes = moved(i + 1 == segments.size() ? result : between)});
    }
    return transfers;
}

/// The text of a plan, without its last line. Two runs that make the same plan give the same.
[[nodiscard]] std::string textOf(const SplitPlan& plan) {
    std::string text = std::format("WBPLAN 1\nw\t{}\np\t{}\t{}\t{}\n", plan.weights, plan.program, plan.blocks, plan.heads);
    if (plan.budget) {
        text += std::format("b\t{}\n", *plan.budget);
    }
    for (const PlanSegment& segment : plan.segments) {
        text += std::format("s\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", segment.firstBlock, segment.lastBlock, segment.backend,
                            segment.accelerator ? std::to_string(*segment.accelerator) : std::string{"-"}, segment.precision, segment.weightBytes, segment.device);
    }
    for (const StepTransfer& transfer : plan.transfers) {
        text += std::format("t\t{}\t{}\t{}\n", transfer.from, transfer.to, transfer.bytes);
    }
    return text;
}

[[nodiscard]] std::string digestOfText(std::string_view text) {
    return sha256(std::span<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

/// What names a plan in a result: the first digits of the digest of its text.
[[nodiscard]] std::string identityOf(const SplitPlan& plan) { return digestOfText(textOf(plan)).substr(0, 12); }

/// The segments of a plan in one line.
[[nodiscard]] std::string segmentsInWords(const SplitPlan& plan) {
    std::string words;
    for (const PlanSegment& segment : plan.segments) {
        words += std::format("{}blocks {} to {} on the {} backend{}, {}", words.empty() ? "" : "; ", segment.firstBlock, segment.lastBlock, segment.backend,
                             segment.accelerator && segment.precision == toString(ElementType::Float16) ? " in 16-bit floats" : "",
                             segment.accelerator ? std::format("on accelerator {} ({})", *segment.accelerator, segment.device) : std::string{"on the processor"});
    }
    return words;
}

/// The plan for a reader, as the lines of a report.
[[nodiscard]] std::string describe(const SplitPlan& plan) {
    std::string text = std::format("plan        {}: {}\n", identityOf(plan), segmentsInWords(plan));
    std::string weights;
    for (const PlanSegment& segment : plan.segments) {
        weights += std::format("{}{}", weights.empty() ? "" : " and ", planBytes(segment.weightBytes));
    }
    text += std::format("            weights, placed once: {}\n", weights);
    if (plan.budget) {
        text += std::format("            the first may hold {} at most in its memory\n", planBytes(*plan.budget));
    }
    for (const StepTransfer& transfer : plan.transfers) {
        text += std::format("            at each image, {} from {} to {}\n", planBytes(transfer.bytes), transfer.from, transfer.to);
    }
    if (plan.transfers.empty()) {
        text += "            nothing moves: every block is computed in host memory\n";
    }
    return text;
}

/// Why a plan that was read does not hold for what would be made now, in words: the first thing
/// that differs. Nothing when the two are the same plan.
[[nodiscard]] std::optional<std::string> whyNotHeld(const SplitPlan& read, const SplitPlan& now) {
    if (read.weights != now.weights) {
        return std::format("it was made for the weights {}, and these are {}", read.weights.substr(0, 12), now.weights.substr(0, 12));
    }
    if (read.program != now.program || read.blocks != now.blocks || read.heads != now.heads) {
        return "it was made for another program: the same weights now ask something else of a backend";
    }
    for (std::size_t i = 0; i < read.segments.size() && i < now.segments.size(); ++i) {
        const PlanSegment& was = read.segments[i];
        const PlanSegment& is = now.segments[i];
        if (was.backend != is.backend || was.device != is.device || was.accelerator != is.accelerator) {
            const auto named = [](const PlanSegment& segment) {
                return std::format("the {} backend, on {}", segment.backend, segment.accelerator ? std::format("accelerator {} ({})", *segment.accelerator, segment.device) : std::string{"the processor"});
            };
            return std::format("it was made for {}, and this machine shows {}", named(was), named(is));
        }
    }
    if (!(read == now)) {
        return "its blocks, its weights or its transfers are not those this version of the workshop gives it";
    }
    return std::nullopt;
}

/// The text of a file that holds a plan: its lines, then the one that closes them.
[[nodiscard]] std::string fileTextOf(const SplitPlan& plan) {
    const std::string text = textOf(plan);
    return text + "z\t" + digestOfText(text) + '\n';
}

/// Writes a plan to a file that is not there yet: a plan that was written is a record.
[[nodiscard]] Result<void> writePlan(const std::filesystem::path& path, const SplitPlan& plan) {
    std::ofstream file{path, std::ios::binary | std::ios::noreplace};
    if (!file) {
        std::error_code ignored;
        const bool taken = std::filesystem::symlink_status(path, ignored).type() != std::filesystem::file_type::not_found && !ignored;
        return fail(ErrorCode::Io, std::format("cannot create '{}'{}", path.string(), taken ? ": a file that exists is not written over" : ""));
    }
    file << fileTextOf(plan);
    file.close();
    if (!file) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored); // what this call created, and could not write whole
        return fail(ErrorCode::Io, std::format("cannot write '{}'", path.string()));
    }
    return {};
}

/// The most a text that holds a plan is long.
inline constexpr std::size_t largestPlanText = 64 * 1024;

/// The plan of the text of a file. One that is not a plan, that was changed or cut short, or whose blocks are not each in
/// one segment, is refused with the line that says so, after `where`, which names what holds the text.
[[nodiscard]] Result<SplitPlan> parsePlan(std::string_view text, std::string_view where) {
    std::size_t number = 0;
    const auto refuse = [&](std::string_view what) { return fail(ErrorCode::Format, std::format("{}, line {}: {}", where, number, what)); };
    if (text.size() > largestPlanText) {
        return refuse("longer than a plan is");
    }
    const auto whole = [](std::string_view word) -> std::optional<std::uint64_t> {
        std::uint64_t value = 0;
        const auto [end, error] = std::from_chars(word.data(), word.data() + word.size(), value);
        return error == std::errc{} && end == word.data() + word.size() && !word.empty() ? std::optional{value} : std::nullopt;
    };
    const auto isDigest = [](std::string_view word) {
        return word.size() == 64 && std::ranges::all_of(word, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
    };
    SplitPlan plan;
    bool ended = false;
    std::size_t at = 0;
    while (at < text.size()) {
        ++number;
        const std::size_t end = text.find('\n', at);
        if (end == std::string_view::npos) {
            return refuse("it was cut short");
        }
        const std::string_view line = text.substr(at, end - at);
        if (ended) {
            return refuse("a line after its last");
        }
        std::vector<std::string_view> fields;
        for (const auto field : std::views::split(line, '\t')) {
            fields.emplace_back(field.begin(), field.end());
        }
        if (number == 1) {
            if (line != "WBPLAN 1") {
                return refuse("not a plan of WorldBolt");
            }
        } else if (fields.size() == 2 && fields[0] == "w" && plan.weights.empty() && isDigest(fields[1])) {
            plan.weights = fields[1];
        } else if (fields.size() == 4 && fields[0] == "p" && plan.program.empty() && isDigest(fields[1])) {
            const auto blocks = whole(fields[2]);
            const auto heads = whole(fields[3]);
            if (!blocks || !heads || *blocks == 0 || *blocks > 4096 || *heads == 0 || *heads > 1024) {
                return refuse("a program that is not what it should be");
            }
            plan.program = fields[1];
            plan.blocks = *blocks;
            plan.heads = *heads;
        } else if (fields.size() == 2 && fields[0] == "b" && !plan.budget && whole(fields[1])) {
            plan.budget = whole(fields[1]);
        } else if (fields.size() == 8 && fields[0] == "s") {
            const auto first = whole(fields[1]);
            const auto last = whole(fields[2]);
            const auto accelerator = whole(fields[4]);
            const auto bytes = whole(fields[6]);
            const std::size_t expected = plan.segments.empty() ? 1 : plan.segments.back().lastBlock + 1;
            if (!first || !last || !bytes || *first != expected || *last < *first || *last > plan.blocks || (!accelerator && fields[4] != "-") || plan.segments.size() == 2) {
                return refuse("a segment that is not what it should be");
            }
            plan.segments.push_back({.firstBlock = *first,
                                     .lastBlock = *last,
                                     .backend = std::string{fields[3]},
                                     .accelerator = accelerator,
                                     .precision = std::string{fields[5]},
                                     .weightBytes = *bytes,
                                     .device = std::string{fields[7]}});
        } else if (fields.size() == 4 && fields[0] == "t" && whole(fields[3]) && plan.transfers.size() < 4) {
            plan.transfers.push_back({.from = std::string{fields[1]}, .to = std::string{fields[2]}, .bytes = *whole(fields[3])});
        } else if (fields.size() == 2 && fields[0] == "z") {
            if (fields[1] != digestOfText(text.substr(0, at))) {
                return refuse("the lines above are not those that were written");
            }
            ended = true;
        } else {
            return refuse("a line that says nothing a plan says");
        }
        at = end + 1;
    }
    if (!ended) {
        return refuse(number == 0 ? "not a plan of WorldBolt" : "it was cut short");
    }
    if (plan.weights.empty() || plan.program.empty() || plan.segments.empty() || plan.segments.back().lastBlock != plan.blocks) {
        return refuse("it does not say who computes every block of which model");
    }
    return plan;
}

/// Reads a plan from a file.
[[nodiscard]] Result<SplitPlan> readPlan(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return fail(ErrorCode::Io, std::format("cannot open '{}'", path.string()));
    }
    std::string text(largestPlanText + 1, '\0');
    file.read(text.data(), static_cast<std::streamsize>(text.size()));
    text.resize(static_cast<std::size_t>(std::max<std::streamsize>(file.gcount(), 0)));
    if (file.bad()) {
        return fail(ErrorCode::Io, std::format("cannot read '{}'", path.string()));
    }
    return parsePlan(text, std::format("'{}'", path.string()));
}

} // namespace worldbolt::compute
