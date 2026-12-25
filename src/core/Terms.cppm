// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.terms
// Role: the terms under which a weights file may be used, as the file states them (ADR-022): its
//       licence, what that licence limits, whose data imposes it, and the day it was read. They
//       travel in the metadata of the file, so that they cannot be separated from it, and are
//       said wherever its weights are used. They are quoted, not interpreted: the workshop
//       refuses no use, and a word it does not know is shown as it stands, never left out.
//
//       In the metadata:
//         licence          the licence, as whoever made the weights states it
//         licence_limits   what it limits, words separated by commas, or "none"
//         licence_from     what imposes it: the data the weights were trained on
//         licence_read     the day it was read
//
//       A recording of data brought from elsewhere states the terms of that data in the same
//       words, and weights trained on recordings state the terms of all of them together.

export module worldbolt.terms;

import std;
import worldbolt.core;

export namespace worldbolt {

/// The longest text of the terms, in bytes: it is shown on one line of a page.
constexpr std::size_t longestTerm = 300;

/// The limit of several terms together when one of them does not say what its licence limits.
constexpr std::string_view limitNotStated = "not-stated";

/// What a limit says in full, or nothing for a word this version does not know.
[[nodiscard]] constexpr std::string_view meaningOf(std::string_view limit) noexcept {
    if (limit == "attribution") {
        return "whoever made the data is credited";
    }
    if (limit == "non-commercial") {
        return "not for commercial use";
    }
    if (limit == "share-alike") {
        return "what is made of them is shared under the same licence";
    }
    if (limit == "research-only") {
        return "for research only";
    }
    if (limit == limitNotStated) {
        return "one of these licences comes without what it limits: read it";
    }
    return {};
}

/// The terms a file states.
struct Terms {
    std::string licence{};
    /// The words of its limits, in the order of the file. Nothing: the file does not say whether
    /// there are any, which is not that there are none. Empty: it says that there are none.
    std::optional<std::vector<std::string>> limits{};
    std::string from{}; ///< Empty when the file does not say.
    std::string read{}; ///< Empty when the file does not say.

    [[nodiscard]] bool operator==(const Terms&) const = default;

    /// Whether whoever uses the weights has to be told of something.
    [[nodiscard]] bool restricted() const noexcept { return !limits || !limits->empty(); }
};

/// The terms the metadata of a file state, or nothing when they state none. Fails with Format when
/// they state limits without a licence, or say anything that cannot be shown on a line: terms that
/// cannot be told are not ignored.
[[nodiscard]] Result<std::optional<Terms>> termsOf(const std::map<std::string, std::string, std::less<>>& metadata) {
    constexpr std::array<std::string_view, 4> keys{"licence", "licence_limits", "licence_from", "licence_read"};
    std::array<std::optional<std::string>, 4> stated{};
    for (std::size_t i = 0; i < keys.size(); ++i) {
        auto found = metadata.find(keys[i]);
        if (i == 0 && found == metadata.end()) {
            found = metadata.find("license"); // as files published by others may spell it
        }
        if (found == metadata.end()) {
            continue;
        }
        const std::string& text = found->second;
        if (text.empty() || text.size() > longestTerm ||
            std::ranges::any_of(text, [](char c) { return static_cast<unsigned char>(c) < 0x20 || c == 0x7F; })) {
            return fail(ErrorCode::Format, std::format("the terms of its use cannot be shown: their '{}' is not one line of 1 to {} bytes", keys[i], longestTerm));
        }
        stated[i] = text;
    }
    if (std::ranges::none_of(stated, [](const auto& text) { return text.has_value(); })) {
        return std::optional<Terms>{};
    }
    if (!stated[0]) {
        return fail(ErrorCode::Format, "it states limits to its use and no licence that sets them");
    }
    Terms terms{.licence = *stated[0], .limits = std::nullopt, .from = stated[2].value_or(""), .read = stated[3].value_or("")};
    if (stated[1]) {
        std::vector<std::string>& limits = terms.limits.emplace();
        for (const auto part : std::views::split(std::string_view{*stated[1]}, ',')) {
            std::string_view word{part};
            const auto first = word.find_first_not_of(' ');
            word = first == std::string_view::npos ? std::string_view{} : word.substr(first, word.find_last_not_of(' ') - first + 1);
            if (word.empty()) {
                return fail(ErrorCode::Format, "it states a limit to its use that is empty");
            }
            if (!std::ranges::contains(limits, word)) {
                limits.emplace_back(word);
            }
        }
        if (std::ranges::contains(limits, "none")) {
            if (limits.size() != 1) {
                return fail(ErrorCode::Format, "it states that its licence limits nothing, and what it limits");
            }
            limits.clear();
        }
    }
    return std::optional{std::move(terms)};
}

/// The terms as the entries `termsOf` reads.
[[nodiscard]] std::map<std::string, std::string, std::less<>> entriesOf(const Terms& terms) {
    std::map<std::string, std::string, std::less<>> entries{{"licence", terms.licence}};
    if (terms.limits) {
        std::string& words = entries["licence_limits"];
        for (const std::string& limit : *terms.limits) {
            words += std::format("{}{}", words.empty() ? "" : ", ", limit);
        }
        if (words.empty()) {
            words = "none";
        }
    }
    if (!terms.from.empty()) {
        entries["licence_from"] = terms.from;
    }
    if (!terms.read.empty()) {
        entries["licence_read"] = terms.read;
    }
    return entries;
}

/// The terms of what is made from several things at once, such as weights trained on several
/// recordings: every licence, every limit, everything that imposes one and every day, each once
/// and in the order they come. No limit is left out, and none is weighed against another: a
/// licence that comes without its limits stays one to read. Nothing when none of them has terms.
/// Fails when the whole is longer than a line that can be shown: it is not cut.
[[nodiscard]] Result<std::optional<Terms>> termsTogether(std::span<const std::optional<Terms>> each) {
    std::optional<Terms> together;
    std::vector<std::string> licences;
    std::vector<std::string> limits;
    std::vector<std::string> origins;
    std::vector<std::string> days;
    const auto once = [](std::vector<std::string>& into, const std::string& text) {
        if (!text.empty() && !std::ranges::contains(into, text)) {
            into.push_back(text);
        }
    };
    bool allSay = true;
    for (const std::optional<Terms>& terms : each) {
        if (!terms) {
            continue;
        }
        together.emplace();
        once(licences, terms->licence);
        once(origins, terms->from);
        once(days, terms->read);
        allSay = allSay && terms->limits.has_value();
        for (const std::string& limit : terms->limits.value_or(std::vector<std::string>{})) {
            once(limits, limit);
        }
    }
    if (!together) {
        return together;
    }
    const auto joined = [](const std::vector<std::string>& words, std::string_view between) {
        std::string text;
        for (const std::string& word : words) {
            text += std::format("{}{}", text.empty() ? std::string_view{} : between, word);
        }
        return text;
    };
    together->licence = joined(licences, "; ");
    together->from = joined(origins, "; ");
    together->read = joined(days, ", ");
    if (allSay) {
        together->limits = std::move(limits);
    } else if (!limits.empty()) {
        once(limits, std::string{limitNotStated});
        together->limits = std::move(limits);
    }
    // Read as a file would be: what could not be told of the whole is refused here, and not when it is used.
    return termsOf(entriesOf(*together));
}

/// What the terms limit, in words: a sentence for each limit, and the word itself where this
/// version has no sentence for it.
[[nodiscard]] std::string describeLimits(const Terms& terms) {
    if (!terms.limits) {
        return "the file does not say what its licence limits: read it";
    }
    if (terms.limits->empty()) {
        return "none, as the file states";
    }
    std::string text;
    for (const std::string& limit : *terms.limits) {
        const std::string_view meaning = meaningOf(limit);
        text += std::format("{}{}", text.empty() ? "" : "; ", meaning.empty() ? std::format("'{}', which this version cannot explain: read the licence", limit) : std::string{meaning});
    }
    return text;
}

/// What is stated beside the origin of the data, on every window, of weights whose use is limited
/// or may be: their licence, then each limit. Nothing when the file says that nothing is limited,
/// or states no terms: that is said among the facts of the session, and warns of nothing.
[[nodiscard]] std::string statementOf(const std::optional<Terms>& terms) {
    return terms && terms->restricted() ? std::format("Weights under {}: {}.", terms->licence, describeLimits(*terms)) : std::string{};
}

/// The lines a command prints of the terms of the weights it uses, each a word and what it says,
/// without the end of the last line.
[[nodiscard]] std::string describeTerms(const std::optional<Terms>& terms) {
    if (!terms) {
        return "licence     not stated by the weights file";
    }
    std::string text = std::format("licence     {}, as the weights file states it", terms->licence);
    if (!terms->from.empty()) {
        text += std::format(", from {}", terms->from);
    }
    if (!terms->read.empty()) {
        text += std::format(", read on {}", terms->read);
    }
    return text + std::format("\nlimits      {}", describeLimits(*terms));
}

} // namespace worldbolt
