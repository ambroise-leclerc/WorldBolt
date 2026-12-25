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

export module worldbolt.terms;

import std;
import worldbolt.core;

export namespace worldbolt {

/// The longest text of the terms, in bytes: it is shown on one line of a page.
constexpr std::size_t longestTerm = 300;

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
            return fail(ErrorCode::Format, std::format("the terms of the weights cannot be shown: their '{}' is not one line of 1 to {} bytes", keys[i], longestTerm));
        }
        stated[i] = text;
    }
    if (std::ranges::none_of(stated, [](const auto& text) { return text.has_value(); })) {
        return std::optional<Terms>{};
    }
    if (!stated[0]) {
        return fail(ErrorCode::Format, "the weights state limits to their use and no licence that sets them");
    }
    Terms terms{.licence = *stated[0], .limits = std::nullopt, .from = stated[2].value_or(""), .read = stated[3].value_or("")};
    if (stated[1]) {
        std::vector<std::string>& limits = terms.limits.emplace();
        for (const auto part : std::views::split(std::string_view{*stated[1]}, ',')) {
            std::string_view word{part};
            const auto first = word.find_first_not_of(' ');
            word = first == std::string_view::npos ? std::string_view{} : word.substr(first, word.find_last_not_of(' ') - first + 1);
            if (word.empty()) {
                return fail(ErrorCode::Format, "the weights state a limit to their use that is empty");
            }
            if (!std::ranges::contains(limits, word)) {
                limits.emplace_back(word);
            }
        }
        if (std::ranges::contains(limits, "none")) {
            if (limits.size() != 1) {
                return fail(ErrorCode::Format, "the weights state that their licence limits nothing, and what it limits");
            }
            limits.clear();
        }
    }
    return std::optional{std::move(terms)};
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
