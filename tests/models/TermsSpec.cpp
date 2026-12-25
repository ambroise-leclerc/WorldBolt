// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/models
// Role: scenarios for the terms a weights file states for its use (ADR-022): what is read of
//       them, what is refused, that a model says those of its weights, and that every file
//       committed under models/ is where its terms put it.

import std;
import speclab;
import worldbolt.core;
import worldbolt.terms;
import worldbolt.models;
import worldbolt.models.learned;
import worldbolt.compute.backend;
import worldbolt.compute.safetensors;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using speclab::core::Assertions;
using worldbolt::test::TempFile;
using Metadata = std::map<std::string, std::string, std::less<>>;

const std::filesystem::path modelsFolder{WORLDBOLT_MODELS_DIR};

Metadata restrictedTerms() {
    return {{"licence", "CC BY-NC-SA 4.0"}, {"licence_limits", "attribution, non-commercial, share-alike"}, {"licence_from", "Test loops v1.2"}, {"licence_read", "2026-12-25"}};
}

std::string textOf(const std::filesystem::path& file) {
    std::ifstream in{file, std::ios::binary};
    return {std::istreambuf_iterator<char>{in}, {}};
}

/// The weights of a committed version, with these entries added to what their file states.
Result<std::vector<std::uint8_t>> weightsStating(const Metadata& added) {
    auto weights = compute::readSafetensors(modelsFolder / "patch-predictor-v6.safetensors");
    Assertions::require(weights.has_value(), "the committed weights must be readable");
    Metadata metadata = weights->metadata;
    for (const auto& [key, text] : added) {
        metadata[key] = text;
    }
    return compute::encodeSafetensors(weights->tensors, metadata);
}

void write(const std::filesystem::path& file, std::span<const std::uint8_t> bytes) {
    std::filesystem::create_directories(file.parent_path());
    std::ofstream out{file, std::ios::binary};
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    Assertions::require(out.good(), "the file must be written");
}

/// What is wrong in a folder of committed weights, a line for each fault: a file under restricted
/// terms is in `restricted/` and says its licence, its limits, what imposes them and the day they
/// were read; no other file limits its use; each is in the table of its folder, by its name and
/// its digest; and `published/` holds examples only.
std::vector<std::string> faultsOf(const std::filesystem::path& folder) {
    std::vector<std::string> faults;
    for (const auto& entry : std::filesystem::recursive_directory_iterator{folder}) {
        if (!entry.is_regular_file() || entry.path().extension() != ".safetensors") {
            continue;
        }
        const std::filesystem::path place = entry.path().parent_path();
        const std::string name = entry.path().filename().string();
        if (place == folder / "published") {
            // What the publisher's code gave of published weights: examples, and never weights.
            if (!name.ends_with(".example.safetensors")) {
                faults.push_back(std::format("{}: weights published by others are fetched, not committed", name));
            }
            continue;
        }
        const auto weights = compute::readSafetensors(entry.path());
        const auto terms = weights ? termsOf(weights->metadata) : std::unexpected(weights.error());
        if (!terms) {
            faults.push_back(std::format("{}: {}", name, terms.error().message));
            continue;
        }
        if (const std::string table = textOf(place / "README.md"); !table.contains(std::format("`{}` | `{}`", name, weights->sha256))) {
            faults.push_back(std::format("{}: not in the table of its folder with its digest", name));
        }
        if (place == folder) {
            if (*terms && (*terms)->restricted()) {
                faults.push_back(std::format("{}: its use is limited, it belongs in restricted/", name));
            }
        } else if (place != folder / "restricted") {
            faults.push_back(std::format("{}: in no folder of the register", name));
        } else if (!*terms || !(*terms)->limits || (*terms)->limits->empty() || (*terms)->from.empty() || (*terms)->read.empty()) {
            faults.push_back(std::format("{}: does not state its licence, its limits, what imposes them and the day they were read", name));
        }
    }
    return faults;
}

const speclab::Register termsAreRead{"The terms a weights file states for its use are read whole, or refused", "models,unit", [] {
    return speclab::Test("MOD-TERMS-001")
        .Then("a licence, its limits, what imposes them and their day are told in words; a silence is told as one; what cannot be told is refused", [] {
            const auto terms = termsOf(restrictedTerms());
            Assertions::require(terms.has_value() && terms->has_value(), "the terms must be read");
            Assertions::assertTrue((*terms)->restricted() && **terms == Terms{.licence = "CC BY-NC-SA 4.0",
                                                                              .limits = std::vector<std::string>{"attribution", "non-commercial", "share-alike"},
                                                                              .from = "Test loops v1.2",
                                                                              .read = "2026-12-25"},
                                   "they are those of the file");
            Assertions::assertEqual(std::string{"licence     CC BY-NC-SA 4.0, as the weights file states it, from Test loops v1.2, read on 2026-12-25\n"
                                                "limits      whoever made the data is credited; not for commercial use; what is made of them is shared under the same licence"},
                                    describeTerms(*terms));

            // Saying nothing is not saying that nothing is limited.
            const auto silent = termsOf({{"format", "a format"}});
            Assertions::assertTrue(silent.has_value() && !silent->has_value() && describeTerms(*silent) == "licence     not stated by the weights file", "no term is told as such");
            const auto licenceOnly = termsOf({{"license", "apache-2.0"}});
            Assertions::assertTrue(licenceOnly.has_value() && *licenceOnly && (*licenceOnly)->licence == "apache-2.0" && !(*licenceOnly)->limits && (*licenceOnly)->restricted() &&
                                       describeLimits(**licenceOnly).contains("does not say"),
                                   "a licence whose limits are not said is one to read, spelled either way");
            const auto free = termsOf({{"licence", "EUPL-1.2"}, {"licence_limits", "none"}});
            Assertions::assertTrue(free.has_value() && *free && !(*free)->restricted(), "a file can say that nothing is limited");
            // A word of a later version is shown, and never dropped.
            const auto later = termsOf({{"licence", "A licence"}, {"licence_limits", "non-commercial,no-weekends"}});
            Assertions::assertTrue(later.has_value() && *later && describeLimits(**later) == "not for commercial use; 'no-weekends', which this version cannot explain: read the licence",
                                   "a limit with no words here is quoted");

            for (const Metadata& wrong : std::vector<Metadata>{{{"licence_limits", "non-commercial"}},
                                                              {{"licence_from", "a set"}},
                                                              {{"licence", ""}},
                                                              {{"licence", "two\nlines"}},
                                                              {{"licence", std::string(longestTerm + 1, 'x')}},
                                                              {{"licence", "CC0"}, {"licence_limits", "none, non-commercial"}},
                                                              {{"licence", "CC0"}, {"licence_limits", "attribution,,share-alike"}},
                                                              {{"licence", "CC0"}, {"licence_limits", " "}}}) {
                const auto refused = termsOf(wrong);
                Assertions::require(!refused.has_value() && refused.error().code == ErrorCode::Format, "terms that cannot be told are refused: '{}'",
                                    wrong.begin()->second.substr(0, 40));
            }
        })
        .Then("a model says the terms of its weights, and weights whose terms cannot be told make no model", [] {
            const auto backend = std::make_shared<const compute::ReferenceBackend>();
            const auto modelOf = [&](const Metadata& added) -> Result<std::unique_ptr<PatchPredictor>> {
                const auto bytes = weightsStating(added);
                Assertions::require(bytes.has_value(), "the weights must be written");
                const auto weights = compute::parseSafetensors(*bytes);
                Assertions::require(weights.has_value(), "the weights must be read again");
                return PatchPredictor::create(*weights, backend);
            };
            const auto restricted = modelOf(restrictedTerms());
            Assertions::assertTrue(restricted.has_value() && (*restricted)->terms() && (*restricted)->terms()->licence == "CC BY-NC-SA 4.0", "the model says them");
            const auto silent = modelOf({});
            Assertions::assertTrue(silent.has_value() && !(*silent)->terms(), "it says none that were not stated");
            const auto refused = modelOf({{"licence_limits", "non-commercial"}});
            Assertions::assertTrue(!refused.has_value() && refused.error().message.contains("no licence that sets them"), "limits without a licence are not ignored");
        })
        .Execute();
}};

const speclab::Register committedWeightsAreInTheirPlace{"Every committed weights file is where the terms it states put it", "models,unit", [] {
    return speclab::Test("MOD-TERMS-002")
        .Then("no file of the repository is at fault, and each fault is found in a folder built with it", [] {
            const auto none = faultsOf(modelsFolder);
            Assertions::require(none.empty(), "{}", none.empty() ? "" : none.front());

            const TempFile folder{"models"};
            const auto put = [&](const std::filesystem::path& where, const Metadata& added, bool inTable = true) {
                const auto bytes = weightsStating(added);
                Assertions::require(bytes.has_value(), "the weights must be written");
                write(folder.path() / where, *bytes);
                const auto digest = compute::readSafetensors(folder.path() / where)->sha256;
                std::ofstream table{(folder.path() / where).parent_path() / "README.md", std::ios::app};
                table << std::format("| `{}` | `{}` |\n", where.filename().string(), inTable ? digest : "another");
            };
            put("own.safetensors", {});
            put("restricted/said.safetensors", restrictedTerms());
            Assertions::assertTrue(faultsOf(folder.path()).empty(), "a file of the workshop's own, and one that says its limits in the folder for them");

            const auto faultAfter = [&](const std::filesystem::path& where, const Metadata& added, std::string_view expected, bool inTable = true) {
                put(where, added, inTable);
                const auto faults = faultsOf(folder.path());
                Assertions::require(faults.size() == 1 && faults[0].contains(expected), "one fault is expected, '{}', not {}: {}", expected, faults.size(),
                                    faults.empty() ? "" : faults[0]);
                std::filesystem::remove(folder.path() / where);
            };
            faultAfter("limited.safetensors", restrictedTerms(), "belongs in restricted/");
            faultAfter("read-it.safetensors", {{"licence", "A licence"}}, "belongs in restricted/");
            faultAfter("restricted/silent.safetensors", {}, "does not state its licence");
            Metadata undated = restrictedTerms();
            undated.erase("licence_read");
            faultAfter("restricted/undated.safetensors", undated, "the day they were read");
            faultAfter("unlisted.safetensors", {}, "not in the table", false);
            faultAfter("published/fetched.safetensors", {}, "are fetched, not committed");
            faultAfter("elsewhere/one.safetensors", {}, "in no folder of the register");
        })
        .Execute();
}};

const speclab::Register termsAddUp{"The terms of several things together hold every licence and every limit", "models,unit", [] {
    return speclab::Test("MOD-TERMS-003")
        .Then("each licence, limit, origin and day is stated once, whatever the order; what one of them leaves unsaid is not covered by what another says; a whole too long to be shown is refused, not cut", [] {
            const std::optional<Terms> a = Terms{.licence = "CC BY-NC 4.0", .limits = std::vector<std::string>{"attribution", "non-commercial"}, .from = "Set A 1", .read = "2026-12-24"};
            const std::optional<Terms> b = Terms{.licence = "CC BY-SA 4.0", .limits = std::vector<std::string>{"attribution", "share-alike"}, .from = "Set B 2", .read = "2026-12-25"};
            const std::optional<Terms> free = Terms{.licence = "CC0", .limits = std::vector<std::string>{}, .from = "Set C 3", .read = "2026-12-25"};
            const std::optional<Terms> unread = Terms{.licence = "A licence", .limits = std::nullopt, .from = "Set D 4", .read = ""};
            const auto together = [](std::vector<std::optional<Terms>> each) {
                const auto whole = termsTogether(each);
                Assertions::require(whole.has_value(), "they hold together: {}", whole ? "" : whole.error().message);
                return *whole;
            };
            Assertions::assertTrue(!together({}) && !together({std::nullopt, std::nullopt}), "nothing stated, nothing said");
            Assertions::assertTrue(together({a, std::nullopt, a}) == a, "said twice, stated once; and one that says nothing takes nothing away");
            Assertions::assertTrue(together({a, free, b}) == Terms{.licence = "CC BY-NC 4.0; CC0; CC BY-SA 4.0",
                                                                    .limits = std::vector<std::string>{"attribution", "non-commercial", "share-alike"},
                                                                    .from = "Set A 1; Set C 3; Set B 2",
                                                                    .read = "2026-12-24, 2026-12-25"},
                                   "every limit of every licence");
            Assertions::assertTrue(!together({free, free})->restricted(), "nothing limited, nothing limited together");
            Assertions::assertTrue(!together({free, unread})->limits && together({free, unread})->restricted(), "a licence to read stays one to read");
            const auto mixed = together({a, unread});
            Assertions::assertTrue(mixed->limits == std::vector<std::string>{"attribution", "non-commercial", "not-stated"} &&
                                       describeLimits(*mixed).ends_with("one of these licences comes without what it limits: read it"),
                                   "and is told beside the limits that are known");
            // What is written of them is what is read.
            for (const auto& each : {a, b, free, unread, mixed}) {
                const auto read = termsOf(entriesOf(*each));
                Assertions::assertTrue(read.has_value() && *read == each, "the entries of terms are read as the same terms");
            }
            std::vector<std::optional<Terms>> many;
            for (int i = 0; i < 12; ++i) {
                many.push_back(Terms{.licence = std::format("A licence with a rather long name, number {}", i), .limits = std::vector<std::string>{}});
            }
            Assertions::assertTrue(!termsTogether(many).has_value(), "a whole that no line can show is refused");
        })
        .Execute();
}};

} // namespace
