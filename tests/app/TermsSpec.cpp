// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the terms of weights as the commands that use them say them (ADR-022).

import std;
import speclab;
import worldbolt.core;
import worldbolt.compute.safetensors;
import worldbolt.models;
import worldbolt.app.options;
import worldbolt.app.engine;
import worldbolt.app.run;
import worldbolt.app.probe;
import worldbolt.app.train;
import worldbolt.app.workbench;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

/// Writes the weights of version 6 with these entries added to what their file states.
void writeWeights(const std::filesystem::path& file, const std::map<std::string, std::string>& added) {
    auto weights = compute::readSafetensors(std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors");
    Assertions::require(weights.has_value(), "the committed weights must be readable");
    for (const auto& [key, text] : added) {
        weights->metadata[key] = text;
    }
    const auto bytes = compute::encodeSafetensors(weights->tensors, weights->metadata);
    Assertions::require(bytes.has_value(), "the weights must be written");
    std::ofstream out{file, std::ios::binary};
    out.write(reinterpret_cast<const char*>(bytes->data()), static_cast<std::streamsize>(bytes->size()));
    Assertions::require(out.good(), "the file must be written");
}

const speclab::Register commandsSayTheTerms{"Every command that uses weights says the limits their file states", "app,integration", [] {
    return speclab::Test("APP-TERMS-001")
        .Then("a run, the page of the browser, the description of a file and the measures of the trainer say them in words, and refuse weights whose terms cannot be told", [] {
            const std::string limits = "not for commercial use; what is made of them is shared under the same licence";
            const TempFile limited{"limited.safetensors"};
            writeWeights(limited.path(), {{"licence", "CC BY-NC-SA 4.0"}, {"licence_limits", "non-commercial, share-alike"}, {"licence_from", "Test loops v1.2"}, {"licence_read", "2026-12-25"}});
            const TempFile untold{"untold.safetensors"};
            writeWeights(untold.path(), {{"licence_limits", "non-commercial"}});

            Options options;
            options.source = SourceKind::Simulated;
            options.geometry = {64, 64};
            options.frames = 4;
            options.model = ModelKind::Learned;
            options.weights = limited.path();
            options.backend = BackendKind::Reference;
            const auto summaryOf = [&](const Options& asked) -> Result<std::string> {
                auto run = prepareRun(asked, nullptr);
                if (!run) {
                    return std::unexpected(run.error());
                }
                Assertions::require(drive(**run, asked.frames).has_value(), "the run must be driven");
                return summary(**run, asked);
            };
            const auto said = summaryOf(options);
            Assertions::require(said.has_value(), "the run must be summed up: {}", said ? "" : said.error().message);
            Assertions::assertTrue(said->contains("licence     CC BY-NC-SA 4.0, as the weights file states it, from Test loops v1.2, read on 2026-12-25\n") && said->contains("limits      " + limits + "\n"),
                                   "the summary of a run says the licence and its limits");
            const auto workbench = Workbench::create(options);
            Assertions::assertTrue(workbench.has_value() && (*workbench)->learnedLabel().ends_with("; licence CC BY-NC-SA 4.0, limits: " + limits), "so does the page, where the model is chosen");
            const auto described = weightsReport(limited.path());
            Assertions::assertTrue(described.has_value() && described->contains("limits      " + limits + "\n"), "and the description of the file");

            const auto measures = [&](const std::filesystem::path& file) {
                std::ostringstream out;
                const auto done = sayTerms({file, std::filesystem::path{WORLDBOLT_MODELS_DIR} / "patch-predictor-v6.safetensors"}, out);
                return std::pair{done, out.str()};
            };
            const auto [done, table] = measures(limited.path());
            Assertions::assertTrue(done.has_value() && table.contains(std::format("terms       {}: CC BY-NC-SA 4.0: {}\n", limited.path().filename().string(), limits)) &&
                                       table.contains("terms       not stated by 1 of the 2 weights files\n"),
                                   "and the measures of several files, for each");

            // Limits nobody can attach to a licence stop the command, and do not pass in silence.
            options.weights = untold.path();
            Assertions::assertTrue(!summaryOf(options).has_value() && !Workbench::create(options).has_value() && !measures(untold.path()).first.has_value(), "terms that cannot be told are refused");
            const auto why = weightsReport(untold.path());
            Assertions::assertTrue(why.has_value() && why->contains("no licence that sets them"), "and the description of the file says why");
        })
        .Execute();
}};

} // namespace
