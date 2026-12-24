// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for the places of the panels of a window, kept from one run to the next.

import std;
import speclab;
import worldbolt.core;
import worldbolt.app.places;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt;
using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;

const speclab::Register keepsPlaces{"The places of the panels of a window are kept from one run to the next", "app,unit", [] {
    return speclab::Test("APP-PLACES-001")
        .Then("what a window keeps is given back as it was, to it and after the program was started again, and each window has its own", [] {
            const TempFile file{"window-places"};
            {
                Places places{file.path()};
                Assertions::assertTrue(places.of("main").empty(), "nothing was kept yet");
                Assertions::require(places.keep("main", R"({"session":{"left":16,"top":16}})").has_value(), "a line must be kept");
                Assertions::require(places.keep("source", "{}").has_value(), "another window keeps its own");
                Assertions::require(places.keep("main", R"({"session":{"left":40,"top":8,"folded":true}})").has_value(), "a window keeps again");
                Assertions::assertTrue(places.of("main") == R"({"session":{"left":40,"top":8,"folded":true}})", "the last line kept is the one given back");
                Assertions::assertTrue(places.of("source") == "{}" && places.of("other").empty(), "each window has its own");
            }
            const Places again{file.path()};
            Assertions::assertTrue(again.of("main") == R"({"session":{"left":40,"top":8,"folded":true}})" && again.of("source") == "{}",
                                   "what was kept is there when the program starts again");
        })
        .Then("what is not one printable line is refused and changes nothing, and a file that is not the workshop's is as if nothing had been kept", [] {
            const TempFile file{"window-places-refused"};
            Places places{file.path()};
            Assertions::require(places.keep("main", "kept").has_value(), "a line must be kept");
            const auto refused = [&](std::string_view window, std::string_view text) {
                const auto result = places.keep(window, text);
                return !result.has_value() && result.error().code == ErrorCode::InvalidArgument;
            };
            Assertions::assertTrue(refused("main", "two\nlines"), "a line that holds another");
            Assertions::assertTrue(refused("main", std::string(Places::longestLine + 1, 'x')), "a line that is too long");
            Assertions::assertTrue(refused("main", "") && refused("", "text") && refused("two words", "text") && refused("tab\there", "text"),
                                   "an empty line, and a name that is not one word");
            Assertions::assertTrue(places.of("main") == "kept", "a refusal changes nothing");
            for (std::size_t i = 1; i < Places::mostWindows; ++i) {
                Assertions::require(places.keep(std::format("window{}", i), "x").has_value(), "window {} must be kept", i);
            }
            Assertions::assertTrue(refused("onemore", "x"), "one window more than is kept");

            const TempFile foreign{"window-places-foreign"};
            {
                std::ofstream output{foreign.path(), std::ios::binary};
                output << "notaline\n" << "main \n" << " leading\n" << "ok fine\n" << std::string(40, 'w') << " long name\n" << "bad \x01 control\n";
            }
            const Places read{foreign.path()};
            Assertions::assertTrue(read.of("ok") == "fine", "a line the workshop could have written is read");
            Assertions::assertTrue(read.of("notaline").empty() && read.of("main").empty() && read.of("bad").empty(), "the others are passed over");
            const Places nowhere{std::filesystem::path{}};
            Assertions::assertTrue(nowhere.of("main").empty(), "without a file nothing is kept");
            const Places missing{foreign.path().string() + ".absent"};
            Assertions::assertTrue(missing.of("main").empty(), "a file that is not there is as if nothing had been kept");
        })
        .Then("the file is in the configuration of the user", [] {
            Assertions::assertTrue(Places::defaultFile("/cfg", "/home/u") == std::filesystem::path{"/cfg/worldbolt/window-places"}, "under XDG_CONFIG_HOME");
            Assertions::assertTrue(Places::defaultFile("", "/home/u") == std::filesystem::path{"/home/u/.config/worldbolt/window-places"},
                                   "or under .config of the home directory");
            Assertions::assertTrue(Places::defaultFile("", "").empty(), "or nowhere");
        })
        .Execute();
}};

} // namespace
