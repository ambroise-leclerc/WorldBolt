// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: scenarios for worldbolt.app.armdevices, on a folder that is laid out as the one of the system. Nothing that is
//       really plugged in is looked at.

import std;
import speclab;
import worldbolt.core;
import worldbolt.app.armdevices;

#include "../TempFile.hpp"

namespace {

using namespace worldbolt::app;
using speclab::core::Assertions;
using worldbolt::test::TempFile;
namespace fs = std::filesystem;

const speclab::Register listsWhatIsPluggedIn{"The arms and cameras that are plugged in are listed by their names, without opening any", "app", [] {
    return speclab::Test("APP-ARM-008")
        .Then("the serial ports on USB bear the name of their device, a camera is listed once, a name is printable words, and nothing is listed where there is nothing to read", [] {
            const TempFile system{"sys"};
            const auto says = [&](const fs::path& file, std::string_view words) {
                fs::create_directories((system.path() / file).parent_path());
                std::ofstream{system.path() / file} << words << '\n';
            };
            const auto joined = [&](const std::string& kind, const std::string& name, const fs::path& device) {
                fs::create_directories(system.path() / device);
                fs::create_directories(system.path() / "class" / kind / name);
                fs::create_symlink(system.path() / device, system.path() / "class" / kind / name / "device");
            };
            says("devices/usb5/5-1/product", "An arm|=\x1b[2J");
            joined("tty", "ttyACM0", "devices/usb5/5-1/5-1:1.0");
            says("devices/usb5/5-2/product", "A converter");
            joined("tty", "ttyUSB3", "devices/usb5/5-2/5-2:1.0/ttyUSB3");
            joined("tty", "ttyS0", "devices/pnp0/00:00");
            for (const auto& [name, index] : {std::pair{"video0", "0"}, std::pair{"video1", "1"}}) {
                says(fs::path{"class/video4linux"} / name / "name", "A camera");
                says(fs::path{"class/video4linux"} / name / "index", index);
            }
            const PluggedDevices plugged = pluggedDevices(system.path());
            Assertions::require(plugged.arms.size() == 2 && plugged.arms[0] == PluggedDevice{"/dev/ttyACM0", "An arm   [2J"} && plugged.arms[1] == PluggedDevice{"/dev/ttyUSB3", "A converter"}, "two ports, by the names of their devices");
            Assertions::require(plugged.cameras.size() == 1 && plugged.cameras[0] == PluggedDevice{"/dev/video0", "A camera"}, "one camera, and not its second device");
            Assertions::assertTrue(pluggedDevices(system.path() / "none") == PluggedDevices{}, "nothing is listed of another system");
        })
        .Then("what was used last is shown first, by its name when its place changed; the only one when none was; and what is kept is read again", [] {
            const PluggedDevice arm{"/dev/ttyACM0", "An arm"};
            const PluggedDevice moved{"/dev/ttyACM1", "An arm"};
            const PluggedDevice other{"/dev/ttyUSB0", "A converter"};
            Assertions::assertTrue(firstOf({other, arm}, arm) == arm && firstOf({other, moved}, arm) == moved && firstOf({other}, {}) == other, "the last one, the same one elsewhere, the only one");
            Assertions::assertTrue(firstOf({other, arm}, {}) == PluggedDevice{} && firstOf({arm, moved}, {"/dev/ttyACM2", "An arm"}) == PluggedDevice{} && firstOf({}, arm) == PluggedDevice{} && firstOf({other}, arm) == PluggedDevice{}, "none among several, and no other in place of one that is not there");
            const auto again = choiceOf(lineOf({.arm = arm, .camera = {}, .side = "20.5"}));
            Assertions::require(again && again->arm == arm && again->camera == PluggedDevice{} && again->side == "20.5", "it is read as it was kept");
            Assertions::assertTrue(!choiceOf("") && !choiceOf("a|b|c") && choiceOf("a|b|c|d|4")->side.empty(), "another line gives nothing, and a side that is not one is typed again");
            Assertions::assertTrue(cardSideOf("20") == 20.0 && !cardSideOf("20 mm") && !cardSideOf("nan") && !cardSideOf("4.9") && !cardSideOf(""), "a side is a number from 5 to 200");
        })
        .Execute();
}};

} // namespace
