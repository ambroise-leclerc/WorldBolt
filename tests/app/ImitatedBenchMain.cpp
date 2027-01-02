// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests/app
// Role: `worldbolt --view` whose camera is imitated, for looking by hand at the screen of a real arm: the carried card is
//       where the record of the run says that the arm is. It opens no camera, whatever it is given, and is used with
//       `imitated_arm`. Its image is computed: it can be put in a document.

import std;
import worldbolt.core;
import worldbolt.sources.camera;
import worldbolt.card;
import worldbolt.app.options;
import worldbolt.app.armdevices;

#include "../card/PaintedCards.hpp"
#include "../card/WatchedCards.hpp"

namespace worldbolt::app {
int runWindow(const Options& options, const WindowDevices& devices);
} // namespace worldbolt::app

int main(int count, char** values) {
    using namespace worldbolt;
    const std::vector<std::string_view> arguments{values + 1, values + count};
    const auto options = app::parseOptions(arguments);
    if (!options || !options->view) {
        std::println(std::cerr, "imitated_bench: {}", options ? "it is used with --view" : options.error().message);
        return 2;
    }
    const auto stand = std::make_shared<test::CardsStand>();
    // With WORLDBOLT_IMITATED_TARGET the camera is in front of the arm and the still card is a target under the one it carries, as far to
    // +X of the place it is led to as that says, in millimetres (ADR-028). Otherwise away from the base is towards the right of the
    // image, as a camera beside the arm sees it.
    const char* const target = std::getenv("WORLDBOLT_IMITATED_TARGET");
    test::Painting by{.width = 480, .height = 320, .focal = 1200.0, .noise = 2.0};
    if (target != nullptr) {
        by.height = 480;
        by.focal = 1000.0;
        stand->first = 20.0;
        stand->firstRight = 0.0;
        stand->stillUp = -30.0;
        stand->stillRight = -std::atof(target); // from in front, +X is to the left
    }
    const std::jthread follows{[stand, front = target != nullptr, record = options->armRecord](const std::stop_token& stop) {
        std::optional<std::array<double, 3>> first;
        std::streamoff read = 0;
        while (!stop.stop_requested()) {
            std::this_thread::sleep_for(std::chrono::milliseconds{20});
            std::ifstream in{record};
            in.seekg(read);
            for (std::string line; std::getline(in, line) && !in.eof();) {
                read = in.tellg();
                std::array<double, 3> at{};
                if (const auto from = line.find("received X:"); from == std::string::npos || line.contains("E:") || std::sscanf(line.c_str() + from, "received X:%lf Y:%lf Z:%lf", &at[0], &at[1], &at[2]) != 3) {
                    continue;
                }
                if (!first) {
                    first = at;
                }
                stand->right = front ? (*first)[0] - at[0] : at[1] - (*first)[1];
                stand->up = at[2] - (*first)[2];
            }
        }
    }};
    // With --choose-arm, the only arm that is listed is the imitated one, whose place is given apart: what is plugged in is not looked at.
    const char* const imitated = std::getenv("WORLDBOLT_IMITATED_ARM");
    app::PluggedDevices plugged{.arms = {}, .cameras = {{"/dev/imitated-camera", "Imitated camera"}}};
    if (imitated != nullptr) {
        plugged.arms.push_back({imitated, "Imitated arm"});
    }
    return app::runWindow(*options, {.opensCamera = [stand, by](const std::filesystem::path&) -> Result<std::shared_ptr<CameraDevice>> { return std::make_shared<test::LiveCamera>(stand, by); },
                                     .plugged = [plugged] { return plugged; }});
}
