// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt-train
// Role: the command line of the workshop's trainer (worldbolt.app.train).

import std;
import worldbolt.core;
import worldbolt.app.train;

int main(int argc, char** argv) {
    using namespace worldbolt;
    const std::vector<std::string_view> arguments{argv + 1, argv + argc};
    const auto options = app::parseTrainOptions(arguments);
    if (!options) {
        std::cerr << "worldbolt-train: " << options.error().message << "\n\n" << app::trainUsage;
        return 2;
    }
    if (options->help) {
        std::cout << app::trainUsage;
        return 0;
    }
    if (const auto done = !options->ahead.empty()     ? app::runLookingAhead(*options, std::cout)
                          : options->where            ? app::runPlacing(*options, std::cout)
                          : !options->score.empty()   ? app::runScoring(*options, std::cout)
                          : !options->latents.empty() ? app::runAskingLatents(*options, std::cout)
                          : !options->judge.empty() ? app::runJudging(*options, std::cout)
                                                    : app::runTraining(*options, std::cout);
        !done) {
        std::cerr << "worldbolt-train: " << toString(done.error().code) << ": " << done.error().message << '\n';
        return 1;
    }
    return 0;
}
