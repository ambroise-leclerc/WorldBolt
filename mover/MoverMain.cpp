// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt-arm
// Role: the program that moves a real arm (ADR-025, ADR-026), and does nothing else. It is built only with
//       WORLDBOLT_ARM_MOVES. It reads what it is asked from its standard input and says what it does on its output.

#include <cstdio>

import std;
import worldbolt.mover;

int main(int count, char** values) {
    if (count != 2 || std::string_view{values[1]}.starts_with("-")) {
        std::println(stderr, "usage: worldbolt-arm PORT\n\nMOVES A REAL ARM, asked by lines on its input: arm pen, go X Y Z, alive, stop,\n"
                             "and while a camera guides it: held, released, go X Y Z seen T (ADR-028).\n"
                             "Only for the person beside the arm, who sees it and has its power switch in reach (ADR-025).\n"
                             "The switch is the emergency stop. This is a research tool, not a medical device.");
        return 2;
    }
    auto port = worldbolt::mover::openPort(values[1]);
    if (!port) {
        std::println(stderr, "worldbolt-arm: {}", port.error());
        return 1;
    }
    worldbolt::mover::serve(std::move(*port), 0, 1);
    return 0;
}
