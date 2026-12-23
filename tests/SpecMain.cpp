// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - tests
// Role: entry point shared by every spec executable. The scenarios are the speclab::Register
//       objects of the other files of the executable.

import std;
import speclab;

int main(int argc, char** argv) {
    return speclab::runMain(argc, argv, WORLDBOLT_SPEC_NAME);
}
