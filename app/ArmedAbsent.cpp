// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.app.armed
// Role: where no program that moves an arm can be started.

module worldbolt.app.armed;

import std;
import worldbolt.core;

namespace worldbolt::app {

Result<std::unique_ptr<ArmProgram>> startArmProgram(const std::filesystem::path&, const std::filesystem::path&) {
    return fail(ErrorCode::Unsupported, "this build cannot start the program that moves an arm: it exists for Linux only");
}

} // namespace worldbolt::app
