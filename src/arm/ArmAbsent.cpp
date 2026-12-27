// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.arm
// Role: the arm of a build for a system whose serial ports the workshop cannot open: it says so.

module worldbolt.arm;

import std;
import worldbolt.core;

namespace worldbolt {

Result<std::shared_ptr<ArmLink>> openArm(const std::filesystem::path&) {
    return fail(ErrorCode::Unsupported, "an arm is reached on Linux only: this build has no way to open a serial port");
}

} // namespace worldbolt
