// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.robot
// Role: the arm of a build made without MuJoCo: it cannot be created, and says why.

module worldbolt.robot;

import std;
import worldbolt.core;

namespace worldbolt {

class ProbeHolder::Simulation {};

Result<std::shared_ptr<ProbeHolder>> ProbeHolder::create() { return fail(ErrorCode::Unsupported, WORLDBOLT_MUJOCO_ABSENT); }

ProbeHolder::ProbeHolder(std::unique_ptr<Simulation> simulation) : simulation_{std::move(simulation)} {}
ProbeHolder::~ProbeHolder() = default;

std::string ProbeHolder::description() const { return {}; }
Result<void> ProbeHolder::command(double) { return fail(ErrorCode::Unsupported, WORLDBOLT_MUJOCO_ABSENT); }
double ProbeHolder::commandedMetres() const noexcept { return 0.0; }
Result<void> ProbeHolder::advanceTo(double) { return fail(ErrorCode::Unsupported, WORLDBOLT_MUJOCO_ABSENT); }
double ProbeHolder::seconds() const noexcept { return 0.0; }
double ProbeHolder::lateralMetres() const noexcept { return 0.0; }
double ProbeHolder::outOfPlaneMetres() const noexcept { return 0.0; }
double ProbeHolder::yawRadians() const noexcept { return 0.0; }
ArmJoints ProbeHolder::joints() const noexcept { return {}; }

} // namespace worldbolt
