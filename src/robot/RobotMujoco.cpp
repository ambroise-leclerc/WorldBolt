// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - worldbolt.robot
// Role: the arm that holds the probe, simulated by MuJoCo (ADR-007). The model of the arm is the
//       text below; MuJoCo compiles it and advances it in time. MuJoCo's types do not leave this
//       file.

module;

#include <mujoco/mujoco.h>

module worldbolt.robot;

import std;
import worldbolt.core;

namespace worldbolt {

namespace {

constexpr double linkMetres = 0.25;  ///< The length of each of the two links.
constexpr double baseBehind = 0.35;  ///< How far behind the image plane the shoulder is.

/// The arm: a shoulder and an elbow that turn about the vertical, and a wrist that keeps the
/// probe facing the same way. Each joint has a position servo; damping is in the joints. Lengths
/// in metres, masses in kilograms. The tip is the middle of the face of the probe.
constexpr const char* armModel = R"(
<mujoco model="probe holder">
  <option timestep="0.001" integrator="implicitfast"/>
  <worldbody>
    <body name="upper arm" pos="0 -0.35 0.20">
      <joint name="shoulder" type="hinge" axis="0 0 1" damping="12" armature="0.02"/>
      <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" mass="1.5"/>
      <body name="forearm" pos="0.25 0 0">
        <joint name="elbow" type="hinge" axis="0 0 1" damping="4" armature="0.01"/>
        <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.02" mass="1.0"/>
        <body name="probe" pos="0.25 0 0">
          <joint name="wrist" type="hinge" axis="0 0 1" damping="0.7" armature="0.01"/>
          <geom type="box" size="0.03 0.01 0.06" pos="0 0 -0.06" mass="0.3"/>
          <site name="tip" pos="0 0 -0.12"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="shoulder servo" joint="shoulder" kp="400" forcerange="-40 40"/>
    <position name="elbow servo" joint="elbow" kp="200" forcerange="-20 20"/>
    <position name="wrist servo" joint="wrist" kp="20" forcerange="-2 2"/>
  </actuator>
</mujoco>
)";

/// The three joint angles that put the tip at `lateral` along the line, the probe facing as at
/// rest: the two-link solution with the elbow on one side, and a wrist that undoes both turns.
[[nodiscard]] std::array<double, 3> jointsFor(double lateral) noexcept {
    const double px = lateral;
    const double py = baseBehind;
    const double cosElbow = std::clamp((px * px + py * py - 2.0 * linkMetres * linkMetres) / (2.0 * linkMetres * linkMetres), -1.0, 1.0);
    const double elbow = std::acos(cosElbow);
    const double shoulder = std::atan2(py, px) - std::atan2(linkMetres * std::sin(elbow), linkMetres + linkMetres * cosElbow);
    return {shoulder, elbow, -(shoulder + elbow)};
}

} // namespace

class ProbeHolder::Simulation {
public:
    Simulation() = default;
    Simulation(const Simulation&) = delete;
    Simulation& operator=(const Simulation&) = delete;
    ~Simulation() {
        if (data != nullptr) {
            mj_deleteData(data);
        }
        if (model != nullptr) {
            mj_deleteModel(model);
        }
    }

    mjModel* model{nullptr};
    mjData* data{nullptr};
    int tip{-1};
    std::array<int, 3> bodies{-1, -1, -1}; ///< The upper arm, the forearm and the probe: their origins are the shoulder, the elbow and the wrist.
    std::array<int, 3> servos{-1, -1, -1};
    double commanded{0.0};
};

Result<std::shared_ptr<ProbeHolder>> ProbeHolder::create() {
    auto simulation = std::make_unique<Simulation>();
    std::array<char, 1024> problem{};
    mjSpec* description = mj_parseXMLString(armModel, nullptr, problem.data(), static_cast<int>(problem.size()));
    if (description == nullptr) {
        return fail(ErrorCode::Format, std::format("MuJoCo did not read the model of the arm: {}", problem.data()));
    }
    simulation->model = mj_compile(description, nullptr);
    const std::string compileProblem = simulation->model == nullptr ? std::string{mjs_getError(description)} : std::string{};
    mj_deleteSpec(description);
    if (simulation->model == nullptr) {
        return fail(ErrorCode::Format, std::format("MuJoCo did not compile the model of the arm: {}", compileProblem));
    }
    simulation->data = mj_makeData(simulation->model);
    if (simulation->data == nullptr) {
        return fail(ErrorCode::Io, "MuJoCo could not allocate the state of the arm");
    }
    const mjModel* m = simulation->model;
    simulation->tip = mj_name2id(m, mjOBJ_SITE, "tip");
    simulation->bodies = {mj_name2id(m, mjOBJ_BODY, "upper arm"), mj_name2id(m, mjOBJ_BODY, "forearm"), mj_name2id(m, mjOBJ_BODY, "probe")};
    const std::array<const char*, 3> joints{"shoulder", "elbow", "wrist"};
    const std::array<const char*, 3> servos{"shoulder servo", "elbow servo", "wrist servo"};
    const auto angles = jointsFor(0.0);
    for (std::size_t i = 0; i < 3; ++i) {
        const int joint = mj_name2id(m, mjOBJ_JOINT, joints[i]);
        simulation->servos[i] = mj_name2id(m, mjOBJ_ACTUATOR, servos[i]);
        if (joint < 0 || simulation->servos[i] < 0 || simulation->tip < 0) {
            return fail(ErrorCode::Format, "the model of the arm lacks a joint, a servo or its tip");
        }
        // The arm starts at rest where its servos hold it.
        simulation->data->qpos[m->jnt_qposadr[joint]] = angles[i];
        simulation->data->ctrl[simulation->servos[i]] = angles[i];
    }
    mj_forward(m, simulation->data);
    return std::shared_ptr<ProbeHolder>{new ProbeHolder{std::move(simulation)}};
}

ProbeHolder::ProbeHolder(std::unique_ptr<Simulation> simulation) : simulation_{std::move(simulation)} {}
ProbeHolder::~ProbeHolder() = default;

std::string ProbeHolder::description() const {
    return std::format("MuJoCo {}, an arm of two links and a wrist with position servos", mj_versionString());
}

Result<void> ProbeHolder::command(double lateralMetres) {
    if (!std::isfinite(lateralMetres) || std::abs(lateralMetres) > reachMetres) {
        return fail(ErrorCode::InvalidArgument,
                    std::format("the arm is not asked beyond {} mm of its resting place, and {} mm was asked", reachMetres * 1e3,
                                lateralMetres * 1e3));
    }
    const auto angles = jointsFor(lateralMetres);
    for (std::size_t i = 0; i < 3; ++i) {
        simulation_->data->ctrl[simulation_->servos[i]] = angles[i];
    }
    simulation_->commanded = lateralMetres;
    return {};
}

double ProbeHolder::commandedMetres() const noexcept { return simulation_->commanded; }

Result<void> ProbeHolder::advanceTo(double seconds) {
    const mjModel* m = simulation_->model;
    mjData* d = simulation_->data;
    while (d->time + 0.5 * m->opt.timestep < seconds) {
        mj_step(m, d);
    }
    if (d->warning[mjWARN_BADQACC].number > 0 || d->warning[mjWARN_BADQPOS].number > 0 || d->warning[mjWARN_BADQVEL].number > 0) {
        return fail(ErrorCode::Io, "the simulation of the arm became unstable");
    }
    return {};
}

double ProbeHolder::seconds() const noexcept { return simulation_->data->time; }
double ProbeHolder::lateralMetres() const noexcept { return simulation_->data->site_xpos[3 * simulation_->tip]; }
double ProbeHolder::outOfPlaneMetres() const noexcept { return simulation_->data->site_xpos[3 * simulation_->tip + 1]; }
double ProbeHolder::yawRadians() const noexcept {
    const mjtNum* orientation = simulation_->data->site_xmat + 9 * simulation_->tip;
    return std::atan2(orientation[3], orientation[0]);
}
ArmJoints ProbeHolder::joints() const noexcept {
    const auto seenFromAbove = [&](int body) {
        const mjtNum* position = simulation_->data->xpos + 3 * body;
        return std::array<double, 2>{position[0], position[1]};
    };
    const mjtNum* probe = simulation_->model->geom_size + 3 * simulation_->model->body_geomadr[simulation_->bodies[2]];
    return {.shoulder = seenFromAbove(simulation_->bodies[0]),
            .elbow = seenFromAbove(simulation_->bodies[1]),
            .wrist = seenFromAbove(simulation_->bodies[2]),
            .linksAboveTip = simulation_->data->xpos[3 * simulation_->bodies[2] + 2] - simulation_->data->site_xpos[3 * simulation_->tip + 2],
            .probeHalf = {probe[0], probe[1]},
            .yawRadians = yawRadians()};
}

} // namespace worldbolt
