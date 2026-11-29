#pragma once

#include "user_controller.h"

#include <algorithm>
#include <csignal>

namespace n2_depth {

template<typename Motors, typename Imu, typename Remote>
RobotSample make_sample(const Motors& motors, const Imu& imu, const Remote& remote) {
    RobotSample sample{Clock::now()};
    for (std::size_t i = 0; i < joint_count; ++i) {
        sample.observation.positions[i] = motors[i].pos;
        sample.observation.velocities[i] = motors[i].vel;
    }
    std::copy_n(imu.ori, 4, sample.observation.orientation.begin());
    std::copy_n(imu.angular_vel, 3, sample.observation.angular_velocity.begin());
    std::copy_n(remote.axes, 2, sample.axes.begin());
    std::copy_n(remote.button, 14, sample.buttons.begin());
    return sample;
}

template<typename MotorCmd>
MotorCmd make_command(std::size_t id, const JointTarget& target) {
    MotorCmd cmd{};
    cmd.motor_id = id;
    cmd.pos = target.pos;
    cmd.kp = target.kp;
    cmd.kd = target.kd;
    return cmd;
}

void run_robot(UserController& controller, const volatile std::sig_atomic_t& interrupted);
void check_backend();
#ifdef N2_HIM_X86
void check_him_replay(PolicyRunner& runner, RealSenseDepth& camera);
#endif

}  // namespace n2_depth
