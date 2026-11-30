#pragma once

#include "usercontroller.h"

#include <algorithm>
#include <csignal>
#ifdef N2_HIM_X86
#include <functional>
#include <string>
#endif

namespace n2_depth
{

  template <typename Motors, typename Imu, typename Remote>
  RobotSample makeSample(const Motors& motors, const Imu& imu, const Remote& remote)
  {
    RobotSample sample{Clock::now()};
    for (std::size_t i = 0; i < joint_count; ++i)
    {
      sample.observation.positions[i] = motors[i].pos;
      sample.observation.velocities[i] = motors[i].vel;
    }
    std::copy_n(imu.ori, 4, sample.observation.orientation.begin());
    std::copy_n(imu.angular_vel, 3, sample.observation.angular_velocity.begin());
    std::copy_n(remote.axes, 2, sample.axes.begin());
    std::copy_n(remote.button, 14, sample.buttons.begin());
    return sample;
  }

  template <typename MotorCmd> MotorCmd makeCommand(std::size_t id, const JointTarget& target)
  {
    MotorCmd cmd{};
    cmd.motor_id = id;
    cmd.pos = target.pos;
    cmd.kp = target.kp;
    cmd.kd = target.kd;
    return cmd;
  }

  void checkBackend();
#ifdef N2_HIM_X86
  struct LiveController
  {
    LiveController(const std::filesystem::path& depth_model, const std::filesystem::path& leg_model,
                   const std::filesystem::path& leg_config, int threads, int inference_frames, int camera_fps);

    PolicyRunner runner;
    std::unique_ptr<RealSenseDepth> camera;
    UserController controller;
  };

  std::string configuredHimInterface();
  void runHimRobot(const std::function<std::unique_ptr<LiveController>()>& load);
  void checkHimReplay(PolicyRunner& runner, RealSenseDepth& camera);
#else
  void runRobot(UserController& controller, const volatile std::sig_atomic_t& interrupted);
#endif

} // namespace n2_depth
