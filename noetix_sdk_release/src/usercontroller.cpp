#include "usercontroller.h"

#ifdef N2_HIM_X86
#include <Eigen/Geometry>
#endif

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace n2_depth
{
  namespace
  {

    constexpr auto pose_duration = std::chrono::seconds(2);
#ifdef N2_HIM_X86
    constexpr HimPositions him_stand_positions{
        0, 0.2, 0, 0, 0, 0, -0.25, 0.5, -0.25,
        0, -0.2, 0, 0, 0, 0, -0.25, 0.5, -0.25};
#endif

    InputBlock orientationBlock(const std::array<double, 4>& orientation)
    {
#ifdef N2_HIM_X86
      const Eigen::Quaterniond rotation(orientation[3], orientation[0], orientation[1], orientation[2]);
      return rotation.normalized().toRotationMatrix()(2, 2) < std::cos(std::acos(-1.0) / 4)
          ? InputBlock::tilt : InputBlock::none;
#else
      constexpr float fall_gravity_limit = -0.70710678f;
      try
      {
        return projectedGravity(orientation)[2] > fall_gravity_limit ? InputBlock::tilt : InputBlock::none;
      }
      catch (const std::exception&)
      {
        return InputBlock::imu_invalid;
      }
#endif
    }

  } // namespace

  void UserController::setMode(WorkMode mode, [[maybe_unused]] const Joints& positions,
                               [[maybe_unused]] Clock::time_point now,
                               PolicyKind policy)
  {
    const bool was_walking = mode_ == WorkMode::USERWALK;
    if (was_walking && mode != WorkMode::USERWALK)
    {
      runner_.reset();
    }
    mode_ = mode;
#ifdef N2_HIM_X86
    pose_progress_ = 0;
#else
    mode_start_ = now;
    start_positions_ = positions;
#endif
    if (mode == WorkMode::USERWALK)
    {
      runner_.select(policy);
      policy_tick_ = 0;
      if (!was_walking)
      {
        for (std::size_t i = 0; i < joint_count; ++i)
        {
          walk_target_[i] = static_cast<float>(commands_[i].pos);
          walk_kp_[i] = static_cast<float>(commands_[i].kp);
          walk_kd_[i] = static_cast<float>(commands_[i].kd);
        }
      }
      std::cout << "Policy: " << (policy == PolicyKind::depth ? "depth" : "legs") << '\n';
    }
    constexpr std::array<const char*, 4> names = {"DEFAULT", "LIE", "STAND", "USERWALK"};
    std::cout << names[static_cast<std::size_t>(mode)] << std::endl;
  }

  void UserController::handleDefaultMode()
  {
    commands_ = {};
  }

  void UserController::setPoseTarget(std::size_t joint, double position)
  {
    const bool arm = joint % 9 < 4;
    commands_[joint] = {position, arm ? 20.0 : 50.0, arm ? 0.1 : 1.0};
  }

#ifdef N2_HIM_X86
  void UserController::handleHimPoseMode(const HimPositions& start, const HimPositions& target)
  {
    for (std::size_t i = 0; i < commands_.size(); ++i)
    {
      setPoseTarget(i, start[i] * (1 - pose_progress_) + target[i] * pose_progress_);
    }
    pose_progress_ = std::min(pose_progress_ + 1.0 / (pose_duration / motor_period), 1.0);
  }
#else
  void UserController::handlePoseMode(const Joints& target, Clock::time_point now)
  {
    const float progress =
        std::min(std::chrono::duration<float>(now - mode_start_).count() / pose_duration.count(), 1.0f);
    for (std::size_t i = 0; i < commands_.size(); ++i)
    {
      setPoseTarget(i, start_positions_[i] + progress * (target[i] - start_positions_[i]));
    }
  }
#endif

  void UserController::handleStandMode([[maybe_unused]] Clock::time_point now)
  {
#ifdef N2_HIM_X86
    handleHimPoseMode({}, him_stand_positions);
#else
    handlePoseMode(runner_.policy().standPositions(), now);
#endif
  }

  void UserController::updateWalkTargets(Observation& observation, const DepthImage* depth)
  {
    const int frames = runner_.inferenceFrames();
    if (frames > 1 && (policy_tick_ == 0 || policy_tick_ >= frames))
    {
      if (const auto target = runner_.poll())
      {
        walk_target_ = *target;
        walk_kp_ = runner_.stiffness();
        walk_kd_ = runner_.damping();
      }
    }
    if (policy_tick_ == 0)
    {
      if (depth)
      {
        observation.depth = *depth;
      }
      if (frames == 1)
      {
        walk_target_ = runner_.run(observation);
        walk_kp_ = runner_.stiffness();
        walk_kd_ = runner_.damping();
      }
      else
      {
        runner_.submit(observation);
      }
    }
    for (std::size_t i = 0; i < commands_.size(); ++i)
    {
      commands_[i].pos = walk_target_[i];
      commands_[i].kp = walk_kp_[i];
      commands_[i].kd = walk_kd_[i];
    }
    policy_tick_ = (policy_tick_ + 1) % runner_.decimation();
  }

  void UserController::handleWalkMode(Observation& observation, const std::array<double, 2>& axes,
                                      Clock::time_point now)
  {
    try
    {
      const bool needs_depth = runner_.active() == PolicyKind::depth;
      const auto depth = needs_depth && camera_ ? camera_->latestFrame() : std::nullopt;
      if (needs_depth && !depth)
      {
        throw std::runtime_error("RealSense depth timed out");
      }
      observation.command = runner_.command(axes[1], axes[0]);
      updateWalkTargets(observation, depth ? &*depth : nullptr);
    }
    catch (const std::exception& error)
    {
      std::cerr << error.what() << '\n';
      setMode(WorkMode::STAND, observation.positions, now);
      handleStandMode(now);
    }
  }

  void UserController::updateRemoteMode(const std::array<bool, 14>& pressed, const Joints& positions,
                                        Clock::time_point now)
  {
    const bool depth_pressed = buttons_[2] && buttons_[5] && (pressed[2] || pressed[5]);
    const bool legs_pressed = buttons_[2] && buttons_[6] && (pressed[2] || pressed[6]);
    const auto requested = legs_pressed ? PolicyKind::legs : PolicyKind::depth;
#ifdef N2_HIM_X86
    if (pressed[9])
    {
      start_control_ = !start_control_;
      setMode(start_control_ ? WorkMode::LIE : WorkMode::DEFAULT, positions, now);
    }
    if (!buttons_[10])
    {
      stand_button_consumed_ = false;
    }
    else if (buttons_[2] && !stand_button_consumed_)
    {
      stand_button_consumed_ = true;
      if (start_control_ && (mode_ == WorkMode::LIE || mode_ == WorkMode::STAND))
      {
        setMode(mode_ == WorkMode::LIE ? WorkMode::STAND : WorkMode::LIE, positions, now);
      }
    }
    const bool standing_transition = pose_progress_ < 1.0;
#else
    const bool stand = buttons_[2] && buttons_[10] && (pressed[2] || pressed[10]);
    if (pressed[9])
    {
      fall_latched_ = false;
      setMode(mode_ == WorkMode::DEFAULT ? WorkMode::LIE : WorkMode::DEFAULT, positions, now);
      return;
    }
    else if (pressed[11] && mode_ == WorkMode::DEFAULT && !fall_latched_)
    {
      setMode(WorkMode::LIE, positions, now);
      return;
    }
    else if ((stand && (mode_ == WorkMode::LIE || mode_ == WorkMode::USERWALK)) ||
             (pressed[11] && mode_ == WorkMode::USERWALK))
    {
      setMode(WorkMode::STAND, positions, now);
      return;
    }
    const bool standing_transition = now - mode_start_ < pose_duration;
#endif
    if ((depth_pressed || legs_pressed) &&
        (mode_ == WorkMode::STAND || (mode_ == WorkMode::USERWALK && requested != runner_.active())))
    {
      if (mode_ == WorkMode::STAND && standing_transition)
      {
        std::cout << "Wait for the standing transition to finish\n";
      }
      else if (requested == PolicyKind::depth && (!camera_ || !camera_->latestFrame()))
      {
        std::cout << "Waiting for RealSense depth\n";
      }
      else
      {
        setMode(WorkMode::USERWALK, positions, now, requested);
      }
    }
#ifdef N2_HIM_X86
    if (pressed[11] && mode_ == WorkMode::USERWALK)
    {
      setMode(WorkMode::STAND, positions, now);
    }
    else if (pressed[11] && mode_ == WorkMode::DEFAULT)
    {
      setMode(WorkMode::LIE, positions, now);
    }
#endif
  }

  const JointTargets* UserController::process(const RobotSample& sample, Clock::time_point now)
  {
#ifdef N2_DEPTH_CAPTURE_SERVER
    if (camera_ && camera_->capturePending())
    {
      const bool valid = sample.connected && now - sample.time <= status_timeout &&
          std::none_of(sample.disconnected_encoders.begin(), sample.disconnected_encoders.end(),
                       [](bool disconnected) { return disconnected; });
      camera_->recordJoints(sample.observation, sample.time, valid);
    }
#endif
    input_block_ = InputBlock::none;
    if (!sample.connected || now - sample.time > status_timeout)
    {
      input_block_ = InputBlock::robot_status;
      if (mode_ != WorkMode::DEFAULT)
      {
        std::cerr << "Robot status disconnected or timed out\n";
        setMode(WorkMode::DEFAULT, {}, now);
      }
      handleDefaultMode();
      return &commands_;
    }

    std::array<bool, 14> pressed{};
    for (std::size_t i = 0; i < buttons_.size(); ++i)
    {
      const bool current = sample.buttons[i] == 1;
      pressed[i] = current && !buttons_[i];
      buttons_[i] = current;
    }
    Observation observation = sample.observation;
#ifdef N2_HIM_X86
    updateRemoteMode(pressed, observation.positions, now);
#endif
    input_block_ = orientationBlock(observation.orientation);
    if (input_block_ != InputBlock::none)
    {
#ifdef N2_HIM_X86
      start_control_ = false;
#else
      fall_latched_ = true;
#endif
      if (mode_ != WorkMode::DEFAULT)
      {
        std::cerr << (input_block_ == InputBlock::tilt ? "Fall protection: tilt exceeds 45 degrees"
                                                      : "Invalid IMU quaternion") << '\n';
        setMode(WorkMode::DEFAULT, {}, now);
      }
      handleDefaultMode();
      return &commands_;
    }
#ifndef N2_HIM_X86
    for (const auto position : observation.positions)
    {
      if (!std::isfinite(position))
      {
        input_block_ = InputBlock::joint_position;
        if (mode_ != WorkMode::DEFAULT)
        {
          std::cerr << "Invalid joint position\n";
          setMode(WorkMode::DEFAULT, {}, now);
        }
        handleDefaultMode();
        return &commands_;
      }
    }
    updateRemoteMode(pressed, observation.positions, now);
#endif
    const auto& disconnected = sample.disconnected_encoders;
    const bool encoder_disconnected = std::find(disconnected.begin(), disconnected.end(), true) != disconnected.end();
    if (encoder_disconnected && (mode_ == WorkMode::LIE || mode_ == WorkMode::USERWALK))
    {
      input_block_ = InputBlock::encoder_disconnected;
      return nullptr;
    }
    switch (mode_)
    {
    case WorkMode::DEFAULT:
#ifndef N2_HIM_X86
      if (fall_latched_)
      {
        input_block_ = InputBlock::fall_latched;
      }
#endif
      handleDefaultMode();
      break;
    case WorkMode::LIE:
#ifdef N2_HIM_X86
      handleHimPoseMode(sample.measured_positions, {});
#else
      handlePoseMode({}, now);
#endif
      break;
    case WorkMode::STAND:
      handleStandMode(now);
      break;
    case WorkMode::USERWALK:
      handleWalkMode(observation, sample.axes, now);
      break;
    }
    return &commands_;
  }

} // namespace n2_depth
