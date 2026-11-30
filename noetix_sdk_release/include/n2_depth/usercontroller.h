#pragma once

#include "realsense_depth.h"

#include <cstdint>

namespace n2_depth
{

  inline constexpr auto status_timeout = std::chrono::milliseconds(200);
#ifdef N2_HIM_X86
  using HimPositions = std::array<double, joint_count>;
#endif

  // Both SDKs use left arm, left leg, right arm, right leg and xyzw quaternions.
  struct RobotSample
  {
    Clock::time_point time;
    Observation observation{};
    std::array<double, 2> axes{};
    std::array<int, 14> buttons{};
    bool connected = true;
    std::array<bool, joint_count> disconnected_encoders{};
#ifdef N2_HIM_X86
    HimPositions measured_positions{};
#endif
  };

  struct JointTarget
  {
    double pos = 0, kp = 0, kd = 0.1;
  };
  using JointTargets = std::array<JointTarget, joint_count>;

  enum class InputBlock : std::uint8_t
  {
    none,
    robot_status,
    imu_invalid,
    tilt,
    joint_position,
    encoder_disconnected,
    fall_latched
  };

  class UserController
  {
  public:
    UserController(PolicyRunner& runner, RealSenseDepth* camera) : runner_(runner), camera_(camera) {}

    const JointTargets* process(const RobotSample& sample, Clock::time_point now);
    InputBlock inputBlock() const
    {
      return input_block_;
    }

  private:
    enum class WorkMode
    {
      DEFAULT,
      LIE,
      STAND,
      USERWALK
    };

    void setMode(WorkMode mode, const Joints& positions, Clock::time_point now,
                 PolicyKind policy = PolicyKind::depth);
    void updateRemoteMode(const std::array<bool, 14>& pressed, const Joints& positions,
                          Clock::time_point now);
    void handleDefaultMode();
    void handleStandMode(Clock::time_point now);
    void setPoseTarget(std::size_t joint, double position);
#ifdef N2_HIM_X86
    void handleHimPoseMode(const HimPositions& start, const HimPositions& target);
#else
    void handlePoseMode(const Joints& target, Clock::time_point now);
#endif
    void handleWalkMode(Observation& observation, const std::array<double, 2>& axes, Clock::time_point now);
    void updateWalkTargets(Observation& observation, const DepthImage* depth);

    PolicyRunner& runner_;
    RealSenseDepth* camera_;
    JointTargets commands_{};
    std::array<bool, 14> buttons_{};
    WorkMode mode_ = WorkMode::DEFAULT;
    InputBlock input_block_ = InputBlock::none;
#ifdef N2_HIM_X86
    bool start_control_ = false;
    bool stand_button_consumed_ = false;
    double pose_progress_ = 0;
#else
    bool fall_latched_ = false;
    Clock::time_point mode_start_{};
    Joints start_positions_{};
#endif
    Joints walk_target_{};
    Joints walk_kp_{}, walk_kd_{};
    int policy_tick_ = 0;
  };

} // namespace n2_depth
