#pragma once

#include "realsense_depth.h"

#include <cstdint>

namespace n2_depth {

inline constexpr auto status_timeout = std::chrono::milliseconds(200);

// Both SDKs use left arm, left leg, right arm, right leg and xyzw quaternions.
struct RobotSample {
    Clock::time_point time;
    Observation observation{};
    std::array<double, 2> axes{};
    std::array<int, 14> buttons{};
    bool connected = true;
};

struct JointTarget {
    double pos = 0, kp = 0, kd = 0.1;
};
using JointTargets = std::array<JointTarget, joint_count>;

enum class InputBlock : std::uint8_t { none, robot_status, imu_invalid, tilt, joint_position, fall_latched };

class UserController {
public:
    UserController(PolicyRunner& runner, RealSenseDepth* camera)
        : runner_(runner), camera_(camera) {}

    const JointTargets& process(const RobotSample& sample, Clock::time_point now);
    InputBlock input_block() const { return input_block_; }

private:
    enum class Mode { fallback, lie, stand, walk };
    void set_mode(Mode mode, const Joints& positions, Clock::time_point now,
                  PolicyKind policy = PolicyKind::depth);
    void send_pose(Clock::time_point now);
    void send_walk(Observation& observation, const DepthImage* depth);

    PolicyRunner& runner_;
    RealSenseDepth* camera_;
    JointTargets commands_{};
    std::array<bool, 14> buttons_{};
    Mode mode_ = Mode::fallback;
    InputBlock input_block_ = InputBlock::none;
    bool fall_latched_ = false;
    Clock::time_point mode_start_{};
    Joints start_positions_{}, walk_target_{};
    Joints walk_kp_{}, walk_kd_{};
    int policy_tick_ = 0;
};

}  // namespace n2_depth
