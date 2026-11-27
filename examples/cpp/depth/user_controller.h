#pragma once

#include "realsense_depth.h"

#include <functional>

#include "lowcontroller.h"

namespace n2_depth {

class UserController {
public:
    UserController(noetix::LowController& sdk, PolicyRunner& runner, RealSenseDepth* camera);
    ~UserController();

    void process();

private:
    enum class Mode { fallback, lie, stand, walk };
    struct Status {
        Clock::time_point time;
        noetix::RobotHardwareStatus robot;
    };

    void set_mode(Mode mode, const Joints& positions, Clock::time_point now,
                  PolicyKind policy = PolicyKind::depth);
    void disable();
    void send_pose(Clock::time_point now);
    void send_walk(Observation& observation, const noetix::RobotHardwareStatus& robot,
                   const DepthImage* depth, Clock::time_point now);

    noetix::LowController& sdk_;
    PolicyRunner& runner_;
    RealSenseDepth* camera_;
    std::shared_ptr<noetix::DataBuffer<Status>> status_;
    std::array<noetix::MotorCmd, joint_count> commands_{};
    std::array<bool, 14> buttons_{};
    Mode mode_ = Mode::fallback;
    bool fall_latched_ = false;
    Clock::time_point mode_start_{};
    Joints start_positions_{}, walk_target_{};
    Joints walk_kp_{}, walk_kd_{};
    int policy_tick_ = 0;
};

}  // namespace n2_depth
