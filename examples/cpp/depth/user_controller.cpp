#include "user_controller.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace n2_depth {
namespace {

constexpr auto status_timeout = std::chrono::milliseconds(200);
constexpr auto pose_duration = std::chrono::seconds(2);
constexpr float fall_gravity_limit = -0.70710678f;

}  // namespace

UserController::UserController(noetix::LowController& sdk, PolicyRunner& runner, RealSenseDepth& camera)
    : sdk_(sdk), runner_(runner), camera_(camera),
      status_(std::make_shared<noetix::DataBuffer<Status>>()) {
    for (std::size_t i = 0; i < commands_.size(); ++i) {
        commands_[i].motor_id = i;
    }
    sdk_.subscribe_robot_hardware_status([status = status_](const noetix::RobotHardwareStatus& robot) {
        status->SetData({Clock::now(), robot});
    });
}

UserController::~UserController() {
    if (status_->GetData()) {
        try {
            disable();
        } catch (const std::exception& error) {
            std::cerr << "Failed to send default damping on exit: " << error.what() << '\n';
        }
    }
}

void UserController::set_mode(Mode mode, const Joints& positions, Clock::time_point now) {
    mode_ = mode;
    mode_start_ = now;
    start_positions_ = positions;
    if (mode == Mode::walk) {
        runner_.reset();
        policy_tick_ = 0;
        walk_target_ = runner_.policy().stand_positions();
    }
    constexpr std::array<const char*, 4> names = {"DEFAULT", "LIE", "STAND", "USERWALK"};
    std::cout << names[static_cast<std::size_t>(mode)] << std::endl;
}

void UserController::disable() {
    for (auto& command : commands_) {
        command.pos = command.kp = 0;
        command.kd = 0.1;
    }
    sdk_.set_joint(commands_);
}

void UserController::send_pose(Clock::time_point now) {
    const float progress = std::min(std::chrono::duration<float>(now - mode_start_).count() /
                                    pose_duration.count(), 1.0f);
    const auto& stand = runner_.policy().stand_positions();
    for (std::size_t i = 0; i < commands_.size(); ++i) {
        const bool arm = i % 9 < 4;
        const float target = mode_ == Mode::stand ? stand[i] : 0;
        commands_[i].pos = start_positions_[i] + progress * (target - start_positions_[i]);
        commands_[i].kp = arm ? 20.0 : 50.0;
        commands_[i].kd = arm ? 0.1 : 1.0;
    }
    sdk_.set_joint(commands_);
}

void UserController::send_walk(Observation& observation, const noetix::RobotHardwareStatus& robot,
                               const DepthImage& depth) {
    const int frames = runner_.inference_frames();
    if (frames > 1 && (policy_tick_ == 0 || policy_tick_ >= frames)) {
        if (const auto target = runner_.poll()) {
            walk_target_ = *target;
        }
    }
    if (policy_tick_ == 0) {
        for (std::size_t i = 0; i < joint_count; ++i) {
            observation.velocities[i] = robot.motor_data[i].vel;
        }
        std::copy_n(robot.imu_data.angular_vel, 3, observation.angular_velocity.begin());
        observation.command = runner_.policy().command(robot.remote_data.axes[1], robot.remote_data.axes[0]);
        observation.depth = depth;
        if (frames == 1) {
            walk_target_ = runner_.run(observation);
        } else {
            runner_.submit(observation);
        }
    }
    const auto& kp = runner_.policy().stiffness();
    const auto& kd = runner_.policy().damping();
    for (std::size_t i = 0; i < commands_.size(); ++i) {
        commands_[i].pos = walk_target_[i];
        commands_[i].kp = kp[i];
        commands_[i].kd = kd[i];
    }
    sdk_.set_joint(commands_);
    policy_tick_ = (policy_tick_ + 1) % runner_.policy().decimation();
}

void UserController::process() {
    const auto snapshot = status_->GetData();
    if (!snapshot) {
        return;
    }
    const auto now = Clock::now();
    if (now - snapshot->time > status_timeout) {
        if (mode_ != Mode::fallback) {
            std::cerr << "Robot status timed out\n";
            set_mode(Mode::fallback, {}, now);
        }
        disable();
        return;
    }

    const auto& robot = snapshot->robot;
    std::array<bool, 14> pressed{};
    for (std::size_t i = 0; i < buttons_.size(); ++i) {
        const bool current = robot.remote_data.button[i] == 1;
        pressed[i] = current && !buttons_[i];
        buttons_[i] = current;
    }
    Observation observation{};
    std::copy_n(robot.imu_data.ori, 4, observation.orientation.begin());
    try {
        if (projected_gravity(observation.orientation)[2] > fall_gravity_limit) {
            throw std::runtime_error("Fall protection: tilt exceeds 45 degrees");
        }
        for (std::size_t i = 0; i < joint_count; ++i) {
            observation.positions[i] = robot.motor_data[i].pos;
            if (!std::isfinite(observation.positions[i])) {
                throw std::runtime_error("Invalid joint position");
            }
        }
    } catch (const std::exception& error) {
        if (mode_ != Mode::fallback) {
            std::cerr << error.what() << '\n';
            set_mode(Mode::fallback, {}, now);
        }
        disable();
        return;
    }

    const bool stand = buttons_[2] && buttons_[10] && (pressed[2] || pressed[10]);
    const bool walk = buttons_[2] && buttons_[5] && (pressed[2] || pressed[5]);
    if (pressed[9]) {
        set_mode(mode_ == Mode::fallback ? Mode::lie : Mode::fallback, observation.positions, now);
    } else if (pressed[11] && mode_ == Mode::fallback) {
        set_mode(Mode::lie, observation.positions, now);
    } else if ((stand && (mode_ == Mode::lie || mode_ == Mode::walk)) ||
               (pressed[11] && mode_ == Mode::walk)) {
        set_mode(Mode::stand, observation.positions, now);
    } else if (mode_ == Mode::stand && walk) {
        if (now - mode_start_ < pose_duration) {
            std::cout << "Wait for the standing transition to finish\n";
        } else if (!camera_.latest_frame()) {
            std::cout << "Waiting for RealSense depth\n";
        } else {
            set_mode(Mode::walk, observation.positions, now);
        }
    }

    if (mode_ == Mode::walk) {
        try {
            const auto depth = camera_.latest_frame();
            if (!depth) {
                throw std::runtime_error("RealSense depth timed out");
            }
            send_walk(observation, robot, *depth);
            return;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            set_mode(Mode::stand, observation.positions, now);
        }
    }

    if (mode_ == Mode::fallback) {
        disable();
    } else {
        send_pose(now);
    }
}

}  // namespace n2_depth
