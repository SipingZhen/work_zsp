#include "user_controller.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace n2_depth {
namespace {

constexpr auto pose_duration = std::chrono::seconds(2);
constexpr float fall_gravity_limit = -0.70710678f;

}  // namespace

void UserController::set_mode(Mode mode, const Joints& positions, Clock::time_point now, PolicyKind policy) {
    const bool was_walking = mode_ == Mode::walk;
    if (was_walking && mode != Mode::walk) {
        runner_.reset();
    }
    mode_ = mode;
    mode_start_ = now;
    start_positions_ = positions;
    if (mode == Mode::walk) {
        runner_.select(policy);
        policy_tick_ = 0;
        if (!was_walking) {
            for (std::size_t i = 0; i < joint_count; ++i) {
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
}

void UserController::send_walk(Observation& observation, const DepthImage* depth) {
    const int frames = runner_.inference_frames();
    if (frames > 1 && (policy_tick_ == 0 || policy_tick_ >= frames)) {
        if (const auto target = runner_.poll()) {
            walk_target_ = *target;
            walk_kp_ = runner_.stiffness();
            walk_kd_ = runner_.damping();
        }
    }
    if (policy_tick_ == 0) {
        if (depth) {
            observation.depth = *depth;
        }
        if (frames == 1) {
            walk_target_ = runner_.run(observation);
            walk_kp_ = runner_.stiffness();
            walk_kd_ = runner_.damping();
        } else {
            runner_.submit(observation);
        }
    }
    for (std::size_t i = 0; i < commands_.size(); ++i) {
        commands_[i].pos = walk_target_[i];
        commands_[i].kp = walk_kp_[i];
        commands_[i].kd = walk_kd_[i];
    }
    policy_tick_ = (policy_tick_ + 1) % runner_.decimation();
}

const JointTargets& UserController::process(const RobotSample& sample, Clock::time_point now) {
    input_block_ = InputBlock::none;
    if (!sample.connected || now - sample.time > status_timeout) {
        input_block_ = InputBlock::robot_status;
        if (mode_ != Mode::fallback) {
            std::cerr << "Robot status disconnected or timed out\n";
            set_mode(Mode::fallback, {}, now);
        }
        commands_ = {};
        return commands_;
    }

    std::array<bool, 14> pressed{};
    for (std::size_t i = 0; i < buttons_.size(); ++i) {
        const bool current = sample.buttons[i] == 1;
        pressed[i] = current && !buttons_[i];
        buttons_[i] = current;
    }
    Observation observation = sample.observation;
    try {
        if (projected_gravity(observation.orientation)[2] > fall_gravity_limit) {
            input_block_ = InputBlock::tilt;
            throw std::runtime_error("Fall protection: tilt exceeds 45 degrees");
        }
    } catch (const std::exception& error) {
        if (input_block_ != InputBlock::tilt) {
            input_block_ = InputBlock::imu_invalid;
        }
        fall_latched_ = true;
        if (mode_ != Mode::fallback) {
            std::cerr << error.what() << '\n';
            set_mode(Mode::fallback, {}, now);
        }
        commands_ = {};
        return commands_;
    }
    for (std::size_t i = 0; i < joint_count; ++i) {
        if (!std::isfinite(observation.positions[i])) {
            input_block_ = InputBlock::joint_position;
            if (mode_ != Mode::fallback) {
                std::cerr << "Invalid joint position\n";
                set_mode(Mode::fallback, {}, now);
            }
            commands_ = {};
            return commands_;
        }
    }

    const bool stand = buttons_[2] && buttons_[10] && (pressed[2] || pressed[10]);
    const bool depth_pressed = buttons_[2] && buttons_[5] && (pressed[2] || pressed[5]);
    const bool legs_pressed = buttons_[2] && buttons_[6] && (pressed[2] || pressed[6]);
    const auto requested = legs_pressed ? PolicyKind::legs : PolicyKind::depth;
    if (pressed[9]) {
        fall_latched_ = false;
        set_mode(mode_ == Mode::fallback ? Mode::lie : Mode::fallback, observation.positions, now);
    } else if (pressed[11] && mode_ == Mode::fallback && !fall_latched_) {
        set_mode(Mode::lie, observation.positions, now);
    } else if ((stand && (mode_ == Mode::lie || mode_ == Mode::walk)) ||
               (pressed[11] && mode_ == Mode::walk)) {
        set_mode(Mode::stand, observation.positions, now);
    } else if ((depth_pressed || legs_pressed) &&
               (mode_ == Mode::stand || (mode_ == Mode::walk && requested != runner_.active()))) {
        if (mode_ == Mode::stand && now - mode_start_ < pose_duration) {
            std::cout << "Wait for the standing transition to finish\n";
        } else if (requested == PolicyKind::depth && (!camera_ || !camera_->latest_frame())) {
            std::cout << "Waiting for RealSense depth\n";
        } else {
            set_mode(Mode::walk, observation.positions, now, requested);
        }
    }
    if (mode_ == Mode::fallback && fall_latched_) {
        input_block_ = InputBlock::fall_latched;
    }

    if (mode_ == Mode::walk) {
        try {
            const bool needs_depth = runner_.active() == PolicyKind::depth;
            const auto depth = needs_depth && camera_ ? camera_->latest_frame() : std::nullopt;
            if (needs_depth && !depth) {
                throw std::runtime_error("RealSense depth timed out");
            }
            observation.command = runner_.command(sample.axes[1], sample.axes[0]);
            send_walk(observation, depth ? &*depth : nullptr);
            return commands_;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            set_mode(Mode::stand, observation.positions, now);
        }
    }

    if (mode_ == Mode::fallback) {
        commands_ = {};
    } else {
        send_pose(now);
    }
    return commands_;
}

}  // namespace n2_depth
