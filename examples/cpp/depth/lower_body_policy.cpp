#include "lower_body_policy.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace n2_depth {
namespace {

constexpr std::array<std::size_t, 10> leg_indices = {4, 5, 6, 7, 8, 13, 14, 15, 16, 17};
constexpr std::array<int64_t, 2> observation_shape = {1, 200};
constexpr std::size_t frame_size = 40;
constexpr double gait_period = 0.64;
constexpr double tau = 6.283185307179586;

Ort::SessionOptions options(int threads) {
    Ort::SessionOptions result;
    result.SetIntraOpNumThreads(threads);
    return result;
}

double scalar(const YAML::Node& node) {
    const double value = node.as<double>();
    if (!std::isfinite(value)) {
        throw std::runtime_error("Nonfinite lower-body configuration");
    }
    return value;
}

Joints joints(const YAML::Node& config) {
    Joints result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        const std::size_t side_index = i % 9;
        const bool is_arm = side_index < 4;
        const std::string name = std::string(is_arm ? "arm_" : "leg_") + (i < 9 ? 'l' : 'r') +
                                 std::to_string(is_arm ? side_index + 1 : side_index - 3) + "_joint";
        result[i] = scalar(config[name]);
        if (!std::isfinite(result[i])) {
            throw std::runtime_error("Nonfinite lower-body joint configuration");
        }
    }
    return result;
}

}  // namespace

LowerBodyPolicy::LowerBodyPolicy(const std::filesystem::path& model,
                                 const std::filesystem::path& config, int threads)
    : session_(environment_, model.c_str(), options(threads)) {
    if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1) {
        throw std::runtime_error("Expected one lower-body model input and output");
    }
    const auto input_type = session_.GetInputTypeInfo(0);
    const auto output_type = session_.GetOutputTypeInfo(0);
    const auto input = input_type.GetTensorTypeAndShapeInfo();
    const auto output = output_type.GetTensorTypeAndShapeInfo();
    if (input.GetShape() != std::vector<int64_t>{1, 200} || output.GetShape() != std::vector<int64_t>{1, 10} ||
        input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("Expected a float32 [1, 200] -> [1, 10] lower-body model");
    }
    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();

    const auto cfg = YAML::LoadFile(config.string())["user"];
    const auto size = cfg["size"];
    if (size["stack_size"].as<int>() != 5 || size["observations_size"].as<int>() != 40 ||
        size["actions_size"].as<int>() != 10) {
        throw std::runtime_error("Expected 5 x 40 lower-body observations and 10 actions");
    }
    const auto control = cfg["control"];
    stand_positions_ = joints(cfg["init_state"]["default_joint_angle"]);
    stiffness_ = joints(control["stiffness"]);
    damping_ = joints(control["damping"]);
    action_scale_ = scalar(control["action_scale"]);
    decimation_ = control["decimation"].as<int>();
    clip_observations_ = scalar(cfg["normalization"]["clip_scales"]["clip_observations"]);
    clip_actions_ = scalar(cfg["normalization"]["clip_scales"]["clip_actions"]);
    const auto scales = cfg["normalization"]["obs_scales"];
    linear_scale_ = scalar(scales["lin_vel"]);
    gyro_scale_ = scalar(scales["ang_vel"]);
    quaternion_scale_ = scalar(scales["quat"]);
    position_scale_ = scalar(scales["dof_pos"]);
    velocity_scale_ = scalar(scales["dof_vel"]);
    forward_scale_ = scalar(cfg["axis_mappings"]["scalex"]);
    if (decimation_ < 1 || clip_observations_ <= 0 || clip_actions_ <= 0) {
        throw std::runtime_error("Invalid lower-body control period or clipping limits");
    }
}

std::array<float, 3> LowerBodyPolicy::command(double forward, double yaw) const {
    return {static_cast<float>(forward * forward_scale_), 0, static_cast<float>(yaw)};
}

void LowerBodyPolicy::reset() {
    history_.fill(0);
    last_action_.fill(0);
}

Joints LowerBodyPolicy::step(const Observation& input) {
    const auto& quat = input.orientation;
    const double norm = std::sqrt(std::inner_product(quat.begin(), quat.end(), quat.begin(), 0.0));
    if (!std::isfinite(norm) || norm < 1e-6) {
        throw std::runtime_error("Invalid IMU quaternion");
    }
    const double x = quat[0] / norm, y = quat[1] / norm, z = quat[2] / norm, w = quat[3] / norm;
    const double roll = std::atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
    const double pitch = std::asin(std::clamp(2 * (w * y - z * x), -1.0, 1.0));
    const double phase = tau * input.elapsed / gait_period;
    std::array<double, frame_size> frame = {std::sin(phase), std::cos(phase),
        input.command[0] * linear_scale_, input.command[1] * linear_scale_, input.command[2] * gyro_scale_,
        input.angular_velocity[0] * gyro_scale_, input.angular_velocity[1] * gyro_scale_,
        input.angular_velocity[2] * gyro_scale_, roll * quaternion_scale_, pitch * quaternion_scale_};
    for (std::size_t i = 0; i < leg_indices.size(); ++i) {
        const auto j = leg_indices[i];
        frame[10 + i] = (input.positions[j] - stand_positions_[j]) * position_scale_;
        frame[20 + i] = input.velocities[j] * velocity_scale_;
        frame[30 + i] = last_action_[i];
    }
    std::move(history_.begin() + frame_size, history_.end(), history_.begin());
    std::transform(frame.begin(), frame.end(), history_.end() - frame_size, [this](double value) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("Invalid lower-body observation");
        }
        return static_cast<float>(std::clamp(value, -clip_observations_, clip_observations_));
    });
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const auto tensor = Ort::Value::CreateTensor<float>(memory, history_.data(), history_.size(),
                                                       observation_shape.data(), observation_shape.size());
    const char* input_name = input_name_.c_str();
    const char* output_name = output_name_.c_str();
    const auto outputs = session_.Run(Ort::RunOptions{nullptr}, &input_name, &tensor, 1, &output_name, 1);
    const auto* actions = outputs[0].GetTensorData<float>();
    Joints target = stand_positions_;
    for (std::size_t i = 0; i < leg_indices.size(); ++i) {
        if (!std::isfinite(actions[i])) {
            throw std::runtime_error("Nonfinite lower-body action");
        }
        last_action_[i] = std::clamp<double>(actions[i], -clip_actions_, clip_actions_);
        const auto j = leg_indices[i];
        target[j] += static_cast<float>(action_scale_) * last_action_[i];
        if (!std::isfinite(target[j])) {
            throw std::runtime_error("Nonfinite lower-body joint target");
        }
    }
    return target;
}

}  // namespace n2_depth
