#include "policy_observation.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace n2_depth
{
  namespace
  {
    template <std::size_t FrameSize>
    void pushFrame(float* history, std::size_t steps, const std::array<float, FrameSize>& frame, bool first)
    {
      if (first)
      {
        for (std::size_t i = 0; i < steps; ++i)
        {
          std::copy(frame.begin(), frame.end(), history + i * FrameSize);
        }
      }
      else
      {
        std::move(history + FrameSize, history + steps * FrameSize, history);
        std::copy(frame.begin(), frame.end(), history + (steps - 1) * FrameSize);
      }
    }
  } // namespace

  std::array<float, 3> projectedGravity(const std::array<double, 4>& quaternion)
  {
    const double norm =
        std::sqrt(std::inner_product(quaternion.begin(), quaternion.end(), quaternion.begin(), 0.0));
    if (!std::isfinite(norm) || norm < 1e-6)
    {
      throw std::runtime_error("Invalid IMU quaternion");
    }
    const float x = quaternion[0] / norm;
    const float y = quaternion[1] / norm;
    const float z = quaternion[2] / norm;
    const float w = quaternion[3] / norm;
    return {2 * (w * y - x * z), -2 * (y * z + w * x), 2 * (x * x + y * y) - 1};
  }

  void buildDepthObservation(const Observation& input, const DepthObservationConfig& config,
                             const Joints& last_action, bool first_step, float* proprio_history,
                             float* depth_history, float* sampled_depth)
  {
    std::array<float, proprio_size> frame{};
    const auto gravity = projectedGravity(input.orientation);
    for (std::size_t i = 0; i < gravity.size(); ++i)
    {
      frame[i] = input.angular_velocity[i] * config.angular_velocity_scale;
      frame[3 + i] = gravity[i];
      frame[6 + i] = std::clamp(input.command[i], config.command_ranges[i][0], config.command_ranges[i][1]);
    }
    for (std::size_t i = 0; i < joint_count; ++i)
    {
      const auto joint = config.sdk_index[i];
      frame[9 + i] = input.positions[joint] - config.default_positions[i];
      frame[27 + i] = (input.velocities[joint] - config.default_velocities[i]) * config.joint_velocity_scale;
      frame[45 + i] = last_action[i];
    }
    if (!std::all_of(frame.begin(), frame.end(), [](float value) { return std::isfinite(value); }))
    {
      throw std::runtime_error("Invalid proprioception");
    }

    pushFrame(proprio_history, history_steps, frame, first_step);
    pushFrame(depth_history, depth_history_steps, input.depth, first_step);
    for (std::size_t i = 0; i < history_steps; ++i)
    {
      std::copy_n(depth_history + i * depth_stride * depth_image_size, depth_image_size,
                  sampled_depth + i * depth_image_size);
    }
  }

  void updateVelocityHistory(float* history, const float* velocity)
  {
    std::move(history + 3, history + 3 * velocity_history_steps, history);
    std::copy_n(velocity, 3, history + 3 * (velocity_history_steps - 1));
  }

  void buildLowerBodyObservation(const Observation& input, const LowerBodyObservationConfig& config,
                                 const LegActions& last_action, bool first_step, float* history)
  {
    const auto gravity = projectedGravity(input.orientation);
    std::array<double, leg_frame_size> frame{};
    for (std::size_t i = 0; i < gravity.size(); ++i)
    {
      frame[i] = std::clamp<double>(input.command[i], config.command_ranges[i][0], config.command_ranges[i][1]);
      frame[3 + i] = input.angular_velocity[i] * config.gyro_scale;
      frame[6 + i] = gravity[i] * config.gravity_scale;
    }
    for (std::size_t i = 0; i < leg_indices.size(); ++i)
    {
      const auto joint = leg_indices[i];
      frame[9 + i] = (input.positions[joint] - config.stand_positions[joint]) * config.position_scale;
      frame[19 + i] = input.velocities[joint] * config.velocity_scale;
      frame[29 + i] = last_action[i];
    }
    std::array<float, leg_frame_size> observation{};
    std::transform(frame.begin(), frame.end(), observation.begin(),
                   [&](double value)
                   {
                     if (!std::isfinite(value))
                     {
                       throw std::runtime_error("Invalid lower-body observation");
                     }
                     return static_cast<float>(std::clamp(value, -config.clip_observations, config.clip_observations));
                   });
    pushFrame(history, history_steps, observation, first_step);
  }
} // namespace n2_depth
