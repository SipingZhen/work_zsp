#include "policy_observation.h"

#include <algorithm>
#include <cstdio>
#include <exception>

namespace
{
  using namespace n2_depth;

  Observation makeObservation(const float* positions, const float* velocities, const double* orientation,
                              const double* gyro, const float* command)
  {
    Observation observation{};
    std::copy_n(positions, joint_count, observation.positions.begin());
    std::copy_n(velocities, joint_count, observation.velocities.begin());
    std::copy_n(orientation, 4, observation.orientation.begin());
    std::copy_n(gyro, 3, observation.angular_velocity.begin());
    std::copy_n(command, 3, observation.command.begin());
    return observation;
  }

  template <typename T> CommandRanges<T> commandRanges(const T* values)
  {
    return {{{values[0], values[1]}, {values[2], values[3]}, {values[4], values[5]}}};
  }

  const char* errorMessage(const std::exception& error) noexcept
  {
    thread_local char message[256];
    std::snprintf(message, sizeof(message), "%s", error.what());
    return message;
  }
} // namespace

extern "C" const char* n2_sim_depth_observation(
    const float* positions, const float* velocities, const double* orientation, const double* gyro,
    const float* command, const float* depth, const std::size_t* sdk_index, const float* default_positions,
    const float* default_velocities, const float* scales, const float* ranges, const float* actions,
    bool first_step, float* proprio_history, float* depth_history, float* sampled_depth) noexcept
{
  try
  {
    auto input = makeObservation(positions, velocities, orientation, gyro, command);
    std::copy_n(depth, depth_image_size, input.depth.begin());
    DepthObservationConfig config{};
    std::copy_n(sdk_index, joint_count, config.sdk_index.begin());
    std::copy_n(default_positions, joint_count, config.default_positions.begin());
    std::copy_n(default_velocities, joint_count, config.default_velocities.begin());
    config.angular_velocity_scale = scales[0];
    config.joint_velocity_scale = scales[1];
    config.command_ranges = commandRanges(ranges);
    Joints last_action{};
    std::copy_n(actions, joint_count, last_action.begin());
    buildDepthObservation(input, config, last_action, first_step, proprio_history, depth_history, sampled_depth);
    return nullptr;
  }
  catch (const std::exception& error)
  {
    return errorMessage(error);
  }
}

extern "C" void n2_sim_update_velocity(float* history, const float* velocity) noexcept
{
  updateVelocityHistory(history, velocity);
}

extern "C" const char* n2_sim_lower_body_observation(
    const float* positions, const float* velocities, const double* orientation, const double* gyro,
    const float* command, const float* defaults, const double* scales, const double* ranges,
    const float* actions, bool first_step, float* history) noexcept
{
  try
  {
    const auto input = makeObservation(positions, velocities, orientation, gyro, command);
    LowerBodyObservationConfig config{};
    std::copy_n(defaults, joint_count, config.stand_positions.begin());
    config.gyro_scale = scales[0];
    config.gravity_scale = scales[1];
    config.position_scale = scales[2];
    config.velocity_scale = scales[3];
    config.clip_observations = scales[4];
    config.command_ranges = commandRanges(ranges);
    LegActions last_action{};
    std::copy_n(actions, last_action.size(), last_action.begin());
    buildLowerBodyObservation(input, config, last_action, first_step, history);
    return nullptr;
  }
  catch (const std::exception& error)
  {
    return errorMessage(error);
  }
}
