#pragma once

#include <array>
#include <cstddef>

namespace n2_depth
{
  inline constexpr std::size_t joint_count = 18;
  inline constexpr int depth_width = 24;
  inline constexpr int depth_height = 16;
  inline constexpr std::size_t depth_image_size = depth_width * depth_height;
  inline constexpr std::size_t proprio_size = 63;
  inline constexpr std::size_t history_steps = 5;
  inline constexpr std::size_t depth_stride = 3;
  inline constexpr std::size_t depth_history_steps = (history_steps - 1) * depth_stride + 1;
  inline constexpr std::size_t velocity_history_steps = 4;
  inline constexpr std::size_t leg_frame_size = 39;
  inline constexpr std::array<std::size_t, 10> leg_indices = {4, 5, 6, 7, 8, 13, 14, 15, 16, 17};

  using Joints = std::array<float, joint_count>;
  using DepthImage = std::array<float, depth_image_size>;
  using LegActions = std::array<float, leg_indices.size()>;
  template <typename T> using CommandRanges = std::array<std::array<T, 2>, 3>;

  struct Observation
  {
    Joints positions;
    Joints velocities;
    std::array<double, 4> orientation;
    std::array<double, 3> angular_velocity;
    std::array<float, 3> command;
    DepthImage depth;
  };

  struct DepthObservationConfig
  {
    std::array<std::size_t, joint_count> sdk_index{};
    Joints default_positions{}, default_velocities{};
    float angular_velocity_scale{}, joint_velocity_scale{};
    CommandRanges<float> command_ranges{};
  };

  struct LowerBodyObservationConfig
  {
    Joints stand_positions{};
    double gyro_scale{}, gravity_scale{}, position_scale{}, velocity_scale{}, clip_observations{};
    CommandRanges<double> command_ranges{};
  };

  std::array<float, 3> projectedGravity(const std::array<double, 4>& quaternion);
  void buildDepthObservation(const Observation& input, const DepthObservationConfig& config,
                             const Joints& last_action, bool first_step, float* proprio_history,
                             float* depth_history, float* sampled_depth);
  void updateVelocityHistory(float* history, const float* velocity);
  void buildLowerBodyObservation(const Observation& input, const LowerBodyObservationConfig& config,
                                 const LegActions& last_action, bool first_step, float* history);
} // namespace n2_depth
