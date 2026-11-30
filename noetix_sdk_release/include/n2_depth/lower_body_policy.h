#pragma once

#include "depth_policy.h"

#include <string>

namespace n2_depth
{

  class LowerBodyPolicy
  {
  public:
    LowerBodyPolicy(const std::filesystem::path& model, const std::filesystem::path& config, int threads);
    void reset();
    Joints step(const Observation& input);

    const Joints& standPositions() const
    {
      return observation_config_.stand_positions;
    }
    const Joints& stiffness() const
    {
      return stiffness_;
    }
    const Joints& damping() const
    {
      return damping_;
    }
    std::array<float, 3> command(double forward, double yaw) const;
    int decimation() const
    {
      return decimation_;
    }

  private:
    Ort::Env environment_{ORT_LOGGING_LEVEL_WARNING, "n2_lower_body"};
    Ort::Session session_;
    std::string input_name_, output_name_;
    LowerBodyObservationConfig observation_config_{};
    Joints stiffness_{}, damping_{};
    double action_scale_{}, clip_actions_{}, forward_gain_{};
    int decimation_{};
    bool first_step_ = true;
    std::array<float, history_steps * leg_frame_size> history_{};
    LegActions last_action_{};
  };

} // namespace n2_depth
