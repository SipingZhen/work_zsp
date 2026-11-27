#pragma once

#include "depth_policy.h"

#include <string>

namespace n2_depth {

class LowerBodyPolicy {
public:
    LowerBodyPolicy(const std::filesystem::path& model, const std::filesystem::path& config, int threads);
    void reset();
    Joints step(const Observation& input);

    const Joints& stand_positions() const { return stand_positions_; }
    const Joints& stiffness() const { return stiffness_; }
    const Joints& damping() const { return damping_; }
    std::array<float, 3> command(double forward, double yaw) const;
    int decimation() const { return decimation_; }

private:
    Ort::Env environment_{ORT_LOGGING_LEVEL_WARNING, "n2_lower_body"};
    Ort::Session session_;
    std::string input_name_, output_name_;
    Joints stand_positions_{}, stiffness_{}, damping_{};
    double action_scale_{}, clip_observations_{}, clip_actions_{};
    double linear_scale_{}, gyro_scale_{}, quaternion_scale_{}, position_scale_{}, velocity_scale_{}, forward_scale_{};
    int decimation_{};
    std::array<float, 200> history_{};
    std::array<float, 10> last_action_{};
};

}  // namespace n2_depth
