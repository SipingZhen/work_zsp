#pragma once

#include "policy_observation.h"

#include <optional>
#include <string>

namespace n2_depth
{
  struct CameraMount
  {
    std::array<double, 3> position;
    std::array<double, 4> orientation;
  };

  struct CaptureMetadata
  {
    std::array<std::string, joint_count> joint_names;
    std::optional<CameraMount> mount;
  };
}
