#pragma once

#include <csignal>
#include <filesystem>

namespace n2_depth
{

  class PolicyRunner;

  void checkDeployment(PolicyRunner& runner, const std::filesystem::path& depth_model,
                       const std::filesystem::path& leg_model, int cameraFps,
                       const volatile std::sig_atomic_t& interrupted);

} // namespace n2_depth
