#pragma once

#include "depth_policy.h"

#include <librealsense2/rs.hpp>

#include <atomic>

namespace n2_depth
{

  class RealSenseDepth
  {
  public:
    RealSenseDepth(const CameraIntrinsics& intrinsics, int fps);
    ~RealSenseDepth();

    std::optional<DepthImage> latestFrame();
    uint64_t framesReceived() const
    {
      return frames_received_.load();
    }

  private:
    void capture();

    rs2::context context_;
    rs2::pipeline pipeline_{context_};
    std::array<std::array<int, 2>, depth_width * depth_height> pixels_{};
    std::atomic<uint64_t> frames_received_{0};
    std::mutex mutex_;
    std::optional<DepthImage> latest_;
    Clock::time_point timestamp_{};
    std::atomic<bool> stopping_{false};
    std::thread thread_;
  };

} // namespace n2_depth
