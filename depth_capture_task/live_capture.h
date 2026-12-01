#pragma once

#include "depth_policy.h"
#include "capture_metadata.h"
#include "capture_socket.h"

#include <librealsense2/rs.hpp>
#include <atomic>
#include <vector>

namespace n2_depth
{
  class LiveCapture
  {
  public:
    LiveCapture(std::string serial, int fps, CameraIntrinsics intrinsics, CaptureMetadata capture,
                std::filesystem::path socket_path = depth_capture::socket_path);
    ~LiveCapture();
    bool pending() const { return armed_.load(std::memory_order_relaxed); }
    void sample(const Observation& observation, Clock::time_point time, bool enabled);
    void frame(const rs2::depth_frame& depth, const DepthImage& projected, Clock::time_point received) noexcept;

  private:
    struct JointSample
    {
      Joints positions;
      std::array<double, 4> orientation;
      Clock::time_point time;
    };

    struct Frame
    {
      std::vector<uint16_t> pixels;
      DepthImage projected;
      JointSample joints;
      Clock::time_point received;
      uint64_t number;
      double timestamp;
      std::string domain;
      float units;
    };

    void serve() noexcept;
    void handle(int client);
    std::string metadata() const;

    std::filesystem::path socket_path_;
    std::string serial_;
    int fps_;
    CameraIntrinsics intrinsics_;
    CaptureMetadata capture_;
    depth_capture::Descriptor lock_, listener_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::optional<JointSample> latest_;
    std::atomic<bool> armed_{false}, stopping_{false};
    std::array<Frame, depth_capture::frame_count> frames_;
    Clock::time_point armed_at_{};
    std::size_t count_ = 0;
    std::thread server_;
  };
}
