#include "realsense_depth.h"
#ifdef N2_DEPTH_CAPTURE_SERVER
#include "live_capture.h"
#endif

#include <librealsense2/rsutil.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace n2_depth
{

  RealSenseDepth::RealSenseDepth(const CameraIntrinsics& intrinsics, int fps,
                                 [[maybe_unused]] const CaptureMetadata* capture)
  {
    const auto devices = context_.query_devices();
    if (devices.size() == 0)
    {
      throw std::runtime_error("No RealSense camera connected");
    }

    rs2::device selected;
    for (const auto& device : devices)
    {
      if (!device.supports(RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR) ||
          std::string_view(device.get_info(RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR)).substr(0, 2) != "3.")
      {
        continue;
      }
      if (selected)
      {
        throw std::runtime_error("Multiple RealSense cameras connected over USB 3");
      }
      selected = device;
    }
    if (!selected)
    {
      throw std::runtime_error("No RealSense camera connected over USB 3");
    }
    const std::string serial = selected.supports(RS2_CAMERA_INFO_SERIAL_NUMBER)
                                   ? selected.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER)
                                   : "";
    if (serial.empty())
    {
      throw std::runtime_error("USB 3 RealSense camera did not report its serial number");
    }

    rs2::config config;
    config.enable_device(serial);
    config.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, fps);
    const auto profile = pipeline_.start(config);
    try
    {
      const auto source =
          profile.get_stream(RS2_STREAM_DEPTH).as<rs2::video_stream_profile>().get_intrinsics();
      bool any_valid = false;
      for (int row = 0; row < depth_height; ++row)
      {
        for (int col = 0; col < depth_width; ++col)
        {
          const float ray[] = {static_cast<float>((col + 0.5 - intrinsics.cx) / intrinsics.fx),
                               static_cast<float>((row + 0.5 - intrinsics.cy) / intrinsics.fy), 1};
          float pixel[2];
          rs2_project_point_to_pixel(pixel, &source, ray);
          const float x = std::floor(pixel[0] + 0.5f);
          const float y = std::floor(pixel[1] + 0.5f);
          const bool valid = x >= 0 && x < source.width && y >= 0 && y < source.height;
          pixels_[row * depth_width + col] =
              valid ? std::array<int, 2>{static_cast<int>(x), static_cast<int>(y)}
                    : std::array<int, 2>{-1, -1};
          any_valid |= valid;
        }
      }
      if (!any_valid)
      {
        throw std::runtime_error("RealSense intrinsics do not cover the policy camera");
      }
      std::cout << "RealSense depth camera: USB 3, serial " << serial << '\n';
#ifdef N2_DEPTH_CAPTURE_SERVER
      if (capture)
      {
        try
        {
          recorder_ = std::make_unique<LiveCapture>(serial, fps, intrinsics, *capture);
        }
        catch (const std::exception& error)
        {
          std::cerr << "Depth capture service unavailable: " << error.what() << '\n';
        }
      }
#endif
      thread_ = std::thread(&RealSenseDepth::capture, this);
    }
    catch (...)
    {
      pipeline_.stop();
      throw;
    }
  }

  RealSenseDepth::~RealSenseDepth()
  {
    stopping_ = true;
    thread_.join();
    try
    {
      pipeline_.stop();
    }
    catch (const rs2::error& error)
    {
      std::cerr << "RealSense stop: " << error.what() << '\n';
    }
  }

  void RealSenseDepth::capture()
  {
    try
    {
      while (!stopping_)
      {
        rs2::frameset frames;
        if (!pipeline_.try_wait_for_frames(&frames, 100))
        {
          continue;
        }
        const auto depth = frames.get_depth_frame();
        if (!depth)
        {
          continue;
        }
#ifdef N2_DEPTH_CAPTURE_SERVER
        const bool requested = capturePending();
        const auto received = requested ? Clock::now() : Clock::time_point{};
#endif
        const auto* raw = static_cast<const uint16_t*>(depth.get_data());
        const std::size_t stride = depth.get_stride_in_bytes() / sizeof(uint16_t);
        const float units = depth.get_units();
        DepthImage image{};
        for (std::size_t i = 0; i < image.size(); ++i)
        {
          const auto [x, y] = pixels_[i];
          if (x >= 0)
          {
            image[i] = raw[y * stride + x] * units;
          }
        }
        {
          std::lock_guard lock(mutex_);
          latest_ = image;
          timestamp_ = Clock::now();
          ++frames_received_;
        }
#ifdef N2_DEPTH_CAPTURE_SERVER
        if (requested)
          recorder_->frame(depth, image, received);
#endif
      }
    }
    catch (const std::exception& error)
    {
      {
        std::lock_guard lock(mutex_);
        latest_.reset();
      }
      std::cerr << "RealSense capture: " << error.what() << '\n';
    }
  }

  std::optional<DepthImage> RealSenseDepth::latestFrame()
  {
    std::lock_guard lock(mutex_);
    if (Clock::now() - timestamp_ > std::chrono::milliseconds(200))
    {
      return std::nullopt;
    }
    return latest_;
  }

#ifdef N2_DEPTH_CAPTURE_SERVER
  bool RealSenseDepth::capturePending() const
  {
    return recorder_ && recorder_->pending();
  }

  void RealSenseDepth::recordJoints(const Observation& observation, Clock::time_point time, bool enabled)
  {
    if (recorder_)
      recorder_->sample(observation, time, enabled);
  }
#endif

} // namespace n2_depth
