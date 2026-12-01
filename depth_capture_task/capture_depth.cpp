#include <librealsense2/rs.hpp>

#include "depth_png.h"
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace
{
  namespace fs = std::filesystem;
  using Clock = std::chrono::steady_clock;
  constexpr int width = 640;
  constexpr int height = 480;
  constexpr std::size_t frame_count = 5;

  struct Options
  {
    fs::path output = "captures";
    std::string serial;
    int fps = 60;
  };

  struct DepthFrame
  {
    std::vector<uint16_t> pixels = std::vector<uint16_t>(width * height);
    uint64_t number = 0;
    double timestamp_ms = 0;
    rs2_timestamp_domain timestamp_domain = RS2_TIMESTAMP_DOMAIN_HARDWARE_CLOCK;
    float units_m = 0;
  };

  void usage(std::ostream& out)
  {
    out << "Usage: capture_depth [--output DIR] [--serial SERIAL] [--fps FPS]\n"
           "Save five consecutive 640x480 RealSense Z16 depth frames as 16-bit PNGs.\n"
           "Defaults: ./captures, the only USB 3 RealSense, 60 fps.\n";
  }

  Options parse_options(int argc, char** argv)
  {
    Options options;
    for (int i = 1; i < argc; ++i)
    {
      const std::string_view arg = argv[i];
      if (arg != "--output" && arg != "--serial" && arg != "--fps")
        throw std::invalid_argument("Unknown option: " + std::string(arg));
      if (i + 1 == argc || std::string_view(argv[i + 1]).substr(0, 2) == "--" || argv[i + 1][0] == '\0')
        throw std::invalid_argument("Missing value for " + std::string(arg));
      const std::string_view value = argv[++i];
      if (arg == "--output")
        options.output = value;
      else if (arg == "--serial")
        options.serial = value;
      else
      {
        const auto result = std::from_chars(value.data(), value.data() + value.size(), options.fps);
        if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || options.fps <= 0)
          throw std::invalid_argument("--fps must be a positive integer");
      }
    }
    return options;
  }

  std::string select_camera(const rs2::context& context, const std::string& requested_serial)
  {
    std::string serial;
    for (const auto& device : context.query_devices())
    {
      if (!device.supports(RS2_CAMERA_INFO_SERIAL_NUMBER))
        continue;
      const std::string candidate = device.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);
      if (!requested_serial.empty())
      {
        if (candidate == requested_serial)
          return candidate;
        continue;
      }
      if (!device.supports(RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR) ||
          std::string_view(device.get_info(RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR)).substr(0, 2) != "3.")
        continue;
      if (!serial.empty())
        throw std::runtime_error("Multiple USB 3 RealSense cameras found. Select one with --serial.");
      serial = candidate;
    }
    if (serial.empty())
      throw std::runtime_error(requested_serial.empty() ? "No USB 3 RealSense camera found."
                                                       : "RealSense camera not found: " + requested_serial);
    return serial;
  }

  std::array<DepthFrame, frame_count> capture(rs2::context& context, const std::string& serial, int fps)
  {
    std::array<DepthFrame, frame_count> frames;
    rs2::pipeline pipeline(context);
    rs2::config config;
    config.enable_device(serial);
    config.enable_stream(RS2_STREAM_DEPTH, width, height, RS2_FORMAT_Z16, fps);
    pipeline.start(config);

    std::size_t captured = 0;
    const auto deadline = Clock::now() + std::chrono::seconds(10);
    while (captured < frames.size())
    {
      const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
      if (remaining <= 0)
        throw std::runtime_error("Timed out waiting for five consecutive depth frames.");
      rs2::frameset incoming;
      if (!pipeline.try_wait_for_frames(&incoming, static_cast<unsigned int>(remaining)))
        continue;
      const auto depth = incoming.get_depth_frame();
      if (!depth)
        continue;

      const auto number = depth.get_frame_number();
      if (captured > 0)
      {
        const auto previous = frames[captured - 1].number;
        if (number == previous)
          continue;
        if (number != previous + 1)
          captured = 0;
      }
      const int stride = depth.get_stride_in_bytes();
      constexpr auto row_bytes = width * sizeof(uint16_t);
      if (depth.get_width() != width || depth.get_height() != height || stride < static_cast<int>(row_bytes))
        throw std::runtime_error("Unexpected RealSense depth frame dimensions or stride.");
      auto& frame = frames[captured++];
      const auto* pixels = static_cast<const uint8_t*>(depth.get_data());
      for (int row = 0; row < height; ++row)
        std::memcpy(frame.pixels.data() + row * width, pixels + row * stride, row_bytes);
      frame.number = number;
      frame.timestamp_ms = depth.get_timestamp();
      frame.timestamp_domain = depth.get_frame_timestamp_domain();
      frame.units_m = depth.get_units();
    }
    pipeline.stop();
    return frames;
  }

  fs::path save_capture(const fs::path& root, const std::string& serial, int fps,
                        const std::array<DepthFrame, frame_count>& frames)
  {
    fs::create_directories(root);
    const auto timestamp = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const auto prefix = "real_" + std::to_string(timestamp);
    auto directory = root / prefix;
    for (int suffix = 1; !fs::create_directory(directory); ++suffix)
      directory = root / (prefix + "_" + std::to_string(suffix));

    try
    {
      std::ofstream metadata;
      metadata.exceptions(std::ios::badbit | std::ios::failbit);
      metadata.open(directory / "metadata.json");
      metadata << std::setprecision(15)
               << "{\n  \"source\": \"realsense\",\n  \"serial\": " << std::quoted(serial)
               << ",\n  \"width\": " << width << ",\n  \"height\": " << height
               << ",\n  \"fps\": " << fps << ",\n  \"frames\": [\n";
      for (std::size_t i = 0; i < frames.size(); ++i)
      {
        const auto filename = "depth_0" + std::to_string(i + 1) + ".png";
        const auto& frame = frames[i];
        depth_capture::write_png(directory / filename, frame.pixels.data(), width, height);
        metadata << "    {\"file\": " << std::quoted(filename) << ", \"frame_number\": " << frame.number
                 << ", \"timestamp_ms\": " << frame.timestamp_ms << ", \"timestamp_domain\": "
                 << std::quoted(rs2_timestamp_domain_to_string(frame.timestamp_domain))
                 << ", \"depth_units_m\": " << frame.units_m << "}"
                 << (i + 1 < frames.size() ? ",\n" : "\n");
      }
      metadata << "  ]\n}\n";
      metadata.close();
    }
    catch (...)
    {
      std::error_code ignored;
      fs::remove_all(directory, ignored);
      throw;
    }
    return directory;
  }
}

int main(int argc, char** argv)
{
  if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h"))
  {
    usage(std::cout);
    return 0;
  }

  try
  {
    const auto options = parse_options(argc, argv);
    rs2::context context;
    const auto serial = select_camera(context, options.serial);
    const auto frames = capture(context, serial, options.fps);
    const auto directory = save_capture(options.output, serial, options.fps, frames);
    std::cout << "Saved " << frames.size() << " consecutive depth frames to " << fs::absolute(directory) << '\n';
  }
  catch (const std::invalid_argument& error)
  {
    std::cerr << error.what() << '\n';
    usage(std::cerr);
    return 2;
  }
  catch (const rs2::error& error)
  {
    std::cerr << "RealSense: " << error.what() << "\nCheck the selected stream and whether another process "
                 "is using the camera.\n";
    return 1;
  }
  catch (const std::exception& error)
  {
    std::cerr << "Capture failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
