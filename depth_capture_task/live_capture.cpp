#include "live_capture.h"

#include <nlohmann/json.hpp>
#include <sys/file.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <poll.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iostream>

namespace n2_depth
{
  namespace
  {
    using namespace depth_capture;
    constexpr auto max_joint_age = std::chrono::milliseconds(20);
    constexpr auto capture_timeout = std::chrono::seconds(5);

    double milliseconds(Clock::duration value)
    {
      return std::chrono::duration<double, std::milli>(value).count();
    }

    uid_t requester()
    {
      const uid_t uid = ::geteuid();
      const char* sudo_uid = uid == 0 ? std::getenv("SUDO_UID") : nullptr;
      if (!sudo_uid)
        return uid;
      uid_t value = uid;
      const auto end = sudo_uid + std::strlen(sudo_uid);
      const auto parsed = std::from_chars(sudo_uid, end, value);
      return parsed.ec == std::errc{} && parsed.ptr == end ? value : uid;
    }
  }

  LiveCapture::LiveCapture(std::string serial, int fps, CameraIntrinsics intrinsics, CaptureMetadata capture,
                           std::filesystem::path path)
      : socket_path_(std::move(path)), serial_(std::move(serial)), fps_(fps), intrinsics_(intrinsics),
        capture_(std::move(capture))
  {
    const auto address = socket_address(socket_path_.string());
    lock_ = Descriptor(::open((socket_path_.string() + ".lock").c_str(),
                              O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600));
    if (lock_.get() < 0 || ::flock(lock_.get(), LOCK_EX | LOCK_NB) != 0)
      socket_error("Lock capture service");

    struct stat previous{};
    if (::lstat(socket_path_.c_str(), &previous) == 0)
    {
      if (!S_ISSOCK(previous.st_mode))
        throw std::runtime_error("Capture socket path is occupied by a different file");
      if (::unlink(socket_path_.c_str()) != 0)
        socket_error("Remove stale capture socket");
    }
    else if (errno != ENOENT)
      socket_error("Check capture socket");

    listener_ = Descriptor(::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
    if (listener_.get() < 0 ||
        ::bind(listener_.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0)
      socket_error("Bind capture socket");
    try
    {
      const auto owner = requester();
      if (::chmod(socket_path_.c_str(), 0600) != 0 ||
          (owner != ::geteuid() && ::chown(socket_path_.c_str(), owner, static_cast<gid_t>(-1)) != 0) ||
          ::listen(listener_.get(), 4) != 0)
        socket_error("Start capture socket");
      server_ = std::thread(&LiveCapture::serve, this);
    }
    catch (...)
    {
      ::unlink(socket_path_.c_str());
      throw;
    }
    std::cout << "On-demand depth capture ready at " << socket_path_ << std::endl;
  }

  LiveCapture::~LiveCapture()
  {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_one();
    ::shutdown(listener_.get(), SHUT_RDWR);
    server_.join();
    ::unlink(socket_path_.c_str());
  }

  void LiveCapture::sample(const Observation& observation, Clock::time_point time, bool enabled)
  {
    if (!pending())
      return;
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock() || !pending())
      return;
    const auto finite = [](auto value) { return std::isfinite(value); };
    const auto& orientation = observation.orientation;
    const bool valid = enabled && time >= armed_at_ &&
        std::all_of(observation.positions.begin(), observation.positions.end(), finite) &&
        std::all_of(orientation.begin(), orientation.end(), finite) &&
        std::any_of(orientation.begin(), orientation.end(), [](double value) { return std::abs(value) > 1e-6; });
    if (valid)
      latest_ = JointSample{observation.positions, orientation, time};
    else
      latest_.reset();
  }

  void LiveCapture::frame(const rs2::depth_frame& depth, const DepthImage& projected, Clock::time_point received) noexcept
  {
    if (!pending())
      return;
    std::lock_guard lock(mutex_);
    if (!pending() || received < armed_at_)
      return;
    try
    {
      if (!latest_ || std::chrono::abs(received - latest_->time) > max_joint_age)
      {
        count_ = 0;
        return;
      }
      const auto number = depth.get_frame_number();
      if (count_ && number == frames_[count_ - 1].number)
        return;
      if (count_ && number != frames_[count_ - 1].number + 1)
        count_ = 0;

      const int stride = depth.get_stride_in_bytes();
      constexpr int row_bytes = width * sizeof(uint16_t);
      if (depth.get_width() != width || depth.get_height() != height || stride < row_bytes)
        throw std::runtime_error("Unexpected RealSense frame dimensions or stride");
      auto& frame = frames_[count_];
      const auto* pixels = static_cast<const uint8_t*>(depth.get_data());
      for (int row = 0; row < height; ++row)
        std::memcpy(frame.pixels.data() + row * width, pixels + row * stride, row_bytes);
      frame.projected = projected;
      frame.joints = *latest_;
      frame.received = received;
      frame.number = number;
      frame.timestamp = depth.get_timestamp();
      frame.domain = rs2_timestamp_domain_to_string(depth.get_frame_timestamp_domain());
      frame.units = depth.get_units();
      if (++count_ == frames_.size())
      {
        armed_ = false;
        ready_.notify_one();
      }
    }
    catch (const std::exception& error)
    {
      count_ = 0;
      armed_ = false;
      ready_.notify_one();
      std::cerr << "Paired depth capture: " << error.what() << '\n';
    }
  }

  void LiveCapture::serve() noexcept
  {
    while (!stopping_)
    {
      pollfd listener{listener_.get(), POLLIN, 0};
      const int polled = ::poll(&listener, 1, -1);
      if (polled < 0 && errno == EINTR)
        continue;
      if (stopping_ || polled < 0 || !(listener.revents & POLLIN))
        break;
      Descriptor client(::accept4(listener_.get(), nullptr, nullptr, SOCK_CLOEXEC));
      if (client.get() < 0)
        continue;
      try
      {
        socket_timeout(client.get(), 2);
        handle(client.get());
      }
      catch (const std::exception& error)
      {
        std::cerr << "Depth capture connection: " << error.what() << '\n';
      }
    }
  }

  void LiveCapture::handle(int client)
  {
    char command = 0;
    receive_data(client, &command, sizeof(command));
    if (command != request)
    {
      send_reply(client, failure, "Unsupported capture request");
      return;
    }
    for (auto& frame : frames_)
      frame.pixels.resize(width * height);
    bool complete;
    {
      std::unique_lock lock(mutex_);
      count_ = 0;
      latest_.reset();
      armed_at_ = Clock::now();
      armed_ = true;
      ready_.wait_for(lock, capture_timeout, [this] { return stopping_ || !pending(); });
      armed_ = false;
      complete = !stopping_ && count_ == frames_.size();
    }
    if (!complete)
    {
      send_reply(client, failure, "No complete five-frame burst with fresh joint feedback");
      return;
    }

    // The capture is disarmed until the next connection, so only this worker reads the burst.
    send_reply(client, success, metadata());
    for (const auto& frame : frames_)
      send_data(client, frame.pixels.data(), frame.pixels.size() * sizeof(uint16_t));
  }

  std::string LiveCapture::metadata() const
  {
    using nlohmann::json;
    json data{{"source", "realsense"}, {"serial", serial_}, {"fps", fps_},
              {"width", width}, {"height", height}, {"joint_unit", "rad"},
              {"joint_names", capture_.joint_names}, {"frames", json::array()},
              {"policy_camera", {{"width", depth_width}, {"height", depth_height},
                                 {"fx", intrinsics_.fx}, {"fy", intrinsics_.fy},
                                 {"cx", intrinsics_.cx}, {"cy", intrinsics_.cy}}}};
    if (capture_.mount)
      data["policy_camera"]["mount"] = {{"position_base", capture_.mount->position},
                                         {"quaternion_wxyz", capture_.mount->orientation}};
    for (std::size_t i = 0; i < frames_.size(); ++i)
    {
      const auto& frame = frames_[i];
      data["frames"].push_back({
          {"file", "depth_0" + std::to_string(i + 1) + ".png"}, {"frame_number", frame.number},
          {"timestamp_ms", frame.timestamp}, {"timestamp_domain", frame.domain}, {"depth_units_m", frame.units},
          {"policy_depth_m", frame.projected}, {"joint_position_rad", frame.joints.positions},
          {"base_orientation_xyzw", frame.joints.orientation},
          {"joint_minus_frame_receipt_ms", milliseconds(frame.joints.time - frame.received)},
      });
    }
    return data.dump(2) + '\n';
  }
}
