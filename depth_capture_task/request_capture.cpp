#include "capture_socket.h"
#include "depth_png.h"

#include <chrono>
#include <iostream>

namespace
{
  using namespace depth_capture;

  std::filesystem::path save_burst(const std::filesystem::path& root, const std::string& metadata,
                                  const std::vector<uint16_t>& pixels)
  {
    namespace fs = std::filesystem;
    fs::create_directories(root);
    const auto timestamp = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const auto prefix = "real_" + std::to_string(timestamp);
    auto directory = root / prefix;
    for (int suffix = 1; !fs::create_directory(directory); ++suffix)
      directory = root / (prefix + "_" + std::to_string(suffix));
    try
    {
      for (std::size_t i = 0; i < frame_count; ++i)
        write_png(directory / ("depth_0" + std::to_string(i + 1) + ".png"),
                  pixels.data() + i * width * height, width, height);
      std::ofstream report;
      report.exceptions(std::ios::badbit | std::ios::failbit);
      report.open(directory / "metadata.json");
      report << metadata;
      report.close();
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
  try
  {
    std::filesystem::path output = "captures";
    std::string_view endpoint = socket_path;
    for (int i = 1; i < argc; ++i)
    {
      const std::string_view flag = argv[i];
      if (flag == "--help" || flag == "-h")
      {
        std::cout << "Usage: ./run.sh [--output DIR] [--socket PATH]\n"
                     "Request five paired depth and joint frames from the running controller.\n";
        return 0;
      }
      if (flag != "--output" && flag != "--socket")
        throw std::invalid_argument("Unknown option: " + std::string(flag));
      if (++i == argc || argv[i][0] == '\0' || std::string_view(argv[i]).substr(0, 2) == "--")
        throw std::invalid_argument(std::string(flag) + " requires a value");
      if (flag == "--output")
        output = argv[i];
      else
        endpoint = argv[i];
    }

    const auto address = socket_address(endpoint);
    Descriptor socket(::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0));
    if (socket.get() < 0)
      socket_error("Create capture connection");
    socket_timeout(socket.get(), 15);
    if (::connect(socket.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0)
      socket_error("Connect to the running controller's capture service");
    send_data(socket.get(), &request, sizeof(request));
    const auto metadata = receive_reply(socket.get());
    std::vector<uint16_t> pixels(frame_count * width * height);
    receive_data(socket.get(), pixels.data(), pixels.size() * sizeof(uint16_t));
    const auto directory = save_burst(output, metadata, pixels);
    std::cout << "Saved five paired depth and joint frames to " << std::filesystem::absolute(directory) << '\n';
    return 0;
  }
  catch (const std::exception& error)
  {
    std::cerr << "Depth capture: " << error.what() << '\n';
    return 1;
  }
}
