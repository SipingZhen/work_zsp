#pragma once

#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace depth_capture
{
  inline constexpr auto socket_path = "/run/noetix-depth-capture.sock";
  inline constexpr char request = 'D', success = 'D', failure = 'E';
  inline constexpr std::size_t frame_count = 5;
  inline constexpr int width = 640, height = 480;
  inline constexpr std::size_t max_metadata = 1024 * 1024;

  class Descriptor
  {
  public:
    explicit Descriptor(int fd = -1) : fd_(fd) {}
    ~Descriptor() { if (fd_ >= 0) ::close(fd_); }
    Descriptor(Descriptor&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    Descriptor& operator=(Descriptor&& other) noexcept
    {
      std::swap(fd_, other.fd_);
      return *this;
    }
    int get() const { return fd_; }

  private:
    int fd_;
  };

  [[noreturn]] inline void socket_error(const char* operation)
  {
    throw std::system_error(errno, std::generic_category(), operation);
  }

  inline sockaddr_un socket_address(std::string_view path)
  {
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (path.empty() || path.size() >= sizeof(address.sun_path))
      throw std::invalid_argument("Invalid capture socket path");
    std::memcpy(address.sun_path, path.data(), path.size());
    return address;
  }

  inline void socket_timeout(int fd, int seconds)
  {
    timeval timeout{seconds, 0};
    if (::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0 ||
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) != 0)
      socket_error("Set capture socket timeout");
  }

  inline void send_data(int fd, const void* data, std::size_t size)
  {
    const auto* bytes = static_cast<const char*>(data);
    while (size)
    {
      const auto count = ::send(fd, bytes, size, MSG_NOSIGNAL);
      if (count < 0 && errno == EINTR)
        continue;
      if (count <= 0)
        socket_error("Send capture data");
      bytes += count;
      size -= count;
    }
  }

  inline void receive_data(int fd, void* data, std::size_t size)
  {
    auto* bytes = static_cast<char*>(data);
    while (size)
    {
      const auto count = ::recv(fd, bytes, size, 0);
      if (count < 0 && errno == EINTR)
        continue;
      if (count < 0)
        socket_error("Read capture data");
      if (count == 0)
        throw std::runtime_error("Controller closed the capture connection");
      bytes += count;
      size -= count;
    }
  }

  inline void send_reply(int fd, char status, std::string_view text)
  {
    if (text.size() > max_metadata)
      throw std::runtime_error("Capture metadata is too large");
    const auto length = htonl(static_cast<uint32_t>(text.size()));
    send_data(fd, &status, sizeof(status));
    send_data(fd, &length, sizeof(length));
    send_data(fd, text.data(), text.size());
  }

  inline std::string receive_reply(int fd)
  {
    char status = 0;
    uint32_t length = 0;
    receive_data(fd, &status, sizeof(status));
    receive_data(fd, &length, sizeof(length));
    length = ntohl(length);
    if ((status != success && status != failure) || length > max_metadata)
      throw std::runtime_error("Invalid capture response");
    std::string text(length, '\0');
    receive_data(fd, text.data(), text.size());
    if (status == failure)
      throw std::runtime_error(text);
    return text;
  }
}
