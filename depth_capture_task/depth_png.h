#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace depth_capture
{
  namespace fs = std::filesystem;
  using Bytes = std::vector<uint8_t>;

  inline void append_be32(Bytes& bytes, uint32_t value)
  {
    for (int shift = 24; shift >= 0; shift -= 8)
      bytes.push_back(static_cast<uint8_t>(value >> shift));
  }

  inline Bytes stored_zlib(const Bytes& data)
  {
    // RFC 1950 header followed by byte-aligned, uncompressed DEFLATE blocks (RFC 1951).
    constexpr std::size_t max_block_size = 65535;
    Bytes result{0x78, 0x01};
    const auto blocks = (data.size() + max_block_size - 1) / max_block_size;
    result.reserve(2 + data.size() + 5 * blocks + 4);
    for (std::size_t offset = 0; offset < data.size();)
    {
      const auto size = std::min(max_block_size, data.size() - offset);
      const auto length = static_cast<uint16_t>(size);
      const auto complement = static_cast<uint16_t>(~length);
      result.push_back(offset + size == data.size() ? 1 : 0);
      result.push_back(static_cast<uint8_t>(length));
      result.push_back(static_cast<uint8_t>(length >> 8));
      result.push_back(static_cast<uint8_t>(complement));
      result.push_back(static_cast<uint8_t>(complement >> 8));
      result.insert(result.end(), data.data() + offset, data.data() + offset + size);
      offset += size;
    }

    constexpr uint32_t adler_modulus = 65521;
    uint32_t sum = 1;
    uint32_t accumulated = 0;
    for (const auto byte : data)
    {
      sum = (sum + byte) % adler_modulus;
      accumulated = (accumulated + sum) % adler_modulus;
    }
    append_be32(result, (accumulated << 16) | sum);
    return result;
  }

  inline void write_png_chunk(std::ostream& out, std::string_view type, const Bytes& data)
  {
    Bytes chunk;
    chunk.reserve(12 + data.size());
    append_be32(chunk, static_cast<uint32_t>(data.size()));
    const auto type_offset = chunk.size();
    chunk.insert(chunk.end(), type.begin(), type.end());
    chunk.insert(chunk.end(), data.begin(), data.end());

    // The PNG CRC-32 covers the chunk type and payload.
    uint32_t crc = 0xffffffffu;
    for (std::size_t i = type_offset; i < chunk.size(); ++i)
    {
      crc ^= chunk[i];
      for (int bit = 0; bit < 8; ++bit)
        crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0u);
    }
    append_be32(chunk, ~crc);
    out.write(reinterpret_cast<const char*>(chunk.data()), chunk.size());
  }

  inline void write_png(const fs::path& path, const uint16_t* pixels, int width, int height)
  {
    Bytes scanlines;
    scanlines.reserve(height * (1 + 2 * width));
    for (int row = 0; row < height; ++row)
    {
      scanlines.push_back(0);  // PNG filter type None.
      for (int col = 0; col < width; ++col)
      {
        const auto value = pixels[row * width + col];
        scanlines.push_back(static_cast<uint8_t>(value >> 8));
        scanlines.push_back(static_cast<uint8_t>(value));
      }
    }

    constexpr std::array<uint8_t, 8> signature{137, 80, 78, 71, 13, 10, 26, 10};
    Bytes header;
    append_be32(header, width);
    append_be32(header, height);
    // 16-bit grayscale, standard compression and filter methods, no interlace.
    header.insert(header.end(), {16, 0, 0, 0, 0});
    Bytes gamma;
    append_be32(gamma, 100000);  // Linear samples.

    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(signature.data()), signature.size());
    write_png_chunk(out, "IHDR", header);
    write_png_chunk(out, "gAMA", gamma);
    write_png_chunk(out, "IDAT", stored_zlib(scanlines));
    write_png_chunk(out, "IEND", {});
    out.close();
    if (!out)
      throw std::runtime_error("Cannot write " + path.string());
  }
}
