#include "realsense_depth.h"

#include <librealsense2/rsutil.h>

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace n2_depth {

RealSenseDepth::RealSenseDepth(const CameraIntrinsics& intrinsics, int fps) {
    if (context_.query_devices().size() == 0) {
        throw std::runtime_error("No RealSense camera connected");
    }
    rs2::config config;
    config.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, fps);
    const auto profile = pipeline_.start(config);
    try {
        const auto source = profile.get_stream(RS2_STREAM_DEPTH)
                                .as<rs2::video_stream_profile>().get_intrinsics();
        bool any_valid = false;
        for (int row = 0; row < depth_height; ++row) {
            for (int col = 0; col < depth_width; ++col) {
                const float ray[] = {static_cast<float>((col + 0.5 - intrinsics.cx) / intrinsics.fx),
                                     static_cast<float>((row + 0.5 - intrinsics.cy) / intrinsics.fy), 1};
                float pixel[2];
                rs2_project_point_to_pixel(pixel, &source, ray);
                const float x = std::floor(pixel[0] + 0.5f);
                const float y = std::floor(pixel[1] + 0.5f);
                const bool valid = x >= 0 && x < source.width && y >= 0 && y < source.height;
                pixels_[row * depth_width + col] = valid
                    ? std::array<int, 2>{static_cast<int>(x), static_cast<int>(y)}
                    : std::array<int, 2>{-1, -1};
                any_valid |= valid;
            }
        }
        if (!any_valid) {
            throw std::runtime_error("RealSense intrinsics do not cover the policy camera");
        }
        thread_ = std::thread(&RealSenseDepth::capture, this);
    } catch (...) {
        pipeline_.stop();
        throw;
    }
}

RealSenseDepth::~RealSenseDepth() {
    stopping_ = true;
    thread_.join();
    try {
        pipeline_.stop();
    } catch (const rs2::error& error) {
        std::cerr << "RealSense stop: " << error.what() << '\n';
    }
}

void RealSenseDepth::capture() {
    try {
        while (!stopping_) {
            rs2::frameset frames;
            if (!pipeline_.try_wait_for_frames(&frames, 100)) {
                continue;
            }
            const auto depth = frames.get_depth_frame();
            if (!depth) {
                continue;
            }
            const auto* raw = static_cast<const uint16_t*>(depth.get_data());
            const std::size_t stride = depth.get_stride_in_bytes() / sizeof(uint16_t);
            const float units = depth.get_units();
            DepthImage image{};
            for (std::size_t i = 0; i < image.size(); ++i) {
                const auto [x, y] = pixels_[i];
                if (x >= 0) {
                    image[i] = raw[y * stride + x] * units;
                }
            }
            std::lock_guard lock(mutex_);
            latest_ = image;
            timestamp_ = Clock::now();
        }
    } catch (const std::exception& error) {
        {
            std::lock_guard lock(mutex_);
            latest_.reset();
        }
        std::cerr << "RealSense capture: " << error.what() << '\n';
    }
}

std::optional<DepthImage> RealSenseDepth::latest_frame() {
    std::lock_guard lock(mutex_);
    if (Clock::now() - timestamp_ > std::chrono::milliseconds(200)) {
        return std::nullopt;
    }
    return latest_;
}

}  // namespace n2_depth
