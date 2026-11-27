#pragma once

#include <onnxruntime_cxx_api.h>

#include <array>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

namespace n2_depth {

using Clock = std::chrono::steady_clock;
inline constexpr auto motor_period = std::chrono::milliseconds(2);
inline constexpr std::size_t joint_count = 18;
inline constexpr int depth_width = 24;
inline constexpr int depth_height = 16;
using Joints = std::array<float, joint_count>;
using DepthImage = std::array<float, depth_width * depth_height>;

struct CameraIntrinsics {
    double fx, fy, cx, cy;
};

struct Observation {
    Joints positions;
    Joints velocities;
    std::array<double, 4> orientation;
    std::array<double, 3> angular_velocity;
    std::array<float, 3> command;
    DepthImage depth;
    double elapsed = 0;
};

std::array<float, 3> projected_gravity(const std::array<double, 4>& quaternion);

class DepthPolicy {
public:
    DepthPolicy(const std::filesystem::path& model, int threads);
    void reset();
    Joints step(const Observation& input);

    const Joints& stand_positions() const { return stand_positions_; }
    const Joints& stiffness() const { return stiffness_; }
    const Joints& damping() const { return damping_; }
    const CameraIntrinsics& camera() const { return camera_; }
    std::array<float, 3> command(double forward, double yaw) const;
    int decimation() const { return decimation_; }

private:
    static constexpr std::size_t proprio_size = 63;
    using Proprio = std::array<float, proprio_size>;

    Ort::Env environment_{ORT_LOGGING_LEVEL_WARNING, "n2_depth"};
    Ort::Session session_;
    std::array<std::size_t, joint_count> sdk_index_{};
    Joints default_positions_{}, default_velocities_{}, action_scale_{};
    Joints stand_positions_{}, stiffness_{}, damping_{}, last_action_{};
    CameraIntrinsics camera_{};
    float angular_velocity_scale_{}, joint_velocity_scale_{};
    std::array<std::array<float, 2>, 3> command_ranges_{};
    int decimation_{};
    bool first_step_ = true;
    std::array<Proprio, 5> proprio_{};
    std::array<DepthImage, 13> depth_{};
    std::array<DepthImage, 5> sampled_depth_{};
    std::array<std::array<float, 3>, 4> velocities_{};
};

enum class PolicyKind { depth, legs };
class LowerBodyPolicy;

class PolicyRunner {
public:
    PolicyRunner(const std::filesystem::path& depth_model, const std::filesystem::path& leg_model,
                 const std::filesystem::path& leg_config, int threads, int inference_frames);
    ~PolicyRunner();

    const DepthPolicy& policy() const { return policy_; }
    PolicyKind active() const { return active_; }
    int inference_frames() const { return inference_frames_; }
    const Joints& stand_positions() const;
    const Joints& stiffness() const;
    const Joints& damping() const;
    std::array<float, 3> command(double forward, double yaw) const;
    int decimation() const;
    void select(PolicyKind kind);
    void reset();
    Joints run(const Observation& input);
    void submit(const Observation& input);
    std::optional<Joints> poll();

private:
    Joints step(PolicyKind kind, const Observation& input, bool reset);
    void worker_loop();

    struct Request {
        Observation input;
        PolicyKind kind;
        std::size_t generation;
        bool reset;
    };

    DepthPolicy policy_;
    std::unique_ptr<LowerBodyPolicy> legs_;
    PolicyKind active_ = PolicyKind::depth;
    int inference_frames_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::optional<Request> request_;
    std::optional<Joints> result_;
    std::exception_ptr error_;
    std::size_t generation_ = 0;
    bool pending_ = false;
    bool reset_next_ = true;
    bool stopping_ = false;
    std::thread worker_;
};

}  // namespace n2_depth
