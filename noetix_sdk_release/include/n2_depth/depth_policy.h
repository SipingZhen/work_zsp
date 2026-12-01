#pragma once

#include "policy_observation.h"
#ifdef N2_DEPTH_CAPTURE_SERVER
#include "capture_metadata.h"
#endif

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

namespace n2_depth
{

  using Clock = std::chrono::steady_clock;
  inline constexpr auto motor_period = std::chrono::milliseconds(2);
  struct CameraIntrinsics
  {
    double fx, fy, cx, cy;
  };

  class DepthPolicy
  {
  public:
    DepthPolicy(const std::filesystem::path& model, int threads);
    void reset();
    Joints step(const Observation& input);

    const Joints& standPositions() const
    {
      return stand_positions_;
    }
    const Joints& stiffness() const
    {
      return stiffness_;
    }
    const Joints& damping() const
    {
      return damping_;
    }
    const CameraIntrinsics& camera() const
    {
      return camera_;
    }
#ifdef N2_DEPTH_CAPTURE_SERVER
    const CaptureMetadata& captureMetadata() const { return capture_metadata_; }
#endif
    std::array<float, 3> command(double forward, double yaw) const;
    int decimation() const
    {
      return decimation_;
    }

  private:
    Ort::Env environment_{ORT_LOGGING_LEVEL_WARNING, "n2_depth"};
    Ort::Session session_;
    DepthObservationConfig observation_config_{};
    Joints action_scale_{};
    Joints stand_positions_{}, stiffness_{}, damping_{}, last_action_{};
    CameraIntrinsics camera_{};
#ifdef N2_DEPTH_CAPTURE_SERVER
    CaptureMetadata capture_metadata_{};
#endif
    int decimation_{};
    bool first_step_ = true;
    std::array<float, history_steps * proprio_size> proprio_{};
    std::array<float, depth_history_steps * depth_image_size> depth_{};
    std::array<float, history_steps * depth_image_size> sampled_depth_{};
    std::array<float, velocity_history_steps * 3> velocities_{};
  };

  enum class PolicyKind
  {
    depth,
    legs
  };
  class LowerBodyPolicy;

  class PolicyRunner
  {
  public:
    PolicyRunner(const std::filesystem::path& depth_model, const std::filesystem::path& leg_model,
                 const std::filesystem::path& leg_config, int threads, int inferenceFrames);
    ~PolicyRunner();

    const DepthPolicy& policy() const
    {
      return policy_;
    }
    PolicyKind active() const
    {
      return active_;
    }
    int inferenceFrames() const
    {
      return inference_frames_;
    }
    const Joints& standPositions() const;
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
    void workerLoop();

    struct Request
    {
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

} // namespace n2_depth
