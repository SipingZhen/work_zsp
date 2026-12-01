#include "depth_policy.h"
#include "lower_body_policy.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace n2_depth
{
  namespace
  {

    constexpr std::array<std::string_view, 9> joints_per_side = {
        "arm_shoulder_pitch", "arm_shoulder_roll", "arm_shoulder_yaw", "arm_elbow", "leg_hip_yaw",
        "leg_hip_roll",       "leg_hip_pitch",     "leg_knee",         "leg_ankle",
    };
    constexpr std::array<const char*, 3> input_names = {"proprio", "depth_m", "velocity_history"};
    constexpr std::array<const char*, 2> output_names = {"actions", "velocity"};
    constexpr std::array<int64_t, 3> proprio_shape = {1, history_steps, proprio_size};
    constexpr std::array<int64_t, 4> depth_shape = {1, history_steps, depth_height, depth_width};
    constexpr std::array<int64_t, 3> velocity_shape = {1, velocity_history_steps, 3};
    constexpr std::array<int64_t, 2> action_shape = {1, joint_count};
    constexpr std::array<int64_t, 2> estimated_velocity_shape = {1, 3};

    Ort::SessionOptions sessionOptions(int threads)
    {
      Ort::SessionOptions options;
      options.SetIntraOpNumThreads(threads);
      return options;
    }

    template <std::size_t N> bool matches(const Ort::TypeInfo& type, const std::array<int64_t, N>& shape)
    {
      const auto tensor = type.GetTensorTypeAndShapeInfo();
      const auto actual = tensor.GetShape();
      return tensor.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
             std::equal(actual.begin(), actual.end(), shape.begin(), shape.end());
    }

    template <typename Range> bool allFinite(const Range& values)
    {
      return std::all_of(values.begin(), values.end(), [](auto x) { return std::isfinite(x); });
    }

    template <std::size_t N> std::array<float, N> number_array(const nlohmann::json& value)
    {
      if (!value.is_array() || value.size() != N)
      {
        throw std::runtime_error("Invalid array size in depth model metadata");
      }
      auto result = value.get<std::array<float, N>>();
      if (!allFinite(result))
      {
        throw std::runtime_error("Nonfinite array in depth model metadata");
      }
      return result;
    }

  } // namespace

  DepthPolicy::DepthPolicy(const std::filesystem::path& model, int threads)
      : session_(environment_, model.c_str(), sessionOptions(threads))
  {
    Ort::AllocatorWithDefaultOptions allocator;
    const auto metadata =
        session_.GetModelMetadata().LookupCustomMetadataMapAllocated("ame_n2_depth", allocator);
    if (!metadata || session_.GetInputCount() != input_names.size() || session_.GetOutputCount() < 2)
    {
      throw std::runtime_error("Expected an N2 depth ONNX with ame_n2_depth metadata");
    }
    const auto config = nlohmann::json::parse(metadata.get());
    for (std::size_t i = 0; i < input_names.size(); ++i)
    {
      if (std::string_view(session_.GetInputNameAllocated(i, allocator).get()) != input_names[i])
      {
        throw std::runtime_error("Unexpected depth model input name");
      }
    }
    for (std::size_t i = 0; i < output_names.size(); ++i)
    {
      if (std::string_view(session_.GetOutputNameAllocated(i, allocator).get()) != output_names[i])
      {
        throw std::runtime_error("Unexpected depth model output name");
      }
    }
    if (!matches(session_.GetInputTypeInfo(0), proprio_shape) ||
        !matches(session_.GetInputTypeInfo(1), depth_shape) ||
        !matches(session_.GetInputTypeInfo(2), velocity_shape) ||
        !matches(session_.GetOutputTypeInfo(0), action_shape) ||
        !matches(session_.GetOutputTypeInfo(1), estimated_velocity_shape) ||
        config.at("depth_history").at("frame_stride") != depth_stride)
    {
      throw std::runtime_error("Unexpected tensor shape or depth history stride");
    }

    const auto names = config.at("joint_names").get<std::vector<std::string>>();
    if (names.size() != joint_count)
    {
      throw std::runtime_error("Expected 18 model joints");
    }
    for (std::size_t sdk = 0; sdk < joint_count; ++sdk)
    {
      const std::string name = (sdk < joints_per_side.size() ? "L_" : "R_") +
                               std::string(joints_per_side[sdk % joints_per_side.size()]) + "_joint";
      const auto model_joint = std::find(names.begin(), names.end(), name);
      if (model_joint == names.end())
      {
        throw std::runtime_error("Missing model joint: " + name);
      }
      observation_config_.sdk_index[model_joint - names.begin()] = sdk;
#ifdef N2_DEPTH_CAPTURE_SERVER
      capture_metadata_.joint_names[sdk] = name;
#endif
    }
    observation_config_.default_positions = number_array<joint_count>(config.at("default_joint_pos"));
    observation_config_.default_velocities = number_array<joint_count>(config.at("default_joint_vel"));
    action_scale_ = number_array<joint_count>(config.at("action_scale"));
    const auto kp = number_array<joint_count>(config.at("actuators").at("stiffness"));
    const auto kd = number_array<joint_count>(config.at("actuators").at("damping"));
    for (std::size_t i = 0; i < joint_count; ++i)
    {
      stand_positions_[observation_config_.sdk_index[i]] = observation_config_.default_positions[i];
      stiffness_[observation_config_.sdk_index[i]] = kp[i];
      damping_[observation_config_.sdk_index[i]] = kd[i];
    }
    const auto& scales = config.at("observation_scales");
    observation_config_.angular_velocity_scale = scales.at("base_ang_vel").get<float>();
    observation_config_.joint_velocity_scale = scales.at("joint_vel").get<float>();
    const auto& ranges = config.at("command_ranges");
    for (std::size_t i = 0; i < observation_config_.command_ranges.size(); ++i)
    {
      constexpr std::array<const char*, 3> axes = {"lin_vel_x", "lin_vel_y", "ang_vel_z"};
      observation_config_.command_ranges[i] = number_array<2>(ranges.at(axes[i]));
      if (observation_config_.command_ranges[i][0] > observation_config_.command_ranges[i][1])
      {
        throw std::runtime_error("Invalid command range");
      }
    }
    const auto& camera = config.at("camera");
    const auto& matrix = camera.at("intrinsic_matrix");
    camera_ = {matrix.at(0).at(0), matrix.at(1).at(1), matrix.at(0).at(2), matrix.at(1).at(2)};
#ifdef N2_DEPTH_CAPTURE_SERVER
    if (camera.contains("position_base") && camera.contains("quaternion_wxyz"))
    {
      capture_metadata_.mount = CameraMount{camera.at("position_base").get<std::array<double, 3>>(),
                                           camera.at("quaternion_wxyz").get<std::array<double, 4>>()};
    }
#endif
    if (camera.at("width") != depth_width || camera.at("height") != depth_height ||
        !allFinite(std::array<double, 4>{camera_.fx, camera_.fy, camera_.cx, camera_.cy}) ||
        camera_.fx <= 0 || camera_.fy <= 0)
    {
      throw std::runtime_error("Invalid depth camera intrinsics");
    }
    const auto period = std::chrono::duration<double>(config.at("control_dt").get<double>());
    const double motor_ticks = period / motor_period;
    if (!std::isfinite(motor_ticks) || std::abs(motor_ticks - 10) > 1e-4)
    {
      throw std::runtime_error("Expected a 20 ms N2 depth policy period");
    }
    decimation_ = static_cast<int>(std::lround(motor_ticks));
  }

  std::array<float, 3> DepthPolicy::command(double forward, double yaw) const
  {
    return {static_cast<float>(forward) * observation_config_.command_ranges[0][1], 0,
            static_cast<float>(yaw) * observation_config_.command_ranges[2][1]};
  }

  void DepthPolicy::reset()
  {
    first_step_ = true;
    last_action_.fill(0);
    velocities_.fill({});
  }

  Joints DepthPolicy::step(const Observation& input)
  {
    buildDepthObservation(input, observation_config_, last_action_, first_step_, proprio_.data(),
                          depth_.data(), sampled_depth_.data());
    first_step_ = false;

    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<Ort::Value, 3> inputs = {
        Ort::Value::CreateTensor<float>(memory, proprio_.data(), proprio_.size(),
                                        proprio_shape.data(), proprio_shape.size()),
        Ort::Value::CreateTensor<float>(memory, sampled_depth_.data(), sampled_depth_.size(), depth_shape.data(),
                                        depth_shape.size()),
        Ort::Value::CreateTensor<float>(memory, velocities_.data(), velocities_.size(),
                                        velocity_shape.data(), velocity_shape.size()),
    };
    const auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(),
                                      inputs.size(), output_names.data(), output_names.size());
    std::copy_n(outputs[0].GetTensorData<float>(), joint_count, last_action_.begin());
    const auto* velocity = outputs[1].GetTensorData<float>();
    updateVelocityHistory(velocities_.data(), velocity);
    if (!allFinite(last_action_) || !std::all_of(velocity, velocity + 3,
                                               [](float value) { return std::isfinite(value); }))
    {
      throw std::runtime_error("Nonfinite policy output");
    }
    Joints target{};
    for (std::size_t i = 0; i < joint_count; ++i)
    {
      target[observation_config_.sdk_index[i]] = observation_config_.default_positions[i] + action_scale_[i] * last_action_[i];
    }
    if (!allFinite(target))
    {
      throw std::runtime_error("Nonfinite joint target");
    }
    return target;
  }

  PolicyRunner::PolicyRunner(const std::filesystem::path& depth_model, const std::filesystem::path& leg_model,
                             const std::filesystem::path& leg_config, int threads, int inferenceFrames)
      : policy_(depth_model, threads),
        legs_(std::make_unique<LowerBodyPolicy>(leg_model, leg_config, threads)),
        inference_frames_(inferenceFrames)
  {
    if (inference_frames_ > legs_->decimation())
    {
      throw std::runtime_error("Inference delay exceeds the lower-body policy period");
    }
    if (inference_frames_ > 1)
    {
      Observation warmup{};
      warmup.positions = policy_.standPositions();
      warmup.orientation[3] = 1;
      warmup.depth.fill(1);
      policy_.step(warmup);
      warmup.positions = legs_->standPositions();
      legs_->step(warmup);
      worker_ = std::thread(&PolicyRunner::workerLoop, this);
    }
  }

  PolicyRunner::~PolicyRunner()
  {
    if (worker_.joinable())
    {
      {
        std::lock_guard lock(mutex_);
        stopping_ = true;
      }
      wake_.notify_one();
      worker_.join();
    }
  }

  const Joints& PolicyRunner::standPositions() const
  {
    return active_ == PolicyKind::depth ? policy_.standPositions() : legs_->standPositions();
  }

  const Joints& PolicyRunner::stiffness() const
  {
    return active_ == PolicyKind::depth ? policy_.stiffness() : legs_->stiffness();
  }

  const Joints& PolicyRunner::damping() const
  {
    return active_ == PolicyKind::depth ? policy_.damping() : legs_->damping();
  }

  std::array<float, 3> PolicyRunner::command(double forward, double yaw) const
  {
    return active_ == PolicyKind::depth ? policy_.command(forward, yaw) : legs_->command(forward, yaw);
  }

  int PolicyRunner::decimation() const
  {
    return active_ == PolicyKind::depth ? policy_.decimation() : legs_->decimation();
  }

  void PolicyRunner::select(PolicyKind kind)
  {
    active_ = kind;
    reset();
  }

  void PolicyRunner::reset()
  {
    std::lock_guard lock(mutex_);
    ++generation_;
    request_.reset();
    result_.reset();
    error_ = nullptr;
    pending_ = false;
    reset_next_ = true;
  }

  Joints PolicyRunner::run(const Observation& input)
  {
    return step(active_, input, std::exchange(reset_next_, false));
  }

  Joints PolicyRunner::step(PolicyKind kind, const Observation& input, bool reset)
  {
    if (kind == PolicyKind::depth)
    {
      if (reset)
      {
        policy_.reset();
      }
      return policy_.step(input);
    }
    if (reset)
    {
      legs_->reset();
    }
    return legs_->step(input);
  }

  void PolicyRunner::submit(const Observation& input)
  {
    {
      std::lock_guard lock(mutex_);
      if (pending_)
      {
        throw std::runtime_error("Policy inference did not finish within one policy period");
      }
      request_ = Request{input, active_, generation_, reset_next_};
      reset_next_ = false;
      pending_ = true;
    }
    wake_.notify_one();
  }

  std::optional<Joints> PolicyRunner::poll()
  {
    std::lock_guard lock(mutex_);
    if (!result_ && !error_)
    {
      return std::nullopt;
    }
    pending_ = false;
    auto result = std::exchange(result_, std::nullopt);
    auto error = std::exchange(error_, nullptr);
    if (error)
    {
      std::rethrow_exception(error);
    }
    return result;
  }

  void PolicyRunner::workerLoop()
  {
    while (true)
    {
      std::unique_lock lock(mutex_);
      wake_.wait(lock, [this] { return stopping_ || request_.has_value(); });
      if (stopping_)
      {
        return;
      }
      const auto request = *request_;
      request_.reset();
      lock.unlock();

      std::optional<Joints> result;
      std::exception_ptr error;
      try
      {
        result = step(request.kind, request.input, request.reset);
      }
      catch (...)
      {
        error = std::current_exception();
      }
      lock.lock();
      if (request.generation == generation_)
      {
        result_ = result;
        error_ = error;
      }
    }
  }

} // namespace n2_depth
