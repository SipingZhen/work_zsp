#include "controller_check.h"
#include "robot_backend.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace n2_depth
{
  namespace
  {

    void printTarget(int sample, const Joints& target)
    {
      std::cout << "Sample " << sample << " targets:";
      for (const float position : target)
      {
        std::cout << ' ' << std::setprecision(9) << position;
      }
      std::cout << '\n';
    }

    void checkPolicy(PolicyRunner& runner, PolicyKind kind, const std::filesystem::path& model,
                     const volatile std::sig_atomic_t& interrupted, RealSenseDepth* camera = nullptr)
    {
      runner.select(kind);
      std::cout << "Checking " << model.string() << '\n';
      const auto sample_period = runner.decimation() * motor_period;
      const auto budget = runner.inferenceFrames() * motor_period;
      std::array<double, 100> times{};
      bool valid_camera_depth = false;
      auto next = Clock::now();
      for (std::size_t i = 0; i < times.size(); ++i)
      {
        if (interrupted)
        {
          return;
        }
        Observation sample{};
        sample.positions = runner.standPositions();
        sample.orientation = {0.03, -0.05, 0.1, 1.0};
        sample.angular_velocity = {0.1, 0.02, -0.11};
        sample.command = runner.command(0.25, 0.1);
        for (std::size_t j = 0; j < joint_count; ++j)
        {
          sample.positions[j] += 0.001f * (static_cast<int>(j % 3) - 1) * static_cast<float>(1 + i % 10);
          sample.velocities[j] = 0.01f * static_cast<float>(j);
        }
        for (std::size_t j = 0; j < sample.depth.size(); ++j)
        {
          sample.depth[j] =
              0.8f + 0.01f * static_cast<float>(i % 10) + 0.001f * static_cast<float>(j % depth_width);
        }
        std::this_thread::sleep_until(next);
        if (camera)
        {
          auto frame = camera->latestFrame();
          if (!frame)
            throw std::runtime_error("RealSense frame missing during inference check");
          sample.depth = *frame;
          valid_camera_depth |=
              std::any_of(frame->begin(), frame->end(), [](float metres) { return metres > 0; });
        }
        const auto start = Clock::now();
        Joints target;
        if (runner.inferenceFrames() == 1)
        {
          target = runner.run(sample);
        }
        else
        {
          runner.submit(sample);
          auto received = runner.poll();
          while (!received)
          {
            if (interrupted)
            {
              return;
            }
            if (Clock::now() - start > std::chrono::seconds(1))
            {
              throw std::runtime_error("Timed out waiting for offline inference");
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            received = runner.poll();
          }
          target = *received;
        }
        times[i] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        next = std::max(next + sample_period, Clock::now());
        if (i == 0 || i + 1 == times.size())
        {
          printTarget(i, target);
        }
      }
      if (camera && !valid_camera_depth)
      {
        throw std::runtime_error("No positive depth in the policy camera view");
      }
      const double budget_ms = budget.count();
      const auto over =
          std::count_if(times.begin(), times.end(), [budget_ms](double ms) { return ms > budget_ms; });
      std::sort(times.begin(), times.end());
      std::cout << std::fixed << std::setprecision(2) << "Mode " << runner.inferenceFrames()
                << ", 100 valid samples, ready P50 " << (times[49] + times[50]) / 2 << " ms, P99 "
                << times[98] << " ms, >" << budget_ms << " ms " << over << '/' << times.size() << '\n';
    }

  } // namespace

  void checkDeployment(PolicyRunner& runner, const std::filesystem::path& depth_model,
                       const std::filesystem::path& leg_model, int cameraFps,
                       const volatile std::sig_atomic_t& interrupted)
  {
    checkBackend();
    std::cout << "ONNX Runtime " << OrtGetApiBase()->GetVersionString() << '\n';
    std::cout << "RealSense devices: " << rs2::context{}.query_devices().size() << '\n';
#ifdef N2_HIM_X86
    RealSenseDepth camera(runner.policy().camera(), cameraFps);
    const auto timeout = Clock::now() + std::chrono::seconds(5);
    while (!camera.latestFrame() && Clock::now() < timeout && !interrupted)
    {
      std::this_thread::sleep_for(motor_period);
    }
    const auto start_count = camera.framesReceived();
    const auto start = Clock::now();
    checkPolicy(runner, PolicyKind::depth, depth_model, interrupted, &camera);
#else
    (void)cameraFps;
    checkPolicy(runner, PolicyKind::depth, depth_model, interrupted);
#endif
    if (!interrupted)
    {
      checkPolicy(runner, PolicyKind::legs, leg_model, interrupted);
    }
#ifdef N2_HIM_X86
    const auto count = camera.framesReceived() - start_count;
    std::cout << "Depth stream: " << count << " frames, "
              << count / std::chrono::duration<double>(Clock::now() - start).count()
              << " FPS at 640x480 Z16\n";
    if (!interrupted)
    {
      checkHimReplay(runner, camera);
    }
#endif
  }

} // namespace n2_depth
