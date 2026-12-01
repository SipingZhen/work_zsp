#include "controller_check.h"
#include "robot_backend.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <charconv>
#include <csignal>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace
{

  using namespace n2_depth;

  const auto project = std::filesystem::path(N2_PROJECT_ROOT);
  const auto sdk = std::filesystem::path(N2_DEPLOY_SDK_ROOT);
  constexpr int defaultInferenceFrames = 2;
  constexpr int defaultCameraFps = 60;
  volatile std::sig_atomic_t interrupted = 0;

  void onSignal(int)
  {
    interrupted = 1;
  }

  struct Options
  {
    std::optional<std::filesystem::path> model;
    int threads = 2;
    int cameraFps = defaultCameraFps;
    int inferenceFrames = defaultInferenceFrames;
    bool check = false;
#ifdef N2_HIM_X86
    bool live = false;
#endif
    bool help = false;
  };

  int positiveInteger(std::string_view value, std::string_view flag)
  {
    int integer = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), integer);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || integer < 1)
    {
      throw std::invalid_argument(std::string(flag) + " requires a positive integer");
    }
    return integer;
  }

  Options parseOptions(int argc, char** argv)
  {
    Options options;
    for (int i = 1; i < argc; ++i)
    {
      const std::string_view flag = argv[i];
      if (flag == "--help" || flag == "-h")
      {
        options.help = true;
      }
      else if (flag == "--check")
      {
        options.check = true;
      }
#ifdef N2_HIM_X86
      else if (flag == "--live")
      {
        options.live = true;
      }
#endif
      else if (flag == "--model" || flag == "--threads" || flag == "--camera-fps" ||
               flag == "--inference-frames")
      {
        if (++i == argc)
        {
          throw std::invalid_argument(std::string(flag) + " requires a value");
        }
        const std::string_view value = argv[i];
        if (flag == "--model")
        {
          options.model = value;
        }
        else if (flag == "--threads")
        {
          options.threads = positiveInteger(value, flag);
        }
        else if (flag == "--camera-fps")
        {
          options.cameraFps = positiveInteger(value, flag);
        }
        else
        {
          options.inferenceFrames = positiveInteger(value, flag);
          if (options.inferenceFrames > 5)
          {
            throw std::invalid_argument("--inference-frames must be between 1 and 5");
          }
        }
      }
      else
      {
        throw std::invalid_argument("Unknown option: " + std::string(flag));
      }
    }
#ifdef N2_HIM_X86
    if (options.check && options.live)
      throw std::invalid_argument("Choose --check or --live");
    options.check = !options.live;
#endif
    return options;
  }

  std::filesystem::path depthModelPath(const Options& options)
  {
    if (options.model)
    {
      return *options.model;
    }
    const auto config_path = sdk / "config/deploy.yaml";
    const auto config = YAML::LoadFile(config_path.string());
    const auto model = config["depth_model"];
    if (!model || !model.IsScalar() || model.Scalar().empty())
    {
      throw std::runtime_error("Set depth_model to a non-empty path in " + config_path.string());
    }
    const std::filesystem::path model_path(model.Scalar());
    const auto first = std::find_if(model_path.begin(), model_path.end(),
                                    [](const auto& part) { return part != "."; });
    return (first != model_path.end() && *first == "policy" ? sdk : project) / model_path;
  }

  std::unique_ptr<RealSenseDepth> openCamera(PolicyRunner& runner, const std::filesystem::path& model, int fps)
  {
    std::cout << "Depth model: " << model.string() << std::endl;
    try
    {
#ifdef N2_DEPTH_CAPTURE_SERVER
      return std::make_unique<RealSenseDepth>(runner.policy().camera(), fps, &runner.policy().captureMetadata());
#else
      return std::make_unique<RealSenseDepth>(runner.policy().camera(), fps);
#endif
    }
    catch (const std::exception& error)
    {
      std::cerr << "Depth policy unavailable: " << error.what() << '\n';
      return nullptr;
    }
  }

} // namespace

#ifdef N2_HIM_X86
n2_depth::LiveController::LiveController(const std::filesystem::path& depth_model,
                                         const std::filesystem::path& leg_model,
                                         const std::filesystem::path& leg_config, int threads,
                                         int inference_frames, int camera_fps)
    : runner(depth_model, leg_model, leg_config, threads, inference_frames),
      camera(openCamera(runner, depth_model, camera_fps)), controller(runner, camera.get())
{
}
#endif

int main(int argc, char** argv)
{
  try
  {
#ifdef N2_HIM_X86
    if (argc == 2 && std::string_view(argv[1]) == "--ethercat-interface")
    {
      std::cout << configuredHimInterface() << '\n';
      return 0;
    }
#endif
    auto options = parseOptions(argc, argv);
    if (options.help)
    {
      std::cout << "Usage: n2_depth_deploy [--check] [--model PATH] [--camera-fps " << defaultCameraFps
                << "] [--threads 2] [--inference-frames 1..5]\n"
                << "Set the default depth model in noetix_sdk_release/config/deploy.yaml.\n"
                << "Mode 1 runs synchronously. Modes 2–5 use an inference thread. Default: "
                << defaultInferenceFrames << ".\n";
#ifdef N2_HIM_X86
      std::cout << "HIM x86: default --check uses the camera and synthetic joint data. "
                   "--live initializes EtherCAT and enables joint output.\n";
#endif
      return 0;
    }
    const auto leg_model = sdk / "policy/policy_user.onnx";
    const auto leg_config = sdk / "config/ning_walk.yaml";
#ifdef N2_HIM_X86
    if (options.live)
    {
      if (options.model)
      {
        options.model = std::filesystem::absolute(*options.model);
      }
      runHimRobot([&]
      {
        return std::make_unique<LiveController>(depthModelPath(options), leg_model, leg_config,
                                                options.threads, options.inferenceFrames, options.cameraFps);
      });
      return 0;
    }
#endif
    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);
    const auto depth_model = depthModelPath(options);
    PolicyRunner runner(depth_model, leg_model, leg_config, options.threads, options.inferenceFrames);
    if (options.check)
    {
      checkDeployment(runner, depth_model, leg_model, options.cameraFps, interrupted);
      return interrupted ? 130 : 0;
    }

#ifndef N2_HIM_X86
    auto camera = openCamera(runner, depth_model, options.cameraFps);
    if (interrupted)
      return 130;
    UserController controller(runner, camera.get());
    runRobot(controller, interrupted);
#endif
  }
  catch (const std::exception& error)
  {
    std::cerr << "n2_depth_deploy: " << error.what() << '\n';
    return 1;
  }
}
