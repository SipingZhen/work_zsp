#include "robot_backend.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <charconv>
#include <csignal>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using namespace n2_depth;

const auto project = std::filesystem::path(N2_PROJECT_ROOT);
constexpr int default_inference_frames = 2;
constexpr int default_camera_fps = 60;
volatile std::sig_atomic_t interrupted = 0;

void on_signal(int) { interrupted = 1; }

struct Options {
    std::optional<std::filesystem::path> model;
    int threads = 2;
    int camera_fps = default_camera_fps;
    int inference_frames = default_inference_frames;
    bool check = false;
#ifdef N2_HIM_X86
    bool live = false;
#endif
    bool help = false;
};

int positive_integer(std::string_view value, std::string_view flag) {
    int integer = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), integer);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || integer < 1) {
        throw std::invalid_argument(std::string(flag) + " requires a positive integer");
    }
    return integer;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            options.help = true;
        } else if (flag == "--check") {
            options.check = true;
#ifdef N2_HIM_X86
        } else if (flag == "--live") {
            options.live = true;
#endif
        } else if (flag == "--model" || flag == "--threads" || flag == "--camera-fps" ||
                   flag == "--inference-frames") {
            if (++i == argc) {
                throw std::invalid_argument(std::string(flag) + " requires a value");
            }
            const std::string_view value = argv[i];
            if (flag == "--model") {
                options.model = value;
            } else if (flag == "--threads") {
                options.threads = positive_integer(value, flag);
            } else if (flag == "--camera-fps") {
                options.camera_fps = positive_integer(value, flag);
            } else {
                options.inference_frames = positive_integer(value, flag);
                if (options.inference_frames > 5) {
                    throw std::invalid_argument("--inference-frames must be between 1 and 5");
                }
            }
        } else {
            throw std::invalid_argument("Unknown option: " + std::string(flag));
        }
    }
#ifdef N2_HIM_X86
    if (options.check && options.live) throw std::invalid_argument("Choose --check or --live");
    options.check = !options.live;
#endif
    return options;
}

std::filesystem::path depth_model_path(const Options& options) {
    if (options.model) {
        return *options.model;
    }
    const auto config_path = project / "config/deploy.yaml";
    const auto config = YAML::LoadFile(config_path.string());
    const auto model = config["depth_model"];
    if (!model || !model.IsScalar() || model.Scalar().empty()) {
        throw std::runtime_error("Set depth_model to a non-empty path in " + config_path.string());
    }
    return project / model.Scalar();
}

void print_target(int sample, const Joints& target) {
    std::cout << "Sample " << sample << " targets:";
    for (const float position : target) {
        std::cout << ' ' << std::setprecision(9) << position;
    }
    std::cout << '\n';
}

void check_policy(PolicyRunner& runner, PolicyKind kind, const std::filesystem::path& model,
                  RealSenseDepth* camera = nullptr) {
    runner.select(kind);
    std::cout << "Checking " << model.string() << '\n';
    const auto sample_period = runner.decimation() * motor_period;
    const auto budget = runner.inference_frames() * motor_period;
    std::array<double, 100> times{};
    bool valid_camera_depth = false;
    auto next = Clock::now();
    for (std::size_t i = 0; i < times.size(); ++i) {
        if (interrupted) {
            return;
        }
        Observation sample{};
        sample.positions = runner.stand_positions();
        sample.orientation = {0.03, -0.05, 0.1, 1.0};
        sample.angular_velocity = {0.1, 0.02, -0.11};
        sample.command = runner.command(0.25, 0.1);
        for (std::size_t j = 0; j < joint_count; ++j) {
            sample.positions[j] += 0.001f * (static_cast<int>(j % 3) - 1) * static_cast<float>(1 + i % 10);
            sample.velocities[j] = 0.01f * static_cast<float>(j);
        }
        for (std::size_t j = 0; j < sample.depth.size(); ++j) {
            sample.depth[j] = 0.8f + 0.01f * static_cast<float>(i % 10) +
                              0.001f * static_cast<float>(j % depth_width);
        }
        std::this_thread::sleep_until(next);
        if (camera) {
            auto frame = camera->latest_frame();
            if (!frame) throw std::runtime_error("RealSense frame missing during inference check");
            sample.depth = *frame;
            valid_camera_depth |= std::any_of(frame->begin(), frame->end(),
                                              [](float metres) { return metres > 0; });
        }
        const auto start = Clock::now();
        Joints target;
        if (runner.inference_frames() == 1) {
            target = runner.run(sample);
        } else {
            runner.submit(sample);
            auto received = runner.poll();
            while (!received) {
                if (interrupted) {
                    return;
                }
                if (Clock::now() - start > std::chrono::seconds(1)) {
                    throw std::runtime_error("Timed out waiting for offline inference");
                }
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                received = runner.poll();
            }
            target = *received;
        }
        times[i] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        next = std::max(next + sample_period, Clock::now());
        if (i == 0 || i + 1 == times.size()) {
            print_target(i, target);
        }
    }
    if (camera && !valid_camera_depth) {
        throw std::runtime_error("No positive depth in the policy camera view");
    }
    const double budget_ms = budget.count();
    const auto over = std::count_if(times.begin(), times.end(), [budget_ms](double ms) { return ms > budget_ms; });
    std::sort(times.begin(), times.end());
    std::cout << std::fixed << std::setprecision(2) << "Mode " << runner.inference_frames()
              << ", 100 valid samples, ready P50 " << (times[49] + times[50]) / 2 << " ms, P99 "
              << times[98] << " ms, >" << budget_ms << " ms " << over << '/' << times.size() << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse_options(argc, argv);
        if (options.help) {
            std::cout << "Usage: n2_depth_deploy [--check] [--model PATH] [--camera-fps "
                      << default_camera_fps << "] [--threads 2] [--inference-frames 1..5]\n"
                      << "Set the default depth model in config/deploy.yaml.\n"
                      << "Mode 1 runs synchronously. Modes 2–5 use an inference thread. Default: "
                      << default_inference_frames << ".\n";
#ifdef N2_HIM_X86
            std::cout << "HIM x86: default --check uses the camera and synthetic joint data. "
                         "--live initializes EtherCAT and enables joint output.\n";
#endif
            return 0;
        }
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        const auto depth_model = depth_model_path(options);
        const auto leg_model = project / "policy/policy_user.onnx";
        PolicyRunner runner(depth_model, leg_model, project / "config/ning_walk.yaml", options.threads,
                            options.inference_frames);
        if (options.check) {
            check_backend();
            std::cout << "ONNX Runtime " << OrtGetApiBase()->GetVersionString() << '\n';
            std::cout << "RealSense devices: " << rs2::context{}.query_devices().size() << '\n';
            std::unique_ptr<RealSenseDepth> check_camera;
#ifdef N2_HIM_X86
            check_camera = std::make_unique<RealSenseDepth>(runner.policy().camera(), options.camera_fps);
            const auto timeout = Clock::now() + std::chrono::seconds(5);
            while (!check_camera->latest_frame() && Clock::now() < timeout && !interrupted) {
                std::this_thread::sleep_for(motor_period);
            }
            const auto start_count = check_camera->frames_received();
            const auto start = Clock::now();
#endif
            check_policy(runner, PolicyKind::depth, depth_model, check_camera.get());
            if (!interrupted) {
                check_policy(runner, PolicyKind::legs, leg_model);
            }
#ifdef N2_HIM_X86
            const auto count = check_camera->frames_received() - start_count;
            std::cout << "Depth stream: " << count << " frames, "
                      << count / std::chrono::duration<double>(Clock::now() - start).count()
                      << " FPS at 640x480 Z16\n";
            if (!interrupted) check_him_replay(runner, *check_camera);
#endif
            return interrupted ? 130 : 0;
        }

        std::cout << "Depth model: " << depth_model.string() << std::endl;
        std::unique_ptr<RealSenseDepth> camera;
        try {
            camera = std::make_unique<RealSenseDepth>(runner.policy().camera(), options.camera_fps);
        } catch (const std::exception& error) {
            std::cerr << "Depth policy unavailable: " << error.what() << '\n';
        }
        if (interrupted) return 130;
        UserController controller(runner, camera.get());
        run_robot(controller, interrupted);
    } catch (const std::exception& error) {
        std::cerr << "n2_depth_deploy: " << error.what() << '\n';
        return 1;
    }
}
