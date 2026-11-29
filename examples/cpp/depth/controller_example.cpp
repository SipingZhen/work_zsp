#include "user_controller.h"

#include <dds/dds.h>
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

void check_policy(PolicyRunner& runner, PolicyKind kind, const std::filesystem::path& model) {
    runner.select(kind);
    std::cout << "Checking " << model.string() << '\n';
    const auto sample_period = runner.decimation() * motor_period;
    const auto budget = runner.inference_frames() * motor_period;
    std::array<double, 100> times{};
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
    const double budget_ms = budget.count();
    const auto over = std::count_if(times.begin(), times.end(), [budget_ms](double ms) { return ms > budget_ms; });
    std::sort(times.begin(), times.end());
    std::cout << std::fixed << std::setprecision(2) << "Mode " << runner.inference_frames()
              << ", 100 valid samples, ready P50 " << (times[49] + times[50]) / 2 << " ms, P99 "
              << times[98] << " ms, >" << budget_ms << " ms " << over << '/' << times.size() << '\n';
}

void check_dds() {
    constexpr dds_domainid_t domain_id = 77;
    constexpr const char* loopback =
        "<CycloneDDS><Domain id=\"77\"><General><Interfaces><NetworkInterface name=\"lo\"/>"
        "</Interfaces><AllowMulticast>false</AllowMulticast></General></Domain></CycloneDDS>";
    const auto domain = dds_create_domain(domain_id, loopback);
    if (domain < 0) {
        throw std::runtime_error("DDS loopback domain creation failed");
    }
    const auto participant = dds_create_participant(domain_id, nullptr, nullptr);
    const auto deleted = dds_delete(domain);
    if (participant < 0 || deleted < 0) {
        throw std::runtime_error("DDS loopback participant check failed");
    }
    std::cout << "DDS loopback participant: OK\n";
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
            return 0;
        }
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        const auto depth_model = depth_model_path(options);
        const auto leg_model = project / "policy/policy_user.onnx";
        PolicyRunner runner(depth_model, leg_model, project / "config/ning_walk.yaml", options.threads,
                            options.inference_frames);
        if (options.check) {
            check_dds();
            std::cout << "ONNX Runtime " << OrtGetApiBase()->GetVersionString() << '\n';
            std::cout << "RealSense devices: " << rs2::context{}.query_devices().size() << '\n';
            check_policy(runner, PolicyKind::depth, depth_model);
            if (!interrupted) {
                check_policy(runner, PolicyKind::legs, leg_model);
            }
            return interrupted ? 130 : 0;
        }

        std::cout << "Depth model: " << depth_model.string() << std::endl;
        const auto dds_config = "file://" + (project / "config/dds.xml").string();
        if (::setenv("CYCLONEDDS_URI", dds_config.c_str(), 0) != 0) {
            throw std::runtime_error("Unable to set CYCLONEDDS_URI");
        }
        std::unique_ptr<RealSenseDepth> camera;
        try {
            camera = std::make_unique<RealSenseDepth>(runner.policy().camera(), options.camera_fps);
        } catch (const std::exception& error) {
            std::cerr << "Depth policy unavailable: " << error.what() << '\n';
        }
        auto& sdk = *noetix::LowController::Instance();
        std::cout << "Waiting for the N2 DDS peer" << std::endl;
        if (!sdk.init()) {
            throw std::runtime_error("LowController initialization failed");
        }
        UserController controller(sdk, runner, camera.get());
        auto deadline = Clock::now();
        while (!interrupted) {
            controller.process();
            deadline = std::max(deadline + motor_period, Clock::now());
            std::this_thread::sleep_until(deadline);
        }
    } catch (const std::exception& error) {
        std::cerr << "n2_depth_deploy: " << error.what() << '\n';
        return 1;
    }
}
