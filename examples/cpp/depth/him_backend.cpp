#include "robot_backend.h"
#include "controllerbase.h"

#include <yaml-cpp/yaml.h>
#include <net/if.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

namespace n2_depth {
namespace {

std::filesystem::path sdk_root() {
    return std::filesystem::path(N2_PROJECT_ROOT) / "noetix_sdk_release";
}

unsigned int check_config() {
    const auto config = YAML::LoadFile((sdk_root() / "config/hwconfig.yaml").string());
    const auto name = config["net_card"].as<std::string>();
    const auto index = if_nametoindex(name.c_str());
    if (!index || config["loop_frequency"].as<int>() != 500) {
        throw std::runtime_error("HIM requires the configured EtherCAT interface and a 500 Hz loop");
    }
    std::cout << "HIM interface " << name << " (index " << index << "), 500 Hz\n";
    return index;
}

bool ethercat_in_use(unsigned int index) {
    std::ifstream sockets("/proc/net/packet");
    std::string line;
    if (!std::getline(sockets, line)) throw std::runtime_error("Cannot inspect active packet sockets");
    while (std::getline(sockets, line)) {
        std::istringstream row(line);
        std::string address, refs, type, protocol;
        unsigned int iface;
        if (!(row >> address >> refs >> type >> protocol >> iface)) {
            throw std::runtime_error("Unexpected /proc/net/packet format");
        }
        if ((iface == index || iface == 0) && std::stoul(protocol, nullptr, 16) == 0x88a4) {
            return true;
        }
    }
    return false;
}

RobotSample him_sample(const std::array<legged::MotorState, joint_count>& motors,
                       const legged::NingImuData& imu, const legged::joydata& remote) {
    auto sample = make_sample(motors, imu, remote);
    for (const auto& motor : motors) {
        // The HIM SDK reports a disconnected encoder as +12.5 or -12.5.
        if (std::abs(motor.pos) == 12.5 || !std::isfinite(motor.vel) || motor.error) {
            sample.connected = false;
        }
    }
    return sample;
}

struct Callback {
    legged::Controllerbase sdk;
    UserController& controller;
    std::atomic<bool> stopping{false}, failed{false};
    std::atomic<int> damping_ticks{0};
    Clock::time_point last_tick{};

    void send(const JointTargets& targets) {
        for (std::size_t i = 0; i < targets.size(); ++i) {
            sdk.set_joint(make_command<legged::MotorCmd>(i, targets[i]));
        }
    }

    void tick() noexcept {
        try {
            if (stopping.load()) {
                send({});
                ++damping_ticks;
            } else {
                auto sample = him_sample(sdk.get_joint_state(), sdk.get_imu_data(), sdk.get_jsdata());
                if (last_tick != Clock::time_point{} && sample.time - last_tick > status_timeout) {
                    sample.connected = false;
                }
                last_tick = sample.time;
                send(controller.process(sample, Clock::now()));
            }
        } catch (...) {
            stopping.store(true);
            failed.store(true);
        }
    }
};

// Controllerbase accepts a plain function pointer and exposes no stop/join API.
// Keep the callback and its dependencies alive until the SDK thread exits with the process.
Callback* active = nullptr;
void on_tick() { active->tick(); }

}  // namespace

void check_backend() {
    if (ethercat_in_use(check_config())) {
        std::cout << "Existing EtherCAT controller detected on the configured interface\n";
    }
    std::cout << "HIM offline check: hardware initialization and motor output disabled\n";
}

// Exercise the same SDK structs and state machine while keeping every target in memory.
void check_him_replay(PolicyRunner& runner, RealSenseDepth& camera) {
    std::array<legged::MotorState, joint_count> joints{};
    legged::NingImuData imu{};
    imu.ori[3] = 1;
    legged::joydata remote{};
    UserController controller(runner, &camera);
    auto now = Clock::now();
    auto tick = [&](std::initializer_list<int> buttons) {
        std::fill_n(remote.button, 14, 0);
        for (int button : buttons) remote.button[button] = 1;
        auto sample = him_sample(joints, imu, remote);
        sample.time = now;
        auto targets = controller.process(sample, now);
        now += motor_period;
        return targets;
    };
    auto require_damping = [](const JointTargets& targets) {
        for (std::size_t i = 0; i < targets.size(); ++i) {
            const auto cmd = make_command<legged::MotorCmd>(i, targets[i]);
            if (cmd.motor_id != i || cmd.pos != 0 || cmd.kp != 0 || cmd.kd != 0.1 ||
                cmd.vel != 0 || cmd.tau != 0) {
                throw std::runtime_error("HIM replay: unexpected damping command");
            }
        }
    };
    auto check_walk = [&](PolicyKind kind, int button) {
        auto targets = tick({2, button});
        for (int i = 0; i < runner.decimation(); ++i) {
            std::this_thread::sleep_for(motor_period);
            targets = tick({});
        }
        for (std::size_t i = 0; i < targets.size(); ++i) {
            if (runner.active() != kind || targets[i].kp != runner.stiffness()[i] ||
                targets[i].kd != runner.damping()[i] || !std::isfinite(targets[i].pos)) {
                throw std::runtime_error("HIM replay: policy transition or joint targets failed");
            }
        }
    };
    require_damping(tick({}));
    tick({9});
    tick({2, 10});
    now += std::chrono::seconds(2);
    const auto standing = tick({});
    for (std::size_t i = 0; i < standing.size(); ++i) {
        if (standing[i].pos != runner.policy().stand_positions()[i]) {
            throw std::runtime_error("HIM replay: standing transition failed");
        }
    }
    check_walk(PolicyKind::depth, 5);
    check_walk(PolicyKind::legs, 6);
    imu.ori[0] = 1;
    imu.ori[3] = 0;
    require_damping(tick({}));
    imu.ori[0] = 0;
    imu.ori[3] = 1;
    require_damping(tick({11}));  // Fall protection stays latched until button 9.
    tick({9});
    joints.back().pos = -12.5;
    require_damping(tick({}));
    std::cout << "HIM replay passed: stand, depth, legs, fall latch, disconnect, 18 joint IDs\n";
}

void run_robot(UserController& controller, const volatile std::sig_atomic_t& interrupted) {
    const auto index = check_config();
    const int lock = open("/run/lock/noetix-per55.lock", O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0644);
    if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB) != 0) {
        throw std::runtime_error("Cannot acquire the per_55 controller lock");
    }
    if (ethercat_in_use(index)) {
        throw std::runtime_error("An EtherCAT controller already owns this interface");
    }
    std::filesystem::current_path(sdk_root());
    std::filesystem::create_directories("logs");
    Callback callback{{}, controller};
    active = &callback;
    callback.sdk.setcallback(on_tick);
    try {
        if (!callback.sdk.init(legged::ControlMode::USERMODE)) {
            throw std::runtime_error("HIM Controllerbase initialization failed");
        }
        while (!interrupted && !callback.failed.load()) {
            std::this_thread::sleep_for(motor_period);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        callback.failed.store(true);
    }
    callback.stopping.store(true);
    const auto deadline = Clock::now() + std::chrono::milliseconds(200);
    while (callback.damping_ticks.load() < 2 && Clock::now() < deadline) {
        std::this_thread::sleep_for(motor_period);
    }
    std::cout << "HIM shutdown damping cycles: " << callback.damping_ticks.load() << std::endl;
    std::_Exit(callback.failed.load() || callback.damping_ticks.load() < 2 ? EXIT_FAILURE : EXIT_SUCCESS);
}

}  // namespace n2_depth
