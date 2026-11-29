#include "robot_backend.h"
#include "controllerbase.h"

#include <yaml-cpp/yaml.h>
#include <net/if.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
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

struct MotionBlock {
    enum Reason : std::uint8_t { none, encoder, velocity, drive_fault, callback_gap };
    Reason reason = none;
    std::uint8_t joint = 0;
    std::uint8_t error = 0;
};

MotionBlock joint_block(const std::array<legged::MotorState, joint_count>& motors) {
    for (std::uint8_t i = 0; i < motors.size(); ++i) {
        const auto& motor = motors[i];
        // The HIM SDK reports a disconnected encoder as +12.5 or -12.5.
        if (std::abs(motor.pos) == 12.5) return {MotionBlock::encoder, i, motor.error};
        if (!std::isfinite(motor.vel)) return {MotionBlock::velocity, i, motor.error};
        // HIM's N2 driver decodes the first four joints on each side as DMBOT.
        // The DM feedback nibble uses 0x01 for enabled and exposes it as MotorState::error.
        const bool dm_enabled = i % (joint_count / 2) < 4 && motor.error == 0x01;
        if (motor.error && !dm_enabled) return {MotionBlock::drive_fault, i, motor.error};
    }
    return {};
}

struct InputStatus {
    MotionBlock motion;
    InputBlock input = InputBlock::none;
};

struct Callback {
    legged::Controllerbase sdk;
    UserController& controller;
    std::atomic<bool> stopping{false}, failed{false};
    std::atomic<int> damping_ticks{0};
    std::atomic<unsigned int> ticks{0}, pressed_buttons{0};
    std::atomic<InputStatus> input_status{InputStatus{}};
    unsigned int held_buttons = 0;
    Clock::time_point last_tick{};

    void track_buttons(const legged::joydata& remote) {
        unsigned int held = 0;
        for (std::size_t i = 0; i < std::size(remote.button); ++i) {
            if (remote.button[i] == 1) held |= 1u << i;
        }
        if (const auto pressed = held & ~held_buttons) {
            pressed_buttons.fetch_or(pressed, std::memory_order_relaxed);
        }
        held_buttons = held;
    }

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
                const auto motors = sdk.get_joint_state();
                const auto imu = sdk.get_imu_data();
                const auto remote = sdk.get_jsdata();
                auto sample = make_sample(motors, imu, remote);
                auto motion_block = joint_block(motors);
                if (last_tick != Clock::time_point{} && sample.time - last_tick > status_timeout) {
                    motion_block = {MotionBlock::callback_gap};
                }
                sample.connected = motion_block.reason == MotionBlock::none;
                last_tick = sample.time;
                const auto& targets = controller.process(sample, Clock::now());
                input_status.store({motion_block, controller.input_block()}, std::memory_order_relaxed);
                track_buttons(remote);
                ticks.fetch_add(1, std::memory_order_release);
                send(targets);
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

void print_input_status(const InputStatus& status) {
    const auto& motion = status.motion;
    if (motion.reason == MotionBlock::callback_gap) {
        std::cout << "HIM input blocked: callback gap exceeds 200 ms" << std::endl;
        return;
    }
    if (motion.reason != MotionBlock::none) {
        constexpr const char* reasons[] = {"", "encoder disconnected", "invalid velocity", "drive fault"};
        std::cout << "HIM input blocked: joint index " << static_cast<int>(motion.joint)
                  << ", " << reasons[motion.reason]
                  << ", motor status 0x" << std::hex << static_cast<unsigned int>(motion.error)
                  << std::dec << std::endl;
        return;
    }
    switch (status.input) {
        case InputBlock::none:
            std::cout << "HIM input ready" << std::endl;
            break;
        case InputBlock::robot_status:
            std::cout << "HIM input blocked: robot status expired" << std::endl;
            break;
        case InputBlock::imu_invalid:
            std::cout << "HIM input blocked: invalid IMU quaternion" << std::endl;
            break;
        case InputBlock::tilt:
            std::cout << "HIM input blocked: tilt exceeds 45 degrees" << std::endl;
            break;
        case InputBlock::joint_position:
            std::cout << "HIM input blocked: invalid joint position" << std::endl;
            break;
        case InputBlock::fall_latched:
            std::cout << "HIM input: fall protection latched, press Start when upright" << std::endl;
            break;
    }
}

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
    for (std::size_t i = 0; i < joint_count; ++i) {
        if (i % (joint_count / 2) < 4) joints[i].error = 0x01;
    }
    legged::NingImuData imu{};
    imu.ori[3] = 1;
    legged::joydata remote{};
    UserController controller(runner, &camera);
    auto now = Clock::now();
    auto tick = [&](std::initializer_list<int> buttons) {
        std::fill_n(remote.button, 14, 0);
        for (int button : buttons) remote.button[button] = 1;
        auto sample = make_sample(joints, imu, remote);
        sample.connected = joint_block(joints).reason == MotionBlock::none;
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
    if (controller.input_block() != InputBlock::tilt) {
        throw std::runtime_error("HIM replay: invalid tilt diagnostic");
    }
    imu.ori[0] = 0;
    imu.ori[3] = 1;
    require_damping(tick({11}));  // Fall protection stays latched until button 9.
    tick({9});
    joints.back().pos = -12.5;
    require_damping(tick({}));
    if (controller.input_block() != InputBlock::robot_status ||
        joint_block(joints).reason != MotionBlock::encoder) {
        throw std::runtime_error("HIM replay: invalid encoder diagnostic");
    }
    joints.back().pos = 0;
    joints[0].error = 0x08;  // DMBOT overvoltage must still block commands.
    require_damping(tick({}));
    const auto fault = joint_block(joints);
    if (fault.reason != MotionBlock::drive_fault || fault.joint != 0 || fault.error != 0x08) {
        throw std::runtime_error("HIM replay: invalid drive fault diagnostic");
    }
    joints[0].error = 0x01;
    joints.back().error = 0x01;
    if (joint_block(joints).joint != joint_count - 1 ||
        joint_block(joints).reason != MotionBlock::drive_fault) {
        throw std::runtime_error("HIM replay: DM status accepted on a leg joint");
    }
    std::cout << "HIM replay passed: stand, depth, legs, fall latch, disconnect, "
                 "DM enabled and fault states, 18 joint IDs\n";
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
        auto previous = InputStatus{};
        bool reported = false;
        const auto started = Clock::now();
        bool warned_no_callback = false;
        while (!interrupted && !callback.failed.load()) {
            const auto presses = callback.pressed_buttons.exchange(0, std::memory_order_relaxed);
            if (presses) {
                std::cout << "HIM SDK buttons";
                for (unsigned int i = 0; i < 14; ++i) {
                    if (presses & (1u << i)) std::cout << ' ' << i;
                }
                std::cout << std::endl;
            }
            if (callback.ticks.load(std::memory_order_acquire) != 0) {
                const auto status = callback.input_status.load(std::memory_order_relaxed);
                if (!reported || presses || status.input != previous.input ||
                    status.motion.reason != previous.motion.reason ||
                    status.motion.joint != previous.motion.joint ||
                    status.motion.error != previous.motion.error) {
                    print_input_status(status);
                    previous = status;
                    reported = true;
                }
            } else if (!warned_no_callback && Clock::now() - started > std::chrono::seconds(1)) {
                std::cout << "HIM has not called the control callback" << std::endl;
                warned_no_callback = true;
            }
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
