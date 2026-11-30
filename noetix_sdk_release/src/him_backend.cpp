#include "robot_backend.h"
#include "controllerbase.h"

#include <yaml-cpp/yaml.h>
#include <net/if.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>

namespace n2_depth
{
  namespace
  {

    std::filesystem::path sdkRoot()
    {
      return std::filesystem::path(N2_DEPLOY_SDK_ROOT);
    }

    YAML::Node loadHardwareConfig()
    {
      return YAML::LoadFile((sdkRoot() / "config/hwconfig.yaml").string());
    }

    unsigned int checkHardwareConfig()
    {
      const auto config = loadHardwareConfig();
      const auto name = config["net_card"].as<std::string>();
      const auto index = if_nametoindex(name.c_str());
      if (!index || config["loop_frequency"].as<int>() != 500)
      {
        throw std::runtime_error("HIM requires the configured EtherCAT interface and a 500 Hz loop");
      }
      std::cout << "HIM interface " << name << " (index " << index << "), 500 Hz\n";
      return index;
    }

    bool ethercatInUse(unsigned int index)
    {
      std::ifstream sockets("/proc/net/packet");
      std::string line;
      if (!std::getline(sockets, line))
        throw std::runtime_error("Cannot inspect active packet sockets");
      while (std::getline(sockets, line))
      {
        std::istringstream row(line);
        std::string address, refs, type, protocol;
        unsigned int iface;
        if (!(row >> address >> refs >> type >> protocol >> iface))
        {
          throw std::runtime_error("Unexpected /proc/net/packet format");
        }
        if ((iface == index || iface == 0) && std::stoul(protocol, nullptr, 16) == 0x88a4)
        {
          return true;
        }
      }
      return false;
    }

    RobotSample makeHimSample(const std::array<legged::MotorState, joint_count>& motors,
                              const legged::NingImuData& imu, const legged::joydata& remote)
    {
      auto sample = makeSample(motors, imu, remote);
      for (std::size_t i = 0; i < motors.size(); ++i)
      {
        // The HIM SDK reports a disconnected encoder as +12.5 or -12.5.
        sample.disconnected_encoders[i] = std::abs(motors[i].pos) == 12.5;
        sample.measured_positions[i] = motors[i].pos;
      }
      return sample;
    }

    struct InputStatus
    {
      InputBlock input = InputBlock::none;
      std::uint8_t joint = 0;
    };

    class HimController
    {
    public:
      void run(const std::function<std::unique_ptr<LiveController>()>& load);

    private:
      static void controlCallback()
      {
        if (!instance_->failed_.load(std::memory_order_relaxed))
        {
          instance_->process();
        }
      }

      void updatePressedButtons(const legged::joydata& remote)
      {
        unsigned int held = 0;
        for (std::size_t i = 0; i < std::size(remote.button); ++i)
        {
          if (remote.button[i] == 1)
            held |= 1u << i;
        }
        if (const auto pressed = held & ~heldButtons_)
        {
          pressedButtons_.fetch_or(pressed, std::memory_order_relaxed);
        }
        heldButtons_ = held;
      }

      void setJointTargets(const JointTargets& targets)
      {
        for (std::size_t i = 0; i < targets.size(); ++i)
        {
          controllerbase_.set_joint(makeCommand<legged::MotorCmd>(i, targets[i]));
        }
      }

      void process() noexcept
      {
        try
        {
          if (const auto controller = controller_.load(std::memory_order_acquire))
          {
            // Serialize HIM's extra step with the SDK loop after the models are ready.
            if (firstControlTick_)
            {
              firstControlTick_ = false;
              processFeedback(*controller);
            }
            processFeedback(*controller);
          }
          else
          {
            setJointTargets({});
          }
        }
        catch (...)
        {
          failed_.store(true);
        }
      }

      void processFeedback(UserController& controller)
      {
        const auto motors = controllerbase_.get_joint_state();
        const auto imu = controllerbase_.get_imu_data();
        const auto remote = controllerbase_.get_jsdata();
        const auto sample = makeHimSample(motors, imu, remote);
        const auto targets = controller.process(sample, sample.time);
        InputStatus status{controller.inputBlock()};
        if (status.input == InputBlock::encoder_disconnected)
        {
          const auto& disconnected = sample.disconnected_encoders;
          status.joint = static_cast<std::uint8_t>(
              std::find(disconnected.begin(), disconnected.end(), true) - disconnected.begin());
        }
        inputStatus_.store(status, std::memory_order_relaxed);
        updatePressedButtons(remote);
        ticks_.fetch_add(1, std::memory_order_release);
        if (targets)
        {
          setJointTargets(*targets);
        }
      }

      // Controllerbase takes a plain function pointer and has no stop/join API.
      // The controller and its dependencies stay alive until the process exits.
      inline static HimController* instance_ = nullptr;
      legged::Controllerbase controllerbase_;
      std::atomic<UserController*> controller_{nullptr};
      std::atomic<bool> failed_{false};
      bool firstControlTick_ = true;
      std::atomic<unsigned int> ticks_{0}, pressedButtons_{0};
      std::atomic<InputStatus> inputStatus_{InputStatus{}};
      unsigned int heldButtons_ = 0;
    };

    void printInputStatus(const InputStatus& status)
    {
      switch (status.input)
      {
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
      case InputBlock::encoder_disconnected:
        std::cout << "HIM input blocked: joint index " << static_cast<int>(status.joint)
                  << ", encoder disconnected, skipping this tick's output" << std::endl;
        break;
      case InputBlock::fall_latched:
        std::cout << "HIM input: fall protection latched, press Start when upright" << std::endl;
        break;
      }
    }

    void HimController::run(const std::function<std::unique_ptr<LiveController>()>& load)
    {
      instance_ = this;
      controllerbase_.setcallback(controlCallback);
      std::unique_ptr<LiveController> live;
      try
      {
        if (!controllerbase_.init(legged::ControlMode::USERMODE))
        {
          throw std::runtime_error("HIM Controllerbase initialization failed");
        }
        live = load();
        controller_.store(&live->controller, std::memory_order_release);
        auto previous = InputStatus{};
        bool reported = false;
        const auto started = Clock::now();
        bool warnedNoCallback = false;
        while (!failed_.load())
        {
          const auto presses = pressedButtons_.exchange(0, std::memory_order_relaxed);
          if (presses)
          {
            std::cout << "HIM SDK buttons";
            for (unsigned int i = 0; i < 14; ++i)
            {
              if (presses & (1u << i))
                std::cout << ' ' << i;
            }
            std::cout << std::endl;
          }
          if (ticks_.load(std::memory_order_acquire) != 0)
          {
            const auto status = inputStatus_.load(std::memory_order_relaxed);
            if (!reported || presses || status.input != previous.input || status.joint != previous.joint)
            {
              printInputStatus(status);
              previous = status;
              reported = true;
            }
          }
          else if (!warnedNoCallback && Clock::now() - started > std::chrono::seconds(1))
          {
            std::cout << "HIM has not called the control callback" << std::endl;
            warnedNoCallback = true;
          }
          std::this_thread::sleep_for(motor_period);
        }
      }
      catch (const std::exception& e)
      {
        std::cerr << e.what() << std::endl;
        failed_.store(true);
      }
      std::_Exit(EXIT_FAILURE);
    }

  } // namespace

  std::string configuredHimInterface()
  {
    return loadHardwareConfig()["net_card"].as<std::string>();
  }

  void checkBackend()
  {
    if (ethercatInUse(checkHardwareConfig()))
    {
      std::cout << "Existing EtherCAT controller detected on the configured interface\n";
    }
    std::cout << "HIM offline check: hardware initialization and motor output disabled\n";
  }

  // Exercise the same SDK structs and state machine while keeping every target in memory.
  void checkHimReplay(PolicyRunner& runner, RealSenseDepth& camera)
  {
    std::array<legged::MotorState, joint_count> joints{};
    legged::NingImuData imu{};
    imu.ori[3] = 1;
    legged::joydata remote{};
    UserController controller(runner, &camera);
    auto now = Clock::now();
    auto tick = [&](std::initializer_list<int> buttons)
    {
      std::fill_n(remote.button, 14, 0);
      for (int button : buttons)
        remote.button[button] = 1;
      auto sample = makeHimSample(joints, imu, remote);
      sample.time = now;
      auto targets = controller.process(sample, now);
      now += motor_period;
      return targets;
    };
    auto require_damping = [](const JointTargets* targets)
    {
      if (!targets)
        throw std::runtime_error("HIM replay: missing damping commands");
      for (std::size_t i = 0; i < targets->size(); ++i)
      {
        const auto cmd = makeCommand<legged::MotorCmd>(i, (*targets)[i]);
        if (cmd.motor_id != i || cmd.pos != 0 || cmd.kp != 0 || cmd.kd != 0.1 || cmd.vel != 0 || cmd.tau != 0)
        {
          throw std::runtime_error("HIM replay: unexpected damping command");
        }
      }
    };
    auto check_walk = [&](PolicyKind kind, int button)
    {
      auto targets = tick({2, button});
      for (int i = 0; i < runner.decimation(); ++i)
      {
        std::this_thread::sleep_for(motor_period);
        targets = tick({});
      }
      if (!targets)
        throw std::runtime_error("HIM replay: missing walking commands");
      for (std::size_t i = 0; i < targets->size(); ++i)
      {
        if (runner.active() != kind || (*targets)[i].kp != runner.stiffness()[i] ||
            (*targets)[i].kd != runner.damping()[i] || !std::isfinite((*targets)[i].pos))
        {
          throw std::runtime_error("HIM replay: policy transition or joint targets failed");
        }
      }
    };
    require_damping(tick({}));
    tick({9});
    joints.back().pos = 12.5;
    joints.back().vel = std::numeric_limits<double>::quiet_NaN();
    joints.back().error = 0x01;
    joints.front().error = 0x08;
    const auto first_stand = tick({2, 10});
    if (!first_stand || (*first_stand)[7].pos != 0)
    {
      throw std::runtime_error("HIM replay: standing did not start from the lying pose");
    }
    for (int i = 0; i < std::chrono::seconds(2) / motor_period - 1; ++i)
    {
      tick({});
    }
    const auto standing = tick({});
    if (!standing || controller.inputBlock() != InputBlock::none ||
        (*standing)[1].pos != 0.2 || (*standing)[10].pos != -0.2 ||
        (*standing)[6].pos != -0.25 || (*standing)[7].pos != 0.5 || (*standing)[8].pos != -0.25 ||
        (*standing)[15].pos != -0.25 || (*standing)[16].pos != 0.5 || (*standing)[17].pos != -0.25)
    {
      throw std::runtime_error("HIM replay: standing did not reach the HIM pose after 1000 ticks");
    }
    joints.back().pos = joints.back().vel = 0;
    check_walk(PolicyKind::depth, 5);
    check_walk(PolicyKind::legs, 6);
    for (const double sentinel : {-12.5, 12.5})
    {
      joints.back().pos = sentinel;
      if (tick({}) || controller.inputBlock() != InputBlock::encoder_disconnected)
      {
        throw std::runtime_error("HIM replay: disconnected encoder did not skip walking output");
      }
    }
    joints.back().pos = 0;
    const auto resumed = tick({});
    if (!resumed || controller.inputBlock() != InputBlock::none || (*resumed)[6].kp != runner.stiffness()[6])
    {
      throw std::runtime_error("HIM replay: walking did not resume after encoder recovery");
    }
    imu.ori[0] = 1;
    imu.ori[3] = 0;
    require_damping(tick({}));
    if (controller.inputBlock() != InputBlock::tilt)
    {
      throw std::runtime_error("HIM replay: invalid tilt diagnostic");
    }
    imu.ori[0] = 0;
    imu.ori[3] = 1;
    require_damping(tick({}));
    joints.back().pos = -12.5;
    if (tick({11}) || controller.inputBlock() != InputBlock::encoder_disconnected)
    {
      throw std::runtime_error("HIM replay: disconnected encoder did not skip lying output");
    }
    now += std::chrono::seconds(2);
    joints.back().pos = 0.5;
    const auto lying = tick({});
    if (!lying || lying->back().pos != 0.5 || lying->back().kp != 50)
    {
      throw std::runtime_error("HIM replay: lying did not resume from valid feedback");
    }
    joints.back().pos = 0.25;
    const auto next_lying = tick({});
    if (!next_lying || std::abs(next_lying->back().pos - 0.24975) > 1e-6)
    {
      throw std::runtime_error("HIM replay: lying did not advance from the current feedback");
    }
    tick({9});
    const auto back_to_stand = tick({2, 10});
    if (!back_to_stand || back_to_stand->back().pos != 0)
    {
      throw std::runtime_error("HIM replay: Start did not restore the standing control");
    }
    tick({});
    const auto back_to_lie = tick({2, 10});
    if (!back_to_lie || back_to_lie->back().pos != 0.25)
    {
      throw std::runtime_error("HIM replay: LB + Back did not return to lying");
    }
    std::cout << "HIM replay passed: stand, depth, legs, fall recovery, encoder disconnect and recovery "
                 "during walking and lying, 18 joint IDs\n";
  }

  void runHimRobot(const std::function<std::unique_ptr<LiveController>()>& load)
  {
    std::filesystem::current_path(sdkRoot());
    HimController controllerbase;
    controllerbase.run(load);
  }

} // namespace n2_depth
