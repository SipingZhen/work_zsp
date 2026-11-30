#include "robot_backend.h"
#include "lowcontroller.h"
#include <dds/dds.h>
#include <cstdlib>
#include <iostream>

namespace n2_depth
{

  void checkBackend()
  {
    constexpr dds_domainid_t domain_id = 77;
    constexpr const char* loopback =
        "<CycloneDDS><Domain id=\"77\"><General><Interfaces><NetworkInterface name=\"lo\"/>"
        "</Interfaces><AllowMulticast>false</AllowMulticast></General></Domain></CycloneDDS>";
    const auto domain = dds_create_domain(domain_id, loopback);
    if (domain < 0)
    {
      throw std::runtime_error("DDS loopback domain creation failed");
    }
    const auto participant = dds_create_participant(domain_id, nullptr, nullptr);
    const auto deleted = dds_delete(domain);
    if (participant < 0 || deleted < 0)
    {
      throw std::runtime_error("DDS loopback participant check failed");
    }
    std::cout << "DDS loopback participant: OK\n";
  }

  void runRobot(UserController& controller, const volatile std::sig_atomic_t& interrupted)
  {
    const auto config = "file://" + (std::filesystem::path(N2_DEPLOY_SDK_ROOT) / "config/dds.xml").string();
    if (::setenv("CYCLONEDDS_URI", config.c_str(), 0) != 0)
    {
      throw std::runtime_error("Unable to set CYCLONEDDS_URI");
    }
    auto& sdk = *noetix::LowController::Instance();
    std::cout << "Waiting for the N2 DDS peer" << std::endl;
    if (!sdk.init())
    {
      throw std::runtime_error("LowController initialization failed");
    }
    auto buffer = std::make_shared<noetix::DataBuffer<RobotSample>>();
    sdk.subscribe_robot_hardware_status(
        [buffer](const noetix::RobotHardwareStatus& robot)
        { buffer->SetData(makeSample(robot.motor_data, robot.imu_data, robot.remote_data)); });
    auto send = [&](const JointTargets& targets)
    {
      std::array<noetix::MotorCmd, joint_count> commands;
      for (std::size_t i = 0; i < joint_count; ++i)
      {
        commands[i] = makeCommand<noetix::MotorCmd>(i, targets[i]);
      }
      sdk.set_joint(commands);
    };
    auto deadline = Clock::now();
    try
    {
      while (!interrupted)
      {
        if (auto sample = buffer->GetData())
        {
          if (const auto targets = controller.process(*sample, Clock::now()))
          {
            send(*targets);
          }
        }
        deadline = std::max(deadline + motor_period, Clock::now());
        std::this_thread::sleep_until(deadline);
      }
    }
    catch (...)
    {
      if (buffer->GetData())
        send({});
      throw;
    }
    if (buffer->GetData())
      send({});
  }

} // namespace n2_depth
