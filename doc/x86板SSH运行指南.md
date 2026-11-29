# x86 控制板运行 per_55

机器人板地址为 `192.168.55.102`。机器人失能并有支撑后，从有线地址为 `192.168.55.100/24` 的笔记本登录。

```bash
ssh -b 192.168.55.100 noetix@192.168.55.102
```

## 在板上自检

```bash
cd ~/zsp/per_55
./build/him/n2_depth_deploy --check
```

无参数也会进入自检。程序绑定唯一通过 USB 3 连接的 RealSense，打印序列号、深度帧率和两套策略各 100 次的推理用时。关节和手柄输入由程序模拟，目标值只保存在内存。默认使用 `config/deploy.yaml` 中的深度策略和 4 ms 推理预算。可用 `--model`、`--threads`、`--camera-fps` 或 `--inference-frames 1..5` 覆盖参数。

## 重新编译

在 `~/zsp/per_55` 中运行以下命令。此板的 RealSense SDK 安装在用户目录。

```bash
./scripts/build_him_x86.sh -DCMAKE_PREFIX_PATH="$HOME/zsp/n2-board-check/offline/realsense/usr"
```

## 实机控制入口

`--live` 会初始化 HIM 的 `Controllerbase` 并向电机发送指令。首次联调需先失能、使用吊架支撑，并按现场流程完成原厂控制器的控制权交接。板上原厂控制器占用 `enp2s0` 时，程序会拒绝启动实机模式。仅在准备进行带输出测试时运行以下命令。

```bash
cd ~/zsp/per_55
sudo ./build/him/n2_depth_deploy --live
```

按 `Start` 进入趴下，`LB + Back` 站立，约 2 秒后用 `LB + X` 进入深度策略，或用 `LB + Y` 进入下肢策略。行走时按 `B` 回到站立。退出前支撑机器人，按 `Start` 失能，再按 `Ctrl+C`。

x86 部署使用 `him_n2_sim` 提交 `b14bad6` 的原生库、关节接口与 EtherCAT 回调。硬件配置位于 `noetix_sdk_release/config/hwconfig.yaml`。Jetson 的 DDS 入口、Python 示例和桌面 MuJoCo 仿真仍可按各自指南运行。
