# x86 控制板运行 per_55

机器人板地址为 `192.168.55.102`。机器人失能并有支撑后，从有线地址为 `192.168.55.100/24` 的笔记本登录。

```bash
ssh -b 192.168.55.100 noetix@192.168.55.102
```

## 编译和自检

```bash
cd ~/zsp/per_55
./build.sh
./run.sh --check
```

自检绑定唯一通过 USB 3 连接的 RealSense，打印序列号、深度帧率和两套策略各 100 次的推理用时。关节和手柄输入由程序模拟，目标值只保存在内存。默认使用 `noetix_sdk_release/config/deploy.yaml` 中的深度策略和 4 ms 推理预算。可用 `--model`、`--threads`、`--camera-fps` 或 `--inference-frames 1..5` 覆盖参数。

构建脚本会查找板上的 RealSense SDK 目录 `~/zsp/n2-board-check/offline/realsense/usr`。如果 SDK 装在其他目录，可在编译时指定 CMake 搜索路径。

```bash
./build.sh -DCMAKE_PREFIX_PATH="/实际的 SDK 安装路径"
```

## 实机控制入口

直接运行 `./run.sh` 会启用 `noetix_sdk_release/config/hwconfig.yaml` 中 `net_card` 指定的网口，并在需要时调用 `sudo` 启动 EtherCAT 实机控制。先用 `ip -br link` 核对网口名称，使用 `enp2s0` 的板子应将 `net_card` 设为 `enp2s0`。启动前先失能并支撑机器人，按现场流程完成原厂控制器的控制权交接。

```bash
cd ~/zsp/per_55
./run.sh
```

按 `Start` 启用控制。用 `LB + Back` 在趴下和站立间切换，站稳后用 `LB + X` 进入深度策略，或用 `LB + Y` 进入下肢策略。行走时按 `B` 回到站立。摔倒失能后，扶正并支撑好机器人，可用 `B` 回到趴下，再按 `Start` 恢复站立控制。退出前确认终端显示 `DEFAULT`，再按 `Ctrl+C`。

x86 部署使用 `him_n2_sim` 提交 `b14bad6` 的原生库、关节接口与 EtherCAT 回调。硬件配置位于 `noetix_sdk_release/config/hwconfig.yaml`。
