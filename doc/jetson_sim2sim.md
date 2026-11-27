# N2 深度步态 C++ 部署与 sim2sim

以下命令均在仓库根目录执行。

## Xavier NX 原生部署

Ubuntu 18.04 使用 `~/zsp_deploy/n2-native` 下已有的 GCC 12、兼容 DDS 和 ARM64 SDK 目标文件，以及系统安装的 RealSense 2.55.1。将 [ONNX Runtime 1.23.2 C++ 头文件](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.23.2) 和 `nlohmann` 头文件目录放到 `n2-native/cpp-deps/include/`。构建脚本使用现有 ONNX Runtime 共享库。

```bash
bash scripts/build_jetson_cpp.sh
~/zsp_deploy/n2-native/cpp-build/n2_depth_deploy --check --inference-frames 4
```

连接 RealSense 和 N2 后启动。默认 DDS 配置使用 Jetson 网口 `192.168.55.101` 和 N2 地址 `192.168.55.102`，地址不同就修改 `config/dds.xml`。

```bash
~/zsp_deploy/n2-native/cpp-build/n2_depth_deploy --inference-frames 4
```

遥控器按 SDK 逻辑键 `9` 进入 `LIE`，按 `2 + 10` 站立，站稳后按 `2 + 5` 进入 `USERWALK`。步态中按 `11` 回到站立，按 `9` 停止控制，终端按 `Ctrl+C` 退出。

C++ 默认使用 2 个 ONNX Runtime CPU 线程和模式 `4`。模式 `1` 同步推理，模式 `2–5` 用独立 C++ 线程推理，采样后分别约 4、6、8、10 ms 开始接收结果。等待期间每 2 ms 下发上一组关节目标。到下一次策略采样仍无结果时回到站立。可用 `--threads` 调整推理线程数。

其他 Linux 环境可用 CMake 的 `-DBUILD_CPP_DEPTH=ON -DBUILD_CPP_EXAMPLES=OFF -DBUILD_PYTHON_BINDINGS=OFF` 构建 `n2_depth_deploy`，并提供 Eigen3、RealSense、ONNX Runtime 和 nlohmann/json 开发文件。

## MuJoCo sim2sim

在 Linux 上连接手柄后运行。以下命令使用 `n2_depth.onnx`，并将 ZhiXu/Xbox 布局的 **B** 键映射为返回站立。

```bash
python -m pip install -r requirements-sim.txt
python examples/py/sim2sim.py --joystick --joystick-device /dev/input/js0 \
  --joystick-button-map 11=1 --terrain flat --no-vis-attention
```

按 **Start** 启动，按 **LB + Back/Select** 站立，站稳后按 **LB + X** 进入步态。左摇杆上下控制前进速度，右摇杆左右控制转向。按 **B** 回到站立，按 **Start** 停止控制，窗口内按 **R** 重置。可用 `--joystick-debug` 确认手柄按键编号，或者用 `--terrain stairs --step-height 0.10` 切换到台阶场景。

无窗口、无手柄时可运行 6 秒平地检查，终端应依次显示 `LIE`、`STAND`、`USERWALK`。

```bash
python examples/py/sim2sim.py --headless --no-joystick --terrain flat --duration 6 --vx 0.25
```

仿真也支持 `--inference-frames`，默认模式 `1`。指定 `--inference-frames 4` 可以在仿真中复现 8 ms 的结果接收时序。
