# MuJoCo sim2sim

以下命令均在仓库根目录执行。实机操作见[部署指南](部署指南.md)。

仿真入口位于 SDK 的 `src/sim2sim.py`。启动时用 `g++` 将实机共用的 C++ 观测代码编译成临时共享库，深度和下肢策略都通过它生成输入。可用 `CXX` 指定编译器。

仿真和 C++ 部署共用 [noetix_sdk_release/config/deploy.yaml](../noetix_sdk_release/config/deploy.yaml) 的 `depth_model`。修改模型路径后重启仿真，终端会显示实际加载的文件。内置 `n2_depth.onnx` 在窗口启用注意力显示时会使用同一策略的 `n2_depth_attention.onnx`。自定义模型按配置路径加载，有注意力输出时才显示着色。

在 Linux 上连接手柄后运行。以下命令将 ZhiXu/Xbox 布局的 **B** 键映射为返回站立。

```bash
python -m pip install -r noetix_sdk_release/requirements-sim.txt
python noetix_sdk_release/src/sim2sim.py --joystick --joystick-device /dev/input/js0 \
  --joystick-button-map 11=1 --terrain flat --no-vis-attention
```

按 **Start** 启动，按 **LB + Back/Select** 站立。站稳后或在步态中，按 **LB + X** 选择深度策略，按 **LB + Y** 选择下肢策略。左摇杆上下控制前进速度，右摇杆左右控制转向。按 **B** 回到站立，按 **Start** 停止控制，窗口内按 **R** 重置。可用 `--joystick-debug` 确认手柄按键编号。

用 `--terrain stairs --step-height 0.10` 切换到台阶场景。两组楼梯各有 10 级，初始前方一组的踏面深 20 cm，左侧一组的踏面深 30 cm。每组顶部各接一个平台和下坡。

无窗口、无手柄时可运行 6 秒平地检查，终端应依次显示 `LIE`、`STAND`、`USERWALK`。

```bash
python noetix_sdk_release/src/sim2sim.py --headless --no-joystick --terrain flat --duration 6 --vx 0.25
```

无手柄模式下，加 `--policy legs --vx 0.5` 可以试走下肢策略。仿真也支持 `--inference-frames 2`，可复现 4 ms 的结果接收时序。
