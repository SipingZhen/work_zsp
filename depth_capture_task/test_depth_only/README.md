# 本机 RealSense RGB 和深度预览

把 RealSense 深度相机用 USB 数据线直连本机，在本目录运行：

```bash
./run.sh
```

窗口左侧显示实时 RGB，右侧显示深度伪彩色和深度图中心的距离。深度单位为米，黑色表示该像素没有有效深度。检测到相机后会自动开启，RGB 无法开启时继续显示深度。按 **Esc** 或 **Q** 关闭。

```bash
./run.sh --list                  # 列出相机和序列号
./run.sh --serial 相机序列号     # 有多台相机时选择设备
./run.sh --depth-only            # 只开启深度流
./run.sh --near 0.2 --far 3.0     # 调整伪彩色的显示范围，单位 m
```

脚本优先使用本机的 `n2_deploy` Python，也可以用 `DEPTH_VIEWER_PYTHON` 指定另一个带 Tkinter 的 Python。若需重装依赖，使用同一个解释器将依赖安装到本目录：

```bash
~/miniconda3/envs/n2_deploy/bin/python -m pip install --no-cache-dir --target .deps -r requirements.txt
```
