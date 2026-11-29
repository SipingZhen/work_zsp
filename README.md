# noetix_sdk_n2
noetix robot N2 sdk.

### Onboard x86 deployment (per_55)

The N2 x86 controller uses the HIM EtherCAT backend. For the board build, camera and inference check, and live entry point, see the [x86 SSH guide](doc/x86板SSH运行指南.md).

### Prebuild environment for the DDS SDK
* OS  (Ubuntu 22.04 LTS)
* CPU  (aarch64 and x86_64)
* Compiler  (gcc version 11.4.0)

### Environment Setup

Before building or running the SDK, ensure the following dependencies are installed:

- CMake (version 3.3 or higher)
- GCC (version 11.4.0)
- Make

You can install the required packages on Ubuntu 22.04 with:

```bash
apt-get update
apt-get install -y cmake g++ build-essential libyaml-cpp-dev libeigen3-dev libboost-all-dev libfmt-dev pybind11-dev
```

### Build examples

To build the examples inside this repository:

```bash
./build.sh
```

### N2 depth policy

On the configured Jetson Xavier NX, run the offline check with `--check`. When the robot is connected, run the same launcher without arguments to start the C++ controller.

```bash
~/zsp_deploy/n2-native/run.sh --check
~/zsp_deploy/n2-native/run.sh
```

For wiring, network checks, and gamepad controls, see the [Jetson deployment guide](doc/部署指南.md). For desktop simulation, see [MuJoCo sim2sim](doc/jetson_sim2sim.md).

The depth controller reads its model path from `config/deploy.yaml` and uses the network interface and peer in `config/dds.xml`. Set `CYCLONEDDS_URI` to use a different DDS configuration. The default RealSense stream is `640×480 Z16` at 60 fps. Use `--camera-fps` if your camera requires another rate.

The controller binds the depth stream by serial number when exactly one RealSense camera is connected over USB 3. Cameras connected over USB 2 can stay connected. If multiple cameras are connected over USB 3, only connect the policy camera over USB 3 before starting the depth controller.

The policy expects the physical camera to match the mounting pose in the ONNX metadata. The controller samples the latest frame at each 50 Hz policy step, using the RealSense intrinsics to map it to the trained `16×24` view. Depth stays in metres through the ONNX input. [RealSense projection and depth units](https://dev.realsenseai.com/docs/projection-in-realsense-sdk-2-0/)

The remote uses the SDK button indices. Button `9` enables or stops control. Press `2 + 10` to stand, then press `2 + 5` for the depth policy or `2 + 6` for the lower-body policy. Use the same combinations to switch between walking policies. Button `11` returns to standing. If the depth stream times out during depth walking, the controller returns to standing.

### Python SDK binding

Use the same Python environment to install the Python example dependencies and build the SDK binding with GCC 11.

```bash
python -m pip install numpy onnxruntime pyrealsense2 PyYAML
CC=gcc-11 CXX=g++-11 cmake -S . -B build -DBUILD_CPP_EXAMPLES=OFF \
  -DPYBIND11_FINDPYTHON=ON -DPython_EXECUTABLE="$(command -v python)"
cmake --build build --target lowcontrol_py -j
```

On Jetson, use the Python version supported by `pyrealsense2` for your JetPack release. [RealSense package instructions](https://pypi.org/project/pyrealsense2/)

### Notice
For more reference information, please go to [Document Center](https://web.noetixrobotics.com/docs/).
