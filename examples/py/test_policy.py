import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys
import time

from depth_camera import DepthSource
from policy_process import add_inference_argument, open_depth_policy, open_lower_body_policy
from realsense_depth import RealSenseDepth
from user_controller import MOTOR_PERIOD, UserController


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description="Run the N2 depth policy through the low-level SDK.")
    parser.add_argument("--camera-fps", type=int, default=90, help="RealSense depth stream frame rate")
    add_inference_argument(parser)
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "build"))
    from lowcontrol_py import LowController, MotorCmd

    os.environ.setdefault("CYCLONEDDS_URI", (ROOT / "config/dds.xml").as_uri())
    with ExitStack() as stack:
        policy = stack.enter_context(open_depth_policy(ROOT / "policy/n2_depth.onnx", args.inference_frames))
        lower_body = stack.enter_context(open_lower_body_policy(ROOT / "policy/policy_user.onnx",
                                                               ROOT / "config/ning_walk.yaml", args.inference_frames))
        try:
            camera = stack.enter_context(RealSenseDepth(policy.config["camera"], args.camera_fps))
        except (ImportError, RuntimeError, ValueError) as error:
            print(f"Depth policy unavailable: {error}", flush=True)
            camera = DepthSource()
        ctrl = LowController.instance()
        print("Waiting for the N2 DDS peer", flush=True)
        if not ctrl.init():
            raise RuntimeError("LowController initialization failed")
        controller = UserController(ctrl, MotorCmd, policy, camera, lower_body_policy=lower_body)
        try:
            deadline = time.monotonic()
            while True:
                controller.process()
                now = time.monotonic()
                deadline = max(deadline + MOTOR_PERIOD, now)
                time.sleep(deadline - now)
        except KeyboardInterrupt:
            pass
        finally:
            if controller.status is not None:
                controller.handle_default_mode()


if __name__ == "__main__":
    main()
