import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import threading

import mujoco
import numpy as np
from PIL import Image
import yaml

TASK_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_ROOT.parent / "noetix_sdk_release" / "src"))
from depth_policy import SDK_JOINT_NAMES
from policy_process import open_depth_policy
from sim2sim import (
    DEFAULT_BASE_HEIGHT, DEPLOY_CONFIG, MujocoRobot,
    depth_policy_path, passive_viewer, run, scripted_remote,
)
from sim_observation import build_observation_library
from user_controller import MOTOR_PERIOD, STAND_DURATION, WorkMode


FRAME_COUNT = 5
DEPTH_UNITS_M = 0.001
FOOT_CONTACT_DURATION = 0.25
MIN_FOOT_LOAD_N = 1.0
MAX_SETTLING_SPEED_MPS = 0.02
CALIBRATION_SPEED_MPS = 0.15
CALIBRATION_WALK_SECONDS = 2.0
CALIBRATION_DECEL_SECONDS = 1.0
CALIBRATION_TIMEOUT = 10.0
FOOT_SITES = ("L_leg_foot_contact_ground", "R_leg_foot_contact_ground")
CALIBRATION_SCENE = TASK_ROOT / "calibration_scene.xml"
SCENE_PATH = TASK_ROOT / "capture_scene.xml"


@dataclass(frozen=True)
class CalibratedStance:
    joints: np.ndarray
    base_orientation: np.ndarray
    right_foot_position: np.ndarray
    right_foot_orientation: np.ndarray
    forward_distance: float


def load_scene(path):
    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.timestep = MOTOR_PERIOD
    return model


def feet_on_ground(model, data, foot_bodies):
    supported_feet = set()
    force = np.empty(6)
    for index, contact in enumerate(data.contact):
        if contact.efc_address < 0 or contact.dist > 0 or abs(contact.frame[2]) < 0.5:
            continue
        first, second = model.geom_bodyid[contact.geom]
        if first and second:
            continue
        body = int(first or second)
        if body in foot_bodies:
            mujoco.mj_contactForce(model, data, index, force)
            if force[0] > MIN_FOOT_LOAD_N:
                supported_feet.add(body)
    return supported_feet == foot_bodies


def relative_foot_pose(data, foot_sites):
    left, right = foot_sites
    rotations = data.site_xmat[[left, right]].reshape(2, 3, 3)
    displacement = rotations[0].T @ (data.site_xpos[right] - data.site_xpos[left])
    orientation = np.empty(4)
    mujoco.mju_mat2Quat(orientation, (rotations[0].T @ rotations[1]).ravel())
    return displacement, orientation


def calibrate_stance(policy):
    model = load_scene(CALIBRATION_SCENE)
    robot = MujocoRobot(model, policy, DEFAULT_BASE_HEIGHT)
    data, controller = robot.data, robot.controller
    foot_sites = [model.site(name).id for name in FOOT_SITES]
    foot_bodies = set(model.site_bodyid[foot_sites])
    velocity = np.empty(6)
    started_at_x = None
    forward_distance = None
    stable_since = None
    stop_time = CALIBRATION_WALK_SECONDS + CALIBRATION_DECEL_SECONDS

    def stopped_on_both_feet():
        if np.linalg.norm(data.qvel[:3]) >= 0.04 or not feet_on_ground(model, data, foot_bodies):
            return False
        for site in foot_sites:
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 0)
            if np.linalg.norm(velocity[3:]) >= 0.025 or np.linalg.norm(velocity[:3]) >= 0.2:
                return False
        return True

    print(f"Calibrating stance on flat ground at {CALIBRATION_SPEED_MPS:.2f} m/s", flush=True)
    while data.time < CALIBRATION_TIMEOUT:
        elapsed = data.time - controller.mode_start if controller.mode == WorkMode.USERWALK else 0.0
        speed = CALIBRATION_SPEED_MPS * min(1.0, max(0.0, (stop_time - elapsed) / CALIBRATION_DECEL_SECONDS))
        robot.step(scripted_remote(data.time, np.array([0.0, speed]), policy, 5))
        if controller.mode != WorkMode.USERWALK:
            if started_at_x is not None:
                raise RuntimeError("The depth policy exited locomotion during stance calibration.")
            continue
        if started_at_x is None:
            started_at_x = float(data.xpos[robot.base_id, 0])
        if elapsed >= CALIBRATION_WALK_SECONDS and forward_distance is None:
            forward_distance = float(data.xpos[robot.base_id, 0] - started_at_x)
        if elapsed < stop_time or not stopped_on_both_feet():
            stable_since = None
            continue
        if stable_since is None:
            stable_since = data.time
        if data.time - stable_since < FOOT_CONTACT_DURATION:
            continue
        mujoco.mj_forward(model, data)
        if not stopped_on_both_feet():
            stable_since = None
            continue
        if forward_distance <= 0:
            raise RuntimeError("The robot did not move forward during stance calibration.")
        displacement, orientation = relative_foot_pose(data, foot_sites)
        print(f"Calibrated foot separation: {np.linalg.norm(displacement):.3f} m", flush=True)
        return CalibratedStance(data.qpos[robot.qpos].copy(), data.qpos[3:7].copy(),
                                displacement, orientation, forward_distance)
    raise RuntimeError("The robot did not stop with both feet stable during flat-ground stance calibration.")


class PositionedRobot(MujocoRobot):
    def __init__(self, model, policy, position, yaw_deg, stance):
        self.position = position
        self.stance = stance
        w, x, y, z = stance.base_orientation
        calibrated_yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        half_turn = (math.radians(yaw_deg % 360) - calibrated_yaw) / 2
        rotation = np.array([math.cos(half_turn), 0, 0, math.sin(half_turn)])
        self.orientation = np.empty(4)
        mujoco.mju_mulQuat(self.orientation, rotation, stance.base_orientation)
        self.foot_sites = [model.site(name).id for name in FOOT_SITES]
        self.foot_anchors = [
            (foot, model.site(f"{side}_foot_anchor").id,
             model.equality(f"{side}_foot_lock").id)
            for side, foot in zip(("L", "R"), self.foot_sites)
        ]
        self.foot_bodies = set(model.site_bodyid[self.foot_sites])
        super().__init__(model, policy, position[2])

    def reset(self):
        super().reset()
        self.support_pose[:3] = self.position
        self.support_pose[3:] = self.orientation
        self.data.qpos[:7] = self.support_pose
        self.data.qpos[self.qpos] = self.stance.joints
        self.controller.set_mode(WorkMode.STAND, self.stance.joints, self.data.time)
        self.contact_start = None
        self.feet_locked_at = None
        self.depth_requested = False
        self.frames = []
        mujoco.mj_forward(self.model, self.data)

    def set_joint(self, target, kp, kd):
        if self.controller.mode == WorkMode.STAND:
            target = self.stance.joints
        super().set_joint(target, kp, kd)

    def settle_feet(self):
        # Keep the chosen horizontal position and heading while gravity settles the base height.
        self.data.qpos[:2] = self.support_pose[:2]
        self.data.qpos[3:7] = self.support_pose[3:7]
        self.data.qvel[:2] = 0
        self.data.qvel[3:6] = 0
        if (abs(self.data.qvel[2]) >= MAX_SETTLING_SPEED_MPS
                or not feet_on_ground(self.model, self.data, self.foot_bodies)):
            self.contact_start = None
            return

        now = self.data.time
        if self.contact_start is None:
            self.contact_start = now
        if now - self.contact_start < FOOT_CONTACT_DURATION:
            return

        # Refresh the contact and site poses at the same state used to place the anchors.
        mujoco.mj_forward(self.model, self.data)
        if not feet_on_ground(self.model, self.data, self.foot_bodies):
            self.contact_start = None
            return
        for foot, anchor, weld in self.foot_anchors:
            # Compiled world-origin sites otherwise keep treating the anchor as the world frame.
            self.model.site_sameframe[anchor] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
            self.model.site_pos[anchor] = self.data.site_xpos[foot]
            mujoco.mju_mat2Quat(self.model.site_quat[anchor], self.data.site_xmat[foot])
            self.data.eq_active[weld] = True
        self.feet_locked_at = now
        print(f"Both feet grounded and locked at {now:.3f} s", flush=True)

    def step(self, remote):
        controller = self.controller
        # Start already in the calibrated standing pose and supply the policy transition here.
        remote.button[:] = False
        standing = controller.mode == WorkMode.STAND
        settling = (standing and self.feet_locked_at is None
                    and self.data.time - controller.mode_start >= STAND_DURATION)
        if settling:
            self.supported = False
        if (standing and self.feet_locked_at is not None and not self.depth_requested
                and self.camera.latest_frame() is not None):
            remote.button[[2, 5]] = True
            self.depth_requested = True

        joints = (self.data.qpos[self.qpos].tolist()
                  if controller.mode == WorkMode.USERWALK and len(self.frames) < FRAME_COUNT else None)
        super().step(remote)
        if controller.mode == WorkMode.STAND and self.feet_locked_at is None:
            # Settle only the height so the calibrated relationship between the two feet is preserved.
            self.data.qpos[self.qpos] = self.stance.joints
            self.data.qvel[self.qvel] = 0
            if settling:
                self.settle_feet()
        if len(self.frames) == FRAME_COUNT:
            return
        if controller.mode != WorkMode.USERWALK or controller.active_policy is not self.policy:
            self.frames.clear()
            return
        timestamp, depth = self.camera.latest
        if joints is not None and timestamp > controller.mode_start and (
                not self.frames or timestamp > self.frames[-1][0]):
            self.frames.append((timestamp, depth.copy(), self.data.xpos[self.base_id].tolist(),
                                self.data.xquat[self.base_id].tolist(), joints))


def save_depth_preview(path, depth_m, near, far):
    valid = np.isfinite(depth_m) & (depth_m > 0)
    display = np.zeros(depth_m.shape, dtype=np.uint8)
    fraction = np.clip((far - depth_m[valid]) / (far - near), 0, 1)
    display[valid] = np.rint(32 + 223 * fraction).astype(np.uint8)
    image = Image.fromarray(display)
    image.resize((image.width * 16, image.height * 16), Image.Resampling.NEAREST).save(path)


def save_capture(root, robot, policy_path, yaw_deg):
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(tempfile.mkdtemp(prefix=f"sim_{timestamp}_", dir=root))
    height, width = robot.frames[0][1].shape
    preview_near = robot.policy.config["depth_range"][0]
    preview_far = robot.policy.config["camera"]["max_distance"]
    camera = robot.policy.config["camera"]
    matrix = camera["intrinsic_matrix"]
    metadata = {
        "source": "mujoco",
        "policy": str(policy_path),
        "scene": SCENE_PATH.name,
        "base_position_m": list(robot.position),
        "base_yaw_deg": yaw_deg,
        "feet_locked_at_ms": robot.feet_locked_at * 1000,
        "stance_calibration": {
            "scene": CALIBRATION_SCENE.name,
            "speed_mps": CALIBRATION_SPEED_MPS,
            "walk_duration_s": CALIBRATION_WALK_SECONDS,
            "deceleration_duration_s": CALIBRATION_DECEL_SECONDS,
            "forward_distance_m": robot.stance.forward_distance,
            "foot_distance_m": float(np.linalg.norm(robot.stance.right_foot_position)),
            "right_foot_position_in_left_frame_m": robot.stance.right_foot_position.tolist(),
            "right_foot_orientation_in_left_frame_wxyz": robot.stance.right_foot_orientation.tolist(),
        },
        "width": width,
        "height": height,
        "joint_unit": "rad",
        "joint_names": SDK_JOINT_NAMES,
        "policy_camera": {"width": width, "height": height, "fx": matrix[0][0], "fy": matrix[1][1],
                          "cx": matrix[0][2], "cy": matrix[1][2],
                          "mount": {"position_base": camera["position_base"],
                                    "quaternion_wxyz": camera["quaternion_wxyz"]}},
        "raw_depth_dtype": "float32",
        "raw_depth_unit": "m",
        "preview_depth_range_m": [preview_near, preview_far],
        "frames": [],
    }
    try:
        for index, (timestamp, depth, position, orientation, joints) in enumerate(robot.frames, start=1):
            stem = f"depth_{index:02}"
            filename = f"{stem}.png"
            raw_filename = f"{stem}.npy"
            preview_filename = f"{stem}_preview.png"
            np.save(directory / raw_filename, depth, allow_pickle=False)
            millimetres = np.clip(np.rint(depth / DEPTH_UNITS_M), 0, 65535).astype(np.uint16)
            Image.fromarray(millimetres).save(directory / filename)
            save_depth_preview(directory / preview_filename, depth, preview_near, preview_far)
            metadata["frames"].append({
                "file": filename,
                "raw_depth_file": raw_filename,
                "preview_file": preview_filename,
                "frame_number": index,
                "timestamp_ms": timestamp * 1000,
                "timestamp_domain": "simulation",
                "depth_units_m": DEPTH_UNITS_M,
                "base_position_m": position,
                "base_orientation_wxyz": orientation,
                "joint_position_rad": joints,
            })
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return directory


def main():
    parser = argparse.ArgumentParser(description="Stand the N2, lock both feet and capture five depth-policy frames.")
    parser.add_argument("--position", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        default=(0.0, 0.0, 0.71), help="Initial base position in world metres")
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="Base heading around world Z, in degrees")
    parser.add_argument("--terrain", choices=("flat",), help=argparse.SUPPRESS)
    parser.add_argument("--duration", type=float, default=8.0, help="Simulation time in seconds")
    parser.add_argument("--headless", action="store_true", help="Run without the MuJoCo viewer")
    parser.add_argument("--output", type=Path, default=Path("captures"))
    args = parser.parse_args()
    if not all(map(math.isfinite, (*args.position, args.yaw_deg))):
        parser.error("Position and heading must be finite")
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("Duration must be positive and finite")

    try:
        model_path = depth_policy_path(DEPLOY_CONFIG, show_attention=False)
        model = load_scene(SCENE_PATH)
        with build_observation_library() as library, open_depth_policy(model_path, 1, library) as policy:
            print(f"Depth model: {model_path}", flush=True)
            stance = calibrate_stance(policy)
            robot = PositionedRobot(model, policy, args.position, args.yaw_deg, stance)
            view = nullcontext(None) if args.headless else passive_viewer(model, robot.data, None)
            run(robot, None, view, threading.Event(), args.duration, np.zeros(2), "depth", show_attention=False)
            if robot.feet_locked_at is None:
                raise RuntimeError("Simulation ended before both feet were stably grounded and locked.")
            if len(robot.frames) != FRAME_COUNT:
                raise RuntimeError("Simulation ended before it captured five frames in depth locomotion.")
            directory = save_capture(args.output, robot, model_path, args.yaw_deg)
    except (OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {FRAME_COUNT} consecutive simulated depth frames to {directory.resolve()}")


if __name__ == "__main__":
    main()
