import argparse
from contextlib import contextmanager, nullcontext
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import mujoco
import numpy as np
import yaml

from depth_policy import SDK_JOINT_NAMES
from policy_process import add_inference_argument, open_depth_policy, open_lower_body_policy
from sim_observation import build_observation_library
from sim_remote import LinuxJoystick, button_binding
from user_controller import MOTOR_PERIOD, STAND_DURATION, UserController, WorkMode


SDK_ROOT = Path(__file__).resolve().parents[1]
ROOT = SDK_ROOT.parent
DEFAULT_XML = ROOT / "simulation/mjcf/N2.xml"
DEPLOY_CONFIG = SDK_ROOT / "config/deploy.yaml"
POLICY_PATH = SDK_ROOT / "policy/n2_depth.onnx"
ATTENTION_POLICY_PATH = SDK_ROOT / "policy/n2_depth_attention.onnx"
LOWER_BODY_POLICY_PATH = SDK_ROOT / "policy/policy_user.onnx"
LOWER_BODY_CONFIG = SDK_ROOT / "config/ning_walk.yaml"
DEFAULT_BASE_HEIGHT = 0.67
OBSTACLE_START = 1.4
LANE_HALF_WIDTH = 0.8
GENTLE_SLOPE = math.tan(math.radians(12))


def depth_policy_path(config_path, show_attention):
    with config_path.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    model = config.get("depth_model") if isinstance(config, dict) else None
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"Set depth_model to a non-empty path in {config_path}")
    path = Path(model)
    path = ((SDK_ROOT if path.parts[:1] == ("policy",) else ROOT) / path).resolve()
    return ATTENTION_POLICY_PATH if show_attention and path == POLICY_PATH else path


def add_platform(world, obstacle, name, start, length, center_y, height, color):
    world.add_geom(
        default=obstacle, name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(start + length / 2, center_y, height / 2),
        size=(length / 2, LANE_HALF_WIDTH, height / 2), rgba=color,
    )


def add_ramp(world, obstacle, name, start, length, center_y, start_height, end_height, color):
    rise = end_height - start_height
    angle = math.atan2(rise, length)
    half_thickness = 0.05
    # Align the top face with the requested endpoints, including its thickness.
    world.add_geom(
        default=obstacle, name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(start + length / 2 + half_thickness * math.sin(angle), center_y,
             (start_height + end_height) / 2 - half_thickness * math.cos(angle)),
        quat=(math.cos(angle / 2), 0, -math.sin(angle / 2), 0),
        size=(math.hypot(length, rise) / 2, LANE_HALF_WIDTH, half_thickness), rgba=color,
    )


def add_stair_course(world, obstacle, step_height, tread, center_y, suffix):
    steps = 10
    color = (0.55, 0.60, 0.65, 1)
    for i in range(steps):
        top = (i + 1) * step_height
        add_platform(world, obstacle, f"stair_{i + 1}{suffix}", OBSTACLE_START + i * tread,
                     tread, center_y, top, color)
    height = steps * step_height
    stair_end = OBSTACLE_START + steps * tread
    landing_length = 0.8
    add_platform(world, obstacle, f"stair_landing{suffix}", stair_end, landing_length, center_y, height, color)
    add_ramp(world, obstacle, f"down_ramp{suffix}", stair_end + landing_length,
             height / math.tan(math.radians(20)), center_y, height, 0, (0.65, 0.55, 0.40, 1))


def add_threshold(world, obstacle, center_y):
    add_platform(world, obstacle, "threshold", OBSTACLE_START, 0.18, center_y, 0.08, (0.85, 0.63, 0.28, 1))


def add_ditch(world, obstacle, center_y):
    # The gap between the decks exposes their vertical faces and the ground below.
    lip_height, deck_length, gap_width = 0.24, 0.45, 0.30
    ramp_length = lip_height / GENTLE_SLOPE
    color = (0.52, 0.68, 0.73, 1)
    entry_deck = OBSTACLE_START + ramp_length
    exit_deck = entry_deck + deck_length + gap_width
    add_ramp(world, obstacle, "ditch_approach", OBSTACLE_START, ramp_length, center_y, 0, lip_height, color)
    add_platform(world, obstacle, "ditch_entry_deck", entry_deck, deck_length, center_y, lip_height, color)
    add_platform(world, obstacle, "ditch_exit_deck", exit_deck, deck_length, center_y, lip_height, color)
    add_ramp(world, obstacle, "ditch_exit", exit_deck + deck_length, ramp_length, center_y, lip_height, 0, color)


def add_stepping_stones(world, obstacle, center_y, *, sparse=False):
    heights = (0.46, 0.48, 0.50, 0.54, 0.54, 0.50, 0.48, 0.46)
    radius, edge_gap = 0.135, 0.06
    row_spacing = 0.50 if sparse else 0.37
    prefix = "sparse_" if sparse else ""
    deck_length = 0.45
    ramp_length = heights[0] / GENTLE_SLOPE
    deck_color = (0.51, 0.66, 0.50, 1)
    entry_deck = OBSTACLE_START + ramp_length
    first_row = entry_deck + deck_length + edge_gap + radius
    add_ramp(world, obstacle, f"{prefix}stones_approach", OBSTACLE_START, ramp_length,
             center_y, 0, heights[0], deck_color)
    add_platform(world, obstacle, f"{prefix}stones_entry_deck", entry_deck, deck_length,
                 center_y, heights[0], deck_color)
    for row, height in enumerate(heights):
        stagger = -0.08 if row % 2 == 0 else 0.08
        offsets = (0.,) if sparse else (stagger - 0.45, stagger, stagger + 0.45)
        for column, offset in enumerate(offsets, start=1):
            world.add_geom(
                default=obstacle, name=f"{prefix}stone_{row + 1}_{column}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=(first_row + row * row_spacing, center_y + offset, height / 2),
                size=(radius, height / 2, 0.0), rgba=(0.66, 0.75, 0.52, 1),
            )
    exit_deck = first_row + (len(heights) - 1) * row_spacing + radius + edge_gap
    add_platform(world, obstacle, f"{prefix}stones_exit_deck", exit_deck, deck_length,
                 center_y, heights[-1], deck_color)
    add_ramp(world, obstacle, f"{prefix}stones_exit", exit_deck + deck_length, ramp_length,
             center_y, heights[-1], 0, deck_color)


def load_model(xml, terrain, step_height):
    spec = mujoco.MjSpec.from_file(str(xml))
    obstacle = spec.find_default("obstacle")
    if terrain in ("course", "stairs"):
        add_stair_course(spec.worldbody, obstacle, step_height, tread=0.20, center_y=0.0, suffix="")
        add_stair_course(spec.worldbody, obstacle, step_height, tread=0.30, center_y=2.0, suffix="_30cm")
    if terrain == "course":
        add_threshold(spec.worldbody, obstacle, center_y=-2.0)
        add_ditch(spec.worldbody, obstacle, center_y=-4.0)
        add_stepping_stones(spec.worldbody, obstacle, center_y=4.0)
        add_stepping_stones(spec.worldbody, obstacle, center_y=6.0, sparse=True)
    elif terrain == "threshold":
        add_threshold(spec.worldbody, obstacle, center_y=0.0)
    elif terrain == "ditch":
        add_ditch(spec.worldbody, obstacle, center_y=0.0)
    elif terrain in ("stones", "sparse-stones"):
        add_stepping_stones(spec.worldbody, obstacle, center_y=0.0, sparse=terrain == "sparse-stones")
    model = spec.compile()
    model.opt.timestep = MOTOR_PERIOD
    return model


class MujocoDepth:
    def __init__(self, model, data, base_id, config):
        self.model, self.data, self.base_id = model, data, base_id
        matrix = np.asarray(config["intrinsic_matrix"])
        self.shape = config["height"], config["width"]
        rows, cols = np.indices(self.shape)
        x = (cols + 0.5 - matrix[0, 2]) / matrix[0, 0]
        y = (rows + 0.5 - matrix[1, 2]) / matrix[1, 1]
        rays = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
        self.rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        self.offset = np.asarray(config["position_base"], dtype=np.float64)
        quat = np.asarray(config["quaternion_wxyz"], dtype=np.float64)
        self.mount_rotation = np.empty(9)
        mujoco.mju_quat2Mat(self.mount_rotation, quat / np.linalg.norm(quat))
        self.mount_rotation = self.mount_rotation.reshape(3, 3)
        self.period = config["update_period"]
        self.max_depth = config["max_distance"]
        # Depth rays only hit the world geometry.
        model.geom_group[model.geom_bodyid == 0] = 5
        model.geom_group[model.geom_bodyid != 0] %= 5
        self.terrain_group = np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8)
        self.distances = np.empty(len(rays))
        self.geom_ids = np.empty(len(rays), dtype=np.int32)
        self.reset()

    def reset(self):
        self.latest = None
        self.hits_world = None
        self.next_frame = self.data.time

    def latest_frame(self):
        if self.latest is None or self.data.time - self.latest[0] > 0.2:
            return None
        return self.latest[1]

    def update(self):
        if self.data.time < self.next_frame:
            return
        data, base_id = self.data, self.base_id
        base_rotation = data.xmat[base_id].reshape(3, 3)
        origin = data.xpos[base_id] + base_rotation @ self.offset
        camera_rotation = base_rotation @ self.mount_rotation
        directions = self.rays @ camera_rotation.T
        # A finite geometry cutoff can cull the infinite ground plane by its origin.
        # Apply the camera range to each hit's optical depth instead.
        mujoco.mj_multiRay(
            self.model, data, origin, directions.ravel(), self.terrain_group, True, -1,
            self.geom_ids, self.distances, None, len(self.rays), np.inf,
        )
        depth = self.distances * self.rays[:, 2]
        valid = (depth > 0) & (depth <= self.max_depth)
        hits = origin + self.distances[:, None] * directions
        hits[~valid] = np.nan
        self.hits_world = hits.reshape(*self.shape, 3)
        image = np.where(valid, depth, 0).reshape(self.shape).astype(np.float32)
        self.latest = data.time, image
        self.next_frame += self.period


def draw_depth_points(scene, hits_world, depth, attention, token_shape, depth_range):
    scene.ngeom = 0
    if depth is None:
        return

    near, far = depth_range
    valid = np.isfinite(hits_world).all(axis=-1) & (depth >= near) & (depth <= far) & (depth > 0)
    points = hits_world[valid]
    if not len(points):
        return

    weights = np.zeros(len(points))
    if attention is not None and np.isfinite(attention).all():
        grid = attention.reshape(token_shape)
        rows = np.arange(depth.shape[0]) * grid.shape[0] // depth.shape[0]
        cols = np.arange(depth.shape[1]) * grid.shape[1] // depth.shape[1]
        weights = grid[np.ix_(rows, cols)][valid]
        weights = (weights - weights.min()) / max(weights.max() - weights.min(), 1e-8)

    points[:, 2] += 0.05  # Lift the markers above the surface for visibility.
    radii = 0.01 * (0.5 + 2.5 * weights)
    red = np.floor(weights * 7) / 7
    colors = np.column_stack((red, np.zeros_like(red), 1 - red, np.ones_like(red))).astype(np.float32)
    identity = np.eye(3).ravel()
    count = min(len(points), scene.maxgeom)
    for i in range(count):
        mujoco.mjv_initGeom(scene.geoms[i], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radii[i]),
                            points[i], identity, colors[i])
    scene.ngeom = count


class MujocoRobot:
    def __init__(self, model, policy, base_height, lower_body_policy=None):
        self.model, self.data, self.policy = model, mujoco.MjData(model), policy
        self.base_height = base_height
        self.lower_body_policy = lower_body_policy
        self.base_id = model.body("base_link").id
        joints = [model.joint(name) for name in SDK_JOINT_NAMES]
        self.qpos = np.array([joint.qposadr.item() for joint in joints])
        self.qvel = np.array([joint.dofadr.item() for joint in joints])
        self.actuators = np.array([model.actuator(name.removesuffix("_joint")).id for name in SDK_JOINT_NAMES])
        self.camera = MujocoDepth(model, self.data, self.base_id, policy.config["camera"])
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = self.base_height
        self.data.qpos[self.qpos] = self.policy.stand_pos
        self.support_pose = self.data.qpos[:7].copy()
        self.supported = True
        self.camera.reset()
        self.depth_sample = None
        self.policy_depth_sample = None
        self.controller = UserController(self, self.policy, self.camera, self.lower_body_policy)
        mujoco.mj_forward(self.model, self.data)

    def set_joint(self, target, kp, kd):
        torque = kp * (target - self.data.qpos[self.qpos]) - kd * self.data.qvel[self.qvel]
        limits = self.model.actuator_ctrlrange[self.actuators]
        self.data.ctrl[self.actuators] = np.clip(torque, limits[:, 0], limits[:, 1])

    def step(self, remote):
        data = self.data
        mujoco.mj_step1(self.model, data)
        self.camera.update()
        orientation = data.sensor("orientation").data[[1, 2, 3, 0]]
        gyro = data.sensor("angular-velocity").data
        previous_attention = self.policy.attention
        self.controller.process(data.qpos[self.qpos], data.qvel[self.qvel], orientation, gyro, remote, data.time)
        previous_sample = self.policy_depth_sample
        if self.controller.policy_sampled:
            self.policy_depth_sample = self.camera.hits_world, self.camera.latest_frame()
        attention = self.policy.attention
        if self.controller.mode != WorkMode.USERWALK or self.controller.active_policy is not self.policy:
            self.depth_sample = None
        elif attention is not None and attention is not previous_attention:
            sample = self.policy_depth_sample if self.policy.inference_frames == 1 else previous_sample
            self.depth_sample = (*sample, attention)

        mujoco.mj_step2(self.model, data)
        if self.controller.mode == WorkMode.USERWALK:
            self.supported = False
        if self.supported:
            data.qpos[:7] = self.support_pose
            data.qvel[:6] = 0


def scripted_remote(sim_time, command, policy, policy_button):
    """Exercise the same button transitions when nobody is driving the simulation."""
    buttons = np.zeros(14, dtype=bool)
    if sim_time < 0.1:
        buttons[9] = True
    elif 0.2 <= sim_time < 0.3:
        buttons[[2, 10]] = True
    elif STAND_DURATION + 0.3 <= sim_time < STAND_DURATION + 0.4:
        buttons[[2, policy_button]] = True
    axes = (command / policy.command_gain[[2, 0]]).clip(-1, 1)
    return SimpleNamespace(button=buttons, axes=axes)


@contextmanager
def passive_viewer(model, data, key_callback):
    from mujoco import viewer

    running = set(threading.enumerate())
    handle = viewer.launch_passive(model, data, key_callback=key_callback)
    render_threads = set(threading.enumerate()) - running
    try:
        yield handle
    finally:
        handle.close()
        # Let GLFW finish tearing down its context before Python exits.
        for thread in render_threads:
            thread.join()


def main():
    parser = argparse.ArgumentParser(description="Run the N2 depth deployment controller in MuJoCo.")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--terrain", choices=("course", "flat", "stairs", "threshold", "ditch", "stones", "sparse-stones"),
                        default="course", help="Combined obstacle course (default) or a standalone terrain")
    parser.add_argument("--step-height", type=float, default=0.10)
    parser.add_argument("--base-height", type=float, default=DEFAULT_BASE_HEIGHT)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-vis-attention", action="store_true", help="Hide the ground depth points")
    parser.add_argument("--duration", type=float, help="Simulation time in seconds")
    input_mode = parser.add_mutually_exclusive_group()
    input_mode.add_argument("--joystick", action="store_true", default=True, help="Use a Linux joystick (default)")
    input_mode.add_argument("--no-joystick", action="store_false", dest="joystick",
                            help="Run a scripted controller test")
    parser.add_argument("--vx", type=float, default=0.0, help="Scripted forward command in m/s")
    parser.add_argument("--yaw", type=float, default=0.0, help="Scripted yaw command in rad/s")
    parser.add_argument("--policy", choices=("depth", "legs"), default="depth",
                        help="Policy selected by --no-joystick")
    parser.add_argument("--joystick-device", default="/dev/input/js0")
    parser.add_argument("--joystick-button-map", type=button_binding, action="append", default=[])
    parser.add_argument("--joystick-forward-axis", type=int, choices=range(256), default=1, metavar="AXIS")
    parser.add_argument("--joystick-yaw-axis", type=int, choices=range(256), default=3, metavar="AXIS")
    parser.add_argument("--joystick-forward-sign", type=int, choices=(-1, 1), default=-1)
    parser.add_argument("--joystick-yaw-sign", type=int, choices=(-1, 1), default=-1)
    parser.add_argument("--joystick-debug", action="store_true")
    add_inference_argument(parser)
    args = parser.parse_args()
    positive = (args.step_height, args.base_height) + (() if args.duration is None else (args.duration,))
    if any(not math.isfinite(x) or x <= 0 for x in positive):
        parser.error("step height, base height and duration must be positive and finite")
    if not math.isfinite(args.vx) or not math.isfinite(args.yaw):
        parser.error("scripted commands must be finite")
    show_attention = not args.headless and not args.no_vis_attention
    try:
        policy_path = depth_policy_path(DEPLOY_CONFIG, show_attention)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    duration = args.duration if args.duration is not None else (math.inf if args.joystick else 8.0)
    reset = threading.Event()

    def on_key(key):
        if key == ord("R"):
            reset.set()

    try:
        source = LinuxJoystick(
            args.joystick_device, args.joystick_forward_axis, args.joystick_yaw_axis,
            args.joystick_forward_sign, args.joystick_yaw_sign,
            args.joystick_button_map, args.joystick_debug,
        ) if args.joystick else nullcontext(None)
        with source as joystick, build_observation_library() as observation_library, \
                open_depth_policy(policy_path, args.inference_frames, observation_library) as policy, \
                open_lower_body_policy(LOWER_BODY_POLICY_PATH, LOWER_BODY_CONFIG, args.inference_frames,
                                       observation_library) as lower_body_policy:
            print(f"Depth model: {policy_path}", flush=True)
            model = load_model(args.xml, args.terrain, args.step_height)
            robot = MujocoRobot(model, policy, args.base_height, lower_body_policy)
            view = nullcontext(None) if args.headless else passive_viewer(model, robot.data, on_key)
            run(robot, joystick, view, reset, duration, np.array([args.yaw, args.vx]), args.policy, show_attention)
    except OSError as error:
        parser.exit(1, f"{error}\nUse --joystick-device to select a joystick or --no-joystick for a scripted run.\n")
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


def run(robot, joystick, view, reset, duration, command, scripted_policy, show_attention):
    start = time.monotonic()
    ticks = 0
    token_shape = robot.policy.config.get("attention_token_shape") if show_attention else None
    depth_range = robot.policy.config["depth_range"]
    policy, button = ((robot.policy, 5) if scripted_policy == "depth" else (robot.lower_body_policy, 6))
    with view as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = robot.base_id
                if token_shape is not None:
                    viewer.cam.distance = 3.0
                    viewer.cam.azimuth = 135
                    viewer.cam.elevation = -20
                viewer.opt.geomgroup[5] = 1
        try:
            while ticks * MOTOR_PERIOD < duration and (viewer is None or viewer.is_running()):
                with viewer.lock() if viewer is not None else nullcontext():
                    if reset.is_set():
                        reset.clear()
                        robot.reset()
                    remote = (joystick.poll() if joystick is not None else
                              scripted_remote(robot.data.time, command, policy, button))
                    robot.step(remote)
                    if viewer is not None and token_shape is not None and (ticks + 1) % 8 == 0:
                        sample = robot.depth_sample or (robot.camera.hits_world, robot.camera.latest_frame(), None)
                        draw_depth_points(viewer.user_scn, *sample, token_shape, depth_range)
                ticks += 1
                if viewer is not None and ticks % 8 == 0:
                    viewer.sync()
                if viewer is not None or joystick is not None or robot.policy.inference_frames > 1:
                    time.sleep(max(0.0, start + ticks * MOTOR_PERIOD - time.monotonic()))
        except KeyboardInterrupt:
            pass
    position = robot.data.qpos[:3]
    print(f"Simulated {ticks * MOTOR_PERIOD:.3f} s in {time.monotonic() - start:.3f} s. "
          f"Base position {position.round(3).tolist()}", flush=True)


if __name__ == "__main__":
    main()
