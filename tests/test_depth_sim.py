import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "noetix_sdk_release/src"))
from depth_policy import DepthPolicy
from lower_body_policy import LEG_JOINTS, LowerBodyPolicy
from sim2sim import (
    ATTENTION_POLICY_PATH, DEFAULT_BASE_HEIGHT, DEFAULT_XML, LOWER_BODY_CONFIG, LOWER_BODY_POLICY_PATH, POLICY_PATH,
    MujocoDepth, MujocoRobot, depth_policy_path, draw_depth_points, load_model,
)
from sim_remote import EVENT, LinuxJoystick, button_binding
from sim_observation import build_observation_library
from user_controller import MOTOR_PERIOD, STAND_DURATION, WorkMode


def surface_height(model, data, x, y):
    distance = mujoco.mj_ray(model, data, np.array([x, y, 3.]), np.array([0., 0., -1.]),
                             None, True, -1, np.empty(1, dtype=np.int32), None)
    return 3.0 - distance


class DepthSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        library = build_observation_library()
        cls.observation_library = library.__enter__()
        cls.addClassCleanup(library.__exit__, None, None, None)

    def test_cpp_observation_history_and_reset(self):
        depth_policy = DepthPolicy(POLICY_PATH, self.observation_library)
        legs = LowerBodyPolicy(LOWER_BODY_POLICY_PATH, LOWER_BODY_CONFIG, self.observation_library)
        for step in range(30):
            first = step in (0, 15)
            if first:
                depth_policy.reset()
                legs.reset()
            depth = np.full((16, 24), 0.8 + 0.02 * step, dtype=np.float32)
            joints = np.linspace(-0.08, 0.1, 18).astype(np.float32)
            position = depth_policy.stand_pos + joints * np.cos(step / 4)
            velocity = joints * np.sin(step / 4)
            orientation = [0, 0, 0, 1]
            gyro = np.array([0.07, -0.11, 0.1])
            command = np.array([1.1, 0.0, -0.2])
            prior_actions = depth_policy.last_action.copy(), legs.last_action.copy()
            prior_proprio, prior_legs = depth_policy.proprio.copy(), legs.history.copy()
            prior_velocity = depth_policy.velocity.copy()

            for policy in (depth_policy, legs):
                target = policy.step(position, velocity, orientation, gyro, command, depth)
                self.assertEqual(target.shape, (18,))
                self.assertTrue(np.isfinite(target).all())

            proprio = depth_policy.proprio[0]
            np.testing.assert_array_equal(proprio[-1, 45:], prior_actions[0])
            np.testing.assert_array_equal(legs.history[-1, 29:], prior_actions[1])
            np.testing.assert_array_equal(proprio[-1, 3:6], [0, 0, -1])
            np.testing.assert_allclose(legs.history[-1, :3], command)
            np.testing.assert_array_equal(depth_policy.observation.sampled_depth[0, -1], depth)
            if first:
                np.testing.assert_array_equal(proprio, np.repeat(proprio[-1:], 5, axis=0))
                np.testing.assert_array_equal(legs.history, np.repeat(legs.history[-1:], 5, axis=0))
                np.testing.assert_array_equal(depth_policy.observation.sampled_depth[0],
                                              np.repeat(depth[None], 5, axis=0))
                np.testing.assert_array_equal(depth_policy.velocity[0, :-1], np.zeros((3, 3)))
            else:
                np.testing.assert_array_equal(proprio[:-1], prior_proprio[0, 1:])
                np.testing.assert_array_equal(legs.history[:-1], prior_legs[1:])
                np.testing.assert_array_equal(depth_policy.velocity[0, :-1], prior_velocity[0, 1:])
                sampled_steps = np.maximum(step - np.arange(12, -1, -3), 0 if step < 15 else 15)
                np.testing.assert_allclose(depth_policy.observation.sampled_depth[0, :, 0, 0],
                                           0.8 + 0.02 * sampled_steps)

    def test_window_uses_the_configured_depth_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "deploy.yaml"
            config.write_text("depth_model: policy/n2_depth.onnx\n", encoding="utf-8")
            self.assertEqual(depth_policy_path(config, show_attention=True), ATTENTION_POLICY_PATH)
            self.assertEqual(depth_policy_path(config, show_attention=False), POLICY_PATH)

            config.write_text("depth_model: policy/custom model.onnx\n", encoding="utf-8")
            custom = POLICY_PATH.with_name("custom model.onnx")
            self.assertEqual(depth_policy_path(config, show_attention=True), custom)
            self.assertEqual(depth_policy_path(config, show_attention=False), custom)

            absolute = Path(temp) / "absolute.onnx"
            config.write_text(f"depth_model: {absolute}\n", encoding="utf-8")
            self.assertEqual(depth_policy_path(config, show_attention=True), absolute)

    def test_async_policy_holds_targets_and_uses_sampled_depth(self):
        for frames in range(2, 6):
            with self.subTest(frames=frames):
                policy = DepthPolicy(ATTENTION_POLICY_PATH, self.observation_library)
                policy.inference_frames = frames
                policy.submit = Mock()
                policy.poll = Mock(return_value=None)
                model = load_model(DEFAULT_XML, "flat", 0.1)
                robot = MujocoRobot(model, policy, DEFAULT_BASE_HEIGHT)
                robot.set_joint = Mock(wraps=robot.set_joint)
                remote = SimpleNamespace(button=np.zeros(14, dtype=bool), axes=np.zeros(2))
                robot.controller.set_mode(WorkMode.USERWALK, policy.stand_pos, robot.data.time)
                target = policy.stand_pos + 0.01
                attention = np.ones((1, 1, 96))

                def complete():
                    policy.attention = attention
                    return target

                robot.step(remote)
                hits, depth = robot.camera.hits_world, robot.camera.latest_frame()
                self.assertIs(policy.submit.call_args.args[-1], depth)
                np.testing.assert_array_equal(robot.controller.walk_target, policy.stand_pos)

                policy.poll.side_effect = complete
                robot.camera.next_frame = robot.data.time
                for _ in range(1, frames):
                    robot.step(remote)
                    np.testing.assert_array_equal(robot.controller.walk_target, policy.stand_pos)
                self.assertEqual(policy.poll.call_count, 1)
                self.assertIsNot(robot.camera.hits_world, hits)

                robot.step(remote)
                self.assertEqual(policy.submit.call_count, 1)
                self.assertEqual(robot.set_joint.call_count, frames + 1)
                np.testing.assert_array_equal(robot.controller.walk_target, target)
                for actual, captured in zip(robot.depth_sample, (hits, depth, attention)):
                    self.assertIs(actual, captured)

    def test_attention_points_use_the_inference_frame(self):
        policy = DepthPolicy(ATTENTION_POLICY_PATH, self.observation_library)
        baseline = DepthPolicy(POLICY_PATH, self.observation_library)
        robot = MujocoRobot(load_model(DEFAULT_XML, "flat", 0.1), policy, DEFAULT_BASE_HEIGHT)
        remote = SimpleNamespace(button=np.zeros(14, dtype=bool), axes=np.zeros(2))
        robot.controller.set_mode(WorkMode.USERWALK, policy.stand_pos, robot.data.time)
        joint_pos = robot.data.qpos[robot.qpos]
        joint_vel = robot.data.qvel[robot.qvel]
        quat = robot.data.sensor("orientation").data[[1, 2, 3, 0]]
        gyro = robot.data.sensor("angular-velocity").data.copy()

        robot.step(remote)
        sample = robot.depth_sample
        hits, depth, attention = sample
        self.assertIs(hits, robot.camera.hits_world)
        np.testing.assert_array_equal(depth, policy.depth[0, -1])
        self.assertEqual(attention.shape, (1, 1, 96))
        self.assertTrue(np.isfinite(attention).all())
        target = baseline.step(joint_pos, joint_vel, quat, gyro, np.zeros(3, dtype=np.float32), depth)
        np.testing.assert_array_equal(robot.controller.walk_target, target)
        np.testing.assert_array_equal(policy.velocity, baseline.velocity)

        robot.camera.next_frame = robot.data.time
        robot.step(remote)
        self.assertIsNot(robot.camera.hits_world, hits)
        self.assertIs(robot.depth_sample, sample)
        robot.reset()
        self.assertIsNone(robot.depth_sample)

    def test_depth_points_use_attention_colors_and_valid_range(self):
        model = mujoco.MjModel.from_xml_string("<mujoco/>")
        scene = mujoco.MjvScene(model, maxgeom=4)
        depth = np.array([[0.5, 1.0], [0.0, 3.0]])
        hits = np.array([[[0., 0., 0.], [1., 0., 0.]], [[0., 1., 0.], [1., 1., 0.]]])
        draw_depth_points(scene, hits, depth, np.array([0.1, 0.9, 0.4, 0.3]), (2, 2), (0.3, 2.0))
        self.assertEqual(scene.ngeom, 2)
        np.testing.assert_array_equal(scene.geoms[0].rgba, [0., 0., 1., 1.])
        np.testing.assert_array_equal(scene.geoms[1].rgba, [1., 0., 0., 1.])
        np.testing.assert_allclose(scene.geoms[1].pos, [1., 0., 0.05])
        self.assertGreater(scene.geoms[1].size[0], scene.geoms[0].size[0])
        np.testing.assert_array_equal(hits[..., 2], 0)

    def test_stairs_join_the_landing_and_downhill_ramp(self):
        model = load_model(DEFAULT_XML, "stairs", 0.10)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        slope = math.tan(math.radians(20))

        for tread, center_y, suffix in ((0.20, 0.0, ""), (0.30, 2.0, "_30cm")):
            first_edge = 1.4 + tread
            stair_end = 1.4 + 10 * tread
            ramp_start = stair_end + 0.8
            ramp_end = ramp_start + 1.0 / slope
            for i in range(1, 11):
                with self.subTest(tread=tread, stair=i):
                    stair = model.geom(f"stair_{i}{suffix}")
                    self.assertAlmostEqual(2 * stair.size[0], tread)
                    self.assertAlmostEqual(stair.pos[1], center_y)
            for x, expected in (
                (first_edge - 0.001, 0.10), (first_edge + 0.001, 0.20),
                (stair_end - 0.001, 1.0), (stair_end + 0.001, 1.0),
                (ramp_start - 0.001, 1.0), (ramp_start + 0.001, 1.0 - 0.001 * slope),
                (ramp_end - 0.001, 0.001 * slope), (ramp_end + 0.001, 0.0),
            ):
                with self.subTest(tread=tread, x=x):
                    self.assertAlmostEqual(surface_height(model, data, x, center_y), expected, places=6)

            for x, expected in ((1.5, 0.10), (stair_end + 0.4, 1.0), (ramp_start + 1.0, 1.0 - slope)):
                for offset, height in ((-0.81, 0.0), (-0.79, expected), (0.79, expected), (0.81, 0.0)):
                    with self.subTest(tread=tread, x=x, y=center_y + offset):
                        self.assertAlmostEqual(surface_height(model, data, x, center_y + offset), height, places=6)

    def test_obstacle_course_has_continuous_ramps_and_open_gaps(self):
        model = load_model(DEFAULT_XML, "course", 0.10)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertAlmostEqual(surface_height(model, data, 1.49, -2.0), 0.08)
        self.assertAlmostEqual(surface_height(model, data, 1.39, -2.0), 0.0)
        self.assertAlmostEqual(surface_height(model, data, 1.59, -2.0), 0.0)

        slope = math.tan(math.radians(12))
        start, deck, gap_width = 1.4, 0.45, 0.30
        length = 0.24 / slope
        gap_start = start + length + deck
        gap_end = gap_start + gap_width
        ditch_exit = gap_end + deck
        stone_ramp = 0.46 / slope
        first_stone = model.geom("stone_1_2")
        last_stone = model.geom("stone_8_2")
        stones_exit = last_stone.pos[0] + last_stone.size[0] + 0.06 + deck
        for x, y, run, bottom, top in (
            (start, -4.0, length, 0.0, 0.24),
            (ditch_exit, -4.0, length, 0.24, 0.0),
            (start, 4.0, stone_ramp, 0.0, 0.46),
            (stones_exit, 4.0, stone_ramp, 0.46, 0.0),
        ):
            for fraction in (-0.001, 0.001, 0.25, 0.75, 0.999, 1.001):
                expected = bottom + np.clip(fraction, 0, 1) * (top - bottom)
                with self.subTest(x=x, y=y, fraction=fraction):
                    self.assertAlmostEqual(surface_height(model, data, x + fraction * run, y), expected, places=6)

        for x, height in ((gap_start - 0.001, 0.24), (gap_start + 0.001, 0.0),
                          (gap_end - 0.001, 0.0), (gap_end + 0.001, 0.24)):
            self.assertAlmostEqual(surface_height(model, data, x, -4.0), height)
        for direction, wall in ((-1., "ditch_entry_deck"), (1., "ditch_exit_deck")):
            for height in (0.01, 0.12, 0.23):
                hit = np.empty(1, dtype=np.int32)
                distance = mujoco.mj_ray(model, data, np.array([(gap_start + gap_end) / 2, -4., height]),
                                         np.array([direction, 0., 0.]), None, True, -1, hit, None)
                self.assertEqual(hit[0], model.geom(wall).id)
                self.assertAlmostEqual(distance, gap_width / 2)

        second_stone = model.geom("stone_2_2")
        adjacent_stone = model.geom("stone_1_3")
        highest_stone = model.geom("stone_4_2")
        self.assertAlmostEqual(second_stone.pos[0] - first_stone.pos[0], 0.37)
        self.assertAlmostEqual(adjacent_stone.pos[1] - first_stone.pos[1], 0.45)
        self.assertAlmostEqual(surface_height(model, data, *first_stone.pos[:2]), 0.46)
        self.assertAlmostEqual(surface_height(model, data, *second_stone.pos[:2]), 0.48)
        self.assertAlmostEqual(surface_height(model, data, *highest_stone.pos[:2]), 0.54)
        self.assertNotEqual(first_stone.pos[1], second_stone.pos[1])
        gap = (first_stone.pos[:2] + second_stone.pos[:2]) / 2
        self.assertAlmostEqual(surface_height(model, data, *gap), 0.0)

        sparse_names = [f"sparse_stone_{row}_1" for row in range(1, 9)]
        actual = {model.geom(i).name for i in range(model.ngeom) if model.geom(i).name.startswith("sparse_stone_")}
        self.assertEqual(actual, set(sparse_names))
        centers = np.array([model.geom(name).pos[:2] for name in sparse_names])
        np.testing.assert_allclose(centers[:, 1], 6.0)
        np.testing.assert_allclose(np.diff(centers[:, 0]), 0.50)
        self.assertAlmostEqual(surface_height(model, data, *centers[3]), 0.54)
        gap = (centers[0] + centers[1]) / 2
        self.assertAlmostEqual(surface_height(model, data, *gap), 0.0)
        self.assertAlmostEqual(surface_height(model, data, start + stone_ramp / 2, 6.), 0.23)
        sparse_exit = centers[-1, 0] + model.geom(sparse_names[-1]).size[0] + 0.06 + deck
        self.assertAlmostEqual(surface_height(model, data, sparse_exit + stone_ramp / 2, 6.), 0.23)

    def test_new_terrain_can_be_loaded_standalone_and_seen_by_depth_camera(self):
        policy = DepthPolicy(POLICY_PATH, self.observation_library)
        for terrain, geom in (("threshold", "threshold"), ("ditch", "ditch_entry_deck"),
                              ("stones", "stone_3_2"), ("sparse-stones", "sparse_stone_3_1")):
            with self.subTest(terrain=terrain):
                model = load_model(DEFAULT_XML, terrain, 0.10)
                robot = MujocoRobot(model, policy, DEFAULT_BASE_HEIGHT)
                obstacle = model.geom(geom)
                self.assertLess(abs(obstacle.pos[1]), 0.10)
                self.assertNotEqual(obstacle.contype.item(), 0)
                config = dict(policy.config["camera"], position_base=[0., 0., 0.],
                              quaternion_wxyz=[0., 1., 0., 0.])
                robot.data.qpos[:2] = obstacle.pos[:2]
                mujoco.mj_forward(model, robot.data)
                camera = MujocoDepth(model, robot.data, robot.base_id, config)
                camera.update()
                hit = camera.geom_ids.reshape(camera.shape) == obstacle.id
                self.assertTrue(np.any(hit & (camera.latest_frame() > 0)))

    def test_gamepad_events_drive_the_deployment_controller(self):
        policy = DepthPolicy(POLICY_PATH, self.observation_library)
        legs = LowerBodyPolicy(LOWER_BODY_POLICY_PATH, LOWER_BODY_CONFIG, self.observation_library)
        robot = MujocoRobot(load_model(DEFAULT_XML, "flat", 0.1), policy, DEFAULT_BASE_HEIGHT, legs)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "joystick"
            os.mkfifo(path)
            with LinuxJoystick(path) as joystick, path.open("wb", buffering=0) as device:
                def button(index, pressed):
                    device.write(EVENT.pack(0, pressed, 0x01, index))

                button(9, 1)
                robot.step(joystick.poll())
                self.assertEqual(robot.controller.mode, WorkMode.DEFAULT)
                button(7, 1)
                robot.step(joystick.poll())
                self.assertEqual(robot.controller.mode, WorkMode.LIE)
                button(7, 0)
                button(4, 1)
                button(6, 1)
                robot.step(joystick.poll())
                self.assertEqual(robot.controller.mode, WorkMode.STAND)
                button(6, 0)
                for _ in range(round(STAND_DURATION / MOTOR_PERIOD) + 1):
                    robot.step(joystick.poll())
                device.write(EVENT.pack(0, -8192, 0x82, 1))
                device.write(EVENT.pack(0, -16384, 0x02, 3))
                button(2, 1)
                mapped = joystick.poll()
                np.testing.assert_allclose(mapped.axes, [0.5, 0.25])
                robot.step(mapped)
                self.assertEqual(robot.controller.mode, WorkMode.USERWALK)
                self.assertFalse(policy.first_step)
                self.assertFalse(robot.supported)
                np.testing.assert_allclose(policy.proprio[0, -1, 6:9], [0.25, 0., 0.3])
                target = robot.controller.walk_target.copy()
                device.write(EVENT.pack(0, 0, 0x02, 3))
                for _ in range(robot.controller.decimation - 1):
                    robot.step(joystick.poll())
                np.testing.assert_array_equal(robot.controller.walk_target, target)
                robot.step(joystick.poll())
                self.assertFalse(np.array_equal(robot.controller.walk_target, target))
                for _ in range(round(1.5 / MOTOR_PERIOD)):
                    robot.step(joystick.poll())
                self.assertGreater(robot.data.qpos[0], 0.1)
                self.assertGreater(robot.data.qpos[2], 0.45)
                self.assertTrue(np.isfinite(policy.velocity).all())

                button(2, 0)
                button(3, 1)
                with patch.object(robot.camera, "latest_frame", return_value=None):
                    robot.step(joystick.poll())
                    self.assertIs(robot.controller.active_policy, legs)
                    self.assertEqual(robot.controller.mode, WorkMode.USERWALK)
                    self.assertEqual(robot.controller.decimation, 10)
                    self.assertEqual(legs.history.shape, (5, 39))
                    np.testing.assert_array_equal(legs.history, np.repeat(legs.history[-1:], 5, axis=0))
                    np.testing.assert_allclose(legs.history[-1, :3], [0.5, 0, 0])
                    arms = np.setdiff1d(np.arange(18), LEG_JOINTS)
                    np.testing.assert_array_equal(robot.controller.walk_target[arms], legs.stand_pos[arms])
                    button(3, 0)
                    button(2, 1)
                    robot.step(joystick.poll())
                    self.assertIs(robot.controller.active_policy, legs)
                    button(2, 0)
                    robot.step(joystick.poll())
                button(2, 1)
                robot.step(joystick.poll())
                self.assertIs(robot.controller.active_policy, policy)
                self.assertEqual(robot.controller.decimation, 10)
                np.testing.assert_array_equal(legs.history, 0)

                button(11, 1)
                robot.step(joystick.poll())
                self.assertEqual(robot.controller.mode, WorkMode.STAND)

    def test_fall_protection_disables_control_and_requires_a_fresh_press(self):
        policy = DepthPolicy(POLICY_PATH, self.observation_library)
        legs = LowerBodyPolicy(LOWER_BODY_POLICY_PATH, LOWER_BODY_CONFIG, self.observation_library)
        robot = MujocoRobot(load_model(DEFAULT_XML, "flat", 0.1), policy, DEFAULT_BASE_HEIGHT, legs)
        remote = SimpleNamespace(button=np.zeros(14, dtype=bool), axes=np.zeros(2))

        def set_tilt(degrees):
            half_angle = math.radians(degrees) / 2
            horizontal = math.sin(half_angle) / math.sqrt(2)
            robot.data.qpos[3:7] = [math.cos(half_angle), horizontal, horizontal, 0.0]

        robot.controller.set_mode(WorkMode.USERWALK, policy.stand_pos, robot.data.time)
        robot.controller.walk_target = policy.stand_pos
        robot.controller.policy_tick = 1
        robot.supported = False

        set_tilt(44.9)
        robot.step(remote)
        self.assertEqual(robot.controller.mode, WorkMode.USERWALK)
        self.assertEqual(robot.controller.policy_tick, 2)

        set_tilt(45.1)
        robot.data.qvel[robot.qvel] = 0.5
        robot.step(remote)
        self.assertEqual(robot.controller.mode, WorkMode.DEFAULT)
        self.assertEqual(robot.controller.policy_tick, 2)
        np.testing.assert_allclose(robot.data.ctrl[robot.actuators], -0.05)

        remote.button[9] = True
        set_tilt(60)
        robot.step(remote)
        self.assertEqual(robot.controller.mode, WorkMode.DEFAULT)
        set_tilt(0)
        robot.step(remote)
        self.assertEqual(robot.controller.mode, WorkMode.DEFAULT)
        remote.button[9] = False
        remote.button[11] = True
        robot.step(remote)
        self.assertEqual(robot.controller.mode, WorkMode.DEFAULT)
        remote.button[11] = False
        remote.button[9] = True
        robot.step(remote)
        self.assertEqual(robot.controller.mode, WorkMode.LIE)

        robot.controller.process(robot.data.qpos[robot.qpos], robot.data.qvel[robot.qvel],
                                 np.zeros(4), np.zeros(3), remote, robot.data.time)
        self.assertEqual(robot.controller.mode, WorkMode.DEFAULT)

        robot.controller.set_mode(WorkMode.USERWALK, policy.stand_pos, robot.data.time, legs)
        set_tilt(50)
        robot.data.qvel[robot.qvel] = 0.5
        robot.step(remote)
        self.assertEqual(robot.controller.mode, WorkMode.DEFAULT)
        np.testing.assert_allclose(robot.data.ctrl[robot.actuators], -0.05)

    def test_joystick_override_and_disconnect(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "joystick"
            os.mkfifo(path)
            with LinuxJoystick(path, button_map=[button_binding("11=1")]) as joystick:
                with path.open("wb", buffering=0) as device:
                    device.write(EVENT.pack(0, 1, 0x81, 1))
                    self.assertTrue(joystick.poll().button[11])
                with self.assertRaisesRegex(OSError, "disconnected"):
                    joystick.poll()

    def test_mujoco_depth_projects_to_optical_axis_and_expires(self):
        policy = DepthPolicy(POLICY_PATH, self.observation_library)
        robot = MujocoRobot(load_model(DEFAULT_XML, "flat", 0.1), policy, DEFAULT_BASE_HEIGHT)
        config = dict(policy.config["camera"], position_base=[0., 0., 0.], quaternion_wxyz=[0., 1., 0., 0.])
        camera = MujocoDepth(robot.model, robot.data, robot.base_id, config)
        camera.update()
        first = camera.latest_frame()
        self.assertEqual(first.shape, (16, 24))
        np.testing.assert_allclose(first, DEFAULT_BASE_HEIGHT)
        robot.data.qpos[2] += 0.1
        mujoco.mj_forward(robot.model, robot.data)
        robot.data.time = 0.01
        camera.update()
        self.assertIs(camera.latest_frame(), first)
        robot.data.time = 0.02
        camera.update()
        np.testing.assert_allclose(camera.latest_frame(), DEFAULT_BASE_HEIGHT + 0.1)
        robot.data.time = 0.23
        self.assertIsNone(camera.latest_frame())

    def test_mujoco_depth_finds_ground_far_from_world_origin(self):
        policy = DepthPolicy(POLICY_PATH, self.observation_library)
        model = load_model(DEFAULT_XML, "stairs", 0.1)
        robot = MujocoRobot(model, policy, DEFAULT_BASE_HEIGHT)
        robot.data.qpos[:2] = [9.0, 0.0]
        mujoco.mj_forward(model, robot.data)

        robot.camera.update()
        depth = robot.camera.latest_frame()
        near, far = policy.config["depth_range"]
        valid = (depth >= near) & (depth <= far)
        self.assertGreater(np.count_nonzero(valid), depth.size // 2)
        np.testing.assert_allclose(robot.camera.hits_world[valid, 2], 0.0, atol=1e-6)
