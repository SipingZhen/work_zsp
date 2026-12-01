from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco
import numpy as np
from PIL import Image

from camera_pose import ROBOT_XML, estimate_camera_pose, rotation_difference
from sim_capture import (
    DEPLOY_CONFIG, FOOT_CONTACT_DURATION, FRAME_COUNT, MOTOR_PERIOD, SCENE_PATH,
    PositionedRobot, WorkMode, build_observation_library, calibrate_stance, depth_policy_path,
    feet_on_ground, load_scene, open_depth_policy, relative_foot_pose, save_capture, SDK_JOINT_NAMES,
)
from sim2sim import scripted_remote


class FootLockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        resources = ExitStack()
        cls.addClassCleanup(resources.close)
        library = resources.enter_context(build_observation_library())
        cls.policy_path = depth_policy_path(DEPLOY_CONFIG, show_attention=False)
        cls.policy = resources.enter_context(open_depth_policy(cls.policy_path, 1, library))
        cls.stance = calibrate_stance(cls.policy)

    def make_robot(self):
        return PositionedRobot(load_scene(SCENE_PATH), self.policy, (0.6, 0.2, 0.67), 35, self.stance)

    def test_depth_mode_waits_for_both_foot_locks(self):
        robot = self.make_robot()
        command = np.zeros(2)
        anchor_rotation = np.empty(9)
        locked_while_standing = False
        for _ in range(round(4 / MOTOR_PERIOD)):
            robot.step(scripted_remote(robot.data.time, command, robot.policy, 5))
            if robot.feet_locked_at is None:
                self.assertNotEqual(robot.controller.mode, WorkMode.USERWALK)
                self.assertFalse(robot.data.eq_active.any())
                continue
            if not locked_while_standing:
                self.assertEqual(robot.controller.mode, WorkMode.STAND)
                self.assertTrue(feet_on_ground(robot.model, robot.data, robot.foot_bodies))
                self.assertGreaterEqual(robot.feet_locked_at - robot.contact_start, FOOT_CONTACT_DURATION)
                displacement, orientation = relative_foot_pose(robot.data, robot.foot_sites)
                np.testing.assert_allclose(displacement, self.stance.right_foot_position, atol=1e-8)
                self.assertAlmostEqual(abs(orientation @ self.stance.right_foot_orientation), 1.0, places=8)
                locked_while_standing = True
            for foot, anchor, weld in robot.foot_anchors:
                self.assertTrue(robot.data.eq_active[weld])
                np.testing.assert_allclose(robot.data.site_xpos[foot], robot.model.site_pos[anchor], atol=1e-4)
                mujoco.mju_quat2Mat(anchor_rotation, robot.model.site_quat[anchor])
                np.testing.assert_allclose(robot.data.site_xmat[foot], anchor_rotation, atol=1e-3)

        self.assertTrue(locked_while_standing)
        self.assertGreater(self.stance.forward_distance, 0.1)
        self.assertEqual(robot.controller.mode, WorkMode.USERWALK)
        self.assertEqual(len(robot.frames), FRAME_COUNT)
        self.assertTrue(all(frame[0] > robot.controller.mode_start for frame in robot.frames))
        with TemporaryDirectory() as root:
            directory = save_capture(Path(root), robot, self.policy_path, 35)
            metadata = json.loads((directory / "metadata.json").read_text())
            self.assertEqual(metadata["policy_camera"]["mount"]["position_base"],
                             robot.policy.config["camera"]["position_base"])
            for frame, (_, original, _, _, joints) in zip(metadata["frames"], robot.frames, strict=True):
                raw = np.load(directory / frame["raw_depth_file"], allow_pickle=False)
                self.assertEqual(raw.dtype, np.float32)
                self.assertEqual(raw.shape, original.shape)
                self.assertEqual(raw.tobytes(), original.tobytes())
                self.assertEqual(len(joints), 18)
                self.assertEqual(frame["joint_position_rad"], joints)
                with Image.open(directory / frame["preview_file"]) as preview:
                    self.assertEqual(preview.mode, "L")
                    self.assertEqual(preview.getextrema()[0] > 0, bool(np.all(raw > 0)))
                    self.assertGreater(preview.getextrema()[1], preview.getextrema()[0])

    def test_one_foot_contact_keeps_stand_mode(self):
        robot = self.make_robot()
        left = robot.model.body("L_leg_ankle_link").id
        right = robot.model.body("R_leg_ankle_link").id
        right_geoms = robot.model.geom_bodyid == right
        robot.model.geom_contype[right_geoms] = 0
        robot.model.geom_conaffinity[right_geoms] = 0
        command = np.zeros(2)
        touching = set()
        for _ in range(round(4 / MOTOR_PERIOD)):
            robot.step(scripted_remote(robot.data.time, command, robot.policy, 5))
            self.assertNotEqual(robot.controller.mode, WorkMode.USERWALK)
            for contact in robot.data.contact:
                first, second = robot.model.geom_bodyid[contact.geom]
                if contact.efc_address >= 0 and contact.dist <= 0 and 0 in (first, second):
                    touching.add(int(first or second))

        self.assertIn(left, touching)
        self.assertNotIn(right, touching)
        self.assertEqual(robot.controller.mode, WorkMode.STAND)
        self.assertIsNone(robot.feet_locked_at)
        self.assertFalse(robot.frames)

    def test_camera_pose_uses_joints_and_ignores_world_heading(self):
        model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
        names = SDK_JOINT_NAMES
        mount = self.policy.config["camera"]
        joints = np.tile(self.stance.joints, (5, 1))
        orientation = self.stance.base_orientation
        original = {"frames": [{"base_orientation_wxyz": orientation}] * 5}
        position, rotation = estimate_camera_pose(model, original, names, joints, mount)

        rotated = np.empty(4)
        mujoco.mju_mulQuat(rotated, np.array([0.8, 0, 0, 0.6]), orientation)
        real = {"frames": [{"base_orientation_xyzw": np.roll(rotated, -1)}] * 5}
        rotated_position, rotated_rotation = estimate_camera_pose(model, real, names, joints, mount)
        np.testing.assert_allclose(rotated_position, position, atol=1e-10)
        self.assertAlmostEqual(rotation_difference(rotation, rotated_rotation)[0], 0, places=7)

        knees = [names.index(f"{side}_leg_knee_joint") for side in ("L", "R")]
        joints[:, knees] += 0.3
        bent_position, _ = estimate_camera_pose(model, real, names, joints, mount)
        self.assertGreater(np.linalg.norm(bent_position - position), 0.02)


if __name__ == "__main__":
    unittest.main()
