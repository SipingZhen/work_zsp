from enum import Enum

import numpy as np

MOTOR_PERIOD = 0.002
STAND_DURATION = 2.0
FALL_TILT_DEG = 45
FALL_GRAVITY_Z_LIMIT = np.float32(-np.cos(np.deg2rad(FALL_TILT_DEG)))


def gravity_z(orientation):
    norm = np.linalg.norm(orientation)
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("Invalid IMU quaternion")
    x, y = np.asarray(orientation[:2], dtype=np.float32) / norm
    return np.float32(2 * (x * x + y * y) - 1)


class WorkMode(Enum):
    DEFAULT = 0
    LIE = 1
    STAND = 2
    USERWALK = 3


class UserController:
    def __init__(self, robot, policy, camera, lower_body_policy):
        self.robot = robot
        self.policy = policy
        self.lower_body_policy = lower_body_policy
        self.active_policy = policy
        self.camera = camera
        self.buttons = np.zeros(14, dtype=bool)
        self.mode = WorkMode.DEFAULT
        self.fall_latched = False
        self.policy_sampled = False
        # Hold the latest policy target between 500 Hz control ticks.
        self.decimation = round(policy.config["control_dt"] / MOTOR_PERIOD)
        if lower_body_policy and lower_body_policy.inference_frames > lower_body_policy.config["decimation"]:
            raise ValueError("Inference delay exceeds the lower-body policy period")
        self.pose_kp = np.tile([20.0] * 4 + [50.0] * 5, 2)
        self.pose_kd = np.tile([0.1] * 4 + [1.0] * 5, 2)
        self.lie_pos = np.zeros_like(policy.stand_pos)

    def set_mode(self, mode, joint_pos, now, policy=None):
        was_walking = self.mode == WorkMode.USERWALK
        if was_walking:
            self.active_policy.reset()
        self.mode = mode
        self.mode_start = now
        self.start_pos = joint_pos
        if mode == WorkMode.USERWALK:
            self.active_policy = self.policy if policy is None else policy
            self.active_policy.reset()
            self.decimation = (round(self.policy.config["control_dt"] / MOTOR_PERIOD)
                               if self.active_policy is self.policy else self.active_policy.config["decimation"])
            self.policy_tick = 0
            self.switch_wait_ticks = 0
            if not was_walking:
                self.walk_target = self.policy.stand_pos
                self.walk_gains = self.pose_kp, self.pose_kd
            kind = "depth" if self.active_policy is self.policy else "legs"
            print(f"Policy: {kind}", flush=True)
        print(mode.name, flush=True)

    def handle_default_mode(self):
        self.robot.set_joint(self.lie_pos, 0.0, 0.1)

    def handle_pose_mode(self, now):
        target = self.policy.stand_pos if self.mode == WorkMode.STAND else self.lie_pos
        progress = min((now - self.mode_start) / STAND_DURATION, 1.0)
        self.robot.set_joint(self.start_pos + progress * (target - self.start_pos), self.pose_kp, self.pose_kd)

    def process(self, joint_pos, joint_vel, orientation, gyro, remote, now):
        self.policy_sampled = False
        buttons = remote.button == 1
        pressed = buttons & ~self.buttons
        self.buttons = buttons

        # The body's Z axis must stay within the tilt limit to send active commands.
        disable_reason = None
        try:
            if gravity_z(orientation) > FALL_GRAVITY_Z_LIMIT:
                disable_reason = f"Fall protection: tilt exceeds {FALL_TILT_DEG} degrees"
        except ValueError as error:
            disable_reason = str(error)
        if disable_reason is not None:
            self.fall_latched = True
            if self.mode != WorkMode.DEFAULT:
                print(disable_reason, flush=True)
                self.set_mode(WorkMode.DEFAULT, None, now)
            self.handle_default_mode()
            return

        joint_pos = np.asarray(joint_pos, dtype=np.float32)
        if not np.isfinite(joint_pos).all():
            if self.mode != WorkMode.DEFAULT:
                self.set_mode(WorkMode.DEFAULT, None, now)
            self.handle_default_mode()
            return

        stand_pressed = buttons[2] and buttons[10] and (pressed[2] or pressed[10])
        depth_pressed = buttons[2] and buttons[5] and (pressed[2] or pressed[5])
        legs_pressed = buttons[2] and buttons[6] and (pressed[2] or pressed[6])
        selected = self.lower_body_policy if legs_pressed else self.policy if depth_pressed else None
        if pressed[9]:
            self.fall_latched = False
            mode = WorkMode.LIE if self.mode == WorkMode.DEFAULT else WorkMode.DEFAULT
            self.set_mode(mode, joint_pos, now)
        elif pressed[11] and self.mode == WorkMode.DEFAULT and not self.fall_latched:
            self.set_mode(WorkMode.LIE, joint_pos, now)
        elif (
            (stand_pressed and self.mode in (WorkMode.LIE, WorkMode.USERWALK))
            or (pressed[11] and self.mode == WorkMode.USERWALK)
        ):
            self.set_mode(WorkMode.STAND, joint_pos, now)
        elif selected is not None and (
            self.mode == WorkMode.STAND or (self.mode == WorkMode.USERWALK and selected is not self.active_policy)
        ):
            if self.mode == WorkMode.STAND and now - self.mode_start < STAND_DURATION:
                print("Wait for the standing transition to finish", flush=True)
            elif selected is self.policy and self.camera.latest_frame() is None:
                print("Waiting for RealSense depth", flush=True)
            else:
                self.set_mode(WorkMode.USERWALK, joint_pos, now, selected)

        if self.mode == WorkMode.USERWALK:
            needs_depth = self.active_policy is self.policy
            depth = self.camera.latest_frame() if needs_depth else None
            if needs_depth and depth is None:
                print("RealSense depth timed out", flush=True)
                self.set_mode(WorkMode.STAND, joint_pos, now)
            else:
                try:
                    self.handle_walk_mode(joint_pos, joint_vel, orientation, gyro, remote.axes, depth)
                    return
                except ValueError as error:
                    print(error, flush=True)
                    self.set_mode(WorkMode.STAND, joint_pos, now)

        if self.mode == WorkMode.DEFAULT:
            self.handle_default_mode()
        else:
            self.handle_pose_mode(now)

    def handle_walk_mode(self, joint_pos, joint_vel, orientation, gyro, axes, depth):
        policy = self.active_policy
        inference_frames = policy.inference_frames
        if inference_frames > 1 and (self.policy_tick == 0 or self.policy_tick >= inference_frames):
            target = policy.poll()
            if target is not None:
                self.walk_target = target
                self.walk_gains = policy.kp, policy.kd

        if self.policy_tick == 0:
            joint_vel = np.asarray(joint_vel, dtype=np.float32)
            command = np.asarray([np.clip(axes[1], -1, 1), 0.0, axes[0]], dtype=np.float32)
            command *= policy.command_gain
            inputs = joint_pos, joint_vel, orientation, gyro, command, depth
            if inference_frames == 1:
                self.walk_target = policy.step(*inputs)
                self.walk_gains = policy.kp, policy.kd
            elif policy.submit(*inputs) is False:
                self.switch_wait_ticks += 1
                if self.switch_wait_ticks >= self.decimation:
                    raise ValueError("Previous policy inference is still pending after switching")
                self.robot.set_joint(self.walk_target, *self.walk_gains)
                return
            self.policy_sampled = policy is self.policy
        self.robot.set_joint(self.walk_target, *self.walk_gains)
        self.policy_tick = (self.policy_tick + 1) % self.decimation
