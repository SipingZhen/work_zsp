from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np


SDK = Path(__file__).resolve().parents[1]
Float32 = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
Float64 = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
Index = np.ctypeslib.ndpointer(dtype=np.uintp, flags=("C_CONTIGUOUS", "ALIGNED"))
STATE_ARGS = [Float32, Float32, Float64, Float64, Float32]


@contextmanager
def build_observation_library():
    with tempfile.TemporaryDirectory(prefix="n2_sim_observation_") as directory:
        library = Path(directory) / "libsim_observation.so"
        compiler = shlex.split(os.environ.get("CXX") or "g++")
        command = [*compiler, "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off", "-fPIC", "-shared",
                   "-I", str(SDK / "include/n2_depth"), str(SDK / "src/policy_observation.cpp"),
                   str(SDK / "src/sim_observation.cpp"), "-o", str(library)]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except OSError as error:
            raise RuntimeError(f"Cannot run the C++ compiler for MuJoCo observation: {error}") from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Cannot build MuJoCo observation library:\n{error.stderr.strip()}") from error
        yield library


def array(values, dtype, shape):
    return np.require(values, dtype=dtype, requirements=("C", "A")).reshape(shape)


def robot_state(positions, velocities, orientation, gyro, command):
    return (array(positions, np.float32, 18), array(velocities, np.float32, 18),
            array(orientation, np.float64, 4), array(gyro, np.float64, 3), array(command, np.float32, 3))


def check_error(error):
    if error:
        raise ValueError(error.decode())


class DepthObservation:
    def __init__(self, path, policy):
        self.library = ctypes.CDLL(str(path))
        self.build_frame = self.library.n2_sim_depth_observation
        self.build_frame.argtypes = [*STATE_ARGS, Float32, Index, Float32, Float32, Float32, Float32,
                                     Float32, ctypes.c_bool, Float32, Float32, Float32]
        self.build_frame.restype = ctypes.c_char_p
        self.advance_velocity = self.library.n2_sim_update_velocity
        self.advance_velocity.argtypes = [Float32, Float32]
        self.advance_velocity.restype = None

        if (policy.proprio.shape, policy.depth.shape, policy.velocity.shape, policy.depth_stride) != (
                (1, 5, 63), (1, 13, 16, 24), (1, 4, 3), 3):
            raise ValueError("Expected the N2 depth observation shapes and stride")
        if sorted(policy.to_model) != list(range(18)):
            raise ValueError("Expected each SDK joint exactly once in the depth model")
        if (not np.isfinite(policy.command_ranges).all() or
                (policy.command_ranges[:, 0] > policy.command_ranges[:, 1]).any()):
            raise ValueError("Invalid depth command ranges")
        scales = policy.config["observation_scales"]
        self.parameters = (array(policy.to_model, np.uintp, 18), array(policy.default_pos, np.float32, 18),
                           array(policy.default_vel, np.float32, 18),
                           array([scales["base_ang_vel"], scales["joint_vel"]], np.float32, 2),
                           array(policy.command_ranges, np.float32, 6))
        self.sampled_depth = np.empty((1, 5, 16, 24), dtype=np.float32)

    def build(self, policy, joint_pos, joint_vel, orientation, gyro, command, depth):
        check_error(self.build_frame(*robot_state(joint_pos, joint_vel, orientation, gyro, command),
                                     array(depth, np.float32, (16, 24)), *self.parameters,
                                     policy.last_action, policy.first_step, policy.proprio,
                                     policy.depth, self.sampled_depth))
        return self.sampled_depth

    def update_velocity(self, history, velocity):
        self.advance_velocity(history, array(velocity, np.float32, 3))


class LowerBodyObservation:
    def __init__(self, path, policy):
        self.library = ctypes.CDLL(str(path))
        self.build_frame = self.library.n2_sim_lower_body_observation
        self.build_frame.argtypes = [*STATE_ARGS, Float32, Float64, Float64, Float32, ctypes.c_bool, Float32]
        self.build_frame.restype = ctypes.c_char_p
        scales = [policy.obs_scale[key] for key in ("ang_vel", "quat", "dof_pos", "dof_vel")]
        self.parameters = (array(policy.stand_pos, np.float32, 18),
                           array([*scales, policy.clip_observations], np.float64, 5),
                           array(policy.command_ranges, np.float64, 6))

    def build(self, policy, joint_pos, joint_vel, orientation, gyro, command):
        check_error(self.build_frame(*robot_state(joint_pos, joint_vel, orientation, gyro, command),
                                     *self.parameters, policy.last_action, policy.first_step, policy.history))
