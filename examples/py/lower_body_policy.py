import numpy as np
import onnxruntime as ort

from depth_policy import projected_gravity


LEG_JOINTS = np.r_[4:9, 13:18]
YAML_JOINTS = tuple(
    f"{limb}_{side}{number}_joint"
    for side in ("l", "r")
    for limb, count in (("arm", 4), ("leg", 5))
    for number in range(1, count + 1)
)


class LowerBodyPolicy:
    inference_frames = 1
    attention = None

    def __init__(self, model, config):
        import yaml

        with open(config, encoding="utf-8") as source:
            cfg = yaml.safe_load(source)["walk"]
        control = cfg["control"]
        size = cfg["size"]
        if (size["stack_size"], size["observations_size"], size["actions_size"]) != (5, 39, 10):
            raise ValueError("Expected 5 × 39 lower-body observations and 10 actions")
        if not isinstance(control["decimation"], int) or control["decimation"] < 1:
            raise ValueError("Lower-body decimation must be a positive integer")
        self.config = {"decimation": control["decimation"]}
        self.stand_pos = self.joint_values(cfg["init_state"]["default_joint_angle"])
        self.kp = self.joint_values(control["stiffness"])
        self.kd = self.joint_values(control["damping"])
        self.action_scale = float(control["action_scale"])
        norm = cfg["normalization"]
        self.obs_scale = norm["obs_scales"]
        self.clip_observations = float(norm["clip_scales"]["clip_observations"])
        self.clip_actions = float(norm["clip_scales"]["clip_actions"])
        axis = cfg["axis_mappings"]
        ranges = cfg["command_ranges"]
        self.command_gain = np.array([axis["scalex"] * self.obs_scale["lin_vel"],
                                      axis["scaley"] * self.obs_scale["lin_vel"], self.obs_scale["ang_vel"]])
        self.command_ranges = np.array([[ranges["min_" + name], ranges["max_" + name]]
                                        for name in ("x", "y", "yaw")])
        parameters = (self.action_scale, self.clip_observations, self.clip_actions,
                      *self.command_ranges.ravel(), *self.command_gain,
                      *(self.obs_scale[key] for key in ("lin_vel", "ang_vel", "quat", "dof_pos", "dof_vel")))
        if (not np.isfinite(parameters).all() or min(self.clip_observations, self.clip_actions) <= 0 or
                (self.command_ranges[:, 0] > self.command_ranges[:, 1]).any()):
            raise ValueError("Invalid lower-body scales or clipping limits")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if ([(x.shape, x.type) for x in inputs] != [([1, 195], "tensor(float)")] or
                [(x.shape, x.type) for x in outputs] != [([1, 10], "tensor(float)")]):
            raise ValueError("Expected a float32 [1, 195] → [1, 10] lower-body model")
        self.input_name, self.output_name = inputs[0].name, outputs[0].name
        self.history = np.zeros((5, 39), dtype=np.float32)
        self.last_action = np.zeros(10, dtype=np.float32)
        self.first_step = True

    @staticmethod
    def joint_values(values):
        result = np.array([values[joint] for joint in YAML_JOINTS], dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Invalid lower-body joint configuration")
        return result

    def reset(self):
        self.history.fill(0)
        self.last_action.fill(0)
        self.first_step = True

    def step(self, joint_pos, joint_vel, orientation, gyro, command, _depth):
        scale = self.obs_scale
        frame = np.concatenate((
            np.clip(command, self.command_ranges[:, 0], self.command_ranges[:, 1]),
            np.asarray(gyro) * scale["ang_vel"],
            projected_gravity(orientation) * scale["quat"],
            (joint_pos[LEG_JOINTS] - self.stand_pos[LEG_JOINTS]) * scale["dof_pos"],
            joint_vel[LEG_JOINTS] * scale["dof_vel"],
            self.last_action,
        ))
        if not np.isfinite(frame).all():
            raise ValueError("Invalid lower-body observation")
        frame = np.clip(frame, -self.clip_observations, self.clip_observations)
        if self.first_step:
            self.history[:] = frame
            self.first_step = False
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        actions, = self.session.run([self.output_name], {self.input_name: self.history.reshape(1, 195)})
        if not np.isfinite(actions).all():
            raise ValueError("Nonfinite lower-body action")
        self.last_action[:] = np.clip(actions[0], -self.clip_actions, self.clip_actions)
        target = self.stand_pos.copy()
        target[LEG_JOINTS] += self.action_scale * self.last_action
        if not np.isfinite(target).all():
            raise ValueError("Nonfinite lower-body joint target")
        return target
