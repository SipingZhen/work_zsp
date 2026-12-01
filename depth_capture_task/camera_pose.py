import json
from pathlib import Path

import mujoco
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROBOT_XML = PROJECT / "simulation" / "mjcf" / "N2.xml"
FOOT_SITES = ("L_leg_foot_contact_ground", "R_leg_foot_contact_ground")


def inferred_mounts(sim, real):
    sim_mount = (sim.get("policy_camera") or {}).get("mount")
    real_mount = (real.get("policy_camera") or {}).get("mount")
    if sim_mount and real_mount:
        return sim_mount, real_mount, False
    mount = sim_mount or real_mount
    if mount is None:
        model_path = Path(sim.get("policy", ""))
        if not model_path.is_file():
            model_path = PROJECT / "noetix_sdk_release" / "policy" / model_path.name
        if not model_path.is_file():
            raise ValueError("缺少相机安装外参，请使用新版采集程序重新采集")
        import onnxruntime as ort

        try:
            session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            mount = json.loads(session.get_modelmeta().custom_metadata_map["ame_n2_depth"])["camera"]
        except Exception as error:
            raise ValueError(f"无法从旧版模型读取相机安装外参 {model_path}") from error
    return sim_mount or mount, real_mount or mount, True


def unit_quaternion(values):
    quat = np.asarray(values, dtype=np.float64)
    if quat.shape != (4,) or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-8:
        raise ValueError("需要有效的机身姿态或相机安装四元数")
    return quat / np.linalg.norm(quat)


def rotation_matrix(quaternion):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


def stance_camera_pose(model, data, base, feet, mount_position, mount_rotation):
    mujoco.mj_kinematics(model, data)
    left, right = data.site_xpos[feet]
    origin = (left + right) / 2
    lateral = left - right
    lateral[2] = 0
    distance = np.linalg.norm(lateral)
    if distance < 1e-3:
        raise ValueError("双脚的水平间距过小，无法构建支撑坐标系")
    lateral /= distance
    up = np.array([0.0, 0.0, 1.0])
    stance_axes = np.column_stack((np.cross(lateral, up), lateral, up))
    base_rotation = data.xmat[base].reshape(3, 3)
    position = stance_axes.T @ (data.xpos[base] + base_rotation @ mount_position - origin)
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, (stance_axes.T @ base_rotation @ mount_rotation).ravel())
    return position, quaternion


def estimate_camera_pose(model, metadata, names, joints, mount):
    mount_position = np.asarray(mount["position_base"], dtype=np.float64)
    if mount_position.shape != (3,) or not np.isfinite(mount_position).all():
        raise ValueError("相机安装位置需要三个有效数值")
    mount_rotation = rotation_matrix(unit_quaternion(mount["quaternion_wxyz"]))
    base = model.body("base_link").id
    root = model.joint("root").qposadr.item()
    feet = [model.site(name).id for name in FOOT_SITES]
    addresses = [model.joint(name).qposadr.item() for name in names]
    data = mujoco.MjData(model)
    data.qpos[root:root + 3] = 0
    positions, orientations = [], []
    for frame, joint_positions in zip(metadata["frames"], joints):
        if "base_orientation_wxyz" in frame:
            quaternion = unit_quaternion(frame["base_orientation_wxyz"])
        else:
            quaternion = unit_quaternion(np.roll(frame["base_orientation_xyzw"], 1))
        data.qpos[root + 3:root + 7] = quaternion
        data.qpos[addresses] = joint_positions
        position, orientation = stance_camera_pose(model, data, base, feet, mount_position, mount_rotation)
        positions.append(position)
        orientations.append(orientation)

    # Align quaternion signs before taking the representative pose of each burst.
    orientations = np.asarray(orientations)
    orientations[orientations @ orientations[0] < 0] *= -1
    return np.median(positions, axis=0), rotation_matrix(unit_quaternion(np.median(orientations, axis=0)))


def rotation_difference(sim_rotation, real_rotation):
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, (real_rotation @ sim_rotation.T).ravel())
    if quaternion[0] < 0:
        quaternion = -quaternion
    axis = quaternion[1:]
    norm = np.linalg.norm(axis)
    angle = np.degrees(2 * np.arctan2(norm, quaternion[0]))
    return angle, angle * axis / norm if norm > 1e-10 else np.zeros(3)


def compare_camera_poses(sim, real, names, sim_joints, real_joints, position_limit, angle_limit):
    sim_mount, real_mount, used_shared_mount = inferred_mounts(sim, real)
    if used_shared_mount:
        print("旧采集记录缺少安装外参，补用同一份策略相机外参。")
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    sim_position, sim_rotation = estimate_camera_pose(model, sim, names, sim_joints, sim_mount)
    real_position, real_rotation = estimate_camera_pose(model, real, names, real_joints, real_mount)
    translation = real_position - sim_position
    distance = np.linalg.norm(translation)
    angle, rotation = rotation_difference(sim_rotation, real_rotation)
    print("相机位姿估算（关节角、机身姿态和相机安装外参）")
    print("支撑坐标 X 向前、Y 向左、Z 向上，原点为左右脚参考点的中点")
    print("仿真相机位置 (m) " + " ".join(f"{x:+.3f}" for x in sim_position))
    print("真机相机位置 (m) " + " ".join(f"{x:+.3f}" for x in real_position))
    print(f"相机位置差 {distance:.3f} m｜XYZ 分量 " + " ".join(f"{x:+.3f}" for x in translation))
    print(f"相机姿态差 {angle:.2f}°｜绕 XYZ 的旋转向量 " + " ".join(f"{x:+.2f}°" for x in rotation))
    return bool(distance <= position_limit and angle <= angle_limit)
