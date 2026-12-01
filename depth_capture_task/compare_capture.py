import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from camera_pose import compare_camera_poses


def read_capture(directory, source):
    with (directory / "metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)
    if (not isinstance(metadata, dict) or metadata.get("source") != source
            or not isinstance(metadata.get("frames"), list) or len(metadata["frames"]) != 5):
        raise ValueError(f"{directory} 缺少完整的 {source} 五帧采集记录")
    return metadata


def depth_maps(directory, metadata):
    maps = []
    shape = (16, 24)
    for frame in metadata["frames"]:
        if "policy_depth_m" in frame:
            depth = np.asarray(frame["policy_depth_m"], dtype=np.float64).reshape(shape)
        elif metadata["source"] == "mujoco" and "raw_depth_file" in frame:
            depth = np.load(directory / frame["raw_depth_file"], allow_pickle=False)
        elif metadata["source"] == "mujoco":
            with Image.open(directory / frame["file"]) as image:
                depth = np.asarray(image, dtype=np.float64) * frame["depth_units_m"]
        else:
            raise ValueError("真机缺少部署端投影后的 24×16 深度，请启动控制器后用任务目录的 ./run.sh 重新采集")
        if depth.shape != shape:
            raise ValueError(f"预期 24×16 的策略相机深度，实际形状为 {depth.shape}")
        maps.append(depth)
    maps = np.stack(maps)
    return np.ma.median(np.ma.masked_where(~np.isfinite(maps) | (maps <= 0), maps), axis=0)


def compare_depth(sim_directory, sim, real_directory, real, depth_limit, min_overlap):
    sim_camera, real_camera = sim.get("policy_camera"), real.get("policy_camera")
    if sim_camera and real_camera:
        keys = ("width", "height", "fx", "fy", "cx", "cy")
        if not np.allclose([sim_camera[key] for key in keys], [real_camera[key] for key in keys],
                           rtol=1e-6, atol=1e-6):
            raise ValueError("两组数据的策略相机内参不同，请使用相同深度模型重新采集")

    sim_depth, real_depth = depth_maps(sim_directory, sim), depth_maps(real_directory, real)
    difference = real_depth - sim_depth
    valid = difference.compressed()
    overlap = valid.size / difference.size
    print(f"深度共同有效像素 {valid.size}/{difference.size}（{overlap:.1%}）"
          f"｜仿真 {sim_depth.count()}｜真机 {real_depth.count()}")
    if not valid.size:
        return False, overlap, None
    absolute = np.abs(valid)
    mae = float(absolute.mean())
    print(f"平均绝对误差 {mae:.3f} m｜RMSE {np.sqrt(np.mean(valid**2)):.3f} m"
          f"｜P95 绝对误差 {np.percentile(absolute, 95):.3f} m｜平均偏差（真机减仿真）{valid.mean():+.3f} m")
    for label, rows in (("上半部", difference[:8]), ("下半部", difference[8:])):
        if rows.count():
            print(f"{label}平均偏差 {rows.mean():+.3f} m")
    return overlap >= min_overlap and mae <= depth_limit, overlap, mae


def joint_matrix(metadata, order):
    names = metadata.get("joint_names", [])
    if len(names) != 18 or set(names) != set(order) or metadata.get("joint_unit") != "rad":
        raise ValueError("缺少同名的 18 个弧度制关节，请重新采集两端数据")
    values = np.asarray([frame["joint_position_rad"] for frame in metadata["frames"]], dtype=np.float64)
    if values.shape != (len(metadata["frames"]), 18) or not np.isfinite(values).all():
        raise ValueError("关节记录需要每帧 18 个有效位置")
    return values[:, [names.index(name) for name in order]]


def compare_joints(names, real, sim_radians, real_radians, limit):
    sim_joints, real_joints = np.rad2deg(sim_radians), np.rad2deg(real_radians)
    delta = np.median(real_joints, axis=0) - np.median(sim_joints, axis=0)
    order = np.argsort(-np.abs(delta))
    print(f"关节绝对偏差均值 {np.abs(delta).mean():.2f}°｜最大 {np.abs(delta[order[0]]):.2f}°")
    print("关节                         真机减仿真      仿真帧间范围    真机帧间范围")
    sim_range, real_range = np.ptp(sim_joints, axis=0), np.ptp(real_joints, axis=0)
    for index in order:
        print(f"{names[index]:<29} {delta[index]:+8.2f}° {sim_range[index]:13.2f}° {real_range[index]:13.2f}°")
    if all("joint_minus_frame_receipt_ms" in frame for frame in real["frames"]):
        skew = max(abs(frame["joint_minus_frame_receipt_ms"]) for frame in real["frames"])
        print(f"真机关节反馈与相机收帧的最大时间差 {skew:.1f} ms（板端时钟）")
    return bool(np.all(np.abs(delta) <= limit)), max(sim_range.max(), real_range.max())


def main():
    parser = argparse.ArgumentParser(description="比较 N2 仿真和真机的深度与关节采集结果")
    parser.add_argument("sim", type=Path, help="仿真 sim_* 结果目录")
    parser.add_argument("real", type=Path, help="真机 real_* 结果目录")
    parser.add_argument("--depth-limit-m", type=float, default=0.05, help="深度平均绝对误差阈值（米）")
    parser.add_argument("--joint-limit-deg", type=float, default=5, help="单关节最大偏差阈值（度）")
    parser.add_argument("--camera-position-limit-m", type=float, default=0.03, help="相机位置差阈值（米）")
    parser.add_argument("--camera-angle-limit-deg", type=float, default=3, help="相机旋转差角阈值（度）")
    parser.add_argument("--min-overlap", type=float, default=0.7, help="共同有效深度比例下限")
    args = parser.parse_args()
    limits = (args.depth_limit_m, args.joint_limit_deg, args.camera_position_limit_m, args.camera_angle_limit_deg)
    if (not all(math.isfinite(x) and x > 0 for x in limits)
            or not 0 < args.min_overlap <= 1):
        parser.error("误差阈值须为正数，共同有效比例须在 (0, 1] 范围")
    try:
        sim, real = read_capture(args.sim, "mujoco"), read_capture(args.real, "realsense")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{error}\n")

    print(f"仿真 {len(sim['frames'])} 帧｜真机 {len(real['frames'])} 帧｜比较各组中位数")
    print(f"参考阈值 深度平均绝对误差 {args.depth_limit_m:.3f} m｜单关节 {args.joint_limit_deg:g}°"
          f"｜相机位置 {args.camera_position_limit_m:.3f} m｜相机姿态 {args.camera_angle_limit_deg:g}°"
          f"｜共同有效深度 {args.min_overlap:.0%}\n")
    camera_ok, depth_ok, joint_ok, overlap, mae, movement = None, None, None, None, None, None
    try:
        names = sim.get("joint_names", [])
        sim_joints, real_joints = joint_matrix(sim, names), joint_matrix(real, names)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"相机位姿和关节对比缺数据或不可比。{error}")
    else:
        try:
            camera_ok = compare_camera_poses(sim, real, names, sim_joints, real_joints,
                                             args.camera_position_limit_m, args.camera_angle_limit_deg)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            print(f"相机位姿缺数据或不可比。{error}")
        print()
        try:
            joint_ok, movement = compare_joints(names, real, sim_joints, real_joints, args.joint_limit_deg)
        except (ValueError, TypeError) as error:
            print(f"关节对比缺数据或不可比。{error}")
    print()
    try:
        if camera_ok is not True:
            print("以下深度误差包含可能的视点差异，请结合相机位姿结果判断。")
        depth_ok, overlap, mae = compare_depth(args.sim, sim, args.real, real, args.depth_limit_m, args.min_overlap)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"深度对比缺数据或不可比。{error}")
    print("\n排查结论")
    if camera_ok is False:
        print("- 相机估算位姿超阈值，先对齐站姿、机身倾角和相机安装位姿，再判断深度差异。")
    if overlap is not None and overlap < args.min_overlap:
        print("- 共同有效深度不足，先查遮挡、无效测距和相机视野。")
    if movement is not None and movement > args.joint_limit_deg:
        print("- 帧间关节变化较大，先确认两端都在同一约定姿态下采集。")
    if joint_ok is False:
        print("- 关节偏差超阈值，按表优先检查站姿和高偏差关节的零位或方向。")
    if mae is not None and mae > args.depth_limit_m:
        print("- 深度偏差超阈值，核对场景尺寸、机身位姿和相机安装角度，再检查深度比例。")
    if camera_ok and depth_ok and joint_ok and movement <= args.joint_limit_deg:
        print("- 相机位姿、深度和关节均在设定阈值内。")
    if camera_ok is None or depth_ok is None or joint_ok is None:
        return 2
    return 0 if camera_ok and depth_ok and joint_ok and movement <= args.joint_limit_deg else 1


if __name__ == "__main__":
    raise SystemExit(main())
