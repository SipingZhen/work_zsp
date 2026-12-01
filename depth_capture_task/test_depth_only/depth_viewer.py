import argparse
from dataclasses import dataclass
from threading import Event, Lock, Thread
import time

import numpy as np
import pyrealsense2 as rs


@dataclass(frozen=True)
class DepthFrame:
    samples: np.ndarray
    metres_per_unit: float
    rgb: np.ndarray | None = None


def camera_info(device, field):
    return device.get_info(field) if device.supports(field) else ""


def connected_cameras(context):
    return sorted(context.query_devices(), key=lambda device: camera_info(device, rs.camera_info.serial_number))


def video_profile(sensors, stream, formats, preferred_fps):
    profiles = {
        (video.width(), video.height(), video.fps(), profile.format())
        for sensor in sensors
        for profile in sensor.get_stream_profiles()
        if profile.stream_type() == stream and profile.format() in formats
        if (video := profile.as_video_stream_profile())
    }
    return min(profiles, key=lambda item: (
        abs(item[0] - 640) + abs(item[1] - 480), item[2] > preferred_fps,
        abs(item[2] - preferred_fps), formats.index(item[3]), item[:3],
    ), default=None)


def open_streams(context, serial, depth, color):
    config = rs.config()
    if serial:
        config.enable_device(serial)
    for stream, profile in ((rs.stream.depth, depth), (rs.stream.color, color)):
        if profile is not None:
            width, height, fps, pixel_format = profile
            config.enable_stream(stream, width, height, pixel_format, fps)
    pipeline = rs.pipeline(context)
    pipeline.start(config)
    return pipeline


def profile_label(profile):
    width, height, fps, _ = profile
    return f"{width}×{height} @ {fps} FPS"


class DepthCapture(Thread):
    def __init__(self, serial, include_rgb=True):
        super().__init__(name="realsense-depth")
        self.serial = serial
        self.include_rgb = include_rgb
        self.shutdown = Event()
        self.lock = Lock()
        self.message = "正在查找 USB 深度相机"
        self.frame = None

    def publish(self, message, frame=None):
        with self.lock:
            self.message, self.frame = message, frame

    def snapshot(self):
        with self.lock:
            return self.message, self.frame

    def run(self):
        while not self.shutdown.is_set():
            try:
                context = rs.context()
                device = next((item for item in connected_cameras(context)
                               if self.serial is None or
                               camera_info(item, rs.camera_info.serial_number) == self.serial), None)
                if device is None:
                    label = self.serial or "RealSense 相机"
                    self.publish(f"等待 {label}，请用 USB 数据线连接到本机")
                else:
                    self.capture(context, device)
            except RuntimeError as error:
                self.publish(f"深度流中断，正在重试。{error}")
            self.shutdown.wait(1)

    def capture(self, context, device):
        serial = camera_info(device, rs.camera_info.serial_number)
        name = camera_info(device, rs.camera_info.name) or "RealSense"
        color = video_profile(device.query_sensors(), rs.stream.color,
                              (rs.format.rgb8, rs.format.bgr8), 30) if self.include_rgb else None
        depth_sensors = [device.first_depth_sensor()]
        depth = video_profile(depth_sensors, rs.stream.depth, (rs.format.z16,), 60)
        if depth is None:
            raise RuntimeError("相机没有可用的 Z16 深度配置")
        self.publish(f"正在启动 {name}")
        rgb_status = "RGB 不可用" if self.include_rgb else "深度模式"
        pipeline = None
        if color is not None:
            paired_depth = video_profile(depth_sensors, rs.stream.depth, (rs.format.z16,), color[2])
            try:
                pipeline = open_streams(context, serial, paired_depth, color)
            except RuntimeError:
                rgb_status = "RGB 和深度无法同时开启"
                color = None
            else:
                depth = paired_depth
                rgb_status = f"RGB {profile_label(color)}"
        if pipeline is None:
            pipeline = open_streams(context, serial, depth, None)
        description = f"{name} · 深度 {profile_label(depth)} · {rgb_status}"
        try:
            last_frame = time.monotonic()
            while not self.shutdown.is_set():
                ready, frames = pipeline.try_wait_for_frames(250)
                depth_frame = frames.get_depth_frame() if ready else None
                if depth_frame:
                    last_frame = time.monotonic()
                    color_frame = frames.get_color_frame() if color is not None else None
                    rgb = None
                    if color_frame:
                        rgb = np.asarray(color_frame.get_data()).copy()
                        if color[3] == rs.format.bgr8:
                            rgb = rgb[:, :, ::-1]
                    frame = DepthFrame(np.asarray(depth_frame.get_data()).copy(), depth_frame.get_units(), rgb)
                    self.publish(description, frame)
                elif time.monotonic() - last_frame > 2:
                    raise RuntimeError("连续 2 秒没有深度帧")
        finally:
            try:
                pipeline.stop()
            except RuntimeError:
                pass


def depth_palette():
    colors = np.array([[255, 222, 99], [39, 207, 174], [56, 101, 190], [34, 27, 95]])
    positions = np.linspace(0, 254, len(colors))
    gradient = np.column_stack([np.interp(np.arange(255), positions, channel) for channel in colors.T])
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[1:] = gradient
    return palette


def colorize(frame, near, far, palette):
    metres = frame.samples.astype(np.float32) * frame.metres_per_unit
    indices = np.clip((metres - near) * (254 / (far - near)), 0, 254).astype(np.uint8) + 1
    indices[frame.samples == 0] = 0
    return palette[indices]


def image_data(rgb):
    height, width = rgb.shape[:2]
    return f"P6\n{width} {height}\n255\n".encode() + rgb.tobytes()


def show_preview(capture, near, far):
    import tkinter as tk

    root = tk.Tk()
    root.title("RealSense RGB + 深度" if capture.include_rgb else "RealSense 实时深度")
    root.configure(bg="#111827")
    depth_column = int(capture.include_rgb)
    columns = depth_column + 1
    root.geometry(f"{min(root.winfo_screenwidth(), 1340 if capture.include_rgb else 690)}x630")
    for column in range(columns):
        root.columnconfigure(column, weight=1, uniform="preview")
    root.rowconfigure(2, weight=1)

    status = tk.StringVar(root)
    measure = tk.StringVar(root, "中心距离  —")
    tk.Label(root, textvariable=status, anchor="w", padx=16, pady=10, bg="#111827", fg="#e5edf7",
             wraplength=650 * columns).grid(row=0, column=0, columnspan=columns, sticky="ew")
    tk.Label(root, textvariable=measure, anchor="w", padx=16, pady=10, bg="#111827", fg="#e5edf7"
             ).grid(row=3, column=depth_column, sticky="ew")

    titles = ("RGB", "深度") if capture.include_rgb else ("深度",)
    for column, title in enumerate(titles):
        tk.Label(root, text=title, anchor="w", padx=16, bg="#111827", fg="#a6b7d2"
                 ).grid(row=1, column=column, sticky="ew")
    preview = tk.Label(root, bg="#090f1c", fg="#a6b7d2", text="等待深度画面")
    preview.grid(row=2, column=depth_column, padx=16, sticky="nsew")
    if capture.include_rgb:
        color_preview = tk.Label(root, bg="#090f1c", fg="#a6b7d2", text="等待 RGB 画面")
        color_preview.grid(row=2, column=0, padx=(16, 0), sticky="nsew")
    palette = depth_palette()
    bar = np.repeat(palette[1:], 2, axis=0)[None, :, :].repeat(10, axis=0)
    legend = tk.PhotoImage(master=root, data=image_data(bar), format="PPM")
    tk.Label(root, image=legend, bg="#111827", bd=0).grid(row=4, column=depth_column)
    tk.Label(root, text=f"近 {near:g} m                         黑色为无效深度                         远 {far:g} m",
             bg="#111827", fg="#a6b7d2", pady=8).grid(row=5, column=depth_column)
    shown = None
    photo = None
    color_photo = None
    refresh_id = None

    def refresh():
        nonlocal shown, photo, color_photo, refresh_id
        message, frame = capture.snapshot()
        if message != status.get():
            status.set(message)
        if frame is not shown:
            shown = frame
            if capture.include_rgb:
                if frame is None or frame.rgb is None:
                    color_preview.configure(image="", text="等待 RGB 画面" if frame is None else "RGB 不可用")
                    color_photo = None
                else:
                    color_photo = tk.PhotoImage(master=root, data=image_data(frame.rgb), format="PPM")
                    color_preview.configure(image=color_photo, text="")
            if frame is None:
                preview.configure(image="", text="等待深度画面")
                photo = None
                measure.set("中心距离  —")
            else:
                rgb = colorize(frame, near, far, palette)
                y, x = (size // 2 for size in frame.samples.shape)
                rgb[y, max(0, x - 5):x + 6] = (255, 255, 255)
                rgb[max(0, y - 5):y + 6, x] = (255, 255, 255)
                photo = tk.PhotoImage(master=root, data=image_data(rgb), format="PPM")
                preview.configure(image=photo, text="")
                distance = int(frame.samples[y, x]) * frame.metres_per_unit
                measure.set(f"中心距离  {distance:.3f} m" if distance else "中心距离  —")
        refresh_id = root.after(15, refresh)

    def cancel_refresh(event):
        if event.widget is root and refresh_id is not None:
            root.after_cancel(refresh_id)

    root.bind("<Escape>", lambda _: root.destroy())
    root.bind("q", lambda _: root.destroy())
    root.bind("<Destroy>", cancel_refresh)
    capture.start()
    try:
        refresh()
        root.mainloop()
    finally:
        capture.shutdown.set()
        capture.join()


def main():
    parser = argparse.ArgumentParser(description="在本机显示 USB RealSense 的 RGB 和实时深度")
    parser.add_argument("--list", action="store_true", help="列出本机检测到的 RealSense 相机")
    parser.add_argument("--serial", help="按序列号选择相机")
    parser.add_argument("--depth-only", action="store_true", help="只读取和显示深度")
    parser.add_argument("--near", type=float, default=0.2, help="伪彩色近端距离，单位 m")
    parser.add_argument("--far", type=float, default=3.0, help="伪彩色远端距离，单位 m")
    args = parser.parse_args()
    if args.list:
        devices = connected_cameras(rs.context())
        for device in devices:
            print(camera_info(device, rs.camera_info.name), camera_info(device, rs.camera_info.serial_number),
                  camera_info(device, rs.camera_info.usb_type_descriptor))
        if not devices:
            print("本机未检测到 RealSense 相机")
        return
    if not np.isfinite([args.near, args.far]).all() or not 0 <= args.near < args.far:
        parser.error("彩色显示范围须满足 0 ≤ --near < --far，单位为米")
    show_preview(DepthCapture(args.serial, include_rgb=not args.depth_only), args.near, args.far)


if __name__ == "__main__":
    main()
