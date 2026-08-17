#!/usr/bin/env python3
import csv
import os
import time
import math
import socket
import re
import threading
from collections import deque

import matplotlib.pyplot as plt
import rtde_control
import rtde_receive
import argparse


# ============================================================
# 模式选择
# True  -> 使用轨迹文件 controller_tcp_record.csv
# False -> 跟随 VR 实时数据
# ============================================================
USE_TRAJECTORY_FILE = False


# ============================================================
# UR 参数
# ============================================================
ROBOT_IP = os.environ.get("UR_ROBOT_IP", "")


# ============================================================
# 轨迹文件
# CSV 格式:
# time_sec,tcp_x,tcp_y,tcp_z
# ============================================================
CSV_FILE = "controller_tcp_record.csv"


# ============================================================
# VR UDP 参数
# ============================================================
LOCAL_PORT = 1235
BUFFER_SIZE = 1024
SOCKET_TIMEOUT = 0.002

INIT_SECONDS = 3.0

# VR 固定采样频率
VR_SAMPLE_HZ = 25.0
VR_SAMPLE_DT = 1.0 / VR_SAMPLE_HZ


# ============================================================
# 工作起点 TCP 位姿（固定姿态）
# ============================================================
WORK_X = 0.4753
WORK_Y = -0.1105
WORK_Z = 0.4209
WORK_RX = 1.2009
WORK_RY = 1.2160
WORK_RZ = 1.2027


# ============================================================
# RTDE 控制参数
# ============================================================
CONTROL_HZ = 125.0
DT = 1.0 / CONTROL_HZ

LOOKAHEAD_TIME = 0.10
GAIN = 300

MOVE_TO_START_SPEED = 0.15
MOVE_TO_START_ACC = 0.30

START_COUNTDOWN_SEC = 5

SERVO_SPEED = 0.8
SERVO_ACC = 0.8

USE_FILE_TIMING = True
LOOP_PLAYBACK = False


# ============================================================
# 安全范围限制（相对工作起点）
# ============================================================
LIMIT_DX = 0.30
LIMIT_DY = 0.30
LIMIT_DZ = 0.20


# ============================================================
# 实时绘图参数
# ============================================================
PLOT_HZ = 30.0
PLOT_DT = 1.0 / PLOT_HZ
PLOT_WINDOW_SEC = 2.5
MAX_POINTS = 1200

plot_lock = threading.Lock()
plot_data = {
    "t": deque(maxlen=MAX_POINTS),
    "x_ref": deque(maxlen=MAX_POINTS),
    "y_ref": deque(maxlen=MAX_POINTS),
    "z_ref": deque(maxlen=MAX_POINTS),
    "x_act": deque(maxlen=MAX_POINTS),
    "y_act": deque(maxlen=MAX_POINTS),
    "z_act": deque(maxlen=MAX_POINTS),
}


# ============================================================
# 记录 target / actual 标志位
# ============================================================
SAVE_TRACE_ENABLE = True
SAVE_TRACE_FILE = "target_actual_trace.csv"


def clamp(v, vmin, vmax):
    return max(vmin, min(v, vmax))


def print_pose(title, pose):
    print(title)
    print(f"  X  = {pose[0]:+.4f} m")
    print(f"  Y  = {pose[1]:+.4f} m")
    print(f"  Z  = {pose[2]:+.4f} m")
    print(f"  Rx = {pose[3]:+.4f} rad")
    print(f"  Ry = {pose[4]:+.4f} rad")
    print(f"  Rz = {pose[5]:+.4f} rad")
    print()


def read_csv_trajectory(csv_file):
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"轨迹文件不存在: {csv_file}")

    traj = []

    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        required_cols = {"time_sec", "tcp_x", "tcp_y", "tcp_z"}
        if reader.fieldnames is None:
            raise RuntimeError("CSV 表头为空")
        if not required_cols.issubset(set(reader.fieldnames)):
            raise RuntimeError(
                f"CSV 表头不正确，当前表头: {reader.fieldnames}，"
                f"需要包含: {sorted(required_cols)}"
            )

        for i, row in enumerate(reader, start=2):
            try:
                t = float(row["time_sec"])
                dx = float(row["tcp_x"])
                dy = float(row["tcp_y"])
                dz = float(row["tcp_z"])
            except Exception as e:
                print(f"第 {i} 行解析失败，跳过: {e}")
                continue

            traj.append((t, dx, dy, dz))

    if len(traj) == 0:
        raise RuntimeError("CSV 中没有有效轨迹点")

    traj.sort(key=lambda x: x[0])
    t0 = traj[0][0]
    traj = [(t - t0, dx, dy, dz) for (t, dx, dy, dz) in traj]
    return traj


def build_pose_from_offset(dx, dy, dz):
    dx_cmd = clamp(dx, -LIMIT_DX, LIMIT_DX)
    dy_cmd = clamp(dy, -LIMIT_DY, LIMIT_DY)
    dz_cmd = clamp(dz, -LIMIT_DZ, LIMIT_DZ)

    x = WORK_X + dx_cmd
    y = WORK_Y + dy_cmd
    z = WORK_Z + dz_cmd

    return [x, y, z, WORK_RX, WORK_RY, WORK_RZ]


def interpolate_pose(traj, t_now):
    if t_now <= traj[0][0]:
        _, dx, dy, dz = traj[0]
        return build_pose_from_offset(dx, dy, dz)

    if t_now >= traj[-1][0]:
        _, dx, dy, dz = traj[-1]
        return build_pose_from_offset(dx, dy, dz)

    for i in range(len(traj) - 1):
        t1, dx1, dy1, dz1 = traj[i]
        t2, dx2, dy2, dz2 = traj[i + 1]

        if t1 <= t_now <= t2:
            if t2 - t1 < 1e-12:
                return build_pose_from_offset(dx2, dy2, dz2)

            ratio = (t_now - t1) / (t2 - t1)
            dx = dx1 + ratio * (dx2 - dx1)
            dy = dy1 + ratio * (dy2 - dy1)
            dz = dz1 + ratio * (dz2 - dz1)
            return build_pose_from_offset(dx, dy, dz)

    _, dx, dy, dz = traj[-1]
    return build_pose_from_offset(dx, dy, dz)


def compute_plot_ylim(ref_list, act_list, margin=0.01, min_span=0.02):
    vals = []
    vals.extend(ref_list)
    vals.extend(act_list)

    if len(vals) == 0:
        return -0.05, 0.05

    vmin = min(vals)
    vmax = max(vals)

    if abs(vmax - vmin) < min_span:
        center = 0.5 * (vmax + vmin)
        half = 0.5 * min_span
        return center - half, center + half

    return vmin - margin, vmax + margin


def plot_thread_func(stop_event):
    plt.ion()

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    ax_x, ax_y, ax_z = axes

    line_x_ref, = ax_x.plot([], [], linewidth=2.2, color='tab:blue', label="X target")
    line_x_act, = ax_x.plot([], [], linewidth=2.2, color='tab:red', label="X actual")

    line_y_ref, = ax_y.plot([], [], linewidth=2.2, color='tab:green', label="Y target")
    line_y_act, = ax_y.plot([], [], linewidth=2.2, color='tab:orange', label="Y actual")

    line_z_ref, = ax_z.plot([], [], linewidth=2.2, color='tab:purple', label="Z target")
    line_z_act, = ax_z.plot([], [], linewidth=2.2, color='tab:brown', label="Z actual")

    ax_x.set_ylabel("X / m")
    ax_y.set_ylabel("Y / m")
    ax_z.set_ylabel("Z / m")
    ax_z.set_xlabel("Time / s")

    for ax in axes:
        ax.grid(True, alpha=0.35)

    ax_x.legend(loc="upper left")
    ax_y.legend(loc="upper left")
    ax_z.legend(loc="upper left")

    fig.suptitle("RTDE TCP Tracking")
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    while not stop_event.is_set():
        with plot_lock:
            t = list(plot_data["t"])
            x_ref = list(plot_data["x_ref"])
            y_ref = list(plot_data["y_ref"])
            z_ref = list(plot_data["z_ref"])
            x_act = list(plot_data["x_act"])
            y_act = list(plot_data["y_act"])
            z_act = list(plot_data["z_act"])

        if len(t) > 2:
            t_end = t[-1]
            t_start = max(0.0, t_end - PLOT_WINDOW_SEC)

            idx_start = 0
            for i, ti in enumerate(t):
                if ti >= t_start:
                    idx_start = i
                    break

            t_view = t[idx_start:]

            x_ref_view = x_ref[idx_start:]
            y_ref_view = y_ref[idx_start:]
            z_ref_view = z_ref[idx_start:]

            x_act_view = x_act[idx_start:]
            y_act_view = y_act[idx_start:]
            z_act_view = z_act[idx_start:]

            line_x_ref.set_data(t_view, x_ref_view)
            line_x_act.set_data(t_view, x_act_view)
            line_y_ref.set_data(t_view, y_ref_view)
            line_y_act.set_data(t_view, y_act_view)
            line_z_ref.set_data(t_view, z_ref_view)
            line_z_act.set_data(t_view, z_act_view)

            for ax in axes:
                ax.set_xlim(t_start, max(t_start + 0.5, t_end))

            x_min, x_max = compute_plot_ylim(x_ref_view, x_act_view)
            y_min, y_max = compute_plot_ylim(y_ref_view, y_act_view)
            z_min, z_max = compute_plot_ylim(z_ref_view, z_act_view)

            ax_x.set_ylim(x_min, x_max)
            ax_y.set_ylim(y_min, y_max)
            ax_z.set_ylim(z_min, z_max)

            xticks = []
            tick = math.floor(t_start * 2.0) / 2.0
            while tick <= t_end + 1e-9:
                xticks.append(tick)
                tick += 0.5
            ax_z.set_xticks(xticks)

            fig.canvas.draw()
            fig.canvas.flush_events()

        time.sleep(PLOT_DT)

    plt.ioff()
    plt.show()


class VRRealtimeSampler:
    def __init__(self, local_port, buffer_size):
        self.local_port = local_port
        self.buffer_size = buffer_size

        self.sock = None
        self.pattern = re.compile(
            r"Controller-Right Position:\s*"
            r"([-+]?\d*\.?\d+)[ ,\t]+"
            r"([-+]?\d*\.?\d+)[ ,\t]+"
            r"([-+]?\d*\.?\d+)\s*"
            r"Rotation:\s*"
            r"([-+]?\d*\.?\d+)[ ,\t]+"
            r"([-+]?\d*\.?\d+)[ ,\t]+"
            r"([-+]?\d*\.?\d+)[ ,\t]+"
            r"([-+]?\d*\.?\d+)"
        )

        self.base_x = 0.0
        self.base_y = 0.0
        self.base_z = 0.0

        self.latest_valid = False
        self.latest_x = 0.0
        self.latest_y = 0.0
        self.latest_z = 0.0
        self.latest_qx = 0.0
        self.latest_qy = 0.0
        self.latest_qz = 0.0
        self.latest_qw = 1.0
        self.latest_addr = ("0.0.0.0", 0)

        self.next_sample_time = None

    def open(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", self.local_port))
        self.sock.settimeout(SOCKET_TIMEOUT)

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def _poll_latest_packet(self):
        got_new_packet = False

        while True:
            try:
                data, addr = self.sock.recvfrom(self.buffer_size)
                got_new_packet = True

                try:
                    message = data.decode("utf-8")
                except Exception:
                    continue

                match = self.pattern.search(message)
                if not match:
                    continue

                self.latest_x = float(match.group(1))
                self.latest_y = float(match.group(2))
                self.latest_z = float(match.group(3))
                self.latest_qx = float(match.group(4))
                self.latest_qy = float(match.group(5))
                self.latest_qz = float(match.group(6))
                self.latest_qw = float(match.group(7))
                self.latest_addr = addr
                self.latest_valid = True

            except socket.timeout:
                break

        return got_new_packet

    def initialize_base(self):
        print("=" * 60)
        print(f"Listening UDP on port {self.local_port}")
        print(f"前 {INIT_SECONDS:.1f} 秒采集 X/Y/Z 平均值作为基础坐标")
        print(f"VR 固定采样频率 = {VR_SAMPLE_HZ:.1f} Hz")
        print("=" * 60)

        start_time = time.time()
        sum_x = 0.0
        sum_y = 0.0
        sum_z = 0.0
        init_count = 0
        recv_count = 0
        last_freq_time = time.time()

        while True:
            got_new = self._poll_latest_packet()
            now = time.time()

            if got_new:
                recv_count += 1

            if now - last_freq_time >= 1.0:
                print(f"VR Receive Frequency: {recv_count} Hz")
                recv_count = 0
                last_freq_time = now

            elapsed = now - start_time

            if self.latest_valid and got_new and elapsed <= INIT_SECONDS:
                sum_x += self.latest_x
                sum_y += self.latest_y
                sum_z += self.latest_z
                init_count += 1

                print(
                    f"初始化中 {elapsed:.2f}/{INIT_SECONDS:.1f}s | "
                    f"采样数: {init_count} | "
                    f"x={self.latest_x:+.6f}, y={self.latest_y:+.6f}, z={self.latest_z:+.6f}"
                )

            if elapsed > INIT_SECONDS:
                break

        if init_count == 0:
            raise RuntimeError("初始化阶段没有收到有效 VR 数据")

        self.base_x = sum_x / init_count
        self.base_y = sum_y / init_count
        self.base_z = sum_z / init_count

        self.next_sample_time = time.time()

        print()
        print("=" * 60)
        print("基础坐标建立完成:")
        print(f"base_x = {self.base_x:+.6f}")
        print(f"base_y = {self.base_y:+.6f}")
        print(f"base_z = {self.base_z:+.6f}")
        print("=" * 60)
        print()

    def sample_pose(self):
        self._poll_latest_packet()

        if not self.latest_valid:
            return build_pose_from_offset(0.0, 0.0, 0.0)

        rel_x = self.latest_x - self.base_x
        rel_y = self.latest_y - self.base_y
        rel_z = self.latest_z - self.base_z

        tcp_x = clamp(rel_z, -LIMIT_DX, LIMIT_DX)
        tcp_y = clamp(-rel_x, -LIMIT_DY, LIMIT_DY)
        tcp_z = clamp(rel_y, -LIMIT_DZ, LIMIT_DZ)

        return build_pose_from_offset(tcp_x, tcp_y, tcp_z)

    def update_target_pose(self, last_target_pose):
        now = time.time()

        if self.next_sample_time is None:
            self.next_sample_time = now

        if now >= self.next_sample_time:
            new_pose = self.sample_pose()

            while now >= self.next_sample_time:
                self.next_sample_time += VR_SAMPLE_DT

            return new_pose

        return last_target_pose


def main():
    global ROBOT_IP
    parser = argparse.ArgumentParser(description="VR position follow for UR5e")
    parser.add_argument("--robot-ip", default=ROBOT_IP or None)
    args = parser.parse_args()
    if not args.robot_ip:
        parser.error("provide --robot-ip or set UR_ROBOT_IP")
    ROBOT_IP = args.robot_ip
    print("=" * 70)
    print("UR RTDE 轨迹文件/VR实时 跟随 + 实时示波器")
    print("=" * 70)
    print(f"USE_TRAJECTORY_FILE: {USE_TRAJECTORY_FILE}")
    print(f"Robot IP: {ROBOT_IP}")
    print(f"CONTROL_HZ: {CONTROL_HZ:.1f} Hz")
    print(f"PLOT_WINDOW_SEC: {PLOT_WINDOW_SEC:.1f} s")
    print(f"SAVE_TRACE_ENABLE: {SAVE_TRACE_ENABLE}")
    if SAVE_TRACE_ENABLE:
        print(f"SAVE_TRACE_FILE: {SAVE_TRACE_FILE}")

    print()
    print("工作起点 TCP 位姿:")
    print(f"  X  = {WORK_X:+.4f} m")
    print(f"  Y  = {WORK_Y:+.4f} m")
    print(f"  Z  = {WORK_Z:+.4f} m")
    print(f"  Rx = {WORK_RX:+.4f} rad")
    print(f"  Ry = {WORK_RY:+.4f} rad")
    print(f"  Rz = {WORK_RZ:+.4f} rad")
    print()

    traj = None
    start_pose = [WORK_X, WORK_Y, WORK_Z, WORK_RX, WORK_RY, WORK_RZ]
    end_pose = start_pose
    vr_sampler = None

    if USE_TRAJECTORY_FILE:
        print("正在读取轨迹文件...")
        traj = read_csv_trajectory(CSV_FILE)
        print(f"成功读取 {len(traj)} 个轨迹点")
        print(f"轨迹总时长: {traj[-1][0]:.3f} s")
        print()

        xs = [p[1] for p in traj]
        ys = [p[2] for p in traj]
        zs = [p[3] for p in traj]

        print("CSV 相对位移范围（原始值）:")
        print(f"  tcp_x: [{min(xs):+.4f}, {max(xs):+.4f}] m")
        print(f"  tcp_y: [{min(ys):+.4f}, {max(ys):+.4f}] m")
        print(f"  tcp_z: [{min(zs):+.4f}, {max(zs):+.4f}] m")
        print()

        start_pose = build_pose_from_offset(traj[0][1], traj[0][2], traj[0][3])
        end_pose = build_pose_from_offset(traj[-1][1], traj[-1][2], traj[-1][3])

        print_pose("轨迹起点 pose:", start_pose)
        print_pose("轨迹终点 pose:", end_pose)
    else:
        vr_sampler = VRRealtimeSampler(LOCAL_PORT, BUFFER_SIZE)
        vr_sampler.open()
        vr_sampler.initialize_base()
        start_pose = [WORK_X, WORK_Y, WORK_Z, WORK_RX, WORK_RY, WORK_RZ]
        end_pose = start_pose
        print_pose("VR 实时模式起点 pose:", start_pose)

    print("注意：请确认机械臂周围空间足够，示教器已处于 Remote / 外部控制状态。")
    input("确认安全后，按 Enter 开始连接 RTDE...")

    rtde_c = None
    rtde_r = None
    stop_plot_event = threading.Event()
    plot_thread = None
    trace_file = None
    trace_writer = None

    try:
        rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP, CONTROL_HZ)
        rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)

        print("RTDE 已连接。")
        time.sleep(0.5)

        actual_pose = rtde_r.getActualTCPPose()
        print_pose("当前实际 TCP pose:", actual_pose)

        print("先 moveL 到起点...")
        rtde_c.moveL(start_pose, MOVE_TO_START_SPEED, MOVE_TO_START_ACC)
        print("已到达起点。")
        print()

        if SAVE_TRACE_ENABLE:
            trace_file = open(SAVE_TRACE_FILE, "w", newline="", encoding="utf-8")
            trace_writer = csv.writer(trace_file)
            trace_writer.writerow([
                "time_sec",
                "target_x", "actual_x",
                "target_y", "actual_y",
                "target_z", "actual_z"
            ])
            print(f"已创建记录文件: {SAVE_TRACE_FILE}")

        plot_thread = threading.Thread(
            target=plot_thread_func,
            args=(stop_plot_event,),
            daemon=True
        )
        plot_thread.start()

        print(f"启动前倒计时 {START_COUNTDOWN_SEC} 秒...")
        for i in range(START_COUNTDOWN_SEC, 0, -1):
            print(f"{i}...")
            time.sleep(1.0)

        while True:
            print("开始运行...")
            run_start = time.perf_counter()
            next_time = time.perf_counter()
            next_plot_record_time = time.perf_counter()
            last_print_wall = time.time()
            loop_count = 0
            plot_record_count = 0

            if USE_TRAJECTORY_FILE:
                current_target_pose = start_pose
            else:
                current_target_pose = [WORK_X, WORK_Y, WORK_Z, WORK_RX, WORK_RY, WORK_RZ]

            while True:
                now = time.perf_counter()
                elapsed = now - run_start

                if USE_TRAJECTORY_FILE:
                    if elapsed > traj[-1][0]:
                        break

                    if USE_FILE_TIMING:
                        current_target_pose = interpolate_pose(traj, elapsed)
                    else:
                        idx = min(int(elapsed / DT), len(traj) - 1)
                        _, dx, dy, dz = traj[idx]
                        current_target_pose = build_pose_from_offset(dx, dy, dz)
                else:
                    current_target_pose = vr_sampler.update_target_pose(current_target_pose)

                rtde_c.servoL(
                    current_target_pose,
                    SERVO_SPEED,
                    SERVO_ACC,
                    DT,
                    LOOKAHEAD_TIME,
                    GAIN
                )

                actual_pose = rtde_r.getActualTCPPose()
                loop_count += 1

                if SAVE_TRACE_ENABLE and trace_writer is not None:
                    trace_writer.writerow([
                        f"{elapsed:.6f}",
                        f"{current_target_pose[0]:.6f}", f"{actual_pose[0]:.6f}",
                        f"{current_target_pose[1]:.6f}", f"{actual_pose[1]:.6f}",
                        f"{current_target_pose[2]:.6f}", f"{actual_pose[2]:.6f}",
                    ])
                    trace_file.flush()

                if now >= next_plot_record_time:
                    with plot_lock:
                        plot_data["t"].append(elapsed)
                        plot_data["x_ref"].append(current_target_pose[0])
                        plot_data["y_ref"].append(current_target_pose[1])
                        plot_data["z_ref"].append(current_target_pose[2])
                        plot_data["x_act"].append(actual_pose[0])
                        plot_data["y_act"].append(actual_pose[1])
                        plot_data["z_act"].append(actual_pose[2])

                    plot_record_count += 1
                    next_plot_record_time += PLOT_DT

                    if next_plot_record_time < time.perf_counter() - PLOT_DT:
                        next_plot_record_time = time.perf_counter()

                now_wall = time.time()
                if now_wall - last_print_wall >= 1.0:
                    print("=" * 70)
                    if USE_TRAJECTORY_FILE:
                        print(f"[文件模式] elapsed = {elapsed:.2f} / {traj[-1][0]:.2f} s")
                    else:
                        print(f"[VR实时模式] elapsed = {elapsed:.2f} s")
                    print(f"servo loop = {loop_count} Hz")
                    print(f"plot record = {plot_record_count} Hz")
                    print()
                    print(
                        f"target = ({current_target_pose[0]:+.4f}, "
                        f"{current_target_pose[1]:+.4f}, "
                        f"{current_target_pose[2]:+.4f}) m"
                    )
                    print(
                        f"actual = ({actual_pose[0]:+.4f}, "
                        f"{actual_pose[1]:+.4f}, "
                        f"{actual_pose[2]:+.4f}) m"
                    )
                    print("=" * 70)

                    loop_count = 0
                    plot_record_count = 0
                    last_print_wall = now_wall

                next_time += DT
                sleep_time = next_time - time.perf_counter()
                if sleep_time > 0:
                    time.sleep(sleep_time)
                else:
                    next_time = time.perf_counter()

            if USE_TRAJECTORY_FILE:
                print("轨迹播放完成。")
                rtde_c.servoStop()
                time.sleep(0.2)

                if not LOOP_PLAYBACK:
                    break

                print("循环模式：回到起点...")
                rtde_c.moveL(start_pose, MOVE_TO_START_SPEED, MOVE_TO_START_ACC)
                time.sleep(0.5)
            else:
                # VR 实时模式一直运行，除非 Ctrl+C
                pass

        print("任务结束，机械臂保持在当前末端位置。")

    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，停止机器人。")

    except Exception as e:
        print("程序异常:", e)

    finally:
        try:
            if trace_file is not None:
                trace_file.close()
                print(f"记录文件已保存: {SAVE_TRACE_FILE}")
        except Exception as e:
            print("关闭记录文件异常:", e)

        try:
            if rtde_c is not None:
                print("发送 servoStop / stopScript ...")
                rtde_c.servoStop()
                rtde_c.stopScript()
                rtde_c.disconnect()
        except Exception as e:
            print("RTDE 停止异常:", e)

        try:
            if rtde_r is not None:
                rtde_r.disconnect()
        except Exception:
            pass

        try:
            if vr_sampler is not None:
                vr_sampler.close()
        except Exception:
            pass

        stop_plot_event.set()
        print("程序结束。")


if __name__ == "__main__":
    main()
