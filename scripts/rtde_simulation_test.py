#!/usr/bin/env python3
import time
import math
import threading
from collections import deque

import matplotlib.pyplot as plt
import rtde_control
import rtde_receive
import argparse
import os


# ============================================================
# UR 参数
# ============================================================

ROBOT_IP = os.environ.get("UR_ROBOT_IP", "")


# ============================================================
# RTDE 控制频率
# ============================================================

CONTROL_HZ = 125.0
DT = 1.0 / CONTROL_HZ


# ============================================================
# 轨迹参数
# ============================================================

PERIOD_SEC = 5.0

AMP_X = 0.10      # X ±10 cm
AMP_Y = 0.20      # Y ±20 cm
AMP_Z = 0.10      # Z ±10 cm

MAX_TCP_LINEAR_SPEED = 0.50
ACC = 1.50

# 小比例位置补偿，先很小，防止振荡
USE_SMALL_FEEDBACK = True
KP = 0.35


# ============================================================
# 实时绘图参数
# ============================================================

PLOT_HZ = 30.0
PLOT_DT = 1.0 / PLOT_HZ

# 只看最近 2.5 秒，横坐标放大
PLOT_WINDOW_SEC = 2.5

MAX_POINTS = 800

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


def limit_speed(vx, vy, vz, max_speed):
    norm = math.sqrt(vx * vx + vy * vy + vz * vz)

    if norm > max_speed:
        scale = max_speed / norm
        vx *= scale
        vy *= scale
        vz *= scale

    return vx, vy, vz


def trajectory(t):
    """
    YZ 平面 8 字 + X 小幅前后运动

    位置：
      x = Ax sin(theta)
      y = Ay sin(theta)
      z = Az sin(2theta)

    速度前馈：
      vx = dx/dt
      vy = dy/dt
      vz = dz/dt
    """

    omega = 2.0 * math.pi / PERIOD_SEC
    theta = omega * t

    x_ref = AMP_X * math.sin(theta)
    y_ref = AMP_Y * math.sin(theta)
    z_ref = AMP_Z * math.sin(2.0 * theta)

    vx_ff = AMP_X * omega * math.cos(theta)
    vy_ff = AMP_Y * omega * math.cos(theta)
    vz_ff = AMP_Z * 2.0 * omega * math.cos(2.0 * theta)

    return x_ref, y_ref, z_ref, vx_ff, vy_ff, vz_ff


def plot_thread_func(stop_event):
    plt.ion()

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    ax_x, ax_y, ax_z = axes

    # X
    line_x_ref, = ax_x.plot(
        [], [],
        linestyle='-',
        linewidth=2.2,
        color='tab:blue',
        label="X set"
    )
    line_x_act, = ax_x.plot(
        [], [],
        linestyle='-',
        linewidth=2.2,
        color='tab:red',
        label="X actual"
    )

    # Y
    line_y_ref, = ax_y.plot(
        [], [],
        linestyle='-',
        linewidth=2.2,
        color='tab:green',
        label="Y set"
    )
    line_y_act, = ax_y.plot(
        [], [],
        linestyle='-',
        linewidth=2.2,
        color='tab:orange',
        label="Y actual"
    )

    # Z
    line_z_ref, = ax_z.plot(
        [], [],
        linestyle='-',
        linewidth=2.2,
        color='tab:purple',
        label="Z set"
    )
    line_z_act, = ax_z.plot(
        [], [],
        linestyle='-',
        linewidth=2.2,
        color='tab:brown',
        label="Z actual"
    )

    ax_x.set_ylabel("X / m")
    ax_y.set_ylabel("Y / m")
    ax_z.set_ylabel("Z / m")
    ax_z.set_xlabel("Time / s")

    for ax in axes:
        ax.grid(True, alpha=0.35)

    ax_x.legend(loc="upper left")
    ax_y.legend(loc="upper left")
    ax_z.legend(loc="upper left")

    fig.suptitle("RTDE speedL Realtime TCP Tracking")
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

            ax_x.set_ylim(-0.14, 0.14)
            ax_y.set_ylim(-0.24, 0.24)
            ax_z.set_ylim(-0.14, 0.14)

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


def main():
    global ROBOT_IP
    parser = argparse.ArgumentParser(description="RTDE tracking test for UR5e")
    parser.add_argument("--robot-ip", default=ROBOT_IP or None)
    args = parser.parse_args()
    if not args.robot_ip:
        parser.error("provide --robot-ip or set UR_ROBOT_IP")
    ROBOT_IP = args.robot_ip

    print("UR RTDE speedL 虚拟 VR 8 字跟随测试")
    print("Robot IP:", ROBOT_IP)
    print()
    print(f"RTDE 控制频率: {CONTROL_HZ:.1f} Hz")
    print(f"周期: {PERIOD_SEC:.1f} s")
    print(f"X 振幅: ±{AMP_X * 100:.1f} cm")
    print(f"Y 振幅: ±{AMP_Y * 100:.1f} cm")
    print(f"Z 振幅: ±{AMP_Z * 100:.1f} cm")
    print(f"最大 TCP 速度: {MAX_TCP_LINEAR_SPEED:.2f} m/s")
    print(f"ACC: {ACC:.2f} m/s^2")
    print(f"USE_SMALL_FEEDBACK: {USE_SMALL_FEEDBACK}")
    print(f"KP: {KP:.2f}")
    print(f"PLOT_WINDOW_SEC: {PLOT_WINDOW_SEC:.1f} s")
    print()
    print("注意：确认机械臂周围空间足够，示教器在 Remote/可外部控制状态。")
    print("按 Ctrl+C 停止。")
    print()

    input("确认安全后，按 Enter 连接 RTDE 并开始...")

    rtde_c = None
    rtde_r = None

    stop_plot_event = threading.Event()
    plot_thread = None

    try:
        rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP, CONTROL_HZ)
        rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)

        print("RTDE 已连接。等待 1 秒读取当前 TCP 为中心点...")
        time.sleep(1.0)

        center_pose = rtde_r.getActualTCPPose()
        center_x = center_pose[0]
        center_y = center_pose[1]
        center_z = center_pose[2]

        print()
        print("中心 TCP:")
        print(f"center_x = {center_x:+.6f}")
        print(f"center_y = {center_y:+.6f}")
        print(f"center_z = {center_z:+.6f}")
        print()

        plot_thread = threading.Thread(
            target=plot_thread_func,
            args=(stop_plot_event,),
            daemon=True
        )
        plot_thread.start()

        print("启动前 5 秒，发送 0 速度...")
        for i in range(5, 0, -1):
            print(f"{i}...")
            rtde_c.speedL([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ACC, DT)
            time.sleep(1.0)

        print("开始 RTDE speedL 运动。")

        start_time = time.perf_counter()
        next_time = time.perf_counter()
        next_plot_record_time = time.perf_counter()
        last_print_time = time.time()

        loop_count = 0
        record_count = 0

        while True:
            now = time.perf_counter()
            elapsed = now - start_time

            x_ref, y_ref, z_ref, vx_ff, vy_ff, vz_ff = trajectory(elapsed)

            actual_pose = rtde_r.getActualTCPPose()

            x_act = actual_pose[0] - center_x
            y_act = actual_pose[1] - center_y
            z_act = actual_pose[2] - center_z

            if USE_SMALL_FEEDBACK:
                ex = x_ref - x_act
                ey = y_ref - y_act
                ez = z_ref - z_act

                vx = vx_ff + KP * ex
                vy = vy_ff + KP * ey
                vz = vz_ff + KP * ez
            else:
                vx = vx_ff
                vy = vy_ff
                vz = vz_ff

            vx, vy, vz = limit_speed(vx, vy, vz, MAX_TCP_LINEAR_SPEED)

            rtde_c.speedL(
                [vx, vy, vz, 0.0, 0.0, 0.0],
                ACC,
                DT
            )

            loop_count += 1

            if now >= next_plot_record_time:
                with plot_lock:
                    plot_data["t"].append(elapsed)

                    plot_data["x_ref"].append(x_ref)
                    plot_data["y_ref"].append(y_ref)
                    plot_data["z_ref"].append(z_ref)

                    plot_data["x_act"].append(x_act)
                    plot_data["y_act"].append(y_act)
                    plot_data["z_act"].append(z_act)

                record_count += 1
                next_plot_record_time += PLOT_DT

                if next_plot_record_time < time.perf_counter() - PLOT_DT:
                    next_plot_record_time = time.perf_counter()

            now_wall = time.time()
            if now_wall - last_print_time >= 1.0:
                print("=" * 70)
                print(f"elapsed = {elapsed:.2f} s")
                print(f"RTDE speedL loop = {loop_count} Hz")
                print(f"Plot record = {record_count} Hz")
                print()
                print(f"ref = ({x_ref:+.4f}, {y_ref:+.4f}, {z_ref:+.4f}) m")
                print(f"act = ({x_act:+.4f}, {y_act:+.4f}, {z_act:+.4f}) m")
                print(f"cmd = ({vx:+.4f}, {vy:+.4f}, {vz:+.4f}) m/s")
                print("=" * 70)

                loop_count = 0
                record_count = 0
                last_print_time = now_wall

            next_time += DT
            sleep_time = next_time - time.perf_counter()

            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_time = time.perf_counter()

    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，停止机器人。")

    except Exception as e:
        print("程序异常：", e)

    finally:
        try:
            if rtde_c is not None:
                print("发送 speedStop...")
                rtde_c.speedStop()
                rtde_c.stopScript()
                rtde_c.disconnect()
        except Exception as e:
            print("RTDE 停止异常：", e)

        try:
            if rtde_r is not None:
                rtde_r.disconnect()
        except Exception:
            pass

        stop_plot_event.set()
        print("程序结束。")


if __name__ == "__main__":
    main()
