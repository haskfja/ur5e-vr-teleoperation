'''
Author: your name
Date: 2026-05-07 20:28:08
LastEditTime: 2026-05-07 21:02:13
LastEditors: your name
Description:
FilePath: /UR_RobotArm/跟随曲线绘制.py
可以输入预定的版权声明、个性签名、空行等
'''
import pandas as pd
import matplotlib.pyplot as plt


CSV_FILE = "tcp_figure8_log.csv"


def main():
    df = pd.read_csv(CSV_FILE)

    t = df["elapsed_time_s"]

    # 设定轨迹：本来就是相对运动量
    x_ref = df["x_ref_m"]
    y_ref = df["y_ref_m"]
    z_ref = df["z_ref_m"]

    # 实际 TCP：绝对位置，减去初始位置，变成相对位移
    actual_x = df["actual_tcp_x_m"] - df["actual_tcp_x_m"].iloc[0]
    actual_y = df["actual_tcp_y_m"] - df["actual_tcp_y_m"].iloc[0]
    actual_z = df["actual_tcp_z_m"] - df["actual_tcp_z_m"].iloc[0]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    # X
    axes[0].plot(t, x_ref, label="Set X")
    axes[0].plot(t, actual_x, label="Actual TCP X")
    axes[0].set_ylabel("X / m")
    axes[0].set_title("X Position Tracking")
    axes[0].legend()
    axes[0].grid(True)

    # Y
    axes[1].plot(t, y_ref, label="Set Y")
    axes[1].plot(t, actual_y, label="Actual TCP Y")
    axes[1].set_ylabel("Y / m")
    axes[1].set_title("Y Position Tracking")
    axes[1].legend()
    axes[1].grid(True)

    # Z
    axes[2].plot(t, z_ref, label="Set Z")
    axes[2].plot(t, actual_z, label="Actual TCP Z")
    axes[2].set_xlabel("Time / s")
    axes[2].set_ylabel("Z / m")
    axes[2].set_title("Z Position Tracking")
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
