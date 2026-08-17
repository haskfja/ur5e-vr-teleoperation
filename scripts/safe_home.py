'''
Author: your name
Date: 2026-05-07 11:32:29
LastEditTime: 2026-05-07 12:16:16
LastEditors: your name
Description:
FilePath: /UR_RobotArm/测试UR机械臂各关节回到初始位置代码.py
可以输入预定的版权声明、个性签名、空行等
'''
import socket
import time
import math
import argparse
import os


# ============================================================
# 机械臂网络参数
# ============================================================

ROBOT_IP = os.environ.get("UR_ROBOT_IP", "")
ROBOT_PORT = 30002            # Secondary Interface


# ============================================================
# 推荐安全初始位
# ============================================================

# 对应角度：
# [0°, -90°, 0°, -90°, 0°, 0°]

SAFE_HOME_Q = [
    math.radians(0),
    math.radians(-90),
    math.radians(0),
    math.radians(-90),
    math.radians(0),
    math.radians(0),
]


# ============================================================
# movej 参数
# ============================================================

MOVE_ACC = 0.30   # rad/s^2
MOVE_VEL = 0.30   # rad/s


def send_urscript(script: str, timeout: float = 5.0):
    """
    向 UR 控制器发送 URScript
    """
    with socket.create_connection((ROBOT_IP, ROBOT_PORT), timeout=timeout) as s:
        s.sendall(script.encode("utf-8"))
        time.sleep(0.2)


def movej_to_q(target_q):
    """
    movej 关节运动
    """

    q_str = "[" + ", ".join(f"{x:.6f}" for x in target_q) + "]"

    script = f"""
def move_to_safe_home():
  stopl(0.5)
  sleep(0.2)
  movej({q_str}, a={MOVE_ACC:.6f}, v={MOVE_VEL:.6f}, t=0, r=0)
end
"""

    send_urscript(script)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Move UR5e to a safe home pose")
    parser.add_argument("--robot-ip", default=ROBOT_IP or None)
    args = parser.parse_args()
    if not args.robot_ip:
        parser.error("provide --robot-ip or set UR_ROBOT_IP")
    ROBOT_IP = args.robot_ip

    print("UR5/CB3 回推荐安全初始位程序")
    print("机械臂 IP:", ROBOT_IP)
    print()

    print("目标关节角度：")
    print("[0°, -90°, 0°, -90°, 0°, 0°]")
    print()

    input("确认机械臂周围安全、急停可用后，按 Enter 执行...")

    movej_to_q(SAFE_HOME_Q)

    print("已发送：回推荐安全初始位")
