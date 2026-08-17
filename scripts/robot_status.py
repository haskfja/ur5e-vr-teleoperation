'''
Author: your name
Date: 2026-05-07 15:38:30
LastEditTime: 2026-05-07 15:38:34
LastEditors: your name
Description:
FilePath: /UR_RobotArm/UR运行模式读取.py
可以输入预定的版权声明、个性签名、空行等
'''
import time
import argparse
import os
from rtde_receive import RTDEReceiveInterface

ROBOT_IP = os.environ.get("UR_ROBOT_IP", "")

def main():
    rtde_r = RTDEReceiveInterface(ROBOT_IP)

    while True:
        try:
            robot_mode = rtde_r.getRobotMode()
        except Exception:
            robot_mode = "N/A"

        try:
            robot_status = rtde_r.getRobotStatus()
        except Exception:
            robot_status = "N/A"

        try:
            safety_status = rtde_r.getSafetyStatusBits()
        except Exception:
            safety_status = "N/A"

        try:
            safety_mode = rtde_r.getSafetyMode()
        except Exception:
            safety_mode = "N/A"

        print("=" * 60)
        print("robot_mode      =", robot_mode)
        print("robot_status    =", robot_status)
        print("safety_mode     =", safety_mode)
        print("safety_status   =", safety_status)

        time.sleep(0.5)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read UR5e status")
    parser.add_argument("--robot-ip", default=ROBOT_IP or None)
    args = parser.parse_args()
    if not args.robot_ip:
        parser.error("provide --robot-ip or set UR_ROBOT_IP")
    ROBOT_IP = args.robot_ip
    main()
