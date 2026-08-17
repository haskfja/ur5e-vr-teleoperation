#!/usr/bin/env python3
import time
import math
import socket
import re

import rtde_control
import rtde_receive
import argparse
import os


# ============================================================
# UR 参数
# ============================================================
ROBOT_IP = os.environ.get("UR_ROBOT_IP", "")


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
# 工作起点 TCP 位姿（位置固定）
# 注意：这里的 Rx Ry Rz 是 UR 的旋转向量，不是欧拉角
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


# ============================================================
# 姿态限制（相对工作起点的欧拉角增量，单位：deg）
# 防止手腕姿态一下子拧太大
# ============================================================
LIMIT_ROLL_DEG = 60.0
LIMIT_PITCH_DEG = 60.0
LIMIT_YAW_DEG = 90.0


def clamp(v, vmin, vmax):
    return max(vmin, min(v, vmax))


def rad2deg(rad):
    return rad * 180.0 / math.pi


def deg2rad(deg):
    return deg * math.pi / 180.0


def wrap_to_pi(angle):
    """
    把角度包到 [-pi, pi]
    """
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def quaternion_to_euler(qx, qy, qz, qw):
    """
    四元数转欧拉角
    返回: roll, pitch, yaw （rad）
    """
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def rotvec_to_matrix(rx, ry, rz):
    """
    UR 旋转向量 -> 旋转矩阵
    """
    theta = math.sqrt(rx * rx + ry * ry + rz * rz)
    if theta < 1e-12:
        return [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]

    kx = rx / theta
    ky = ry / theta
    kz = rz / theta

    c = math.cos(theta)
    s = math.sin(theta)
    v = 1.0 - c

    return [
        [kx * kx * v + c,      kx * ky * v - kz * s, kx * kz * v + ky * s],
        [ky * kx * v + kz * s, ky * ky * v + c,      ky * kz * v - kx * s],
        [kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c],
    ]


def matrix_to_rotvec(R):
    """
    旋转矩阵 -> UR 旋转向量
    """
    trace = R[0][0] + R[1][1] + R[2][2]
    cos_theta = (trace - 1.0) * 0.5
    cos_theta = max(-1.0, min(1.0, cos_theta))
    theta = math.acos(cos_theta)

    if theta < 1e-12:
        return 0.0, 0.0, 0.0

    sin_theta = math.sin(theta)
    if abs(sin_theta) < 1e-12:
        # 接近 pi 的情况做个简化处理
        kx = math.sqrt(max(0.0, (R[0][0] + 1.0) * 0.5))
        ky = math.sqrt(max(0.0, (R[1][1] + 1.0) * 0.5))
        kz = math.sqrt(max(0.0, (R[2][2] + 1.0) * 0.5))
        return theta * kx, theta * ky, theta * kz

    kx = (R[2][1] - R[1][2]) / (2.0 * sin_theta)
    ky = (R[0][2] - R[2][0]) / (2.0 * sin_theta)
    kz = (R[1][0] - R[0][1]) / (2.0 * sin_theta)

    return theta * kx, theta * ky, theta * kz


def euler_xyz_to_matrix(roll, pitch, yaw):
    """
    roll-pitch-yaw -> 旋转矩阵
    采用 R = Rz(yaw) * Ry(pitch) * Rx(roll)
    """
    cr = math.cos(roll)
    sr = math.sin(roll)
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    cy = math.cos(yaw)
    sy = math.sin(yaw)

    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ]


def matrix_mul(A, B):
    return [
        [
            A[0][0] * B[0][j] + A[0][1] * B[1][j] + A[0][2] * B[2][j]
            for j in range(3)
        ],
        [
            A[1][0] * B[0][j] + A[1][1] * B[1][j] + A[1][2] * B[2][j]
            for j in range(3)
        ],
        [
            A[2][0] * B[0][j] + A[2][1] * B[1][j] + A[2][2] * B[2][j]
            for j in range(3)
        ],
    ]


def print_pose(title, pose):
    print(title)
    print(f"  X  = {pose[0]:+.4f} m")
    print(f"  Y  = {pose[1]:+.4f} m")
    print(f"  Z  = {pose[2]:+.4f} m")
    print(f"  Rx = {pose[3]:+.4f}")
    print(f"  Ry = {pose[4]:+.4f}")
    print(f"  Rz = {pose[5]:+.4f}")
    print()


class VROrientationSampler:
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

        self.latest_valid = False
        self.latest_roll = 0.0
        self.latest_pitch = 0.0
        self.latest_yaw = 0.0
        self.latest_addr = ("0.0.0.0", 0)

        self.base_roll = 0.0
        self.base_pitch = 0.0
        self.base_yaw = 0.0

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

                qx = float(match.group(4))
                qy = float(match.group(5))
                qz = float(match.group(6))
                qw = float(match.group(7))

                roll, pitch, yaw = quaternion_to_euler(qx, qy, qz, qw)

                self.latest_roll = roll
                self.latest_pitch = pitch
                self.latest_yaw = yaw
                self.latest_addr = addr
                self.latest_valid = True

            except socket.timeout:
                break

        return got_new_packet

    def initialize_base(self):
        print("=" * 60)
        print(f"Listening UDP on port {self.local_port}")
        print(f"前 {INIT_SECONDS:.1f} 秒采集手柄欧拉角均值作为姿态零位")
        print(f"VR 固定采样频率 = {VR_SAMPLE_HZ:.1f} Hz")
        print("=" * 60)

        start_time = time.time()
        sum_roll = 0.0
        sum_pitch = 0.0
        sum_yaw = 0.0
        init_count = 0

        while True:
            got_new = self._poll_latest_packet()
            now = time.time()
            elapsed = now - start_time

            if self.latest_valid and got_new and elapsed <= INIT_SECONDS:
                sum_roll += self.latest_roll
                sum_pitch += self.latest_pitch
                sum_yaw += self.latest_yaw
                init_count += 1

                print(
                    f"初始化中 {elapsed:.2f}/{INIT_SECONDS:.1f}s | "
                    f"采样数: {init_count} | "
                    f"roll={rad2deg(self.latest_roll):+.2f} deg, "
                    f"pitch={rad2deg(self.latest_pitch):+.2f} deg, "
                    f"yaw={rad2deg(self.latest_yaw):+.2f} deg"
                )

            if elapsed > INIT_SECONDS:
                break

        if init_count == 0:
            raise RuntimeError("初始化阶段没有收到有效 VR 姿态数据")

        self.base_roll = sum_roll / init_count
        self.base_pitch = sum_pitch / init_count
        self.base_yaw = sum_yaw / init_count
        self.next_sample_time = time.time()

        print()
        print("=" * 60)
        print("姿态零位建立完成:")
        print(f"base_roll  = {rad2deg(self.base_roll):+.3f} deg")
        print(f"base_pitch = {rad2deg(self.base_pitch):+.3f} deg")
        print(f"base_yaw   = {rad2deg(self.base_yaw):+.3f} deg")
        print("=" * 60)
        print()

    def sample_robot_rpy_delta(self):
        self._poll_latest_packet()

        if not self.latest_valid:
            return 0.0, 0.0, 0.0

        hand_roll = wrap_to_pi(self.latest_roll - self.base_roll)
        hand_pitch = wrap_to_pi(self.latest_pitch - self.base_pitch)
        hand_yaw = wrap_to_pi(self.latest_yaw - self.base_yaw)

        # 你给的映射关系推导后的机器人欧拉角增量
        robot_roll = hand_roll
        robot_pitch = -hand_pitch
        robot_yaw = hand_yaw

        robot_roll = clamp(robot_roll, -deg2rad(LIMIT_ROLL_DEG), deg2rad(LIMIT_ROLL_DEG))
        robot_pitch = clamp(robot_pitch, -deg2rad(LIMIT_PITCH_DEG), deg2rad(LIMIT_PITCH_DEG))
        robot_yaw = clamp(robot_yaw, -deg2rad(LIMIT_YAW_DEG), deg2rad(LIMIT_YAW_DEG))

        return robot_roll, robot_pitch, robot_yaw

    def update_target_pose(self, last_target_pose, work_rot_matrix):
        now = time.time()

        if self.next_sample_time is None:
            self.next_sample_time = now

        if now >= self.next_sample_time:
            d_roll, d_pitch, d_yaw = self.sample_robot_rpy_delta()

            delta_R = euler_xyz_to_matrix(d_roll, d_pitch, d_yaw)
            target_R = matrix_mul(work_rot_matrix, delta_R)
            rx, ry, rz = matrix_to_rotvec(target_R)

            target_pose = [WORK_X, WORK_Y, WORK_Z, rx, ry, rz]

            while now >= self.next_sample_time:
                self.next_sample_time += VR_SAMPLE_DT

            return target_pose, d_roll, d_pitch, d_yaw

        return last_target_pose, None, None, None


def main():
    global ROBOT_IP
    parser = argparse.ArgumentParser(description="VR orientation follow for UR5e")
    parser.add_argument("--robot-ip", default=ROBOT_IP or None)
    args = parser.parse_args()
    if not args.robot_ip:
        parser.error("provide --robot-ip or set UR_ROBOT_IP")
    ROBOT_IP = args.robot_ip
    print("=" * 70)
    print("UR RTDE VR 实时末端欧拉角跟随（位置固定）")
    print("=" * 70)
    print(f"Robot IP: {ROBOT_IP}")
    print(f"CONTROL_HZ: {CONTROL_HZ:.1f} Hz")
    print(f"VR_SAMPLE_HZ: {VR_SAMPLE_HZ:.1f} Hz")
    print()

    start_pose = [WORK_X, WORK_Y, WORK_Z, WORK_RX, WORK_RY, WORK_RZ]
    print_pose("工作起点 pose:", start_pose)

    work_rot_matrix = rotvec_to_matrix(WORK_RX, WORK_RY, WORK_RZ)

    vr_sampler = VROrientationSampler(LOCAL_PORT, BUFFER_SIZE)
    vr_sampler.open()
    vr_sampler.initialize_base()

    print("注意：只控制姿态，XYZ 固定在工作起点。")
    print("确认机械臂周围空间足够，示教器已处于 Remote / 外部控制状态。")
    input("确认安全后，按 Enter 开始连接 RTDE...")

    rtde_c = None
    rtde_r = None

    try:
        rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP, CONTROL_HZ)
        rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)

        print("RTDE 已连接。")
        time.sleep(0.5)

        actual_pose = rtde_r.getActualTCPPose()
        print_pose("当前实际 TCP pose:", actual_pose)

        print("先 moveL 到工作起点...")
        rtde_c.moveL(start_pose, MOVE_TO_START_SPEED, MOVE_TO_START_ACC)
        print("已到达工作起点。")
        print()

        print(f"启动前倒计时 {START_COUNTDOWN_SEC} 秒...")
        for i in range(START_COUNTDOWN_SEC, 0, -1):
            print(f"{i}...")
            time.sleep(1.0)

        print("开始 VR 姿态跟随...")

        run_start = time.perf_counter()
        next_time = time.perf_counter()
        last_print_wall = time.time()
        loop_count = 0

        current_target_pose = start_pose
        last_d_roll = 0.0
        last_d_pitch = 0.0
        last_d_yaw = 0.0

        while True:
            now = time.perf_counter()
            elapsed = now - run_start

            current_target_pose, d_roll, d_pitch, d_yaw = vr_sampler.update_target_pose(
                current_target_pose, work_rot_matrix
            )

            if d_roll is not None:
                last_d_roll = d_roll
                last_d_pitch = d_pitch
                last_d_yaw = d_yaw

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

            now_wall = time.time()
            if now_wall - last_print_wall >= 1.0:
                print("=" * 70)
                print(f"elapsed = {elapsed:.2f} s")
                print(f"servo loop = {loop_count} Hz")
                print()
                print(
                    f"robot_euler_delta(deg) = "
                    f"({rad2deg(last_d_roll):+.2f}, "
                    f"{rad2deg(last_d_pitch):+.2f}, "
                    f"{rad2deg(last_d_yaw):+.2f})"
                )
                print(
                    f"target_rotvec = "
                    f"({current_target_pose[3]:+.4f}, "
                    f"{current_target_pose[4]:+.4f}, "
                    f"{current_target_pose[5]:+.4f})"
                )
                print(
                    f"actual_rotvec = "
                    f"({actual_pose[3]:+.4f}, "
                    f"{actual_pose[4]:+.4f}, "
                    f"{actual_pose[5]:+.4f})"
                )
                print("=" * 70)

                loop_count = 0
                last_print_wall = now_wall

            next_time += DT
            sleep_time = next_time - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_time = time.perf_counter()

    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，停止机器人。")

    except Exception as e:
        print("程序异常:", e)

    finally:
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
            vr_sampler.close()
        except Exception:
            pass

        print("程序结束。")


if __name__ == "__main__":
    main()
