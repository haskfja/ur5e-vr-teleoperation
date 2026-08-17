#!/usr/bin/env python3
"""
simulate_linear_motion.py
=========================
在 MuJoCo 中加载 UR5e 模型，演示定姿态匀速直线运动。

1. 从安全位 → 工作起点
2. 设定目标姿态（八选一）
3. 沿 TCP-Z 轴匀速直线运动一段距离
4. 返回工作起点 → 安全位

用法:
  conda activate robodev
  python3 simulate_linear_motion.py

参数在脚本顶部修改。
"""

import math
import time
import sys
import os
import numpy as np

import mujoco
import mujoco.viewer

# ============================================================
# 模型路径
# ============================================================
SCENE_XML = os.environ.get("UR5E_MUJOCO_SCENE", "")

# ============================================================
# 安全初始位 & 工作起点
# ============================================================
SAFE_HOME_Q_DEG = np.array([0.0, -90.0, 0.0, -90.0, 0.0, 0.0])
WORK_START_Q_DEG = np.array([0.0, -90.0, -90.0, -180.0, -90.0, 0.0])

# ============================================================
# 八姿态 (与 Reality/demo_linear_motion.py 一致)
# ============================================================
ORIENTATIONS = {
    "朝上平放": ( math.pi,     0.0,       0.0),
    "朝下平放": ( 0.0,         0.0,       0.0),
    "朝前侧立": ( 0.0,         math.pi/2, 0.0),
    "朝后侧立": ( 0.0,        -math.pi/2, 0.0),
    "朝左侧立": (-math.pi/2,   0.0,       0.0),
    "朝右侧立": ( math.pi/2,   0.0,       0.0),
    "交叉轴+":  (-0.675511,   0.675511,  0.0),
    "交叉轴-":  ( 1.545931,  -1.545931,  0.0),
}

# ============================================================
# 直线运动参数 — 在此修改！
# ============================================================
ORIENTATION_LABEL = "交叉轴+"
SPEED_MM_PER_S = 10.0        # 速度 mm/s
MOVE_DISTANCE_MM = 250.0      # 运动距离 mm
POSE_HOLD = 13.0              # 到达后停留 (s)

# ============================================================
# IK 参数
# ============================================================
IK_STEPS = 300
IK_TOLERANCE = 1e-4
IK_DT = 0.015
IK_DAMPING = 0.05

# ============================================================
# 插值参数
# ============================================================
JOINT_INTERP_STEPS = 150
JOINT_INTERP_DELAY = 0.025
LINEAR_ANIM_STEPS = 200       # 直线运动的帧数
LINEAR_ANIM_DELAY = 0.02      # 帧间延迟 → 控制动画速度（视觉用，不影响物理）


def rotvec_to_quat(rx, ry, rz):
    theta = math.sqrt(rx * rx + ry * ry + rz * rz)
    if theta < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    kx, ky, kz = rx / theta, ry / theta, rz / theta
    sin_half = math.sin(theta / 2)
    return np.array([math.cos(theta / 2), kx * sin_half, ky * sin_half, kz * sin_half])


def get_ee_site_id(model, site_name="attachment_site"):
    try:
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    except Exception:
        print("可用 sites:")
        for i in range(model.nsite):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i)
            print(f"  {i}: {name}")
        raise


def get_ee_pose(model, data, site_id):
    pos = data.site_xpos[site_id].copy()
    xmat = data.site_xmat[site_id].reshape(3, 3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, xmat.flatten())
    return pos, quat


def jacobian_site(model, data, site_id):
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jac_pos, jac_rot, site_id)
    return np.vstack([jac_pos, jac_rot])


def quat_error(q_current, q_target):
    w_c, x_c, y_c, z_c = q_current
    w_t, x_t, y_t, z_t = q_target
    w_err = w_t * w_c + x_t * x_c + y_t * y_c + z_t * z_c
    x_err = -w_t * x_c + x_t * w_c - y_t * z_c + z_t * y_c
    y_err = -w_t * y_c + x_t * z_c + y_t * w_c - z_t * x_c
    z_err = -w_t * z_c - x_t * y_c + y_t * x_c + z_t * w_c
    if w_err < 0:
        x_err, y_err, z_err = -x_err, -y_err, -z_err
    return 2.0 * np.array([x_err, y_err, z_err])


def solve_ik(model, data, site_id, target_pos, target_quat):
    for _ in range(IK_STEPS):
        pos, quat = get_ee_pose(model, data, site_id)
        pos_err = target_pos - pos
        rot_err = quat_error(quat, target_quat)
        err = np.concatenate([pos_err, rot_err])
        if np.max(np.abs(err)) < IK_TOLERANCE:
            return True
        J = jacobian_site(model, data, site_id)
        JJT = J @ J.T + IK_DAMPING ** 2 * np.eye(6)
        dq = J.T @ np.linalg.solve(JJT, err)
        data.qpos[:model.nu] += IK_DT * dq
        mujoco.mj_forward(model, data)
    return False


def animate_joints(model, data, viewer, q_start, q_end, steps):
    for i in range(steps + 1):
        if not viewer.is_running(): return
        data.qpos[:6] = (1 - i/steps) * q_start + (i/steps) * q_end
        mujoco.mj_forward(model, data)
        viewer.sync()
        time.sleep(JOINT_INTERP_DELAY)


def animate_linear(model, data, viewer, site_id, start_pos, direction, distance, steps, target_quat):
    """沿直线动画：保持 target_quat 姿态，末端沿 direction 匀速移动"""
    direction = direction / np.linalg.norm(direction)
    for i in range(steps + 1):
        if not viewer.is_running(): return
        t = i / steps
        target_pos = start_pos + direction * distance * t
        solve_ik(model, data, site_id, target_pos, target_quat)
        viewer.sync()
        time.sleep(LINEAR_ANIM_DELAY)


def hold(viewer, duration):
    start = time.time()
    while time.time() - start < duration:
        if not viewer.is_running(): return
        viewer.sync()
        time.sleep(0.05)


def main():
    if not SCENE_XML:
        raise SystemExit("Set UR5E_MUJOCO_SCENE to a local UR5e MuJoCo scene.xml")
    speed_mps = SPEED_MM_PER_S / 1000.0
    distance_m = MOVE_DISTANCE_MM / 1000.0

    print("=" * 60)
    print("  MuJoCo UR5e 八姿态匀速直线运动仿真")
    print("=" * 60)
    print(f"  速度: {SPEED_MM_PER_S:.1f} mm/s")
    print(f"  距离: {MOVE_DISTANCE_MM:.1f} mm")
    print(f"  每姿态耗时: ~{distance_m/speed_mps:.1f} s")
    print(f"  共 {len(ORIENTATIONS)} 个姿态")
    print()
    print("  操作: 自动演示，按 Ctrl+C 退出")
    print("=" * 60)
    print()

    model = mujoco.MjModel.from_xml_path(SCENE_XML)
    data = mujoco.MjData(model)
    site_id = get_ee_site_id(model, "attachment_site")

    safe_q = np.radians(SAFE_HOME_Q_DEG)
    work_q = np.radians(WORK_START_Q_DEG)

    # 获取工作起点位姿
    data.qpos[:6] = work_q.copy()
    mujoco.mj_forward(model, data)
    work_pos, _ = get_ee_pose(model, data, site_id)
    print(f"工作起点位姿: ({work_pos[0]:.4f}, {work_pos[1]:.4f}, {work_pos[2]:.4f})")
    print()

    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=False
    ) as viewer:

        try:
            # --- 安全位 → 工作起点 ---
            print(">>> 安全初始位 → 工作起点")
            data.qpos[:6] = safe_q
            mujoco.mj_forward(model, data)
            animate_joints(model, data, viewer, safe_q, work_q, JOINT_INTERP_STEPS)
            hold(viewer, POSE_HOLD)
            print("  ✓ 已到达工作起点")
            print()

            # --- 预计算所有八个姿态的 IK 关节角 ---
            print("预计算八个姿态的 IK 关节角 ...")
            all_ori_qs = []  # [(label, q_solution), ...]
            for label, (rx_i, ry_i, rz_i) in ORIENTATIONS.items():
                quat_i = rotvec_to_quat(rx_i, ry_i, rz_i)
                data.qpos[:6] = work_q.copy()
                mujoco.mj_forward(model, data)
                ok = solve_ik(model, data, site_id, work_pos.copy(), quat_i)
                q_i = data.qpos[:6].copy()
                all_ori_qs.append((label, q_i, ok))
                status = "✓" if ok else "⚠"
                print(f"  {status} {label}: q(deg)=[{q_i[0]*180/math.pi:.1f}, {q_i[1]*180/math.pi:.1f}, {q_i[2]*180/math.pi:.1f}, {q_i[3]*180/math.pi:.1f}, {q_i[4]*180/math.pi:.1f}, {q_i[5]*180/math.pi:.1f}]")
            print()

            # --- 依次执行八个姿态的直线运动 ---
            prev_q = work_q  # 上一个姿态的关节角，初始为工作起点

            for idx, (label, ori_q, ik_ok) in enumerate(all_ori_qs, 1):
                print(f"{'='*40}")
                print(f"  姿态 {idx}/8: {label}")
                print(f"{'='*40}")
                print()

                # 过渡到目标姿态
                print(f">>> 动画: → {label}，缓慢过渡中...")
                animate_joints(model, data, viewer, prev_q, ori_q, JOINT_INTERP_STEPS)
                pos, quat = get_ee_pose(model, data, site_id)
                print(f"  到位末端位姿: pos=({pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f})")
                hold(viewer, POSE_HOLD)
                print(f"  ✓ 已到达: {label}")
                print()

                # 计算 TCP-Z 方向（世界坐标系）
                xmat = data.site_xmat[site_id].reshape(3, 3)
                tcp_z_world = xmat[:, 2]
                tcp_z_world = tcp_z_world / np.linalg.norm(tcp_z_world)

                # 匀速直线运动
                print(f">>> 沿 TCP-Z 匀速直线运动 ...")
                print(f"    TCP-Z 方向(世界): ({tcp_z_world[0]:+.4f}, {tcp_z_world[1]:+.4f}, {tcp_z_world[2]:+.4f})")
                print(f"    速度: {SPEED_MM_PER_S:.1f} mm/s  距离: {MOVE_DISTANCE_MM:.1f} mm")

                start_pos = pos.copy()
                quat_target = rotvec_to_quat(*ORIENTATIONS[label])
                animate_linear(model, data, viewer, site_id,
                               start_pos, tcp_z_world, distance_m, LINEAR_ANIM_STEPS, quat_target)

                pos_end, _ = get_ee_pose(model, data, site_id)
                actual_dist = np.linalg.norm(pos_end - start_pos) * 1000
                print(f"  实际移动: {actual_dist:.1f} mm")
                hold(viewer, POSE_HOLD)
                print(f"  ✓ 直线运动完成")
                print()

                # 返回工作起点（平滑）
                print(f">>> 返回工作起点")
                q_after_move = data.qpos[:6].copy()
                solve_ik(model, data, site_id, work_pos.copy(),
                         rotvec_to_quat(*ORIENTATIONS[label]))
                q_back = data.qpos[:6].copy()
                animate_joints(model, data, viewer, q_after_move, q_back, JOINT_INTERP_STEPS // 2)
                hold(viewer, POSE_HOLD * 0.5)
                print(f"  ✓ 已返回工作起点")
                print()

                # 更新 prev_q 为当前姿态的关节角（下一个姿态从这里过渡）
                prev_q = ori_q

            # --- 回安全位 ---
            print("=" * 40)
            print("  八姿态全部完成！")
            print("=" * 40)
            print()
            print(">>> 返回安全初始位")
            q_current = data.qpos[:6].copy()
            animate_joints(model, data, viewer, q_current, safe_q, JOINT_INTERP_STEPS)
            hold(viewer, POSE_HOLD)
            print("  ✓ 已回到安全初始位")
            print()

            print("=" * 60)
            print("  仿真结束。确认方向无误后可上真机:")
            print("  cd Reality && python3 demo_linear_motion.py")
            print("=" * 60)

            # 让用户有时间看最终状态
            hold(viewer, 3.0)

        except KeyboardInterrupt:
            pass

    print()
    print("仿真关闭。")


if __name__ == "__main__":
    main()
