# UR5e VR Teleoperation

Real-robot VR teleoperation and high-frequency RTDE control experiments for a Universal Robots UR5e arm.

This repository presents a focused subset of a larger local research workspace. It contains no tactile or other sensor-collection code and no private experiment data.

## Demo

![UR5e VR teleoperation demo](assets/ur5e-vr-demo.gif)

[Watch the full 12-second demo](assets/ur5e-vr-demo.mp4)

**Control path:** VR input at 25 Hz → position/orientation mapping → RTDE control at 125 Hz → real UR5e.

## What I contributed

- VR position and orientation mapping to UR5e TCP commands.
- RTDE-based high-frequency servo control and trajectory tracking.
- MuJoCo pre-checks for linear motion and workspace validation.
- Safe-home and robot-status utilities for staged hardware deployment.

## Architecture

```text
VR UDP pose stream
        |
        v
coordinate mapping and limits
        |
        v
RTDE servoL / URScript control  --->  UR5e controller  --->  real robot
        |
        v
tracking logs and offline plots
```

## Hardware and software

- Universal Robots UR5e or compatible UR controller
- Python 3.10+
- `ur_rtde`
- MuJoCo for simulation-only validation
- A VR pose source that sends the expected UDP packet format

Install Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

## Safe usage

The scripts can command a real robot. Use the following order:

1. Run `--help` and inspect the configured limits.
2. Validate the scene with `simulate_linear_motion.py`.
3. Confirm the robot is clear, powered safely, and the emergency stop is available.
4. Run the status utility before sending motion commands.
5. Start with a low-speed, small-range test.

Never run a motion script with a robot IP copied from this repository. Supply the address explicitly or through `UR_ROBOT_IP`.

## Examples

```bash
python scripts/robot_status.py --robot-ip ROBOT_IP_ADDRESS
python scripts/safe_home.py --robot-ip ROBOT_IP_ADDRESS
UR5E_MUJOCO_SCENE=/path/to/scene.xml python scripts/simulate_linear_motion.py
python scripts/vr_follow.py --robot-ip ROBOT_IP_ADDRESS
python scripts/orientation_follow.py --robot-ip ROBOT_IP_ADDRESS
```

The VR scripts expect the pose-stream format used in the original experiment. Hardware-specific network and coordinate calibration remain deployment parameters.

## Limitations

- No public dataset is included.
- No claim is made that the scripts are plug-and-play across all UR5e firmware versions.
- Real-robot testing requires independent safety review.

## License

The code in this repository is released under the MIT License. Robot vendor SDKs and models remain subject to their own licenses.
