# RRC IIIT Hyderabad — Technical Evaluation

**Research Internship Shortlisting Exercise**
**Robotics Research Center, IIIT Hyderabad**

---

## Overview

This repository contains my submission for the RRC technical evaluation task covering:

- **Task A:** Actuator-level quadrotor control in PX4 SITL via ROS 2
- **Task B:** Learning-based hover policy using Isaac Lab + sim-to-sim transfer to Gazebo

---

## System

| Component | Version |
|---|---|
| OS | Ubuntu 22.04 |
| GPU | NVIDIA RTX 4070 Ti Super (16 GB) |
| ROS2 | Humble |
| PX4 | v1.17.0-alpha |
| Gazebo | Harmonic (gz-sim8) |
| Isaac Lab | 0.54.3 |
| Isaac Sim | 4.5.0 |

---

## Task A — Actuator-Level Control

**File:** `task_a/controller.py`

A ROS 2 node that controls the x500 quadrotor at the actuator level by publishing
directly to `/fmu/in/actuator_motors`, bypassing all PX4 internal controllers.

### Architecture

```
Position Error (NED)
      │
      ▼
Z Altitude PID ──────────────────► Collective Thrust
      │
XY Position PD → body-frame tilt
      │
      ▼
Attitude PD (angle error + Euler-rate damping)
      │
      ▼
x500 Mixer → 4 motor commands [0, 1]
      │
      ▼
/fmu/in/actuator_motors
```

### Key Parameters

| Parameter | Value | Note |
|---|---|---|
| `hover_thrust` | 0.73 | Empirically tuned via ramp test |
| `Kp_z / Kd_z / Ki_z` | 0.25 / 0.5 / 0.015 | Altitude PID |
| `Kp_xy / Kd_xy` | 0.08 / 0.15 | Position PD |
| `K_att_rp / K_gyro` | 0.15 / 0.05 | Attitude PD |
| `max_tilt` | 8° | Safety clamp |

### Running

```bash
# Terminal 1 — PX4 + Gazebo
conda deactivate && conda deactivate
export CMAKE_PREFIX_PATH=/usr/lib/x86_64-linux-gnu/cmake:$CMAKE_PREFIX_PATH
export CMAKE_POLICY_VERSION_MINIMUM=3.5
cd /path/to/PX4-Autopilot
make px4_sitl gz_x500

# Terminal 2 — DDS bridge
micro-xrce-dds-agent udp4 -p 8888

# Terminal 3 — PX4 params
param set COM_ARM_WO_GPS 1
param set NAV_DLL_ACT 0
param set COM_DISARM_PRFLT 0
param set COM_RCL_EXCEPT 4
param set COM_DISARM_LAND -1

# Terminal 4 — Controller
source /opt/ros/humble/setup.bash
source /path/to/ros2_ws/install/setup.bash
ros2 run px4_controller controller
```

### Results

- Stable hover at 2m altitude (steady-state error < 0.05m)
- 5m position step demonstrated
- Attitude tracking error < 0.5°
- CSV flight log generated automatically for analysis

---

## Task B — Learning-Based Hover Policy

### Environment

**File:** `task_b/hover_env.py`

Custom Isaac Lab environment (`Isaac-Quad-Hover-Direct-v0`) built on the Crazyflie model
with per-motor thrust allocation via the X-frame mixer.

| Component | Specification |
|---|---|
| Observation | 13-dim: vel, ang\_vel, gravity, pos\_error, action\_rate |
| Action | 4 per-motor thrusts ∈ [-1, 1] |
| Reward | distance + alive - lin\_vel - ang\_vel - tilt - action\_rate - yaw\_rate |
| Termination | z < 0.1m or z > 3.0m (died) / 12s timeout |
| Hover target | Fixed at z = 1.0m |

### Training

```bash
conda activate isaaclab
export LD_LIBRARY_PATH=.../nvidia/cusparselt/lib:$LD_LIBRARY_PATH
cd ~/IsaacLab

# Copy environment files
cp task_b/hover_env.py source/isaaclab_tasks/isaaclab_tasks/direct/quad_hover/
cp task_b/__init__.py source/isaaclab_tasks/isaaclab_tasks/direct/quad_hover/
cp task_b/agents/rsl_rl_ppo_cfg.py source/isaaclab_tasks/isaaclab_tasks/direct/quad_hover/agents/

# Train
python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Quad-Hover-Direct-v0 \
    --num_envs 1024 \
    --headless \
    agent.save_interval=100
```

### Training Results

| Metric | Value |
|---|---|
| Total steps | 36,864,000 |
| Training time | ~3.5 minutes |
| Steps/second | ~187,000 |
| Final reward | 183.9 |
| Episode length | 599/600 (always timeout) |
| Death rate | 0.000 |

### Evaluation

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Quad-Hover-Direct-v0 \
    --num_envs 16 \
    agent.load_run=<run_folder> \
    agent.load_checkpoint=model_1499.pt
```

---

## Sim-to-Sim Transfer

**File:** `task_b/hover_transfer_node.py`

Transfers the Isaac Lab Crazyflie policy to the x500 in PX4/Gazebo.

### Hybrid Architecture

Direct transfer was unstable due to the Crazyflie (27g) → x500 (2kg) dynamics gap.
A hybrid architecture bridges this gap:

```
RL Policy (Isaac Lab, Crazyflie)
    → 4 motor actions [-1,1]
    → Crazyflie mixer → [Fz, Tx, Ty, Tz]
    → Tx, Ty → desired roll/pitch (±8° max)

Task A Altitude PID (x500-tuned) → thrust
Task A Attitude PD  (x500-tuned) → torques
x500 Mixer → motor commands [0,1]
```

The RL policy provides high-level positional intent (XY attitude setpoints).
Task A's validated controller handles vehicle-specific dynamics (altitude + attitude).

### Frame Corrections (Isaac Lab Z-up → PX4 NED)

```python
vel_body[2]  *= -1.0   # velocity z flip
err_body[2]  *= -1.0   # position error z flip
grav_b = R @ [0, 0, -1]  # matches Isaac Lab upright convention
```

### Mission

```
TAKEOFF  → climb to 2m
GO (A→B) → fly 5m to Point B
HOLD     → hold 3 seconds
RETURN   → fly back to A
LAND     → descend and disarm
```

### Running

```bash
# After PX4 + DDS + params (same as Task A):
conda activate isaaclab
export LD_LIBRARY_PATH=.../nvidia/cusparselt/lib:$LD_LIBRARY_PATH
source /path/to/ros2_ws/install/setup.bash

# Update CHECKPOINT path in hover_transfer_node.py first
python task_b/hover_transfer_node.py
```

---

## Repository Structure

```
rrc-eval/
├── README.md
├── task_a/
│   └── controller.py          # ROS2 actuator-level controller
└── task_b/
    ├── hover_env.py            # Isaac Lab custom hover environment
    ├── __init__.py             # Gym registration
    ├── agents/
    │   ├── __init__.py
    │   └── rsl_rl_ppo_cfg.py  # PPO hyperparameters
    └── hover_transfer_node.py  # Sim-to-sim transfer ROS2 node
```

---

## Notes

- The trained checkpoint (`model_1499.pt`, ~200MB) is not included due to GitHub size limits
- CSV flight logs are generated automatically at runtime by `controller.py`
- Training plots and flight data plots are included in the submitted PDF report
