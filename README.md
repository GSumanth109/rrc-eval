# rrc-eval

My submission for the RRC IIIT Hyderabad research internship evaluation. Covers two tasks — actuator-level quadrotor control in PX4 SITL (mandatory) and a learning-based hover policy with sim-to-sim transfer (optional).

---

## What's in here

```
rrc-eval/
├── task_a/
│   └── controller.py           # ROS2 node for actuator-level x500 control
└── task_b/
    ├── hover_env.py            # Custom Isaac Lab hover environment
    ├── __init__.py             # Task registration
    ├── agents/
    │   ├── __init__.py
    │   └── rsl_rl_ppo_cfg.py  # PPO config
    └── hover_transfer_node.py  # Sim-to-sim transfer node (Isaac Lab → Gazebo)
```

---

## System

| | |
|---|---|
| OS | Ubuntu 22.04 |
| GPU | RTX 4070 Ti Super (16GB) |
| ROS2 | Humble |
| PX4 | v1.17.0-alpha |
| Gazebo | Harmonic |
| Isaac Lab | 0.54.3 |

---

## Task A — Actuator-Level Control

The controller publishes directly to `/fmu/in/actuator_motors`, bypassing all PX4 autopilot internals. Three-layer cascade: altitude PID → XY position PD → attitude PD → x500 mixer.

A few things that weren't obvious going in:
- The gyro topic returns zeros in SITL, so angular rates had to be computed by differentiating Euler angles
- The x500 spawns at 96° yaw, so XY errors need to be rotated into the body frame before computing desired tilt
- The documented hover thrust value didn't work — empirical ramp testing gave 0.73

**To run:**

```bash
# Terminal 1
cd /path/to/PX4-Autopilot && make px4_sitl gz_x500

# Terminal 2
micro-xrce-dds-agent udp4 -p 8888

# Terminal 3 (PX4 shell)
param set COM_ARM_WO_GPS 1
param set NAV_DLL_ACT 0
param set COM_DISARM_PRFLT 0
param set COM_RCL_EXCEPT 4
param set COM_DISARM_LAND -1

# Terminal 4
source /opt/ros/humble/setup.bash
source /path/to/ros2_ws/install/setup.bash
ros2 run px4_controller controller
```

---

## Task B — Hover Policy + Transfer

Trained a PPO hover policy on Isaac Lab using a custom Crazyflie environment (1024 parallel envs, ~37M steps in 3.5 minutes on the 4070 Ti Super). Then tried to run it on the x500 in Gazebo.

**Training:**

```bash
conda activate isaaclab
cd ~/IsaacLab

# Copy env files first
cp task_b/hover_env.py source/isaaclab_tasks/isaaclab_tasks/direct/quad_hover/
cp task_b/__init__.py source/isaaclab_tasks/isaaclab_tasks/direct/quad_hover/
cp task_b/agents/rsl_rl_ppo_cfg.py source/isaaclab_tasks/isaaclab_tasks/direct/quad_hover/agents/

python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Quad-Hover-Direct-v0 \
    --num_envs 1024 --headless \
    agent.save_interval=100
```

Policy converged fully — zero crashes, max episode length, near-deterministic by the end.

**The transfer problem:**

Direct transfer from Crazyflie (27g) to x500 (2kg) didn't work. Collective thrust transfers fine after rescaling the hover bias, but differential thrust (what actually controls attitude) is calibrated to Crazyflie inertia and causes the x500 to diverge immediately.

**The fix — hybrid architecture:**

Rather than retraining, the RL policy is used as a high-level planner. It outputs desired roll/pitch intent, which is then handed off to Task A's altitude PID and attitude PD (already validated on x500) for execution. The x500-specific dynamics are handled entirely by the classical controller.

```
RL policy → desired tilt angles
Task A altitude PID → thrust
Task A attitude PD → torques
x500 mixer → motor commands
```

This got a full mission working: takeoff → fly 5m to Point B → hold → return → land.

**To run transfer:**

```bash
# Update CHECKPOINT path in hover_transfer_node.py to point to your model_1499.pt
conda activate isaaclab
source /path/to/ros2_ws/install/setup.bash
python task_b/hover_transfer_node.py
```

---

## Notes

- `model_1499.pt` is not included (too large for GitHub)
- `controller.py` generates a CSV flight log automatically on each run
- Full plots and writeup are in the submitted PDF report
