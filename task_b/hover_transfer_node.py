#!/usr/bin/env python3
"""
Sim-to-Sim Transfer Node — Full Hybrid Architecture
=====================================================
Control decomposition:
  Z  (altitude) : Task A altitude PID  → thrust
  XY (position) : RL policy roll/pitch intent → desired tilt angles
  Attitude       : Task A attitude PD   → torques
  Yaw            : Task A yaw lock

Mission: Takeoff → A→B (5m East) → Hold 3s → B→A → Land
"""

import math
import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from px4_msgs.msg import (
    VehicleOdometry, VehicleAttitude, VehicleAngularVelocity,
    ActuatorMotors, OffboardControlMode, VehicleCommand,
)


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

class MLP(torch.nn.Module):
    def __init__(self, input_dim=13, hidden=(256, 128, 64), output_dim=4):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden:
            layers += [torch.nn.Linear(prev, h), torch.nn.ELU()]
            prev = h
        layers.append(torch.nn.Linear(prev, output_dim))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def load_policy(checkpoint_path: str, device: str = "cpu") -> MLP:
    ckpt  = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("actor_state_dict", ckpt)
    actor = MLP(input_dim=13, hidden=(256, 128, 64), output_dim=4)
    actor_state = {}
    for k, v in state.items():
        if k.startswith("mlp."):
            actor_state[k.replace("mlp.", "net.", 1)] = v
    print(f"Matched {len(actor_state)} weight tensors")
    actor.load_state_dict(actor_state, strict=True)
    actor.eval()
    return actor


# ---------------------------------------------------------------------------
# Mixers
# ---------------------------------------------------------------------------

ARM_CF = 0.0397
KD_CF  = 0.005
L_CF   = ARM_CF / math.sqrt(2)

MIXER_CF = np.array([
    [ 1.0,    1.0,    1.0,    1.0   ],
    [ L_CF,  -L_CF,  -L_CF,   L_CF  ],
    [ L_CF,   L_CF,  -L_CF,  -L_CF  ],
    [ KD_CF, -KD_CF,  KD_CF, -KD_CF ],
], dtype=np.float64)

# x500 mixer — Task A controller.py
MIXER_X500 = np.array([
    [1.0, -1.0,  1.0,  1.0],
    [1.0,  1.0, -1.0,  1.0],
    [1.0,  1.0,  1.0, -1.0],
    [1.0, -1.0, -1.0, -1.0],
], dtype=np.float64)


# ---------------------------------------------------------------------------
# Frame utilities
# ---------------------------------------------------------------------------

def quat_to_rot_ned_to_body(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-w*z),   2*(x*z+w*y)],
        [  2*(x*y+w*z), 1-2*(x*x+z*z),   2*(y*z-w*x)],
        [  2*(x*z-w*y),   2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])

def project_gravity_body(R):
    return R @ np.array([0.0, 0.0, -1.0])

def quat_to_euler(q):
    w, x, y, z = q
    roll  = math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = math.asin(float(np.clip(2*(w*y - z*x), -1, 1)))
    yaw   = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.array([roll, pitch, yaw])

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------------------
# Mission phases
# ---------------------------------------------------------------------------
TAKEOFF, GO, HOLD, RETURN, LAND, DONE = 0, 1, 2, 3, 4, 5
PHASE_NAMES = {
    TAKEOFF: "TAKEOFF",
    GO:      "GO (A→B)",
    HOLD:    "HOLD at B",
    RETURN:  "RETURN (B→A)",
    LAND:    "LAND",
    DONE:    "DONE",
}


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class HoverTransferNode(Node):

    CHECKPOINT   = "/home/sumanth/IsaacLab/logs/rsl_rl/quad_hover/2026-05-05_15-52-07/model_1499.pt"
    CONTROL_HZ   = 100.0

    # ── Task A altitude PID ──────────────────────────────────────────
    HOVER_THRUST = 0.73
    Kp_z         = 0.25
    Kd_z         = 0.5
    Ki_z         = 0.015
    INT_Z_MAX    = 0.2

    # ── Task A attitude PD ───────────────────────────────────────────
    K_ATT_RP     = 0.15
    K_ATT_Y      = 0.02
    K_GYRO       = 0.05
    MAX_TILT     = math.radians(8.0)

    # ── RL → tilt angle scale ────────────────────────────────────────
    WRENCH_TO_ANGLE = 0.8

    # ── Mission ──────────────────────────────────────────────────────
    CRUISE_ALT_NED  = -2.0
    WAYPOINT_DIST   = 5.0     # metres East (NED Y+)
    REACH_XY_THR    = 0.4
    ALT_STABLE_THR  = 0.2
    HOLD_TICKS      = 300     # 3 seconds
    LAND_RATE       = 0.008
    LAND_Z_STOP     = -0.15

    def __init__(self):
        super().__init__("hover_transfer_node")

        self.get_logger().info(f"Loading policy: {self.CHECKPOINT}")
        self.policy = load_policy(self.CHECKPOINT)
        self.get_logger().info("Policy loaded OK")

        self.pos_ned         = np.zeros(3)
        self.vel_ned         = np.zeros(3)
        self.quat            = np.array([1.0, 0.0, 0.0, 0.0])
        self.ang_vel_body    = np.zeros(3)
        self.euler           = np.zeros(3)
        self.euler_prev      = np.zeros(3)
        self.t_prev          = None
        self.dt              = 0.01
        self.prev_action     = np.zeros(4)
        self.origin_ned      = None
        self.desired_pos_ned = None
        self.yaw_lock        = None
        self.armed           = False
        self.tick            = 0
        self.arming_tick     = None
        self.int_z           = 0.0
        self.phase           = TAKEOFF
        self.hold_count      = 0

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(VehicleOdometry,        "/fmu/out/vehicle_odometry",         self._odom_cb,   qos)
        self.create_subscription(VehicleAttitude,        "/fmu/out/vehicle_attitude",          self._att_cb,    qos)
        self.create_subscription(VehicleAngularVelocity, "/fmu/out/vehicle_angular_velocity",  self._angvel_cb, qos)

        self.pub_motors   = self.create_publisher(ActuatorMotors,      "/fmu/in/actuator_motors",       qos)
        self.pub_offboard = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
        self.pub_cmd      = self.create_publisher(VehicleCommand,       "/fmu/in/vehicle_command",       qos)

        self.create_timer(1.0 / self.CONTROL_HZ, self._control_loop)
        self.get_logger().info("HoverTransferNode ready — waiting for DDS/odometry...")

    # ------------------------------------------------------------------
    def _odom_cb(self, msg):
        self.pos_ned = np.array(msg.position)
        self.vel_ned = np.array(msg.velocity)
        if self.origin_ned is None:
            self.origin_ned = self.pos_ned.copy()
            self.desired_pos_ned = np.array([
                self.origin_ned[0],
                self.origin_ned[1],
                self.CRUISE_ALT_NED,
            ])
            self.get_logger().info(f"Origin: {self.origin_ned}  Target: {self.desired_pos_ned}")

    def _att_cb(self, msg):
        if hasattr(self, '_last_att_ts'):
            self.dt = max((msg.timestamp - self._last_att_ts) / 1e6, 0.001)
        self._last_att_ts = msg.timestamp
        self.quat  = np.array([msg.q[0], msg.q[1], msg.q[2], msg.q[3]])
        self.euler = quat_to_euler(self.quat)

    def _angvel_cb(self, msg):
        rates = np.array([msg.xyz[0], msg.xyz[1], msg.xyz[2]])
        if np.linalg.norm(rates) > 1e-6:
            self.ang_vel_body = rates.copy()

    def _us(self):
        return self.get_clock().now().nanoseconds // 1000

    def _send_cmd(self, cmd, p1=0.0, p2=0.0):
        m = VehicleCommand()
        m.command = cmd; m.param1 = p1; m.param2 = p2
        m.target_system = 1; m.target_component = 1
        m.source_system = 1; m.source_component = 1
        m.from_external = True; m.timestamp = self._us()
        self.pub_cmd.publish(m)

    def _send_motors(self, motors: np.ndarray):
        msg = ActuatorMotors()
        msg.timestamp = self._us()
        msg.timestamp_sample = msg.timestamp
        cmds = [float("nan")] * 12
        for i in range(4):
            cmds[i] = float(np.clip(motors[i], 0.0, 1.0))
        msg.control = cmds
        self.pub_motors.publish(msg)

    def _get_euler_rates(self, now: float) -> np.ndarray:
        if self.t_prev is None:
            self.euler_prev = self.euler.copy()
            return np.zeros(3)
        dt = now - self.t_prev
        if dt < 1e-6:
            return np.zeros(3)
        d = np.array([wrap(self.euler[i] - self.euler_prev[i]) for i in range(3)])
        self.euler_prev = self.euler.copy()
        return d / dt

    # ------------------------------------------------------------------
    def _update_mission(self):
        if self.phase == DONE:
            return

        pos     = self.pos_ned
        orig    = self.origin_ned
        alt_err = abs(pos[2] - self.CRUISE_ALT_NED)
        xy_err  = np.linalg.norm(pos[:2] - self.desired_pos_ned[:2])

        if self.phase == TAKEOFF:
            if alt_err < self.ALT_STABLE_THR:
                self.phase = GO
                self.desired_pos_ned = np.array([
                    orig[0],
                    orig[1] + self.WAYPOINT_DIST,
                    self.CRUISE_ALT_NED,
                ])
                self.get_logger().info(f"TAKEOFF done → GO to B: {self.desired_pos_ned}")

        elif self.phase == GO:
            if xy_err < self.REACH_XY_THR and alt_err < self.ALT_STABLE_THR:
                self.phase = HOLD
                self.hold_count = 0
                self.get_logger().info("Reached B — HOLD 3s")

        elif self.phase == HOLD:
            self.hold_count += 1
            if self.hold_count >= self.HOLD_TICKS:
                self.phase = RETURN
                self.desired_pos_ned = np.array([
                    orig[0],
                    orig[1],
                    self.CRUISE_ALT_NED,
                ])
                self.get_logger().info(f"HOLD done → RETURN to A: {self.desired_pos_ned}")

        elif self.phase == RETURN:
            if xy_err < self.REACH_XY_THR and alt_err < self.ALT_STABLE_THR:
                self.phase = LAND
                self.int_z = 0.0
                self.get_logger().info("Reached A — LAND")

        elif self.phase == LAND:
            self.desired_pos_ned[2] = min(
                self.desired_pos_ned[2] + self.LAND_RATE, 0.0
            )
            if pos[2] > self.LAND_Z_STOP:
                self.phase = DONE
                self.get_logger().info("Landed — disarming")
                self._send_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0)

    # ------------------------------------------------------------------
    def _control_loop(self):
        self.tick += 1
        now = self.get_clock().now().nanoseconds * 1e-9

        # Heartbeat
        ocm = OffboardControlMode()
        ocm.timestamp = self._us()
        ocm.direct_actuator = True
        self.pub_offboard.publish(ocm)

        # Arming
        if self.origin_ned is not None:
            if self.arming_tick is None:
                self.arming_tick = self.tick
                self.get_logger().info("Odometry received — starting arming sequence")
            t = self.tick - self.arming_tick
            if t == 200:
                self._send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                self.get_logger().info("Offboard mode requested")
            if t == 300:
                self._send_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
                self.armed = True
                self.get_logger().info("Arm command sent")
            if t == 400:
                self._send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

        if not self.armed or self.origin_ned is None:
            self._send_motors(np.zeros(4))
            return

        if self.yaw_lock is None:
            self.yaw_lock = self.euler[2]
            self.get_logger().info(f"Yaw locked: {math.degrees(self.yaw_lock):.1f} deg")

        if self.phase == DONE:
            self._send_motors(np.zeros(4))
            return

        self._update_mission()

        # ==============================================================
        # STEP 1: Task A altitude PID → thrust
        # NED convention: z negative = up
        # err_z positive  → below target → increase thrust
        # err_z negative  → above target → decrease thrust
        # vel_ned[2] positive → descending → increase thrust to stop
        # vel_ned[2] negative → ascending  → decrease thrust to stop
        # ==============================================================
        err_z = self.desired_pos_ned[2] - self.pos_ned[2]

        if self.pos_ned[2] < -0.1:
            self.int_z = float(np.clip(
                self.int_z + err_z * self.dt,
                -self.INT_Z_MAX, self.INT_Z_MAX
            ))

        # Signs verified against Task A controller.py:
        # - Kp_z * err_z: if below target (err_z<0 in NED), subtract negative = add thrust ✓
        # - Kd_z * vel_ned[2]: if descending (vel>0), add positive = add thrust ✓
        thrust = float(np.clip(
            self.HOVER_THRUST
            - self.Kp_z * err_z
            - self.Ki_z * self.int_z
            + self.Kd_z * self.vel_ned[2],
            0.3, 0.95
        ))

        if self.phase == LAND:
            thrust = min(thrust, 0.78)

        # ==============================================================
        # STEP 2: RL policy → XY attitude intent only
        # ==============================================================
        R = quat_to_rot_ned_to_body(self.quat)

        vel_body    = R @ self.vel_ned
        vel_body[2] *= -1.0

        ang_vel = np.array(self.ang_vel_body, dtype=np.float64).flatten()
        if ang_vel.shape[0] != 3:
            ang_vel = np.zeros(3)

        grav_b = project_gravity_body(R)

        err_ned     = self.desired_pos_ned - self.pos_ned
        err_body    = R @ err_ned
        err_body[2] *= -1.0

        act_rate = float(np.mean(np.abs(self.prev_action)))

        obs = np.zeros(13, dtype=np.float32)
        obs[0:3]  = vel_body
        obs[3:6]  = ang_vel
        obs[6:9]  = grav_b
        obs[9:12] = err_body
        obs[12]   = act_rate

        with torch.no_grad():
            action = self.policy(
                torch.tensor(obs).unsqueeze(0)
            ).squeeze(0).numpy()
        action = np.clip(action, -1.0, 1.0)
        self.prev_action = action.copy()

        # Decode XY intent only (ignore Fz from RL — altitude handled by PID)
        motor_f_cf = (action + 1.0) * 0.5
        wrench     = MIXER_CF @ motor_f_cf

        des_roll  = float(np.clip(
            wrench[1] * self.WRENCH_TO_ANGLE, -self.MAX_TILT, self.MAX_TILT))
        des_pitch = float(np.clip(
            wrench[2] * self.WRENCH_TO_ANGLE, -self.MAX_TILT, self.MAX_TILT))

        if self.pos_ned[2] > -0.5:
            des_roll  = 0.0
            des_pitch = 0.0

        # ==============================================================
        # STEP 3: Task A attitude PD → torques
        # ==============================================================
        if np.linalg.norm(self.ang_vel_body) > 1e-6:
            roll_rate  = float(self.ang_vel_body[0])
            pitch_rate = float(self.ang_vel_body[1])
            yaw_rate   = float(self.ang_vel_body[2])
        else:
            rates      = self._get_euler_rates(now)
            roll_rate  = float(rates[0])
            pitch_rate = float(rates[1])
            yaw_rate   = float(rates[2])

        t_roll  = self.K_ATT_RP * wrap(des_roll  - self.euler[0]) - self.K_GYRO * roll_rate
        t_pitch = self.K_ATT_RP * wrap(des_pitch - self.euler[1]) - self.K_GYRO * pitch_rate
        t_yaw   = self.K_ATT_Y  * wrap(self.yaw_lock - self.euler[2]) - self.K_GYRO * yaw_rate

        # ==============================================================
        # STEP 4: x500 mixer
        # ==============================================================
        motors = MIXER_X500 @ np.array([thrust, t_roll, t_pitch, t_yaw])
        motors = np.clip(motors, 0.0, 1.0)

        self._send_motors(motors)
        self.t_prev = now

        if self.tick % 100 == 0:
            self.get_logger().info(
                f"[{PHASE_NAMES[self.phase]:12s}]  "
                f"pos=[{self.pos_ned[0]:+.2f} {self.pos_ned[1]:+.2f} {self.pos_ned[2]:+.2f}]  "
                f"sp=[{self.desired_pos_ned[0]:+.1f} {self.desired_pos_ned[1]:+.1f} {self.desired_pos_ned[2]:+.1f}]  "
                f"thr={thrust:.3f}  err_z={err_z:+.2f}  "
                f"rp=[{math.degrees(self.euler[0]):+.1f} {math.degrees(self.euler[1]):+.1f}]deg"
            )


# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = HoverTransferNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
