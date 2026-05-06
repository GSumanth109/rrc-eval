#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import numpy as np
import csv
import time
from px4_msgs.msg import (
    VehicleOdometry, VehicleAttitude, VehicleAngularVelocity,
    OffboardControlMode, ActuatorMotors, VehicleCommand,
)

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def quat_to_euler(q):
    w, x, y, z = q
    roll  = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
    yaw   = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.array([roll, pitch, yaw])

class QuadrotorController(Node):
    def __init__(self):
        super().__init__("quadrotor_controller")
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(VehicleOdometry,        "/fmu/out/vehicle_odometry",        self._odom_cb, qos)
        self.create_subscription(VehicleAttitude,        "/fmu/out/vehicle_attitude",         self._att_cb,  qos)
        self.create_subscription(VehicleAngularVelocity, "/fmu/out/vehicle_angular_velocity", self._gyro_cb, qos)

        self.pub_offboard = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
        self.pub_motors   = self.create_publisher(ActuatorMotors,       "/fmu/in/actuator_motors",       qos)
        self.pub_cmd      = self.create_publisher(VehicleCommand,        "/fmu/in/vehicle_command",       qos)

        # CSV logging
        filename = f'flight_log_{int(time.time())}.csv'
        self.log_file   = open(filename, 'w', newline='')
        self.csv_writer = csv.writer(self.log_file)
        self.csv_writer.writerow([
            'tick', 'dt',
            'pos_x', 'pos_y', 'pos_z',
            'roll', 'pitch', 'yaw',
            'des_roll', 'des_pitch',
            't_roll', 't_pitch', 't_yaw',
            'thrust', 'm0', 'm1', 'm2', 'm3'
        ])
        self.get_logger().info(f"Logging to {filename}")

        # State
        self.pos       = np.zeros(3)
        self.world_vel = np.zeros(3)
        self.euler     = np.zeros(3)
        self.gyro      = np.zeros(3)
        self.odom_ok   = False
        self.att_ok    = False

        # Waypoints — NED offsets from spawn position (set at arming)
        # NED: x=North, y=East, z=Down (negative = up)
        # WP0: hover at 2m above spawn
        # WP1: 5m North — matches green(A)/red(B) markers in Gazebo (Gazebo Y = NED X)
        self.waypoint_offsets = [
            np.array([0.0, 0.0, -2.0]),
            np.array([5.0, 0.0, -2.0]),
        ]
        self.waypoints = [np.zeros(3) for _ in self.waypoint_offsets]
        self.wp_index  = 0
        self.pos_sp    = np.zeros(3)
        self.yaw_sp    = None

        # Physical
        self.g            = 9.81
        self.hover_thrust = 0.73
        self.max_tilt     = np.radians(8.0)

        # Z: altitude PID
        self.Kp_z      = 0.25
        self.Kd_z      = 0.5
        self.Ki_z      = 0.015
        self.int_z     = 0.0
        self.int_z_max = 0.2

        # XY: position PD → body-frame tilt angles
        # World-frame error rotated to body frame using current yaw
        # This ensures pitch/roll commands align with drone axes at any heading
        self.Kp_xy = 0.08
        self.Kd_xy = 0.15

        # Attitude PD
        self.K_att_rp = 0.15
        self.K_att_y  = 0.02
        self.K_gyro   = 0.05

        self.tick  = 0
        self.armed = False
        self.dt    = 0.01

    # ── Callbacks ──────────────────────────────────────────────────────────────

    def _odom_cb(self, msg):
        current_pos  = np.array(msg.position)
        current_time = msg.timestamp

        if not hasattr(self, 'last_odom_time'):
            self.last_odom_time = current_time
            self.pos = current_pos
            return
        dt_odom = (current_time - self.last_odom_time) / 1e6
        if dt_odom > 0.001:
            raw_vel        = (current_pos - self.pos) / dt_odom
            self.world_vel = 0.4 * raw_vel + 0.6 * self.world_vel

        self.pos            = current_pos
        self.last_odom_time = current_time
        self.odom_ok        = True

    def _att_cb(self, msg):
        self.euler  = quat_to_euler(msg.q)
        self.att_ok = True

        if not hasattr(self, 'last_att_time'):
            self.last_att_time = msg.timestamp
            return
        self.dt = (msg.timestamp - self.last_att_time) / 1e6
        self.last_att_time = msg.timestamp

        if self.dt <= 0.0001:
            return

        self._loop()

    def _gyro_cb(self, msg):
        self.gyro = np.array(msg.xyz)

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _us(self):
        return self.get_clock().now().nanoseconds // 1000

    def _send_cmd(self, cmd, p1=0., p2=0.):
        m = VehicleCommand()
        m.command = cmd; m.param1 = p1; m.param2 = p2
        m.target_system = 1; m.target_component = 1
        m.source_system = 1; m.source_component = 1
        m.from_external = True; m.timestamp = self._us()
        self.pub_cmd.publish(m)

    def _send_motors(self, motors):
        msg = ActuatorMotors()
        msg.timestamp = self._us()
        for i in range(4):
            msg.control[i] = float(np.clip(motors[i], 0.0, 1.0))
        for i in range(4, 12):
            msg.control[i] = float('nan')
        self.pub_motors.publish(msg)

    # ── Main control loop ──────────────────────────────────────────────────────

    def _loop(self):
        self.tick += 1

        # Heartbeat
        hb = OffboardControlMode()
        hb.direct_actuator = True
        hb.timestamp = self._us()
        self.pub_offboard.publish(hb)

        if not self.armed:
            self._send_motors([0.0, 0.0, 0.0, 0.0])

        # Arming sequence
        if self.tick == 200:
            self._send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1., 6.)
        if self.tick == 300:
            self._send_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.)
            self.armed = True
            self.get_logger().info("Arm command sent")
        if self.tick == 400:
            self._send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1., 6.)

        if not self.armed or not self.odom_ok or not self.att_ok:
            return

        # On first arm: lock yaw, build absolute waypoints from spawn
        if self.yaw_sp is None:
            self.yaw_sp = self.euler[2]  # keep current yaw (96°)
# Recompute WP1 in drone's actual forward direction
            fwd_dist = 5.0
            self.waypoints[1] = np.array([
                self.pos[0] + fwd_dist * np.cos(self.euler[2]),
                self.pos[1] + fwd_dist * np.sin(self.euler[2]),
               -2.0
            ])
            self.pos_sp = self.waypoints[0].copy()
# Point yaw toward WP1 so drone flies straight to marker
            wp1_err_x = self.waypoints[1][0] - self.pos[0]
            wp1_err_y = self.waypoints[1][1] - self.pos[1]
            self.yaw_sp = np.arctan2(wp1_err_y, wp1_err_x)
            self.get_logger().info(
                f"Locked yaw={np.degrees(self.yaw_sp):.1f}° toward WP1  "
                f"WP0={self.waypoints[0]}  WP1={self.waypoints[1]}")

        # Waypoint switch
        dist = np.linalg.norm(self.pos_sp - self.pos)
        if dist < 0.3 and self.wp_index < len(self.waypoints) - 1:
            self.wp_index += 1
            self.pos_sp = self.waypoints[self.wp_index].copy()
            self.int_z  = 0.0
            self.get_logger().info(f"WP {self.wp_index}: {self.pos_sp}")

        # ── Z altitude PID ─────────────────────────────────────────────────────
        err_z = self.pos_sp[2] - self.pos[2]
        if self.pos[2] < -0.05:
            self.int_z = float(np.clip(
                self.int_z + err_z * self.dt, -self.int_z_max, self.int_z_max))
        thrust_n = float(np.clip(
            self.hover_thrust
            - self.Kp_z * err_z
            - self.Ki_z * self.int_z
            + self.Kd_z * self.world_vel[2],
            0.0, 0.90))

        # ── XY position PD → body-frame tilt angles ───────────────────────────
        # World-frame error rotated to body frame using current yaw.
        # Critical for correct flight at any spawn heading:
        # ex_b = North component in body frame
        # ey_b = East component in body frame
        err_x = self.pos_sp[0] - self.pos[0]
        err_y = self.pos_sp[1] - self.pos[1]
        yaw   = self.euler[2]

        ex_b =  err_x * np.cos(yaw) + err_y * np.sin(yaw)
        ey_b = -err_x * np.sin(yaw) + err_y * np.cos(yaw)
        vx_b =  self.world_vel[0] * np.cos(yaw) + self.world_vel[1] * np.sin(yaw)
        vy_b = -self.world_vel[0] * np.sin(yaw) + self.world_vel[1] * np.cos(yaw)

        des_pitch = float(np.clip(-self.Kp_xy * ex_b + self.Kd_xy * vx_b,
                                  -self.max_tilt, self.max_tilt))
        des_roll  = float(np.clip( self.Kp_xy * ey_b - self.Kd_xy * vy_b,
                                  -self.max_tilt, self.max_tilt))

        # Disable horizontal correction until airborne
        # Disable XY until airborne AND yaw aligned to within 20°
        yaw_err = abs(wrap(self.euler[2] - self.yaw_sp))
        if self.pos[2] > -0.5 or yaw_err > np.radians(20):
            des_pitch = 0.0
            des_roll  = 0.0
        # ── Attitude PD ────────────────────────────────────────────────────────
        if not hasattr(self, 'prev_euler'):
            self.prev_euler = self.euler.copy()
        roll_rate  = wrap(self.euler[0] - self.prev_euler[0]) / self.dt
        pitch_rate = wrap(self.euler[1] - self.prev_euler[1]) / self.dt
        yaw_rate   = wrap(self.euler[2] - self.prev_euler[2]) / self.dt
        self.prev_euler = self.euler.copy()

        t_roll  = self.K_att_rp * wrap(des_roll  - self.euler[0]) - self.K_gyro * roll_rate
        t_pitch = self.K_att_rp * wrap(des_pitch - self.euler[1]) - self.K_gyro * pitch_rate
        t_yaw   = self.K_att_y  * wrap(self.yaw_sp - self.euler[2]) - self.K_gyro * yaw_rate

        # ── x500 Mixer ─────────────────────────────────────────────────────────
        r, p, y = t_roll, t_pitch, t_yaw
        motors = np.array([
            thrust_n - r + p + y,   # M0 front-right CCW
            thrust_n + r - p + y,   # M1 rear-left   CCW
            thrust_n + r + p - y,   # M2 front-left  CW
            thrust_n - r - p - y,   # M3 rear-right  CW
        ])
        motors = np.clip(motors, 0.0, 1.0)
        self._send_motors(motors)

        # CSV log
        self.csv_writer.writerow([
            self.tick, self.dt,
            self.pos[0], self.pos[1], self.pos[2],
            np.degrees(self.euler[0]), np.degrees(self.euler[1]), np.degrees(self.euler[2]),
            np.degrees(des_roll), np.degrees(des_pitch),
            t_roll, t_pitch, t_yaw,
            thrust_n, motors[0], motors[1], motors[2], motors[3]
        ])

        if self.tick % 200 == 0:
            self.get_logger().info(
                f"wp={self.wp_index}  "
                f"pos=[{self.pos[0]:+.2f} {self.pos[1]:+.2f} {self.pos[2]:+.2f}]  "
                f"sp=[{self.pos_sp[0]:+.1f} {self.pos_sp[1]:+.1f} {self.pos_sp[2]:+.1f}]  "
                f"thr={thrust_n:.3f}  "
                f"rpy=[{np.degrees(self.euler[0]):+.1f} "
                f"{np.degrees(self.euler[1]):+.1f} "
                f"{np.degrees(self.euler[2]):+.1f}]  "
                f"m=[{motors[0]:.2f} {motors[1]:.2f} {motors[2]:.2f} {motors[3]:.2f}]"
            )

    def destroy_node(self):
        self.log_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = QuadrotorController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
