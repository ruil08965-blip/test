#!/usr/bin/env python3
"""High-FPS Pure Auto-Aim Gazebo Bridge for RMUL 2026 (Zero Nav / Zero SetEntityState Overhead).

Features:
1. Broadcasts `odom -> base_link` and `odom -> aim_odom -> aim_link -> sim_camera_optical_frame`
   directly from 200Hz Gazebo ground-truth odometry + /joint_states (no self-subscribed tf_listener!).
2. World-frame gyro-stabilized 2-DOF gimbal + 100Hz gimbal-frame zero-inertia chassis kinematics
   (with follow-gimbal `H` toggle, small-gyro `T` spin-phase lead compensation, and dynamic `1/2/3/0` presets).
3. Realistic 17mm ballistic projectile simulation matching `armor_solver` ResistanceCompensator
   (v0 = 21.0 m/s, g = 9.8 m/s^2, drag r = 0.092) on the open 4-wall arena (middle platforms removed):
   - Streams 3D ballistic trajectories + GREEN hit markers + RED miss markers over loopback UDP
     to Gazebo's GUI-only `libsim_ballistics_visual.so` (0% gzserver cost, 0% camera occlusion!),
   - Projects exact 2D ballistic trajectories (yellow in flight, green on hit, red on miss) and
     target-attached GREEN hit bullseyes / RED miss marks onto `/sim/status` at 30Hz for `view_image.py --sim-hud`.
4. Drives enemy 4-armor spinner (`target_spinner`) and reciprocating mover (`target_mover`).
"""

import json
import math
import os
import socket
import struct
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import TransformStamped, Twist, Vector3
from nav_msgs.msg import Odometry
from rm_interfaces.msg import GimbalCmd
from roborts_msgs.msg import Rpy
from sensor_msgs.msg import CameraInfo, JointState
from std_msgs.msg import Float64MultiArray, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


def wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def quat_to_rot9(qx: float, qy: float, qz: float, qw: float):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
        2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
        2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy),
    )


def rot9_mul_zy(R, yaw: float, pitch: float):
    """Compute R @ rot_z(yaw) @ rot_y(pitch) as a flat 9-tuple (fast scalar math)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # A = rot_z(yaw) @ rot_y(pitch)
    a00, a01, a02 = cy * cp, -sy, cy * sp
    a10, a11, a12 = sy * cp, cy, sy * sp
    a20, a21, a22 = -sp, 0.0, cp
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = R
    return (
        r00 * a00 + r01 * a10 + r02 * a20,
        r00 * a01 + r01 * a11 + r02 * a21,
        r00 * a02 + r01 * a12 + r02 * a22,
        r10 * a00 + r11 * a10 + r12 * a20,
        r10 * a01 + r11 * a11 + r12 * a21,
        r10 * a02 + r11 * a12 + r12 * a22,
        r20 * a00 + r21 * a10 + r22 * a20,
        r20 * a01 + r21 * a11 + r22 * a21,
        r20 * a02 + r21 * a12 + r22 * a22,
    )


def rot9_to_quat(R):
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = R
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r21 - r12) / s
        y = (r02 - r20) / s
        z = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        w = (r21 - r12) / s
        x = 0.25 * s
        y = (r01 + r10) / s
        z = (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        w = (r02 - r20) / s
        x = (r01 + r10) / s
        y = 0.25 * s
        z = (r12 + r21) / s
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        w = (r10 - r01) / s
        x = (r02 + r20) / s
        y = (r12 + r21) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w)
    return (x / n, y / n, z / n, w / n)


def rot9_vec(R, vx: float, vy: float, vz: float):
    return (
        R[0] * vx + R[1] * vy + R[2] * vz,
        R[3] * vx + R[4] * vy + R[5] * vz,
        R[6] * vx + R[7] * vy + R[8] * vz,
    )


def rot9_T_vec(R, vx: float, vy: float, vz: float):
    return (
        R[0] * vx + R[3] * vy + R[6] * vz,
        R[1] * vx + R[4] * vy + R[7] * vz,
        R[2] * vx + R[5] * vy + R[8] * vz,
    )


class SimBullet:
    """Single ballistic 17mm projectile matching ResistanceCompensator physics."""

    __slots__ = ("active", "p0", "dir_xy", "vh0", "vz0", "age", "pos", "trail", "last_sample_s")

    def __init__(self):
        self.active = False
        self.p0 = (0.0, 0.0, -5.0)
        self.dir_xy = (1.0, 0.0)
        self.vh0 = 21.0
        self.vz0 = 0.0
        self.age = 0.0
        self.pos = (0.0, 0.0, -5.0)
        self.trail = []
        self.last_sample_s = 0.0


class SimArenaController(Node):
    BULLET_POOL_SIZE = 12
    BULLET_SPEED = 21.0       # m/s (matches armor_solver_params.yaml)
    BULLET_GRAVITY = 9.8      # m/s^2
    BULLET_RESISTANCE = 0.092 # 1/m (matches ResistanceCompensator)
    FIRE_INTERVAL_NS = 100_000_000  # 10 Hz burst rate
    MAX_IMPACT_RECORDS = 3          # Keep only latest 3 impact dots (clean, uncluttered)
    IMPACT_TTL_NS = 1_000_000_000   # 1.0 s impact dot persistence
    TRAIL_TTL_NS = 350_000_000      # 0.35 s completed trajectory persistence
    UDP_MAGIC = 0x53425631    # "SBV1"
    MAX_UDP_SEGS_PER_COLOR = 480

    def __init__(self):
        super().__init__("sim_arena_controller")

        # Parameters
        self.aim_z_in_base = float(self.declare_parameter("aim_z_in_base", 0.2856).value)
        self.cam_x = float(self.declare_parameter("cam_x", 0.195).value)
        self.cam_y = float(self.declare_parameter("cam_y", 0.0).value)
        self.cam_z = float(self.declare_parameter("cam_z", 0.0407).value)
        self.servo_tau_s = float(self.declare_parameter("servo_tau_s", 0.025).value)
        self.max_yaw_rate_rad = math.radians(float(self.declare_parameter("max_yaw_rate_deg_s", 540.0).value))
        self.max_pitch_rate_rad = math.radians(float(self.declare_parameter("max_pitch_rate_deg_s", 300.0).value))
        self.min_pitch_joint = float(self.declare_parameter("min_pitch_joint_rad", -0.80).value)
        self.max_pitch_joint = float(self.declare_parameter("max_pitch_joint_rad", 0.24).value)
        self.cmd_timeout_s = float(self.declare_parameter("cmd_timeout_s", 0.20).value)
        self.auto_aim_enabled = bool(self.declare_parameter("auto_aim_enabled", True).value)
        self.auto_fire_enabled = bool(self.declare_parameter("auto_fire_enabled", True).value)
        self.scan_when_idle = bool(self.declare_parameter("scan_when_idle", False).value)
        self.scan_yaw_rate = float(self.declare_parameter("scan_yaw_rate_rad_s", 0.7).value)
        self.spinner_wz = float(self.declare_parameter("spinner_wz", 3.0).value)
        self.mover_vy = float(self.declare_parameter("mover_vy", 0.9).value)
        self.mover_x = float(self.declare_parameter("mover_x", 3.15).value)
        self.mover_y_min = float(self.declare_parameter("mover_y_min", -3.05).value)
        self.mover_y_max = float(self.declare_parameter("mover_y_max", -1.15).value)
        self.armor_half_width = float(self.declare_parameter("armor_half_width", 0.0675).value)
        self.armor_half_height = float(self.declare_parameter("armor_half_height", 0.0750).value)
        self.bullet_resistance = float(self.declare_parameter("bullet_resistance", 0.030).value)

        # Robot & gimbal state (world-frame gyro-stabilized gimbal command)
        self.joint_yaw = 0.0
        self.joint_pitch = 0.0
        self.world_cmd_yaw = 0.0
        self.world_cmd_pitch = 0.0
        self.cmd_yaw_j = 0.0
        self.cmd_pitch_j = 0.0

        # Gimbal-relative chassis control & follow-gimbal / small-gyro state
        self.follow_gimbal = bool(self.declare_parameter("follow_gimbal", True).value)
        self.spin_enabled = False
        self.spin_wz = float(self.declare_parameter("spin_wz", 3.5).value)
        self.op_v_fwd = 0.0
        self.op_v_left = 0.0
        self.op_wz = 0.0
        self.op_cmd_mono = 0.0

        self.gt_pos = (1.5, 0.0, 0.077)
        self.gt_vel = (0.0, 0.0, 0.0)
        self.gt_rot = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        self.gt_quat = (0.0, 0.0, 0.0, 1.0)
        self.have_gt = False
        self._last_tf_stamp_ns = -1
        self._last_joint_tf_ns = -1

        self.last_cmd = None
        self.last_cmd_mono = 0.0
        self.last_step_time_ns = 0
        self.last_target_step_ns = 0
        self.last_vis_pub_ns = 0
        self.fire_active = False

        # Manual override from cockpit
        self.manual_until_ns = 0
        self.manual_preset_key = None
        self.manual_yaw_rate = 0.0
        self.manual_pitch_rate = 0.0
        self.manual_abs_yaw = None
        self.manual_abs_pitch = None
        self.manual_fire_until_ns = 0

        # Bullet pool & hit/miss statistics
        self.bullets = [SimBullet() for _ in range(self.BULLET_POOL_SIZE)]
        self.next_bullet_slot = 0
        self.last_shot_time_ns = 0
        self.shots_fired = 0
        self.armor_hits = 0
        self.shots_missed = 0
        self.hits_by_target = {"static_3": 0, "spinner_7": 0, "mover_1": 0}
        self.last_hit_label = "-"
        self.last_hit_offset = ""
        self.last_miss_label = ""
        self.hit_flash_target = None
        self.hit_flash_until_ns = 0

        # Persistent impact & trajectory records
        # Each record: {pos, target, local_xy, local_norm_xy, z, hit, kind, dy_cm, dz_cm,
        #               trail, trail_expire_ns, expire_ns}
        self.impact_records = []
        self.cam_fx = 1136.4
        self.cam_fy = 1136.4
        self.cam_cx = 320.0
        self.cam_cy = 240.0
        self.cam_w = 640.0
        self.cam_h = 480.0

        # Live enemy target poses + velocities (world frame) for exact hit detection
        self.static_pos = (3.50, 0.00)
        self.spinner_pos = (3.15, 1.85)
        self.spinner_vel = (0.0, 0.0)
        self.spinner_yaw = 0.0
        self.spinner_wz_live = 0.0
        self.spinner_odom_ns = 0
        self.mover_pos = (self.mover_x, -2.05)
        self.mover_vel = (0.0, 0.0)
        self.mover_yaw = 0.0
        self.mover_wz_live = 0.0
        self.mover_odom_ns = 0
        self.mover_dir = 1.0
        self.have_mover_odom = False

        # Loopback UDP socket to Gazebo's GUI-only libsim_ballistics_visual.so (zero gzserver overhead!)
        self.udp_port = int(os.environ.get("SIM_BALLISTICS_UDP_PORT", "17492"))
        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_sock.setblocking(False)
        self.udp_addr = ("127.0.0.1", self.udp_port)

        # TF broadcasters ONLY (no self-subscribed tf_listener!)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)
        self._publish_static_tfs()

        # Subscriptions (depth=1 on high-rate telemetry prevents Python executor backlog/stalls)
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        latest_rel_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(JointState, "/joint_states", self._joint_cb, latest_rel_qos)
        self.create_subscription(CameraInfo, "/camera_info", self._cam_info_cb, sensor_qos)
        self.create_subscription(Odometry, "/sim/ground_truth_odom", self._gt_cb, latest_rel_qos)
        self.create_subscription(GimbalCmd, "/armor_solver/cmd_gimbal", self._cmd_cb, sensor_qos)
        self.create_subscription(Odometry, "/target_spinner/odom", self._spinner_odom_cb, latest_rel_qos)
        self.create_subscription(Odometry, "/target_mover/odom", self._mover_odom_cb, latest_rel_qos)
        self.create_subscription(Vector3, "/sim/gimbal_manual_cmd", self._manual_gimbal_cb, 10)
        self.create_subscription(Twist, "/sim/cmd_vel_operator", self._op_vel_cb, latest_rel_qos)
        self.create_subscription(String, "/sim/control_cmd", self._control_cmd_cb, 10)

        # Publishers
        self.chassis_vel_pub = self.create_publisher(Twist, "/cmd_vel_chassis", 10)
        self.gimbal_joint_pub = self.create_publisher(
            Float64MultiArray, "/gimbal_position_controller/commands", 10
        )
        self.rpy_pub = self.create_publisher(Rpy, "/recive_angle_", 10)
        self.status_pub = self.create_publisher(String, "/sim/status", 10)
        self.spinner_cmd_pub = self.create_publisher(Twist, "/target_spinner/cmd_vel", 5)
        self.mover_cmd_pub = self.create_publisher(Twist, "/target_mover/cmd_vel", 5)

        # Control (100Hz) & target motion (20Hz) are driven directly from 200Hz Gazebo ground-truth
        # odometry timestamps for rock-solid zero-jitter cadence (avoids rclpy sim-time timer stalls).
        self.get_logger().info(
            f"SimArenaController ready (pure auto-aim, 200Hz TF, 100Hz odom-locked control, "
            f"UDP ballistics :{self.udp_port}, auto_aim={self.auto_aim_enabled}, auto_fire={self.auto_fire_enabled})"
        )

    def _publish_static_tfs(self):
        now_msg = self.get_clock().now().to_msg()
        t_cam = TransformStamped()
        t_cam.header.stamp = now_msg
        t_cam.header.frame_id = "aim_link"
        t_cam.child_frame_id = "sim_camera_link"
        t_cam.transform.translation.x = self.cam_x
        t_cam.transform.translation.y = self.cam_y
        t_cam.transform.translation.z = self.cam_z
        t_cam.transform.rotation.w = 1.0

        t_opt = TransformStamped()
        t_opt.header.stamp = now_msg
        t_opt.header.frame_id = "sim_camera_link"
        t_opt.child_frame_id = "sim_camera_optical_frame"
        t_opt.transform.rotation.x = -0.5
        t_opt.transform.rotation.y = 0.5
        t_opt.transform.rotation.z = -0.5
        t_opt.transform.rotation.w = 0.5

        t_map = TransformStamped()
        t_map.header.stamp = now_msg
        t_map.header.frame_id = "map"
        t_map.child_frame_id = "odom"
        t_map.transform.rotation.w = 1.0

        self.static_tf_broadcaster.sendTransform([t_cam, t_opt, t_map])

    def _cam_info_cb(self, msg: CameraInfo):
        if msg.width > 0 and msg.height > 0 and msg.k[0] > 0 and msg.k[4] > 0:
            self.cam_w = float(msg.width)
            self.cam_h = float(msg.height)
            self.cam_fx = float(msg.k[0])
            self.cam_fy = float(msg.k[4])
            self.cam_cx = float(msg.k[2])
            self.cam_cy = float(msg.k[5])

    def _joint_cb(self, msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            if name == "gimbal_yaw_joint":
                self.joint_yaw = float(pos)
            elif name == "gimbal_pitch_joint":
                self.joint_pitch = float(pos)
        stamp = msg.header.stamp
        if stamp.sec != 0 or stamp.nanosec != 0:
            self._broadcast_aim_tf(stamp, from_joint=True)

    def _gt_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        self.gt_pos = (float(p.x), float(p.y), float(p.z))
        self.gt_vel = (float(v.x), float(v.y), float(v.z))
        self.gt_quat = (float(q.x), float(q.y), float(q.z), float(q.w))
        self.gt_rot = quat_to_rot9(q.x, q.y, q.z, q.w)
        self.have_gt = True
        stamp = msg.header.stamp
        if stamp.sec != 0 or stamp.nanosec != 0:
            self._broadcast_aim_tf(stamp, from_joint=False)
            now_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
            if self.last_step_time_ns == 0 or (now_ns - self.last_step_time_ns) >= 9_500_000:
                self._control_step(now_ns)
            if self.last_target_step_ns == 0 or (now_ns - self.last_target_step_ns) >= 49_000_000:
                self.last_target_step_ns = now_ns
                self._target_step()

    def _spinner_odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        w = msg.twist.twist.angular
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        c, s = math.cos(yaw), math.sin(yaw)
        self.spinner_pos = (float(p.x), float(p.y))
        self.spinner_vel = (c * float(v.x) - s * float(v.y), s * float(v.x) + c * float(v.y))
        self.spinner_yaw = yaw
        self.spinner_wz_live = float(w.z)
        st = msg.header.stamp
        self.spinner_odom_ns = st.sec * 1_000_000_000 + st.nanosec

    def _mover_odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        w = msg.twist.twist.angular
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        c, s = math.cos(yaw), math.sin(yaw)
        self.mover_pos = (float(p.x), float(p.y))
        self.mover_vel = (c * float(v.x) - s * float(v.y), s * float(v.x) + c * float(v.y))
        self.mover_yaw = yaw
        self.mover_wz_live = float(w.z)
        st = msg.header.stamp
        self.mover_odom_ns = st.sec * 1_000_000_000 + st.nanosec
        self.have_mover_odom = True

    def _target_pose_at(self, key: str, now_ns: int):
        if key == "static_3":
            return self.static_pos, 0.0, 0.22
        if key == "spinner_7":
            dt = max(0.0, min(0.025, (now_ns - self.spinner_odom_ns) * 1e-9)) if self.spinner_odom_ns > 0 else 0.0
            cx = self.spinner_pos[0] + self.spinner_vel[0] * dt
            cy = self.spinner_pos[1] + self.spinner_vel[1] * dt
            cyaw = wrap_pi(self.spinner_yaw + self.spinner_wz_live * dt)
            return (cx, cy), cyaw, 0.25
        dt = max(0.0, min(0.025, (now_ns - self.mover_odom_ns) * 1e-9)) if self.mover_odom_ns > 0 else 0.0
        cx = self.mover_pos[0] + self.mover_vel[0] * dt
        cy = self.mover_pos[1] + self.mover_vel[1] * dt
        cyaw = wrap_pi(self.mover_yaw + self.mover_wz_live * dt)
        return (cx, cy), cyaw, 0.22

    def _cmd_cb(self, msg: GimbalCmd):
        self.last_cmd = msg
        self.last_cmd_mono = time.monotonic()

    def _op_vel_cb(self, msg: Twist):
        self.op_v_fwd = float(msg.linear.x)
        self.op_v_left = float(msg.linear.y)
        self.op_wz = float(msg.angular.z)
        self.op_cmd_mono = time.monotonic()

    def _snap_to_preset(self, preset: str, now_ns: int):
        ax, ay, az = rot9_vec(self.gt_rot, 0.0, 0.0, self.aim_z_in_base)
        aim_x = self.gt_pos[0] + ax
        aim_y = self.gt_pos[1] + ay
        aim_z = self.gt_pos[2] + az
        target_map = {
            "static_3": self.static_pos,
            "spinner_7": self.spinner_pos,
            "mover_1": self.mover_pos,
        }
        if preset in target_map:
            self.manual_preset_key = preset
            tc = target_map[preset]
            dx = tc[0] - aim_x
            dy = tc[1] - aim_y
            dz = 0.25 - aim_z
            self.manual_abs_yaw = math.atan2(dy, dx)
            self.manual_abs_pitch = max(
                -self.max_pitch_joint,
                min(-self.min_pitch_joint, math.atan2(dz, max(0.2, math.hypot(dx, dy)))),
            )
        else:
            self.manual_preset_key = None
            self.manual_abs_yaw = math.atan2(self.gt_rot[3], self.gt_rot[0])
            self.manual_abs_pitch = 0.0
        self.manual_yaw_rate = 0.0
        self.manual_pitch_rate = 0.0
        self.manual_until_ns = now_ns + 450_000_000

    def _manual_gimbal_cb(self, msg: Vector3):
        now_ns = self.get_clock().now().nanoseconds
        self.manual_preset_key = None
        if msg.z > 0.5:
            chassis_yaw = math.atan2(self.gt_rot[3], self.gt_rot[0])
            self.manual_abs_yaw = wrap_pi(chassis_yaw + float(msg.x))
            self.manual_abs_pitch = max(
                -self.max_pitch_joint,
                min(-self.min_pitch_joint, -float(msg.y)),
            )
            self.manual_yaw_rate = 0.0
            self.manual_pitch_rate = 0.0
            self.manual_until_ns = now_ns + 500_000_000
        else:
            self.manual_abs_yaw = None
            self.manual_abs_pitch = None
            self.manual_yaw_rate = float(msg.x)
            self.manual_pitch_rate = -float(msg.y)
            self.manual_until_ns = now_ns + 180_000_000

    def _control_cmd_cb(self, msg: String):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        now_ns = self.get_clock().now().nanoseconds
        if "auto_aim" in data:
            self.auto_aim_enabled = bool(data["auto_aim"])
        if "auto_fire" in data:
            self.auto_fire_enabled = bool(data["auto_fire"])
        if "scan_when_idle" in data:
            self.scan_when_idle = bool(data["scan_when_idle"])
        if "follow_gimbal" in data:
            self.follow_gimbal = bool(data["follow_gimbal"])
        if "spin" in data:
            self.spin_enabled = bool(data["spin"])
        if "preset" in data:
            self._snap_to_preset(str(data["preset"]), now_ns)
        if data.get("stop_chassis"):
            self.op_v_fwd = self.op_v_left = self.op_wz = 0.0
            self.op_cmd_mono = 0.0
            self.spin_enabled = False
            self.chassis_vel_pub.publish(Twist())
        if data.get("manual_fire"):
            self.manual_fire_until_ns = now_ns + 180_000_000
        if data.get("reset_stats"):
            self.shots_fired = 0
            self.armor_hits = 0
            self.shots_missed = 0
            for k in self.hits_by_target:
                self.hits_by_target[k] = 0
            self.last_hit_label = "-"
            self.last_hit_offset = ""
            self.last_miss_label = ""
            self.impact_records.clear()

    def _broadcast_aim_tf(self, stamp, from_joint: bool = False):
        stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        R = self.gt_rot
        if from_joint:
            if stamp_ns <= self._last_joint_tf_ns:
                return
            self._last_joint_tf_ns = stamp_ns
            aim_rot = rot9_mul_zy(R, self.joint_yaw, self.joint_pitch)
            aq = rot9_to_quat(aim_rot)
            t_al = TransformStamped()
            t_al.header.stamp = stamp
            t_al.header.frame_id = "aim_odom"
            t_al.child_frame_id = "aim_link"
            t_al.transform.rotation.x = aq[0]
            t_al.transform.rotation.y = aq[1]
            t_al.transform.rotation.z = aq[2]
            t_al.transform.rotation.w = aq[3]
            self.tf_broadcaster.sendTransform([t_al])
            return

        if stamp_ns <= self._last_tf_stamp_ns:
            return
        self._last_tf_stamp_ns = stamp_ns

        bx, by, bz = self.gt_pos
        ax, ay, az = rot9_vec(R, 0.0, 0.0, self.aim_z_in_base)

        t_base = TransformStamped()
        t_base.header.stamp = stamp
        t_base.header.frame_id = "odom"
        t_base.child_frame_id = "base_link"
        t_base.transform.translation.x = bx
        t_base.transform.translation.y = by
        t_base.transform.translation.z = bz
        t_base.transform.rotation.x = self.gt_quat[0]
        t_base.transform.rotation.y = self.gt_quat[1]
        t_base.transform.rotation.z = self.gt_quat[2]
        t_base.transform.rotation.w = self.gt_quat[3]

        t_ao = TransformStamped()
        t_ao.header.stamp = stamp
        t_ao.header.frame_id = "odom"
        t_ao.child_frame_id = "aim_odom"
        t_ao.transform.translation.x = bx + ax
        t_ao.transform.translation.y = by + ay
        t_ao.transform.translation.z = bz + az
        t_ao.transform.rotation.w = 1.0

        if self._last_joint_tf_ns < 0:
            aim_rot = rot9_mul_zy(R, self.joint_yaw, self.joint_pitch)
            aq = rot9_to_quat(aim_rot)
            t_al = TransformStamped()
            t_al.header.stamp = stamp
            t_al.header.frame_id = "aim_odom"
            t_al.child_frame_id = "aim_link"
            t_al.transform.rotation.x = aq[0]
            t_al.transform.rotation.y = aq[1]
            t_al.transform.rotation.z = aq[2]
            t_al.transform.rotation.w = aq[3]
            self.tf_broadcaster.sendTransform([t_base, t_ao, t_al])
        else:
            self.tf_broadcaster.sendTransform([t_base, t_ao])

    def _spawn_bullet(self, now_ns: int):
        ax, ay, az = rot9_vec(self.gt_rot, 0.0, 0.0, self.aim_z_in_base)
        aim_x = self.gt_pos[0] + ax
        aim_y = self.gt_pos[1] + ay
        aim_z = self.gt_pos[2] + az
        aim_rot = rot9_mul_zy(self.gt_rot, self.joint_yaw, self.joint_pitch)
        fx, fy, fz = aim_rot[0], aim_rot[3], aim_rot[6]
        muzzle = (aim_x + fx * 0.26, aim_y + fy * 0.26, aim_z + fz * 0.26)

        v0x = fx * self.BULLET_SPEED + self.gt_vel[0]
        v0y = fy * self.BULLET_SPEED + self.gt_vel[1]
        v0z = fz * self.BULLET_SPEED + self.gt_vel[2]
        vh0 = math.hypot(v0x, v0y)
        if vh0 < 0.1:
            dir_xy = (1.0, 0.0)
            vh0 = 0.1
        else:
            dir_xy = (v0x / vh0, v0y / vh0)

        b = self.bullets[self.next_bullet_slot]
        self.next_bullet_slot = (self.next_bullet_slot + 1) % self.BULLET_POOL_SIZE
        b.active = True
        b.p0 = muzzle
        b.dir_xy = dir_xy
        b.vh0 = vh0
        b.vz0 = v0z
        b.age = 0.0
        b.pos = muzzle
        b.trail = [muzzle]
        b.last_sample_s = 0.0

        self.shots_fired += 1
        self.last_shot_time_ns = now_ns

    @staticmethod
    def _ray_aabb_t(x0, y0, z0, dx, dy, dz, xmin, xmax, ymin, ymax, zmin, zmax):
        """Earliest intersection t in [0, 1] of segment P0 + t*D with an axis-aligned box."""
        t_enter = 0.0
        t_exit = 1.0
        for p0, d, bmin, bmax in (
            (x0, dx, xmin, xmax),
            (y0, dy, ymin, ymax),
            (z0, dz, zmin, zmax),
        ):
            if abs(d) < 1e-12:
                if p0 < bmin or p0 > bmax:
                    return None
            else:
                inv = 1.0 / d
                t1 = (bmin - p0) * inv
                t2 = (bmax - p0) * inv
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > t_enter:
                    t_enter = t1
                if t2 < t_exit:
                    t_exit = t2
                if t_enter > t_exit:
                    return None
        return t_enter if 0.0 <= t_enter <= 1.0 else None

    @staticmethod
    def _ray_cyl_z_t(x0, y0, z0, dx, dy, dz, r, zmin, zmax):
        """Earliest intersection t in [0, 1] of segment P0 + t*D with finite Z cylinder."""
        best = None
        # Check if start is already inside cylinder
        if x0 * x0 + y0 * y0 <= r * r and zmin <= z0 <= zmax:
            return 0.0
        # Lateral cylinder wall
        a = dx * dx + dy * dy
        if a > 1e-12:
            b = 2.0 * (x0 * dx + y0 * dy)
            c = x0 * x0 + y0 * y0 - r * r
            disc = b * b - 4.0 * a * c
            if disc >= 0.0:
                t = (-b - math.sqrt(disc)) / (2.0 * a)
                if 0.0 <= t <= 1.0:
                    zh = z0 + t * dz
                    if zmin <= zh <= zmax:
                        best = t
        # Top & bottom caps
        if abs(dz) > 1e-12:
            for zc in (zmax, zmin):
                t = (zc - z0) / dz
                if 0.0 <= t <= 1.0 and (best is None or t < best):
                    xh = x0 + t * dx
                    yh = y0 + t * dy
                    if xh * xh + yh * yh <= r * r:
                        best = t
        return best

    def _trace_bullet_segment(self, p0, p1, now_ns: int):
        """Exact continuous ray-surface intersection along segment p0 -> p1.

        Returns (t, hit_world_pos, kind, info_dict) for the strictly earliest surface touched:
          - Front 160x160mm LED face of any target armor plate -> HIT (kind in {static_3, spinner_7, mover_1})
          - Armor backing/side, chassis box, turret cylinder, ground, outer wall -> MISS
        """
        x0, y0, z0 = p0
        dx = p1[0] - x0
        dy = p1[1] - y0
        dz = p1[2] - z0

        best = None  # (t, world_pos, kind, info)
        half_w = self.armor_half_width   # Half physical plate width (0.0675m for 135mm light-bar plate)
        half_h = self.armor_half_height  # Half physical plate height (0.075m for 150mm light-bar plate)
        plate_zmin = 0.25 - half_h
        plate_zmax = 0.25 + half_h

        # 1) All 3 enemy targets (exact visual geometry from generate_light_bar_targets.py / generate_led_targets.py)
        for key in ("static_3", "spinner_7", "mover_1"):
            center, tyaw, rad = self._target_pose_at(key, now_ns)
            # Fast broadphase bounding sphere check around target
            mx = 0.5 * (x0 + p1[0]) - center[0]
            my = 0.5 * (y0 + p1[1]) - center[1]
            seg_half = 0.5 * math.hypot(dx, dy)
            bound = rad + 0.14 + seg_half
            if mx * mx + my * my > bound * bound:
                continue

            c, s = math.cos(tyaw), math.sin(tyaw)
            rx0, ry0 = x0 - center[0], y0 - center[1]
            lx0 = c * rx0 + s * ry0
            ly0 = -s * rx0 + c * ry0
            ldx = c * dx + s * dy
            ldy = -s * dx + c * dy
            r_face = rad + 0.007  # Exact front armor face plane

            # 1a) Four front-facing armor plate surfaces (strict outward normal check)
            if ldx < -1e-6:
                t = (r_face - lx0) / ldx
                if 0.0 <= t <= 1.0 and (best is None or t < best[0]):
                    ly = ly0 + t * ldy
                    lz = z0 + t * dz
                    if abs(ly) <= half_w and abs(lz - 0.25) <= half_h:
                        wp = (x0 + t * dx, y0 + t * dy, lz)
                        best = (t, wp, key, {
                            "target": key, "local_xy": (r_face, ly), "local_norm_xy": (1.0, 0.0),
                            "z": lz, "dy_cm": ly * 100.0, "dz_cm": (lz - 0.25) * 100.0,
                        })
            if ldx > 1e-6:
                t = (-r_face - lx0) / ldx
                if 0.0 <= t <= 1.0 and (best is None or t < best[0]):
                    ly = ly0 + t * ldy
                    lz = z0 + t * dz
                    if abs(ly) <= half_w and abs(lz - 0.25) <= half_h:
                        wp = (x0 + t * dx, y0 + t * dy, lz)
                        best = (t, wp, key, {
                            "target": key, "local_xy": (-r_face, ly), "local_norm_xy": (-1.0, 0.0),
                            "z": lz, "dy_cm": -ly * 100.0, "dz_cm": (lz - 0.25) * 100.0,
                        })
            if ldy < -1e-6:
                t = (r_face - ly0) / ldy
                if 0.0 <= t <= 1.0 and (best is None or t < best[0]):
                    lx = lx0 + t * ldx
                    lz = z0 + t * dz
                    if abs(lx) <= half_w and abs(lz - 0.25) <= half_h:
                        wp = (x0 + t * dx, y0 + t * dy, lz)
                        best = (t, wp, key, {
                            "target": key, "local_xy": (lx, r_face), "local_norm_xy": (0.0, 1.0),
                            "z": lz, "dy_cm": -lx * 100.0, "dz_cm": (lz - 0.25) * 100.0,
                        })
            if ldy > 1e-6:
                t = (-r_face - ly0) / ldy
                if 0.0 <= t <= 1.0 and (best is None or t < best[0]):
                    lx = lx0 + t * ldx
                    lz = z0 + t * dz
                    if abs(lx) <= half_w and abs(lz - 0.25) <= half_h:
                        wp = (x0 + t * dx, y0 + t * dy, lz)
                        best = (t, wp, key, {
                            "target": key, "local_xy": (lx, -r_face), "local_norm_xy": (0.0, -1.0),
                            "z": lz, "dy_cm": lx * 100.0, "dz_cm": (lz - 0.25) * 100.0,
                        })

            # 1b) Armor backing casings (hitting back/side of a plate = MISS chassis, never front HIT)
            plate_boxes = (
                (rad - 0.006, rad + 0.006, -half_w, half_w, plate_zmin, plate_zmax),
                (-rad - 0.006, -rad + 0.006, -half_w, half_w, plate_zmin, plate_zmax),
                (-half_w, half_w, rad - 0.006, rad + 0.006, plate_zmin, plate_zmax),
                (-half_w, half_w, -rad - 0.006, -rad + 0.006, plate_zmin, plate_zmax),
            )
            # 1c) Exact chassis lower box (pose z=0.12, size (rad*1.7, rad*1.7, 0.18))
            ch_h = rad * 0.85
            miss_boxes = plate_boxes + ((-ch_h, ch_h, -ch_h, ch_h, 0.030, 0.210),)
            for bxmin, bxmax, bymin, bymax, bzmin, bzmax in miss_boxes:
                t = self._ray_aabb_t(lx0, ly0, z0, ldx, ldy, dz, bxmin, bxmax, bymin, bymax, bzmin, bzmax)
                if t is not None and (best is None or t < best[0]):
                    lx = lx0 + t * ldx
                    ly = ly0 + t * ldy
                    lz = z0 + t * dz
                    wp = (x0 + t * dx, y0 + t * dy, lz)
                    best = (t, wp, "chassis", {
                        "target": key, "local_xy": (lx, ly), "local_norm_xy": (0.0, 0.0),
                        "z": lz, "dy_cm": 0.0, "dz_cm": (lz - 0.25) * 100.0,
                    })

            # 1d) Exact turret cylinder (r=0.11, z in [0.20, 0.34]) + team cap (r=0.09, z in [0.3375, 0.3625])
            for cr, czmin, czmax in ((0.11, 0.20, 0.34), (0.09, 0.3375, 0.3625)):
                t = self._ray_cyl_z_t(lx0, ly0, z0, ldx, ldy, dz, cr, czmin, czmax)
                if t is not None and (best is None or t < best[0]):
                    lx = lx0 + t * ldx
                    ly = ly0 + t * ldy
                    lz = z0 + t * dz
                    wp = (x0 + t * dx, y0 + t * dy, lz)
                    best = (t, wp, "chassis", {
                        "target": key, "local_xy": (lx, ly), "local_norm_xy": (0.0, 0.0),
                        "z": lz, "dy_cm": 0.0, "dz_cm": (lz - 0.25) * 100.0,
                    })

        # 2) Ground plane (z = 0.005)
        if dz < -1e-6 and z0 >= 0.005 and p1[2] <= 0.005:
            t = (0.005 - z0) / dz
            if 0.0 <= t <= 1.0 and (best is None or t < best[0]):
                wp = (x0 + t * dx, y0 + t * dy, 0.008)
                best = (t, wp, "ground", {
                    "target": None, "local_xy": None, "local_norm_xy": (0.0, 0.0),
                    "z": 0.008, "dy_cm": 0.0, "dz_cm": 0.0,
                })

        # 3) 4 outer perimeter walls (inner faces x=-3.74/8.34, y=-4.50/3.52, height 0.80m)
        wall_planes = (
            ("x", -3.74, -1.0, (1.0, 0.0)),
            ("x",  8.34,  1.0, (-1.0, 0.0)),
            ("y", -4.50, -1.0, (0.0, 1.0)),
            ("y",  3.52,  1.0, (0.0, -1.0)),
        )
        for axis, plane_v, sign, wnorm in wall_planes:
            if axis == "x":
                if dx * sign <= 1e-6:
                    continue
                t = (plane_v - x0) / dx
            else:
                if dy * sign <= 1e-6:
                    continue
                t = (plane_v - y0) / dy
            if 0.0 <= t <= 1.0 and (best is None or t < best[0]):
                wx = x0 + t * dx
                wy = y0 + t * dy
                wz = z0 + t * dz
                if 0.0 <= wz <= 0.82 and -3.80 <= wx <= 8.40 and -4.56 <= wy <= 3.58:
                    best = (t, (wx, wy, wz), "wall", {
                        "target": None, "local_xy": None, "local_norm_xy": wnorm,
                        "z": wz, "dy_cm": 0.0, "dz_cm": 0.0,
                    })

        return best

    def _record_impact(self, kind: str, info: dict, pos, trail, now_ns: int):
        is_hit = kind in self.hits_by_target
        rec_trail = list(trail)
        if not rec_trail or rec_trail[-1] != pos:
            rec_trail.append(pos)
        rec = {
            "pos": pos,
            "target": info.get("target"),
            "local_xy": info.get("local_xy"),
            "local_norm_xy": info.get("local_norm_xy", (0.0, 0.0)),
            "z": float(pos[2]),
            "hit": is_hit,
            "kind": kind,
            "dy_cm": round(float(info.get("dy_cm", 0.0)), 1),
            "dz_cm": round(float(info.get("dz_cm", 0.0)), 1),
            "trail": rec_trail,
            "trail_expire_ns": now_ns + self.TRAIL_TTL_NS,
            "expire_ns": now_ns + self.IMPACT_TTL_NS,
        }
        self.impact_records.append(rec)
        if len(self.impact_records) > self.MAX_IMPACT_RECORDS:
            self.impact_records.pop(0)

        if is_hit:
            self.last_hit_offset = f"{kind}({rec['dy_cm']:+.1f}cm,{rec['dz_cm']:+.1f}cm)"
        else:
            self.shots_missed += 1
            self.last_miss_label = kind

    def _step_bullets(self, dt: float, now_ns: int):
        r = self.bullet_resistance
        g = self.BULLET_GRAVITY
        substeps = 2
        sub_dt = dt / substeps

        for b in self.bullets:
            if not b.active:
                continue
            hit_res = None
            p0x, p0y, p0z = b.p0
            dx_u, dy_u = b.dir_xy
            vh0, vz0 = b.vh0, b.vz0
            prev_pos = b.pos
            cur_pos = prev_pos
            for _ in range(substeps):
                b.age += sub_dt
                t = b.age
                s_xy = math.log(1.0 + r * vh0 * t) / r
                z = p0z + vz0 * t - 0.5 * g * t * t
                x = p0x + dx_u * s_xy
                y = p0y + dy_u * s_xy
                cur_pos = (x, y, z)

                hit_res = self._trace_bullet_segment(prev_pos, cur_pos, now_ns)
                if hit_res is not None:
                    break

                if s_xy - b.last_sample_s >= 0.28 and len(b.trail) < 28:
                    b.trail.append(cur_pos)
                    b.last_sample_s = s_xy

                if z <= 0.005:
                    hit_res = (1.0, (x, y, 0.008), "ground", {
                        "target": None, "local_xy": None, "local_norm_xy": (0.0, 0.0),
                        "z": 0.008, "dy_cm": 0.0, "dz_cm": 0.0,
                    })
                    break
                if x < -3.85 or x > 8.45 or y < -4.60 or y > 3.65 or s_xy > 13.0:
                    hit_res = (1.0, cur_pos, "out", {
                        "target": None, "local_xy": None, "local_norm_xy": (0.0, 0.0),
                        "z": z, "dy_cm": 0.0, "dz_cm": 0.0,
                    })
                    break
                prev_pos = cur_pos

            if hit_res is not None:
                _, hit_pos, hit_kind, hit_info = hit_res
                b.pos = hit_pos
                b.active = False
                self._record_impact(hit_kind, hit_info, hit_pos, b.trail, now_ns)
                if hit_kind in self.hits_by_target:
                    self.armor_hits += 1
                    self.hits_by_target[hit_kind] += 1
                    self.last_hit_label = hit_kind
                    self.hit_flash_target = hit_kind
                    self.hit_flash_until_ns = now_ns + 180_000_000
                    rate = 100.0 * self.armor_hits / max(1, self.shots_fired)
                    self.get_logger().info(
                        f"[SIM HIT] 命中 {hit_kind} 偏差({hit_info['dy_cm']:+.1f}cm, {hit_info['dz_cm']:+.1f}cm) "
                        f"命中={self.armor_hits}/{self.shots_fired} ({rate:.1f}%)"
                    )
            else:
                b.pos = cur_pos

        self.impact_records = [r_i for r_i in self.impact_records if now_ns < r_i["expire_ns"]]

    def _resolve_impact_world_pos(self, rec, now_ns: int):
        tgt = rec["target"]
        if tgt in ("static_3", "spinner_7", "mover_1") and rec["local_xy"] is not None:
            tc, tyaw, _ = self._target_pose_at(tgt, now_ns)
            lx, ly = rec["local_xy"]
            c_t, s_t = math.cos(tyaw), math.sin(tyaw)
            wx = tc[0] + c_t * lx - s_t * ly
            wy = tc[1] + s_t * lx + c_t * ly
            lnx, lny = rec["local_norm_xy"]
            wnx = c_t * lnx - s_t * lny
            wny = s_t * lnx + c_t * lny
            return (wx, wy, rec["z"]), (wnx, wny)
        return rec["pos"], rec.get("local_norm_xy", (0.0, 0.0))

    def _project_pt_cam(self, pt, cam_pos, cam_rot):
        dx = pt[0] - cam_pos[0]
        dy = pt[1] - cam_pos[1]
        dz = pt[2] - cam_pos[2]
        return rot9_T_vec(cam_rot, dx, dy, dz)

    def _cam_to_uv(self, cx: float, cy: float, cz: float):
        if cx <= 0.12:
            return None
        u = self.cam_cx + self.cam_fx * (-cy / cx)
        v = self.cam_cy + self.cam_fy * (-cz / cx)
        u_n = u / self.cam_w
        v_n = v / self.cam_h
        if -0.15 <= u_n <= 1.15 and -0.15 <= v_n <= 1.15:
            return (round(u_n, 4), round(v_n, 4))
        return None

    def _project_polyline_to_uv(self, pts_world, cam_pos, cam_rot):
        """Project 3D polyline to normalized image UV points with clean near-plane clipping."""
        if len(pts_world) < 2:
            return []
        near = 0.16
        cam_pts = [self._project_pt_cam(p, cam_pos, cam_rot) for p in pts_world]
        uvs = []
        for i in range(len(cam_pts) - 1):
            a = cam_pts[i]
            b = cam_pts[i + 1]
            ax, ay, az = a
            bx, by, bz = b
            if ax < near and bx < near:
                continue
            if ax < near:
                t = (near - ax) / max(1e-6, bx - ax)
                a = (near, ay + (by - ay) * t, az + (bz - az) * t)
            elif bx < near:
                t = (near - bx) / max(1e-6, ax - bx)
                b = (near, by + (ay - by) * t, bz + (az - az) * t)
            ua = self._cam_to_uv(a[0], a[1], a[2])
            ub = self._cam_to_uv(b[0], b[1], b[2])
            if ua is not None and ub is not None:
                if not uvs or uvs[-1] != ua:
                    uvs.append(ua)
                if ub != ua:
                    uvs.append(ub)
        return uvs

    @staticmethod
    def _append_cross3d(segs, px, py, pz, r):
        segs.append((px - r, py, pz, px + r, py, pz))
        segs.append((px, py - r, pz, px, py + r, pz))
        segs.append((px, py, pz - r, px, py, pz + r))

    @staticmethod
    def _append_ring3d(segs, px, py, pz, r, nx=0.0, ny=0.0, n_sides=8):
        """Add an oriented 3D ring (on armor face if normal given, else horizontal + vertical cross rings)."""
        if abs(nx) + abs(ny) > 0.5:
            # Tangent horizontal vector perpendicular to normal + vertical Z
            tx, ty = -ny, nx
            px0 = px + nx * 0.008
            py0 = py + ny * 0.008
            prev = None
            for k in range(n_sides + 1):
                ang = (2.0 * math.pi * k) / n_sides
                ca, sa = math.cos(ang), math.sin(ang)
                cur = (px0 + r * ca * tx, py0 + r * ca * ty, pz + r * sa)
                if prev is not None:
                    segs.append((prev[0], prev[1], prev[2], cur[0], cur[1], cur[2]))
                prev = cur
            # Crisp crosshair on the armor face
            d = r * 1.35
            segs.append((px0 - d * tx, py0 - d * ty, pz, px0 + d * tx, py0 + d * ty, pz))
            segs.append((px0, py0, pz - d, px0, py0, pz + d))
        else:
            prev = None
            for k in range(n_sides + 1):
                ang = (2.0 * math.pi * k) / n_sides
                ca, sa = math.cos(ang), math.sin(ang)
                cur = (px + r * ca, py + r * sa, pz + 0.006)
                if prev is not None:
                    segs.append((prev[0], prev[1], prev[2], cur[0], cur[1], cur[2]))
                prev = cur
            # Bold 3D red X + vertical pin
            d = r * 1.15
            segs.append((px - d, py - d, pz + 0.008, px + d, py + d, pz + 0.008))
            segs.append((px - d, py + d, pz + 0.008, px + d, py - d, pz + 0.008))
            segs.append((px, py, pz, px, py, pz + r * 2.2))

    def _send_gazebo_ballistics_udp(self, now_ns: int):
        yellow_segs = []
        green_segs = []
        red_segs = []

        # 1) Active flying bullets (bright yellow curved trajectory + 3D diamond head)
        for b in self.bullets:
            if not b.active:
                continue
            pts = b.trail + [b.pos]
            for i in range(len(pts) - 1):
                p1, p2 = pts[i], pts[i + 1]
                yellow_segs.append((p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]))
                yellow_segs.append((p1[0], p1[1], p1[2] + 0.004, p2[0], p2[1], p2[2] + 0.004))
            self._append_cross3d(yellow_segs, b.pos[0], b.pos[1], b.pos[2], 0.028)

        # 2) Completed shots: GREEN hit trajectories + impact bullseyes, RED miss trajectories + impact X
        for rec in self.impact_records:
            dst = green_segs if rec["hit"] else red_segs
            pt_w, norm_xy = self._resolve_impact_world_pos(rec, now_ns)
            if now_ns < rec["trail_expire_ns"]:
                # Keep historical flight arc fixed in world space (do not bend tip as target spins)
                pts = rec["trail"]
                for i in range(len(pts) - 1):
                    p1, p2 = pts[i], pts[i + 1]
                    dst.append((p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]))
                    dst.append((p1[0], p1[1], p1[2] + 0.004, p2[0], p2[1], p2[2] + 0.004))
            if rec["hit"]:
                self._append_ring3d(dst, pt_w[0], pt_w[1], pt_w[2], 0.030, norm_xy[0], norm_xy[1], 8)
            else:
                self._append_ring3d(dst, pt_w[0], pt_w[1], pt_w[2], 0.042, norm_xy[0], norm_xy[1], 8)

        # 3) Brief green turret halo ring on hit confirmation
        if self.hit_flash_target and now_ns < self.hit_flash_until_ns:
            tc = {
                "static_3": self.static_pos,
                "spinner_7": self.spinner_pos,
                "mover_1": self.mover_pos,
            }.get(self.hit_flash_target)
            if tc is not None:
                prev = None
                for k in range(13):
                    ang = (2.0 * math.pi * k) / 12.0
                    cur = (tc[0] + 0.14 * math.cos(ang), tc[1] + 0.14 * math.sin(ang), 0.43)
                    if prev is not None:
                        green_segs.append((prev[0], prev[1], prev[2], cur[0], cur[1], cur[2]))
                    prev = cur

        y_s = yellow_segs[:self.MAX_UDP_SEGS_PER_COLOR]
        g_s = green_segs[:self.MAX_UDP_SEGS_PER_COLOR]
        r_s = red_segs[:self.MAX_UDP_SEGS_PER_COLOR]
        n_y, n_g, n_r = len(y_s), len(g_s), len(r_s)

        buf = bytearray(12 + (n_y + n_g + n_r) * 24)
        struct.pack_into("<IHHHH", buf, 0, self.UDP_MAGIC, n_y, n_g, n_r, 0)
        off = 12
        for group in (y_s, g_s, r_s):
            for seg in group:
                struct.pack_into("<6f", buf, off, seg[0], seg[1], seg[2], seg[3], seg[4], seg[5])
                off += 24
        try:
            self.udp_sock.sendto(buf, self.udp_addr)
        except OSError:
            pass

    def _control_step(self, now_ns: int):
        if now_ns <= 0:
            return

        if self.last_step_time_ns == 0:
            dt = 0.01
        else:
            dt = max(0.002, min(0.05, (now_ns - self.last_step_time_ns) * 1e-9))
        self.last_step_time_ns = now_ns

        base_rot = self.gt_rot
        aim_rot = rot9_mul_zy(base_rot, self.joint_yaw, self.joint_pitch)
        world_yaw = math.atan2(aim_rot[3], aim_rot[0])
        world_pitch = math.atan2(aim_rot[6], math.hypot(aim_rot[0], aim_rot[3]))

        rpy_msg = Rpy()
        rpy_msg.yaw = math.degrees(world_yaw)
        rpy_msg.pitch = -math.degrees(world_pitch)
        self.rpy_pub.publish(rpy_msg)

        # Operator chassis input with crisp 100ms deadman timeout (zero coasting/inertia)
        op_fresh = (time.monotonic() - self.op_cmd_mono) <= 0.10
        v_fwd = self.op_v_fwd if op_fresh else 0.0
        v_left = self.op_v_left if op_fresh else 0.0
        wz_in = self.op_wz if op_fresh else 0.0

        gimbal_ready = self.gimbal_joint_pub.get_subscription_count() > 0
        manual_active = now_ns < self.manual_until_ns
        cmd_fresh = (
            gimbal_ready
            and self.auto_aim_enabled
            and not manual_active
            and self.last_cmd is not None
            and self.last_cmd.distance > 0.0
            and (time.monotonic() - self.last_cmd_mono) <= self.cmd_timeout_s
        )

        yaw_err_deg = 0.0
        pitch_err_deg = 0.0
        locked_dist = 0.0
        min_elev = -self.max_pitch_joint
        max_elev = -self.min_pitch_joint

        # 1) Update desired gimbal direction in WORLD frame (true IMU gyro-stabilization)
        if manual_active:
            self.fire_active = False
            if self.manual_preset_key is not None:
                ax_m, ay_m, az_m = rot9_vec(base_rot, 0.0, 0.0, self.aim_z_in_base)
                tc_live, _, _ = self._target_pose_at(self.manual_preset_key, now_ns)
                dx_m = tc_live[0] - (self.gt_pos[0] + ax_m)
                dy_m = tc_live[1] - (self.gt_pos[1] + ay_m)
                dz_m = 0.25 - (self.gt_pos[2] + az_m)
                self.manual_abs_yaw = math.atan2(dy_m, dx_m)
                self.manual_abs_pitch = max(
                    min_elev, min(max_elev, math.atan2(dz_m, max(0.2, math.hypot(dx_m, dy_m))))
                )
            if self.manual_abs_yaw is not None:
                dy = wrap_pi(self.manual_abs_yaw - self.world_cmd_yaw)
                dp = self.manual_abs_pitch - self.world_cmd_pitch
                self.world_cmd_yaw = wrap_pi(
                    self.world_cmd_yaw
                    + max(-self.max_yaw_rate_rad * dt, min(self.max_yaw_rate_rad * dt, dy * 0.55))
                )
                self.world_cmd_pitch = max(
                    min_elev,
                    min(
                        max_elev,
                        self.world_cmd_pitch
                        + max(-self.max_pitch_rate_rad * dt, min(self.max_pitch_rate_rad * dt, dp * 0.55)),
                    ),
                )
            else:
                self.world_cmd_yaw = wrap_pi(self.world_cmd_yaw + self.manual_yaw_rate * dt)
                self.world_cmd_pitch = max(
                    min_elev,
                    min(max_elev, self.world_cmd_pitch + self.manual_pitch_rate * dt),
                )
        elif cmd_fresh:
            des_yaw = math.radians(float(self.last_cmd.yaw))
            des_pitch = math.radians(float(self.last_cmd.pitch))
            locked_dist = float(self.last_cmd.distance)
            yaw_err_deg = math.degrees(wrap_pi(des_yaw - world_yaw))
            pitch_err_deg = math.degrees(des_pitch - world_pitch)

            alpha = 1.0 - math.exp(-dt / max(0.005, self.servo_tau_s))
            dy = wrap_pi(des_yaw - self.world_cmd_yaw)
            dp = des_pitch - self.world_cmd_pitch
            step_y = max(-self.max_yaw_rate_rad * dt, min(self.max_yaw_rate_rad * dt, dy * alpha))
            step_p = max(-self.max_pitch_rate_rad * dt, min(self.max_pitch_rate_rad * dt, dp * alpha))
            self.world_cmd_yaw = wrap_pi(self.world_cmd_yaw + step_y)
            self.world_cmd_pitch = max(min_elev, min(max_elev, self.world_cmd_pitch + step_p))
            self.fire_active = bool(self.auto_fire_enabled and self.last_cmd.fire_advice)
        else:
            self.fire_active = False
            if self.scan_when_idle and self.auto_aim_enabled:
                self.world_cmd_yaw = wrap_pi(self.world_cmd_yaw + self.scan_yaw_rate * dt)
                self.world_cmd_pitch += (-0.03 - self.world_cmd_pitch) * min(1.0, dt * 3.0)
            elif abs(wz_in) > 1e-3 and not self.spin_enabled:
                self.world_cmd_yaw = wrap_pi(self.world_cmd_yaw + wz_in * dt)

        # 2) Gimbal-relative chassis velocity + Follow-gimbal / Small-gyro angular velocity
        chassis_yaw = math.atan2(base_rot[3], base_rot[0])
        yaw_align_err = wrap_pi(self.world_cmd_yaw - chassis_yaw)
        if self.spin_enabled:
            wz_chassis = self.spin_wz
        elif abs(wz_in) > 1e-3:
            wz_chassis = wz_in
        elif self.follow_gimbal:
            wz_chassis = 0.0 if abs(yaw_align_err) < 0.020 else max(-3.2, min(3.2, 4.2 * yaw_align_err))
        else:
            wz_chassis = 0.0

        theta_g_eff = wrap_pi(world_yaw - (chassis_yaw + wz_chassis * 0.045))
        c_g, s_g = math.cos(theta_g_eff), math.sin(theta_g_eff)
        vx_chassis = v_fwd * c_g - v_left * s_g
        vy_chassis = v_fwd * s_g + v_left * c_g

        tw_c = Twist()
        tw_c.linear.x = float(vx_chassis)
        tw_c.linear.y = float(vy_chassis)
        tw_c.angular.z = float(wz_chassis)
        self.chassis_vel_pub.publish(tw_c)

        # 3) Project desired world gimbal direction into base_link joints (continuous unwrapping)
        pred_yaw = wz_chassis * 0.008
        base_rot_pred = rot9_mul_zy(base_rot, pred_yaw, 0.0)
        cp, sp = math.cos(self.world_cmd_pitch), math.sin(self.world_cmd_pitch)
        dw_x = cp * math.cos(self.world_cmd_yaw)
        dw_y = cp * math.sin(self.world_cmd_yaw)
        dw_z = sp
        db_x, db_y, db_z = rot9_T_vec(base_rot_pred, dw_x, dw_y, dw_z)
        raw_yaw_j = math.atan2(db_y, db_x)
        self.cmd_yaw_j = self.joint_yaw + wrap_pi(raw_yaw_j - self.joint_yaw)
        self.cmd_pitch_j = max(
            self.min_pitch_joint,
            min(self.max_pitch_joint, -math.atan2(db_z, math.hypot(db_x, db_y))),
        )

        # Fire visible ballistic 17mm bullet (auto-fire OR manual fire key)
        manual_firing = now_ns < self.manual_fire_until_ns
        want_fire = self.fire_active or manual_firing
        if want_fire and (now_ns - self.last_shot_time_ns) >= self.FIRE_INTERVAL_NS:
            self._spawn_bullet(now_ns)

        # Integrate active bullets & check armor/ground/wall hits
        self._step_bullets(dt, now_ns)

        jcmd = Float64MultiArray()
        jcmd.data = [float(self.cmd_yaw_j), float(self.cmd_pitch_j)]
        self.gimbal_joint_pub.publish(jcmd)

        # Publish 3D Gazebo UDP ballistics & 2D preview HUD status at 30 Hz
        if (now_ns - self.last_vis_pub_ns) >= 33_000_000:
            self.last_vis_pub_ns = now_ns
            self._send_gazebo_ballistics_udp(now_ns)

            ax, ay, az = rot9_vec(base_rot, 0.0, 0.0, self.aim_z_in_base)
            aim_x = self.gt_pos[0] + ax
            aim_y = self.gt_pos[1] + ay
            aim_z = self.gt_pos[2] + az
            cx_o, cy_o, cz_o = rot9_vec(aim_rot, self.cam_x, self.cam_y, self.cam_z)
            cam_pos_w = (aim_x + cx_o, aim_y + cy_o, aim_z + cz_o)

            bullets_uv = []
            active_trails_uv = []
            for b in self.bullets:
                if b.active:
                    c_pt = self._project_pt_cam(b.pos, cam_pos_w, aim_rot)
                    uv = self._cam_to_uv(c_pt[0], c_pt[1], c_pt[2])
                    if uv is not None:
                        bullets_uv.append(uv)
                    t_uv = self._project_polyline_to_uv(b.trail + [b.pos], cam_pos_w, aim_rot)
                    if len(t_uv) >= 2:
                        active_trails_uv.append(t_uv)

            impacts_uv = []
            shot_trails_uv = []
            for rec in self.impact_records:
                pt_w, _ = self._resolve_impact_world_pos(rec, now_ns)
                c_pt = self._project_pt_cam(pt_w, cam_pos_w, aim_rot)
                uv = self._cam_to_uv(c_pt[0], c_pt[1], c_pt[2])
                if uv is not None:
                    rem_frac = max(0.0, min(1.0, (rec["expire_ns"] - now_ns) / float(self.IMPACT_TTL_NS)))
                    impacts_uv.append([
                        uv[0], uv[1],
                        1 if rec["hit"] else 0,
                        round(rem_frac, 2),
                        rec["kind"],
                        rec["dy_cm"],
                        rec["dz_cm"],
                    ])
                if now_ns < rec["trail_expire_ns"]:
                    t_uv = self._project_polyline_to_uv(rec["trail"], cam_pos_w, aim_rot)
                    if len(t_uv) >= 2:
                        t_rem = max(0.0, min(1.0, (rec["trail_expire_ns"] - now_ns) / float(self.TRAIL_TTL_NS)))
                        shot_trails_uv.append([1 if rec["hit"] else 0, round(t_rem, 2), t_uv])

            status = {
                "auto_aim": self.auto_aim_enabled,
                "auto_fire": self.auto_fire_enabled,
                "scan": self.scan_when_idle,
                "follow": self.follow_gimbal,
                "spin": self.spin_enabled,
                "tracking": bool(cmd_fresh),
                "firing": bool(want_fire),
                "dist": round(locked_dist, 2),
                "yaw_deg": round(math.degrees(world_yaw), 1),
                "pitch_deg": round(math.degrees(world_pitch), 1),
                "chassis_yaw_deg": round(math.degrees(chassis_yaw), 1),
                "yaw_err": round(yaw_err_deg, 1),
                "pitch_err": round(pitch_err_deg, 1),
                "shots": self.shots_fired,
                "hits": self.armor_hits,
                "misses": self.shots_missed,
                "cam_w": int(self.cam_w),
                "cam_h": int(self.cam_h),
                "by_target": self.hits_by_target,
                "last_hit": self.last_hit_label,
                "last_offset": self.last_hit_offset,
                "last_miss": self.last_miss_label,
                "bullets_uv": bullets_uv,
                "active_trails_uv": active_trails_uv,
                "shot_trails_uv": shot_trails_uv,
                "impacts_uv": impacts_uv,
            }
            smsg = String()
            smsg.data = json.dumps(status, ensure_ascii=False, separators=(",", ":"))
            self.status_pub.publish(smsg)

    def _target_step(self):
        if abs(self.spinner_wz) > 1e-4:
            tw_s = Twist()
            tw_s.angular.z = self.spinner_wz
            self.spinner_cmd_pub.publish(tw_s)

        if abs(self.mover_vy) > 1e-4 and self.have_mover_odom:
            y = self.mover_pos[1]
            if y >= self.mover_y_max:
                self.mover_dir = -1.0
            elif y <= self.mover_y_min:
                self.mover_dir = 1.0
            vx_world = max(-0.5, min(0.5, 2.0 * (self.mover_x - self.mover_pos[0])))
            vy_world = self.mover_dir * abs(self.mover_vy)
            c, s = math.cos(self.mover_yaw), math.sin(self.mover_yaw)
            tw_m = Twist()
            tw_m.linear.x = c * vx_world + s * vy_world
            tw_m.linear.y = -s * vx_world + c * vy_world
            tw_m.angular.z = max(-1.5, min(1.5, 2.0 * wrap_pi(0.0 - self.mover_yaw)))
            self.mover_cmd_pub.publish(tw_m)


def main(args=None):
    rclpy.init(args=args)
    node = SimArenaController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.udp_sock.close()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
