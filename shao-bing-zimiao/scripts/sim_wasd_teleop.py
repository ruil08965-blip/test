#!/usr/bin/env python3
"""Integrated Interactive Cockpit for the RMUL 2026 Gazebo Sentry Simulation.

Controls (Gimbal-Frame Movement + Zero-Inertia Instant Stop):
  Chassis: W/S (fwd/back along Gimbal view), A/D (strafe L/R relative to Gimbal view),
           Q/E (turn L/R), H (toggle Chassis Follow-Gimbal ON/OFF), T (small-gyro spin),
           R/F (speed +/-), Space/X (emergency stop)
  Gimbal : Arrows or J/L (yaw L/R), I/K (pitch up/down),
           1/2/3/0 (snap to static3 / spinner7 / mover1 / home from ANY field position)
  Combat : B / Enter (manual 17mm bullet fire, hold for 10Hz burst),
           V (toggle Auto-Aim tracking ON/OFF),
           G (toggle Auto-Fire on fire_advice ON/OFF),
           N (toggle idle yaw search scan ON/OFF),
           C (reset shot/hit counters)
  Exit   : Esc or Ctrl+C (stops chassis cleanly)
"""

import ctypes
import json
import os
import select
import sys
import termios
import time
import tty

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Twist, Vector3
from std_msgs.msg import String


HELP_BANNER = """
======================= RMUL 2026 哨兵仿真一体化控制台 =======================
  【随云台全向移动】 W/S 沿云台朝向前进/后退 | A/D 沿云台视角左右平移 | 松手即停(零惯性)
                   H 开关底盘自动跟随云台朝向(默认ON) | Q/E 原地转向 | Space 急停
                   T 开关底盘小陀螺(旋转中WASD仍沿云台视角平移) | R/F 调速
  【云台手动/切靶】 方向键 或 J/L/I/K 移动云台 | 0 云台回正
                   1 瞄静止靶(3) | 2 瞄小陀螺(7) | 3 瞄移动靶(1) (任意位置动态索敌)
  【自瞄与开火】   B 或 Enter 手动打 17mm 子弹(按住10Hz连发，带重力与阻力)
                   V 开关自瞄追踪 | G 开关自瞄自动开火 | N 开关无目标自动扫描
                   C 清零命中统计 | Esc / Ctrl+C 一键退出并全清场
  (提示：点击【识别框预览画面窗口】按 WASD 支持 W+A 斜向双键同按与 0ms 物理松手急停!)
==============================================================================
"""


class X11KeyPoller:
    """Optional X11 hardware key-state reader (0ms key-up detection when running in X11 window)."""

    def __init__(self):
        self._x11 = None
        self._dpy = None
        self._buf = (ctypes.c_char * 32)()
        self._codes = {}
        if not os.environ.get("DISPLAY"):
            return
        try:
            x11 = ctypes.CDLL("libX11.so.6")
            x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
            x11.XOpenDisplay.restype = ctypes.c_void_p
            x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
            x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            x11.XKeysymToKeycode.restype = ctypes.c_ubyte
            x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char * 32]
            dpy = x11.XOpenDisplay(None)
            if not dpy:
                return
            for ch in ("w", "a", "s", "d", "q", "e", "b"):
                kc = int(x11.XKeysymToKeycode(dpy, ord(ch)))
                if kc > 0:
                    self._codes[ch] = kc
            self._x11 = x11
            self._dpy = dpy
        except Exception:
            self._x11 = None
            self._dpy = None

    def down_set(self):
        if not self._dpy:
            return frozenset()
        self._x11.XQueryKeymap(self._dpy, self._buf)
        raw = bytes(self._buf)
        pressed = []
        for ch, kc in self._codes.items():
            if raw[kc >> 3] & (1 << (kc & 7)):
                pressed.append(ch)
        return frozenset(pressed)

    def close(self):
        if self._dpy and self._x11:
            try:
                self._x11.XCloseDisplay(self._dpy)
            except Exception:
                pass
            self._dpy = None


class WasdTeleop(Node):
    # Crisp adaptive deadman windows:
    # - Short single tap moves 0.15s (~18cm) and stops dead immediately (zero coasting tail).
    # - Once OS auto-repeat (~30ms interval) starts, hold window tightens to 0.068s so
    #   releasing a held key stops the robot dead in ~38..68ms (<4cm)!
    TAP_HOLD_S = 0.15
    REPEAT_HOLD_S = 0.068
    REPEAT_DETECT_GAP_S = 0.12

    def __init__(self):
        super().__init__("sim_wasd_teleop")
        self.vel_pub = self.create_publisher(Twist, "/sim/cmd_vel_operator", 20)
        self.gimbal_pub = self.create_publisher(Vector3, "/sim/gimbal_manual_cmd", 10)
        self.ctrl_pub = self.create_publisher(String, "/sim/control_cmd", 10)
        self.create_subscription(String, "/sim/status", self._status_cb, 10)

        self.linear_speed = 1.2
        self.angular_speed = 2.0
        self.follow_gimbal = True
        self.spin_enabled = False
        self.auto_aim = True
        self.auto_fire = True
        self.scan_idle = False
        self.status = {}

        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.t_vx = 0.0
        self.t_vy = 0.0
        self.t_wz = 0.0
        self.t_fire = 0.0
        self._last_key_at = {}
        self._x11 = X11KeyPoller()
        self._x11_tracked = set()
        self._zero_burst_left = 0

    def _status_cb(self, msg: String):
        try:
            data = json.loads(msg.data)
            self.status = data
            self.auto_aim = bool(data.get("auto_aim", self.auto_aim))
            self.auto_fire = bool(data.get("auto_fire", self.auto_fire))
            self.scan_idle = bool(data.get("scan", self.scan_idle))
            self.follow_gimbal = bool(data.get("follow", self.follow_gimbal))
            self.spin_enabled = bool(data.get("spin", self.spin_enabled))
        except Exception:
            pass

    def _send_ctrl(self, payload: dict):
        m = String()
        m.data = json.dumps(payload)
        self.ctrl_pub.publish(m)

    def stop_now(self):
        self.vx = self.vy = self.wz = 0.0
        self.t_vx = self.t_vy = self.t_wz = 0.0
        self._x11_tracked.clear()
        self.spin_enabled = False
        self.vel_pub.publish(Twist())
        self._send_ctrl({"stop_chassis": True})

    def send_gimbal_nudge(self, yaw_rate: float, pitch_rate: float):
        self.gimbal_pub.publish(Vector3(x=float(yaw_rate), y=float(pitch_rate), z=0.0))

    def _hold_deadline(self, key_char: str, now: float) -> float:
        prev = self._last_key_at.get(key_char, 0.0)
        self._last_key_at[key_char] = now
        if (now - prev) < self.REPEAT_DETECT_GAP_S:
            return now + self.REPEAT_HOLD_S
        return now + self.TAP_HOLD_S

    def handle_key(self, ch: str) -> bool:
        now = time.monotonic()
        c = ch.lower()
        if ch in ("\x03", "\x1b"):
            return False

        x11_down = self._x11.down_set()
        if c in ("w", "s", "a", "d", "q", "e") and c in x11_down:
            self._x11_tracked.add(c)

        if c == "w":
            self._x11_tracked.discard("s")
            self.vx = +self.linear_speed
            self.t_vx = self._hold_deadline("w", now)
        elif c == "s":
            self._x11_tracked.discard("w")
            self.vx = -self.linear_speed
            self.t_vx = self._hold_deadline("s", now)
        elif c == "a":
            self._x11_tracked.discard("d")
            self.vy = +self.linear_speed
            self.t_vy = self._hold_deadline("a", now)
        elif c == "d":
            self._x11_tracked.discard("a")
            self.vy = -self.linear_speed
            self.t_vy = self._hold_deadline("d", now)
        elif c == "q":
            self._x11_tracked.discard("e")
            self.wz = +self.angular_speed
            self.t_wz = self._hold_deadline("q", now)
        elif c == "e":
            self._x11_tracked.discard("q")
            self.wz = -self.angular_speed
            self.t_wz = self._hold_deadline("e", now)
        elif c in (" ", "x"):
            self.stop_now()
        elif c == "h":
            self.follow_gimbal = not self.follow_gimbal
            self._send_ctrl({"follow_gimbal": self.follow_gimbal})
        elif c == "t":
            self.spin_enabled = not self.spin_enabled
            self._send_ctrl({"spin": self.spin_enabled})
        elif c in ("r", "+", "="):
            self.linear_speed = min(3.0, round(self.linear_speed + 0.2, 2))
            self.angular_speed = min(4.0, round(self.angular_speed + 0.2, 2))
        elif c in ("f", "-"):
            self.linear_speed = max(0.2, round(self.linear_speed - 0.2, 2))
            self.angular_speed = max(0.4, round(self.angular_speed - 0.2, 2))
        elif c == "j":
            self.send_gimbal_nudge(+1.8, 0.0)
        elif c == "l":
            self.send_gimbal_nudge(-1.8, 0.0)
        elif c == "i":
            self.send_gimbal_nudge(0.0, -0.9)
        elif c == "k":
            self.send_gimbal_nudge(0.0, +0.9)
        elif c == "0":
            self._send_ctrl({"preset": "home"})
        elif c == "1":
            self._send_ctrl({"preset": "static_3"})
        elif c == "2":
            self._send_ctrl({"preset": "spinner_7"})
        elif c == "3":
            self._send_ctrl({"preset": "mover_1"})
        elif c in ("b", "\r", "\n"):
            self.t_fire = self._hold_deadline("b", now)
            self._send_ctrl({"manual_fire": True})
        elif c == "v":
            self.auto_aim = not self.auto_aim
            self._send_ctrl({"auto_aim": self.auto_aim})
        elif c == "g":
            self.auto_fire = not self.auto_fire
            self._send_ctrl({"auto_fire": self.auto_fire})
        elif c == "n":
            self.scan_idle = not self.scan_idle
            self._send_ctrl({"scan_when_idle": self.scan_idle})
        elif c == "c":
            self._send_ctrl({"reset_stats": True})
        return True

    def step_publish(self):
        now = time.monotonic()
        if self._x11_tracked:
            x11_down = self._x11.down_set()
            released = self._x11_tracked - x11_down
            for rk in released:
                self._x11_tracked.discard(rk)
                if rk in ("w", "s"):
                    self.t_vx = 0.0
                elif rk in ("a", "d"):
                    self.t_vy = 0.0
                elif rk in ("q", "e"):
                    self.t_wz = 0.0
            for hk in tuple(self._x11_tracked):
                if hk == "w":
                    self.vx, self.t_vx = +self.linear_speed, now + 0.05
                elif hk == "s":
                    self.vx, self.t_vx = -self.linear_speed, now + 0.05
                elif hk == "a":
                    self.vy, self.t_vy = +self.linear_speed, now + 0.05
                elif hk == "d":
                    self.vy, self.t_vy = -self.linear_speed, now + 0.05
                elif hk == "q":
                    self.wz, self.t_wz = +self.angular_speed, now + 0.05
                elif hk == "e":
                    self.wz, self.t_wz = -self.angular_speed, now + 0.05

        vx = self.vx if now < self.t_vx else 0.0
        vy = self.vy if now < self.t_vy else 0.0
        wz = self.wz if now < self.t_wz else 0.0

        moving = (abs(vx) > 1e-4 or abs(vy) > 1e-4 or abs(wz) > 1e-4)
        if moving:
            self._zero_burst_left = 4
            tw = Twist()
            tw.linear.x = float(vx)
            tw.linear.y = float(vy)
            tw.angular.z = float(wz)
            self.vel_pub.publish(tw)
        elif self._zero_burst_left > 0:
            # Immediate zero-velocity stop burst on key release so preview window teleop never conflicts
            self._zero_burst_left -= 1
            self.vel_pub.publish(Twist())

        if now < self.t_fire:
            self._send_ctrl({"manual_fire": True})
        return vx, vy, wz

    def format_hud(self, vx: float, vy: float, wz: float) -> str:
        st = self.status
        aim_s = "ON " if self.auto_aim else "OFF"
        fire_s = "ON " if self.auto_fire else "OFF"
        fol_s = "ON " if self.follow_gimbal else "OFF"
        spin_s = "ON " if self.spin_enabled else "OFF"
        shots = int(st.get("shots", 0))
        hits = int(st.get("hits", 0))
        misses = int(st.get("misses", max(0, shots - hits)))
        rate = (100.0 * hits / shots) if shots > 0 else 0.0
        bt = st.get("by_target", {})
        h3 = int(bt.get("static_3", 0))
        h7 = int(bt.get("spinner_7", 0))
        h1 = int(bt.get("mover_1", 0))
        if st.get("tracking"):
            lock_txt = f"锁敌 {st.get('dist', 0):.2f}m 误差({st.get('yaw_err', 0):+.1f}°,{st.get('pitch_err', 0):+.1f}°)"
        else:
            lock_txt = "未锁敌"
        shoot_txt = "开火中!" if st.get("firing") else "待命"
        yaw_d = float(st.get("yaw_deg", 0.0))
        cyaw_d = float(st.get("chassis_yaw_deg", 0.0))
        return (
            f"\r[自瞄:{aim_s}|开火:{fire_s}|底盘跟云台(H):{fol_s}|小陀螺(T):{spin_s}] "
            f"速度:{self.linear_speed:.1f} ({vx:+.1f},{vy:+.1f}) | "
            f"云台:{yaw_d:+.0f}° 底盘:{cyaw_d:+.0f}° | {lock_txt} [{shoot_txt}] | "
            f"弹:{shots} 绿中:{hits} 红失:{misses} ({rate:.0f}% 静3:{h3} 陀7:{h7} 移1:{h1})   "
        )

    def close_x11(self):
        self._x11.close()


def main():
    if not sys.stdin.isatty():
        print("请在交互式终端（如 VS Code 终端）中运行 sim_wasd_teleop.py。", file=sys.stderr)
        sys.exit(1)

    rclpy.init()
    node = WasdTeleop()
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    print(HELP_BANNER)
    print("等待 Gazebo 与仿真控制器上线中（约 5~8 秒，上线后下方状态栏自动刷新）...\n")
    try:
        tty.setraw(fd)
        last_print = 0.0
        while rclpy.ok():
            while select.select([sys.stdin], [], [], 0.0)[0]:
                ch = sys.stdin.read(1)
                if ch == "\x1b":
                    # Distinguish arrow keys (\x1b[A/B/C/D) from bare Esc
                    if select.select([sys.stdin], [], [], 0.015)[0]:
                        seq = sys.stdin.read(1)
                        if seq == "[" and select.select([sys.stdin], [], [], 0.015)[0]:
                            code = sys.stdin.read(1)
                            arrow_map = {"A": "i", "B": "k", "C": "l", "D": "j"}
                            if code in arrow_map:
                                node.handle_key(arrow_map[code])
                        continue
                    return
                if not node.handle_key(ch):
                    return
            rclpy.spin_once(node, timeout_sec=0.01)
            vx, vy, wz = node.step_publish()
            now = time.monotonic()
            if now - last_print >= 0.10:
                last_print = now
                sys.stdout.write(node.format_hud(vx, vy, wz))
                sys.stdout.flush()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        sys.stdout.write("\r\n已停止底盘并退出控制台。\n")
        sys.stdout.flush()
        try:
            node.stop_now()
            time.sleep(0.04)
        except Exception:
            pass
        node.close_x11()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
