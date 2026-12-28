#!/usr/bin/env python3
"""Display a ROS image at 720p, preferring a compressed publisher when available."""

import argparse
from collections import deque
import ctypes
import json
import math
import os
import sys
import threading
import time

# In simulation HUD mode (--sim-hud), use X11/XWayland backend for the OpenCV preview
# window so libX11 XQueryKeymap provides 0ms hardware key-release braking and W+A chords.
if '--sim-hud' in sys.argv and os.environ.get('DISPLAY'):
    os.environ.setdefault('GDK_BACKEND', 'x11')

import cv2
import numpy as np
from cv_bridge import CvBridge
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Twist, Vector3
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String


class PreviewFPS:
    """One-second rate of new frames submitted to the viewer, using monotonic time."""

    def __init__(self):
        self.started = None
        self.frames = deque()

    def record(self, now):
        if self.started is None:
            self.started = now
        self.frames.append(now)
        self._expire(now)

    def _expire(self, now):
        while self.frames and self.frames[0] <= now - 1.0:
            self.frames.popleft()

    def value(self, now):
        self._expire(now)
        if self.started is None or now <= self.started:
            return 0.0
        elapsed = now - self.started
        # The first frame establishes the clock; it is not a completed interval.
        if elapsed < 1.0:
            return max(0, len(self.frames) - 1) / elapsed
        return float(len(self.frames))


class PreviewFrameSlot:
    """One pending image, ordered by integer ROS stamp within a preview epoch.

    Zero stamps have no ordering information and pass in arrival order. A transport
    change or disjoint nonempty graph publisher-GID set begins a new epoch. Within
    an epoch, equal/older positive stamps are rejected before replacing the slot.

    A >=1 s backward jump also starts an epoch immediately. Smaller clock resets
    recover once no positive stamp has been accepted for 1 s (monotonic time).
    These are metadata-only recovery bounds, never a delay for normal frames.
    An old packet at either boundary is indistinguishable from a clock reset;
    ordering is therefore guaranteed within an epoch, not across these resets.
    """

    BACKWARD_JUMP_NS = 1_000_000_000
    RESET_AFTER_SECONDS = 1.0

    def __init__(self):
        self.ready = threading.Event()
        self._lock = threading.Lock()
        self._pending = None
        self._endpoint = None
        self._publisher_gids = frozenset()
        self._newest_stamp_ns = None
        self._last_positive_at = None

    def set_context(self, endpoint, publisher_gids):
        """Use the graph's whole publisher set, never individual packet GIDs."""
        publisher_gids = frozenset(publisher_gids)
        with self._lock:
            changed = endpoint != self._endpoint
            restarted = (publisher_gids and self._publisher_gids and
                         publisher_gids.isdisjoint(self._publisher_gids))
            if changed or restarted:
                self._pending = None
                self.ready.clear()
                self._newest_stamp_ns = None
                self._last_positive_at = None
            if changed or publisher_gids:
                # Keep the last nonempty set through temporary graph absence.
                self._publisher_gids = publisher_gids
            self._endpoint = endpoint

    def offer(self, message, endpoint, now=None):
        """Accept immediately or discard; retain at most one undecoded image."""
        if now is None:
            now = time.monotonic()
        stamp = message.header.stamp
        stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        with self._lock:
            if endpoint != self._endpoint:
                return False
            if stamp_ns > 0:
                if self._newest_stamp_ns is not None and stamp_ns <= self._newest_stamp_ns:
                    jumped_back = self._newest_stamp_ns - stamp_ns >= self.BACKWARD_JUMP_NS
                    epoch_stalled = now - self._last_positive_at >= self.RESET_AFTER_SECONDS
                    if not (jumped_back or epoch_stalled):
                        return False
                self._newest_stamp_ns = stamp_ns
                self._last_positive_at = now
            self._pending = (message, endpoint)
            self.ready.set()
            return True

    def take(self):
        with self._lock:
            pending = self._pending
            self._pending = None
            self.ready.clear()
            return pending


def draw_preview_fps(preview, fps):
    """Draw in display coordinates, including when the decoded array is read-only."""
    if not preview.flags.writeable:
        preview = preview.copy()
    right = preview.shape[1] - 12
    left = right - 190
    cv2.rectangle(preview, (left - 8, 8), (right, 46), (0, 0, 0), -1)
    cv2.putText(preview, f'FPS: {fps:.1f}', (left, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return preview


def draw_sim_hud(preview, content_box, sim_status):
    """Overlay ballistic trajectories (yellow in flight, green hit, red miss) & impact markers."""
    if not sim_status:
        return preview
    if not preview.flags.writeable:
        preview = preview.copy()
    cw, ch, left, top = content_box
    pw, ph = preview.shape[1], preview.shape[0]
    # armor_detector letterboxes 4:3 camera images inside 1280x720; recover exact active image rect
    src_w = float(sim_status.get('cam_w', 0) or 0)
    src_h = float(sim_status.get('cam_h', 0) or 0)
    if src_w > 0 and src_h > 0:
        s_fit = min(cw / src_w, ch / src_h)
        iw = max(1, round(src_w * s_fit))
        ih = max(1, round(src_h * s_fit))
        left = left + (cw - iw) // 2
        top = top + (ch - ih) // 2
        cw, ch = iw, ih

    def _to_pts(uv_list):
        pts = []
        for uv in uv_list:
            px = int(round(left + uv[0] * cw))
            py = int(round(top + uv[1] * ch))
            pts.append([px, py])
        return np.asarray(pts, dtype=np.int32)

    # 1) Completed shot ballistic trajectories (GREEN = hit armor, RED = miss)
    for item in sim_status.get('shot_trails_uv', ()):
        is_hit, rem, uv_list = bool(item[0]), float(item[1]), item[2]
        if len(uv_list) < 2:
            continue
        pts = _to_pts(uv_list)
        scale = 0.35 + 0.65 * max(0.0, min(1.0, rem))
        if is_hit:
            col = (int(40 * scale), int(255 * scale), int(70 * scale))
        else:
            col = (int(20 * scale), int(30 * scale), int(255 * scale))
        cv2.polylines(preview, [pts], False, col, 2, cv2.LINE_AA)

    # 2) Active flying bullet ballistic trajectories + glowing yellow bullet heads
    for uv_list in sim_status.get('active_trails_uv', ()):
        if len(uv_list) >= 2:
            pts = _to_pts(uv_list)
            cv2.polylines(preview, [pts], False, (0, 235, 255), 2, cv2.LINE_AA)

    for uv in sim_status.get('bullets_uv', ()):
        px = int(round(left + uv[0] * cw))
        py = int(round(top + uv[1] * ch))
        if 0 <= px < pw and 0 <= py < ph:
            cv2.circle(preview, (px, py), 5, (0, 240, 255), -1, cv2.LINE_AA)
            cv2.circle(preview, (px, py), 7, (0, 150, 255), 1, cv2.LINE_AA)

    # 3) Persistent impact markers (vivid GREEN bullseye = armor hit, vivid RED bullseye+X = miss)
    impacts = sim_status.get('impacts_uv', ())
    newest_hit_idx = -1
    newest_miss_idx = -1
    for i, item in enumerate(impacts):
        if bool(item[2]):
            newest_hit_idx = i
        else:
            newest_miss_idx = i

    for i, item in enumerate(impacts):
        u_n, v_n, is_hit, rem = item[0], item[1], bool(item[2]), float(item[3])
        px = int(round(left + u_n * cw))
        py = int(round(top + v_n * ch))
        if not (0 <= px < pw and 0 <= py < ph):
            continue
        is_newest = (i == newest_hit_idx) or (i == newest_miss_idx)
        r_out = int(round(7 + 4 * rem))
        if is_hit:
            # Bright GREEN bullseye: crisp crosshair on newest hit, compact dot on older hits
            if is_newest:
                cv2.circle(preview, (px, py), r_out, (35, 255, 55), 2, cv2.LINE_AA)
                cv2.circle(preview, (px, py), 3, (0, 255, 130), -1, cv2.LINE_AA)
                cv2.line(preview, (px - r_out - 4, py), (px - 4, py), (35, 255, 55), 2, cv2.LINE_AA)
                cv2.line(preview, (px + 4, py), (px + r_out + 4, py), (35, 255, 55), 2, cv2.LINE_AA)
                cv2.line(preview, (px, py - r_out - 4), (px, py - 4), (35, 255, 55), 2, cv2.LINE_AA)
                cv2.line(preview, (px, py + 4), (px, py + r_out + 4), (35, 255, 55), 2, cv2.LINE_AA)
                if len(item) >= 7:
                    lbl = f'HIT ({item[5]:+.1f},{item[6]:+.1f})cm'
                    lx = min(pw - 180, px + r_out + 6)
                    ly = max(100, py - 6)
                    cv2.putText(preview, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(preview, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (50, 255, 80), 1, cv2.LINE_AA)
            else:
                cv2.circle(preview, (px, py), 3, (35, 255, 55), 1, cv2.LINE_AA)
                cv2.circle(preview, (px, py), 2, (0, 255, 130), -1, cv2.LINE_AA)
        else:
            # Pure vivid RED impact ring + bold X + solid red center dot
            d = int(round(6 + 4 * rem))
            if is_newest:
                cv2.circle(preview, (px, py), d + 2, (15, 20, 255), 2, cv2.LINE_AA)
                cv2.line(preview, (px - d, py - d), (px + d, py + d), (20, 25, 255), 2, cv2.LINE_AA)
                cv2.line(preview, (px - d, py + d), (px + d, py - d), (20, 25, 255), 2, cv2.LINE_AA)
                cv2.circle(preview, (px, py), 3, (40, 40, 255), -1, cv2.LINE_AA)
                kind_s = str(item[4]).upper() if len(item) >= 5 else 'MISS'
                lbl = f'MISS({kind_s})'
                lx = min(pw - 150, px + d + 6)
                ly = max(100, py - 6)
                cv2.putText(preview, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(preview, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (40, 45, 255), 1, cv2.LINE_AA)
            else:
                cv2.line(preview, (px - 4, py - 4), (px + 4, py + 4), (20, 25, 255), 1, cv2.LINE_AA)
                cv2.line(preview, (px - 4, py + 4), (px + 4, py - 4), (20, 25, 255), 1, cv2.LINE_AA)
                cv2.circle(preview, (px, py), 2, (30, 30, 255), -1, cv2.LINE_AA)

    # 4) Top-left HUD bar (cleanly below detector's "Result age" line, zero overlap)
    shots = int(sim_status.get('shots', 0))
    hits = int(sim_status.get('hits', 0))
    misses = int(sim_status.get('misses', max(0, shots - hits)))
    rate = (100.0 * hits / shots) if shots > 0 else 0.0
    aim_s = 'ON' if sim_status.get('auto_aim', True) else 'OFF'
    fire_s = 'FIRE' if sim_status.get('firing', False) else 'IDLE'
    mode_s = 'GYRO' if sim_status.get('spin', False) else ('FOLLOW' if sim_status.get('follow', True) else 'FREE')
    off_s = sim_status.get('last_offset', '')
    hud1 = f'SIM AIM:{aim_s} [{fire_s}] {mode_s}  HIT:{hits} MISS:{misses} ({rate:.0f}%)'
    if off_s:
        hud1 += f'  Last:{off_s}'
    (tw, _), _ = cv2.getTextSize(hud1, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    hud_x = max(8, left + 8)
    cv2.rectangle(preview, (hud_x, 54), (min(pw - 8, hud_x + 14 + tw), 84), (0, 0, 0), -1)
    color = (40, 255, 80) if sim_status.get('firing', False) else (220, 240, 255)
    cv2.putText(preview, hud1, (hud_x + 6, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)
    return preview


def fit_preview(image):
    """Fit decoded pixels inside 1280x720 without changing their aspect ratio."""
    height, width = image.shape[:2]
    scale = min(1280 / width, 720 / height)
    content_width = max(1, min(1280, round(width * scale)))
    content_height = max(1, min(720, round(height * scale)))
    left, top = (1280 - content_width) // 2, (720 - content_height) // 2
    if (width, height) == (1280, 720):
        return image, (content_width, content_height, left, top)
    resized = cv2.resize(image, (content_width, content_height),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    preview = np.zeros((720, 1280, 3), dtype=np.uint8)
    preview[top:top + content_height, left:left + content_width] = resized
    return preview, (content_width, content_height, left, top)


def window_is_open(title):
    try:
        visible = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE)
        if visible >= 0:
            return visible > 0
        # OpenCV 4.5 GTK returns -1 for unsupported visibility queries.
        # AUTOSIZE is supported there: 0 is a normal window, -1 is a missing window.
        return cv2.getWindowProperty(title, cv2.WND_PROP_AUTOSIZE) >= 0
    except cv2.error:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('topic', nargs='?', default='/image_raw')
    parser.add_argument('--check', action='store_true', help='Decode one frame without opening a window')
    parser.add_argument('--timeout', type=float, default=10.0, help='Seconds to wait for the first image')
    parser.add_argument('--transport', choices=('auto', 'raw', 'compressed'), default='auto',
                        help='Prefer an available compressed publisher (default), or force a transport')
    parser.add_argument('--sim-hud', action='store_true',
                        help='Overlay Gazebo simulation bullet trajectories & impact bullseyes from /sim/status')
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be a positive finite number')
    topic = args.topic.rstrip('/')
    direct_compressed = topic.endswith('/compressed')
    if direct_compressed and args.transport == 'raw':
        parser.error('--transport raw requires a topic without the /compressed suffix')
    compressed_topic = topic if direct_compressed else topic + '/compressed'
    auto_transport = args.transport == 'auto' and not direct_compressed
    # Small preview operations suffer from OpenCV's default worker-pool overhead.
    cv2.setNumThreads(1)
    rclpy.init()
    node = rclpy.create_node('direct_image_viewer')
    bridge = CvBridge()
    frame_slot = PreviewFrameSlot()
    receiver_error = []
    subscription = None
    selection = None
    window_open = False
    close_hint = '(WASD/QE/1-3/B/V/G control, Esc to close)' if args.sim_hud else '(Q / Esc to close)'
    title = 'ROS image: ' + args.topic + ' ' + close_hint
    qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                     reliability=ReliabilityPolicy.BEST_EFFORT,
                     durability=DurabilityPolicy.VOLATILE)

    def select_transport():
        nonlocal subscription, selection
        if auto_transport:
            compressed_publishers = node.get_publishers_info_by_topic(compressed_topic)
            raw_publishers = node.get_publishers_info_by_topic(topic)
            if any(info.topic_type == 'sensor_msgs/msg/CompressedImage'
                   for info in compressed_publishers):
                endpoint = (compressed_topic, 'compressed')
            elif any(info.topic_type == 'sensor_msgs/msg/Image' for info in raw_publishers):
                endpoint = (topic, 'raw')
            else:
                return
        else:
            endpoint = ((compressed_topic, 'compressed') if direct_compressed or
                        args.transport == 'compressed' else (topic, 'raw'))
            if endpoint[1] == 'compressed':
                compressed_publishers = node.get_publishers_info_by_topic(endpoint[0])
            else:
                raw_publishers = node.get_publishers_info_by_topic(endpoint[0])
        message_type_name = ('sensor_msgs/msg/CompressedImage' if endpoint[1] == 'compressed'
                             else 'sensor_msgs/msg/Image')
        publishers = compressed_publishers if endpoint[1] == 'compressed' else raw_publishers
        publisher_gids = {bytes(info.endpoint_gid) for info in publishers
                          if info.topic_type == message_type_name and any(info.endpoint_gid)}
        frame_slot.set_context(endpoint, publisher_gids)
        if endpoint == selection:
            return
        # Graph polling and callbacks share one executor. Destroy before creating
        # the replacement so auto never keeps both large streams subscribed.
        if subscription is not None:
            node.destroy_subscription(subscription)
        selection = endpoint

        def on_image(message):
            # Reject late/duplicate stamps before decode or pending-slot overwrite.
            # Decoding and all GUI work stay on the main thread.
            frame_slot.offer(message, endpoint)

        message_type = CompressedImage if endpoint[1] == 'compressed' else Image
        subscription = node.create_subscription(message_type, endpoint[0], on_image, qos)
        node.get_logger().info(f'Subscribed to {endpoint[0]} ({endpoint[1]})')

    select_transport()
    # Forced transports also observe publisher restarts; no extra image subscription.
    discovery_timer = node.create_timer(0.1, select_transport)

    sim_status_lock = threading.Lock()
    sim_status_box = [None]
    sim_vel_pub = None
    sim_gim_pub = None
    sim_ctrl_pub = None
    sim_keys = {
        'vx': 0.0, 'vy': 0.0, 'wz': 0.0,
        'tvx': 0.0, 'tvy': 0.0, 'twz': 0.0,
        'zleft': 0, 'spd': 1.2, 'ang_spd': 2.0,
        'held': set(), 'last_at': {},
    }
    sim_x11 = {'lib': None, 'dpy': None, 'buf': (ctypes.c_char * 32)(), 'codes': {}}
    if args.sim_hud:
        def _on_sim_status(msg):
            try:
                data = json.loads(msg.data)
            except Exception:
                return
            with sim_status_lock:
                sim_status_box[0] = data
        node.create_subscription(String, '/sim/status', _on_sim_status, 10)
        sim_vel_pub = node.create_publisher(Twist, '/sim/cmd_vel_operator', 20)
        sim_gim_pub = node.create_publisher(Vector3, '/sim/gimbal_manual_cmd', 10)
        sim_ctrl_pub = node.create_publisher(String, '/sim/control_cmd', 10)
        if os.environ.get('DISPLAY'):
            try:
                x11 = ctypes.CDLL('libX11.so.6')
                x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
                x11.XOpenDisplay.restype = ctypes.c_void_p
                x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
                x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
                x11.XKeysymToKeycode.restype = ctypes.c_ubyte
                x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char * 32]
                dpy = x11.XOpenDisplay(None)
                if dpy:
                    for ch_k in ('w', 'a', 's', 'd', 'q', 'e', 'b'):
                        kc = int(x11.XKeysymToKeycode(dpy, ord(ch_k)))
                        if kc > 0:
                            sim_x11['codes'][ch_k] = kc
                    sim_x11['lib'] = x11
                    sim_x11['dpy'] = dpy
            except Exception:
                pass

    def _sim_x11_down():
        dpy = sim_x11['dpy']
        if not dpy:
            return frozenset()
        sim_x11['lib'].XQueryKeymap(dpy, sim_x11['buf'])
        raw = bytes(sim_x11['buf'])
        return frozenset(k for k, kc in sim_x11['codes'].items() if raw[kc >> 3] & (1 << (kc & 7)))
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def receive_images():
        try:
            executor.spin()
        except ExternalShutdownException:
            pass
        except Exception as error:
            receiver_error.append(error)
            frame_slot.ready.set()

    receiver = threading.Thread(target=receive_images, name='image-receiver', daemon=True)
    receiver.start()
    node.get_logger().info('Waiting for ' + args.topic)
    deadline = time.monotonic() + args.timeout
    decoded_any = False
    last_conversion_error = float('-inf')
    fps_counter = PreviewFPS()
    display_preview = None
    display_content_box = (1280, 720, 0, 0)
    displayed_fps = 0.0
    last_fps_update = float('-inf')
    try:
        while rclpy.ok():
            new_display_frame = False
            frame_slot.ready.wait(timeout=0.01)
            received = frame_slot.take()
            if receiver_error:
                raise RuntimeError('Image receiver failed') from receiver_error[0]
            if received is not None:
                message, endpoint = received
                try:
                    if endpoint[1] == 'compressed':
                        encoded = np.frombuffer(message.data, dtype=np.uint8)
                        # Only JPEG and PNG are valid for the requested transport.
                        signature = bytes(encoded[:8])
                        if not (signature.startswith(b'\xff\xd8') or
                                signature == b'\x89PNG\r\n\x1a\n'):
                            raise ValueError('Expected a JPEG or PNG packet')
                        latest = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                        if latest is None or latest.size == 0:
                            raise ValueError('JPEG/PNG decoding produced no pixels')
                        encoding = message.format
                    else:
                        encoding = message.encoding
                        if encoding == 'bgr8' and message.step == message.width * 3:
                            latest = np.frombuffer(message.data, dtype=np.uint8).reshape(
                                (message.height, message.width, 3))
                        elif encoding == 'rgb8' and message.step == message.width * 3:
                            rgb = np.frombuffer(message.data, dtype=np.uint8).reshape(
                                (message.height, message.width, 3))
                            latest = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        else:
                            latest = bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
                    if latest.ndim != 3 or latest.shape[2] != 3 or not latest.size:
                        raise ValueError('Decoded image is not a nonempty BGR image')
                    preview, (width, height, left, top) = fit_preview(latest)
                except Exception as error:
                    if time.monotonic() - last_conversion_error >= 1:
                        node.get_logger().error(f'Image conversion failed: {error}')
                        last_conversion_error = time.monotonic()
                else:
                    decoded_any = True
                    dimensions = (f'source={latest.shape[1]}x{latest.shape[0]}, '
                                  f'preview={preview.shape[1]}x{preview.shape[0]}, '
                                  f'content={width}x{height} offset={left},{top}')
                    if args.check:
                        print(f'OK: {endpoint[0]}, {dimensions}, '
                              f'{encoding} -> BGR, shape={preview.shape}')
                        return
                    if not window_open:
                        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(title, 1280, 720)
                        window_open = True
                        node.get_logger().info(
                            f'Displaying {endpoint[0]}: {dimensions}; '
                            'press Q / Esc or close the window to exit')
                    display_preview = preview
                    display_content_box = (width, height, left, top)
                    fps_counter.record(time.monotonic())
                    new_display_frame = True
            if window_open:
                now = time.monotonic()
                refresh_fps = now - last_fps_update >= 0.25
                if refresh_fps:
                    displayed_fps = fps_counter.value(now)
                    last_fps_update = now
                if new_display_frame or refresh_fps:
                    frame_to_show = display_preview.copy() if args.sim_hud else display_preview
                    if args.sim_hud:
                        with sim_status_lock:
                            cur_sim = sim_status_box[0]
                        frame_to_show = draw_sim_hud(frame_to_show, display_content_box, cur_sim)
                    frame_to_show = draw_preview_fps(frame_to_show, displayed_fps)
                    cv2.imshow(title, frame_to_show)
                key_raw = cv2.waitKey(1)
                key = key_raw & 0xFF
                if args.sim_hud:
                    if key == 27:
                        break
                    t_now = time.monotonic()
                    x11_down = _sim_x11_down()
                    if key != 255:
                        ch = chr(key).lower() if 32 <= key <= 126 else ''
                        prev_t = sim_keys['last_at'].get(ch, 0.0)
                        sim_keys['last_at'][ch] = t_now
                        hold = 0.068 if (t_now - prev_t) < 0.12 else 0.12
                        spd = sim_keys['spd']
                        aspd = sim_keys['ang_spd']
                        if ch in ('w', 's', 'a', 'd', 'q', 'e', 'b') and ch in x11_down:
                            sim_keys['held'].add(ch)
                        if ch == 'w':
                            sim_keys['held'].discard('s')
                            sim_keys['vx'], sim_keys['tvx'] = +spd, t_now + hold
                        elif ch == 's':
                            sim_keys['held'].discard('w')
                            sim_keys['vx'], sim_keys['tvx'] = -spd, t_now + hold
                        elif ch == 'a':
                            sim_keys['held'].discard('d')
                            sim_keys['vy'], sim_keys['tvy'] = +spd, t_now + hold
                        elif ch == 'd':
                            sim_keys['held'].discard('a')
                            sim_keys['vy'], sim_keys['tvy'] = -spd, t_now + hold
                        elif ch == 'q':
                            sim_keys['held'].discard('e')
                            sim_keys['wz'], sim_keys['twz'] = +aspd, t_now + hold
                        elif ch == 'e':
                            sim_keys['held'].discard('q')
                            sim_keys['wz'], sim_keys['twz'] = -aspd, t_now + hold
                        elif ch in (' ', 'x'):
                            sim_keys['held'].clear()
                            sim_keys['tvx'] = sim_keys['tvy'] = sim_keys['twz'] = 0.0
                            sim_vel_pub.publish(Twist())
                            sim_ctrl_pub.publish(String(data='{"stop_chassis":true}'))
                        elif ch in ('r', '+', '='):
                            sim_keys['spd'] = min(3.0, round(spd + 0.2, 2))
                        elif ch in ('f', '-'):
                            sim_keys['spd'] = max(0.2, round(spd - 0.2, 2))
                        elif ch == 'j' or key_raw in (81, 65361):
                            sim_gim_pub.publish(Vector3(x=1.8, y=0.0, z=0.0))
                        elif ch == 'l' or key_raw in (83, 65363):
                            sim_gim_pub.publish(Vector3(x=-1.8, y=0.0, z=0.0))
                        elif ch == 'i' or key_raw in (82, 65362):
                            sim_gim_pub.publish(Vector3(x=0.0, y=-0.9, z=0.0))
                        elif ch == 'k' or key_raw in (84, 65364):
                            sim_gim_pub.publish(Vector3(x=0.0, y=0.9, z=0.0))
                        elif ch == '0':
                            sim_ctrl_pub.publish(String(data='{"preset":"home"}'))
                        elif ch == '1':
                            sim_ctrl_pub.publish(String(data='{"preset":"static_3"}'))
                        elif ch == '2':
                            sim_ctrl_pub.publish(String(data='{"preset":"spinner_7"}'))
                        elif ch == '3':
                            sim_ctrl_pub.publish(String(data='{"preset":"mover_1"}'))
                        elif ch == 'b' or key in (10, 13):
                            sim_ctrl_pub.publish(String(data='{"manual_fire":true}'))
                        elif ch in ('v', 'g', 'n', 'c', 't', 'h'):
                            with sim_status_lock:
                                cur = sim_status_box[0] or {}
                            if ch == 'v':
                                sim_ctrl_pub.publish(String(data=json.dumps({'auto_aim': not cur.get('auto_aim', True)})))
                            elif ch == 'g':
                                sim_ctrl_pub.publish(String(data=json.dumps({'auto_fire': not cur.get('auto_fire', True)})))
                            elif ch == 'n':
                                sim_ctrl_pub.publish(String(data=json.dumps({'scan_when_idle': not cur.get('scan', False)})))
                            elif ch == 't':
                                sim_ctrl_pub.publish(String(data=json.dumps({'spin': not cur.get('spin', False)})))
                            elif ch == 'h':
                                sim_ctrl_pub.publish(String(data=json.dumps({'follow_gimbal': not cur.get('follow', True)})))
                            elif ch == 'c':
                                sim_ctrl_pub.publish(String(data='{"reset_stats":true}'))

                    # 0ms hardware key-release detection via XQueryKeymap + multi-key W+A chord support
                    if sim_keys['held']:
                        released = sim_keys['held'] - x11_down
                        for rk in released:
                            sim_keys['held'].discard(rk)
                            if rk in ('w', 's'):
                                sim_keys['tvx'] = 0.0
                            elif rk in ('a', 'd'):
                                sim_keys['tvy'] = 0.0
                            elif rk in ('q', 'e'):
                                sim_keys['twz'] = 0.0
                        spd = sim_keys['spd']
                        aspd = sim_keys['ang_spd']
                        for hk in tuple(sim_keys['held']):
                            if hk == 'w':
                                sim_keys['vx'], sim_keys['tvx'] = +spd, t_now + 0.05
                            elif hk == 's':
                                sim_keys['vx'], sim_keys['tvx'] = -spd, t_now + 0.05
                            elif hk == 'a':
                                sim_keys['vy'], sim_keys['tvy'] = +spd, t_now + 0.05
                            elif hk == 'd':
                                sim_keys['vy'], sim_keys['tvy'] = -spd, t_now + 0.05
                            elif hk == 'q':
                                sim_keys['wz'], sim_keys['twz'] = +aspd, t_now + 0.05
                            elif hk == 'e':
                                sim_keys['wz'], sim_keys['twz'] = -aspd, t_now + 0.05
                            elif hk == 'b':
                                sim_ctrl_pub.publish(String(data='{"manual_fire":true}'))

                    vx = sim_keys['vx'] if t_now < sim_keys['tvx'] else 0.0
                    vy = sim_keys['vy'] if t_now < sim_keys['tvy'] else 0.0
                    wz = sim_keys['wz'] if t_now < sim_keys['twz'] else 0.0
                    if abs(vx) > 1e-4 or abs(vy) > 1e-4 or abs(wz) > 1e-4:
                        sim_keys['zleft'] = 4
                        tw = Twist()
                        tw.linear.x, tw.linear.y, tw.angular.z = float(vx), float(vy), float(wz)
                        sim_vel_pub.publish(tw)
                    elif sim_keys['zleft'] > 0:
                        sim_keys['zleft'] -= 1
                        sim_vel_pub.publish(Twist())
                elif key in (ord('q'), ord('Q'), 27):
                    break
                if not window_is_open(title):
                    break
            if not decoded_any and time.monotonic() >= deadline:
                raise RuntimeError(
                    f'No valid image received on {args.topic}; keep the camera launch running')
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # A signal may shut down rclpy while it is converting a received image.
        if rclpy.ok():
            raise
    finally:
        if window_open:
            cv2.destroyAllWindows()
        if sim_x11['dpy'] and sim_x11['lib']:
            try:
                sim_x11['lib'].XCloseDisplay(sim_x11['dpy'])
            except Exception:
                pass
        if discovery_timer is not None:
            node.destroy_timer(discovery_timer)
        executor.shutdown()
        receiver.join()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
