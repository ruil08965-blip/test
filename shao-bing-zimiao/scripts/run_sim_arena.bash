#!/usr/bin/env bash
# RMUL 2026 Pure High-FPS Auto-Aim Simulation One-Command Launcher
# Open 4-wall arena (no middle platforms, no navigation/LiDAR/RViz), 200Hz ODE, 640x480 @ 90Hz camera,
# 3D Gazebo GUI-only + 2D Preview ballistic trajectories & GREEN hit / RED miss impact markers.
set -e

WS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$WS"
source scripts/env_auto_aim.bash

GAZEBO_GUI="true"
ENEMY_COLOR="blue"
TARGET_TYPE="light_bar"
CAM_FPS="90.0"
CAM_WIDTH="640"
CAM_HEIGHT="480"
SCAN_IDLE="false"
SHOW_PREVIEW="true"
EXTRA_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --hd)
      CAM_WIDTH="1440"
      CAM_HEIGHT="1080"
      CAM_FPS="30.0"
      ;;
    --720)
      CAM_WIDTH="720"
      CAM_HEIGHT="540"
      CAM_FPS="75.0"
      ;;
    --no-gz-gui|--headless)
      GAZEBO_GUI="false"
      ;;
    --red)
      ENEMY_COLOR="red"
      ;;
    --blue)
      ENEMY_COLOR="blue"
      ;;
    --light-bar)
      TARGET_TYPE="light_bar"
      ;;
    --led-digit)
      TARGET_TYPE="led_digit"
      ;;
    --scan)
      SCAN_IDLE="true"
      ;;
    --no-preview)
      SHOW_PREVIEW="false"
      ;;
    *)
      EXTRA_ARGS+=("$arg")
      ;;
  esac
done

export SIM_BALLISTICS_UDP_PORT="${SIM_BALLISTICS_UDP_PORT:-17492}"

mkdir -p "$WS/log"
LOG_FILE="$WS/log/sim_arena_latest.log"
LPID=""
VPID=""

KILL_PAT='gzserver|gzclient|sim_arena_controller\.py|(^|/)lib/([^/]+/)?(component_container_mt|armor_solver_node|robot_state_publisher)( |$)|^python3 scripts/view_image\.py'

cleanup() {
  trap - EXIT INT TERM HUP
  echo ""
  echo "正在优雅关闭纯自瞄仿真场地、预览窗口与全部节点..."
  [ -n "$VPID" ] && kill -TERM "$VPID" 2>/dev/null || true
  [ -n "$LPID" ] && kill -INT "$LPID" 2>/dev/null || true
  pkill -TERM -u "$USER" -f "$KILL_PAT" 2>/dev/null || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    pgrep -u "$USER" -f "$KILL_PAT" >/dev/null || break
    sleep 0.2
  done
  pkill -KILL -u "$USER" -f "$KILL_PAT" 2>/dev/null || true
  [ -n "$VPID" ] && wait "$VPID" 2>/dev/null || true
  [ -n "$LPID" ] && wait "$LPID" 2>/dev/null || true
  pgrep -u "$USER" -f '^(/opt/ros/[^/]+/lib/|/usr/bin/python3 /opt/ros/[^/]+/bin/ros2 |/.*/install/[^/]+/lib/)' >/dev/null || \
    rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_* 2>/dev/null || true
  echo "仿真已彻底退出并清场完成。（详细日志见 $LOG_FILE）"
}
trap cleanup EXIT INT TERM HUP

echo "启动 RMUL 2026 纯自瞄高帧率仿真 [空旷场地/无导航 | 靶板=$TARGET_TYPE | 敌方=$ENEMY_COLOR | 相机=${CAM_WIDTH}x${CAM_HEIGHT}@${CAM_FPS}Hz | Gazebo 3D=$GAZEBO_GUI]..."

ros2 launch rm_nav_bringup bringup_sim_auto_aim.launch.py \
  gazebo_gui:="$GAZEBO_GUI" \
  spawn_targets:=true \
  enemy_color:="$ENEMY_COLOR" \
  target_type:="$TARGET_TYPE" \
  cam_fps:="$CAM_FPS" \
  cam_width:="$CAM_WIDTH" \
  cam_height:="$CAM_HEIGHT" \
  scan_when_idle:="$SCAN_IDLE" \
  "${EXTRA_ARGS[@]}" >"$LOG_FILE" 2>&1 &
LPID=$!

if [ "$SHOW_PREVIEW" = "true" ]; then
  python3 scripts/view_image.py /armor_detector/result_img --transport raw --sim-hud --timeout 45 >/dev/null 2>&1 &
  VPID=$!
fi

# Run integrated WASD + Gimbal + Fire + Auto-Aim Cockpit in the foreground of THIS terminal
python3 scripts/sim_wasd_teleop.py
