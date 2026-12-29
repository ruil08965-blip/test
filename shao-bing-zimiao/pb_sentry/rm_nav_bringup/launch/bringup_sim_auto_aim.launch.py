"""Pure High-FPS RMUL 2026 Auto-Aim Gazebo Simulation Launch (NO Navigation/LiDAR/RViz).

Launches:
  - Gazebo Classic 11 with ultra-lightweight open RMUL_2026_pure_aim.world (4 outer walls, no middle platforms, 200Hz ODE)
  - 2-DOF articulated omni-wheel sentry (Hikvision-matched 31.45deg HFOV camera @ 640x480 90Hz default + ros2_control gimbal)
  - 3 enemy LED digit targets (static '3', 4-armor spinner '7', reciprocating mover '1') in blue or red
  - SimArenaController bridge (200Hz TF, 100Hz gimbal-frame chassis & gyro gimbal, 17mm ballistic trajectories + hit/miss markers)
  - Unmodified armor_detector + armor_solver (target_frame:=aim_odom, sim-only preview.max_fps=120Hz)
"""

import os
import re
import subprocess
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode, ParameterValue


def _build_launch_actions(context):
    rm_nav_bringup_dir = get_package_share_directory("rm_nav_bringup")
    pb_rm_sim_dir = get_package_share_directory("pb_rm_simulation")
    rm_bringup_dir = get_package_share_directory("rm_bringup")
    pkg_gazebo_ros = get_package_share_directory("gazebo_ros")

    spawn_targets = LaunchConfiguration("spawn_targets").perform(context).lower() == "true"
    gazebo_gui = LaunchConfiguration("gazebo_gui").perform(context).lower() == "true"
    enemy_color = LaunchConfiguration("enemy_color").perform(context).lower()
    if enemy_color not in ("blue", "red"):
        raise RuntimeError(f"enemy_color must be 'blue' or 'red', got {enemy_color!r}")
    target_type = LaunchConfiguration("target_type").perform(context).lower()
    if target_type not in ("light_bar", "led_digit"):
        raise RuntimeError(f"target_type must be 'light_bar' or 'led_digit', got {target_type!r}")
    detect_color_id = 1 if enemy_color == "blue" else 0
    cam_fps = LaunchConfiguration("cam_fps").perform(context)
    cam_width = int(LaunchConfiguration("cam_width").perform(context))
    cam_height = int(LaunchConfiguration("cam_height").perform(context))
    scan_when_idle = LaunchConfiguration("scan_when_idle").perform(context).lower() == "true"
    spinner_wz = float(LaunchConfiguration("spinner_wz").perform(context))
    spinner_x = LaunchConfiguration("spinner_x").perform(context)
    spinner_y = LaunchConfiguration("spinner_y").perform(context)
    mover_vy = float(LaunchConfiguration("mover_vy").perform(context))

    with open(os.path.join(rm_bringup_dir, "config", "launch_params.yaml")) as f:
        aim_launch = yaml.safe_load(f)

    cam_xyz = aim_launch["odom2camera"]["xyz"].strip('"')
    cam_rpy = aim_launch["odom2camera"]["rpy"].strip('"')
    controllers_yaml = os.path.join(rm_nav_bringup_dir, "config", "simulation", "gimbal_controllers.yaml")

    # Expand xacro and strip XML comments/newlines to avoid ROS 2 Humble gazebo_ros2_control rcl parser bug
    xacro_path = os.path.join(rm_nav_bringup_dir, "urdf", "sentry_robot_sim_auto_aim.xacro")
    raw_urdf = subprocess.check_output(
        [
            "xacro", xacro_path,
            f"cam_xyz:={cam_xyz}",
            f"cam_rpy:={cam_rpy}",
            f"cam_fps:={cam_fps}",
            f"cam_width:={cam_width}",
            f"cam_height:={cam_height}",
            f"controllers_yaml:={controllers_yaml}",
        ],
        text=True,
    )
    clean_urdf = " ".join(re.sub(r"<!--.*?-->", "", raw_urdf, flags=re.DOTALL).split())
    robot_description = ParameterValue(clean_urdf, value_type=str)

    world_path = os.path.join(pb_rm_sim_dir, "world", "RMUL_2026_world", "RMUL_2026_pure_aim.world")
    target_model_folder = "light_bar_targets" if target_type == "light_bar" else "led_targets"
    targets_dir = os.path.join(pb_rm_sim_dir, "meshes", target_model_folder, "targets")

    real_launch_dir = os.path.dirname(os.path.realpath(__file__))
    workspace_root = os.path.abspath(os.path.join(real_launch_dir, "..", "..", ".."))
    sim_controller_script = os.path.join(workspace_root, "scripts", "sim_arena_controller.py")
    if not os.path.isfile(sim_controller_script):
        raise RuntimeError(f"Cannot locate sim_arena_controller.py at {sim_controller_script}")

    actions = [
        AppendEnvironmentVariable(
            "GAZEBO_MODEL_PATH",
            os.path.join(pb_rm_sim_dir, "meshes"),
        ),
        AppendEnvironmentVariable(
            "GAZEBO_PLUGIN_PATH",
            os.path.join(pb_rm_sim_dir, "..", "..", "lib"),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg_gazebo_ros, "launch", "gzserver.launch.py")),
            launch_arguments={"world": world_path}.items(),
        ),
    ]

    if gazebo_gui:
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(pkg_gazebo_ros, "launch", "gzclient.launch.py")),
            )
        )

    actions.append(
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            parameters=[{"use_sim_time": True, "robot_description": robot_description}],
            output="screen",
        )
    )

    actions.append(
        Node(
            package="gazebo_ros",
            executable="spawn_entity.py",
            arguments=[
                "-entity", "sentry_robot",
                "-topic", "robot_description",
                "-x", "1.5", "-y", "0.0", "-z", "0.077", "-Y", "0.0",
            ],
            output="screen",
        )
    )

    jsb_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "30",
        ],
        output="screen",
    )
    gimbal_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "gimbal_position_controller",
            "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "30",
        ],
        output="screen",
    )
    actions.append(TimerAction(period=2.2, actions=[jsb_spawner]))
    actions.append(
        RegisterEventHandler(
            OnProcessExit(target_action=jsb_spawner, on_exit=[gimbal_spawner])
        )
    )

    if spawn_targets:
        target_spawns = [
            ("target_static",  f"target_static_{enemy_color}.sdf",  "3.50", "0.00",  "0.0", "0.0"),
            ("target_spinner", f"target_spinner_{enemy_color}.sdf", spinner_x, spinner_y, "0.0", "0.0"),
            ("target_mover",   f"target_mover_{enemy_color}.sdf",   "3.15", "-2.05", "0.0", "0.0"),
        ]
        target_nodes = []
        for entity_name, sdf_file, tx, ty, tz, tyaw in target_spawns:
            target_nodes.append(
                Node(
                    package="gazebo_ros",
                    executable="spawn_entity.py",
                    arguments=[
                        "-entity", entity_name,
                        "-file", os.path.join(targets_dir, sdf_file),
                        "-x", tx, "-y", ty, "-z", tz, "-Y", tyaw,
                    ],
                    output="screen",
                )
            )
        actions.append(TimerAction(period=1.8, actions=target_nodes))

    # Match simulated hit-box and aerodynamic drag to the selected target plate & armor_solver_params.yaml
    armor_half_w = 0.0675 if target_type == "light_bar" else 0.080
    armor_half_h = 0.0750 if target_type == "light_bar" else 0.080
    bullet_drag = 0.030

    actions.append(
        TimerAction(
            period=2.0,
            actions=[
                ExecuteProcess(
                    cmd=[
                        "python3", sim_controller_script,
                        "--ros-args",
                        "-p", "use_sim_time:=true",
                        "-p", "aim_z_in_base:=0.2856",
                        "-p", f"scan_when_idle:={'true' if scan_when_idle else 'false'}",
                        "-p", f"spinner_wz:={spinner_wz}",
                        "-p", f"mover_vy:={mover_vy}",
                        "-p", f"armor_half_width:={armor_half_w}",
                        "-p", f"armor_half_height:={armor_half_h}",
                        "-p", f"bullet_resistance:={bullet_drag}",
                    ],
                    output="screen",
                )
            ],
        )
    )

    # Pure Auto-Aim Stack (uses real YAML configs, overriding only sim_time, target_frame, detect_color, preview max_fps)
    detector_yaml = os.path.join(rm_bringup_dir, "config", "node_params", "armor_detector_params.yaml")
    solver_yaml = os.path.join(rm_bringup_dir, "config", "node_params", "armor_solver_params.yaml")
    detector_overrides = {
        "use_sim_time": True,
        "target_frame": "aim_odom",
        "detect_color": detect_color_id,
        "detector.mode": target_type,
        "preview.max_fps": 120.0,
    }
    if target_type == "led_digit":
        detector_overrides["use_ba"] = False
    if cam_width <= 680:
        # Scale pixel-area thresholds proportionally for high-FPS 640x480 sim camera (same 31.45deg HFOV)
        detector_overrides.update({
            "digit.min_area": 45,
            "digit.min_side": 3,
            "digit.local_seed_radius_px": 36,
            "light_bar.min_area_px": 8,
            "light_bar.min_length_px": 5.0,
            "light_bar.local_seed_radius_px": 32,
            "pose.min_edge_length_px": 3.0,
            "stabilization.gate_min_area_px": 25.0 if target_type == "light_bar" else 45.0,
            "stabilization.gate_min_edge_px": 3.0,
        })
    elif cam_width < 1000:
        detector_overrides.update({
            "digit.min_area": 70,
            "digit.min_side": 4,
            "digit.local_seed_radius_px": 48,
            "light_bar.min_area_px": 10,
            "light_bar.min_length_px": 5.5,
            "light_bar.local_seed_radius_px": 40,
            "pose.min_edge_length_px": 4.0,
            "stabilization.gate_min_area_px": 35.0 if target_type == "light_bar" else 70.0,
            "stabilization.gate_min_edge_px": 4.0,
        })

    actions.append(
        TimerAction(
            period=3.2,
            actions=[
                ComposableNodeContainer(
                    name="vision_container",
                    namespace="",
                    package="rclcpp_components",
                    executable="component_container_mt",
                    parameters=[{"use_sim_time": True}],
                    composable_node_descriptions=[
                        ComposableNode(
                            package="armor_detector",
                            plugin="fyt::auto_aim::ArmorDetectorNode",
                            name="armor_detector",
                            parameters=[detector_yaml, detector_overrides],
                            extra_arguments=[{"use_intra_process_comms": True}],
                        )
                    ],
                    output="screen",
                ),
                Node(
                    package="armor_solver",
                    executable="armor_solver_node",
                    name="armor_solver",
                    parameters=[
                        solver_yaml,
                        {
                            "use_sim_time": True,
                            "target_frame": "aim_odom",
                            # Align with SimArenaController physics (0ms mechanical feeder delay, 100Hz loop, 0.26m muzzle)
                            "solver.prediction_delay": 0.005,
                            "solver.first_shot_delay": 0.005,
                            "solver.controller_delay": 0.025,
                            "solver.muzzle_offset": 0.26,
                        },
                    ],
                    output="screen",
                ),
            ],
        )
    )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("spawn_targets", default_value="true",
                              description="Spawn 3 enemy targets (static, spinner, mover)"),
        DeclareLaunchArgument("enemy_color", default_value="blue",
                              description="Enemy target color & detector color: blue or red"),
        DeclareLaunchArgument("target_type", default_value="light_bar",
                              description="Target plate model: light_bar (new 135x150mm concentric-ring) or led_digit (legacy 160x160mm)"),
        DeclareLaunchArgument("gazebo_gui", default_value="true",
                              description="Show Gazebo Classic 3D GUI client"),
        DeclareLaunchArgument("cam_fps", default_value="90.0",
                              description="Simulated Hikvision camera frame rate (Hz)"),
        DeclareLaunchArgument("cam_width", default_value="640",
                              description="Simulated camera width (640 high-FPS / 720 / 1440 full HD)"),
        DeclareLaunchArgument("cam_height", default_value="480",
                              description="Simulated camera height (480 high-FPS / 540 / 1080 full HD)"),
        DeclareLaunchArgument("scan_when_idle", default_value="false",
                              description="Slowly rotate gimbal yaw to search when no target is visible"),
        DeclareLaunchArgument("spinner_wz", default_value="3.0",
                              description="Spinning 4-armor target angular speed (rad/s)"),
        DeclareLaunchArgument("spinner_x", default_value="3.15",
                              description="Spinning target initial X coordinate in world (m)"),
        DeclareLaunchArgument("spinner_y", default_value="1.85",
                              description="Spinning target initial Y coordinate in world (m)"),
        DeclareLaunchArgument("mover_vy", default_value="0.9",
                              description="Reciprocating moving target speed (m/s)"),
        OpaqueFunction(function=_build_launch_actions),
    ])
