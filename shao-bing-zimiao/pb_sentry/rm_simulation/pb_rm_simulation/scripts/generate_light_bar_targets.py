#!/usr/bin/env python3
"""Generate pixel-accurate two-light-bar concentric-ring target plate assets for Gazebo Classic 11.

Reads light_bar.width_m and light_bar.height_m from armor_detector_params.yaml (falls back to
0.135m / 0.055m placeholders) so re-running this script after caliper measurement automatically
keeps the 3D Gazebo targets 100% aligned with the detector's PnP geometry.
"""

import math
import os
import re
import struct
import zlib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../../.."))
DETECTOR_YAML = os.path.join(
    REPO_ROOT, "JF_vision/rm_bringup/config/node_params/armor_detector_params.yaml"
)
OUT_DIR = os.path.join(REPO_ROOT, "pb_sentry/rm_simulation/pb_rm_simulation/meshes/light_bar_targets")

# Outer metal plate physical dimensions (confirmed: 135mm wide x 150mm tall, mounted vertically 0 deg).
PLATE_WIDTH_M = 0.135
PLATE_HEIGHT_M = 0.150
BAR_THICK_M = 0.009  # Single LED light-bar luminous width (9mm)

# Pure emissive RGB colors for red/blue LED bars (high chroma diff > 230).
COLORS_RGB = {
    "blue": (12, 24, 255),
    "red": (255, 24, 12),
}


def read_light_bar_dims():
    """Parse light_bar.width_m and light_bar.height_m from armor_detector_params.yaml without PyYAML."""
    width_m = 0.135
    height_m = 0.055
    if not os.path.isfile(DETECTOR_YAML):
        return width_m, height_m
    text = open(DETECTOR_YAML, "r", encoding="utf-8").read()
    m_block = re.search(r"^\s*light_bar:\s*\n((?:\s+.*\n)+)", text, flags=re.MULTILINE)
    if m_block:
        block = m_block.group(1)
        mw = re.search(r"^\s*width_m:\s*([0-9.]+)", block, flags=re.MULTILINE)
        mh = re.search(r"^\s*height_m:\s*([0-9.]+)", block, flags=re.MULTILINE)
        if mw:
            width_m = float(mw.group(1))
        if mh:
            height_m = float(mh.group(1))
    return width_m, height_m


def write_png_rgb(path: str, width: int, height: int, rgb_bytes: bytearray):
    """Write an uncompressed-filter RGB PNG using only Python stdlib (no cv2/PIL dependency)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)  # Filter type 0 (None)
        raw.extend(rgb_bytes[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = bytearray(b"\x89PNG\r\n\x1a\n")
    png.extend(chunk(b"IHDR", ihdr))
    png.extend(chunk(b"IDAT", zlib.compress(bytes(raw), level=6)))
    png.extend(chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def make_light_bar_texture(
    color_name: str, width_m: float, height_m: float, quad_w_m: float, quad_h_m: float, size: int = 512
) -> bytearray:
    """Render realistic concentric-ring metal target plate + two pure-chroma LED light bars.

    All metallic/ring tones are strictly neutral grayscale (R == G == B) so they have zero chroma
    difference and emulate low-exposure (1000..2000us) imaging while still passing optional
    concentric-ring radial-gradient verification.
    """
    bar_r, bar_g, bar_b = COLORS_RGB[color_name]
    buf = bytearray(size * size * 3)

    # Precompute pixel-to-meter scaling (origin at image center).
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5
    m_per_px_x = quad_w_m / size
    m_per_px_y = quad_h_m / size

    half_plate_w = PLATE_WIDTH_M * 0.5
    half_plate_h = PLATE_HEIGHT_M * 0.5
    half_bar_sep = width_m * 0.5
    half_bar_h = height_m * 0.5
    half_bar_t = BAR_THICK_M * 0.5

    # Corner mounting screw positions (in meters on the 135x150mm metal plate).
    screws = (
        (-0.052, -0.058),
        (0.052, -0.058),
        (-0.052, 0.058),
        (0.052, 0.058),
    )

    for py in range(size):
        zm = (cy - py) * m_per_px_y
        abs_z = abs(zm)
        row_off = py * size * 3
        for px in range(size):
            ym = (px - cx) * m_per_px_x
            abs_y = abs(ym)

            # 1) Self-emissive left & right LED light bars (centered strictly at y = +-width_m/2).
            in_bar_y = abs(abs_y - half_bar_sep) <= half_bar_t
            in_bar_z = abs_z <= half_bar_h
            if in_bar_y and in_bar_z:
                # Subtle bright core inside each LED strip while maintaining pure chroma diff > 210.
                dy_bar = abs(abs_y - half_bar_sep) / max(1e-6, half_bar_t)
                if dy_bar < 0.35:
                    r, g, b = bar_r, min(255, bar_g + 16), min(255, bar_b + 16)
                else:
                    r, g, b = bar_r, bar_g, bar_b
            # Thin dark housing groove immediately around each LED strip (1.5mm) for razor-sharp edges.
            elif abs(abs_y - half_bar_sep) <= (half_bar_t + 0.002) and abs_z <= (half_bar_h + 0.002):
                r = g = b = 18
            # 2) Inner 135x150mm concentric-ring metal plate (neutral grayscale under low exposure).
            elif abs_y <= half_plate_w and abs_z <= half_plate_h:
                dist = math.hypot(ym, zm)
                # Concentric alternating black/silver rings matching real target photo.
                val = 112  # Low-exposure dimmed white metal surface
                if 0.012 <= dist <= 0.020 or 0.028 <= dist <= 0.036 or 0.044 <= dist <= 0.052:
                    val = 22  # Concentric black target rings
                elif dist <= 0.004:
                    val = 30  # Bullseye center dot
                # Corner screws
                for sy, sz in screws:
                    if math.hypot(ym - sy, zm - sz) <= 0.0065:
                        val = 32
                        break
                r = g = b = val
            else:
                # Dark matte outer housing bezel
                r = g = b = 16

            idx = row_off + px * 3
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b

    return buf


def make_front_quad_dae(quad_w_m: float, quad_h_m: float) -> str:
    """Create a 2-triangle front-facing (+X) UV-mapped quad for OGRE material scripts."""
    hy = quad_w_m * 0.5
    hz = quad_h_m * 0.5
    return f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_geometries>
    <geometry id="quad_geom" name="quad_geom">
      <mesh>
        <source id="quad_pos">
          <float_array id="quad_pos_arr" count="12">
            0 {-hy:.6f} {-hz:.6f}  0 {hy:.6f} {-hz:.6f}  0 {hy:.6f} {hz:.6f}  0 {-hy:.6f} {hz:.6f}
          </float_array>
          <technique_common>
            <accessor source="#quad_pos_arr" count="4" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="quad_nrm">
          <float_array id="quad_nrm_arr" count="3">1 0 0</float_array>
          <technique_common>
            <accessor source="#quad_nrm_arr" count="1" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="quad_uv">
          <float_array id="quad_uv_arr" count="8">
            0 0  1 0  1 1  0 1
          </float_array>
          <technique_common>
            <accessor source="#quad_uv_arr" count="4" stride="2">
              <param name="S" type="float"/><param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="quad_verts">
          <input semantic="POSITION" source="#quad_pos"/>
        </vertices>
        <triangles count="2">
          <input semantic="VERTEX" source="#quad_verts" offset="0"/>
          <input semantic="NORMAL" source="#quad_nrm" offset="1"/>
          <input semantic="TEXCOORD" source="#quad_uv" offset="2" set="0"/>
          <p>0 0 0  1 0 1  2 0 2   0 0 0  2 0 2  3 0 3</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="Quad" name="Quad" type="NODE">
        <instance_geometry url="#quad_geom"/>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
"""


def make_target_sdf(
    model_name: str, color: str, radius: float, static: bool, quad_w_m: float, quad_h_m: float,
    ns: str = "",
) -> str:
    """Create a 4-armor vertical (0 deg) light-bar target robot SDF at z=0.25m."""
    quad_uri = "model://light_bar_targets/meshes/lb_quad.dae"
    mat_name = f"LightBarTarget/{color}"
    r_face = radius + 0.007
    plate_poses = [
        ("front", f"{radius:.4f} 0 0.25 0 0 0",           f"{r_face:.4f} 0 0.25 0 0 0"),
        ("left",  f"0 {radius:.4f} 0.25 0 0 1.5707963",   f"0 {r_face:.4f} 0.25 0 0 1.5707963"),
        ("back",  f"{-radius:.4f} 0 0.25 0 0 3.1415926",  f"{-r_face:.4f} 0 0.25 0 0 3.1415926"),
        ("right", f"0 {-radius:.4f} 0.25 0 0 -1.5707963", f"0 {-r_face:.4f} 0.25 0 0 -1.5707963"),
    ]
    plates_xml = []
    for pname, back_pose, face_pose in plate_poses:
        plates_xml.append(f"""      <visual name="armor_{pname}_back">
        <pose>{back_pose}</pose>
        <geometry><box><size>0.012 {quad_w_m:.4f} {quad_h_m:.4f}</size></box></geometry>
        <material>
          <ambient>0.06 0.06 0.07 1</ambient>
          <diffuse>0.08 0.08 0.09 1</diffuse>
        </material>
      </visual>
      <visual name="armor_{pname}_face">
        <pose>{face_pose}</pose>
        <cast_shadows>false</cast_shadows>
        <geometry><mesh><uri>{quad_uri}</uri></mesh></geometry>
        <material>
          <script>
            <uri>model://light_bar_targets/materials/scripts</uri>
            <uri>model://light_bar_targets/materials/textures</uri>
            <name>{mat_name}</name>
          </script>
        </material>
      </visual>
      <collision name="armor_{pname}_col">
        <pose>{back_pose}</pose>
        <geometry><box><size>0.014 {PLATE_WIDTH_M:.4f} {PLATE_HEIGHT_M:.4f}</size></box></geometry>
      </collision>""")
    plates_block = "\n".join(plates_xml)

    # Low-saturation dark team cap (value < 75, color_diff < 20, never fools light-bar detector).
    ring_rgb = "0.08 0.14 0.26" if color == "blue" else "0.26 0.10 0.08"

    plugin_block = ""
    inertial_block = ""
    if not static:
        inertial_block = """      <inertial>
        <mass>20.0</mass>
        <pose>0 0 0.15 0 0 0</pose>
        <inertia>
          <ixx>0.35</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>0.35</iyy><iyz>0</iyz>
          <izz>0.40</izz>
        </inertia>
      </inertial>"""
        plugin_block = f"""    <plugin name="{model_name}_planar_move" filename="libgazebo_ros_planar_move.so">
      <ros>
        <namespace>/{ns}</namespace>
        <remapping>cmd_vel:=cmd_vel</remapping>
        <remapping>odom:=odom</remapping>
      </ros>
      <update_rate>100</update_rate>
      <publish_rate>50</publish_rate>
      <publish_odom>true</publish_odom>
      <publish_odom_tf>false</publish_odom_tf>
      <odometry_frame>world</odometry_frame>
      <robot_base_frame>{model_name}_base</robot_base_frame>
    </plugin>"""

    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="{model_name}">
    <static>{"true" if static else "false"}</static>
    <link name="{model_name}_base">
{inertial_block}
      <collision name="chassis_col">
        <pose>0 0 0.16 0 0 0</pose>
        <geometry><cylinder><radius>{radius - 0.01:.4f}</radius><length>0.32</length></cylinder></geometry>
        <surface>
          <friction><ode><mu>0.02</mu><mu2>0.02</mu2></ode></friction>
        </surface>
      </collision>
      <visual name="chassis_vis">
        <pose>0 0 0.12 0 0 0</pose>
        <geometry><box><size>{(radius * 1.7):.4f} {(radius * 1.7):.4f} 0.18</size></box></geometry>
        <material>
          <ambient>0.10 0.10 0.11 1</ambient>
          <diffuse>0.14 0.14 0.16 1</diffuse>
        </material>
      </visual>
      <visual name="turret_vis">
        <pose>0 0 0.27 0 0 0</pose>
        <geometry><cylinder><radius>0.11</radius><length>0.14</length></cylinder></geometry>
        <material>
          <ambient>0.12 0.12 0.13 1</ambient>
          <diffuse>0.18 0.18 0.20 1</diffuse>
        </material>
      </visual>
      <visual name="team_cap">
        <pose>0 0 0.35 0 0 0</pose>
        <geometry><cylinder><radius>0.09</radius><length>0.025</length></cylinder></geometry>
        <material>
          <ambient>{ring_rgb} 1</ambient>
          <diffuse>{ring_rgb} 1</diffuse>
        </material>
      </visual>
{plates_block}
    </link>
{plugin_block}
  </model>
</sdf>
"""


def main():
    width_m, height_m = read_light_bar_dims()
    quad_w_m = max(PLATE_WIDTH_M + 0.015, width_m + BAR_THICK_M + 0.008)
    quad_h_m = max(PLATE_HEIGHT_M, height_m + 0.020)
    print(
        f"Generating light-bar target assets: width_m={width_m:.4f}m, height_m={height_m:.4f}m, "
        f"plate={PLATE_WIDTH_M*1000:.0f}x{PLATE_HEIGHT_M*1000:.0f}mm, quad={quad_w_m*1000:.1f}x{quad_h_m*1000:.1f}mm"
    )

    tex_dir = os.path.join(OUT_DIR, "materials", "textures")
    mat_dir = os.path.join(OUT_DIR, "materials", "scripts")
    mesh_dir = os.path.join(OUT_DIR, "meshes")
    target_dir = os.path.join(OUT_DIR, "targets")
    for d in (tex_dir, mat_dir, mesh_dir, target_dir):
        os.makedirs(d, exist_ok=True)

    with open(os.path.join(mesh_dir, "lb_quad.dae"), "w", encoding="utf-8") as f:
        f.write(make_front_quad_dae(quad_w_m, quad_h_m))

    mat_blocks = []
    for color in ("blue", "red"):
        name = f"lb_{color}"
        tex_path = os.path.join(tex_dir, f"{name}.png")
        rgb = make_light_bar_texture(color, width_m, height_m, quad_w_m, quad_h_m, size=512)
        write_png_rgb(tex_path, 512, 512, rgb)
        mat_blocks.append(f"""material LightBarTarget/{color}
{{
  technique
  {{
    pass
    {{
      lighting off
      texture_unit
      {{
        texture {name}.png
        filtering trilinear
      }}
    }}
  }}
}}
""")

    with open(os.path.join(mat_dir, "light_bar_targets.material"), "w", encoding="utf-8") as f:
        f.write("\n".join(mat_blocks))

    with open(os.path.join(OUT_DIR, "model.config"), "w", encoding="utf-8") as f:
        f.write("""<?xml version="1.0"?>
<model>
  <name>light_bar_targets</name>
  <version>1.0</version>
  <sdf version="1.6">model.sdf</sdf>
  <author><name>shaobing_sim</name></author>
  <description>135x150mm vertical concentric-ring two-light-bar armor plate assets for auto-aim simulation.</description>
</model>
""")

    with open(os.path.join(OUT_DIR, "model.sdf"), "w", encoding="utf-8") as f:
        f.write("""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="light_bar_targets">
    <static>true</static>
    <link name="panel">
      <visual name="visual">
        <geometry><mesh><uri>model://light_bar_targets/meshes/lb_quad.dae</uri></mesh></geometry>
      </visual>
    </link>
  </model>
</sdf>
""")

    specs = [
        ("target_static",  0.22, True,  ""),
        ("target_spinner", 0.25, False, "target_spinner"),
        ("target_mover",   0.22, False, "target_mover"),
    ]
    for color in ("blue", "red"):
        for name, rad, static, ns in specs:
            p = os.path.join(target_dir, f"{name}_{color}.sdf")
            with open(p, "w", encoding="utf-8") as f:
                f.write(make_target_sdf(name, color, rad, static, quad_w_m, quad_h_m, ns))
    print(f"Generated light-bar textures, meshes, materials, and 6 target SDFs in {OUT_DIR}")


if __name__ == "__main__":
    main()
