#!/usr/bin/env python3
"""Generate pixel-accurate 160x160mm LED digit panel textures, OGRE materials, and COLLADA meshes."""
import os
import cv2
import numpy as np

REPO_ROOT = "/home/z/桌面/shaobing_auto_aim_shoot-zi_mizo/shao-bing-zimiao"
MASK_DIR = os.path.join(REPO_ROOT, "JF_vision/rm_auto_aim/armor_detector/docs")
MODEL_DIR = os.path.join(REPO_ROOT, "JF_vision/rm_auto_aim/armor_detector/model")
OUT_DIR = os.path.join(REPO_ROOT, "pb_sentry/rm_simulation/pb_rm_simulation/meshes/led_targets")

# Exact dimensions (mm) from target_geometry.hpp & armor_detector_params.yaml
# board: 160 x 160 mm
DIGIT_SPECS = {
    "1": {"digit_w": 52.1, "digit_h": 144.0, "margin_left": 37.9, "margin_top": 8.0},
    "3": {"digit_w": 72.0, "digit_h": 144.0, "margin_left": 38.0, "margin_top": 8.0},
    "7": {"digit_w": 92.0, "digit_h": 144.0, "margin_left": 30.0, "margin_top": 8.0},
}

# Pure bright self-emissive LED colors in BGR (OpenCV) -> strong color diff > 220, dark panel V = 18
COLORS_BGR = {
    "blue": (255, 28, 12),   # RGB=(12, 28, 255)
    "red":  (12, 28, 255),   # RGB=(255, 28, 12)
}
BG_BGR = (20, 18, 18)        # Dark matte black LED board (V=20 <= 115)


def make_panel_texture(digit: str, color_name: str, size: int = 512) -> np.ndarray:
    mask_path = os.path.join(MASK_DIR, f"led_{digit}_mask.png")
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(mask_path)
    ys, xs = np.where(mask > 127)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    spec = DIGIT_SPECS[digit]
    px_per_mm = size / 160.0
    x0 = int(round(spec["margin_left"] * px_per_mm))
    y0 = int(round(spec["margin_top"] * px_per_mm))
    w = int(round(spec["digit_w"] * px_per_mm))
    h = int(round(spec["digit_h"] * px_per_mm))

    resized = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
    alpha = np.clip(resized.astype(np.float32) / 255.0, 0.0, 1.0)
    # Sharpen slightly to emulate crisp LED dot matrix pixels on dark PCB
    alpha = np.where(alpha > 0.35, np.minimum(1.0, alpha * 1.25), alpha * 0.25)

    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = BG_BGR

    fg = np.array(COLORS_BGR[color_name], dtype=np.float32)
    bg = np.array(BG_BGR, dtype=np.float32)
    patch = (alpha[:, :, None] * fg + (1.0 - alpha[:, :, None]) * bg)
    img[y0:y0 + h, x0:x0 + w] = np.clip(patch, 0, 255).astype(np.uint8)
    return img


def make_dae(tex_rel_path: str, material_id: str) -> str:
    """Create a 0.012 x 0.160 x 0.160 m panel mesh with exact un-mirrored front (+X) UVs."""
    hx, hy, hz = 0.006, 0.080, 0.080
    # 8 box corners
    # Front (+X) face seen from +X looking -X with +Z up:
    #   BL=(+hx,-hy,-hz) UV(0,0)
    #   BR=(+hx,+hy,-hz) UV(1,0)
    #   TR=(+hx,+hy,+hz) UV(1,1)
    #   TL=(+hx,-hy,+hz) UV(0,1)
    return f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_images>
    <image id="led_img" name="led_img">
      <init_from>{tex_rel_path}</init_from>
    </image>
  </library_images>
  <library_effects>
    <effect id="{material_id}_fx">
      <profile_COMMON>
        <newparam sid="led_surface">
          <surface type="2D"><init_from>led_img</init_from></surface>
        </newparam>
        <newparam sid="led_sampler">
          <sampler2D><source>led_surface</source></sampler2D>
        </newparam>
        <technique sid="common">
          <phong>
            <emission>
              <texture texture="led_sampler" texcoord="UVMap"/>
            </emission>
            <ambient>
              <color>0 0 0 1</color>
            </ambient>
            <diffuse>
              <texture texture="led_sampler" texcoord="UVMap"/>
            </diffuse>
            <specular>
              <color>0 0 0 1</color>
            </specular>
            <shininess><float>1</float></shininess>
          </phong>
        </technique>
      </profile_COMMON>
    </effect>
    <effect id="body_dark_fx">
      <profile_COMMON>
        <technique sid="common">
          <lambert>
            <emission><color>0.01 0.01 0.01 1</color></emission>
            <ambient><color>0.06 0.06 0.07 1</color></ambient>
            <diffuse><color>0.08 0.08 0.09 1</color></diffuse>
          </lambert>
        </technique>
      </profile_COMMON>
    </effect>
  </library_effects>
  <library_materials>
    <material id="{material_id}_mat" name="{material_id}_mat">
      <instance_effect url="#{material_id}_fx"/>
    </material>
    <material id="body_dark_mat" name="body_dark_mat">
      <instance_effect url="#body_dark_fx"/>
    </material>
  </library_materials>
  <library_geometries>
    <geometry id="panel_geom" name="panel_geom">
      <mesh>
        <source id="panel_pos">
          <float_array id="panel_pos_arr" count="24">
            {hx} {-hy} {-hz}  {hx} {hy} {-hz}  {hx} {hy} {hz}  {hx} {-hy} {hz}
            {-hx} {-hy} {-hz} {-hx} {hy} {-hz} {-hx} {hy} {hz} {-hx} {-hy} {hz}
          </float_array>
          <technique_common>
            <accessor source="#panel_pos_arr" count="8" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="panel_nrm">
          <float_array id="panel_nrm_arr" count="18">
            1 0 0  -1 0 0  0 1 0  0 -1 0  0 0 1  0 0 -1
          </float_array>
          <technique_common>
            <accessor source="#panel_nrm_arr" count="6" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="panel_uv">
          <float_array id="panel_uv_arr" count="8">
            0 0  1 0  1 1  0 1
          </float_array>
          <technique_common>
            <accessor source="#panel_uv_arr" count="4" stride="2">
              <param name="S" type="float"/><param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="panel_verts">
          <input semantic="POSITION" source="#panel_pos"/>
        </vertices>
        <!-- Front face (+X): textured self-emissive LED panel -->
        <triangles material="{material_id}_mat" count="2">
          <input semantic="VERTEX" source="#panel_verts" offset="0"/>
          <input semantic="NORMAL" source="#panel_nrm" offset="1"/>
          <input semantic="TEXCOORD" source="#panel_uv" offset="2" set="0"/>
          <p>0 0 0  1 0 1  2 0 2   0 0 0  2 0 2  3 0 3</p>
        </triangles>
        <!-- Back and 4 sides: matte dark casing -->
        <triangles material="body_dark_mat" count="10">
          <input semantic="VERTEX" source="#panel_verts" offset="0"/>
          <input semantic="NORMAL" source="#panel_nrm" offset="1"/>
          <p>
            5 1 4 1 7 1  5 1 7 1 6 1
            1 2 5 2 6 2  1 2 6 2 2 2
            4 3 0 3 3 3  4 3 3 3 7 3
            3 4 2 4 6 4  3 4 6 4 7 4
            4 5 5 5 1 5  4 5 1 5 0 5
          </p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="Panel" name="Panel" type="NODE">
        <instance_geometry url="#panel_geom">
          <bind_material>
            <technique_common>
              <instance_material symbol="{material_id}_mat" target="#{material_id}_mat">
                <bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD" input_set="0"/>
              </instance_material>
              <instance_material symbol="body_dark_mat" target="#body_dark_mat"/>
            </technique_common>
          </bind_material>
        </instance_geometry>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
"""


def make_front_quad_dae() -> str:
    """Create a 2-triangle 0.160x0.160m front-facing (+X) UV-mapped quad for OGRE material scripts."""
    hy, hz = 0.080, 0.080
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
            0 {-hy} {-hz}  0 {hy} {-hz}  0 {hy} {hz}  0 {-hy} {hz}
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


def main():
    tex_dir = os.path.join(OUT_DIR, "materials", "textures")
    mat_dir = os.path.join(OUT_DIR, "materials", "scripts")
    mesh_dir = os.path.join(OUT_DIR, "meshes")
    os.makedirs(tex_dir, exist_ok=True)
    os.makedirs(mat_dir, exist_ok=True)
    os.makedirs(mesh_dir, exist_ok=True)

    with open(os.path.join(mesh_dir, "led_quad.dae"), "w", encoding="utf-8") as f:
        f.write(make_front_quad_dae())

    # Verify with lenet_led.onnx
    net = cv2.dnn.readNetFromONNX(os.path.join(MODEL_DIR, "lenet_led.onnx"))
    labels = [l.strip() for l in open(os.path.join(MODEL_DIR, "label_led.txt")) if l.strip()]

    mat_blocks = []
    for color in ("blue", "red"):
        for digit in ("1", "3", "7"):
            name = f"led_{color}_{digit}"
            tex_path = os.path.join(tex_dir, f"{name}.png")
            img = make_panel_texture(digit, color)
            cv2.imwrite(tex_path, img)

            dae_path = os.path.join(mesh_dir, f"led_panel_{color}_{digit}.dae")
            with open(dae_path, "w", encoding="utf-8") as f:
                f.write(make_dae(f"../materials/textures/{name}.png", name))

            mat_blocks.append(f"""material LEDTarget/{color}_{digit}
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

            # Quick check against armor_detector color segmentation + lenet_led.onnx
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            sel = rgb[:, :, 0].astype(np.int16) if color == "red" else rgb[:, :, 2].astype(np.int16)
            oth = np.maximum(rgb[:, :, 1], rgb[:, :, 2] if color == "red" else rgb[:, :, 0]).astype(np.int16)
            diff = sel - oth
            v = rgb.max(axis=2)
            fg = ((v >= 158) & (diff >= 25)).astype(np.uint8) * 255
            ys, xs = np.where(fg > 0)
            crop = fg[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            patch = cv2.resize(crop, (20, 28), interpolation=cv2.INTER_LINEAR)
            inp = cv2.copyMakeBorder(patch, 0, 0, 4, 4, cv2.BORDER_CONSTANT, value=0)
            net.setInput(cv2.dnn.blobFromImage(inp, 1.0 / 255.0))
            out = net.forward().reshape(-1)
            idx = int(np.argmax(out))
            core_diff_p75 = int(np.percentile(diff[fg > 0], 75))
            border_v = int(np.median(v[fg == 0]))
            print(f"{name:12s} -> pred={labels[idx]} conf={out[idx]*100:.2f}% core_diff_p75={core_diff_p75} border_v={border_v}")
            assert labels[idx] == digit and out[idx] > 0.95, f"Classifier failed on {name}"
            assert core_diff_p75 >= 150 and border_v <= 30, f"LED physical check margin weak on {name}"

    with open(os.path.join(mat_dir, "led_targets.material"), "w", encoding="utf-8") as f:
        f.write("\n".join(mat_blocks))

    with open(os.path.join(OUT_DIR, "model.config"), "w", encoding="utf-8") as f:
        f.write("""<?xml version="1.0"?>
<model>
  <name>led_targets</name>
  <version>1.0</version>
  <sdf version="1.6">model.sdf</sdf>
  <author><name>shaobing_sim</name></author>
  <description>160x160mm self-emissive LED digit (1/3/7) armor plate assets for auto-aim simulation.</description>
</model>
""")
    with open(os.path.join(OUT_DIR, "model.sdf"), "w", encoding="utf-8") as f:
        f.write("""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="led_targets">
    <static>true</static>
    <link name="panel">
      <visual name="visual">
        <geometry><mesh><uri>model://led_targets/meshes/led_panel_blue_3.dae</uri></mesh></geometry>
      </visual>
    </link>
  </model>
</sdf>
""")
    print("All LED target assets generated and verified successfully.")
    generate_target_sdfs()
    generate_pure_aim_world()


def make_target_sdf(model_name: str, color: str, digit: str, radius: float, static: bool, ns: str = "") -> str:
    """Create a 4-armor RoboMaster target robot SDF with 160x160mm self-emissive LED panels at z=0.25m."""
    quad_uri = "model://led_targets/meshes/led_quad.dae"
    mat_name = f"LEDTarget/{color}_{digit}"
    # 4 armor plates facing +X (0), +Y (+pi/2), -X (pi), -Y (-pi/2)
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
        <geometry><box><size>0.012 0.160 0.160</size></box></geometry>
        <material>
          <ambient>0.06 0.06 0.07 1</ambient>
          <diffuse>0.08 0.08 0.09 1</diffuse>
        </material>
      </visual>
      <visual name="armor_{pname}_led">
        <pose>{face_pose}</pose>
        <cast_shadows>false</cast_shadows>
        <geometry><mesh><uri>{quad_uri}</uri></mesh></geometry>
        <material>
          <script>
            <uri>model://led_targets/materials/scripts</uri>
            <uri>model://led_targets/materials/textures</uri>
            <name>{mat_name}</name>
          </script>
        </material>
      </visual>
      <collision name="armor_{pname}_col">
        <pose>{back_pose}</pose>
        <geometry><box><size>0.014 0.160 0.160</size></box></geometry>
      </collision>""")
    plates_block = "\n".join(plates_xml)

    # Low-saturation dark team indicator ring on top of turret (V < 75, won't fool LED detector)
    ring_rgb = "0.08 0.14 0.28" if color == "blue" else "0.28 0.10 0.08"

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


def generate_target_sdfs():
    target_dir = os.path.join(OUT_DIR, "targets")
    os.makedirs(target_dir, exist_ok=True)
    specs = [
        ("target_static",  "3", 0.22, True,  ""),
        ("target_spinner", "7", 0.25, False, "target_spinner"),
        ("target_mover",   "1", 0.22, False, "target_mover"),
    ]
    for color in ("blue", "red"):
        for name, digit, rad, static, ns in specs:
            p = os.path.join(target_dir, f"{name}_{color}.sdf")
            with open(p, "w", encoding="utf-8") as f:
                f.write(make_target_sdf(name, color, digit, rad, static, ns))
    print(f"Generated 6 target SDFs in {target_dir}")


def generate_pure_aim_world():
    """Ultra-lightweight open RMUL 12x8m shooting arena for high-FPS pure auto-aim (200Hz ODE, 4 outer walls only)."""
    dst_world = os.path.join(
        REPO_ROOT, "pb_sentry/rm_simulation/pb_rm_simulation/world/RMUL_2026_world/RMUL_2026_pure_aim.world"
    )

    world_xml = """<?xml version="1.0"?>
<sdf version="1.6">
  <!-- Ultra-lightweight Open RMUL 2026 Pure Auto-Aim Arena (200Hz ODE, 4 outer walls only, no middle platforms) -->
  <world name="RMUL_2026_pure_aim">
    <gravity>0 0 -9.8</gravity>
    <physics type="ode">
      <max_step_size>0.005</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>200</real_time_update_rate>
    </physics>

    <scene>
      <ambient>0.45 0.46 0.48 1</ambient>
      <background>0.12 0.14 0.17 1</background>
      <shadows>false</shadows>
      <grid>false</grid>
      <origin_visual>false</origin_visual>
    </scene>

    <light type="directional" name="arena_sun">
      <cast_shadows>false</cast_shadows>
      <pose>2.3 -0.5 10.0 0 0 0</pose>
      <diffuse>0.75 0.75 0.75 1</diffuse>
      <specular>0.05 0.05 0.05 1</specular>
      <direction>-0.25 0.20 -0.95</direction>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <pose>2.3 -0.49 0 0 0 0</pose>
      <link name="ground">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>16.0 12.0</size></plane></geometry>
          <surface><friction><ode><mu>0.6</mu><mu2>0.6</mu2></ode></friction></surface>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>12.2 8.2</size></plane></geometry>
          <material>
            <ambient>0.22 0.24 0.26 1</ambient>
            <diffuse>0.28 0.30 0.33 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

    <!-- Open 12.2m x 8.2m shooting range enclosed by 4 outer perimeter walls (middle platforms removed) -->
    <model name="rmul_clean_walls">
      <static>true</static>
      <link name="north_wall">
        <pose>2.3 3.60 0.40 0 0 0</pose>
        <collision name="c"><geometry><box><size>12.4 0.16 0.80</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>12.4 0.16 0.80</size></box></geometry>
          <material><ambient>0.16 0.18 0.20 1</ambient><diffuse>0.22 0.24 0.27 1</diffuse></material>
        </visual>
      </link>
      <link name="south_wall">
        <pose>2.3 -4.58 0.40 0 0 0</pose>
        <collision name="c"><geometry><box><size>12.4 0.16 0.80</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>12.4 0.16 0.80</size></box></geometry>
          <material><ambient>0.16 0.18 0.20 1</ambient><diffuse>0.22 0.24 0.27 1</diffuse></material>
        </visual>
      </link>
      <link name="west_wall">
        <pose>-3.82 -0.49 0.40 0 0 0</pose>
        <collision name="c"><geometry><box><size>0.16 8.34 0.80</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>0.16 8.34 0.80</size></box></geometry>
          <material><ambient>0.16 0.18 0.20 1</ambient><diffuse>0.22 0.24 0.27 1</diffuse></material>
        </visual>
      </link>
      <link name="east_wall">
        <pose>8.42 -0.49 0.40 0 0 0</pose>
        <collision name="c"><geometry><box><size>0.16 8.34 0.80</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>0.16 8.34 0.80</size></box></geometry>
          <material><ambient>0.16 0.18 0.20 1</ambient><diffuse>0.22 0.24 0.27 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- GUI-only 3D ballistic trajectory & GREEN hit / RED miss overlay (0% gzserver cost, 0% camera occlusion) -->
    <model name="sim_ballistics_overlay">
      <static>true</static>
      <pose>0 0 0 0 0 0</pose>
      <link name="link">
        <visual name="overlay_vis">
          <cast_shadows>false</cast_shadows>
          <geometry><box><size>0.001 0.001 0.001</size></box></geometry>
          <material><ambient>0 0 0 0</ambient><diffuse>0 0 0 0</diffuse></material>
          <plugin name="sim_ballistics_visual" filename="libsim_ballistics_visual.so">
            <udp_port>17492</udp_port>
          </plugin>
        </visual>
      </link>
    </model>
  </world>
</sdf>
"""
    with open(dst_world, "w", encoding="utf-8") as f:
        f.write(world_xml)
    print(f"Generated open pure auto-aim world: {dst_world}")



if __name__ == "__main__":
    main()
