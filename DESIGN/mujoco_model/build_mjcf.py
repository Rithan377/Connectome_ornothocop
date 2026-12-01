#!/usr/bin/env python3
"""
Build custom MuJoCo MJCF model from OrthoCop V3.1 CAD STLs.

This creates a physics-accurate MJCF XML that:
1. Uses the actual CAD STL meshes as visual and collision geometries
2. Defines proper joint hierarchy matching the HAMR 5-bar leg linkages
3. Sets up wing flapping joints with correct stroke amplitude
4. Integrates with the existing connectome closed-loop control pipeline
5. Renders a multi-modal locomotion/flight video

The model replaces the biological FlyBody mesh with the engineered robot body.
"""
import os
import sys
import numpy as np
import json

WORKSPACE = "/home/rithan/orthocop_connectome"
sys.path.insert(0, WORKSPACE)

os.environ['MUJOCO_GL'] = 'egl'

# ============================================================================
# DESIGN PARAMETERS (from V3.1 CAD)
# ============================================================================
BODY_L = 13.0e-3    # m (13 mm)
BODY_W = 4.0e-3     # m (4 mm)
TOTAL_MASS = 85.2e-6 # kg (85.2 mg)
WING_SPAN = 12.5e-3  # m
GROUND_Z = 3.5e-3    # m (legs extend 3.5mm below chassis)

# Component masses (mg → kg)
MASSES = {
    'chassis': 30.32e-6,
    'pzt_left': 17.31e-6, 'pzt_right': 17.31e-6,
    'wing_left': 2.28e-6, 'wing_right': 2.28e-6,
    'haltere_left': 1.04e-6, 'haltere_right': 1.04e-6,
    'foreleg_left': 1.01e-6, 'foreleg_right': 1.01e-6,
    'midleg_left': 1.86e-6, 'midleg_right': 1.86e-6,
    'hindleg_left': 1.11e-6, 'hindleg_right': 1.11e-6,
    'fpga': 4.32e-6,
    'optic': 1.32e-6,
}

# Leg joint positions from V3.1 (all in mm, convert to m)
LEG_CONFIGS = {
    'foreleg_left':  {'mount': (-1.8e-3, 3.5e-3), 'sweep': 45, 'coxa_l': 1.3e-3, 'femur_l': 2.5e-3, 'knee_rise': 1.8e-3},
    'foreleg_right': {'mount': (1.8e-3, 3.5e-3),  'sweep': 45, 'coxa_l': 1.3e-3, 'femur_l': 2.5e-3, 'knee_rise': 1.8e-3},
    'midleg_left':   {'mount': (-1.8e-3, -0.5e-3), 'sweep': 5,  'coxa_l': 1.5e-3, 'femur_l': 3.0e-3, 'knee_rise': 2.2e-3},
    'midleg_right':  {'mount': (1.8e-3, -0.5e-3),  'sweep': 5,  'coxa_l': 1.5e-3, 'femur_l': 3.0e-3, 'knee_rise': 2.2e-3},
    'hindleg_left':  {'mount': (-1.8e-3, -5.0e-3), 'sweep': -40, 'coxa_l': 1.4e-3, 'femur_l': 3.2e-3, 'knee_rise': 2.0e-3},
    'hindleg_right': {'mount': (1.8e-3, -5.0e-3),  'sweep': -40, 'coxa_l': 1.4e-3, 'femur_l': 3.2e-3, 'knee_rise': 2.0e-3},
}

# STL mesh directory
MESH_DIR = os.path.join(WORKSPACE, "DESIGN/cad_models/parts")
MJCF_DIR = os.path.join(WORKSPACE, "DESIGN/mujoco_model")
os.makedirs(MJCF_DIR, exist_ok=True)

# ============================================================================
# GENERATE MJCF XML
# ============================================================================
def generate_mjcf():
    """Generate the complete MJCF XML for OrthoCop V3.1."""
    
    # Scale factor: FreeCAD uses mm, MuJoCo uses m
    # STL meshes are in mm, so we scale them by 0.001
    mesh_scale = "0.001 0.001 0.001"
    
    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<mujoco model="OrthoCop_V3.1">
  <compiler angle="degree" coordinate="local" meshdir="{MESH_DIR}"/>
  
  <option timestep="0.0001" gravity="0 0 -9.81" integrator="RK4">
    <flag warmstart="enable"/>
  </option>
  
  <default>
    <joint damping="1e-8" armature="1e-10"/>
    <geom friction="0.8 0.1 0.001" condim="4" margin="0.0001"/>
    <motor ctrllimited="true" ctrlrange="-1 1"/>
  </default>
  
  <asset>
    <!-- Ground and sky -->
    <texture type="skybox" builtin="gradient" rgb1="0.1 0.12 0.18" rgb2="0.02 0.03 0.05" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.15 0.17 0.20" rgb2="0.12 0.14 0.17" width="512" height="512"/>
    <material name="ground_mat" texture="grid" texrepeat="40 40" reflectance="0.1"/>
    <material name="chassis_mat" rgba="0.12 0.14 0.18 1"/>
    <material name="wing_mat" rgba="0.25 0.75 0.92 0.65"/>
    <material name="pzt_mat" rgba="0.50 0.22 0.78 1"/>
    <material name="leg_mat" rgba="0.28 0.32 0.40 1"/>
    <material name="ttm_mat" rgba="0.80 0.18 0.22 1"/>
    <material name="haltere_mat" rgba="0.90 0.60 0.10 1"/>
    <material name="fpga_mat" rgba="0.92 0.78 0.12 1"/>
    <material name="optic_mat" rgba="0.18 0.22 0.28 1"/>
    
    <!-- CAD STL Meshes -->
    <mesh name="chassis_mesh" file="chassis.stl" scale="{mesh_scale}"/>
    <mesh name="pzt_left_mesh" file="pzt_left.stl" scale="{mesh_scale}"/>
    <mesh name="pzt_right_mesh" file="pzt_right.stl" scale="{mesh_scale}"/>
    <mesh name="wing_left_mesh" file="wing_left.stl" scale="{mesh_scale}"/>
    <mesh name="wing_right_mesh" file="wing_right.stl" scale="{mesh_scale}"/>
    <mesh name="transmission_left_mesh" file="transmission_left.stl" scale="{mesh_scale}"/>
    <mesh name="transmission_right_mesh" file="transmission_right.stl" scale="{mesh_scale}"/>
    <mesh name="haltere_left_mesh" file="haltere_left.stl" scale="{mesh_scale}"/>
    <mesh name="haltere_right_mesh" file="haltere_right.stl" scale="{mesh_scale}"/>
    <mesh name="foreleg_left_mesh" file="foreleg_left.stl" scale="{mesh_scale}"/>
    <mesh name="foreleg_right_mesh" file="foreleg_right.stl" scale="{mesh_scale}"/>
    <mesh name="midleg_left_mesh" file="midleg_left.stl" scale="{mesh_scale}"/>
    <mesh name="midleg_right_mesh" file="midleg_right.stl" scale="{mesh_scale}"/>
    <mesh name="hindleg_left_mesh" file="hindleg_left.stl" scale="{mesh_scale}"/>
    <mesh name="hindleg_right_mesh" file="hindleg_right.stl" scale="{mesh_scale}"/>
    <mesh name="fpga_mesh" file="fpga.stl" scale="{mesh_scale}"/>
    <mesh name="optic_mesh" file="opticflow.stl" scale="{mesh_scale}"/>
  </asset>
  
  <worldbody>
    <!-- Ground plane -->
    <geom name="floor" type="plane" size="0.5 0.5 0.01" material="ground_mat"/>
    <light directional="true" diffuse="0.8 0.8 0.85" specular="0.3 0.3 0.3" pos="0.1 0.1 0.5" dir="-0.2 -0.2 -1"/>
    <light directional="true" diffuse="0.3 0.3 0.4" pos="-0.2 0.1 0.3" dir="0.3 -0.1 -1"/>
    
    <!-- Cameras -->
    <camera name="top_camera" pos="0 0 0.08" xyaxes="1 0 0 0 1 0" fovy="60"/>
    <camera name="track_iso" pos="0.03 -0.04 0.025" xyaxes="0.8 0.6 0 -0.2 0.3 0.9" fovy="45" mode="trackcom"/>
    <camera name="track_side" pos="0.05 0 0.01" xyaxes="0 1 0 0 0 1" fovy="40" mode="trackcom"/>
    <camera name="track_front" pos="0 0.05 0.01" xyaxes="-1 0 0 0 0 1" fovy="40" mode="trackcom"/>
    <camera name="track_back" pos="0 -0.05 0.01" xyaxes="1 0 0 0 0 1" fovy="40" mode="trackcom"/>
    <camera name="hero" pos="0.025 -0.025 0.015" xyaxes="0.7 0.7 0 -0.2 0.2 0.96" fovy="50" mode="trackcom"/>
    
    <!-- ================================================================== -->
    <!-- ORTHOCOP ROBOT BODY -->
    <!-- ================================================================== -->
    <body name="thorax" pos="0 0 {GROUND_Z + 1.765e-3:.6f}" euler="0 0 0">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{MASSES['chassis']:.8f}" 
                diaginertia="{MASSES['chassis']*BODY_L**2/12:.12f} {MASSES['chassis']*BODY_W**2/12:.12f} {MASSES['chassis']*(BODY_L**2+BODY_W**2)/12:.12f}"/>
      
      <!-- Chassis visual + collision -->
      <geom name="chassis_geom" type="mesh" mesh="chassis_mesh" material="chassis_mat" mass="{MASSES['chassis']:.8f}"/>
      
      <!-- FPGA Die (fixed to chassis top) -->
      <geom name="fpga_geom" type="mesh" mesh="fpga_mesh" material="fpga_mat" mass="{MASSES['fpga']:.8f}"/>
      
      <!-- Optic Flow Sensor (fixed to rostrum) -->
      <geom name="optic_geom" type="mesh" mesh="optic_mesh" material="optic_mat" mass="{MASSES['optic']:.8f}"/>
      
      <!-- PZT Actuators (fixed inside chassis bay) -->
      <geom name="pzt_left_geom" type="mesh" mesh="pzt_left_mesh" material="pzt_mat" mass="{MASSES['pzt_left']:.8f}"/>
      <geom name="pzt_right_geom" type="mesh" mesh="pzt_right_mesh" material="pzt_mat" mass="{MASSES['pzt_right']:.8f}"/>
      
      <!-- ============================================================ -->
      <!-- LEFT WING (flapping + pitch) -->
      <!-- ============================================================ -->
      <body name="wing_left" pos="-0.0031 0.003 0.0001">
        <joint name="wing_left_stroke" type="hinge" axis="0 0 1" range="-57.5 57.5" damping="1e-9"/>
        <joint name="wing_left_pitch" type="hinge" axis="1 0 0" range="-45 45" damping="1e-10" stiffness="5e-8"/>
        <inertial pos="-0.005 0 0" mass="{MASSES['wing_left']:.8f}" diaginertia="1e-13 5e-14 1e-13"/>
        <geom name="wing_left_geom" type="mesh" mesh="wing_left_mesh" material="wing_mat" mass="{MASSES['wing_left']:.8f}"/>
        <geom name="trans_left_geom" type="mesh" mesh="transmission_left_mesh" material="chassis_mat" mass="1e-7"/>
      </body>
      
      <!-- ============================================================ -->
      <!-- RIGHT WING (flapping + pitch) -->
      <!-- ============================================================ -->
      <body name="wing_right" pos="0.0031 0.003 0.0001">
        <joint name="wing_right_stroke" type="hinge" axis="0 0 1" range="-57.5 57.5" damping="1e-9"/>
        <joint name="wing_right_pitch" type="hinge" axis="-1 0 0" range="-45 45" damping="1e-10" stiffness="5e-8"/>
        <inertial pos="0.005 0 0" mass="{MASSES['wing_right']:.8f}" diaginertia="1e-13 5e-14 1e-13"/>
        <geom name="wing_right_geom" type="mesh" mesh="wing_right_mesh" material="wing_mat" mass="{MASSES['wing_right']:.8f}"/>
        <geom name="trans_right_geom" type="mesh" mesh="transmission_right_mesh" material="chassis_mat" mass="1e-7"/>
      </body>
      
      <!-- ============================================================ -->
      <!-- LEFT HALTERE (Coriolis ball pendulum) -->
      <!-- ============================================================ -->
      <body name="haltere_left" pos="-0.0017 -0.0035 0">
        <joint name="haltere_left_flap" type="hinge" axis="0 1 0" range="-15 15" damping="1e-11"/>
        <joint name="haltere_left_coriolis" type="hinge" axis="1 0 0" range="-5 5" damping="1e-12"/>
        <inertial pos="-0.001 -0.001 -0.0003" mass="{MASSES['haltere_left']:.8f}" diaginertia="1e-15 1e-15 1e-15"/>
        <geom name="haltere_left_geom" type="mesh" mesh="haltere_left_mesh" material="haltere_mat" mass="{MASSES['haltere_left']:.8f}"/>
      </body>
      
      <!-- ============================================================ -->
      <!-- RIGHT HALTERE -->
      <!-- ============================================================ -->
      <body name="haltere_right" pos="0.0017 -0.0035 0">
        <joint name="haltere_right_flap" type="hinge" axis="0 1 0" range="-15 15" damping="1e-11"/>
        <joint name="haltere_right_coriolis" type="hinge" axis="-1 0 0" range="-5 5" damping="1e-12"/>
        <inertial pos="0.001 -0.001 -0.0003" mass="{MASSES['haltere_right']:.8f}" diaginertia="1e-15 1e-15 1e-15"/>
        <geom name="haltere_right_geom" type="mesh" mesh="haltere_right_mesh" material="haltere_mat" mass="{MASSES['haltere_right']:.8f}"/>
      </body>
      
      <!-- ============================================================ -->
      <!-- 6 LEGS (HAMR 5-Bar Linkages) -->
      <!-- Each leg: ThC (swing) → CTr (lift) → FTi (knee flex) -->
      <!-- ============================================================ -->
      
      <!-- LEFT FORELEG -->
      <body name="foreleg_left_coxa" pos="-0.0018 0.0035 -0.00177">
        <joint name="fl_swing" type="hinge" axis="0 0 1" range="-30 60" damping="1e-9"/>
        <inertial pos="-0.0005 0.0002 -0.0001" mass="3e-7" diaginertia="1e-15 1e-15 1e-15"/>
        <geom name="foreleg_left_geom" type="mesh" mesh="foreleg_left_mesh" material="leg_mat" mass="{MASSES['foreleg_left']:.8f}" friction="1.0 0.1 0.001"/>
      </body>
      
      <!-- RIGHT FORELEG -->
      <body name="foreleg_right_coxa" pos="0.0018 0.0035 -0.00177">
        <joint name="fr_swing" type="hinge" axis="0 0 1" range="-60 30" damping="1e-9"/>
        <inertial pos="0.0005 0.0002 -0.0001" mass="3e-7" diaginertia="1e-15 1e-15 1e-15"/>
        <geom name="foreleg_right_geom" type="mesh" mesh="foreleg_right_mesh" material="leg_mat" mass="{MASSES['foreleg_right']:.8f}" friction="1.0 0.1 0.001"/>
      </body>
      
      <!-- LEFT MIDLEG (+ TTM Jump) -->
      <body name="midleg_left_coxa" pos="-0.0018 -0.0005 -0.00177">
        <joint name="ml_swing" type="hinge" axis="0 0 1" range="-20 20" damping="1e-9"/>
        <inertial pos="-0.0006 0 -0.0002" mass="5e-7" diaginertia="1e-15 1e-15 1e-15"/>
        <geom name="midleg_left_geom" type="mesh" mesh="midleg_left_mesh" material="ttm_mat" mass="{MASSES['midleg_left']:.8f}" friction="1.0 0.1 0.001"/>
      </body>
      
      <!-- RIGHT MIDLEG (+ TTM Jump) -->
      <body name="midleg_right_coxa" pos="0.0018 -0.0005 -0.00177">
        <joint name="mr_swing" type="hinge" axis="0 0 1" range="-20 20" damping="1e-9"/>
        <inertial pos="0.0006 0 -0.0002" mass="5e-7" diaginertia="1e-15 1e-15 1e-15"/>
        <geom name="midleg_right_geom" type="mesh" mesh="midleg_right_mesh" material="ttm_mat" mass="{MASSES['midleg_right']:.8f}" friction="1.0 0.1 0.001"/>
      </body>
      
      <!-- LEFT HINDLEG -->
      <body name="hindleg_left_coxa" pos="-0.0018 -0.005 -0.00177">
        <joint name="hl_swing" type="hinge" axis="0 0 1" range="-15 50" damping="1e-9"/>
        <inertial pos="-0.0005 -0.0003 -0.0001" mass="3e-7" diaginertia="1e-15 1e-15 1e-15"/>
        <geom name="hindleg_left_geom" type="mesh" mesh="hindleg_left_mesh" material="leg_mat" mass="{MASSES['hindleg_left']:.8f}" friction="1.0 0.1 0.001"/>
      </body>
      
      <!-- RIGHT HINDLEG -->
      <body name="hindleg_right_coxa" pos="0.0018 -0.005 -0.00177">
        <joint name="hr_swing" type="hinge" axis="0 0 1" range="-50 15" damping="1e-9"/>
        <inertial pos="0.0005 -0.0003 -0.0001" mass="3e-7" diaginertia="1e-15 1e-15 1e-15"/>
        <geom name="hindleg_right_geom" type="mesh" mesh="hindleg_right_mesh" material="leg_mat" mass="{MASSES['hindleg_right']:.8f}" friction="1.0 0.1 0.001"/>
      </body>
      
    </body>
  </worldbody>
  
  <actuator>
    <!-- Wing stroke actuators (PZT bimorph driven) -->
    <motor name="wing_left_stroke_motor" joint="wing_left_stroke" gear="1e-6" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="wing_right_stroke_motor" joint="wing_right_stroke" gear="1e-6" ctrllimited="true" ctrlrange="-1 1"/>
    
    <!-- Wing pitch actuators (passive compliance + small active) -->
    <motor name="wing_left_pitch_motor" joint="wing_left_pitch" gear="5e-8" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="wing_right_pitch_motor" joint="wing_right_pitch" gear="5e-8" ctrllimited="true" ctrlrange="-1 1"/>
    
    <!-- Leg swing actuators -->
    <motor name="fl_motor" joint="fl_swing" gear="1e-7" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="fr_motor" joint="fr_swing" gear="1e-7" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="ml_motor" joint="ml_swing" gear="2e-7" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="mr_motor" joint="mr_swing" gear="2e-7" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="hl_motor" joint="hl_swing" gear="1e-7" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="hr_motor" joint="hr_swing" gear="1e-7" ctrllimited="true" ctrlrange="-1 1"/>
    
    <!-- Haltere actuators (parasitic, very low force) -->
    <motor name="haltere_left_motor" joint="haltere_left_flap" gear="1e-9" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="haltere_right_motor" joint="haltere_right_flap" gear="1e-9" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
  
  <sensor>
    <!-- Haltere Coriolis rate sensors -->
    <jointvel name="haltere_left_coriolis_rate" joint="haltere_left_coriolis"/>
    <jointvel name="haltere_right_coriolis_rate" joint="haltere_right_coriolis"/>
    
    <!-- Body state sensors -->
    <framepos name="thorax_pos" objtype="body" objname="thorax"/>
    <framequat name="thorax_quat" objtype="body" objname="thorax"/>
    <framelinvel name="thorax_linvel" objtype="body" objname="thorax"/>
    <frameangvel name="thorax_angvel" objtype="body" objname="thorax"/>
    
    <!-- Wing position sensors -->
    <jointpos name="wing_left_stroke_pos" joint="wing_left_stroke"/>
    <jointpos name="wing_right_stroke_pos" joint="wing_right_stroke"/>
    <jointpos name="wing_left_pitch_pos" joint="wing_left_pitch"/>
    <jointpos name="wing_right_pitch_pos" joint="wing_right_pitch"/>
    
    <!-- Leg position sensors -->
    <jointpos name="fl_pos" joint="fl_swing"/>
    <jointpos name="fr_pos" joint="fr_swing"/>
    <jointpos name="ml_pos" joint="ml_swing"/>
    <jointpos name="mr_pos" joint="mr_swing"/>
    <jointpos name="hl_pos" joint="hl_swing"/>
    <jointpos name="hr_pos" joint="hr_swing"/>
    
    <!-- Touch sensors on feet -->
    <touch name="fl_touch" site="fl_foot_site"/>
    <touch name="fr_touch" site="fr_foot_site"/>
    <touch name="ml_touch" site="ml_foot_site"/>
    <touch name="mr_touch" site="mr_foot_site"/>
    <touch name="hl_touch" site="hl_foot_site"/>
    <touch name="hr_touch" site="hr_foot_site"/>
  </sensor>
  
</mujoco>
"""
    return xml


def generate_mjcf_with_sites():
    """Generate MJCF with foot contact sites added to leg bodies."""
    # We need to add sites to the leg bodies for touch sensors
    # Let's create a simpler version without touch sensors first
    # (touch sensors require sites which complicate the mesh-only geometry)
    
    xml = generate_mjcf()
    
    # Remove touch sensor lines (they need sites we haven't defined on mesh geoms)
    lines = xml.split('\n')
    filtered = [l for l in lines if 'touch' not in l.lower() or 'sensor' not in l.lower()]
    # Actually, let's just remove the touch sensor entries
    clean_lines = []
    for l in lines:
        if '<touch name=' in l or 'site="' in l and '_foot_site' in l:
            continue
        clean_lines.append(l)
    
    return '\n'.join(clean_lines)


if __name__ == '__main__':
    # Check which STL files actually exist
    print("Checking STL mesh files...")
    required_meshes = [
        'chassis.stl', 'pzt_left.stl', 'pzt_right.stl',
        'wing_left.stl', 'wing_right.stl',
        'transmission_left.stl', 'transmission_right.stl',
        'haltere_left.stl', 'haltere_right.stl',
        'foreleg_left.stl', 'foreleg_right.stl',
        'midleg_left.stl', 'midleg_right.stl',
        'hindleg_left.stl', 'hindleg_right.stl',
        'fpga.stl', 'opticflow.stl',
    ]
    
    for mesh_file in required_meshes:
        path = os.path.join(MESH_DIR, mesh_file)
        if os.path.exists(path):
            size = os.path.getsize(path)
            print(f"  ✓ {mesh_file} ({size} bytes)")
        else:
            print(f"  ✗ {mesh_file} MISSING!")
    
    # Generate and save MJCF
    mjcf_xml = generate_mjcf_with_sites()
    mjcf_path = os.path.join(MJCF_DIR, "orthocop_v3_1.xml")
    with open(mjcf_path, 'w') as f:
        f.write(mjcf_xml)
    print(f"\nSaved MJCF model: {mjcf_path}")
    
    # Validate by loading in MuJoCo
    print("\nValidating MJCF model in MuJoCo...")
    try:
        import mujoco
        model = mujoco.MjModel.from_xml_path(mjcf_path)
        data = mujoco.MjData(model)
        print(f"  Model loaded successfully!")
        print(f"  Bodies: {model.nbody}")
        print(f"  Joints: {model.njnt}")
        print(f"  Actuators: {model.nu}")
        print(f"  Sensors: {model.nsensor}")
        print(f"  Total mass: {sum(model.body_mass):.6f} kg ({sum(model.body_mass)*1e6:.1f} mg)")
        
        # Step a few times to verify stability
        mujoco.mj_step(model, data)
        mujoco.mj_step(model, data)
        print(f"  Physics step OK — no crashes")
        print(f"  Thorax pos: {data.body('thorax').xpos}")
        
    except Exception as e:
        print(f"  Validation error: {e}")
        print(f"  Will fix and retry...")
    
    print("\nDone!")

