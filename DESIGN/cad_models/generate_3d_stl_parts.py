"""
Generates watertight 3D STL CAD models of all components using direct mesh primitives:
1. Central Carbon Fiber Chassis
2. Bare-Die Neuromorphic Chip (FPGA / ASIC)
3. Piezo Bimorph Actuators (Left & Right)
4. Mechanical Halteres with Tungsten Proof Mass Bulbs (Left & Right)
5. Resonant Flapping Wings (Left & Right)
6. Full Multi-Part Robot Assembly STL
"""
import trimesh
import numpy as np

# 1. Carbon Fiber Chassis (Box + Tapered Wedges)
chassis_core = trimesh.creation.box(extents=(5.6, 13.0, 0.40))
chassis_head = trimesh.creation.box(extents=(4.0, 3.5, 0.40))
chassis_head.apply_translation([0, 7.5, 0])
chassis_tail = trimesh.creation.box(extents=(2.0, 4.0, 0.40))
chassis_tail.apply_translation([0, -8.0, 0])
chassis_mesh = trimesh.util.concatenate([chassis_core, chassis_head, chassis_tail])
chassis_mesh.export("DESIGN/cad_models/parts/chassis_carbon_unibody.stl")
print("Exported: DESIGN/cad_models/parts/chassis_carbon_unibody.stl")

# 2. Bare-Die Neuromorphic Chip
chip_box = trimesh.creation.box(extents=(3.2, 2.4, 0.30))
chip_box.apply_translation([0, 0, 0.35])
chip_box.export("DESIGN/cad_models/parts/neuromorphic_fpga_die.stl")
print("Exported: DESIGN/cad_models/parts/neuromorphic_fpga_die.stl")

# 3. Piezo Bimorph Actuators
piezo_l = trimesh.creation.box(extents=(1.2, 13.0, 0.22))
piezo_l.apply_translation([-2.0, -4.5, 0.15])
piezo_l.export("DESIGN/cad_models/parts/piezo_actuator_left.stl")

piezo_r = trimesh.creation.box(extents=(1.2, 13.0, 0.22))
piezo_r.apply_translation([2.0, -4.5, 0.15])
piezo_r.export("DESIGN/cad_models/parts/piezo_actuator_right.stl")
print("Exported: Piezo Bimorph Actuators (Left & Right)")

# 4. Mechanical Halteres (2.5mm Stalk + 0.39mm Tungsten Sphere)
def make_haltere(sign):
    p_base = np.array([sign * 2.8, -1.2, 0.0])
    p_tip = np.array([sign * 5.0, -2.4, -0.6])
    cyl = trimesh.creation.cylinder(radius=0.035, segment=[p_base, p_tip])
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.195)
    sphere.apply_translation(p_tip)
    collar = trimesh.creation.cylinder(radius=0.25, height=0.20)
    collar.apply_translation(p_base)
    return trimesh.util.concatenate([cyl, sphere, collar])

haltere_l = make_haltere(-1)
haltere_l.export("DESIGN/cad_models/parts/mechanical_haltere_left.stl")
haltere_r = make_haltere(1)
haltere_r.export("DESIGN/cad_models/parts/mechanical_haltere_right.stl")
print("Exported: Mechanical Halteres (Left & Right)")

# 5. Wings (Aerodynamic Spar & Foil)
def make_wing(sign):
    p0 = np.array([sign * 3.5, 1.5, 0.05])
    p1 = np.array([sign * 15.0, 3.5, 0.05])
    spar = trimesh.creation.cylinder(radius=0.06, segment=[p0, p1])
    foil = trimesh.creation.box(extents=(11.5, 4.0, 0.03))
    foil.apply_translation([sign * 9.25, 3.2, 0.05])
    hinge = trimesh.creation.box(extents=(0.8, 1.2, 0.15))
    hinge.apply_translation([sign * 3.2, 1.5, 0.0])
    return trimesh.util.concatenate([spar, foil, hinge])

wing_l = make_wing(-1)
wing_l.export("DESIGN/cad_models/parts/resonant_wing_left.stl")
wing_r = make_wing(1)
wing_r.export("DESIGN/cad_models/parts/resonant_wing_right.stl")
print("Exported: Resonant Flapping Wings (Left & Right)")

# 6. Full Assembly
full_robot = trimesh.util.concatenate([
    chassis_mesh, chip_box,
    piezo_l, piezo_r,
    haltere_l, haltere_r,
    wing_l, wing_r
])
full_robot.export("DESIGN/cad_models/assemblies/orthocop_full_robot_assembly.stl")
print("\n[+] SUCCESS: Exported complete 3D assembly STL to:")
print("    DESIGN/cad_models/assemblies/orthocop_full_robot_assembly.stl")
