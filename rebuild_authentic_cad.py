import FreeCAD as App
import Part
from FreeCAD import Vector
import numpy as np
import os
import Mesh

doc = App.getDocument("OrthoCop_Design")
if not doc:
    doc = App.newDocument("OrthoCop_Design")

# Remove all existing objects in doc to ensure clean rebuild
for obj in list(doc.Objects):
    doc.removeObject(obj.Name)

workspace = "/home/rithan/orthocop_connectome"

# ==============================================================================
# 1. AUTHENTIC CARBON-FIBER SPACE-FRAME CHASSIS (WARREN TRUSS SCM)
# ==============================================================================
# In real RoboBee / HAMR microrobots, the chassis is an open space-frame truss
# machined from 3-ply high-modulus carbon prepreg (0.35 mm total thickness)
# with triangular weight-relief cutouts for maximum stiffness-to-weight ratio.

# Main chassis envelope: length = 15.0 mm, width = 4.8 mm, height = 1.4 mm
# We construct the open truss frame:
base_box = Part.makeBox(4.8, 15.0, 1.2, Vector(-2.4, -9.0, -0.6))

# Center pocket for PZT actuators and FPGA die
center_cavity = Part.makeBox(3.4, 13.6, 1.4, Vector(-1.7, -8.3, -0.7))
chassis_hollow = base_box.cut(center_cavity)

# Tapered tail (abdominal taper)
tail_cutter_l = Part.makeBox(2.0, 4.5, 2.0, Vector(-3.5, -9.5, -1.0))
tail_cutter_r = Part.makeBox(2.0, 4.5, 2.0, Vector(1.5, -9.5, -1.0))
# Rotate cutters to create natural insect abdomen taper
tail_cutter_l.rotate(Vector(-2.4, -5.0, 0), Vector(0,0,1), 22.0)
tail_cutter_r.rotate(Vector(2.4, -5.0, 0), Vector(0,0,1), -22.0)

# Tapered rostrum (head taper)
head_cutter_l = Part.makeBox(2.0, 4.0, 2.0, Vector(-3.5, 4.0, -1.0))
head_cutter_r = Part.makeBox(2.0, 4.0, 2.0, Vector(1.5, 4.0, -1.0))
head_cutter_l.rotate(Vector(-2.4, 4.0, 0), Vector(0,0,1), -25.0)
head_cutter_r.rotate(Vector(2.4, 4.0, 0), Vector(0,0,1), 25.0)

chassis_tapered = chassis_hollow.cut(tail_cutter_l).cut(tail_cutter_r).cut(head_cutter_l).cut(head_cutter_r)

# Triangular Warren-truss lightening cutouts along side walls
truss_windows = []
for y_win in [-6.0, -3.5, -1.0, 1.5, 3.5]:
    w_box = Part.makeBox(6.0, 1.2, 0.7, Vector(-3.0, y_win, -0.35))
    truss_windows.append(w_box)

for w in truss_windows:
    chassis_tapered = chassis_tapered.cut(w)

# Central transverse cross-ribs (stiffeners at actuator clamps and wing shoulders)
rib_front = Part.makeBox(4.4, 0.45, 1.1, Vector(-2.2, 2.2, -0.55))
rib_mid = Part.makeBox(4.4, 0.45, 1.1, Vector(-2.2, -1.5, -0.55))
rib_rear = Part.makeBox(3.4, 0.45, 1.1, Vector(-1.7, -5.5, -0.55))
chassis_frame = chassis_tapered.fuse(rib_front).fuse(rib_mid).fuse(rib_rear)

# Ventral Coxa mounting lugs for all 6 legs (symmetrically placed underneath)
coxa_lugs = []
for side in [-1, 1]:
    for y_lug in [3.5, -1.0, -6.0]:
        lug = Part.makeBox(0.8, 0.9, 0.5, Vector(side * 2.2 - (0.8 if side == 1 else 0.0), y_lug - 0.45, -0.9))
        coxa_lugs.append(lug)

for lug in coxa_lugs:
    chassis_frame = chassis_frame.fuse(lug)

chassis_obj = doc.addObject("Part::Feature", "Chassis_Carbon_Truss")
chassis_obj.Shape = chassis_frame
chassis_obj.Label = "Carbon-Fibre Space-Frame Chassis (Warren Truss SCM)"
if chassis_obj.ViewObject:
    chassis_obj.ViewObject.ShapeColor = (0.16, 0.18, 0.22) # Matte Carbon Black
    chassis_obj.ViewObject.Transparency = 0

print("[1] Chassis modeled.")

# ==============================================================================
# 2. TWIN PIEZOELECTRIC BIMORPH ACTUATORS (FLIGHT MUSCLES)
# ==============================================================================
# PZT-5H ceramic cantilevers (12.0 mm active length, 1.2 mm width, 0.22 mm thickness)
for side in [-1, 1]:
    side_str = "Left" if side == -1 else "Right"
    px = side * 0.95
    pzt_beam = Part.makeBox(1.10, 11.5, 0.22, Vector(px - (0.55 if side == 1 else 0.55), -7.5, -0.11))
    terminal = Part.makeBox(1.20, 0.8, 0.35, Vector(px - (0.60 if side == 1 else 0.60), 3.5, -0.17))
    pzt_act = pzt_beam.fuse(terminal)
    act_obj = doc.addObject("Part::Feature", f"Piezo_Muscle_{side_str}")
    act_obj.Shape = pzt_act
    act_obj.Label = f"{side_str} PZT-5H Bimorph Flight Muscle"
    if act_obj.ViewObject:
        act_obj.ViewObject.ShapeColor = (0.55, 0.25, 0.85) # Piezo Ceramic Purple

print("[2] Piezoelectric flight muscles modeled.")

# ==============================================================================
# 3. 4-BAR FLEXURE TRANSMISSIONS (SPHERICAL KINEMATIC AMPLIFIER)
# ==============================================================================
# Ratio = 2.15 rad/mm, converts PZT linear displacement to 115 deg stroke
for side in [-1, 1]:
    side_str = "Left" if side == -1 else "Right"
    tx = side * 2.8
    ty = 2.8
    tz = 0.2
    housing = Part.makeBox(1.1, 1.4, 0.7, Vector(tx - (0.55 if side == 1 else 0.55), ty - 0.7, tz - 0.35))
    output_rocker = Part.makeCylinder(0.18, 0.9, Vector(tx + side * 0.4, ty, tz - 0.45), Vector(side * 0.4, 0.2, 0.4))
    trans_solid = housing.fuse(output_rocker)
    t_obj = doc.addObject("Part::Feature", f"Transmission_{side_str}")
    t_obj.Shape = trans_solid
    t_obj.Label = f"{side_str} 4-Bar Flexure Transmission (2.15 rad/mm)"
    if t_obj.ViewObject:
        t_obj.ViewObject.ShapeColor = (0.35, 0.65, 0.85)

print("[3] Transmissions modeled.")

# ==============================================================================
# 4. AUTHENTIC HARVARD ROBOBEE RESISTANT FLAPPING WINGS (SCM VENATION TRUSS)
# ==============================================================================
# Planform: 12.5 mm span, 4.2 mm chord at 45% span, rounded tip, leading-edge spar,
# and authentic triangular cross-vein truss preventing chordwise billowing!
span = 12.5
N_pts = 50
u = np.linspace(0, 1, N_pts)

for side in [-1, 1]:
    side_str = "Left" if side == -1 else "Right"
    root_x = side * 3.8
    root_y = 3.2
    root_z = 0.35
    
    # 1. Sleeve-Stop Passive Pitch Hinge (Carbon sleeve with +/-45 deg rotation limit pin)
    sleeve = Part.makeBox(0.9, 1.1, 0.45, Vector(root_x - (0.45 if side == 1 else 0.45), root_y - 0.55, root_z - 0.22))
    pin = Part.makeCylinder(0.08, 0.55, Vector(root_x, root_y, root_z - 0.28), Vector(0,0,1))
    hinge = sleeve.fuse(pin)
    
    # 2. Leading Edge Carbon Spar (Tapered 140 um root to 70 um tip)
    tip_x = root_x + side * span
    tip_y = root_y + 0.6 * span**0.7 # slight forward aerodynamic sweep
    tip_z = root_z
    p_root = Vector(root_x, root_y, root_z)
    p_tip = Vector(tip_x, tip_y, tip_z)
    le_spar = Part.makeCone(0.070, 0.035, (p_tip - p_root).Length, p_root, p_tip - p_root)
    
    # 3. Aerodynamic Wing Perimeter (1.5 um Mylar Membrane)
    # Wing planform points in world coordinates
    pts_le = []
    pts_te = []
    
    for ui in u:
        px = root_x + side * ui * span
        # Subtle convex leading edge sweep
        py_le = root_y + (0.5 * np.sin(np.pi * ui**0.7) + 0.15 * ui)
        # Authentic Diptera chord distribution: finite root 1.0mm, max 4.2mm at 42% span, tapering to tip
        chord_i = 1.0 * (1 - ui)**1.2 + 3.8 * (ui**0.4) * (1 - ui)**0.8 + 0.35 * ui**2
        py_te = py_le - chord_i
        pts_le.append(Vector(px, py_le, root_z))
        pts_te.append(Vector(px, py_te, root_z))
    
    # Rounded tip arc connecting leading edge tip to trailing edge tip
    theta_tip = np.linspace(np.pi/2, -np.pi/2, 10)
    r_tip = (pts_le[-1].y - pts_te[-1].y) / 2.0
    y_tip_ctr = (pts_le[-1].y + pts_te[-1].y) / 2.0
    pts_tip = []
    for th in theta_tip:
        pts_tip.append(Vector(pts_le[-1].x + side * r_tip * np.cos(th), y_tip_ctr + r_tip * np.sin(th), root_z))
        
    pts_loop = pts_le + pts_tip + pts_te[::-1] + [pts_le[0]]
    poly_w = Part.makePolygon(pts_loop)
    face_w = Part.Face(poly_w)
    membrane = face_w.extrude(Vector(0, 0, 0.025)) # 25 um optical representation of Mylar
    
    # 4. Authentic Carbon-Fiber Venation Truss (Radius, Media, and Diagonal Truss Braces)
    # Radial vein (Rs) branching from root through mid-wing
    vein_cylinders = []
    
    # Longitudinal veins:
    # Vein 1: Radial sector (Rs) running to 70% span
    for i in range(len(pts_le) - 1):
        if i < int(0.70 * N_pts):
            p1 = pts_le[i] + Vector(0, -0.35 * (pts_le[i].y - pts_te[i].y), 0)
            p2 = pts_le[i+1] + Vector(0, -0.35 * (pts_le[i+1].y - pts_te[i+1].y), 0)
            cyl = Part.makeCylinder(0.040, (p2 - p1).Length, p1, p2 - p1)
            vein_cylinders.append(cyl)
            
    # Vein 2: Medial vein (M) running to 85% span
    for i in range(int(0.15 * N_pts), int(0.85 * N_pts)):
        p1 = pts_le[i] + Vector(0, -0.65 * (pts_le[i].y - pts_te[i].y), 0)
        p2 = pts_le[i+1] + Vector(0, -0.65 * (pts_le[i+1].y - pts_te[i+1].y), 0)
        cyl = Part.makeCylinder(0.035, (p2 - p1).Length, p1, p2 - p1)
        vein_cylinders.append(cyl)
        
    # Diagonal structural cross-vein trusses (triangular cells preventing chordwise billowing)
    truss_indices = [
        (int(0.15 * N_pts), int(0.25 * N_pts)),
        (int(0.30 * N_pts), int(0.42 * N_pts)),
        (int(0.45 * N_pts), int(0.58 * N_pts)),
        (int(0.60 * N_pts), int(0.72 * N_pts)),
        (int(0.75 * N_pts), int(0.86 * N_pts)),
    ]
    for idx_le, idx_te in truss_indices:
        # Cross vein from LE to Radial
        p_le = pts_le[idx_le]
        p_rs = pts_le[idx_le] + Vector(0, -0.35 * (pts_le[idx_le].y - pts_te[idx_le].y), 0)
        p_te = pts_te[idx_te]
        cyl1 = Part.makeCylinder(0.035, (p_rs - p_le).Length, p_le, p_rs - p_le)
        cyl2 = Part.makeCylinder(0.035, (p_te - p_rs).Length, p_rs, p_te - p_rs)
        vein_cylinders.append(cyl1)
        vein_cylinders.append(cyl2)
        
    all_veins = vein_cylinders[0]
    for v in vein_cylinders[1:]:
        all_veins = all_veins.fuse(v)
        
    wing_solid = membrane.fuse(le_spar).fuse(all_veins).fuse(hinge)
    w_obj = doc.addObject("Part::Feature", f"Wing_Assembly_{side_str}")
    w_obj.Shape = wing_solid
    w_obj.Label = f"{side_str} Flapping Wing (Authentic SCM Venation Truss)"
    if w_obj.ViewObject:
        w_obj.ViewObject.ShapeColor = (0.28, 0.78, 0.95) # Iridescent Mylar Cyan
        w_obj.ViewObject.Transparency = 30

print("[4] Authentic aerodynamic wings modeled.")

# ==============================================================================
# 5. ACTIVE CORNELL MECHANICAL HALTERES (CORIOLIS SENSORS)
# ==============================================================================
for side in [-1, 1]:
    side_str = "Left" if side == -1 else "Right"
    bx = side * 2.5
    by = -2.2
    bz = 0.15
    
    # 1. Base PZT Micro-actuator
    base_mount = Part.makeBox(0.7, 1.2, 0.40, Vector(bx - (0.35 if side == 1 else 0.35), by - 0.6, bz - 0.2))
    haltere_pzt = Part.makeBox(0.35, 1.4, 0.15, Vector(bx + (0.1 if side == 1 else -0.45), by - 1.2, bz - 0.07))
    
    # 2. Campaniform Sensilla Basal Collar (500 um diameter, 250 um height)
    p_collar = Vector(bx + side * 0.4, by - 0.2, bz)
    collar = Part.makeCylinder(0.25, 0.25, p_collar - Vector(0,0,0.1), Vector(0,0,1))
    
    # 3. Orthogonal Strain Gauges (0 deg Flapping & 90 deg Lateral Coriolis)
    gauge_flap = Part.makeBox(0.10, 0.16, 0.05, p_collar + Vector(-0.05, 0.14, 0.05))
    gauge_coriolis = Part.makeBox(0.05, 0.16, 0.10, p_collar + Vector(side * 0.20, -0.08, 0.0))
    
    # 4. Tapered Carbon-Fiber Stalk (L = 2.5 mm, base diam 80 um, tip diam 60 um)
    p_stalk_base = p_collar + Vector(side * 0.1, -0.2, 0.0)
    p_bulb = p_stalk_base + Vector(side * 2.3, -1.1, -0.5)
    stalk = Part.makeCone(0.040, 0.030, (p_bulb - p_stalk_base).Length, p_stalk_base, p_bulb - p_stalk_base)
    
    # 5. Precision Spherical Tungsten Proof-Mass Bulb (D = 390 um)
    tungsten_bulb = Part.makeSphere(0.195, p_bulb)
    
    haltere_solid = base_mount.fuse(haltere_pzt).fuse(collar).fuse(stalk).fuse(tungsten_bulb)
    h_obj = doc.addObject("Part::Feature", f"Haltere_Mechanism_{side_str}")
    h_obj.Shape = haltere_solid
    h_obj.Label = f"{side_str} Active Mechanical Haltere (Coriolis Sensor)"
    if h_obj.ViewObject:
        h_obj.ViewObject.ShapeColor = (0.95, 0.62, 0.08) # Tungsten Gold
        
    s_solid = gauge_flap.fuse(gauge_coriolis)
    s_obj = doc.addObject("Part::Feature", f"Campaniform_Gauges_{side_str}")
    s_solid = s_solid
    s_obj.Shape = s_solid
    s_obj.Label = f"{side_str} Haltere Strain Gauges (90 deg Coriolis)"
    if s_obj.ViewObject:
        s_obj.ViewObject.ShapeColor = (0.05, 0.75, 0.50) # Sensor Emerald

print("[5] Halteres modeled.")

# ==============================================================================
# 6. ANATOMICAL 6-LEGGED HARVARD HAMR ARTICULATED VENTRAL STANCE
# ==============================================================================
# Real insect morphology (Coxa, Trochanter, Femur, Tibia, Tarsus):
# Attached on the ventral side of the chassis, forming a stable tripod stance at z = -2.2 mm!
# 1. Forelegs (Prothoracic): Swept forward (+40 deg)
# 2. Midlegs  (Mesothoracic): Lateral (95 deg) with Tergotrochanteral (TTM) jump spring
# 3. Hindlegs (Metathoracic): Swept rearward (-45 deg) with extended push-off tibia

leg_configs = [
    # (name, side, y_mount, sweep_deg, l_coxa, l_femur, l_tibia, is_jump)
    ("Foreleg_Left",   -1,  3.5,  40.0, 1.2, 3.2, 3.8, False),
    ("Foreleg_Right",   1,  3.5,  40.0, 1.2, 3.2, 3.8, False),
    ("Midleg_Left",    -1, -1.0,   5.0, 1.4, 3.8, 4.2, True),  # TTM Bistable Jump Leg
    ("Midleg_Right",    1, -1.0,   5.0, 1.4, 3.8, 4.2, True),  # TTM Bistable Jump Leg
    ("Hindleg_Left",   -1, -6.0, -45.0, 1.5, 4.5, 5.2, False),
    ("Hindleg_Right",   1, -6.0, -45.0, 1.5, 4.5, 5.2, False),
]

for name, side, y_m, sweep, lc, lf, lt, is_jump in leg_configs:
    side_str = "Left" if side == -1 else "Right"
    th = np.deg2rad(sweep)
    
    # 1. Coxa Joint (ventral chassis mount at z = -0.70 mm)
    p_coxa_base = Vector(side * 2.2, y_m, -0.70)
    p_coxa_end = p_coxa_base + Vector(side * lc * np.cos(th), lc * np.sin(th), -0.30)
    coxa = Part.makeCylinder(0.24, (p_coxa_end - p_coxa_base).Length, p_coxa_base, p_coxa_end - p_coxa_base)
    trochanter = Part.makeSphere(0.30, p_coxa_end)
    
    # 2. Femur Link (thick, muscular/reinforced carbon strut angling down and out)
    # Femur drops to z = -1.4 mm
    p_femur_end = p_coxa_end + Vector(side * lf * 0.70 * np.cos(th), lf * 0.70 * np.sin(th), -0.70)
    femur = Part.makeCone(0.28, 0.20, (p_femur_end - p_coxa_end).Length, p_coxa_end, p_femur_end - p_coxa_end)
    knee_joint = Part.makeSphere(0.26, p_femur_end)
    
    # 3. Tibia Link (slender flexure link reaching the ground plane at z = -2.20 mm)
    p_foot = p_femur_end + Vector(side * lt * 0.55 * np.cos(th), lt * 0.55 * np.sin(th), -0.80)
    tibia = Part.makeCylinder(0.16, (p_foot - p_femur_end).Length, p_femur_end, p_foot - p_femur_end)
    
    # 4. Tarsal Foot Pad & Pretarsal Claw (ground contact at z = -2.20 mm)
    tarsal_pad = Part.makeSphere(0.22, p_foot)
    claw = Part.makeCone(0.12, 0.04, 0.35, p_foot, Vector(side * 0.2, 0.1, -0.2))
    
    leg_solid = coxa.fuse(trochanter).fuse(femur).fuse(knee_joint).fuse(tibia).fuse(tarsal_pad).fuse(claw)
    
    # If Midleg, add the Tergotrochanteral (TTM) bistable jump spring cylinder and latch
    if is_jump:
        spring_housing = Part.makeBox(1.0, 1.5, 0.7, Vector(p_coxa_base.x - (0.5 if side == 1 else 0.5), y_m - 0.75, -1.2))
        latch_pin = Part.makeCylinder(0.12, 0.6, p_coxa_base + Vector(0, 0, -0.4), Vector(side, 0, 0))
        leg_solid = leg_solid.fuse(spring_housing).fuse(latch_pin)
        
    leg_obj = doc.addObject("Part::Feature", name)
    leg_obj.Shape = leg_solid
    leg_obj.Label = f"{name.replace('_', ' ')} (HAMR Compliant Articulated Leg)"
    if leg_obj.ViewObject:
        if is_jump:
            leg_obj.ViewObject.ShapeColor = (0.85, 0.20, 0.25) # Crimson Red for TTM Jump Legs
        else:
            leg_obj.ViewObject.ShapeColor = (0.30, 0.35, 0.42) # Slate Grey for Articulated Legs

print("[6] Anatomical 6-legged articulated chassis modeled.")

# ==============================================================================
# 7. NEUROMORPHIC FPGA CORE & COMPACT OPTICAL FLOW ROSTRUM
# ==============================================================================
# Bare silicon FPGA die mounted cleanly inside central chassis recess
fpga_die = Part.makeBox(3.0, 2.2, 0.28, Vector(-1.5, -0.8, -0.14))
fpga_obj = doc.addObject("Part::Feature", "Neuromorphic_FPGA_Core")
fpga_obj.Shape = fpga_die
fpga_obj.Label = "Neuromorphic FPGA Die (10,668 SNN Neurons)"
if fpga_obj.ViewObject:
    fpga_obj.ViewObject.ShapeColor = (0.95, 0.80, 0.15) # Gold Silicon

# Compact micro-optic flow sensor pod at anterior rostrum (sleek CentEye micro-sensor)
sensor_pod = Part.makeBox(1.8, 1.2, 0.6, Vector(-0.9, 5.8, -0.3))
lens_l = Part.makeSphere(0.20, Vector(-0.45, 6.4, 0.0))
lens_r = Part.makeSphere(0.20, Vector(0.45, 6.4, 0.0))
rostrum = sensor_pod.fuse(lens_l).fuse(lens_r)
r_obj = doc.addObject("Part::Feature", "Optic_Flow_Sensor_Head")
r_obj.Shape = rostrum
r_obj.Label = "Micro-Optic Flow Sensor Rostrum (CentEye Dual Pinhole)"
if r_obj.ViewObject:
    r_obj.ViewObject.ShapeColor = (0.20, 0.25, 0.30) # Stealth Titanium

# ==============================================================================
# 8. RECOMPUTE & FULL ASSEMBLY COMPOUND
# ==============================================================================
doc.recompute()

all_components = [obj for obj in doc.Objects if hasattr(obj, "Shape") and obj.Name != "Complete_OrthoCop_Assembly"]
assembly_compound = Part.makeCompound([obj.Shape for obj in all_components])
assembly_obj = doc.addObject("Part::Feature", "Complete_OrthoCop_Assembly")
assembly_obj.Shape = assembly_compound
assembly_obj.Label = "Complete OrthoCop Flying/Walking Microrobot Assembly"

# Save native FCStd
fcstd_file = os.path.join(workspace, "DESIGN/cad_models/OrthoCop_Design.FCStd")
doc.saveAs(fcstd_file)
print(f"\n[+] Successfully saved native FreeCAD model: {fcstd_file}")

# Export full assembly STL
assembly_stl = os.path.join(workspace, "DESIGN/cad_models/assemblies/orthocop_full_robot_assembly.stl")
Mesh.export([assembly_obj], assembly_stl)
print(f"[+] Exported full assembly STL: {assembly_stl}")

# Export individual component STLs
parts_dir = os.path.join(workspace, "DESIGN/cad_models/parts")
for obj in all_components:
    stl_path = os.path.join(parts_dir, f"{obj.Name.lower()}.stl")
    Mesh.export([obj], stl_path)

print(f"[+] Exported {len(all_components)} individual component STLs.")
print("=== REBUILD COMPLETE ===")
