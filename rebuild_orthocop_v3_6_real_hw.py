"""
OrthoCop V3.6 — Real-Hardware Buildable CAD (Piezo Bimorphs, 4-Bar Flexures,
Coriolis Strain-Gauge Halteres, Micro-Camera Barrels, & 6 Leg Micro-Actuators).
"""

import FreeCAD as App
import Part
from FreeCAD import Vector
import Mesh
import numpy as np
import json
import os

WORKSPACE = "/home/rithan/orthocop_connectome"
CAD_DIR = os.path.join(WORKSPACE, "DESIGN/cad_models")
PARTS_DIR = os.path.join(CAD_DIR, "parts")
ASM_DIR = os.path.join(CAD_DIR, "assemblies")
PARAMS_DIR = os.path.join(WORKSPACE, "DESIGN/cad_parameters")
os.makedirs(PARTS_DIR, exist_ok=True)
os.makedirs(ASM_DIR, exist_ok=True)
os.makedirs(PARAMS_DIR, exist_ok=True)

doc = App.getDocument("OrthoCop_Design")
if not doc:
    doc = App.newDocument("OrthoCop_Design")

for obj in list(doc.Objects):
    try:
        doc.removeObject(obj.Name)
    except Exception:
        pass

CF_THICK = 0.025
KAP_THICK = 0.005
LAMINATE = 3 * CF_THICK + 2 * KAP_THICK  # 0.085 mm
WALL_H = 1.55
GND_Z = -3.450

WING_PIVOT_X = 4.55
WING_PIVOT_Y = -1.05
WING_PIVOT_Z = 1.60
WING_SPAN = 13.00
SPLIT_U = 0.56

FPGA_W, FPGA_L, FPGA_H = 6.00, 6.00, 0.45
FPGA_CX, FPGA_CY, FPGA_Z0 = 0.00, -1.20, LAMINATE
OSPI_W, OSPI_L, OSPI_H = 2.40, 1.60, 0.38
OSPI_CX, OSPI_CY, OSPI_Z0 = 0.00, -5.25, LAMINATE

HALT_PIVOT_X = 2.00
HALT_PIVOT_Y = -4.85
HALT_PIVOT_Z = -0.05

EYE_POS_L = (-1.05, 5.25, 0.22)
EYE_POS_R = ( 1.05, 5.25, 0.22)


def safe_fuse(shapes):
    res = shapes[0]
    for s in shapes[1:]:
        try:
            res = res.fuse(s)
        except Exception:
            res = Part.makeCompound([res, s])
    return res


def loft_profile_slab(pts_xy, z0, height):
    vecs = [Vector(x, y, z0) for x, y in pts_xy]
    vecs.append(vecs[0])
    return Part.Face(Part.makePolygon(vecs)).extrude(Vector(0, 0, height))


def make_strut(p1, p2, r1, r2=None):
    if r2 is None:
        r2 = r1
    d = p2 - p1
    if d.Length < 1e-4:
        return None
    if abs(r1 - r2) < 1e-5:
        return Part.makeCylinder(r1, d.Length, p1, d)
    return Part.makeCone(r1, r2, d.Length, p1, d)


# ============================================================================
# 1. ULTRA-LIGHT BIOMIMETIC SCM EXOSKELETON CHASSIS
# ============================================================================
dorsal_poly = [
    (-1.45,  5.55), (-2.25,  3.70), (-3.60,  2.10), (-3.60, -4.55),
    (-2.75, -5.35), (-2.05, -6.85), ( 0.00, -7.65), ( 2.05, -6.85),
    ( 2.75, -5.35), ( 3.60, -4.55), ( 3.60,  2.10), ( 2.25,  3.70),
    ( 1.45,  5.55), ( 0.00,  6.10),
]
dorsal_deck = loft_profile_slab(dorsal_poly, 0.0, LAMINATE)
for cx, cy, cw, cl in [
    (-1.65, -2.70, 2.05, 2.40), ( 1.65, -2.70, 2.05, 2.40),
    (-1.65,  0.40, 2.05, 2.40), ( 1.65,  0.40, 2.05, 2.40),
    ( 0.00,  3.25, 2.40, 1.85),
    (-1.80, -5.45, 1.05, 1.35), ( 1.80, -5.45, 1.05, 1.35),
]:
    dorsal_deck = dorsal_deck.cut(Part.makeBox(cw, cl, LAMINATE * 3.0, Vector(cx - cw/2, cy - cl/2, -LAMINATE)))

guard_pieces = []
for sgn in [-1, 1]:
    x_in = sgn * 3.12 if sgn > 0 else -3.48
    guard_pieces.append(Part.makeBox(0.36, 6.20, 0.24, Vector(x_in, -4.30, LAMINATE)))
guard_pieces.append(Part.makeBox(6.10, 0.24, 0.18, Vector(-3.05, 1.88, LAMINATE)))
guard_pieces.append(Part.makeBox(1.50, 0.24, 0.18, Vector(-2.90, -4.52, LAMINATE)))
guard_pieces.append(Part.makeBox(1.50, 0.24, 0.18, Vector( 1.40, -4.52, LAMINATE)))

sternum_bot = loft_profile_slab([
    (-1.15,  3.80), (-1.95,  2.10), (-1.95, -5.20), (-1.05, -6.50),
    ( 1.05, -6.50), ( 1.95, -5.20), ( 1.95,  2.10), ( 1.15,  3.80),
], -WALL_H - LAMINATE, LAMINATE)
for cy in [-4.5, -1.8, 0.9]:
    sternum_bot = sternum_bot.cut(Part.makeBox(2.40, 1.95, LAMINATE * 3.0, Vector(-1.20, cy, -WALL_H - 2*LAMINATE)))

side_struts = []
for sgn in [-1, 1]:
    for ys in [3.0, 1.0, -1.05, -3.0, -4.9]:
        xd = 2.35 if abs(ys) > 3.5 else 3.15
        st = make_strut(Vector(sgn * xd, ys, 0.02), Vector(sgn * 1.85, ys, -WALL_H), 0.10, 0.09)
        if st:
            side_struts.append(st)
    xw = 1.95 if sgn > 0 else -1.95 - LAMINATE
    wall_seg = Part.makeBox(LAMINATE, 7.60, WALL_H, Vector(xw, -4.90, -WALL_H))
    for wy in [-4.0, -1.5, 0.9]:
        wall_seg = wall_seg.cut(Part.makeBox(LAMINATE * 4.0, 1.85, WALL_H * 0.65, Vector(xw - LAMINATE, wy, -WALL_H * 0.82)))
    side_struts.append(wall_seg)

spine_l = Part.makeBox(0.22, 6.55, 0.14, Vector(-3.36, -4.45, -0.05))
spine_r = Part.makeBox(0.22, 6.55, 0.14, Vector( 3.14, -4.45, -0.05))

pylon_parts = []
for sgn in [-1, 1]:
    p_piv = Vector(sgn * WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z)
    for pa in (Vector(sgn * 3.45, WING_PIVOT_Y + 0.90, 0.12),
               Vector(sgn * 3.45, WING_PIVOT_Y - 0.90, 0.12),
               Vector(sgn * 2.00, WING_PIVOT_Y, -WALL_H * 0.45)):
        st = make_strut(pa, p_piv, 0.14, 0.11)
        if st:
            pylon_parts.append(st)
    pylon_parts.append(Part.makeBox(0.48, 0.78, 0.34, Vector(p_piv.x - 0.24, p_piv.y - 0.39, p_piv.z - 0.17)))

coxa_sockets = []
for sgn in [-1, 1]:
    for ym in [3.20, -1.05, -5.15]:
        sock = make_strut(Vector(sgn * 1.80, ym, -WALL_H - 0.04), Vector(sgn * 2.20, ym, -1.65), 0.16, 0.13)
        collar = Part.makeCylinder(0.15, 0.28, Vector(sgn * 2.20, ym, -1.79), Vector(0, 0, 1))
        if sock:
            coxa_sockets.append(sock)
        coxa_sockets.append(collar)

chassis_shape = safe_fuse([dorsal_deck, sternum_bot, spine_l, spine_r] + guard_pieces + side_struts + pylon_parts + coxa_sockets)
obj_chassis = doc.addObject("Part::Feature", "Chassis")
obj_chassis.Shape = chassis_shape
if obj_chassis.ViewObject:
    obj_chassis.ViewObject.ShapeColor = (0.12, 0.14, 0.19)

# ============================================================================
# 2. REAL 3-LAYER PZT-5H PIEZO WING BIMORPHS (Ceramic + Brass Shim + Electrodes)
# ============================================================================
for sgn, sstr in [(-1, "Left"), (1, "Right")]:
    px = sgn * 0.75
    pzt_top = Part.makeBox(0.58, 6.40, 0.05, Vector(px - 0.29, -4.20, -1.04))
    shim    = Part.makeBox(0.64, 6.80, 0.03, Vector(px - 0.32, -4.40, -1.07))
    pzt_bot = Part.makeBox(0.58, 6.40, 0.05, Vector(px - 0.29, -4.20, -1.12))
    clamp   = Part.makeBox(0.74, 0.65, 0.22, Vector(px - 0.37,  2.00, -1.16))
    elec_a  = Part.makeBox(0.22, 0.45, 0.04, Vector(px - 0.28,  2.45, -1.00))
    elec_b  = Part.makeBox(0.22, 0.45, 0.04, Vector(px + 0.06,  2.45, -1.00))
    obj_pzt = doc.addObject("Part::Feature", f"PZT_{sstr}")
    obj_pzt.Shape = Part.makeCompound([pzt_top, shim, pzt_bot, clamp, elec_a, elec_b])
    if obj_pzt.ViewObject:
        obj_pzt.ViewObject.ShapeColor = (0.50, 0.22, 0.78)

# ============================================================================
# 3. 4-BAR FLEXURE TRANSMISSIONS + ANATOMICAL DIPTERA WINGS
# ============================================================================
def build_anatomical_wing(sgn):
    rx, ry, rz = sgn * WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z
    n_pts = 80
    u_all = np.linspace(0.0, 1.0, n_pts)

    def wing_le_te(u):
        x = rx + sgn * u * WING_SPAN
        y_le = ry + 0.42 * np.sin(np.pi * (u ** 0.72)) + 0.08 * (1.0 - u)
        chord = max(0.38, 0.85 * ((1.0 - u) ** 1.6) + 6.45 * (u ** 0.42) * ((1.0 - u) ** 0.65) + 0.45 * np.sin(np.pi * u))
        return x, y_le, y_le - chord

    split_idx = int(round(SPLIT_U * (n_pts - 1)))

    def make_wing_section(u_indices, include_yoke=False):
        pts_le, pts_te = [], []
        for idx in u_indices:
            xw, yl, yt = wing_le_te(u_all[idx])
            pts_le.append(Vector(xw, yl, rz))
            pts_te.append(Vector(xw, yt, rz))
        if u_indices[-1] == n_pts - 1:
            r_tip = max(0.14, 0.5 * (pts_le[-1].y - pts_te[-1].y))
            y_c = 0.5 * (pts_le[-1].y + pts_te[-1].y)
            arc_pts = [Vector(pts_le[-1].x + sgn * r_tip * np.cos(th), y_c + r_tip * np.sin(th), rz)
                       for th in np.linspace(np.pi/2, -np.pi/2, 12)]
            loop = pts_le + arc_pts + pts_te[::-1] + [pts_le[0]]
        else:
            loop = pts_le + pts_te[::-1] + [pts_le[0]]

        mem = Part.Face(Part.makePolygon(loop)).extrude(Vector(0, 0, 0.016))
        veins = [mem]
        for k in range(len(pts_le) - 1):
            uk = u_all[u_indices[k]]
            r_le = 0.068 - 0.040 * uk
            v = make_strut(pts_le[k], pts_le[k+1], r_le, r_le * 0.96)
            if v:
                veins.append(v)
        for k in range(0, len(pts_te) - 1, 2):
            v = make_strut(pts_te[k], pts_te[min(len(pts_te)-1, k+2)], 0.016, 0.014)
            if v:
                veins.append(v)
        for frac, u_max, rad in [(0.30, 0.92, 0.028), (0.58, 0.88, 0.022), (0.80, 0.68, 0.018)]:
            for k in range(len(pts_le) - 1):
                if u_all[u_indices[k]] > u_max:
                    continue
                p1 = pts_le[k] + Vector(0, -frac * (pts_le[k].y - pts_te[k].y), 0.005)
                p2 = pts_le[k+1] + Vector(0, -frac * (pts_le[k+1].y - pts_te[k+1].y), 0.005)
                v = make_strut(p1, p2, rad, rad * 0.94)
                if v:
                    veins.append(v)
        for k in range(6, len(pts_le) - 3, 10):
            for fa, fb in [(0.0, 0.30), (0.30, 0.58), (0.58, 0.80)]:
                if u_all[u_indices[k]] > 0.72 and fb > 0.65:
                    continue
                pa = pts_le[k] + Vector(0, -fa * (pts_le[k].y - pts_te[k].y), 0.004)
                pb = pts_le[k] + Vector(0, -fb * (pts_le[k].y - pts_te[k].y), 0.004)
                v = make_strut(pa, pb, 0.018, 0.018)
                if v:
                    veins.append(v)
        if include_yoke:
            veins.append(Part.makeBox(0.46, 0.68, 0.26, Vector(rx - 0.23, ry - 0.34, rz - 0.13)))
        return Part.makeCompound(veins)

    return (
        make_wing_section(list(range(0, split_idx + 1)), include_yoke=True),
        make_wing_section(list(range(split_idx, n_pts)), include_yoke=False),
    )

for sgn, sstr in [(-1, "Left"), (1, "Right")]:
    px, py, pz = sgn * WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z
    # Real 4-bar linkage: piezo pushrod + flexure hinge + rocker + wing yoke
    p0 = Vector(sgn * 0.95, py, -1.05)
    p1 = Vector(sgn * 2.15, py, -0.35)
    p2 = Vector(sgn * 3.15, py,  0.45)
    p3 = Vector(px - sgn * 0.22, py, pz)
    trans_parts = [
        make_strut(p0, p1, 0.08, 0.08),
        make_strut(p1, p2, 0.09, 0.09),
        make_strut(p2, p3, 0.08, 0.08),
        Part.makeBox(0.24, 0.42, 0.03, Vector(p1.x - 0.12, py - 0.21, p1.z - 0.015)),  # Kapton flexure 1
        Part.makeBox(0.24, 0.42, 0.03, Vector(p2.x - 0.12, py - 0.21, p2.z - 0.015)),  # Kapton flexure 2
        Part.makeCylinder(0.14, 0.62, Vector(px - sgn * 0.28, py - 0.31, pz), Vector(0, 1, 0)),  # pivot pin
    ]
    obj_trans = doc.addObject("Part::Feature", f"Transmission_{sstr}")
    obj_trans.Shape = Part.makeCompound([p for p in trans_parts if p is not None])
    if obj_trans.ViewObject:
        obj_trans.ViewObject.ShapeColor = (0.28, 0.58, 0.80)

    w_prox, w_dist = build_anatomical_wing(sgn)
    obj_w = doc.addObject("Part::Feature", f"Wing_{sstr}")
    obj_w.Shape = w_prox
    if obj_w.ViewObject:
        obj_w.ViewObject.ShapeColor = (0.20, 0.76, 0.94)
        obj_w.ViewObject.Transparency = 35
    obj_wt = doc.addObject("Part::Feature", f"WingTip_{sstr}")
    obj_wt.Shape = w_dist
    if obj_wt.ViewObject:
        obj_wt.ViewObject.ShapeColor = (0.16, 0.86, 0.98)
        obj_wt.ViewObject.Transparency = 35

# ============================================================================
# 4. REAL CORIOLIS BALL GYROSCOPES (Base Piezo Drive + 0/90 Strain Flexures + Tungsten Ball)
# ============================================================================
for sgn, sstr in [(-1, "Left"), (1, "Right")]:
    bx, by, bz = sgn * HALT_PIVOT_X, HALT_PIVOT_Y, HALT_PIVOT_Z
    drive_piezo = Part.makeBox(0.44, 0.44, 0.24, Vector(bx - 0.22, by - 0.22, bz - 0.12))
    # Orthogonal 0-deg & 90-deg Kapton flexures + micro strain-gauge Wheatstone pads
    flex_0  = Part.makeBox(0.26, 0.03, 0.22, Vector(bx - 0.13, by - 0.28, bz - 0.11))
    sg_0    = Part.makeBox(0.14, 0.04, 0.12, Vector(bx - 0.07, by - 0.30, bz - 0.06))
    flex_90 = Part.makeBox(0.03, 0.26, 0.22, Vector(bx + sgn * 0.24, by - 0.13, bz - 0.11))
    sg_90   = Part.makeBox(0.04, 0.14, 0.12, Vector(bx + sgn * 0.26, by - 0.07, bz - 0.06))
    segs = [drive_piezo, flex_0, sg_0, flex_90, sg_90]
    pts_h = [Vector(bx + sgn * (0.22 + 1.35 * (k/10.0)),
                    by - 1.25 * (k/10.0) - 0.22 * np.sin(np.pi * (k/10.0)),
                    bz - 0.22 * (k/10.0) + 0.16 * np.sin(np.pi * (k/10.0)))
             for k in range(11)]
    for k in range(10):
        st = make_strut(pts_h[k], pts_h[k+1], 0.036, 0.026)
        if st:
            segs.append(st)
    segs.append(Part.makeSphere(0.22, pts_h[-1]))
    obj_h = doc.addObject("Part::Feature", f"Haltere_{sstr}")
    obj_h.Shape = Part.makeCompound(segs)
    if obj_h.ViewObject:
        obj_h.ViewObject.ShapeColor = (0.92, 0.62, 0.10)

# ============================================================================
# 5. HAMR LEGS WITH REAL COXA MICRO-ACTUATOR HOUSINGS
# ============================================================================
LEG_CONFIGS = [
    ("Foreleg_Left",  -1,  3.20,  44, 1.30, 2.15, 3.20, -0.55, 2.75, False),
    ("Foreleg_Right",  1,  3.20,  44, 1.30, 2.15, 3.20, -0.55, 2.75, False),
    ("Midleg_Left",   -1, -1.05,   0, 1.40, 2.45, 3.55, -0.45, 3.95, True),
    ("Midleg_Right",   1, -1.05,   0, 1.40, 2.45, 3.55, -0.45, 3.95, True),
    ("Hindleg_Left",  -1, -5.15, -44, 1.35, 2.30, 3.40, -0.50, 2.95, False),
    ("Hindleg_Right",  1, -5.15, -44, 1.35, 2.30, 3.40, -0.50, 2.95, False),
]

leg_manifest = {}
for name, side, ym, sw_deg, lc, lf, lt, knee_z, foot_dx, is_ttm in LEG_CONFIGS:
    th = np.deg2rad(sw_deg)
    p_mount = Vector(side * 2.20, ym, -1.65)
    p_coxa = p_mount + Vector(side * lc * np.cos(th), lc * np.sin(th), -0.10)
    p_knee = p_coxa + Vector(side * lf * 0.72 * np.cos(th), lf * 0.72 * np.sin(th), knee_z - p_coxa.z)
    p_foot = Vector(p_mount.x + side * foot_dx, ym + (2.85 if sw_deg > 0 else (-2.95 if sw_deg < 0 else 0.0)), GND_Z)

    # Real 2-DOF micro-actuator housing + brass output shaft at coxa mount
    motor_box = Part.makeBox(0.44, 0.44, 0.30, p_mount - Vector(0.22, 0.22, 0.15))
    shaft_pin = Part.makeCylinder(0.08, 0.40, p_mount - Vector(0, 0, 0.20), Vector(0, 0, 1))
    coxa = make_strut(p_mount, p_coxa, 0.13, 0.11)
    ctr_ball = Part.makeSphere(0.14, p_coxa)
    femur = make_strut(p_coxa, p_knee, 0.14, 0.11)
    knee_ball = Part.makeSphere(0.16, p_knee)
    tibia = make_strut(p_knee, p_foot + Vector(0, 0, 0.04), 0.11, 0.07)
    sole = Part.makeCylinder(0.28, 0.05, p_foot, Vector(0, 0, 1))
    parts = [motor_box, shaft_pin, coxa, ctr_ball, femur, knee_ball, tibia, sole]
    for ang_off in [-35, 0, 35]:
        a_toe = np.deg2rad(sw_deg + ang_off)
        toe = make_strut(
            p_foot + Vector(side * 0.18 * np.cos(a_toe), 0.18 * np.sin(a_toe), 0.025),
            p_foot + Vector(side * 0.36 * np.cos(a_toe), 0.36 * np.sin(a_toe), 0.015),
            0.036, 0.016,
        )
        if toe:
            parts.append(toe)
    if is_ttm:
        parts.append(Part.makeCylinder(0.18, 0.85, p_mount + Vector(0, -0.42, -0.14), Vector(0, 1, 0)))

    obj_l = doc.addObject("Part::Feature", name)
    obj_l.Shape = Part.makeCompound([p for p in parts if p is not None])
    if obj_l.ViewObject:
        obj_l.ViewObject.ShapeColor = (0.82, 0.18, 0.22) if is_ttm else (0.28, 0.34, 0.44)

    leg_manifest[name] = {
        "mount_mm": [round(p_mount.x, 3), round(p_mount.y, 3), round(p_mount.z, 3)],
        "knee_mm":  [round(p_knee.x, 3), round(p_knee.y, 3), round(p_knee.z, 3)],
        "foot_mm":  [round(p_foot.x, 3), round(p_foot.y, 3), round(p_foot.z, 3)],
    }

# ============================================================================
# 6. LATTICE LFD2NX-40 FPGA + OSPI + REAL MICRO-CAMERA LENS BARRELS
# ============================================================================
fpga_die = Part.makeBox(FPGA_W, FPGA_L, FPGA_H, Vector(FPGA_CX - FPGA_W/2, FPGA_CY - FPGA_L/2, FPGA_Z0))
fpga_pads = [Part.makeBox(0.16, 0.16, 0.05, Vector(FPGA_CX + px - 0.08, FPGA_CY + py - 0.08, FPGA_Z0 + FPGA_H))
             for px in np.linspace(-2.75, 2.75, 12) for py in [-2.85, 2.85]]
obj_fpga = doc.addObject("Part::Feature", "FPGA")
obj_fpga.Shape = Part.makeCompound([fpga_die] + fpga_pads)
if obj_fpga.ViewObject:
    obj_fpga.ViewObject.ShapeColor = (0.94, 0.78, 0.12)

ospi_box = Part.makeBox(OSPI_W, OSPI_L, OSPI_H, Vector(OSPI_CX - OSPI_W/2, OSPI_CY - OSPI_L/2, OSPI_Z0))
ospi_pins = [Part.makeBox(0.08, 0.25, 0.04, Vector(px - 0.04, -4.45, OSPI_Z0 + 0.04)) for px in np.linspace(-0.99, 0.99, 12)]
obj_ospi = doc.addObject("Part::Feature", "OSPI_HyperRAM")
obj_ospi.Shape = Part.makeCompound([ospi_box] + ospi_pins)
if obj_ospi.ViewObject:
    obj_ospi.ViewObject.ShapeColor = (0.08, 0.10, 0.15)

# Real Stereo Micro-Camera Modules (PCB carrier + CMOS dies + optical lens barrels)
cam_pcb = Part.makeBox(2.30, 0.85, 0.16, Vector(-1.15, 4.75, 0.04))
cam_parts = [cam_pcb]
for sgn in [-1, 1]:
    cx, cy, cz = sgn * 1.05, 5.20, 0.22
    cmos_die = Part.makeBox(0.76, 0.76, 0.20, Vector(cx - 0.38, cy - 0.38, cz - 0.10))
    dir_v = Vector(sgn * 0.57, 0.82, 0.0)
    barrel = Part.makeCylinder(0.32, 0.45, Vector(cx, cy, cz), dir_v)
    lens   = Part.makeSphere(0.24, Vector(cx, cy, cz) + dir_v * 0.45)
    cam_parts.extend([cmos_die, barrel, lens])
obj_opt = doc.addObject("Part::Feature", "OpticFlow")
obj_opt.Shape = Part.makeCompound(cam_parts)
if obj_opt.ViewObject:
    obj_opt.ViewObject.ShapeColor = (0.85, 0.16, 0.18)

doc.recompute()

all_parts = [o for o in doc.Objects if hasattr(o, "Shape") and o.Name != "Assembly"]
obj_asm = doc.addObject("Part::Feature", "Assembly")
obj_asm.Shape = Part.makeCompound([o.Shape for o in all_parts])
if obj_asm.ViewObject:
    obj_asm.ViewObject.Visibility = False
doc.recompute()

fcstd = os.path.join(CAD_DIR, "OrthoCop_Design.FCStd")
doc.saveAs(fcstd)
Mesh.export([obj_asm], os.path.join(ASM_DIR, "orthocop_full_robot_assembly.stl"))

PIVOT_OFFSETS = {
    "Wing_Left": Vector(-WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z),
    "Wing_Right": Vector(WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z),
    "WingTip_Left": Vector(-(WING_PIVOT_X + SPLIT_U * WING_SPAN), WING_PIVOT_Y, WING_PIVOT_Z),
    "WingTip_Right": Vector(WING_PIVOT_X + SPLIT_U * WING_SPAN, WING_PIVOT_Y, WING_PIVOT_Z),
    "Transmission_Left": Vector(-WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z),
    "Transmission_Right": Vector(WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z),
    "Haltere_Left": Vector(-HALT_PIVOT_X, HALT_PIVOT_Y, HALT_PIVOT_Z),
    "Haltere_Right": Vector(HALT_PIVOT_X, HALT_PIVOT_Y, HALT_PIVOT_Z),
    "Foreleg_Left": Vector(*leg_manifest["Foreleg_Left"]["mount_mm"]),
    "Foreleg_Right": Vector(*leg_manifest["Foreleg_Right"]["mount_mm"]),
    "Midleg_Left": Vector(*leg_manifest["Midleg_Left"]["mount_mm"]),
    "Midleg_Right": Vector(*leg_manifest["Midleg_Right"]["mount_mm"]),
    "Hindleg_Left": Vector(*leg_manifest["Hindleg_Left"]["mount_mm"]),
    "Hindleg_Right": Vector(*leg_manifest["Hindleg_Right"]["mount_mm"]),
}

for o in all_parts:
    sh = o.Shape.copy()
    if o.Name in PIVOT_OFFSETS:
        sh.translate(-PIVOT_OFFSETS[o.Name])
    tmp = doc.addObject("Part::Feature", f"_tmp_{o.Name}")
    tmp.Shape = sh
    doc.recompute()
    Mesh.export([tmp], os.path.join(PARTS_DIR, f"{o.Name.lower()}.stl"))
    doc.removeObject(tmp.Name)

doc.recompute()
doc.saveAs(fcstd)
print("V3.6 REAL-HARDWARE CAD OK")

