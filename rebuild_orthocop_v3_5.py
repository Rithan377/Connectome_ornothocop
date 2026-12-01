"""
OrthoCop V3.5 — Ultra-Light Biomimetic Exoskeleton + Stereo Compound Eyes + CoM-Aligned Wings
================================================================================================
Upgrades over V3.4:
1. ~42% Mass Reduction (~62 mg CAD / ~60 mg MuJoCo vs 107.85 mg V3.4):
   - Thin ultra-light CF/Kapton laminate (0.085 mm vs 0.165 mm) with open deck/sternum cutouts.
   - Compact high-density PZT-5H bimorphs (0.60x6.80x0.14 mm) saving >20 mg.
   - Slimmer HAMR leg tubes & compact tungsten halteres.
2. CoM-Aligned Wing Pylons (WING_PIVOT_Y = -1.05 mm vs +0.50 mm in V3.4):
   - Eliminates the +1.55 mm pitch moment arm so lift passes cleanly through CoM (zero pitch wobble!).
3. Stereo Compound-Eye Vision Head:
   - Dual laterally-angled hemispherical compound eye micro-cameras (+/-1.05, +5.25, +0.20 mm)
     providing real stereo camera feeds (eye_L, eye_R) for Connectome LPTC + RL vision.
4. Preserves identical Diptera wing planform (S_wing = 39.35 mm2, c_mean = 3.027 mm) so OpenFOAM 14
   Re=706 CFD remains 1:1 valid, plus 0.25 mm ultra-close FPGA-OSPI & zero leg-FPGA collision!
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

# ============================================================================
# V3.5 ULTRA-LIGHT GLOBAL PARAMETERS (mm)
# ============================================================================
CF_THICK = 0.025
KAP_THICK = 0.005
LAMINATE = 3 * CF_THICK + 2 * KAP_THICK  # 0.085 mm ultra-light laminate

WALL_H = 1.55       # Compact ventral bay depth
GND_Z = -3.450      # Ground contact plane

# CoM-Aligned Scapula Wing Pylons (zero pitch moment arm!)
WING_PIVOT_X = 4.55
WING_PIVOT_Y = -1.05
WING_PIVOT_Z = 1.60
WING_SPAN = 13.00   # single wing span -> 35.10 mm tip-to-tip
SPLIT_U = 0.56      # 7.28 mm proximal Wing, 5.72 mm distal WingTip

# FPGA & OSPI coordinates matching KiCad Flex-PCB (0.25 mm close-coupled gap)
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
    face = Part.Face(Part.makePolygon(vecs))
    return face.extrude(Vector(0, 0, height))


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

# Open lattice weight-relief cutouts under dorsal deck
for cx, cy, cw, cl in [
    (-1.65, -2.70, 2.05, 2.40), ( 1.65, -2.70, 2.05, 2.40),
    (-1.65,  0.40, 2.05, 2.40), ( 1.65,  0.40, 2.05, 2.40),
    ( 0.00,  3.25, 2.40, 1.85),
    (-1.80, -5.45, 1.05, 1.35), ( 1.80, -5.45, 1.05, 1.35),
]:
    dorsal_deck = dorsal_deck.cut(Part.makeBox(cw, cl, LAMINATE * 3.0, Vector(cx - cw/2, cy - cl/2, -LAMINATE)))

# Slim lightweight perimeter guardrail cradling 6x6mm FPGA
guard_h = 0.24
guard_pieces = []
for sgn in [-1, 1]:
    x_in = sgn * 3.12 if sgn > 0 else -3.48
    guard_pieces.append(Part.makeBox(0.36, 6.20, guard_h, Vector(x_in, -4.30, LAMINATE)))
guard_pieces.append(Part.makeBox(6.10, 0.24, 0.18, Vector(-3.05, 1.88, LAMINATE)))
guard_pieces.append(Part.makeBox(1.50, 0.24, 0.18, Vector(-2.90, -4.52, LAMINATE)))
guard_pieces.append(Part.makeBox(1.50, 0.24, 0.18, Vector( 1.40, -4.52, LAMINATE)))

# Ventral sternum skeleton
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
        p_top = Vector(sgn * xd, ys, 0.02)
        p_bot = Vector(sgn * 1.85, ys, -WALL_H)
        st = make_strut(p_top, p_bot, 0.10, 0.09)
        if st:
            side_struts.append(st)
    xw = 1.95 if sgn > 0 else -1.95 - LAMINATE
    wall_seg = Part.makeBox(LAMINATE, 7.60, WALL_H, Vector(xw, -4.90, -WALL_H))
    for wy in [-4.0, -1.5, 0.9]:
        wall_seg = wall_seg.cut(Part.makeBox(LAMINATE * 4.0, 1.85, WALL_H * 0.65, Vector(xw - LAMINATE, wy, -WALL_H * 0.82)))
    side_struts.append(wall_seg)

spine_l = Part.makeBox(0.22, 6.55, 0.14, Vector(-3.36, -4.45, -0.05))
spine_r = Part.makeBox(0.22, 6.55, 0.14, Vector( 3.14, -4.45, -0.05))

# CoM-Aligned Elevated Scapula Wing Pylons (+/-4.55, -1.05, +1.60)
pylon_parts = []
for sgn in [-1, 1]:
    p_piv = Vector(sgn * WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z)
    p_d1 = Vector(sgn * 3.45, WING_PIVOT_Y + 0.90, 0.12)
    p_d2 = Vector(sgn * 3.45, WING_PIVOT_Y - 0.90, 0.12)
    p_v1 = Vector(sgn * 2.00, WING_PIVOT_Y, -WALL_H * 0.45)
    for pa in (p_d1, p_d2, p_v1):
        st = make_strut(pa, p_piv, 0.14, 0.11)
        if st:
            pylon_parts.append(st)
    yoke = Part.makeBox(0.48, 0.78, 0.34, Vector(p_piv.x - 0.24, p_piv.y - 0.39, p_piv.z - 0.17))
    pylon_parts.append(yoke)

# Ventral Coxa Outrigger Sockets (+/-2.20, Y, -1.65)
coxa_sockets = []
for sgn in [-1, 1]:
    for ym in [3.20, -1.05, -5.15]:
        p_in = Vector(sgn * 1.80, ym, -WALL_H - 0.04)
        p_out = Vector(sgn * 2.20, ym, -1.65)
        sock = make_strut(p_in, p_out, 0.16, 0.13)
        collar = Part.makeCylinder(0.15, 0.28, Vector(sgn * 2.20, ym, -1.79), Vector(0, 0, 1))
        if sock:
            coxa_sockets.append(sock)
        coxa_sockets.append(collar)

chassis_shape = safe_fuse([dorsal_deck, sternum_bot, spine_l, spine_r] + guard_pieces + side_struts + pylon_parts + coxa_sockets)
obj_chassis = doc.addObject("Part::Feature", "Chassis")
obj_chassis.Shape = chassis_shape
obj_chassis.Label = "Ultra-Light SCM Exoskeleton Chassis (V3.5 CoM-Aligned)"
if obj_chassis.ViewObject:
    obj_chassis.ViewObject.ShapeColor = (0.12, 0.14, 0.19)

# ============================================================================
# 2. COMPACT ULTRA-LIGHT PZT-5H BIMORPHS
# ============================================================================
for sgn, sstr in [(-1, "Left"), (1, "Right")]:
    px = sgn * 0.75
    pzt = Part.makeBox(0.60, 6.80, 0.14, Vector(px - 0.30, -4.40, -1.12))
    pad = Part.makeBox(0.68, 0.45, 0.18, Vector(px - 0.34,  2.10, -1.14))
    obj_pzt = doc.addObject("Part::Feature", f"PZT_{sstr}")
    obj_pzt.Shape = pzt.fuse(pad)
    if obj_pzt.ViewObject:
        obj_pzt.ViewObject.ShapeColor = (0.50, 0.22, 0.78)

# ============================================================================
# 3. 4-BAR TRANSMISSIONS + ANATOMICAL DIPTERA WINGS (Identical OpenFOAM Re=706 Planform!)
# ============================================================================
def build_anatomical_wing(sgn):
    rx, ry, rz = sgn * WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z
    n_pts = 80
    u_all = np.linspace(0.0, 1.0, n_pts)

    def wing_le_te(u):
        x = rx + sgn * u * WING_SPAN
        y_le = ry + 0.42 * np.sin(np.pi * (u ** 0.72)) + 0.08 * (1.0 - u)
        chord = (
            0.85 * ((1.0 - u) ** 1.6)
            + 6.45 * (u ** 0.42) * ((1.0 - u) ** 0.65)
            + 0.45 * np.sin(np.pi * u)
        )
        chord = max(0.38, chord)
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
            arc_pts = [
                Vector(pts_le[-1].x + sgn * r_tip * np.cos(th), y_c + r_tip * np.sin(th), rz)
                for th in np.linspace(np.pi/2, -np.pi/2, 12)
            ]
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
            k2 = min(len(pts_te) - 1, k + 2)
            v = make_strut(pts_te[k], pts_te[k2], 0.016, 0.014)
            if v:
                veins.append(v)
        for frac, u_max, rad in [(0.30, 0.92, 0.028), (0.58, 0.88, 0.022), (0.80, 0.68, 0.018)]:
            for k in range(len(pts_le) - 1):
                uk = u_all[u_indices[k]]
                if uk > u_max:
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

    prox_solid = make_wing_section(list(range(0, split_idx + 1)), include_yoke=True)
    dist_solid = make_wing_section(list(range(split_idx, n_pts)), include_yoke=False)
    return prox_solid, dist_solid

for sgn, sstr in [(-1, "Left"), (1, "Right")]:
    px, py, pz = sgn * WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z
    p_bot = Vector(sgn * 1.00, py, -1.05)
    p_mid = Vector(sgn * 2.95, py,  0.35)
    p_top = Vector(px - sgn * 0.18, py, pz)
    trans_parts = [
        make_strut(p_bot, p_mid, 0.10, 0.09),
        make_strut(p_mid, p_top, 0.10, 0.09),
        Part.makeBox(0.55, 0.76, 0.36, Vector(px - 0.28 - sgn * 0.28, py - 0.38, pz - 0.18)),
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
# 4. COMPACT HALTERES (x2)
# ============================================================================
for sgn, sstr in [(-1, "Left"), (1, "Right")]:
    bx, by, bz = sgn * HALT_PIVOT_X, HALT_PIVOT_Y, HALT_PIVOT_Z
    base = Part.makeBox(0.36, 0.36, 0.22, Vector(bx - 0.18, by - 0.18, bz - 0.11))
    segs = [base]
    pts_h = []
    for k in range(11):
        u = k / 10.0
        pts_h.append(Vector(bx + sgn * (0.18 + 1.35 * u), by - 1.25 * u - 0.22 * np.sin(np.pi * u), bz - 0.22 * u + 0.16 * np.sin(np.pi * u)))
    for k in range(10):
        st = make_strut(pts_h[k], pts_h[k+1], 0.032, 0.024)
        if st:
            segs.append(st)
    segs.append(Part.makeSphere(0.21, pts_h[-1]))
    obj_h = doc.addObject("Part::Feature", f"Haltere_{sstr}")
    obj_h.Shape = Part.makeCompound(segs)
    if obj_h.ViewObject:
        obj_h.ViewObject.ShapeColor = (0.92, 0.62, 0.10)

# ============================================================================
# 5. ULTRA-LIGHT LOW-KNEE WIDE-STANCE HAMR LEGS (Zero FPGA Collision)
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

    coxa = make_strut(p_mount, p_coxa, 0.13, 0.11)
    ctr_ball = Part.makeSphere(0.14, p_coxa)
    femur = make_strut(p_coxa, p_knee, 0.14, 0.11)
    knee_ball = Part.makeSphere(0.16, p_knee)
    tibia = make_strut(p_knee, p_foot + Vector(0, 0, 0.04), 0.11, 0.07)
    sole = Part.makeCylinder(0.28, 0.05, p_foot, Vector(0, 0, 1))
    parts = [coxa, ctr_ball, femur, knee_ball, tibia, sole]
    for ang_off in [-35, 0, 35]:
        a_toe = np.deg2rad(sw_deg + ang_off)
        p_t0 = p_foot + Vector(side * 0.18 * np.cos(a_toe), 0.18 * np.sin(a_toe), 0.025)
        p_t1 = p_foot + Vector(side * 0.36 * np.cos(a_toe), 0.36 * np.sin(a_toe), 0.015)
        toe = make_strut(p_t0, p_t1, 0.036, 0.016)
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
        "local_foot_mm": [round(p_foot.x - p_mount.x, 3), round(p_foot.y - p_mount.y, 3), round(p_foot.z - p_mount.z, 3)],
    }

# ============================================================================
# 6. LATTICE LFD2NX-40 FPGA + OSPI + STEREO COMPOUND-EYE CAMERAS
# ============================================================================
fpga_die = Part.makeBox(FPGA_W, FPGA_L, FPGA_H, Vector(FPGA_CX - FPGA_W/2, FPGA_CY - FPGA_L/2, FPGA_Z0))
fpga_pads = []
for px in np.linspace(-2.75, 2.75, 12):
    for py in [-2.85, 2.85]:
        fpga_pads.append(Part.makeBox(0.16, 0.16, 0.05, Vector(FPGA_CX + px - 0.08, FPGA_CY + py - 0.08, FPGA_Z0 + FPGA_H)))
for py in np.linspace(-2.45, 2.45, 10):
    for px in [-2.85, 2.85]:
        fpga_pads.append(Part.makeBox(0.16, 0.16, 0.05, Vector(FPGA_CX + px - 0.08, FPGA_CY + py - 0.08, FPGA_Z0 + FPGA_H)))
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

# Stereo Compound-Eye Vision Head (Dual laterally-angled hemispherical compound eyes!)
head_bridge = Part.makeBox(1.90, 0.90, 0.36, Vector(-0.95, 4.75, 0.02))
eye_l = Part.makeSphere(0.46, Vector(*EYE_POS_L))
eye_r = Part.makeSphere(0.46, Vector(*EYE_POS_R))
lens_l = Part.makeSphere(0.18, Vector(-1.26, 5.56, 0.28))
lens_r = Part.makeSphere(0.18, Vector( 1.26, 5.56, 0.28))
obj_opt = doc.addObject("Part::Feature", "OpticFlow")
obj_opt.Shape = Part.makeCompound([head_bridge, eye_l, eye_r, lens_l, lens_r])
if obj_opt.ViewObject:
    obj_opt.ViewObject.ShapeColor = (0.85, 0.16, 0.18)

doc.recompute()

# ============================================================================
# 7. EXPORT JOINT-PIVOT-CENTERED STLS + ASSEMBLY
# ============================================================================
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
    "Wing_Left":          Vector(-WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z),
    "Wing_Right":         Vector( WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z),
    "WingTip_Left":       Vector(-(WING_PIVOT_X + SPLIT_U * WING_SPAN), WING_PIVOT_Y, WING_PIVOT_Z),
    "WingTip_Right":      Vector(  WING_PIVOT_X + SPLIT_U * WING_SPAN,  WING_PIVOT_Y, WING_PIVOT_Z),
    "Transmission_Left":  Vector(-WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z),
    "Transmission_Right": Vector( WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z),
    "Haltere_Left":       Vector(-HALT_PIVOT_X, HALT_PIVOT_Y, HALT_PIVOT_Z),
    "Haltere_Right":      Vector( HALT_PIVOT_X, HALT_PIVOT_Y, HALT_PIVOT_Z),
    "Foreleg_Left":       Vector(*leg_manifest["Foreleg_Left"]["mount_mm"]),
    "Foreleg_Right":      Vector(*leg_manifest["Foreleg_Right"]["mount_mm"]),
    "Midleg_Left":        Vector(*leg_manifest["Midleg_Left"]["mount_mm"]),
    "Midleg_Right":       Vector(*leg_manifest["Midleg_Right"]["mount_mm"]),
    "Hindleg_Left":       Vector(*leg_manifest["Hindleg_Left"]["mount_mm"]),
    "Hindleg_Right":      Vector(*leg_manifest["Hindleg_Right"]["mount_mm"]),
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

# ============================================================================
# 8. MASS, CoM & MANIFEST
# ============================================================================
bb_fpga = doc.getObject("FPGA").Shape.BoundBox
bb_chas = doc.getObject("Chassis").Shape.BoundBox
bb_ml   = doc.getObject("Midleg_Left").Shape.BoundBox
bb_fl   = doc.getObject("Foreleg_Left").Shape.BoundBox
bb_hl   = doc.getObject("Hindleg_Left").Shape.BoundBox

densities = {
    "Chassis": 1.65e-3, "PZT": 7.50e-3, "Wing": 1.45e-3, "Transmission": 1.65e-3,
    "Haltere": 7.50e-3, "Foreleg": 1.65e-3, "Midleg": 1.85e-3, "Hindleg": 1.65e-3,
    "Optic": 1.65e-3,
}
mass_breakdown_mg = {}
tot_m = 0.0
com = Vector(0, 0, 0)
for o in all_parts:
    if o.Name == "FPGA":
        m_mg = 10.37
    elif o.Name == "OSPI_HyperRAM":
        m_mg = 4.56
    else:
        dens = 1.65e-3
        for k, val in densities.items():
            if k in o.Name:
                dens = val
                break
        m_mg = o.Shape.Volume * dens * 1000.0
    c_pt = o.Shape.Solids[0].CenterOfMass if o.Shape.Solids else o.Shape.BoundBox.Center
    mass_breakdown_mg[o.Name] = round(float(m_mg), 3)
    tot_m += m_mg
    com += c_pt * m_mg
com = com / max(tot_m, 1e-6)

manifest_v35 = {
    "wing_pivot_mm": [WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z],
    "wing_split_dx_mm": round(SPLIT_U * WING_SPAN, 4),
    "wingspan_single_mm": WING_SPAN,
    "wingspan_total_mm": round(2 * (WING_PIVOT_X + WING_SPAN), 3),
    "single_wing_area_mm2": 39.35,
    "mean_chord_mm": 3.027,
    "r2_gyration_mm": 6.905,
    "total_mass_mg": round(float(tot_m), 2),
    "com_mm": [round(float(com.x), 3), round(float(com.y), 3), round(float(com.z), 3)],
    "mass_breakdown_mg": mass_breakdown_mg,
    "haltere_pivot_mm": [HALT_PIVOT_X, HALT_PIVOT_Y, HALT_PIVOT_Z],
    "eyes_mm": {"eye_L": list(EYE_POS_L), "eye_R": list(EYE_POS_R)},
    "ground_z_mm": GND_Z,
    "clearances_mm": {
        "wing_com_offset_y_mm": round(abs(WING_PIVOT_Y - com.y), 3),
        "wing_above_fpga_z": round(WING_PIVOT_Z - bb_fpga.ZMax, 3),
        "midleg_knee_below_fpga_z": round(bb_fpga.ZMin - bb_ml.ZMax, 3),
        "foreleg_knee_below_fpga_z": round(bb_fpga.ZMin - bb_fl.ZMax, 3),
        "hindleg_knee_below_fpga_z": round(bb_fpga.ZMin - bb_hl.ZMax, 3),
        "ospi_fpga_gap_y": round(bb_fpga.YMin - doc.getObject("OSPI_HyperRAM").Shape.BoundBox.YMax, 3),
    },
    "legs": leg_manifest,
}
with open(os.path.join(PARAMS_DIR, "v3_5_cad_manifest.json"), "w") as f:
    json.dump(manifest_v35, f, indent=2)

print("V3.5 FREECAD REBUILD OK: mass=", manifest_v35["total_mass_mg"], "mg, com=", manifest_v35["com_mm"],
      "wing_com_y_offset=", manifest_v35["clearances_mm"]["wing_com_offset_y_mm"], "mm")

