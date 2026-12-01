"""
OrthoCop V3.4 — Biomimetic SCM Exoskeleton Rebuild around Certus-NX FPGA + OSPI HyperRAM
========================================================================================
Major V3.4 structural, anatomical, and mass-balance upgrades:
1. Widened dorsal Mesothorax Scutum Avionics Saddle (X in [-3.75, +3.75] mm) with raised
   carbon perimeter guardrail + internal truss bay cradling the 6.0x6.0 mm LFD2NX-40 FPGA
   and ultra-close (0.25 mm gap) OSPI HyperRAM WLCSP with zero silicon overhang.
2. Tapered V-section ventral thorax sternum (X in [-2.25, +2.25] mm) protecting dual PZT-5H
   bimorph muscles while providing deep lateral undercut clearance for all 6 legs.
3. CoM-aligned Elevated Scapula Wing Pylons at (+/-4.55, +0.50, +1.70 mm):
   +1.55 mm lateral & +1.05 mm vertical clearance over FPGA, quarter-chord aligned to CoM.
4. Enhanced Diptera wings (Wing_L/R + articulated aeroelastic WingTip_L/R, 13.0 mm span/side,
   35.1 mm total wingspan) with Sc/R1/Rs/M/Cu venation truss & basal tegula yoke.
5. Repositioned low-knee wide-stance HAMR legs (Z_knee = -0.45 mm at |X| >= 4.6 mm) symmetric
   around CoM (Y_CoM ~ -0.95 mm) with broad flat tarsal soles at Z = -3.600 mm -> physically
   impossible for legs to clip the dorsal FPGA during walking or flight.
6. Exports both assembled FreeCAD document (OrthoCop_Design.FCStd) and joint-pivot-centered
   STL parts for closed-loop MuJoCo physics + 3D wing mesh for Gmsh/OpenFOAM CFD.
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
# V3.4 GLOBAL PARAMETERS (mm)
# ============================================================================
CF_THICK = 0.050
KAP_THICK = 0.0075
LAMINATE = 3 * CF_THICK + 2 * KAP_THICK  # 0.165 mm

WALL_H = 1.85       # Ventral sternum depth below dorsal deck bottom (Z = -1.85 mm)
GND_Z = -3.600      # Tarsal pad flat contact plane

# Scapula wing pivot coordinates (CoM-aligned, wide & elevated clear of FPGA)
WING_PIVOT_X = 4.55
WING_PIVOT_Y = 0.50
WING_PIVOT_Z = 1.70
WING_SPAN = 13.00   # single wing span -> 35.10 mm tip-to-tip
SPLIT_U = 0.56      # 7.28 mm proximal Wing, 5.72 mm distal WingTip

# FPGA & OSPI coordinates matching KiCad Flex-PCB (generate_flex_pcb.py)
FPGA_W, FPGA_L, FPGA_H = 6.00, 6.00, 0.45
FPGA_CX, FPGA_CY, FPGA_Z0 = 0.00, -1.20, 0.165
OSPI_W, OSPI_L, OSPI_H = 2.40, 1.60, 0.38
OSPI_CX, OSPI_CY, OSPI_Z0 = 0.00, -5.25, 0.165  # north edge -4.45 vs FPGA south -4.20 -> exact 0.25mm gap matching KiCad!

HALT_PIVOT_X = 2.05
HALT_PIVOT_Y = -4.85
HALT_PIVOT_Z = -0.10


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
# 1. BIOMIMETIC SCM EXOSKELETON CHASSIS (Widened Dorsal Bay + V-Sternum + Pylons)
# ============================================================================
# Dorsal hexagonal avionics deck silhouette (widened around FPGA X[-3.75,+3.75], zero overhang)
dorsal_poly = [
    (-1.55,  5.60), (-2.35,  3.70), (-3.75,  2.15), (-3.75, -4.60),
    (-2.85, -5.40), (-2.15, -6.95), ( 0.00, -7.85), ( 2.15, -6.95),
    ( 2.85, -5.40), ( 3.75, -4.60), ( 3.75,  2.15), ( 2.35,  3.70),
    ( 1.55,  5.60), ( 0.00,  6.20),
]
dorsal_deck = loft_profile_slab(dorsal_poly, 0.0, LAMINATE)

# Weight-saving internal rib cutouts under FPGA pocket (leave strong longitudinal/cross beams)
for cx, cy, cw, cl in [
    (-1.75, -2.75, 1.60, 2.10), ( 1.75, -2.75, 1.60, 2.10),
    (-1.75,  0.35, 1.60, 2.10), ( 1.75,  0.35, 1.60, 2.10),
    ( 0.00,  3.15, 2.20, 1.55),
    (-1.90, -5.55, 0.90, 1.25), ( 1.90, -5.55, 0.90, 1.25),
]:
    cut = Part.makeBox(cw, cl, LAMINATE * 3.0, Vector(cx - cw/2, cy - cl/2, -LAMINATE))
    dorsal_deck = dorsal_deck.cut(cut)

# Raised carbon perimeter retaining guardrail around FPGA (0.35mm wall outside +/-3.10mm)
guard_h = 0.32
guard_pieces = []
for sgn in [-1, 1]:
    x_in = sgn * 3.12 if sgn > 0 else -3.65
    guard_pieces.append(Part.makeBox(0.53, 6.20, guard_h, Vector(x_in, -4.30, LAMINATE)))
# Front & rear bridge stiffeners (avoiding OSPI 0.25mm channel directly between Y=-4.45..-4.20)
guard_pieces.append(Part.makeBox(6.10, 0.32, 0.24, Vector(-3.05, 1.88, LAMINATE)))
guard_pieces.append(Part.makeBox(1.60, 0.32, 0.24, Vector(-2.90, -4.55, LAMINATE)))
guard_pieces.append(Part.makeBox(1.60, 0.32, 0.24, Vector( 1.30, -4.55, LAMINATE)))

# Ventral PZT bay side walls & sternum bottom plate (narrower X[-2.15,+2.15] -> deep leg undercut!)
sternum_bot = loft_profile_slab([
    (-1.25,  4.00), (-2.15,  2.20), (-2.15, -5.40), (-1.15, -6.70),
    ( 1.15, -6.70), ( 2.15, -5.40), ( 2.15,  2.20), ( 1.25,  4.00),
], -WALL_H - LAMINATE, LAMINATE)

# Sternum weight-relief truss slots
for cy in [-4.5, -1.8, 0.9]:
    sternum_bot = sternum_bot.cut(Part.makeBox(2.40, 1.75, LAMINATE * 3.0, Vector(-1.20, cy, -WALL_H - 2*LAMINATE)))

# Tapered carbon sidewalls connecting wide dorsal rail (+/-2.85) down to narrow sternum (+/-2.15)
side_struts = []
for sgn in [-1, 1]:
    for ys in [3.1, 1.2, -0.8, -2.8, -4.9]:
        xd = 2.55 if abs(ys) > 3.5 else 3.25
        p_top = Vector(sgn * xd, ys, 0.05)
        p_bot = Vector(sgn * 2.05, ys, -WALL_H)
        st = make_strut(p_top, p_bot, 0.14, 0.12)
        if st:
            side_struts.append(st)
    # Lightweight windowed frame along PZT bay (X = +/-2.15)
    xw = 2.15 if sgn > 0 else -2.15 - LAMINATE
    wall_seg = Part.makeBox(LAMINATE, 8.20, WALL_H, Vector(xw, -5.10, -WALL_H))
    for wy in [-4.1, -1.6, 0.9]:
        wall_seg = wall_seg.cut(Part.makeBox(LAMINATE * 4.0, 1.65, WALL_H * 0.55, Vector(xw - LAMINATE, wy, -WALL_H * 0.78)))
    side_struts.append(wall_seg)

# Longitudinal dorsal keel rails trimmed cleanly to the widened FPGA saddle (Y = -4.50..+2.15, NO overhanging horns!)
spine_l = Part.makeBox(0.30, 6.65, 0.20, Vector(-3.45, -4.50, -0.08))
spine_r = Part.makeBox(0.30, 6.65, 0.20, Vector( 3.15, -4.50, -0.08))

# Elevated Widened Scapula Wing Pylons (+/-4.55, +0.50, +1.70)
pylon_parts = []
for sgn in [-1, 1]:
    p_piv = Vector(sgn * WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z)
    # Anchor points on widened dorsal deck & sternum
    p_d1 = Vector(sgn * 3.55, WING_PIVOT_Y + 0.90, 0.20)
    p_d2 = Vector(sgn * 3.55, WING_PIVOT_Y - 0.90, 0.20)
    p_v1 = Vector(sgn * 2.20, WING_PIVOT_Y, -WALL_H * 0.45)
    for pa in (p_d1, p_d2, p_v1):
        st = make_strut(pa, p_piv, 0.18, 0.15)
        if st:
            pylon_parts.append(st)
    # Shoulder tegula yoke boss
    yoke = Part.makeBox(0.56, 0.90, 0.42, Vector(p_piv.x - 0.28, p_piv.y - 0.45, p_piv.z - 0.21))
    pylon_parts.append(yoke)

# Ventral Coxa Outrigger Sockets (+/-2.35, Y, -1.95) clear of upper thorax
coxa_sockets = []
for sgn in [-1, 1]:
    for ym in [3.35, -0.95, -5.25]:
        sx = sgn * 2.15
        p_in = Vector(sgn * 1.90, ym, -WALL_H - 0.05)
        p_out = Vector(sgn * 2.35, ym, -1.95)
        sock = make_strut(p_in, p_out, 0.22, 0.18)
        collar = Part.makeCylinder(0.20, 0.36, Vector(sgn * 2.35, ym, -2.13), Vector(0, 0, 1))
        if sock:
            coxa_sockets.append(sock)
        coxa_sockets.append(collar)

chassis_shape = safe_fuse([dorsal_deck, sternum_bot, spine_l, spine_r] + guard_pieces + side_struts + pylon_parts + coxa_sockets)
obj_chassis = doc.addObject("Part::Feature", "Chassis")
obj_chassis.Shape = chassis_shape
obj_chassis.Label = "Biomimetic SCM Exoskeleton Chassis (Widened FPGA Bay + CoM Pylons)"
if obj_chassis.ViewObject:
    obj_chassis.ViewObject.ShapeColor = (0.12, 0.14, 0.19)

# ============================================================================
# 2. PZT-5H BIMORPHS (inside Ventral Sternum Bay)
# ============================================================================
for sgn, sstr in [(-1, "Left"), (1, "Right")]:
    px = sgn * 0.85
    pzt = Part.makeBox(0.90, 9.60, 0.22, Vector(px - 0.45, -5.60, -1.38))
    pad = Part.makeBox(1.00, 0.65, 0.28, Vector(px - 0.50, 3.60, -1.41))
    obj_pzt = doc.addObject("Part::Feature", f"PZT_{sstr}")
    obj_pzt.Shape = pzt.fuse(pad)
    if obj_pzt.ViewObject:
        obj_pzt.ViewObject.ShapeColor = (0.50, 0.22, 0.78)

# ============================================================================
# 3. 4-BAR TRANSMISSIONS + ANATOMICAL DIPTERA WINGS (Wing + Aeroelastic WingTip)
# ============================================================================
def build_anatomical_wing(sgn):
    """Build smooth Drosophila/Syrphid planform with proximal Wing + distal WingTip."""
    rx, ry, rz = sgn * WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z
    n_pts = 80
    u_all = np.linspace(0.0, 1.0, n_pts)

    def wing_le_te(u):
        x = rx + sgn * u * WING_SPAN
        # Straight-convex costal leading edge (biomimetic Diptera spar)
        y_le = ry + 0.42 * np.sin(np.pi * (u ** 0.72)) + 0.08 * (1.0 - u)
        # Authentic broad posterior discal/anal membrane chord (~3.7mm max chord at 42% span)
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
        # Close section cleanly (rounded tip if last)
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

        mem = Part.Face(Part.makePolygon(loop)).extrude(Vector(0, 0, 0.022))

        veins = [mem]
        # Flush curved leading-edge costal carbon spar (NO jutting stick!)
        for k in range(len(pts_le) - 1):
            uk = u_all[u_indices[k]]
            r_le = 0.085 - 0.050 * uk
            v = make_strut(pts_le[k], pts_le[k+1], r_le, r_le * 0.96)
            if v:
                veins.append(v)
        # Trailing-edge stiffening rim fiber (thin)
        for k in range(0, len(pts_te) - 1, 2):
            k2 = min(len(pts_te) - 1, k + 2)
            v = make_strut(pts_te[k], pts_te[k2], 0.020, 0.018)
            if v:
                veins.append(v)

        # Primary veins: R1/Rs (30% chord), M (58% chord), CuA (80% chord)
        for frac, u_max, rad in [(0.30, 0.92, 0.036), (0.58, 0.88, 0.028), (0.80, 0.68, 0.022)]:
            for k in range(len(pts_le) - 1):
                uk = u_all[u_indices[k]]
                if uk > u_max:
                    continue
                p1 = pts_le[k] + Vector(0, -frac * (pts_le[k].y - pts_te[k].y), 0.006)
                p2 = pts_le[k+1] + Vector(0, -frac * (pts_le[k+1].y - pts_te[k+1].y), 0.006)
                v = make_strut(p1, p2, rad, rad * 0.94)
                if v:
                    veins.append(v)

        # Biomimetic cross-veins
        for k in range(6, len(pts_le) - 3, 10):
            for fa, fb in [(0.0, 0.30), (0.30, 0.58), (0.58, 0.80)]:
                if u_all[u_indices[k]] > 0.72 and fb > 0.65:
                    continue
                pa = pts_le[k] + Vector(0, -fa * (pts_le[k].y - pts_te[k].y), 0.005)
                pb = pts_le[k] + Vector(0, -fb * (pts_le[k].y - pts_te[k].y), 0.005)
                v = make_strut(pa, pb, 0.024, 0.024)
                if v:
                    veins.append(v)

        if include_yoke:
            sleeve = Part.makeBox(0.55, 0.76, 0.32, Vector(rx - 0.275, ry - 0.38, rz - 0.16))
            veins.append(sleeve)

        return Part.makeCompound(veins)

    prox_solid = make_wing_section(list(range(0, split_idx + 1)), include_yoke=True)
    dist_solid = make_wing_section(list(range(split_idx, n_pts)), include_yoke=False)
    split_x = rx + sgn * SPLIT_U * WING_SPAN
    return prox_solid, dist_solid, split_x


for sgn, sstr in [(-1, "Left"), (1, "Right")]:
    px = sgn * WING_PIVOT_X
    py = WING_PIVOT_Y
    pz = WING_PIVOT_Z

    # Vertical pushrod + 4-bar transmission housing up to scapula pylon
    p_bot = Vector(sgn * 1.15, py, -1.25)
    p_mid = Vector(sgn * 3.10, py,  0.40)
    p_top = Vector(px - sgn * 0.20, py, pz)
    trans_parts = [
        make_strut(p_bot, p_mid, 0.14, 0.12),
        make_strut(p_mid, p_top, 0.14, 0.12),
        Part.makeBox(0.70, 0.90, 0.45, Vector(px - 0.35 - sgn * 0.35, py - 0.45, pz - 0.22)),
    ]
    obj_trans = doc.addObject("Part::Feature", f"Transmission_{sstr}")
    obj_trans.Shape = Part.makeCompound([p for p in trans_parts if p is not None])
    if obj_trans.ViewObject:
        obj_trans.ViewObject.ShapeColor = (0.28, 0.58, 0.80)

    w_prox, w_dist, split_x = build_anatomical_wing(sgn)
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
# 4. CURVED BALL-PENDULUM HALTERES (x2, posterior clear of wings & FPGA)
# ============================================================================
for sgn, sstr in [(-1, "Left"), (1, "Right")]:
    bx, by, bz = sgn * HALT_PIVOT_X, HALT_PIVOT_Y, HALT_PIVOT_Z
    base = Part.makeBox(0.45, 0.45, 0.28, Vector(bx - 0.225, by - 0.225, bz - 0.14))
    g0 = Part.makeBox(0.14, 0.14, 0.04, Vector(bx - 0.07, by + 0.18, bz + 0.12))
    g90 = Part.makeBox(0.04, 0.14, 0.14, Vector(bx + sgn * 0.18, by - 0.07, bz - 0.07))
    segs = [base, g0, g90]
    pts_h = []
    for k in range(13):
        u = k / 12.0
        hx = bx + sgn * (0.22 + 1.45 * u)
        hy = by - 1.35 * u - 0.25 * np.sin(np.pi * u)
        hz = bz - 0.25 * u + 0.18 * np.sin(np.pi * u)
        pts_h.append(Vector(hx, hy, hz))
    for k in range(12):
        st = make_strut(pts_h[k], pts_h[k+1], 0.042, 0.030)
        if st:
            segs.append(st)
    segs.append(Part.makeSphere(0.28, pts_h[-1]))  # 0.56 mm tungsten capitellum
    obj_h = doc.addObject("Part::Feature", f"Haltere_{sstr}")
    obj_h.Shape = Part.makeCompound(segs)
    if obj_h.ViewObject:
        obj_h.ViewObject.ShapeColor = (0.92, 0.62, 0.10)

# ============================================================================
# 5. RE-PROPORTIONED LOW-KNEE WIDE-STANCE HAMR LEGS (Zero FPGA Collision!)
# ============================================================================
# CoM-symmetric axial layout (Y_CoM ~ -0.95 mm), coxa mounts at X=+/-2.35, Z=-1.95
# Low knee Z_knee = -0.55..-0.40 mm (< FPGA bottom +0.165 mm, and |X_knee| >= 4.4 mm > FPGA +/-3.0 mm!)
LEG_CONFIGS = [
    # (name, side, y_mount, sweep_deg, coxa_L, femur_L, tibia_L, knee_z, foot_x_offset, is_ttm)
    ("Foreleg_Left",  -1,  3.35,  44, 1.35, 2.20, 3.35, -0.55, 2.85, False),
    ("Foreleg_Right",  1,  3.35,  44, 1.35, 2.20, 3.35, -0.55, 2.85, False),
    ("Midleg_Left",   -1, -0.95,   0, 1.45, 2.55, 3.70, -0.45, 4.10, True),
    ("Midleg_Right",   1, -0.95,   0, 1.45, 2.55, 3.70, -0.45, 4.10, True),
    ("Hindleg_Left",  -1, -5.25, -44, 1.40, 2.40, 3.55, -0.50, 3.05, False),
    ("Hindleg_Right",  1, -5.25, -44, 1.40, 2.40, 3.55, -0.50, 3.05, False),
]

leg_manifest = {}
for name, side, ym, sw_deg, lc, lf, lt, knee_z, foot_dx, is_ttm in LEG_CONFIGS:
    th = np.deg2rad(sw_deg)
    p_mount = Vector(side * 2.35, ym, -1.95)
    p_coxa = p_mount + Vector(side * lc * np.cos(th), lc * np.sin(th), -0.12)
    p_knee = p_coxa + Vector(side * lf * 0.72 * np.cos(th), lf * 0.72 * np.sin(th), knee_z - p_coxa.z)
    # Foot target flush at Z = -3.600 mm
    p_foot = Vector(p_mount.x + side * foot_dx, ym + (2.95 if sw_deg > 0 else (-3.05 if sw_deg < 0 else 0.0)), GND_Z)

    coxa = make_strut(p_mount, p_coxa, 0.19, 0.15)
    ctr_ball = Part.makeSphere(0.20, p_coxa)
    femur = make_strut(p_coxa, p_knee, 0.20, 0.15)
    knee_ball = Part.makeSphere(0.22, p_knee)
    tibia = make_strut(p_knee, p_foot + Vector(0, 0, 0.05), 0.15, 0.09)
    # Flat 3-toe gripping tarsal sole at Z = -3.600
    sole = Part.makeCylinder(0.32, 0.06, p_foot, Vector(0, 0, 1))
    parts = [coxa, ctr_ball, femur, knee_ball, tibia, sole]
    for ang_off in [-35, 0, 35]:
        a_toe = np.deg2rad(sw_deg + ang_off)
        p_t0 = p_foot + Vector(side * 0.22 * np.cos(a_toe), 0.22 * np.sin(a_toe), 0.03)
        p_t1 = p_foot + Vector(side * 0.42 * np.cos(a_toe), 0.42 * np.sin(a_toe), 0.02)
        toe = make_strut(p_t0, p_t1, 0.045, 0.020)
        if toe:
            parts.append(toe)
    if is_ttm:
        spring_cyl = Part.makeCylinder(0.24, 1.05, p_mount + Vector(0, -0.52, -0.18), Vector(0, 1, 0))
        parts.append(spring_cyl)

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
# 6. LATTICE CERTUS-NX LFD2NX-40 FPGA + ULTRA-CLOSE OSPI HYPERRAM + OPTICFLOW
# ============================================================================
# LFD2NX-40 (6.0 x 6.0 x 0.45 mm) cradled squarely on widened dorsal deck (zero overhang!)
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
obj_fpga.Label = "Lattice Certus-NX LFD2NX-40 (6x6mm, Gold-Yellow, 0mm Overhang)"
if obj_fpga.ViewObject:
    obj_fpga.ViewObject.ShapeColor = (0.94, 0.78, 0.12)

# OSPI HyperRAM WLCSP (0.25 mm south of FPGA south edge Y=-4.20 -> north edge at Y=-4.45)
ospi_box = Part.makeBox(OSPI_W, OSPI_L, OSPI_H, Vector(OSPI_CX - OSPI_W/2, OSPI_CY - OSPI_L/2, OSPI_Z0))
ospi_pins = []
for px in np.linspace(-0.99, 0.99, 12):
    ospi_pins.append(Part.makeBox(0.08, 0.25, 0.04, Vector(px - 0.04, -4.45, OSPI_Z0 + 0.04)))
obj_ospi = doc.addObject("Part::Feature", "OSPI_HyperRAM")
obj_ospi.Shape = Part.makeCompound([ospi_box] + ospi_pins)
obj_ospi.Label = "Octal-SPI HyperRAM WLCSP (0.25mm Close-Coupled to FPGA)"
if obj_ospi.ViewObject:
    obj_ospi.ViewObject.ShapeColor = (0.08, 0.10, 0.15)

# OpticFlow Dual-Lens Rostrum Sensor
rost_b = Part.makeBox(1.50, 1.15, 0.46, Vector(-0.75, 4.70, -0.23))
lens_l = Part.makeSphere(0.16, Vector(-0.38, 5.85, 0.0))
lens_r = Part.makeSphere(0.16, Vector( 0.38, 5.85, 0.0))
obj_opt = doc.addObject("Part::Feature", "OpticFlow")
obj_opt.Shape = Part.makeCompound([rost_b, lens_l, lens_r])
if obj_opt.ViewObject:
    obj_opt.ViewObject.ShapeColor = (0.16, 0.22, 0.28)

doc.recompute()

# ============================================================================
# 7. EXPORT JOINT-PIVOT-CENTERED STLS FOR MUJOCO + FULL ASSEMBLY STL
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

# Joint-origin offsets so every child STL in MuJoCo sits at [0,0,0] of its own joint pivot!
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

# Export single wing CFD profile/STL (1:1 metric in mm -> meters in OpenFOAM)
wing_cfd_stl = os.path.join(CAD_DIR, "orthocop_v3_4_wing_cfd.stl")
w_cfd = doc.getObject("Wing_Right").Shape.copy()
wt_cfd = doc.getObject("WingTip_Right").Shape.copy()
tmp_w = doc.addObject("Part::Feature", "_tmp_wing_cfd")
tmp_w.Shape = Part.makeCompound([w_cfd, wt_cfd])
doc.recompute()
Mesh.export([tmp_w], wing_cfd_stl)
doc.removeObject(tmp_w.Name)
doc.recompute()

# ============================================================================
# 8. AERODYNAMIC WING PLANFORM, MASS & CoM VERIFICATION
# ============================================================================
bb_fpga = doc.getObject("FPGA").Shape.BoundBox
bb_chas = doc.getObject("Chassis").Shape.BoundBox
bb_wl   = doc.getObject("Wing_Left").Shape.BoundBox
bb_ml   = doc.getObject("Midleg_Left").Shape.BoundBox
bb_hl   = doc.getObject("Hindleg_Left").Shape.BoundBox
bb_fl   = doc.getObject("Foreleg_Left").Shape.BoundBox

# Compute exact single-wing area S_wing (mm^2), mean chord c_mean (mm), and 2nd moment R2 (mm)
u_s = np.linspace(0.0, 1.0, 200)
du = u_s[1] - u_s[0]
dr = WING_SPAN * du
s_wing = 0.0
r2_int = 0.0
r_list = []
c_list = []
for ui in u_s:
    r = (0.30 + ui * WING_SPAN)  # distance from shoulder pivot along wing span
    ch = max(0.38, 0.85 * ((1.0 - ui) ** 1.6) + 6.45 * (ui ** 0.42) * ((1.0 - ui) ** 0.65) + 0.45 * np.sin(np.pi * ui))
    s_wing += ch * dr
    r2_int += (r ** 2) * ch * dr
    c_list.append(ch)
c_mean = s_wing / WING_SPAN
r2_mm = float(np.sqrt(r2_int / max(s_wing, 1e-6)))

# Compute total mass & Center of Mass
densities = {
    "Chassis": 1.78e-3, "PZT": 7.80e-3, "Wing": 1.45e-3, "Transmission": 1.78e-3,
    "Haltere": 8.50e-3, "Foreleg": 1.78e-3, "Midleg": 2.10e-3, "Hindleg": 1.78e-3,
    "Optic": 1.85e-3,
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
        dens = 1.78e-3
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

manifest_v34 = {
    "wing_pivot_mm": [WING_PIVOT_X, WING_PIVOT_Y, WING_PIVOT_Z],
    "wing_split_dx_mm": round(SPLIT_U * WING_SPAN, 4),
    "wingspan_single_mm": WING_SPAN,
    "wingspan_total_mm": round(2 * (WING_PIVOT_X + WING_SPAN), 3),
    "single_wing_area_mm2": round(float(s_wing), 2),
    "mean_chord_mm": round(float(c_mean), 3),
    "max_chord_mm": round(float(max(c_list)), 3),
    "r2_gyration_mm": round(float(r2_mm), 3),
    "total_mass_mg": round(float(tot_m), 2),
    "com_mm": [round(float(com.x), 3), round(float(com.y), 3), round(float(com.z), 3)],
    "mass_breakdown_mg": mass_breakdown_mg,
    "haltere_pivot_mm": [HALT_PIVOT_X, HALT_PIVOT_Y, HALT_PIVOT_Z],
    "fpga_bounds_mm": {"x": [bb_fpga.XMin, bb_fpga.XMax], "y": [bb_fpga.YMin, bb_fpga.YMax], "z": [bb_fpga.ZMin, bb_fpga.ZMax]},
    "chassis_bounds_mm": {"x": [bb_chas.XMin, bb_chas.XMax], "y": [bb_chas.YMin, bb_chas.YMax], "z": [bb_chas.ZMin, bb_chas.ZMax]},
    "clearances_mm": {
        "fpga_lateral_rail_support": round(bb_chas.XMax - bb_fpga.XMax, 3),
        "wing_above_fpga_z": round(WING_PIVOT_Z - bb_fpga.ZMax, 3),
        "wing_outside_fpga_x": round(WING_PIVOT_X - bb_fpga.XMax, 3),
        "midleg_knee_below_fpga_z": round(bb_fpga.ZMin - bb_ml.ZMax, 3),
        "foreleg_knee_below_fpga_z": round(bb_fpga.ZMin - bb_fl.ZMax, 3),
        "hindleg_knee_below_fpga_z": round(bb_fpga.ZMin - bb_hl.ZMax, 3),
        "ospi_fpga_gap_y": round(bb_fpga.YMin - doc.getObject("OSPI_HyperRAM").Shape.BoundBox.YMax, 3),
    },
    "legs": leg_manifest,
}
with open(os.path.join(PARAMS_DIR, "v3_4_cad_manifest.json"), "w") as f:
    json.dump(manifest_v34, f, indent=2)

print("V3.4 FREECAD REBUILD OK: mass=", manifest_v34["total_mass_mg"], "mg, com=", manifest_v34["com_mm"],
      "S_wing=", manifest_v34["single_wing_area_mm2"], "mm2, c_mean=", manifest_v34["mean_chord_mm"], "mm")
