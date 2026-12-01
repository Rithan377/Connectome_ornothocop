#!/usr/bin/env python3
"""
Generate authentic DXF laser-machining layers for OrthoCop V3.1
5-layer CF/Kapton laminate stack:
  Layer 1: CF structural top (chassis top plate, wing spars, leg linkages)
  Layer 2: Kapton flexure hinges (all living hinges, 7.5 μm)
  Layer 3: CF structural core (chassis sidewalls + internal braces)
  Layer 4: Kapton bottom flexures (ventral fold lines)
  Layer 5: CF structural bottom (bottom plate, PZT bay, coxa mounts)
"""
import numpy as np
import os

workspace = "/home/rithan/orthocop_connectome"
dxf_dir = os.path.join(workspace, "DESIGN/cad_models/dxf_laser_layers")
os.makedirs(dxf_dir, exist_ok=True)

# Parameters (mm)
BODY_L = 13.0
BODY_W = 4.0
WING_SPAN = 12.5
WING_CHORD_MAX = 4.2
HALTERE_L = 2.5

def write_dxf(filename, entities):
    """Write a minimal DXF file with LINE and ARC entities."""
    with open(filename, 'w') as f:
        f.write("0\nSECTION\n2\nENTITIES\n")
        for ent in entities:
            if ent['type'] == 'LINE':
                f.write(f"0\nLINE\n8\n{ent['layer']}\n")
                f.write(f"10\n{ent['x1']:.4f}\n20\n{ent['y1']:.4f}\n30\n0.0\n")
                f.write(f"11\n{ent['x2']:.4f}\n21\n{ent['y2']:.4f}\n31\n0.0\n")
            elif ent['type'] == 'CIRCLE':
                f.write(f"0\nCIRCLE\n8\n{ent['layer']}\n")
                f.write(f"10\n{ent['cx']:.4f}\n20\n{ent['cy']:.4f}\n30\n0.0\n")
                f.write(f"40\n{ent['r']:.4f}\n")
            elif ent['type'] == 'ARC':
                f.write(f"0\nARC\n8\n{ent['layer']}\n")
                f.write(f"10\n{ent['cx']:.4f}\n20\n{ent['cy']:.4f}\n30\n0.0\n")
                f.write(f"40\n{ent['r']:.4f}\n50\n{ent['start_angle']:.2f}\n51\n{ent['end_angle']:.2f}\n")
        f.write("0\nENDSEC\n0\nEOF\n")

def rect_lines(x, y, w, h, layer):
    return [
        {'type': 'LINE', 'layer': layer, 'x1': x, 'y1': y, 'x2': x+w, 'y2': y},
        {'type': 'LINE', 'layer': layer, 'x1': x+w, 'y1': y, 'x2': x+w, 'y2': y+h},
        {'type': 'LINE', 'layer': layer, 'x1': x+w, 'y1': y+h, 'x2': x, 'y2': y+h},
        {'type': 'LINE', 'layer': layer, 'x1': x, 'y1': y+h, 'x2': x, 'y2': y},
    ]

# ============================================================================
# LAYER 1: CF Top Plate (chassis top, wing roots, FPGA pocket)
# ============================================================================
L1 = []
# Main body outline (tapered nose/tail)
body_pts = [
    (-BODY_W/2, -BODY_L*0.55),   # rear-left
    (-BODY_W/2, BODY_L*0.30),    # front-left (before taper)
    (-1.0, BODY_L*0.45),          # nose-left
    (0, BODY_L*0.48),             # nose tip
    (1.0, BODY_L*0.45),           # nose-right
    (BODY_W/2, BODY_L*0.30),     # front-right
    (BODY_W/2, -BODY_L*0.55),    # rear-right
    (1.5, -BODY_L*0.60),          # tail-right
    (0, -BODY_L*0.63),            # tail tip
    (-1.5, -BODY_L*0.60),         # tail-left
]
for i in range(len(body_pts)):
    j = (i + 1) % len(body_pts)
    L1.append({'type': 'LINE', 'layer': 'CF_TOP', 
               'x1': body_pts[i][0], 'y1': body_pts[i][1],
               'x2': body_pts[j][0], 'y2': body_pts[j][1]})

# Lightening cutout windows (3)
for y_c in [-4.5, -1.0, 2.5]:
    L1 += rect_lines(-(BODY_W-1.2)/2, y_c, BODY_W-1.2, 2.0, 'CF_TOP')

# FPGA pocket
L1 += rect_lines(-1.6, -1.2, 3.2, 2.4, 'CF_TOP')

# Wing shoulder tabs + elevated scapula pylon fold tabs (V3.2 widened to ±3.90 mm at Y=2.80)
for sign in [-1, 1]:
    tx = sign * BODY_W/2
    L1 += rect_lines(tx + (0 if sign == 1 else -1.90), 1.9, 1.90, 1.8, 'CF_TOP')

write_dxf(os.path.join(dxf_dir, "layer1_cf_top_plate.dxf"), L1)
print(f"Layer 1: {len(L1)} entities (CF top plate + V3.2 widened scapula pylon tabs)")

# ============================================================================
# LAYER 2: Kapton Flexure Hinges
# ============================================================================
L2 = []
# Side wall fold lines (Kapton living hinges along top plate edges)
for sign in [-1, 1]:
    x = sign * BODY_W/2
    L2.append({'type': 'LINE', 'layer': 'KAPTON_FLEXURE',
               'x1': x, 'y1': -BODY_L*0.50, 'x2': x, 'y2': BODY_L*0.30})

# Bottom plate fold lines
for sign in [-1, 1]:
    x = sign * (BODY_W/2 - 0.2)
    L2.append({'type': 'LINE', 'layer': 'KAPTON_FLEXURE',
               'x1': x, 'y1': -BODY_L*0.45, 'x2': x, 'y2': BODY_L*0.25})

# Wing passive pitch hinge lines (at V3.2 widened ±3.90 mm, Y=2.80) + aeroelastic split crease (|X|=10.20)
for sign in [-1, 1]:
    wx = sign * 3.90
    L2.append({'type': 'LINE', 'layer': 'KAPTON_FLEXURE',
               'x1': wx, 'y1': 2.00, 'x2': wx, 'y2': 3.20})
    sx = sign * 10.20
    L2.append({'type': 'LINE', 'layer': 'KAPTON_FLEXURE',
               'x1': sx, 'y1': 1.15, 'x2': sx, 'y2': 3.05})

# Leg ThC pivot flexure zones (6 legs)
for sign in [-1, 1]:
    for y_m in [3.5, -0.5, -5.0]:
        cx = sign * (BODY_W/2 - 0.2)
        L2.append({'type': 'CIRCLE', 'layer': 'KAPTON_FLEXURE',
                   'cx': cx, 'cy': y_m, 'r': 0.15})

# Haltere base flexure zones
for sign in [-1, 1]:
    hx = sign * (BODY_W/2 - 0.3)
    L2.append({'type': 'CIRCLE', 'layer': 'KAPTON_FLEXURE',
               'cx': hx, 'cy': -3.5, 'r': 0.20})

write_dxf(os.path.join(dxf_dir, "layer2_kapton_flexures.dxf"), L2)
print(f"Layer 2: {len(L2)} entities (Kapton flexure hinges)")

# ============================================================================
# LAYER 3: Wing Venation + Membrane Outline
# ============================================================================
L3 = []
N_pts = 60
u = np.linspace(0, 1, N_pts)

for sign in [-1, 1]:
    root_x = sign * 3.90
    root_y = 2.80
    
    # Planform outline
    pts_le = []
    pts_te = []
    for ui in u:
        px_w = root_x + sign * ui * WING_SPAN
        py_le = root_y + 0.24 * np.sin(np.pi * ui**0.7)
        chord = 0.8 * (1 - ui)**1.2 + 2.8 * (ui**0.42) * (1 - ui)**0.75 + 0.25 * ui**2.5
        py_te = py_le - chord
        pts_le.append((px_w, py_le))
        pts_te.append((px_w, py_te))
    
    # Leading edge outline
    for i in range(len(pts_le) - 1):
        L3.append({'type': 'LINE', 'layer': 'WING_VENATION',
                   'x1': pts_le[i][0], 'y1': pts_le[i][1],
                   'x2': pts_le[i+1][0], 'y2': pts_le[i+1][1]})
    # Trailing edge outline
    for i in range(len(pts_te) - 1):
        L3.append({'type': 'LINE', 'layer': 'WING_VENATION',
                   'x1': pts_te[i][0], 'y1': pts_te[i][1],
                   'x2': pts_te[i+1][0], 'y2': pts_te[i+1][1]})
    
    # Rs vein (32% chord, to 70% span)
    for i in range(int(0.70 * N_pts)):
        frac = 0.32
        px1, py1_le = pts_le[i]
        px2, py2_le = pts_le[i+1]
        _, py1_te = pts_te[i]
        _, py2_te = pts_te[i+1]
        y1 = py1_le - frac * (py1_le - py1_te)
        y2 = py2_le - frac * (py2_le - py2_te)
        L3.append({'type': 'LINE', 'layer': 'WING_VENATION',
                   'x1': px1, 'y1': y1, 'x2': px2, 'y2': y2})
    
    # M vein (62% chord, 12-85% span)
    for i in range(int(0.12 * N_pts), int(0.85 * N_pts)):
        frac = 0.62
        px1, py1_le = pts_le[i]
        px2, py2_le = pts_le[i+1]
        _, py1_te = pts_te[i]
        _, py2_te = pts_te[i+1]
        y1 = py1_le - frac * (py1_le - py1_te)
        y2 = py2_le - frac * (py2_le - py2_te)
        L3.append({'type': 'LINE', 'layer': 'WING_VENATION',
                   'x1': px1, 'y1': y1, 'x2': px2, 'y2': y2})
    
    # Cu vein (82% chord, 8-60% span)
    for i in range(int(0.08 * N_pts), int(0.60 * N_pts)):
        frac = 0.82
        px1, py1_le = pts_le[i]
        px2, py2_le = pts_le[i+1]
        _, py1_te = pts_te[i]
        _, py2_te = pts_te[i+1]
        y1 = py1_le - frac * (py1_le - py1_te)
        y2 = py2_le - frac * (py2_le - py2_te)
        L3.append({'type': 'LINE', 'layer': 'WING_VENATION',
                   'x1': px1, 'y1': y1, 'x2': px2, 'y2': y2})
    
    # Cross-veins at 15, 30, 45, 60, 75% span
    for u_cv in [0.15, 0.30, 0.45, 0.60, 0.75]:
        idx = int(u_cv * N_pts)
        px, py_le = pts_le[idx]
        _, py_te = pts_te[idx]
        for frac_a, frac_b in [(0, 0.32), (0.32, 0.62), (0.62, 0.82)]:
            ya = py_le - frac_a * (py_le - py_te)
            yb = py_le - frac_b * (py_le - py_te)
            L3.append({'type': 'LINE', 'layer': 'WING_VENATION',
                       'x1': px, 'y1': ya, 'x2': px, 'y2': yb})

write_dxf(os.path.join(dxf_dir, "layer3_wing_venation.dxf"), L3)
print(f"Layer 3: {len(L3)} entities (wing venation)")

# ============================================================================
# LAYER 4: Leg Linkages (flat-folded)
# ============================================================================
L4 = []
# Each leg as flat linkage layout (coxa + femur + tibia struts, fold lines)
leg_params = [
    ("FL", -8, 15, 1.3, 2.5, 3.5),   # Foreleg left
    ("FR", -8, 10, 1.3, 2.5, 3.5),   # Foreleg right
    ("ML", -8, 5, 1.5, 3.0, 4.0),    # Midleg left
    ("MR", -8, 0, 1.5, 3.0, 4.0),    # Midleg right
    ("HL", -8, -5, 1.4, 3.2, 4.5),   # Hindleg left
    ("HR", -8, -10, 1.4, 3.2, 4.5),  # Hindleg right
]
for name, x_off, y_off, lc, lf, lt in leg_params:
    # Coxa strut outline
    L4 += rect_lines(x_off, y_off, lc, 0.4, 'LEG_LINKAGE')
    # Fold line (Kapton hinge)
    L4.append({'type': 'LINE', 'layer': 'LEG_LINKAGE',
               'x1': x_off + lc, 'y1': y_off, 'x2': x_off + lc, 'y2': y_off + 0.4})
    # Femur strut
    L4 += rect_lines(x_off + lc + 0.045, y_off, lf, 0.35, 'LEG_LINKAGE')
    # Fold line
    L4.append({'type': 'LINE', 'layer': 'LEG_LINKAGE',
               'x1': x_off + lc + lf + 0.045, 'y1': y_off,
               'x2': x_off + lc + lf + 0.045, 'y2': y_off + 0.35})
    # Tibia strut + V3.2 flat tarsal sole pad & splayed toes
    L4 += rect_lines(x_off + lc + lf + 0.09, y_off, lt, 0.28, 'LEG_LINKAGE')
    foot_x = x_off + lc + lf + 0.09 + lt
    L4.append({'type': 'CIRCLE', 'layer': 'LEG_LINKAGE',
               'cx': foot_x + 0.18, 'cy': y_off + 0.14, 'r': 0.34})
    # Joint circles
    for jx in [x_off, x_off + lc, x_off + lc + lf + 0.045]:
        L4.append({'type': 'CIRCLE', 'layer': 'LEG_LINKAGE',
                   'cx': jx, 'cy': y_off + 0.2, 'r': 0.18})

write_dxf(os.path.join(dxf_dir, "layer4_leg_linkages.dxf"), L4)
print(f"Layer 4: {len(L4)} entities (leg linkages + flat tarsal pads)")

# ============================================================================
# LAYER 5: V3.2 Haltere Curved Stalk + 0.56mm Tungsten Sphere + Sensor Pads
# ============================================================================
L5 = []
for sign in [-1, 1]:
    hx = sign * 1.70
    hy = -3.50
    L5 += rect_lines(hx - 0.30, hy - 0.20, 0.60, 0.40, 'HALTERE')
    pts_h = [
        (hx + sign * (0.30 * np.sin(f * np.pi * 0.4) + 0.10 * f), hy - 1.80 * f)
        for f in np.linspace(0.0, 1.0, 13)
    ]
    for a, b in zip(pts_h[:-1], pts_h[1:]):
        L5.append({'type': 'LINE', 'layer': 'HALTERE', 'x1': a[0], 'y1': a[1], 'x2': b[0], 'y2': b[1]})
    tip_x, tip_y = pts_h[-1]
    L5.append({'type': 'CIRCLE', 'layer': 'HALTERE', 'cx': tip_x, 'cy': tip_y, 'r': 0.28})
    L5 += rect_lines(hx - 0.06, hy + 0.20, 0.12, 0.15, 'HALTERE')
    L5 += rect_lines(hx + sign * 0.20, hy - 0.075, 0.03, 0.15, 'HALTERE')

write_dxf(os.path.join(dxf_dir, "layer5_haltere_sensors.dxf"), L5)
print(f"Layer 5: {len(L5)} entities (haltere sensors)")

print(f"\nAll 5 DXF layers written to: {dxf_dir}")
print("Files:")
for f in sorted(os.listdir(dxf_dir)):
    if f.endswith('.dxf'):
        fpath = os.path.join(dxf_dir, f)
        print(f"  {f} ({os.path.getsize(fpath)} bytes)")

