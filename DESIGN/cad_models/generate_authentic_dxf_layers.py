import ezdxf
from ezdxf import colors
import numpy as np

def create_layer_dxf(filename):
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    doc.header['$INSUNITS'] = 4 # Millimeters
    return doc, msp

# -------------------------------------------------------------
# 1. AUTHENTIC CARBON-FIBER CHASSIS TRUSS LAYER
# -------------------------------------------------------------
doc_c, msp_c = create_layer_dxf("DESIGN/cad_models/dxf_laser_layers/layer_cf_chassis.dxf")
# Outer contour of the space-frame chassis
chassis_outline = [
    (-2.4, -4.5), (-1.2, -8.5), (1.2, -8.5), (2.4, -4.5),
    (2.4, 3.5), (1.2, 5.8), (-1.2, 5.8), (-2.4, 3.5)
]
msp_c.add_lwpolyline(chassis_outline, close=True, dxfattribs={"color": colors.WHITE})

# Warren truss lightening windows
for y_win in [-6.0, -3.5, -1.0, 1.5, 3.5]:
    msp_c.add_lwpolyline([(-1.8, y_win), (1.8, y_win), (1.8, y_win + 1.2), (-1.8, y_win + 1.2)], close=True, dxfattribs={"color": colors.CYAN})

# FPGA central mounting pocket
msp_c.add_lwpolyline([(-1.5, -0.8), (1.5, -0.8), (1.5, 1.4), (-1.5, 1.4)], close=True, dxfattribs={"color": colors.YELLOW})

# Coxa mounting tabs for 6 legs
for side in [-1, 1]:
    for y_tab in [3.5, -1.0, -6.0]:
        msp_c.add_lwpolyline([
            (side * 2.4, y_tab - 0.45), (side * 3.0, y_tab - 0.45),
            (side * 3.0, y_tab + 0.45), (side * 2.4, y_tab + 0.45)
        ], close=True, dxfattribs={"color": colors.GREEN})

doc_c.saveas("DESIGN/cad_models/dxf_laser_layers/layer_cf_chassis.dxf")
print("Saved: layer_cf_chassis.dxf")

# -------------------------------------------------------------
# 2. AUTHENTIC ROBOBEE WING TRUSS & MEMBRANE LAYER
# -------------------------------------------------------------
doc_w, msp_w = create_layer_dxf("DESIGN/cad_models/dxf_laser_layers/layer_wings_truss.dxf")
span = 12.5
N = 60
u = np.linspace(0, 1, N)

for side in [-1, 1]:
    root_x = side * 3.8
    root_y = 3.2
    
    # Wing perimeter (Mylar membrane outline)
    pts_le = []
    pts_te = []
    for ui in u:
        px = root_x + side * ui * span
        py_le = root_y + (0.5 * np.sin(np.pi * ui**0.7) + 0.15 * ui)
        chord_i = 1.0 * (1 - ui)**1.2 + 3.8 * (ui**0.4) * (1 - ui)**0.8 + 0.35 * ui**2
        py_te = py_le - chord_i
        pts_le.append((px, py_le))
        pts_te.append((px, py_te))
        
    theta_tip = np.linspace(np.pi/2, -np.pi/2, 10)
    r_tip = (pts_le[-1][1] - pts_te[-1][1]) / 2.0
    y_tip_ctr = (pts_le[-1][1] + pts_te[-1][1]) / 2.0
    pts_tip = [(pts_le[-1][0] + side * r_tip * np.cos(th), y_tip_ctr + r_tip * np.sin(th)) for th in theta_tip]
    
    wing_poly = pts_le + pts_tip + pts_te[::-1]
    msp_w.add_lwpolyline(wing_poly, close=True, dxfattribs={"color": colors.CYAN})
    
    # Costa Leading Edge Carbon Spar
    msp_w.add_lwpolyline(pts_le, dxfattribs={"color": colors.WHITE})
    
    # Radial vein (Rs)
    pts_rs = [(p_le[0], p_le[1] - 0.35 * (p_le[1] - p_te[1])) for p_le, p_te in zip(pts_le[:int(0.70*N)], pts_te[:int(0.70*N)])]
    msp_w.add_lwpolyline(pts_rs, dxfattribs={"color": colors.WHITE})
    
    # Medial vein (M)
    pts_m = [(p_le[0], p_le[1] - 0.65 * (p_le[1] - p_te[1])) for p_le, p_te in zip(pts_le[int(0.15*N):int(0.85*N)], pts_te[int(0.15*N):int(0.85*N)])]
    msp_w.add_lwpolyline(pts_m, dxfattribs={"color": colors.WHITE})
    
    # Diagonal structural cross-veins (preventing chordwise billowing)
    truss_indices = [(int(0.15*N), int(0.25*N)), (int(0.30*N), int(0.42*N)), (int(0.45*N), int(0.58*N)), (int(0.60*N), int(0.72*N)), (int(0.75*N), int(0.86*N))]
    for idx_le, idx_te in truss_indices:
        p_le = pts_le[idx_le]
        p_rs = pts_rs[min(idx_le, len(pts_rs)-1)]
        p_te = pts_te[idx_te]
        msp_w.add_line(p_le, p_rs, dxfattribs={"color": colors.WHITE})
        msp_w.add_line(p_rs, p_te, dxfattribs={"color": colors.WHITE})
        
    # Pitch Sleeve Stop hinge at root
    msp_w.add_lwpolyline([
        (root_x - side*0.45, root_y - 0.55), (root_x + side*0.45, root_y - 0.55),
        (root_x + side*0.45, root_y + 0.55), (root_x - side*0.45, root_y + 0.55)
    ], close=True, dxfattribs={"color": colors.YELLOW})

doc_w.saveas("DESIGN/cad_models/dxf_laser_layers/layer_wings_truss.dxf")
print("Saved: layer_wings_truss.dxf")

# -------------------------------------------------------------
# 3. HARVARD HAMR 6-LEGGED ARTICULATED CARBON TRUSS LAYER
# -------------------------------------------------------------
doc_l, msp_l = create_layer_dxf("DESIGN/cad_models/dxf_laser_layers/layer_hamr_6legs_carbon.dxf")
leg_specs = [
    ("Foreleg", 3.5, 1.2, 3.2, 3.8, 40.0),
    ("Midleg_TTM", -1.0, 1.4, 3.8, 4.2, 5.0),
    ("Hindleg", -6.0, 1.5, 4.5, 5.2, -45.0)
]
for name, ym, lc, lf, lt, sweep in leg_specs:
    for side in [-1, 1]:
        bx = side * 5.0
        by = ym
        th = np.deg2rad(sweep)
        # Coxa link (0.6 mm wide carbon strut)
        msp_l.add_lwpolyline([(bx, by), (bx + side*lc*np.cos(th), by + lc*np.sin(th)), (bx + side*lc*np.cos(th), by + lc*np.sin(th) + 0.6), (bx, by + 0.6)], close=True, dxfattribs={"color": colors.CYAN})
        # Femur link (muscular tapered carbon link)
        fx0 = bx + side*lc*np.cos(th)
        fy0 = by + lc*np.sin(th)
        fx1 = fx0 + side*lf*np.cos(th)
        fy1 = fy0 + lf*np.sin(th)
        msp_l.add_lwpolyline([(fx0, fy0), (fx1, fy1), (fx1, fy1 + 0.5), (fx0, fy0 + 0.7)], close=True, dxfattribs={"color": colors.CYAN})
        # Tibia link (slender elastic carbon link)
        tx1 = fx1 + side*lt*np.cos(th)
        ty1 = fy1 + lt*np.sin(th)
        msp_l.add_lwpolyline([(fx1, fy1 + 0.1), (tx1, ty1 + 0.1), (tx1, ty1 + 0.4), (fx1, fy1 + 0.4)], close=True, dxfattribs={"color": colors.CYAN})
        # Tarsus ground claw
        msp_l.add_circle((tx1, ty1 + 0.25), radius=0.22, dxfattribs={"color": colors.GREEN})
        if "TTM" in name:
            # Bistable jump spring housing and latch pin slot
            msp_l.add_lwpolyline([(fx0 - side*0.4, fy0 - 0.5), (fx0 + side*0.8, fy0 - 0.5), (fx0 + side*0.8, fy0 + 0.5), (fx0 - side*0.4, fy0 + 0.5)], close=True, dxfattribs={"color": colors.RED})
            msp_l.add_circle((fx0 + side*0.2, fy0), radius=0.15, dxfattribs={"color": colors.YELLOW})

doc_l.saveas("DESIGN/cad_models/dxf_laser_layers/layer_hamr_6legs_carbon.dxf")
print("Saved: layer_hamr_6legs_carbon.dxf")

# -------------------------------------------------------------
# 4. ACTIVE HALTERE & STRAIN GAUGE FABRICATION LAYER
# -------------------------------------------------------------
doc_h, msp_h = create_layer_dxf("DESIGN/cad_models/dxf_laser_layers/layer_haltere_cad.dxf")
for side in [-1, 1]:
    hx = side * 2.5
    hy = -2.2
    # Actuator mounting collar
    msp_h.add_lwpolyline([(hx - side*0.35, hy - 0.6), (hx + side*0.35, hy - 0.6), (hx + side*0.35, hy + 0.6), (hx - side*0.35, hy + 0.6)], close=True, dxfattribs={"color": colors.WHITE})
    # Campaniform sensilla collar circle
    msp_h.add_circle((hx + side*0.4, hy - 0.2), radius=0.25, dxfattribs={"color": colors.YELLOW})
    # Tapered stalk vector
    msp_h.add_line((hx + side*0.5, hy - 0.4), (hx + side*2.8, hy - 1.5), dxfattribs={"color": colors.WHITE})
    # Tungsten bulb perimeter
    msp_h.add_circle((hx + side*2.8, hy - 1.5), radius=0.195, dxfattribs={"color": colors.RED})
    # Orthogonal 90 deg Coriolis gauge pad
    msp_h.add_lwpolyline([(hx + side*0.6, hy - 0.28), (hx + side*0.65, hy - 0.28), (hx + side*0.65, hy - 0.12), (hx + side*0.6, hy - 0.12)], close=True, dxfattribs={"color": colors.GREEN})

doc_h.saveas("DESIGN/cad_models/dxf_laser_layers/layer_haltere_cad.dxf")
print("Saved: layer_haltere_cad.dxf")

# -------------------------------------------------------------
# 5. KAPTON FLEXURE HINGE CUTOUT LAYER (7.5 um)
# -------------------------------------------------------------
doc_k, msp_k = create_layer_dxf("DESIGN/cad_models/dxf_laser_layers/layer_kapton_flexures.dxf")
# Transmission 4-bar flexure gaps (45 um slit cuts)
for side in [-1, 1]:
    tx = side * 2.8
    ty = 2.8
    msp_k.add_line((tx - 0.4, ty - 0.3), (tx + 0.4, ty - 0.3), dxfattribs={"color": colors.MAGENTA})
    msp_k.add_line((tx - 0.4, ty + 0.3), (tx + 0.4, ty + 0.3), dxfattribs={"color": colors.MAGENTA})
    # Wing root pitch flexure
    msp_k.add_line((side * 3.8 - 0.3, 3.2), (side * 3.8 + 0.3, 3.2), dxfattribs={"color": colors.MAGENTA})
    # Leg trochanter & knee flexure gaps
    for ym in [3.5, -1.0, -6.0]:
        msp_k.add_circle((side * 3.0, ym), radius=0.08, dxfattribs={"color": colors.MAGENTA})

doc_k.saveas("DESIGN/cad_models/dxf_laser_layers/layer_kapton_flexures.dxf")
print("Saved: layer_kapton_flexures.dxf")
print("All authentic DXF laser layers generated successfully!")
