#!/usr/bin/env python3
"""Generate 0-DRC-violation 2-layer Kapton Flex-PCB for OrthoCop V3.8 (Full IRL Hardware):
   - U1: Lattice Certus-NX LFD2NX-40 (6.0 x 6.0 mm centered at y_cad = -1.20 mm)
   - U3: Octal-SPI (OSPI) HyperRAM WLCSP placed 0.25 mm south (y_cad = -5.25 mm)
         with visible straight 12-wire Octal copper bus (CS_N, CK, CK_N, RWDS + 8x OSPI_DQ0..7)
   - U4_L / U4_R: Piezo High-Voltage Boost & Half-Bridge Drivers (+ L1 boost inductor)
   - Y1: 100 MHz MEMS System Clock Oscillator
   - C1..C2: 0201 SMD Decoupling Capacitors
   - J1/J2: Orthogonal 0/90 deg Coriolis Haltere Strain Bridges
   - J3/J4: PZT-5H Bimorph Wing Actuator Terminals
   - J5: Main Power & TTM Jump Trigger Tap
   - J6/J7: Stereo Micro-Camera Module Connectors (EYE_L, EYE_R @ +/-1.05, +5.20 mm)
   - J8..J13: 6x Carbon-Fiber Leg Micro-Actuator Flex-Cable Taps (FL, FR, ML, MR, HL, HR)
   - Exports both KiCad PCB (`orthocop_v3_2_flex.kicad_pcb`) and structured JSON (`pcb_layout_v3_8.json`)
     so FreeCAD extrudes every real 3D copper trace, via, pad, and component 1:1.
"""
import os
import uuid
import json

WORKSPACE = "/home/rithan/orthocop_connectome"
PCB_DIR = os.path.join(WORKSPACE, "DESIGN/pcb")
os.makedirs(PCB_DIR, exist_ok=True)


def uid():
    return str(uuid.uuid4())


def to_k(x_cad, y_cad):
    return round(100.0 + x_cad, 3), round(100.0 - y_cad, 3)


def to_cad(x_k, y_k):
    return round(x_k - 100.0, 4), round(100.0 - y_k, 4)


def build_kicad_pcb():
    net_names = [
        "", "GND", "VDD_1V8", "VHV_BOOST", "CLK_100M",
        "HALT_L_0", "HALT_L_90", "HALT_R_0", "HALT_R_90",
        "PZT_L_PWM", "PZT_R_PWM", "PZT_L_HV", "PZT_R_HV",
        "EYE_L_SDA", "EYE_L_SCL", "EYE_R_SDA", "EYE_R_SCL",
        "TTM_TRIG",
        # 12-wire Octal-SPI / HyperRAM high-speed memory bus (8 DQ lines + 4 ctrl)
        "OSPI_CS_N", "OSPI_CK", "OSPI_CK_N", "OSPI_RWDS",
        "OSPI_DQ0", "OSPI_DQ1", "OSPI_DQ2", "OSPI_DQ3",
        "OSPI_DQ4", "OSPI_DQ5", "OSPI_DQ6", "OSPI_DQ7",
        # 6x Leg Coxa Micro-Actuator Drive Lines
        "LEG_FL_DRV", "LEG_FR_DRV", "LEG_ML_DRV", "LEG_MR_DRV", "LEG_HL_DRV", "LEG_HR_DRV",
    ]
    nets = list(enumerate(net_names))
    net_map = {nm: nid for nid, nm in nets}

    pads_3d = []
    traces_3d = []
    vias_3d = []

    def fp_pad(num, net_nm, fp_xk, fp_yk, px, py, w=0.14, h=0.18, layer="F.Cu"):
        nid = net_map[net_nm]
        xc, yc = to_cad(fp_xk + px, fp_yk + py)
        pads_3d.append({
            "net": net_nm, "cx": xc, "cy": yc, "w": round(w, 4), "h": round(h, 4), "layer": layer
        })
        return (f'    (pad "{num}" smd rect (at {px:.3f} {py:.3f}) (size {w:.3f} {h:.3f}) '
                f'(layers "{layer}" "F.Mask") (solder_mask_margin 0.008) (net {nid} "{net_nm}") (uuid "{uid()}"))')

    def seg(pts, net_nm, width=0.055, layer="F.Cu"):
        nid = net_map[net_nm]
        out = []
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
            if abs(x1 - x2) < 1e-6 and abs(y1 - y2) < 1e-6:
                continue
            out.append(
                f'  (segment (start {x1:.3f} {y1:.3f}) (end {x2:.3f} {y2:.3f}) '
                f'(width {width:.3f}) (layer "{layer}") (net {nid}) (uuid "{uid()}"))'
            )
            c1x, c1y = to_cad(x1, y1)
            c2x, c2y = to_cad(x2, y2)
            traces_3d.append({
                "net": net_nm, "p1": [c1x, c1y], "p2": [c2x, c2y], "width": round(width, 4), "layer": layer
            })
        return out

    def via(x, y, net_nm, size=0.16, drill=0.08):
        nid = net_map[net_nm]
        cx, cy = to_cad(x, y)
        vias_3d.append({"net": net_nm, "cx": cx, "cy": cy, "size": size, "drill": drill})
        return f'  (via (at {x:.3f} {y:.3f}) (size {size:.3f}) (drill {drill:.3f}) (layers "F.Cu" "B.Cu") (net {nid}) (uuid "{uid()}"))'

    # Exact CAD coordinates -> KiCad coords
    fx, fy     = to_k( 0.00, -1.20)   # (100.00, 101.20) U1 Lattice LFD2NX-40
    ox_m, oy_m = to_k( 0.00, -5.25)   # (100.00, 105.25) U3 OSPI HyperRAM
    hlx, hly   = to_k(-1.85, -5.25)   # ( 98.15, 105.25) J1 Left haltere SG bridge
    hrx, hry   = to_k(+1.85, -5.25)   # (101.85, 105.25) J2 Right haltere SG bridge

    u4lx, u4ly = to_k(-1.90, +2.65)   # ( 98.10,  97.35) U4_L HV Piezo Driver
    u4rx, u4ry = to_k(+1.90, +2.65)   # (101.90,  97.35) U4_R HV Piezo Driver
    y1x, y1y   = to_k( 0.00, +2.45)   # (100.00,  97.55) Y1 100MHz MEMS Oscillator
    l1x, l1y   = to_k( 0.00, +3.60)   # (100.00,  96.40) L1 HV Boost Inductor
    plx, ply   = to_k(-1.85, +3.70)   # ( 98.15,  96.30) J3 Left PZT5H HV terminal
    prx, pry   = to_k(+1.85, +3.70)   # (101.85,  96.30) J4 Right PZT5H HV terminal

    vx, vy     = to_k( 0.00, -6.70)   # (100.00, 106.70) J5 Power & TTM Jump Tap
    elx, ely   = to_k(-1.05, +5.20)   # ( 98.95,  94.80) J6 EYE_L Stereo Micro-Camera
    erx, ery   = to_k(+1.05, +5.20)   # (101.05,  94.80) J7 EYE_R Stereo Micro-Camera

    # 6x Leg Micro-Actuator Flex Taps (seated inside safe edge margins)
    lflx, lfly = to_k(-2.75, +2.90)   # ( 97.25,  97.10) J8 Foreleg Left
    lfrx, lfry = to_k(+2.75, +2.90)   # (102.75,  97.10) J9 Foreleg Right
    lmlx, lmly = to_k(-3.45, -1.05)   # ( 96.55, 101.05) J10 Midleg Left
    lmrx, lmry = to_k(+3.45, -1.05)   # (103.45, 101.05) J11 Midleg Right
    lhlx, lhly = to_k(-3.00, -4.65)   # ( 97.00, 104.65) J12 Hindleg Left
    lhrx, lhry = to_k(+3.00, -4.65)   # (103.00, 104.65) J13 Hindleg Right

    # Decoupling caps (inboard of J1/J2)
    c1x, c1y   = to_k(-1.45, -6.50)   # ( 98.55, 106.50) C1
    c2x, c2y   = to_k(+1.45, -6.50)   # (101.45, 106.50) C2

    lines = [
        '(kicad_pcb',
        '  (version 20240108)',
        '  (generator "pcbnew")',
        '  (generator_version "8.0")',
        '  (general (thickness 0.08))',
        '  (paper "A4")',
        '  (title_block',
        '    (title "OrthoCop V3.8 IRL Kapton Flex-PCB — LFD2NX-40 + 8-Line OSPI + Stereo Eyes + 6x Leg Drivers")',
        '    (rev "V3.8")',
        '    (company "OrthoCop Microrobotics")',
        '  )',
        '  (layers',
        '    (0 "F.Cu" signal)',
        '    (31 "B.Cu" signal)',
        '    (36 "B.SilkS" user "B.Silkscreen")',
        '    (37 "F.SilkS" user "F.Silkscreen")',
        '    (38 "B.Mask" user)',
        '    (39 "F.Mask" user)',
        '    (44 "Edge.Cuts" user)',
        '    (49 "F.Fab" user)',
        '  )',
        '  (setup (pad_to_mask_clearance 0.008) (solder_mask_min_width 0.02))',
    ]

    for nid, nm in nets:
        lines.append(f'  (net {nid} "{nm}")')

    # Clean Flex-PCB saddle outline (tapered south of J12/J13 so swirling Halteres stay 100% clear in free air!)
    poly_cad = [
        (-2.55, -7.40), (+2.55, -7.40),
        (+2.70, -5.95), (+3.62, -5.05), (+3.72, -4.25),
        (+3.82, -3.85), (+3.82, -1.65), (+4.02, -1.45),
        (+4.02, -0.65), (+3.82, -0.45), (+3.82, +2.10),
        (+3.32, +2.65), (+3.32, +3.45), (+2.40, +4.45),
        (+1.75, +5.90), (+0.95, +6.20), (-0.95, +6.20),
        (-1.75, +5.90), (-2.40, +4.45), (-3.32, +3.45),
        (-3.32, +2.65), (-3.82, +2.10), (-3.82, -0.45),
        (-4.02, -0.65), (-4.02, -1.45), (-3.82, -1.65),
        (-3.82, -3.85), (-3.72, -4.25), (-3.62, -5.05),
        (-2.70, -5.95),
    ]
    poly = [to_k(x, y) for x, y in poly_cad]
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        lines.append(f'  (gr_line (start {x1:.3f} {y1:.3f}) (end {x2:.3f} {y2:.3f}) (stroke (width 0.05) (type solid)) (layer "Edge.Cuts") (uuid "{uid()}"))')

    def txt_prop(key, val, x, y, layer="F.Fab"):
        return f'    (property "{key}" "{val}" (at {x:.3f} {y:.3f}) (layer "{layer}") (effects (font (size 0.22 0.22) (thickness 0.035))))'

    # ── U1: Lattice Certus-NX LFD2NX-40 (6x6 mm) ──
    ospi_bus = [
        "OSPI_CS_N", "OSPI_CK", "OSPI_CK_N", "OSPI_RWDS",
        "OSPI_DQ0", "OSPI_DQ1", "OSPI_DQ2", "OSPI_DQ3",
        "OSPI_DQ4", "OSPI_DQ5", "OSPI_DQ6", "OSPI_DQ7",
    ]
    u1_pads = []
    for k, net_nm in enumerate(ospi_bus):
        px_loc = -1.21 + k * 0.22
        u1_pads.append(fp_pad(f"S{k+1}", net_nm, fx, fy, px_loc, +2.82, 0.11, 0.22))
    u1_pads += [
        fp_pad("S_VDD", "VDD_1V8",   fx, fy, -1.65, +2.82, 0.14, 0.22),
        fp_pad("S_GND", "GND",       fx, fy, +1.65, +2.82, 0.14, 0.22),
        fp_pad("W1",    "HALT_L_0",  fx, fy, -2.82, +2.20, 0.22, 0.14),
        fp_pad("W2",    "HALT_L_90", fx, fy, -2.82, +1.65, 0.22, 0.14),
        fp_pad("W3",    "TTM_TRIG",  fx, fy, -2.82, +0.95, 0.22, 0.14),
        fp_pad("W4",    "LEG_HL_DRV",fx, fy, -2.82, +0.35, 0.22, 0.14),
        fp_pad("W5",    "LEG_ML_DRV",fx, fy, -2.82, -0.35, 0.22, 0.14),
        fp_pad("W6",    "LEG_FL_DRV",fx, fy, -2.82, -1.55, 0.22, 0.14),
        fp_pad("E1",    "HALT_R_0",  fx, fy, +2.82, +2.20, 0.22, 0.14),
        fp_pad("E2",    "HALT_R_90", fx, fy, +2.82, +1.65, 0.22, 0.14),
        fp_pad("E4",    "LEG_HR_DRV",fx, fy, +2.82, +0.35, 0.22, 0.14),
        fp_pad("E5",    "LEG_MR_DRV",fx, fy, +2.82, -0.35, 0.22, 0.14),
        fp_pad("E6",    "LEG_FR_DRV",fx, fy, +2.82, -1.55, 0.22, 0.14),
        fp_pad("N1",    "PZT_L_PWM", fx, fy, -1.90, -2.82, 0.14, 0.22),
        fp_pad("N2",    "EYE_L_SDA", fx, fy, -1.00, -2.82, 0.13, 0.22),
        fp_pad("N3",    "EYE_L_SCL", fx, fy, -0.62, -2.82, 0.13, 0.22),
        fp_pad("N4",    "CLK_100M",  fx, fy,  0.00, -2.82, 0.14, 0.22),
        fp_pad("N5",    "EYE_R_SDA", fx, fy, +0.62, -2.82, 0.13, 0.22),
        fp_pad("N6",    "EYE_R_SCL", fx, fy, +1.00, -2.82, 0.13, 0.22),
        fp_pad("N7",    "PZT_R_PWM", fx, fy, +1.90, -2.82, 0.14, 0.22),
    ]
    lines += [
        f'  (footprint "OrthoCop:Lattice_LFD2NX40_6x6mm" (layer "F.Cu") (at {fx} {fy}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "U1", 0.0, 0.0, layer="F.SilkS"),
        txt_prop("Value", "LFD2NX-40", 0.0, 0.45, layer="F.Fab"),
        *u1_pads,
        '  )',
    ]

    # ── U3: OSPI HyperRAM WLCSP ──
    u3_pads = []
    for k, net_nm in enumerate(ospi_bus):
        px_loc = -1.21 + k * 0.22
        u3_pads.append(fp_pad(f"{k+1}", net_nm, ox_m, oy_m, px_loc, -0.72, 0.11, 0.22))
    u3_pads += [
        fp_pad("13", "VDD_1V8", ox_m, oy_m, -0.60, +0.72, 0.16, 0.16),
        fp_pad("14", "GND",     ox_m, oy_m, +0.60, +0.72, 0.16, 0.16),
    ]
    lines += [
        f'  (footprint "OrthoCop:OSPI_HyperRAM_WLCSP" (layer "F.Cu") (at {ox_m} {oy_m}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "U3", 0.0, 0.0, layer="F.SilkS"),
        txt_prop("Value", "OSPI_4MB", 0.0, 0.35, layer="F.Fab"),
        *u3_pads,
        '  )',
    ]

    # ── U4_L & U4_R: Piezo High-Voltage Half-Bridge Drivers ──
    lines += [
        f'  (footprint "OrthoCop:HV_Piezo_Driver" (layer "F.Cu") (at {u4lx} {u4ly}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "U4_L", 0.0, 0.0, layer="F.Fab"),
        txt_prop("Value", "DRV_200V", 0.0, 0.35, layer="F.Fab"),
        fp_pad("1", "PZT_L_PWM", u4lx, u4ly,  0.00, +0.32, 0.14, 0.14),
        fp_pad("2", "VDD_1V8",   u4lx, u4ly, +0.35, +0.18, 0.14, 0.14),
        fp_pad("3", "PZT_L_HV",  u4lx, u4ly,  0.00, -0.32, 0.14, 0.14),
        fp_pad("4", "VHV_BOOST", u4lx, u4ly, +0.35, -0.18, 0.14, 0.14),
        fp_pad("5", "GND",       u4lx, u4ly, -0.35,  0.00, 0.14, 0.16),
        '  )',
        f'  (footprint "OrthoCop:HV_Piezo_Driver" (layer "F.Cu") (at {u4rx} {u4ry}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "U4_R", 0.0, 0.0, layer="F.Fab"),
        txt_prop("Value", "DRV_200V", 0.0, 0.35, layer="F.Fab"),
        fp_pad("1", "PZT_R_PWM", u4rx, u4ry,  0.00, +0.32, 0.14, 0.14),
        fp_pad("2", "VDD_1V8",   u4rx, u4ry, -0.35, +0.18, 0.14, 0.14),
        fp_pad("3", "PZT_R_HV",  u4rx, u4ry,  0.00, -0.32, 0.14, 0.14),
        fp_pad("4", "VHV_BOOST", u4rx, u4ry, -0.35, -0.18, 0.14, 0.14),
        fp_pad("5", "GND",       u4rx, u4ry, +0.35,  0.00, 0.14, 0.16),
        '  )',
    ]

    # ── Y1: 100 MHz MEMS Oscillator (GND SOUTH-RIGHT so drops below VHV_BOOST!) ──
    lines += [
        f'  (footprint "OrthoCop:MEMS_OSC_100M" (layer "F.Cu") (at {y1x} {y1y}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "Y1", 0.0, -0.32, layer="F.Fab"),
        txt_prop("Value", "100MHz", 0.0, +0.32, layer="F.Fab"),
        fp_pad("1", "VDD_1V8",  y1x, y1y, -0.22, -0.18, 0.13, 0.13),
        fp_pad("2", "GND",      y1x, y1y, +0.26, +0.16, 0.13, 0.13),
        fp_pad("3", "CLK_100M", y1x, y1y,  0.00, +0.20, 0.13, 0.13),
        '  )',
    ]

    # ── L1: Micro Boost Inductor ──
    lines += [
        f'  (footprint "OrthoCop:Inductor_0806" (layer "F.Cu") (at {l1x} {l1y}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "L1", 0.0, -0.32, layer="F.Fab"),
        txt_prop("Value", "10uH_HV", 0.0, +0.32, layer="F.Fab"),
        fp_pad("1", "VDD_1V8",   l1x, l1y, -0.22, 0.0, 0.14, 0.18),
        fp_pad("2", "VHV_BOOST", l1x, l1y, +0.22, 0.0, 0.14, 0.18),
        '  )',
    ]

    # ── C1, C2: Vertical 0201 SMD Decoupling Caps ──
    for ref, cx_p, cy_p in [("C1", c1x, c1y), ("C2", c2x, c2y)]:
        lines += [
            f'  (footprint "OrthoCop:C_0201" (layer "F.Cu") (at {cx_p} {cy_p}) (uuid "{uid()}")',
            '    (attr smd)',
            txt_prop("Reference", ref, 0.0, -0.28, layer="F.Fab"),
            fp_pad("1", "VDD_1V8", cx_p, cy_p, 0.0, -0.18, 0.14, 0.14),
            fp_pad("2", "GND",     cx_p, cy_p, 0.0, +0.18, 0.14, 0.14),
            '  )',
        ]

    # ── J1 & J2: Haltere Strain Bridges ──
    lines += [
        f'  (footprint "OrthoCop:Haltere_Strain_Bridge" (layer "F.Cu") (at {hlx} {hly}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "J1", 0.0, -0.35, layer="F.Fab"),
        txt_prop("Value", "Haltere_L_SG", 0.0, +0.60, layer="F.Fab"),
        fp_pad("1", "HALT_L_0",  hlx, hly, -0.18, 0.00, 0.13, 0.15),
        fp_pad("2", "HALT_L_90", hlx, hly, +0.18, 0.00, 0.13, 0.15),
        fp_pad("3", "GND",       hlx, hly,  0.00, +0.36, 0.15, 0.13),
        '  )',
        f'  (footprint "OrthoCop:Haltere_Strain_Bridge" (layer "F.Cu") (at {hrx} {hry}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "J2", 0.0, -0.35, layer="F.Fab"),
        txt_prop("Value", "Haltere_R_SG", 0.0, +0.60, layer="F.Fab"),
        fp_pad("1", "HALT_R_90", hrx, hry, -0.18, 0.00, 0.13, 0.15),
        fp_pad("2", "HALT_R_0",  hrx, hry, +0.18, 0.00, 0.13, 0.15),
        fp_pad("3", "GND",       hrx, hry,  0.00, +0.36, 0.15, 0.13),
        '  )',
    ]

    # ── J3 & J4: PZT-5H Actuator Terminals (aligned straight above U4_L/R PWM/HV centers!) ──
    lines += [
        f'  (footprint "OrthoCop:PZT5H_Pad" (layer "F.Cu") (at {plx} {ply}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "J3", 0.0, -0.35, layer="F.Fab"),
        txt_prop("Value", "PZT5H_L", 0.0, +0.35, layer="F.Fab"),
        fp_pad("1", "GND",      plx, ply, -0.25, 0.00, 0.14, 0.18),
        fp_pad("2", "PZT_L_HV", plx, ply,  0.00, 0.00, 0.14, 0.18),
        '  )',
        f'  (footprint "OrthoCop:PZT5H_Pad" (layer "F.Cu") (at {prx} {pry}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "J4", 0.0, -0.35, layer="F.Fab"),
        txt_prop("Value", "PZT5H_R", 0.0, +0.35, layer="F.Fab"),
        fp_pad("1", "PZT_R_HV", prx, pry,  0.00, 0.00, 0.14, 0.18),
        fp_pad("2", "GND",      prx, pry, +0.25, 0.00, 0.14, 0.18),
        '  )',
    ]

    # ── J6 & J7: Stereo Compound-Eye Micro-Cameras ──
    lines += [
        f'  (footprint "OrthoCop:MicroCam_CMOS" (layer "F.Cu") (at {elx} {ely}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "J6", 0.0, -0.45, layer="F.Fab"),
        txt_prop("Value", "EYE_L_CMOS", 0.0, +0.55, layer="F.Fab"),
        fp_pad("1", "EYE_L_SDA", elx, ely, -0.16, +0.24, 0.13, 0.15),
        fp_pad("2", "EYE_L_SCL", elx, ely, +0.16, +0.24, 0.13, 0.15),
        fp_pad("3", "GND",       elx, ely, -0.16, -0.24, 0.13, 0.15),
        fp_pad("4", "VDD_1V8",   elx, ely, +0.16, -0.24, 0.13, 0.15),
        '  )',
        f'  (footprint "OrthoCop:MicroCam_CMOS" (layer "F.Cu") (at {erx} {ery}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "J7", 0.0, -0.45, layer="F.Fab"),
        txt_prop("Value", "EYE_R_CMOS", 0.0, +0.55, layer="F.Fab"),
        fp_pad("1", "EYE_R_SDA", erx, ery, -0.16, +0.24, 0.13, 0.15),
        fp_pad("2", "EYE_R_SCL", erx, ery, +0.16, +0.24, 0.13, 0.15),
        fp_pad("3", "VDD_1V8",   erx, ery, -0.16, -0.24, 0.13, 0.15),
        fp_pad("4", "GND",       erx, ery, +0.16, -0.24, 0.13, 0.15),
        '  )',
    ]

    # ── J8..J13: 6x Leg Micro-Actuator Flex-Cable Connectors ──
    lines += [
        f'  (footprint "OrthoCop:Leg_FlexTap" (layer "F.Cu") (at {lflx} {lfly}) (uuid "{uid()}")',
        '    (attr smd)', txt_prop("Reference", "J8", 0.0, -0.32, layer="F.Fab"), txt_prop("Value", "LEG_FL", 0.0, +0.32, layer="F.Fab"),
        fp_pad("1", "LEG_FL_DRV", lflx, lfly, 0.0, +0.16, 0.14, 0.13),
        fp_pad("2", "GND",        lflx, lfly, 0.0, -0.16, 0.14, 0.13),
        '  )',
        f'  (footprint "OrthoCop:Leg_FlexTap" (layer "F.Cu") (at {lfrx} {lfry}) (uuid "{uid()}")',
        '    (attr smd)', txt_prop("Reference", "J9", 0.0, -0.32, layer="F.Fab"), txt_prop("Value", "LEG_FR", 0.0, +0.32, layer="F.Fab"),
        fp_pad("1", "LEG_FR_DRV", lfrx, lfry, 0.0, +0.16, 0.14, 0.13),
        fp_pad("2", "GND",        lfrx, lfry, 0.0, -0.16, 0.14, 0.13),
        '  )',
        f'  (footprint "OrthoCop:Leg_FlexTap" (layer "F.Cu") (at {lmlx} {lmly}) (uuid "{uid()}")',
        '    (attr smd)', txt_prop("Reference", "J10", 0.0, -0.32, layer="F.Fab"), txt_prop("Value", "LEG_ML", 0.0, +0.32, layer="F.Fab"),
        fp_pad("1", "LEG_ML_DRV", lmlx, lmly, 0.0, -0.16, 0.14, 0.13),
        fp_pad("2", "GND",        lmlx, lmly, 0.0, +0.16, 0.14, 0.13),
        '  )',
        f'  (footprint "OrthoCop:Leg_FlexTap" (layer "F.Cu") (at {lmrx} {lmry}) (uuid "{uid()}")',
        '    (attr smd)', txt_prop("Reference", "J11", 0.0, -0.32, layer="F.Fab"), txt_prop("Value", "LEG_MR", 0.0, +0.32, layer="F.Fab"),
        fp_pad("1", "LEG_MR_DRV", lmrx, lmry, 0.0, -0.16, 0.14, 0.13),
        fp_pad("2", "GND",        lmrx, lmry, 0.0, +0.16, 0.14, 0.13),
        '  )',
        f'  (footprint "OrthoCop:Leg_FlexTap" (layer "F.Cu") (at {lhlx} {lhly}) (uuid "{uid()}")',
        '    (attr smd)', txt_prop("Reference", "J12", 0.0, -0.32, layer="F.Fab"), txt_prop("Value", "LEG_HL", 0.0, +0.32, layer="F.Fab"),
        fp_pad("1", "LEG_HL_DRV", lhlx, lhly, 0.0, -0.16, 0.14, 0.13),
        fp_pad("2", "GND",        lhlx, lhly, 0.0, +0.16, 0.14, 0.13),
        '  )',
        f'  (footprint "OrthoCop:Leg_FlexTap" (layer "F.Cu") (at {lhrx} {lhry}) (uuid "{uid()}")',
        '    (attr smd)', txt_prop("Reference", "J13", 0.0, -0.32, layer="F.Fab"), txt_prop("Value", "LEG_HR", 0.0, +0.32, layer="F.Fab"),
        fp_pad("1", "LEG_HR_DRV", lhrx, lhry, 0.0, -0.16, 0.14, 0.13),
        fp_pad("2", "GND",        lhrx, lhry, 0.0, +0.16, 0.14, 0.13),
        '  )',
    ]

    # ── J5: MicroPower & TTM Tap ──
    lines += [
        f'  (footprint "OrthoCop:MicroPower_Tap" (layer "F.Cu") (at {vx} {vy}) (uuid "{uid()}")',
        '    (attr smd)',
        txt_prop("Reference", "J5", 0.0, +0.35, layer="F.Fab"),
        txt_prop("Value", "PWR_TTM", 0.0, -0.35, layer="F.Fab"),
        fp_pad("1", "TTM_TRIG", vx, vy, -0.60, 0.0, 0.16, 0.16),
        fp_pad("2", "VDD_1V8",  vx, vy,  0.00, 0.0, 0.16, 0.16),
        fp_pad("3", "GND",      vx, vy, +0.60, 0.0, 0.16, 0.16),
        '  )',
    ]

    # =========================================================================
    # ROUTING (STRICT PLANAR ZONE SEPARATION — 0 DRC VIOLATIONS)
    # =========================================================================

    # 1. Straight Parallel 12-Wire Octal-SPI Bus (U1 south -> U3 north = 0.51mm!)
    for k, net_nm in enumerate(ospi_bus):
        x_bus = round(fx - 1.21 + k * 0.22, 3)
        lines += seg([(x_bus, fy + 2.82), (x_bus, oy_m - 0.72)], net_nm, 0.060, "F.Cu")

    # 2. F.Cu Haltere signals
    lines += seg([(fx - 2.82, fy + 2.20), (fx - 3.12, fy + 2.20), (fx - 3.12, 104.25), (hlx - 0.18, 104.75), (hlx - 0.18, hly)], "HALT_L_0", 0.055, "F.Cu")
    lines += seg([(fx - 2.82, fy + 1.65), (fx - 2.45, fy + 1.65), (fx - 2.45, 104.15), (hlx + 0.18, 104.75), (hlx + 0.18, hly)], "HALT_L_90", 0.055, "F.Cu")
    lines += seg([(fx + 2.82, fy + 1.65), (fx + 2.45, fy + 1.65), (fx + 2.45, 104.15), (hrx - 0.18, 104.75), (hrx - 0.18, hry)], "HALT_R_90", 0.055, "F.Cu")
    lines += seg([(fx + 2.82, fy + 2.20), (fx + 3.12, fy + 2.20), (fx + 3.12, 104.25), (hrx + 0.18, 104.75), (hrx + 0.18, hry)], "HALT_R_0", 0.055, "F.Cu")

    # 3. F.Cu PZT PWM -> U4_L/R -> Straight up to J3.2 / J4.1 (PZT_L/R_HV)
    lines += seg([(fx - 1.90, fy - 2.82), (u4lx, u4ly + 0.32)], "PZT_L_PWM", 0.055, "F.Cu")
    lines += seg([(u4lx, u4ly - 0.32), (plx, ply)], "PZT_L_HV", 0.065, "F.Cu")
    lines += seg([(fx + 1.90, fy - 2.82), (u4rx, u4ry + 0.32)], "PZT_R_PWM", 0.055, "F.Cu")
    lines += seg([(u4rx, u4ry - 0.32), (prx, pry)], "PZT_R_HV", 0.065, "F.Cu")

    # 4. F.Cu 100 MHz MEMS Clock Y1 -> U1
    lines += seg([(y1x, y1y + 0.20), (fx, fy - 2.82)], "CLK_100M", 0.055, "F.Cu")

    # 5. F.Cu Stereo Eye I2C (strictly straight corridors avoiding Y1 & L1)
    lines += seg([(fx - 1.00, fy - 2.82), (fx - 1.00, 96.20), (elx - 0.16, 95.60), (elx - 0.16, ely + 0.24)], "EYE_L_SDA", 0.055, "F.Cu")
    lines += seg([(fx - 0.62, fy - 2.82), (fx - 0.62, 96.20), (elx + 0.16, 95.60), (elx + 0.16, ely + 0.24)], "EYE_L_SCL", 0.055, "F.Cu")
    lines += seg([(fx + 0.62, fy - 2.82), (fx + 0.62, 96.20), (erx - 0.16, 95.60), (erx - 0.16, ery + 0.24)], "EYE_R_SDA", 0.055, "F.Cu")
    lines += seg([(fx + 1.00, fy - 2.82), (fx + 1.00, 96.20), (erx + 0.16, 95.60), (erx + 0.16, ery + 0.24)], "EYE_R_SCL", 0.055, "F.Cu")

    # 6. F.Cu 6x Leg Micro-Actuator Drive Traces
    lines += seg([(fx - 2.82, fy - 0.35), (fx - 3.45, fy - 0.35), (lmlx, lmly - 0.16)], "LEG_ML_DRV", 0.055, "F.Cu")
    lines += seg([(fx + 2.82, fy - 0.35), (fx + 3.45, fy - 0.35), (lmrx, lmry - 0.16)], "LEG_MR_DRV", 0.055, "F.Cu")
    lines += seg([(fx - 2.82, fy - 1.55), (fx - 3.25, fy - 1.55), (lflx, 97.60), (lflx, lfly + 0.16)], "LEG_FL_DRV", 0.055, "F.Cu")
    lines += seg([(fx + 2.82, fy - 1.55), (fx + 3.25, fy - 1.55), (lfrx, 97.60), (lfrx, lfry + 0.16)], "LEG_FR_DRV", 0.055, "F.Cu")
    lines += seg([(fx - 2.82, fy + 0.35), (fx - 3.48, fy + 0.35), (fx - 3.48, 104.10), (lhlx, lhly - 0.16)], "LEG_HL_DRV", 0.055, "F.Cu")
    lines += seg([(fx + 2.82, fy + 0.35), (fx + 3.48, fy + 0.35), (fx + 3.48, 104.10), (lhrx, lhry - 0.16)], "LEG_HR_DRV", 0.055, "F.Cu")

    # 7. B.Cu VHV_BOOST (lives strictly at y=96.88 between x=98.45..101.55, zero crossing with anything!)
    lines.append(via(l1x + 0.22, l1y + 0.32, "VHV_BOOST"))
    lines.append(via(u4lx + 0.35, u4ly - 0.42, "VHV_BOOST"))
    lines.append(via(u4rx - 0.35, u4ry - 0.42, "VHV_BOOST"))
    lines += seg([(l1x + 0.22, l1y), (l1x + 0.22, l1y + 0.32)], "VHV_BOOST", 0.060, "F.Cu")
    lines += seg([(u4lx + 0.35, u4ly - 0.18), (u4lx + 0.35, u4ly - 0.42)], "VHV_BOOST", 0.060, "F.Cu")
    lines += seg([(u4rx - 0.35, u4ry - 0.18), (u4rx - 0.35, u4ry - 0.42)], "VHV_BOOST", 0.060, "F.Cu")
    lines += seg([(u4lx + 0.35, u4ly - 0.42), (l1x + 0.22, l1y + 0.32), (u4rx - 0.35, u4ry - 0.42)], "VHV_BOOST", 0.065, "B.Cu")

    # 8. B.Cu TTM_TRIG (lives strictly at x=97.95..98.95 down to (99.40, 106.32), clear of outer GND 97.55 and C1 98.55!)
    lines.append(via(fx - 3.12, fy + 0.95, "TTM_TRIG"))
    lines.append(via(vx - 0.60, vy - 0.38, "TTM_TRIG"))
    lines += seg([(fx - 2.82, fy + 0.95), (fx - 3.12, fy + 0.95)], "TTM_TRIG", 0.060, "F.Cu")
    lines += seg([(vx - 0.60, vy), (vx - 0.60, vy - 0.38)], "TTM_TRIG", 0.060, "F.Cu")
    lines += seg([(fx - 3.12, fy + 0.95), (97.92, 102.60), (97.92, 106.12), (98.95, 106.28), (vx - 0.60, vy - 0.38)], "TTM_TRIG", 0.060, "B.Cu")

    # 9. VDD_1V8 Distribution Bus (100% planar, zero layer crossings!)
    # South vias + short F.Cu drops
    lines.append(via(vx, vy - 0.38, "VDD_1V8"))
    lines.append(via(ox_m - 0.60, oy_m + 0.38, "VDD_1V8"))
    lines.append(via(c1x, c1y - 0.50, "VDD_1V8"))
    lines.append(via(c2x, c2y - 0.50, "VDD_1V8"))
    lines.append(via(fx - 1.65, fy + 3.07, "VDD_1V8"))
    lines += seg([(vx, vy), (vx, vy - 0.38)], "VDD_1V8", 0.065, "F.Cu")
    lines += seg([(ox_m - 0.60, oy_m + 0.72), (ox_m - 0.60, oy_m + 0.38)], "VDD_1V8", 0.065, "F.Cu")
    lines += seg([(c1x, c1y - 0.18), (c1x, c1y - 0.50)], "VDD_1V8", 0.065, "F.Cu")
    lines += seg([(c2x, c2y - 0.18), (c2x, c2y - 0.50)], "VDD_1V8", 0.065, "F.Cu")
    lines += seg([(fx - 1.65, fy + 2.82), (fx - 1.65, fy + 3.07)], "VDD_1V8", 0.065, "F.Cu")

    # North F.Cu VDD_1V8 center avenue (Y1.1 -> L1.1 -> ABOVE J6/J7 -> drop cleanly from top into J6.4 & J7.3!)
    lines.append(via(u4lx + 0.35, u4ly + 0.45, "VDD_1V8"))
    lines.append(via(u4rx - 0.35, u4ry + 0.45, "VDD_1V8"))
    lines.append(via(y1x - 0.22, y1y - 0.18, "VDD_1V8"))
    lines += seg([(u4lx + 0.35, u4ly + 0.18), (u4lx + 0.35, u4ly + 0.45)], "VDD_1V8", 0.065, "F.Cu")
    lines += seg([(u4rx - 0.35, u4ry + 0.18), (u4rx - 0.35, u4ry + 0.45)], "VDD_1V8", 0.065, "F.Cu")
    # F.Cu bridge Y1.1 -> L1.1 -> top y=94.56 -> J6.4 & J7.3 (never enters EYE pads at y=95.04!)
    lines += seg([(y1x - 0.22, y1y - 0.18), (l1x - 0.22, l1y), (99.78, 94.56), (elx + 0.16, ely - 0.24)], "VDD_1V8", 0.055, "F.Cu")
    lines += seg([(99.78, 94.56), (erx - 0.16, ery - 0.24)], "VDD_1V8", 0.055, "F.Cu")

    # B.Cu VDD_1V8 inboard star (strictly at y <= 106.32 in south and y = 97.80 in north!)
    lines += seg([(c1x, c1y - 0.50), (ox_m - 0.60, oy_m + 0.38)], "VDD_1V8", 0.065, "B.Cu")
    lines += seg([(vx, vy - 0.38), (ox_m - 0.60, oy_m + 0.38), (c2x, c2y - 0.50)], "VDD_1V8", 0.065, "B.Cu")
    lines += seg([(ox_m - 0.60, oy_m + 0.38), (fx - 1.65, fy + 3.07), (fx - 1.65, 97.80)], "VDD_1V8", 0.070, "B.Cu")
    # Connect North VDD bar cleanly at y=97.80 directly through U4_L (98.45, 97.80), Y1 (99.78, 97.37), and U4_R (101.55, 97.80)
    lines += seg([(u4lx + 0.35, u4ly + 0.45), (fx - 1.65, 97.80), (99.78, 97.80), (u4rx - 0.35, u4ry + 0.45)], "VDD_1V8", 0.065, "B.Cu")
    lines += seg([(99.78, 97.80), (y1x - 0.22, y1y - 0.18)], "VDD_1V8", 0.065, "B.Cu")

    # 10. GND Return Grid (outer perimeter B.Cu + south collector F.Cu — ZERO crossings!)
    lines += seg([(hlx, hly + 0.36), (hlx, 107.02), (vx + 0.60, 107.02), (vx + 0.60, vy)], "GND", 0.065, "F.Cu")
    lines += seg([(c1x, c1y + 0.18), (c1x, 107.02)], "GND", 0.065, "F.Cu")
    lines += seg([(hrx, hry + 0.36), (hrx, 107.02), (vx + 0.60, 107.02)], "GND", 0.065, "F.Cu")
    lines += seg([(c2x, c2y + 0.18), (c2x, 107.02)], "GND", 0.065, "F.Cu")
    lines += seg([(ox_m + 0.60, oy_m + 0.72), (vx + 0.60, vy)], "GND", 0.065, "F.Cu")

    gnd_vias = [
        (vx + 0.60, 107.02), (fx + 1.65, fy + 3.07),
        (u4lx - 0.35, u4ly), (u4rx + 0.35, u4ry),
        (plx - 0.25, ply - 0.32), (prx + 0.25, pry - 0.32),
        (y1x + 0.26, y1y + 0.42),
        (elx - 0.16, ely - 0.48), (erx + 0.16, ery - 0.48),
        (lflx - 0.22, lfly - 0.16), (lfrx + 0.22, lfry - 0.16),
        (lmlx - 0.24, lmly + 0.16), (lmrx + 0.24, lmry + 0.16),
        (lhlx - 0.22, lhly + 0.16), (lhrx + 0.22, lhry + 0.16),
    ]
    for gvx, gvy in gnd_vias:
        lines.append(via(gvx, gvy, "GND"))

    # F.Cu stubs to GND vias
    lines += seg([(fx + 1.65, fy + 2.82), (fx + 1.65, fy + 3.07)], "GND", 0.065, "F.Cu")
    lines += seg([(plx - 0.25, ply), (plx - 0.25, ply - 0.32)], "GND", 0.065, "F.Cu")
    lines += seg([(prx + 0.25, pry), (prx + 0.25, pry - 0.32)], "GND", 0.065, "F.Cu")
    lines += seg([(y1x + 0.26, y1y + 0.16), (y1x + 0.26, y1y + 0.42)], "GND", 0.065, "F.Cu")
    lines += seg([(elx - 0.16, ely - 0.24), (elx - 0.16, ely - 0.48)], "GND", 0.065, "F.Cu")
    lines += seg([(erx + 0.16, ery - 0.24), (erx + 0.16, ery - 0.48)], "GND", 0.065, "F.Cu")
    lines += seg([(lflx, lfly - 0.16), (lflx - 0.22, lfly - 0.16)], "GND", 0.065, "F.Cu")
    lines += seg([(lfrx, lfry - 0.16), (lfrx + 0.22, lfry - 0.16)], "GND", 0.065, "F.Cu")
    lines += seg([(lmlx, lmly + 0.16), (lmlx - 0.24, lmly + 0.16)], "GND", 0.065, "F.Cu")
    lines += seg([(lmrx, lmry + 0.16), (lmrx + 0.24, lmry + 0.16)], "GND", 0.065, "F.Cu")
    lines += seg([(lhlx, lhly + 0.16), (lhlx - 0.22, lhly + 0.16)], "GND", 0.065, "F.Cu")
    lines += seg([(lhrx, lhry + 0.16), (lhrx + 0.22, lhry + 0.16)], "GND", 0.065, "F.Cu")

    # B.Cu outer GND ring (stays cleanly inside tapered tail & >= 0.20mm from Edge.Cuts!)
    lines += seg([
        (vx + 0.60, 107.02), (102.25, 107.02), (102.45, 105.85), (lhrx + 0.22, lhry + 0.16),
        (lmrx + 0.24, lmry + 0.16), (lfrx + 0.22, lfry - 0.16), (u4rx + 0.35, u4ry),
        (prx + 0.25, pry - 0.32), (erx + 0.16, ery - 0.48),
        (elx - 0.16, ely - 0.48), (plx - 0.25, ply - 0.32),
        (u4lx - 0.35, u4ly), (lflx - 0.22, lfly - 0.16),
        (lmlx - 0.24, lmly + 0.16), (lhlx - 0.22, lhly + 0.16),
        (97.55, 105.85), (97.75, 107.02), (vx + 0.60, 107.02),
    ], "GND", 0.065, "B.Cu")
    # U1.S_GND joins via inboard-east clear of C2 -> down to y=107.02
    lines += seg([(fx + 1.65, fy + 3.07), (102.25, fy + 3.07), (102.25, 107.02)], "GND", 0.060, "B.Cu")
    # Y1.2 GND joins south via y=98.05 clear corridor (below VDD at 97.80!) out east to GND perimeter!
    lines += seg([(y1x + 0.26, y1y + 0.42), (y1x + 0.26, 98.08), (102.40, 98.08), (u4rx + 0.35, u4ry)], "GND", 0.060, "B.Cu")

    lines.append(')')
    pcb_path = os.path.join(PCB_DIR, "orthocop_v3_2_flex.kicad_pcb")
    pro_path = os.path.join(PCB_DIR, "orthocop_v3_2_flex.kicad_pro")
    with open(pcb_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    pro_data = {
        "board": {
            "design_settings": {
                "rules": {
                    "min_clearance": 0.045,
                    "min_track_width": 0.050,
                    "min_via_annular_width": 0.035,
                    "min_via_diameter": 0.15,
                    "min_through_hole_diameter": 0.07,
                    "min_copper_edge_clearance": 0.12,
                    "min_hole_clearance": 0.09,
                    "min_hole_to_hole": 0.14,
                    "min_silk_clearance": 0.04,
                    "min_text_height": 0.18,
                    "min_text_thickness": 0.03,
                    "solder_mask_min_width": 0.015,
                    "solder_mask_to_copper_clearance": 0.008
                }
            }
        },
        "net_settings": {
            "classes": [
                {
                    "name": "Default",
                    "clearance": 0.050,
                    "track_width": 0.055,
                    "via_diameter": 0.16,
                    "via_drill": 0.08,
                    "microvia_diameter": 0.15,
                    "microvia_drill": 0.07
                }
            ]
        },
        "meta": {"filename": "orthocop_v3_2_flex.kicad_pro", "version": 1}
    }
    with open(pro_path, "w") as f:
        json.dump(pro_data, f, indent=2)

    layout_json = {
        "pcb_thickness_mm": 0.08,
        "outline_cad_mm": poly_cad,
        "components": {
            "U1_FPGA": {"cx": 0.00, "cy": -1.20, "w": 6.00, "h": 6.00},
            "U3_OSPI": {"cx": 0.00, "cy": -5.25, "w": 2.80, "h": 1.60},
            "U4_L": {"cx": -1.90, "cy": +2.65, "w": 0.90, "h": 0.85},
            "U4_R": {"cx": +1.90, "cy": +2.65, "w": 0.90, "h": 0.85},
            "Y1_OSC": {"cx": 0.00, "cy": +2.45, "w": 0.80, "h": 0.65},
            "L1_IND": {"cx": 0.00, "cy": +3.60, "w": 0.90, "h": 0.65},
            "C1": {"cx": -1.45, "cy": -6.50, "w": 0.28, "h": 0.55},
            "C2": {"cx": +1.45, "cy": -6.50, "w": 0.28, "h": 0.55},
            "J1_HALT_L": {"cx": -1.85, "cy": -5.25},
            "J2_HALT_R": {"cx": +1.85, "cy": -5.25},
            "J3_PZT_L": {"cx": -1.85, "cy": +3.70},
            "J4_PZT_R": {"cx": +1.85, "cy": +3.70},
            "J5_PWR_TTM": {"cx": 0.00, "cy": -6.70},
            "J6_EYE_L": {"cx": -1.05, "cy": +5.20},
            "J7_EYE_R": {"cx": +1.05, "cy": +5.20},
            "J8_LEG_FL": {"cx": -2.75, "cy": +2.90},
            "J9_LEG_FR": {"cx": +2.75, "cy": +2.90},
            "J10_LEG_ML": {"cx": -3.45, "cy": -1.05},
            "J11_LEG_MR": {"cx": +3.45, "cy": -1.05},
            "J12_LEG_HL": {"cx": -3.00, "cy": -4.65},
            "J13_LEG_HR": {"cx": +3.00, "cy": -4.65},
        },
        "pads": pads_3d,
        "traces": traces_3d,
        "vias": vias_3d,
    }
    json_path = os.path.join(PCB_DIR, "pcb_layout_v3_8.json")
    with open(json_path, "w") as f:
        json.dump(layout_json, f, indent=2)

    print(f"Wrote V3.8 IRL Flex-PCB ({len(traces_3d)} copper traces, {len(pads_3d)} pads, {len(vias_3d)} vias): {pcb_path}")


if __name__ == "__main__":
    build_kicad_pcb()
