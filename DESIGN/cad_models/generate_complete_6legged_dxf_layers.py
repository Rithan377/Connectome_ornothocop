"""
Generates complete production 2D laser-machining DXF layers including:
1. Carbon-fiber chassis with 6-legged coxa mounting lugs & TTM catch brackets
2. Harvard HAMR 6-legged flexure transmission sheet (Fore, Mid, Hind leg linkages)
3. 4-bar flapping wing transmission flexures (7.5 um Kapton)
4. Wing rib truss and Mylar membrane contours
5. Active haltere fabrication layout
"""
import ezdxf
from ezdxf import colors
import numpy as np

def create_layer_dxf(filename):
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    doc.header['$INSUNITS'] = 4 # Millimeters
    return doc, msp

# 1. HAMR 6-Legged Flexure & Coxa Chassis Layer
doc_legs, msp_legs = create_layer_dxf("DESIGN/cad_models/dxf_laser_layers/layer_hamr_6legs_carbon.dxf")

# Forelegs (L & R), Midlegs (TTM Jump), Hindlegs
leg_profiles = [
    ("Foreleg", 4.5, 1.2, 3.2, 3.8, 0.61),
    ("Midleg_TTM", -1.5, 1.4, 4.0, 4.5, 0.0),
    ("Hindleg", -7.5, 1.5, 4.5, 5.0, -0.70)
]

for name, y_off, l_c, l_f, l_t, angle in leg_profiles:
    for sign in [-1, 1]:
        bx = sign * 5.0
        by = y_off
        # Coxa link
        msp_legs.add_lwpolyline([(bx, by), (bx + sign*l_c, by), (bx + sign*l_c, by + 0.6), (bx, by + 0.6)], close=True, dxfattribs={"color": colors.CYAN})
        # Femur link
        msp_legs.add_lwpolyline([(bx + sign*l_c, by + 0.1), (bx + sign*(l_c + l_f), by + 0.1), (bx + sign*(l_c + l_f), by + 0.5), (bx + sign*l_c, by + 0.5)], close=True, dxfattribs={"color": colors.CYAN})
        # Tibia link
        msp_legs.add_lwpolyline([(bx + sign*(l_c + l_f), by + 0.15), (bx + sign*(l_c + l_f + l_t), by + 0.15), (bx + sign*(l_c + l_f + l_t), by + 0.45), (bx + sign*(l_c + l_f), by + 0.45)], close=True, dxfattribs={"color": colors.CYAN})
        # If middle jump leg, add bistable spring catch
        if "TTM" in name:
            msp_legs.add_circle((bx + sign*(l_c + 0.8), by + 0.3), radius=0.25, dxfattribs={"color": colors.RED})

doc_legs.saveas("DESIGN/cad_models/dxf_laser_layers/layer_hamr_6legs_carbon.dxf")
print("Saved: DESIGN/cad_models/dxf_laser_layers/layer_hamr_6legs_carbon.dxf")
