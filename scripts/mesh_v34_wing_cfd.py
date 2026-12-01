#!/usr/bin/env python3
"""Generate MSH 2.2 structured/BL 2D mesh for OrthoCop V3.4 cambered insect wing section."""
import math
import numpy as np
import gmsh

OUT_MSH = "/home/rithan/openfoam-mcp/cases/orthocop_wing_v34/wing_v34.msh"

CHORD = 0.003027      # 3.027 mm mean chord from V3.4 CAD manifest
AOA_DEG = 35.0        # representative flapping LEV AoA
THICK = 0.055         # max thickness ratio (reinforced LE spar + thin membrane)
CAMBER = 0.055        # 5.5% biomimetic camber
DZ = 0.0010           # 1.0 mm 2D OpenFOAM extrusion span

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 1)
gmsh.model.add("orthocop_wing_v34")

# Generate closed cambered bio-wing airfoil loop in XY plane centered around (0,0)
n_half = 45
theta = np.linspace(0.0, math.pi, n_half)
x_c = 0.5 * (1.0 - np.cos(theta))  # cosine spacing concentrated at LE & TE

pts_upper, pts_lower = [], []
aoa = math.radians(AOA_DEG)
ca, sa = math.cos(aoa), math.sin(aoa)

for s in x_c:
    # Thickened LE costal spar transitioning smoothly to thin BoPET membrane aft
    yt = 5.0 * THICK * (
        0.2969 * math.sqrt(max(s, 0.0))
        - 0.1260 * s
        - 0.3516 * s**2
        + 0.2843 * s**3
        - 0.1036 * s**4
    )
    yt = max(yt, 0.006)  # finite TE membrane edge for clean quad/tri meshing
    yc = CAMBER * 4.0 * s * (1.0 - s)  # parabolic camber
    x_loc = (s - 0.35) * CHORD
    yu_loc = (yc + yt) * CHORD
    yl_loc = (yc - yt) * CHORD

    # Pitch nose UP by +AOA (nose at -X rotates upward +Y, TE at +X rotates downward -Y)
    # Leading edge is at s=0 (x_loc = -0.35*c), flow moves +X!
    def rot(xl, yl):
        xr = xl * ca + yl * sa
        yr = -xl * sa + yl * ca
        return xr, yr

    pts_upper.append(rot(x_loc, yu_loc))
    pts_lower.append(rot(x_loc, yl_loc))

# Assemble ordered non-duplicate closed loop: LE (0) -> upper -> TE (-1) -> lower reversed
loop_xy = pts_upper + pts_lower[-2:0:-1]

p_ids = [gmsh.model.geo.addPoint(x, y, 0.0, 5.5e-5) for x, y in loop_xy]
spline_tags = []
for i in range(len(p_ids)):
    p1 = p_ids[i]
    p2 = p_ids[(i + 1) % len(p_ids)]
    spline_tags.append(gmsh.model.geo.addLine(p1, p2))
foil_loop = gmsh.model.geo.addCurveLoop(spline_tags)

# Outer wind-tunnel rectangle: X[-0.015, +0.036], Y[-0.016, +0.016]
lc_far = 1.6e-3
d_p1 = gmsh.model.geo.addPoint(-0.015, -0.016, 0.0, lc_far)
d_p2 = gmsh.model.geo.addPoint( 0.036, -0.016, 0.0, lc_far)
d_p3 = gmsh.model.geo.addPoint( 0.036,  0.016, 0.0, lc_far)
d_p4 = gmsh.model.geo.addPoint(-0.015,  0.016, 0.0, lc_far)

l_bot = gmsh.model.geo.addLine(d_p1, d_p2)
l_out = gmsh.model.geo.addLine(d_p2, d_p3)
l_top = gmsh.model.geo.addLine(d_p3, d_p4)
l_in  = gmsh.model.geo.addLine(d_p4, d_p1)
dom_loop = gmsh.model.geo.addCurveLoop([l_bot, l_out, l_top, l_in])

surf = gmsh.model.geo.addPlaneSurface([dom_loop, foil_loop])
gmsh.model.geo.synchronize()

# Mesh size field: Distance + Threshold wake refinement around airfoil & trailing wake
f_dist = gmsh.model.mesh.field.add("Distance")
gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", spline_tags)
gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 120)

f_thresh = gmsh.model.mesh.field.add("Threshold")
gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", 4.5e-5)
gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", 1.5e-3)
gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", 0.0004)
gmsh.model.mesh.field.setNumber(f_thresh, "DistMax", 0.0120)

gmsh.model.mesh.field.setAsBackgroundMesh(f_thresh)

# Extrude 1 layer in Z for 2D OpenFOAM
ext = gmsh.model.geo.extrude([(2, surf)], 0, 0, DZ, numElements=[1], recombine=True)
gmsh.model.geo.synchronize()

# Classify boundary surfaces into physical groups
vol_tags = [t for d, t in ext if d == 3]
back_surf = surf
front_surf = ext[0][1]
# Find bounding box centers of extruded side surfaces
inlet_s, outlet_s, slip_s, wall_s = [], [], [], []
for d, t in ext:
    if d != 2 or t == front_surf:
        continue
    xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(2, t)
    if abs(xmin - (-0.015)) < 1e-6 and abs(xmax - (-0.015)) < 1e-6:
        inlet_s.append(t)
    elif abs(xmin - 0.036) < 1e-6 and abs(xmax - 0.036) < 1e-6:
        outlet_s.append(t)
    elif (abs(ymin - (-0.016)) < 1e-6 and abs(ymax - (-0.016)) < 1e-6) or (abs(ymin - 0.016) < 1e-6 and abs(ymax - 0.016) < 1e-6):
        slip_s.append(t)
    else:
        wall_s.append(t)

gmsh.model.addPhysicalGroup(3, vol_tags, name="internal")
gmsh.model.addPhysicalGroup(2, [front_surf, back_surf], name="frontAndBack")
gmsh.model.addPhysicalGroup(2, inlet_s, name="inlet")
gmsh.model.addPhysicalGroup(2, outlet_s, name="outlet")
gmsh.model.addPhysicalGroup(2, slip_s, name="farfield")
gmsh.model.addPhysicalGroup(2, wall_s, name="walls")

gmsh.model.mesh.generate(3)
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.write(OUT_MSH)

_, elem_tags, _ = gmsh.model.mesh.getElements(3)
n_cells = sum(len(x) for x in elem_tags)
print(f"GMSH MESH WRITTEN: {OUT_MSH} | 3D cells={n_cells} | wall_surfs={len(wall_s)} | inlet={len(inlet_s)} | outlet={len(outlet_s)}")
gmsh.finalize()

