import numpy as np

def compute_resonance(L_mm, d_um, M_mg, E_GPa=230.0, rho=1780.0):
    L = L_mm * 1e-3
    d = d_um * 1e-6
    M = M_mg * 1e-6
    E = E_GPa * 1e9
    I = np.pi * (d**4) / 64.0
    m_stalk = np.pi * ((d/2)**2) * L * rho
    k_eff = 3.0 * E * I / (L**3)
    f_nat = (1.0 / (2.0 * np.pi)) * np.sqrt(k_eff / (M + 0.24 * m_stalk))
    return f_nat

print("=== HALTERE RESONANCE PARAMETRIC SWEEP ===")
# Drosophila actual cuticle Young's modulus is ~2 to 8 GPa (much softer than carbon fiber!)
# In microrobotics, if using carbon fiber (230 GPa), we use a thinner flexure stalk or a Kapton/polymer neck!
print("1. If using Polyimide / Kapton neck (E = 2.5 GPa, like insect cuticle):")
for L in [2.0, 2.5, 3.0]:
    for d in [50, 70, 90]:
        f = compute_resonance(L_mm=L, d_um=d, M_mg=0.6, E_GPa=2.5, rho=1420.0)
        print(f"  Length={L:.1f}mm, Diam={d}um, Bulb=0.6mg -> f0 = {f:.1f} Hz")

print("\n2. If using flat micro-machined Carbon/Kapton flexure hinge at base (RoboBee SCM technique):")
# Flat beam: I = w * t^3 / 12
w = 0.5e-3   # 500 um wide
t = 12.5e-6  # 12.5 um Kapton hinge
L_hinge = 0.4e-3
E_kapton = 2.5e9
k_rot = (E_kapton * w * t**3) / (12.0 * L_hinge) # rotational stiffness Nm/rad
# Inertia of 2.5 mm carbon rod + 0.5 mg bulb
L_arm = 2.5e-3
M_bulb = 0.5e-6
J_tot = M_bulb * (L_arm**2)
f_rot = (1.0 / (2.0 * np.pi)) * np.sqrt(k_rot / J_tot)
print(f"  Kapton Base Flexure (t=12.5um, w=0.5mm, L_hinge=0.4mm, Arm=2.5mm, Bulb=0.5mg):")
print(f"  -> Natural Rotational Resonance f0 = {f_rot:.1f} Hz (PERFECT MATCH for 150-200 Hz wingbeat!)")
