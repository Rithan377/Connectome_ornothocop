"""
Synthesis of:
1. Harvard RoboBee (Wood Lab) empirical dimensions, mass budget, and flexure kinematics.
2. Cornell / Dickinson FEA Drosophila Haltere mechanics, strain fields, and resonant scaling.
"""
import numpy as np

# ----------------------------------------------------
# 1. HARVARD ROBOBEE FABRICATION FRAMEWORK (SCM / PC-MEMS)
# ----------------------------------------------------
robobee_spec = {
    "platform": "Harvard RoboBee (Ma et al., Science 2013)",
    "total_mass_mg": 80.0,  # mg (baseline tethered airframe)
    "wingspan_mm": 30.0,
    "body_length_mm": 20.0,
    "body_height_mm": 16.0,
    "flapping_frequency_hz": 120.0,
    "stroke_amplitude_deg": 115.0,  # 110 - 120 deg
    "actuator": {
        "type": "Piezoelectric bimorph (PZT-5H ceramic)",
        "operating_voltage_v": 200.0,
        "energy_density_j_kg": 400.0
    },
    "transmission": {
        "type": "Planar spherical 4-bar flexure linkage",
        "flexure_material": "Polyimide (Kapton HN)",
        "flexure_thickness_um": 7.5,      # 7.5 to 12.7 um
        "flexure_length_um": 45.0,
        "flexure_width_mm": 1.25,
        "structural_layers": "Carbon Fiber Prepreg (M46J / Epoxy, 50-70 um thick)",
        "adhesive_layer": "Pyralux LF or Dyneon B-stage acrylic (12 um)"
    },
    "wing_construction": {
        "membrane": "Ultra-thin polyester/Mylar (1.5 - 2.0 um)",
        "vein_spars": "Unidirectional Carbon Fiber (50 um thick, 100-200 um wide)"
    }
}

# ----------------------------------------------------
# 2. CORNELL / BIOMIMETIC HALTERE FEA SPECIFICATIONS
# ----------------------------------------------------
# Scaled to operate in anti-phase at 150-200 Hz with the main wing stroke
haltere_fea_spec = {
    "biophysical_basis": "Drosophila melanogaster Haltere Organ",
    "target_resonance_hz": 150.0,   # matched to flapping frequency
    "stalk": {
        "material": "High-Modulus Carbon Fiber (T300/Toray)",
        "density_kg_m3": 1780.0,
        "youngs_modulus_gpa": 230.0,
        "length_mm": 2.5,          # 2.0 to 3.0 mm
        "diameter_um": 80.0,       # 60 to 100 um micro-rod
        "geometry": "Elliptical or I-beam cross-section (stiff in stroke plane, compliant in Coriolis normal plane)"
    },
    "end_bulb": {
        "material": "Tungsten (W) micro-sphere (dense proof mass)",
        "density_kg_m3": 19250.0,
        "diameter_um": 350.0,      # 0.35 mm sphere
        "mass_mg": 0.43            # ~0.43 mg
    },
    "campaniform_strain_sensor": {
        "type": "Piezoresistive thin-film or semiconductor micro-strain gauge",
        "location": "Basal ring / scape-pedicel junction (hotspot of von Mises strain in FEA)",
        "distance_from_base_um": 120.0,
        "num_axes": 2,             # In-plane (stroke reference) and Out-of-plane (Coriolis torque)
        "gauge_factor": 30.0,
        "output": "Spike-rate encoded into 50 SApp sensory neurons"
    }
}

# Calculate natural frequency of Haltere as a Cantilever with End Mass:
# f = (1 / 2*pi) * sqrt( 3*E*I / ( (M + 0.24*m_stalk) * L^3 ) )
E = 230e9
d = 80e-6
I = np.pi * d**4 / 64.0
L = 2.5e-3
M = 0.43e-6   # kg (bulb mass)
m_stalk = np.pi * (d/2)**2 * L * 1780.0
k_eff = 3.0 * E * I / (L**3)
f_nat = (1.0 / (2.0 * np.pi)) * np.sqrt(k_eff / (M + 0.24 * m_stalk))

print(f"Calculated Haltere Natural Resonance Frequency: {f_nat:.1f} Hz (Target: 150-200 Hz)")
