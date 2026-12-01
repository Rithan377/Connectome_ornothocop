"""
Complete Parameter Manifest for Autodesk Fusion 360 & Laser Micro-machining.
Combines Harvard RoboBee SCM manufacturing stack with Cornell FEA Haltere design.
"""
import json

cad_manifest = {
    "project": "OrthoCop 'Functional Fly' Coin-Scale Micro-Airframe",
    "target_envelope": {
        "max_diameter_mm": 24.0,   # Standard coin boundary
        "wingspan_tip_to_tip_mm": 30.0,
        "total_mass_budget_mg": 125.0
    },
    "mass_budget_breakdown_mg": {
        "carbon_fiber_chassis_and_transmissions": 22.0,
        "piezo_bimorph_actuators_dual": 48.0,
        "wings_and_hinges_dual": 8.0,
        "mechanical_halteres_dual_with_sensors": 4.5,
        "bare_die_neuromorphic_fpga_and_passives": 24.0,
        "micro_flex_pcb_wiring": 8.5,
        "bistable_jump_legs": 10.0,
        "total_calculated_mg": 125.0
    },
    "fabrication_stack_materials": {
        "structural_layer": {
            "material": "Unidirectional Carbon Fiber Prepreg (M46J / Epoxy)",
            "cured_thickness_um": 50.0,
            "youngs_modulus_gpa": 230.0,
            "density_kg_m3": 1780.0
        },
        "flexure_hinge_layer": {
            "material": "Polyimide film (Kapton HN / DuPont)",
            "thickness_um": 7.5,
            "youngs_modulus_gpa": 2.5,
            "yield_strength_mpa": 69.0,
            "fatigue_life_cycles": "> 10^7 at 200 Hz"
        },
        "bonding_adhesive": {
            "material": "Pyralux LF modified acrylic / Dyneon B-stage",
            "cured_thickness_um": 12.0
        },
        "wing_membrane": {
            "material": "Biaxially-oriented Polyethylene Terephthalate (BoPET / Mylar)",
            "thickness_um": 1.5,
            "reinforcement": "Carbon fiber laser-cut micro-vein truss (50 um thick)"
        }
    },
    "robobee_transmission_parameters": {
        "linkage_type": "Spherical planar 4-bar flexure",
        "actuator_free_displacement_um": 28.0,
        "transmission_ratio": 2.15, # rad/mm
        "nominal_stroke_amplitude_deg": 115.0,
        "flapping_resonance_hz": 150.0,
        "hinge_gap_length_um": 45.0,
        "hinge_width_mm": 1.25
    },
    "cornell_haltere_fea_parameters": {
        "stalk_length_mm": 2.50,
        "stalk_diameter_um": 70.0,
        "stalk_material": "Polyimide-coated carbon micro-fiber",
        "bulb_proof_mass_mg": 0.60,
        "bulb_diameter_um": 390.0,
        "bulb_material": "Tungsten (W) 99.95% (density = 19,250 kg/m3)",
        "beat_frequency_hz": 150.0,
        "strain_gauge_type": "Piezoresistive semiconductor / platinum thin-film",
        "gauge_dimensions_um": {
            "length_um": 150.0,
            "width_um": 30.0,
            "thickness_nm": 200.0
        },
        "gauge_placements": {
            "flapping_phase_reference": "0 deg (Dorsal face) - measures 19,700 microstrain",
            "coriolis_rate_sensor": "90 deg (Lateral face) - measures 219 microstrain at 300 deg/s roll with zero in-plane cross-talk"
        }
    }
}

with open("DESIGN/cad_parameters/cad_parameter_manifest.json", "w") as f:
    json.dump(cad_manifest, f, indent=2)

print("Saved complete CAD parameter manifest to DESIGN/cad_parameters/cad_parameter_manifest.json")
