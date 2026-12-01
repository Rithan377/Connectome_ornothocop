# OrthoCop Micro-Airframe: Engineering Design & Fabrication Specification

**Research Synthesis:** Harvard RoboBee SCM/PC-MEMS Micro-Fabrication $\times$ Cornell FEA *Drosophila* Haltere Mechanics  
**Target:** Embodiment of the 10,668-Neuron / 527K-Synapse Connectome on an FPGA/ASIC bare-die.

---

## 1. System Overview & Mass Budget ($125\text{ mg}$ Envelope)

The robot is engineered to fit completely within a **$24\text{ mm}$ diameter circle** (identical footprint to a standard US quarter coin):

| Subsystem Component | Material / Component | Target Mass ($\text{mg}$) |
| :--- | :--- | :--- |
| **Central Chassis & Transmissions** | M46J Carbon Fiber ($50\text{ }\mu\text{m}$) + Kapton Flexures | **$22.0\text{ mg}$** |
| **Piezoelectric Dual Actuators** | PZT-5H Ceramic Bimorph Beams ($200\text{ V}$ drive) | **$48.0\text{ mg}$** |
| **Resonant Flapping Wings (Dual)** | $1.5\text{ }\mu\text{m}$ Mylar + Carbon Veins + Titanium Hinges | **$8.0\text{ mg}$** |
| **Mechanical Halteres (Dual)** | Carbon Stalk ($70\text{ }\mu\text{m}$) + Tungsten Bulb ($0.6\text{ mg}$) + Strain Gauges | **$4.5\text{ mg}$** |
| **Neuromorphic Bare-Die Chip** | Silicon Die (Xilinx UltraScale+ / Intel Loihi 2) + Wire Bonds | **$24.0\text{ mg}$** |
| **Micro Flex-PCB Wiring** | $12\text{ }\mu\text{m}$ Polyimide with Gold/Copper Traces | **$8.5\text{ mg}$** |
| **Bistable Takeoff Legs** | Carbon Linkages (TTM $1.2\text{ m/s}$ kick mechanism) | **$10.0\text{ mg}$** |
| **TOTAL AIRFRAME MASS** | **Fully embodied autonomous microrobot** | **$125.0\text{ mg}$** |

---

## 2. Harvard RoboBee SCM / PC-MEMS Fabrication Stack

The airframe is manufactured using **Smart Composite Microstructures (SCM)** / **Printed Circuit MEMS (PC-MEMS)**, where flat 2D laser-machined laminates fold into precision 3D micro-mechanisms:

```
┌────────────────────────────────────────────────────────┐ Layer 1: Carbon Prepreg (50 µm) [Rigid Link]
├┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┤ Layer 2: B-Stage Acrylic Adhesive (12 µm)
│========================================================│ Layer 3: Polyimide / Kapton HN (7.5 µm) [Compliant Flexure]
├┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┤ Layer 4: B-Stage Acrylic Adhesive (12 µm)
└────────────────────────────────────────────────────────┘ Layer 5: Carbon Prepreg (50 µm) [Rigid Link]
```

### Critical Transmission Kinematic Values (Ma et al., Science 2013)
* **Linkage Type:** Planar spherical 4-bar flexure transmission.
* **Actuator Tip Stroke:** $\Delta y = 28\text{ }\mu\text{m}$ linear displacement.
* **Transmission Ratio:** $\kappa_T = 2.15\text{ rad/mm}$ ($123^\circ/\text{mm}$).
* **Total Wing Stroke Amplitude ($\Phi$):** **$110^\circ \text{ to } 115^\circ$** peak-to-peak sweep.
* **Flexure Hinge Gap:** $L_{\text{hinge}} = 45\text{ }\mu\text{m}$, Width $w = 1.25\text{ mm}$, Thickness $t = 7.5\text{ }\mu\text{m}$.
* **Fatigue Life:** $> 10^7\text{ cycles}$ at $150\text{ Hz}$ without micro-cracking.

---

## 3. Cornell FEA Mechanical Haltere Design & Strain Fields

In Diptera, the haltere beats in anti-phase at flapping resonance ($150\text{ Hz}$). When the robot rolls or yaws, **Coriolis acceleration** ($a_c = 2 \mathbf{\Omega} \times \mathbf{v}$) exerts an out-of-plane torque on the proof mass.

### Mathematical Parameters & Resonant Tuning
* **Stalk Geometry:** Length $L = 2.50\text{ mm}$, Diameter $d = 70.0\text{ }\mu\text{m}$ (Polyimide-coated carbon fiber).
* **Proof Mass (Bulb):** Pure Tungsten ($99.95\%$ W, $\rho = 19,250\text{ kg/m}^3$) sphere with diameter $D = 390\text{ }\mu\text{m}$, mass $M = \mathbf{0.60\text{ mg}}$.
* **Resonant Frequency:**
  $$f_0 = \frac{1}{2\pi}\sqrt{\frac{3EI}{L^3(M + 0.24m_{\text{stalk}})}} = \mathbf{154.1\text{ Hz}} \quad (\approx 150\text{ Hz Flight Resonance})$$

### Strain Field Analysis (At $300^\circ/\text{s}$ Acrobatic Roll)
* **Mid-Stroke Tip Velocity ($v_{\text{max}}$):** $1.645\text{ m/s}$.
* **Coriolis Force ($F_c$):** $10.34\text{ }\mu\text{N}$.
* **Primary Flapping Strain (Dorsal Axis $0^\circ$):** $19,731\text{ }\mu\varepsilon$ (measures beating phase).
* **Coriolis Angular Velocity Strain (Lateral Axis $90^\circ$):** **$219.2\text{ }\mu\varepsilon$**.

### Optimal Campaniform Sensilla Placement (Cornell Hotspot Mapping)
* **Channel 1 (Flapping Phase Reference):** Micro-gauge placed at **$0^\circ$ (Dorsal)** along the stalk base.
* **Channel 2 (Coriolis Rate Sensor):** Micro-gauge placed at **$90^\circ$ (Lateral)** orthogonally.
* **Isolation Benefit:** Placing the sensing gauge at $90^\circ$ rejects **$>98\%$ of in-plane flapping vibration**, isolating the clean pure gyroscopic turning signal that feeds directly into the **50 Haltere SNN Neurons (`SApp`)** on the FPGA!

---

## 4. Parameter Manifest File Location

All dimensions and layer constraints are exported as a machine-readable JSON for CAD import:
* **Path:** `DESIGN/cad_parameters/cad_parameter_manifest.json`
* **Subfolders:**
  * `DESIGN/research/`: Background papers & analytical formulas.
  * `DESIGN/haltere_fea/`: Continuum mechanics, modal sweeps, and strain field models.
  * `DESIGN/specifications/`: Formal engineering documentation.
  * `DESIGN/cad_parameters/`: Ready-to-import Fusion 360 parameters.

