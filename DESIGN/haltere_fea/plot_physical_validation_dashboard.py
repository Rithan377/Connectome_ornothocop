import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

fig, axs = plt.subplots(2, 2, figsize=(14, 10))
plt.subplots_adjust(hspace=0.35, wspace=0.3)

# -------------------------------------------------------------
# Panel A: Blade-Element Aerodynamic Lift vs Flapping Frequency
# -------------------------------------------------------------
ax1 = axs[0, 0]
freqs = np.linspace(100, 200, 100)
# Lift scales with f^2
# At 150 Hz, lift = 126.37 mg
lift_mg = 126.37 * (freqs / 150.0)**2
airframe_mass = 145.23

ax1.plot(freqs, lift_mg, color='#1f77b4', lw=2.5, label='BEM Dual-Wing Lift')
ax1.axhline(airframe_mass, color='#d62728', linestyle='--', lw=2, label=f'CAD Airframe Mass ({airframe_mass:.1f} mg)')
ax1.axvline(160.8, color='#2ca02c', linestyle=':', lw=2, label='Hover Point (160.8 Hz)')
ax1.fill_between(freqs, airframe_mass, lift_mg, where=(lift_mg >= airframe_mass), color='#2ca02c', alpha=0.15, label='Control Authority Reserve')

ax1.scatter([160.8], [airframe_mass], color='#2ca02c', s=80, zorder=5)
ax1.annotate('Hover Operating Point\n160.8 Hz @ 145.2 mg', xy=(160.8, airframe_mass), xytext=(120, 180),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))

ax1.set_title("A. Aerodynamic Lift vs Frequency (BEM)", fontsize=12, fontweight='bold')
ax1.set_xlabel("Flapping Frequency (Hz)", fontsize=11)
ax1.set_ylabel("Lift Force (mg equiv.)", fontsize=11)
ax1.set_xlim(100, 200)
ax1.set_ylim(50, 240)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='lower right', fontsize=9)

# -------------------------------------------------------------
# Panel B: TTM Bistable Jump Takeoff Trajectory
# -------------------------------------------------------------
ax2 = axs[0, 1]
# Jump phase: 0 to 4.6 ms (2.8 mm extension, acceleration to 1.208 m/s)
t_kick = np.linspace(0, 0.0046, 50)
v_kick = (1.208 / 0.0046) * t_kick
z_kick = 0.5 * (1.208 / 0.0046) * t_kick**2 * 100.0 # cm

# Ballistic coast to apex + wing engagement
t_flight = np.linspace(0.0046, 0.15, 150)
dt = t_flight - 0.0046
v_flight = 1.208 - 9.81 * dt
# Add wing lift starting at t = 25 ms (flapping initiates)
lift_ramp = np.clip((t_flight - 0.025) / 0.02, 0.0, 1.0)
v_flight = v_flight + (9.81 * lift_ramp) * dt
z_flight = z_kick[-1] + np.cumsum(v_flight) * (t_flight[1] - t_flight[0]) * 100.0

t_total = np.concatenate([t_kick, t_flight]) * 1000.0 # ms
z_total = np.concatenate([z_kick, z_flight])

ax2.plot(t_total, z_total, color='#ff7f0e', lw=2.5, label='Vertical Trajectory z(t)')
ax2.axvspan(0, 4.6, color='#ffbb78', alpha=0.3, label='TTM Leg Extension (2.8 mm)')
ax2.axvspan(25, 50, color='#98df8a', alpha=0.3, label='Wing Flapping Capture')
ax2.axhline(7.44, color='#7f7f7f', linestyle='--', label='Unassisted Jump Apex (7.4 cm)')

ax2.set_title("B. Tergotrochanteral (TTM) Jump Takeoff", fontsize=12, fontweight='bold')
ax2.set_xlabel("Time after Trigger (ms)", fontsize=11)
ax2.set_ylabel("Altitude (cm)", fontsize=11)
ax2.set_xlim(0, 150)
ax2.set_ylim(0, 12)
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(loc='lower right', fontsize=9)

# -------------------------------------------------------------
# Panel C: Haltere Coriolis Strain Sensing & SNR
# -------------------------------------------------------------
ax3 = axs[1, 0]
rates_deg_s = np.linspace(0, 500, 100) # body rotation rates
# Strain = 0.783 ue per deg/s
strains_ue = 0.783 * rates_deg_s
noise_floor = 0.5 # microstrain

ax3.plot(rates_deg_s, strains_ue, color='#9467bd', lw=2.5, label='Lateral Gauge Signal (90°)')
ax3.axhline(noise_floor, color='#d62728', linestyle='--', lw=2, label=f'Piezo Gauge Noise Floor ({noise_floor} $\mu\epsilon$)')
ax3.axvline(10.0, color='#2ca02c', linestyle=':', lw=2, label='Saccade Threshold (10°/s, SNR=23.9 dB)')

ax3.fill_between(rates_deg_s, noise_floor, strains_ue, where=(strains_ue >= noise_floor), color='#9467bd', alpha=0.15)
ax3.scatter([10.0], [7.83], color='#2ca02c', s=80, zorder=5)
ax3.annotate('Min Detectable Saccade\n10°/s -> 7.83 $\mu\epsilon$ (SNR=23.9 dB)', xy=(10.0, 7.83), xytext=(80, 50),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))

ax3.set_title("C. Haltere Coriolis Strain Sensing & SNR", fontsize=12, fontweight='bold')
ax3.set_xlabel("Body Angular Velocity (deg/s)", fontsize=11)
ax3.set_ylabel("Lateral Strain ($\mu\epsilon$)", fontsize=11)
ax3.set_xlim(0, 300)
ax3.set_ylim(0, 250)
ax3.grid(True, linestyle='--', alpha=0.6)
ax3.legend(loc='upper left', fontsize=9)

# -------------------------------------------------------------
# Panel D: Mass Breakdown & Structural Budget Audit
# -------------------------------------------------------------
ax4 = axs[1, 1]
subsystems = [
    'Chassis & Mounts',
    'PZT Bimorphs (x2)',
    'Transmissions (x2)',
    'Wings (LE + Ribs)',
    'Halteres (Stalk+Bulb)',
    '6 Compliant Legs',
    'FPGA Bare Die + Sensors'
]
masses_mg = [14.8, 48.0, 4.2, 5.6, 2.4, 32.2, 38.0]
colors = ['#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#ff7f0e', '#1f77b4']

bars = ax4.barh(subsystems, masses_mg, color=colors, edgecolor='black', linewidth=0.8)
for bar in bars:
    w = bar.get_width()
    ax4.text(w + 1.0, bar.get_y() + bar.get_height()/2, f'{w:.1f} mg', va='center', fontsize=9, fontweight='bold')

ax4.set_title(f"D. Subsystem Mass Audit (Total = {sum(masses_mg):.1f} mg)", fontsize=12, fontweight='bold')
ax4.set_xlabel("Mass (mg)", fontsize=11)
ax4.set_xlim(0, 58)
ax4.grid(True, axis='x', linestyle='--', alpha=0.6)

plt.tight_layout()
fig.savefig('DESIGN/cad_models/physical_testing_validation_dashboard.png', dpi=300)
print("Physical testing validation dashboard generated successfully!")
