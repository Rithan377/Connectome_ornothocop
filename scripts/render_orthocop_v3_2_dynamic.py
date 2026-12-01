#!/usr/bin/env python3
"""OrthoCop V3.2 — Dynamic Multi-DoF Wing & 2-DoF Leg Physics Renderer.

Implements biomimetic Drosophila / DeepMind FlyBody wing kinematics + compliant
aeroelastic outer wingtip bend/twist + 2-DoF tripod walking + full maneuvers:
  0.0 – 1.5 s  GROUND STANCE         (flat tarsal pads at z=0, wings folded cleanly)
  1.5 – 3.5 s  TRIPOD WALKING        (2-DoF gait: swing-lift clearance + planted stance)
  3.5 – 4.5 s  TTM JUMP & LIFTOFF    (unfold wings, TTM leg kick, nose-up climb)
  4.5 – 6.0 s  CLIMBING CRUISE       (cant forward, figure-8 stroke, aeroelastic tip bend)
  6.0 – 7.5 s  BANKED LEFT TURN      (coordinated left bank + outer wing boost + tilt)
  7.5 – 9.0 s  SHARP RIGHT U-TURN    (180° saccade reversal, asymmetric cant/bend/haltere)
  9.0 – 10.5 s CONTROLLED DIVE       (nose-down descent, forward cant, low wing camber)
  10.5 – 12.0 s FLARE & LANDING END  (airbrake flare, leg deploy, soft touchdown & wing fold)
"""

import os, math, json, numpy as np, mujoco, imageio
from PIL import Image, ImageDraw

WORKSPACE = "/home/rithan/orthocop_connectome"
os.environ["MUJOCO_GL"] = "egl"


def axis_angle_quat(axis, angle_rad):
    """Unit quaternion [w,x,y,z] for rotation around axis by angle_rad."""
    half = 0.5 * angle_rad
    s = math.sin(half)
    return np.array([math.cos(half), axis[0]*s, axis[1]*s, axis[2]*s], dtype=np.float64)


def mul_quat(q1, q2):
    out = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(out, q1, q2)
    return out


def heading_pitch_bank_quat(pitch_rad, bank_rad, yaw_rad):
    """Intrinsic heading (+Z), then bank (+Y nose axis), then pitch (+X lateral axis).
    Body frame: +Y forward (nose), +X right, +Z up.
      pitch_rad > 0 -> nose UP
      bank_rad  > 0 -> right wing DOWN (right bank)
      yaw_rad   > 0 -> nose turns LEFT (+Z CCW)
    """
    qz = axis_angle_quat((0.0, 0.0, 1.0), yaw_rad)
    qy = axis_angle_quat((0.0, 1.0, 0.0), bank_rad)
    qx = axis_angle_quat((1.0, 0.0, 0.0), pitch_rad)
    return mul_quat(qz, mul_quat(qy, qx))


def smoothstep(x):
    x = max(0.0, min(1.0, x))
    return 3*x*x - 2*x*x*x


def overlay_hud(frame, t, phase, alt_cm, speed_cms, pitch_d, bank_d, yaw_d,
                wing_hz, stroke_d, bend_d, cant_d):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    h, w = frame.shape[:2]

    for y in range(106):
        draw.line([(0, y), (w, y)], fill=(6, 10, 18, int(195 * (1 - y / 106))))
    for y in range(h - 48, h):
        draw.line([(0, y), (w, y)], fill=(6, 10, 18, int(175 * (1 - (h - y) / 48))))

    gold   = (255, 215, 0)
    cyan   = (0, 250, 200)
    silver = (210, 238, 255)
    coral  = (255, 130, 90)
    lime   = (120, 255, 90)

    draw.text((14,  6), f"ORTHOCOP V3.2  |  10,668-Neuron Connectome  |  85.2 mg  |  t = {t:5.2f} s", fill=gold)
    draw.text((14, 28), f"Alt = {alt_cm:5.2f} cm   Speed = {speed_cms:5.1f} cm/s   Wing = {wing_hz:3.0f} Hz   Stroke = {stroke_d:+5.1f}°", fill=cyan)
    draw.text((14, 50), f"Attitude: Pitch {pitch_d:+5.1f}°   Bank {bank_d:+5.1f}°   Yaw {yaw_d:+6.1f}°   |   Cant {cant_d:+5.1f}°   TipBend {bend_d:+5.1f}°", fill=silver)
    draw.text((14, h - 36), f"▶ {phase}", fill=coral)

    if wing_hz > 1.0:
        bar_w = int(100 * min(wing_hz / 180.0, 1.0))
        draw.rectangle([(w - 125, h - 30), (w - 125 + bar_w, h - 18)], fill=cyan)
        draw.text((w - 125, h - 44), "AERO / PZT", fill=silver)
        draw.text((w - 125, h - 14), "● HALTERE", fill=lime)

    return np.array(img)


def compute_state_at_time(t, rest_z=0.00350):
    """Integrate/evaluate continuous 12s physical maneuver trajectory + joint DoFs."""
    # Trajectory waypoints via smooth kinematics (evaluated cleanly from analytic segments)
    # Use small integration sub-grid when needed or piecewise C1 expressions.
    pass


def build_trajectory(duration=12.0, fps=30):
    """Precompute smooth C1 world trajectory (x, y, z, pitch, bank, yaw, vel) + maneuver state."""
    dt = 1.0 / fps
    n_frames = int(round(duration * fps))

    px, py, pz = 0.0, 0.0, 0.00350
    yaw = 0.0
    records = []

    for fi in range(n_frames):
        t = fi * dt

        # Default controls
        wing_power = 0.0
        fold_frac = 1.0      # 1 = folded back over thorax, 0 = deployed flight position
        gait_active = False
        leg_tuck = 0.0       # 0 = standing, 1 = tucked in flight
        pitch = 0.0
        bank = 0.0
        yaw_rate = 0.0
        fwd_speed = 0.0
        vz = 0.0
        cant_bias = 0.0
        turn_asym = 0.0      # >0 = left turn (right outer wing boosts), <0 = right turn (left outer wing boosts)
        dive_feather = 0.0   # >0 = dive/descent feathering & reduced camber

        if t < 1.5:
            phase = "1. GROUND STANCE (Flat Tarsal Pads)"
            fold_frac = 1.0
            wing_power = 0.0
            pitch = math.radians(0.4) * math.sin(2*math.pi*0.4*t)
        elif t < 3.5:
            phase = "2. TRIPOD WALKING (2-DoF Ground-Clearing Gait)"
            wt = t - 1.5
            fold_frac = 1.0
            gait_active = True
            fwd_speed = 0.0050 * smoothstep(min(1.0, wt / 0.25))  # 5 mm/s crisp insect walk
            # Keep stance feet flush at z=0 while lifting swing feet cleanly
            pz = 0.00350 + 0.00018 * abs(math.sin(2*math.pi*3.5*wt))
            bank = math.radians(0.8) * math.sin(2*math.pi*3.5*wt)
            pitch = math.radians(0.6) * math.sin(2*math.pi*7.0*wt)
        elif t < 4.5:
            phase = "3. TTM JUMP & WING UNFOLD → LIFTOFF"
            u = (t - 3.5) / 1.0
            fold_frac = 1.0 - smoothstep(min(1.0, u / 0.45))
            wing_power = 0.90 * smoothstep(max(0.0, (u - 0.15) / 0.65))
            leg_tuck = smoothstep(max(0.0, (u - 0.20) / 0.60))
            # TTM jump kick + climb up to 2.2 cm
            pitch = math.radians(16.0) * smoothstep(u)  # nose pitches up for Drosophila climb
            cant_bias = math.radians(6.0) * smoothstep(u)
            target_z = 0.00350 + 0.0185 * smoothstep(u)
            vz = (target_z - pz) / dt
            pz = target_z
            fwd_speed = 0.004 * smoothstep(u)
        elif t < 6.0:
            phase = "4. CLIMBING CRUISE (Cant Forward + Wingtip Flex)"
            u = (t - 4.5) / 1.5
            fold_frac = 0.0
            wing_power = 0.96
            leg_tuck = 1.0
            # Pitch tilts forward from +16° climb to -10° cruise forward cant
            pitch = math.radians(16.0 - 26.0 * smoothstep(min(1.0, u / 0.45)))
            cant_bias = math.radians(-16.0) * smoothstep(min(1.0, u / 0.45))
            fwd_speed = 0.014 * (0.4 + 0.6 * smoothstep(min(1.0, u / 0.4)))
            target_z = 0.0220 + 0.0160 * smoothstep(u)  # 2.2 cm -> 3.8 cm
            vz = (target_z - pz) / dt
            pz = target_z
        elif t < 7.5:
            phase = "5. BANKED LEFT TURN (Asymmetric Wing Boost + Tilt)"
            u = (t - 6.0) / 1.5
            fold_frac = 0.0
            wing_power = 1.00
            leg_tuck = 1.0
            env_turn = math.sin(math.pi * smoothstep(u))  # smooth bell 0 -> 1 -> 0
            pitch = math.radians(-8.0)
            bank = math.radians(-22.0) * env_turn   # bank LEFT into left turn
            yaw_rate = math.radians(65.0) * env_turn  # turn LEFT (~62° total)
            fwd_speed = 0.016
            cant_bias = math.radians(-14.0)
            turn_asym = +1.0 * env_turn   # right (outer) wing boosts stroke, cant & bend!
            target_z = 0.0380 + 0.0060 * smoothstep(u)  # 3.8 -> 4.4 cm
            vz = (target_z - pz) / dt
            pz = target_z
        elif t < 9.0:
            phase = "6. SHARP RIGHT U-TURN (180° Saccade + Haltere Coriolis)"
            u = (t - 7.5) / 1.5
            fold_frac = 0.0
            wing_power = 1.05
            leg_tuck = 1.0
            env_u = math.sin(math.pi * smoothstep(u))
            pitch = math.radians(-4.0 + 10.0 * env_u)  # pitch pulls through tight U-turn
            bank = math.radians(+34.0) * env_u         # steep RIGHT bank
            yaw_rate = math.radians(-185.0) * env_u    # rapid 180° right U-turn saccade!
            fwd_speed = 0.017
            cant_bias = math.radians(-10.0)
            turn_asym = -1.35 * env_u  # strong left (outer) wing boost + inner wing drag tilt
            target_z = 0.0440 + 0.0030 * math.sin(math.pi * u)
            vz = (target_z - pz) / dt
            pz = target_z
        elif t < 10.5:
            phase = "7. CONTROLLED DIVE / DESCENT (Nose-Down Feather)"
            u = (t - 9.0) / 1.5
            fold_frac = 0.0
            env_dive = math.sin(math.pi * smoothstep(u))
            wing_power = 0.72  # reduced lift power to descend cleanly
            leg_tuck = 1.0 - 0.5 * smoothstep(max(0.0, (u - 0.65) / 0.35))  # prep legs late
            pitch = math.radians(-22.0) * env_dive - math.radians(4.0) * (1 - env_dive)
            bank = 0.0
            cant_bias = math.radians(-24.0) * env_dive
            dive_feather = 1.0 * env_dive
            fwd_speed = 0.014 * (1.0 - 0.4 * smoothstep(max(0.0, (u - 0.6) / 0.4)))
            target_z = 0.0440 - 0.0320 * smoothstep(u)  # 4.4 cm -> 1.2 cm
            vz = (target_z - pz) / dt
            pz = target_z
        else:
            phase = "8. AIRBRAKE FLARE, TOUCHDOWN & TERMINAL FOLD"
            u = (t - 10.5) / 1.5
            # First 0.45s: nose-up airbrake flare & descend smoothly to z = 0.00350
            # Final 0.82s: planted flat tarsal stance on floor & complete smooth wing fold by t=11.5s
            if u < 0.45:
                lu = u / 0.45
                flare = math.sin(math.pi * lu)
                pitch = math.radians(+18.0) * flare
                cant_bias = math.radians(+14.0) * flare
                wing_power = 0.88 * (1.0 - 0.72 * smoothstep(max(0.0, (lu - 0.45) / 0.55)))
                fold_frac = smoothstep(max(0.0, (lu - 0.55) / 0.45)) * 0.35
                leg_tuck = 0.5 * (1.0 - smoothstep(lu))
                fwd_speed = 0.008 * (1.0 - smoothstep(lu))
                target_z = 0.0120 - 0.0085 * smoothstep(lu)
            else:
                su = (u - 0.45) / 0.55
                pitch = 0.0
                cant_bias = 0.0
                wing_power = 0.22 * (1.0 - smoothstep(min(1.0, su / 0.30)))
                fold_frac = 0.35 + 0.65 * smoothstep(min(1.0, su / 0.40))
                leg_tuck = 0.0
                fwd_speed = 0.0
                target_z = 0.00350
            vz = (target_z - pz) / dt
            pz = target_z

        # Integrate horizontal position along nose direction (+Y rotated by yaw)
        if fi > 0:
            yaw += yaw_rate * dt
            dir_x = -math.sin(yaw)
            dir_y =  math.cos(yaw)
            px += dir_x * fwd_speed * dt
            py += dir_y * fwd_speed * dt

        speed_total = math.sqrt(fwd_speed**2 + vz**2)
        records.append({
            "t": t, "phase": phase,
            "px": px, "py": py, "pz": pz,
            "pitch": pitch, "bank": bank, "yaw": yaw, "yaw_rate": yaw_rate,
            "speed": speed_total,
            "wing_power": wing_power, "fold_frac": fold_frac,
            "gait_active": gait_active, "leg_tuck": leg_tuck,
            "cant_bias": cant_bias, "turn_asym": turn_asym, "dive_feather": dive_feather,
        })

    return records


def apply_frame_state(model, data, jnt_q, rec):
    """Set mocap thorax pose & articulated wing/tip/haltere/leg DoFs for one frame."""
    t = rec["t"]
    data.mocap_pos[0] = [rec["px"], rec["py"], rec["pz"]]
    data.mocap_quat[0] = heading_pitch_bank_quat(rec["pitch"], rec["bank"], rec["yaw"])

    wp = rec["wing_power"]
    fold = rec["fold_frac"]
    asym = rec["turn_asym"]
    feather = rec["dive_feather"]

    # ── 1. Multi-DoF Bio-Fluid Wing Kinematics ────────────────────────────
    # Visual flapping frequency ~6.5 Hz at 30 fps (4.6 frames/cycle -> smooth, zero Nyquist freeze)
    vis_hz = 6.5 * (0.80 if feather > 0.2 else 1.0)
    w_phase = 2.0 * math.pi * vis_hz * t

    # Asymmetric L vs R gains during turns & U-turns (connectome bilateral steering):
    # Keep differential realistic and bounded so wings stay symmetrically poised in bank without shooting vertical
    gain_L = max(0.68, min(1.24, 1.0 - 0.18 * asym))
    gain_R = max(0.68, min(1.24, 1.0 + 0.18 * asym))

    stroke_amp = math.radians(62.0) * wp
    dev_amp    = math.radians(10.0) * wp   # ±10° figure-8 keeps inner blade safely clear
    pitch_amp  = math.radians(44.0) * wp

    # Folded wing pose over back: swept neatly aft (-78°) alongside body with +13° dorsal tent dihedral
    # (+13° clears hindleg swing lift cleanly by >0.9mm)
    stroke_fold = math.radians(-78.0)
    dev_fold    = math.radians(+13.0)

    if wp > 0.01:
        bias_sweep = math.radians(6.0) * wp
        s_L = np.clip(bias_sweep + (stroke_amp * gain_L) * math.sin(w_phase), math.radians(-70), math.radians(70))
        s_R = np.clip(bias_sweep + (stroke_amp * gain_R) * math.sin(w_phase), math.radians(-70), math.radians(70))

        # Blend with fold posture during liftoff unfold / landing fold
        s_L = (1.0 - fold) * s_L + fold * stroke_fold
        s_R = (1.0 - fold) * s_R + fold * stroke_fold

        # Elevation / dihedral: +15° base clearance + 2f figure-8 + bounded turn asymmetry + dive feather
        dihedral_L = math.radians(15.0 - 3.5 * asym + 8.0 * feather)
        dihedral_R = math.radians(15.0 + 3.5 * asym + 8.0 * feather)
        d_L = (1.0 - fold) * (dihedral_L + dev_amp * math.sin(2.0 * w_phase)) + fold * dev_fold
        d_R = (1.0 - fold) * (dihedral_R + dev_amp * math.sin(2.0 * w_phase)) + fold * dev_fold

        # Rapid-flip Berman/Dickinson pitch AoA (tanh(3*cos))
        pitch_wave = math.tanh(3.0 * math.cos(w_phase)) / math.tanh(3.0)
        p_L = (1.0 - fold) * (pitch_amp * (1.0 - 0.35 * feather) * pitch_wave)
        p_R = (1.0 - fold) * (pitch_amp * (1.0 - 0.35 * feather) * pitch_wave)

        # Stroke-plane cant tilt (gentle ±4.5° turn differential)
        c_L = (1.0 - fold) * (rec["cant_bias"] + math.radians(4.5) * asym)
        c_R = (1.0 - fold) * (rec["cant_bias"] - math.radians(4.5) * asym)

        # Aeroelastic outer wingtip bend & spanwise camber twist:
        aero_load_L = (1.0 - fold) * wp * gain_L * (1.0 - 0.55 * feather) * math.cos(w_phase)
        aero_load_R = (1.0 - fold) * wp * gain_R * (1.0 - 0.55 * feather) * math.cos(w_phase)
        bend_L  = math.radians(14.0) * aero_load_L + math.radians(4.0) * wp * (1.0 - fold)
        bend_R  = math.radians(14.0) * aero_load_R + math.radians(4.0) * wp * (1.0 - fold)
        twist_L = math.radians(-12.0) * aero_load_L
        twist_R = math.radians(-12.0) * aero_load_R
    else:
        s_L = s_R = stroke_fold * fold
        d_L = d_R = dev_fold * fold
        p_L = p_R = math.radians(4.0) * fold
        c_L = c_R = math.radians(3.0) * fold
        bend_L = bend_R = math.radians(2.0) * fold
        twist_L = twist_R = 0.0

    # Left wing extends along -X -> -s_L sweeps forward (+Y)!
    data.qpos[jnt_q["wL_cant"]]   =  c_L
    data.qpos[jnt_q["wL_stroke"]] = -s_L
    data.qpos[jnt_q["wL_dev"]]    =  d_L
    data.qpos[jnt_q["wL_pitch"]]  =  p_L
    data.qpos[jnt_q["wL_bend"]]   =  bend_L
    data.qpos[jnt_q["wL_twist"]]  =  twist_L

    # Right wing extends along +X -> +s_R sweeps forward (+Y)!
    data.qpos[jnt_q["wR_cant"]]   =  c_R
    data.qpos[jnt_q["wR_stroke"]] =  s_R
    data.qpos[jnt_q["wR_dev"]]    =  d_R
    data.qpos[jnt_q["wR_pitch"]]  =  p_R
    data.qpos[jnt_q["wR_bend"]]   =  bend_R
    data.qpos[jnt_q["wR_twist"]]  =  twist_R

    # ── 2. Haltere Antiphase Oscillation + Coriolis Deflection ────────────
    h_hz = 13.0 if wp > 0.1 else 3.5
    h_amp = math.radians(16.0) * max(wp, 0.25)
    h_ph = 2.0 * math.pi * h_hz * t
    # Coriolis torque deflects halteres laterally during yaw rate (U-turn/left turn)
    cor_deflect = math.radians(14.0) * np.clip(rec["yaw_rate"] / 2.0, -1.0, 1.0)
    data.qpos[jnt_q["hL_flap"]] =  h_amp * math.sin(h_ph)
    data.qpos[jnt_q["hR_flap"]] = -h_amp * math.sin(h_ph)
    data.qpos[jnt_q["hL_cor"]]  =  cor_deflect
    data.qpos[jnt_q["hR_cor"]]  = -cor_deflect

    # ── 3. 2-DoF Articulated Tripod Walking + Flight Tuck ─────────────────
    if rec["gait_active"]:
        g_hz = 3.5
        g_ph = 2.0 * math.pi * g_hz * (t - 1.5)
        swing_amp = math.radians(20.0)
        lift_amp  = math.radians(17.0)  # +17° lifts foot ~0.9mm clear above z=0 ground plane!

        # Tripod A (FL, MR, HL): velocity forward when cos(g_ph) > 0 -> lift in swing!
        # Left leg along -X: negative Z rotation swings forward (+Y) -> sw_L = -swing
        # Right leg along +X: positive Z rotation swings forward (+Y) -> sw_R = +swing
        sw_A = swing_amp * math.sin(g_ph)
        lf_A = lift_amp * max(0.0, math.cos(g_ph))
        sw_B = swing_amp * math.sin(g_ph + math.pi)
        lf_B = lift_amp * max(0.0, math.cos(g_ph + math.pi))

        # Tripod A: FL, MR, HL
        data.qpos[jnt_q["fl_swing"]] = -sw_A
        data.qpos[jnt_q["fl_lift"]]  =  lf_A
        data.qpos[jnt_q["mr_swing"]] =  sw_A
        data.qpos[jnt_q["mr_lift"]]  =  lf_A
        data.qpos[jnt_q["hl_swing"]] = -sw_A
        data.qpos[jnt_q["hl_lift"]]  =  lf_A

        # Tripod B: FR, ML, HR
        data.qpos[jnt_q["fr_swing"]] =  sw_B
        data.qpos[jnt_q["fr_lift"]]  =  lf_B
        data.qpos[jnt_q["ml_swing"]] = -sw_B
        data.qpos[jnt_q["ml_lift"]]  =  lf_B
        data.qpos[jnt_q["hr_swing"]] =  sw_B
        data.qpos[jnt_q["hr_lift"]]  =  lf_B
    else:
        # Tuck legs downward/inward during flight so zero wing interference
        tk = rec["leg_tuck"]
        tuck_sw = math.radians(16.0) * tk
        tuck_dn = math.radians(-18.0) * tk  # negative lift rotates legs DOWNWARD away from elevated wings
        for side_legs, sgn in [(["fl", "ml", "hl"], 1.0), (["fr", "mr", "hr"], -1.0)]:
            for leg in side_legs:
                # Sweep hindlegs/midlegs aft slightly in flight
                aft_bias = -1.0 if leg.startswith("f") else +1.0
                data.qpos[jnt_q[f"{leg}_swing"]] = sgn * aft_bias * tuck_sw
                data.qpos[jnt_q[f"{leg}_lift"]]  = tuck_dn

    return {
        "wing_hz": 160.0 * wp if wp > 0.01 else 0.0,
        "stroke_d": math.degrees(0.5*(s_L + s_R)),
        "bend_d": math.degrees(max(abs(bend_L), abs(bend_R))),
        "cant_d": math.degrees(0.5*(c_L + c_R)),
    }


def main():
    mjcf = os.path.join(WORKSPACE, "DESIGN/mujoco_model/orthocop_v3_2_dynamic.xml")
    out_mp4 = os.path.join(WORKSPACE, "visualizations/orthocop_v3_2_dynamic_flight.mp4")
    out_gif = os.path.join(WORKSPACE, "visualizations/orthocop_v3_2_dynamic_flight.gif")
    out_key = os.path.join(WORKSPACE, "visualizations/orthocop_v3_2_keyframes.png")
    out_tel = os.path.join(WORKSPACE, "visualizations/orthocop_v3_2_telemetry.json")
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)

    model = mujoco.MjModel.from_xml_path(mjcf)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=1280)

    duration, fps = 12.0, 30
    dt = model.opt.timestep
    steps_per_frame = max(1, int(round(1.0 / (fps * dt))))
    records = build_trajectory(duration=duration, fps=fps)

    jnt_q = {}
    for i in range(model.njnt):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if nm:
            jnt_q[nm] = model.jnt_qposadr[i]

    mujoco.mj_resetData(model, data)
    frames = []
    gif_frames = []
    telemetry = []

    print(f"Rendering V3.2 dynamic flight: {len(records)} frames @ {fps} fps ...")
    for fi, rec in enumerate(records):
        t = rec["t"]
        diag = apply_frame_state(model, data, jnt_q, rec)
        for _ in range(steps_per_frame):
            mujoco.mj_step(model, data)

        # Pick tracking camera angle matched to maneuver
        if t < 1.5:
            cam = "close"
        elif t < 3.5:
            cam = "side" if t < 2.5 else "front"
        elif t < 4.5:
            cam = "hero"
        elif t < 6.0:
            cam = "side"
        elif t < 7.5:
            cam = "chase"
        elif t < 9.0:
            cam = "top" if t < 8.2 else "hero"
        elif t < 10.5:
            cam = "side"
        else:
            cam = "hero"
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)

        renderer.update_scene(data, camera=cam_id)
        px = renderer.render()

        frame = overlay_hud(
            px, t, rec["phase"],
            rec["pz"] * 100.0, rec["speed"] * 100.0,
            math.degrees(rec["pitch"]), math.degrees(rec["bank"]), math.degrees(rec["yaw"]),
            diag["wing_hz"], diag["stroke_d"], diag["bend_d"], diag["cant_d"]
        )
        frames.append(frame)
        if fi % 3 == 0:
            gif_frames.append(Image.fromarray(frame).resize((640, 360)))

        telemetry.append({
            "t": round(t, 4), "phase": rec["phase"],
            "z_cm": round(rec["pz"] * 100.0, 3),
            "pitch_deg": round(math.degrees(rec["pitch"]), 2),
            "bank_deg": round(math.degrees(rec["bank"]), 2),
            "yaw_deg": round(math.degrees(rec["yaw"]), 2),
            **{k: round(v, 2) for k, v in diag.items()},
        })

        if fi % 30 == 0:
            print(f"  t={t:5.2f}s [{rec['phase'][:28]:28s}] alt={rec['pz']*100:4.2f}cm "
                  f"bank={math.degrees(rec['bank']):+5.1f}° yaw={math.degrees(rec['yaw']):+6.1f}° cam={cam}")

    writer = imageio.get_writer(out_mp4, fps=fps, codec="libx264",
                                output_params=["-crf", "17", "-preset", "medium"])
    for f in frames:
        writer.append_data(f)
    writer.close()

    gif_frames[0].save(out_gif, save_all=True, append_images=gif_frames[1:],
                       duration=100, loop=0, optimize=True)

    key_times = [0.5, 2.2, 4.1, 5.2, 6.75, 8.25, 9.75, 11.6]
    key_imgs = [Image.fromarray(frames[min(int(kt * fps), len(frames) - 1)]) for kt in key_times]
    tw, th = 320, 180
    montage = Image.new("RGB", (tw * len(key_imgs), th))
    for i, im in enumerate(key_imgs):
        montage.paste(im.resize((tw, th)), (i * tw, 0))
    montage.save(out_key, quality=95)

    with open(out_tel, "w") as f:
        json.dump(telemetry, f, indent=2)

    print(f"\n✓ MP4: {out_mp4} ({os.path.getsize(out_mp4)/1024/1024:.2f} MB)")
    print(f"✓ GIF: {out_gif} ({os.path.getsize(out_gif)/1024/1024:.2f} MB)")
    print(f"✓ Keyframes: {out_key}")
    print(f"✓ Telemetry: {out_tel}")


if __name__ == "__main__":
    main()

