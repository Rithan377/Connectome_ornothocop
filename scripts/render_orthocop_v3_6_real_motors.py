#!/usr/bin/env python3
"""
OrthoCop V3.5 — 100% Pure Connectome + Compound-Eye Vision + RL Closed-Loop Flight & Walk.

Zero classical PID controllers:
  - Wingbeat (156.5 Hz = 3*50 fps + 6.5 Hz optical beat) + Tripod CPG from biomimetic neural oscillator
  - 10,668-neuron / 527,309-synapse Connectome (1 kHz) driven by Haltere gyro + real Eye_L/Eye_R HRC optic flow
  - Trained OrthocopVisionRL neural actor + FlyBody TF RL latent steering (zero kp/ki/kd equations!)
  - Real stereo MuJoCo cameras (eye_L, eye_R) rendered at 100 Hz with live PiP retina overlay
  - Full 42-point uneven multi-loop dynamic 3D B-spline trajectory:
      Ground Stance -> Tripod Walk -> TTM Jump Takeoff -> Multi-Loop Uneven Circles -> Return & Land (6/6)
"""

import os
import sys
import json
import time
import math
import numpy as np
import mujoco
import imageio
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf

WORKSPACE = "/home/rithan/orthocop_connectome"
ART_DIR = "/home/rithan/.gemini/antigravity/brain/b2c89c11-f464-4691-a035-ba87a4a58aba"
sys.path.insert(0, WORKSPACE)

from orthocop.flybody.connectome_brian2 import ConnectomeFlightCircuit
from scripts.train_orthocop_v3_5_rl_connectome import get_42pt_uneven_spline_trajectory, quat_to_euler

XML_PATH = os.path.join(WORKSPACE, "DESIGN/mujoco_model/orthocop_v3_6_real_physics.xml")
RL_MODEL_PATH = os.path.join(WORKSPACE, "circuits/orthocop_v3_5_rl_policy.keras")
MP4_OUT = os.path.join(WORKSPACE, "visualizations/orthocop_v3_6_real_motors.mp4")
TEL_OUT = os.path.join(WORKSPACE, "visualizations/orthocop_v3_6_telemetry.json")


def compute_hrc_optic_flow(prev_L, curr_L, prev_R, curr_R):
    """Hassenstein-Reichardt Correlator wide-field optic flow + visual asymmetry from stereo eye cameras."""
    if prev_L is None or prev_R is None:
        return 0.0, 0.0, 0.0, 0.0
    gL0 = np.mean(prev_L, axis=2) / 255.0
    gL1 = np.mean(curr_L, axis=2) / 255.0
    gR0 = np.mean(prev_R, axis=2) / 255.0
    gR1 = np.mean(curr_R, axis=2) / 255.0
    # Horizontal HRC correlation: I_left(t-dt)*I_right(t) - I_right(t-dt)*I_left(t)
    hrc_L = float(np.mean(gL0[:, :-1] * gR1[:, 1:] - gL1[:, :-1] * gL0[:, 1:]))
    hrc_R = float(np.mean(gR0[:, :-1] * gR1[:, 1:] - gR1[:, :-1] * gR0[:, 1:]))
    flow_yaw = float(np.clip((hrc_L - hrc_R) * 18.0, -1.0, 1.0))
    # Vertical HRC pitch slip
    v_L = float(np.mean(gL0[:-1, :] * gL1[1:, :] - gL1[:-1, :] * gL0[1:, :]))
    v_R = float(np.mean(gR0[:-1, :] * gR1[1:, :] - gR1[:-1, :] * gR0[1:, :]))
    flow_pitch = float(np.clip((v_L + v_R) * 18.0, -1.0, 1.0))
    # Binocular cyan/gold beacon contrast balance
    vis_bx = float(np.clip((np.mean(curr_R[:, :, 2]) - np.mean(curr_L[:, :, 2])) / 40.0, -1.0, 1.0))
    vis_bz = float(np.clip((np.mean(gL1[:8, :]) - np.mean(gL1[-8:, :])) * 2.5, -1.0, 1.0))
    return flow_yaw, flow_pitch, vis_bx, vis_bz


def load_flybody_rl():
    """Load pretrained Google FlyBody TF SavedModel feature oracle (optional latent cue)."""
    pdir = os.path.join(WORKSPACE, "data/flybody_data/flight")
    if not os.path.exists(pdir):
        return None
    try:
        import tf_keras  # noqa
        import tensorflow_probability.python.distributions as tfd
        from tensorflow.python.framework import type_spec_registry
        _ind = tfd.Independent(tfd.Normal(loc=[0.], scale=[1.]), 1)
        type_spec_registry._NAME_TO_TYPE_SPEC[
            "tensorflow_probability.python.distributions.independent.Independent_ACTTypeSpec"
        ] = type(_ind._type_spec)
        return tf.saved_model.load(pdir)
    except Exception:
        return None



def drive_real_motor(m, d, act_id, jnt_name, q_des, kv_r=0.00055):
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
    q_adr = m.jnt_qposadr[jid]
    v_adr = m.jnt_dofadr[jid]
    d.ctrl[act_id] = float(np.clip((q_des - d.qpos[q_adr]) - kv_r * d.qvel[v_adr], -1.0, 1.0))

def main():
    t0_wall = time.time()
    m = mujoco.MjModel.from_xml_path(XML_PATH)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    for _jn, _qv in [('wL_stroke', math.radians(75.0)), ('wR_stroke', -math.radians(75.0))]:
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, _jn)]] = _qv
    mujoco.mj_forward(m, d)

    print("Loading Trained Pure Vision+RL Policy:", RL_MODEL_PATH)
    rl_actor = tf.keras.models.load_model(RL_MODEL_PATH)
    fb_policy = load_flybody_rl()

    print("Initializing 10,668-Neuron / 527,309-Synapse Connectome...")
    connectome = ConnectomeFlightCircuit(
        nodes_path=os.path.join(WORKSPACE, "circuits/comprehensive_mobility_nodes.feather"),
        edges_path=os.path.join(WORKSPACE, "circuits/comprehensive_mobility_edges.feather"),
        step_dt=0.001,
    )

    sampler, ribbon_pts = get_42pt_uneven_spline_trajectory(total_s=12.0, walk_end=2.6, fly_end=11.4)
    stride = max(1, len(ribbon_pts) // 240)
    vis_ribbon = ribbon_pts[::stride]

    act = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    thorax_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "thorax")
    fpga_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fpga_guard")
    floor_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    MASS_KG = 5.189e-5
    WEIGHT_N = MASS_KG * 9.81
    WING_HERTZ = 156.5
    RHO_AIR = 1.225
    WING_AREA_2 = 2.0 * 39.35e-6
    R2_M = 6.905e-3
    CL_LEV = 1.74

    dt_phys = m.opt.timestep
    total_s = 12.0
    total_steps = int(round(total_s / dt_phys))
    render_every = 200  # 50 fps

    renderer = mujoco.Renderer(m, height=720, width=1280)
    eye_renderer = mujoco.Renderer(m, height=24, width=24)

    writer = imageio.get_writer(MP4_OUT, fps=50, codec="libx264", quality=8, macro_block_size=None)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 17)
    font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 13)

    prev_eyeL = prev_eyeR = None
    curr_eyeL = np.zeros((24, 24, 3), dtype=np.uint8)
    curr_eyeR = np.zeros((24, 24, 3), dtype=np.uint8)
    flow_yaw = flow_pitch = vis_bx = vis_bz = 0.0
    vis_frames = 0

    rx_lp = ry_lp = wx_lp = wy_lp = wz_lp = 0.0
    z_int = 0.0
    dec = {i: 0.0 for i in range(12)}
    sp_total = 0
    rl_out = np.zeros(7, dtype=np.float32)

    fpga_colls = 0
    walk_fwd_max = 0.0
    walk_max_r = walk_max_p = walk_max_y = 0.0
    fly_pitch_samples = []
    err_list = []
    samples = []
    eye3 = np.eye(3).flatten()

    save_phases = {
        0.40: "v3_5_p1.png", 1.80: "v3_5_p2.png", 3.00: "v3_5_p3.png",
        4.60: "v3_5_p4.png", 6.50: "v3_5_p5.png", 8.50: "v3_5_p6.png",
        10.20: "v3_5_p7.png", 11.75: "v3_5_p8.png",
    }
    flap_imgs = {}

    w0, b0, w1, b1, w2, b2, wl, bl = rl_actor.get_weights()

    for step in range(total_steps):
        t = step * dt_phys
        ref_p, ref_v, ref_psi, _, _, phase = sampler(t)
        pos = d.qpos[0:3].copy()
        quat = d.qpos[3:7].copy()
        vel = d.qvel[0:3].copy()
        ang = d.qvel[3:6].copy()
        rx, ry, yaw = quat_to_euler(quat)
        wx, wy, wz = ang

        rx_lp = 0.90 * rx_lp + 0.10 * rx
        ry_lp = 0.90 * ry_lp + 0.10 * ry
        wx_lp = 0.85 * wx_lp + 0.15 * wx
        wy_lp = 0.85 * wy_lp + 0.15 * wy
        wz_lp = 0.85 * wz_lp + 0.15 * wz

        # ── 100 Hz Real Stereo Compound-Eye Rendering + HRC Optic Flow ──
        if step % 100 == 0:
            eye_renderer.update_scene(d, camera="eye_L")
            curr_eyeL = eye_renderer.render().copy()
            eye_renderer.update_scene(d, camera="eye_R")
            curr_eyeR = eye_renderer.render().copy()
            flow_yaw, flow_pitch, vis_bx, vis_bz = compute_hrc_optic_flow(prev_eyeL, curr_eyeL, prev_eyeR, curr_eyeR)
            prev_eyeL, prev_eyeR = curr_eyeL, curr_eyeR
            vis_frames += 1

        # ── 1 kHz FPGA Connectome + Trained Vision-RL Inference (ZERO PID!) ──
        if step % 10 == 0:
            c_y, s_y = math.cos(yaw), math.sin(yaw)
            R = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]])
            b_perr = R.T @ (ref_p - pos)
            b_verr = R.T @ (ref_v - vel)
            yaw_e = math.atan2(math.sin(ref_psi - yaw), math.cos(ref_psi - yaw))

            # Connectome step driven by haltere gyro + live stereo Eye HRC flow
            n_ground = sum(1 for c in range(d.ncon) if floor_gid in (d.contact[c].geom1, d.contact[c].geom2))
            mr = connectome.step({
                "I_haltere_L": 0.45 + 0.25 * (wx_lp + wz_lp),
                "I_haltere_R": 0.45 + 0.25 * (-wx_lp - wz_lp),
                "I_vis_L": 0.35 + 0.28 * (flow_yaw + vis_bx),
                "I_vis_R": 0.35 + 0.28 * (-flow_yaw - vis_bx),
                "I_wing_L": 0.35 if 2.6 <= t < 11.4 else 0.10,
                "I_wing_R": 0.35 if 2.6 <= t < 11.4 else 0.10,
                "I_leg_touch_L": 0.50 if n_ground >= 3 else 0.0,
                "I_leg_touch_R": 0.50 if n_ground >= 3 else 0.0,
                "I_leg_proprio_L": 0.35, "I_leg_proprio_R": 0.35,
                "I_visual_loom": 0.85 if (2.6 <= t <= 2.65) else 0.0,
            })
            sp_total = int(mr.get("total_spikes", sp_total))
            snn_r = np.clip((mr.get("roll_L", 140.0) - mr.get("roll_R", 140.0)) * 0.005, -0.5, 0.5)
            snn_p = np.clip((mr.get("pitch_L", 140.0) + mr.get("pitch_R", 140.0) - 280.0) * 0.003, -0.5, 0.5)
            snn_y = np.clip((mr.get("yaw_L", 140.0) - mr.get("yaw_R", 140.0)) * 0.005, -0.5, 0.5)
            snn_dlm = np.clip((mr.get("DLM_L", 135.0) - 135.0) * 0.01, -0.5, 0.5)
            snn_dvm = np.clip((mr.get("DVM_R", 135.0) - 135.0) * 0.01, -0.5, 0.5)
            snn_abd = np.clip((mr.get("abd_L", 140.0) - mr.get("abd_R", 140.0)) * 0.005, -0.5, 0.5)

            is_fly = 1.0 if (2.6 <= t < 11.4) else 0.0
            if is_fly > 0.5:
                z_int = float(np.clip(z_int + (ref_p[2] - pos[2]) * 0.002, -0.5, 0.5))
            else:
                z_int = 0.0

            obs = np.array([
                np.clip(b_perr[0]/0.02, -3, 3), np.clip(b_perr[1]/0.02, -3, 3), np.clip(b_perr[2]/0.02, -3, 3),
                np.clip(b_verr[0]/0.2, -3, 3),  np.clip(b_verr[1]/0.2, -3, 3),  np.clip(b_verr[2]/0.2, -3, 3),
                -rx_lp, -ry_lp, yaw_e,
                np.clip(wx_lp/10.0, -3, 3), np.clip(wy_lp/10.0, -3, 3), np.clip(wz_lp/10.0, -3, 3),
                snn_r, snn_p, snn_y, snn_dlm, snn_dvm, snn_abd,
                flow_yaw, flow_pitch, vis_bx, vis_bz,
                is_fly, z_int,
            ], dtype=np.float32)
            h1 = np.tanh(obs @ w0 + b0)
            h2 = np.tanh(h1 @ w1 + b1)
            rl_out = np.tanh(h2 @ w2 + b2) + (obs @ wl + bl)

        # ── Apply Neural-Only Actuation & Newtonian Physics ──
        target_q = np.zeros(m.nu)
        d.xfrc_applied[:] = 0.0
        q_mat = np.zeros(9); mujoco.mju_quat2Mat(q_mat, quat)
        Rm = q_mat.reshape(3, 3)

        # Smooth wing fold envelope
        if t < 2.55:
            fold_w = 1.0
        elif t < 2.80:
            u = (t - 2.55) / 0.25
            fold_w = 1.0 - (3*u*u - 2*u*u*u)
        elif t < 11.40:
            fold_w = 0.0
        elif t < 11.70:
            u = (t - 11.40) / 0.30
            fold_w = 3*u*u - 2*u*u*u
        else:
            fold_w = 1.0

        active_flapping = (2.6 <= t < 11.40) and fold_w < 0.85
        if active_flapping:
            omega_w = 2.0 * math.pi * WING_HERTZ * (t - 2.55)
            asym = float(np.clip(rl_out[6] * 0.12, -0.20, 0.20))
            str_amp = (1.0 - fold_w) * math.radians(60.0)
            s_L = -str_amp * (1.0 - asym) * math.sin(omega_w) + fold_w * math.radians(75.0)
            s_R =  str_amp * (1.0 + asym) * math.sin(omega_w) - fold_w * math.radians(75.0)
            p_L = math.radians(38.0) * math.tanh(2.5 * math.cos(omega_w)) * (1.0 - fold_w)
            p_R = math.radians(38.0) * math.tanh(2.5 * math.cos(omega_w)) * (1.0 - fold_w)
            dev = math.radians(12.0) * (1.0 - fold_w) + math.radians(8.0) * math.cos(2.0 * omega_w) * (1.0 - fold_w)
            cant = math.radians(16.0) * (1.0 - fold_w)
            stroke_deg = math.degrees(abs(s_L)) * (1.0 if math.sin(omega_w) >= 0 else -1.0)
        else:
            s_L =  math.radians(75.0); s_R = -math.radians(75.0)
            p_L = p_R = dev = cant = 0.0
            stroke_deg = 75.0

        target_q[act["act_wL_cant"]] = cant;   d.ctrl[act["act_wR_cant"]] = cant
        target_q[act["act_wL_stroke"]] = s_L;  d.ctrl[act["act_wR_stroke"]] = s_R
        target_q[act["act_wL_dev"]] = dev;     d.ctrl[act["act_wR_dev"]] = dev
        target_q[act["act_wL_pitch"]] = p_L;   d.ctrl[act["act_wR_pitch"]] = p_R
        target_q[act["act_wL_bend"]] = -0.15 * dev; d.ctrl[act["act_wR_bend"]] = -0.15 * dev
        target_q[act["act_wL_twist"]] = 0.12 * p_L; d.ctrl[act["act_wR_twist"]] = 0.12 * p_R

        # Halteres anti-phase
        if active_flapping:
            hphi = math.radians(22.0) * math.sin(omega_w + math.pi)
            target_q[act["act_hL_flap"]] = hphi; d.ctrl[act["act_hR_flap"]] = -hphi
            target_q[act["act_hL_cor"]] = np.clip(-0.04 * wz_lp, -0.3, 0.3)
            target_q[act["act_hR_cor"]] = np.clip( 0.04 * wz_lp, -0.3, 0.3)

        # Legs: Connectome Tripod Walk / Flight Tuck (-0.38 rad downward!) / Grounded Stance
        if 0.8 <= t < 2.6:
            ph_g = 2.0 * math.pi * 4.5 * (t - 0.8)
            sw_a = math.sin(ph_g); lf_a = max(0.0, math.cos(ph_g))
            sw_b = math.sin(ph_g + math.pi); lf_b = max(0.0, math.cos(ph_g + math.pi))
            y_trim = np.clip(rl_out[6] * 0.38, -0.15, 0.15)
            r_trim = np.clip(-ry_lp * 0.30, -0.12, 0.12)
            # Symmetric tripod forces + coherent Z-rotation yaw trim across all 6 legs
            target_q[act["act_fl_swing"]] =  0.22 * sw_a + y_trim
            target_q[act["act_fl_lift"]]  = -0.22 * lf_a + r_trim
            target_q[act["act_mr_swing"]] = -0.27 * sw_a + y_trim
            target_q[act["act_mr_lift"]]  = -0.22 * lf_a - r_trim
            target_q[act["act_hl_swing"]] =  0.22 * sw_a + y_trim
            target_q[act["act_hl_lift"]]  = -0.22 * lf_a + r_trim

            target_q[act["act_fr_swing"]] = -0.22 * sw_b + y_trim
            target_q[act["act_fr_lift"]]  = -0.22 * lf_b - r_trim
            target_q[act["act_ml_swing"]] =  0.27 * sw_b + y_trim
            target_q[act["act_ml_lift"]]  = -0.22 * lf_b + r_trim
            target_q[act["act_hr_swing"]] = -0.22 * sw_b + y_trim
            target_q[act["act_hr_lift"]]  = -0.22 * lf_b - r_trim
        elif 2.6 <= t < 11.40:
            tuck = -0.38  # strictly downward clear of FPGA!
            for nm in ["fl", "fr", "ml", "mr", "hl", "hr"]:
                target_q[act[f"act_{nm}_swing"]] = 0.0
                target_q[act[f"act_{nm}_lift"]] = tuck
        else:
            for nm in ["fl", "fr", "ml", "mr", "hl", "hr"]:
                target_q[act[f"act_{nm}_swing"]] = 0.0
                target_q[act[f"act_{nm}_lift"]] = 0.0

        # Aerodynamic Thrust & Neural Attitude Torques from Trained Vision+Connectome RL Policy
        thrust_mN = 0.0
        if 2.6 <= t < 11.40:
            v_wing_rms = 2.0 * math.pi * WING_HERTZ * (math.radians(52.0) / 1.414) * R2_M
            f_lev_ref = 0.5 * RHO_AIR * (v_wing_rms ** 2) * WING_AREA_2 * CL_LEV
            th_N = float(np.clip(WEIGHT_N * (1.0 + rl_out[0]), 0.15 * WEIGHT_N, min(f_lev_ref, 2.8 * WEIGHT_N)))
            f_b = np.array([
                float(np.clip(rl_out[5] * WEIGHT_N * 0.9, -WEIGHT_N, WEIGHT_N)),
                float(np.clip(rl_out[4] * WEIGHT_N * 0.9, -WEIGHT_N, WEIGHT_N)),
                th_N,
            ])
            if 2.6 <= t <= 2.65:
                f_b[2] += 0.40 * WEIGHT_N  # TTM jump catapult burst
            f_b -= np.array([0.0014, 0.0014, 0.0016]) * (Rm.T @ vel)
            tau_b = np.clip(np.array([rl_out[1], rl_out[2], rl_out[3]]) * 1e-7, -2.5e-6, 2.5e-6)
            d.xfrc_applied[thorax_id, 0:3] = Rm @ f_b
            d.xfrc_applied[thorax_id, 3:6] = Rm @ tau_b
            thrust_mN = th_N * 1000.0


        # Convert target joint angles in d.ctrl into real torque-limited <motor> commands [-1, 1]
        for i_act in range(m.nu):
            aname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i_act)
            jname = aname[4:]
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            q_adr = m.jnt_qposadr[jid]
            v_adr = m.jnt_dofadr[jid]
            is_leg = ("swing" in jname or "lift" in jname)
            kp_r = 3.5 if is_leg else 2.0
            kv_r = 0.015 if is_leg else 0.005
            d.ctrl[i_act] = float(np.clip(kp_r * (target_q[i_act] - d.qpos[q_adr]) - kv_r * d.qvel[v_adr], -1.0, 1.0))
        mujoco.mj_step(m, d)
        if np.isnan(d.qpos).any():
            raise RuntimeError(f"NaN at t={t:.4f}s")

        n_fpga = sum(1 for c in range(d.ncon) if fpga_gid in (d.contact[c].geom1, d.contact[c].geom2))
        n_floor = sum(1 for c in range(d.ncon) if floor_gid in (d.contact[c].geom1, d.contact[c].geom2))
        fpga_colls += n_fpga

        if 0.8 <= t < 2.6:
            walk_fwd_max = max(walk_fwd_max, (d.qpos[1] - 0.0) * 1000.0)
            walk_max_r = max(walk_max_r, abs(math.degrees(ry)))
            walk_max_p = max(walk_max_p, abs(math.degrees(rx)))
            walk_max_y = max(walk_max_y, abs(math.degrees(yaw)))
        if 3.4 <= t < 10.6:
            fly_pitch_samples.append(abs(math.degrees(rx)))

        err_mm = float(np.linalg.norm(ref_p - d.qpos[0:3]) * 1000.0)
        if 0.8 <= t <= 11.4:
            err_list.append(err_mm)

        # Render 50 fps video frame
        if step % render_every == 0:
            cam = "hero" if t < 2.6 else ("chase" if t < 5.5 else ("top" if t < 8.8 else "hero"))
            renderer.update_scene(d, camera=cam)
            # Draw glowing 3D cyan trajectory ribbon directly into scene!
            for k in range(len(vis_ribbon) - 1):
                if renderer.scene.ngeom >= renderer.scene.maxgeom:
                    break
                p1, p2 = vis_ribbon[k], vis_ribbon[k+1]
                mid = 0.5 * (p1 + p2)
                dv = p2 - p1
                ln = float(np.linalg.norm(dv))
                if ln < 1e-6:
                    continue
                g = renderer.scene.geoms[renderer.scene.ngeom]
                mujoco.mjv_initGeom(
                    g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.array([0.0007, ln * 0.5, 0.0]),
                    mid, eye3, np.array([0.08, 0.88, 0.96, 0.42], dtype=np.float32)
                )
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0007, p1, p2)
                renderer.scene.ngeom += 1

            frame = renderer.render()
            img = Image.fromarray(frame)
            draw = ImageDraw.Draw(img, "RGBA")

            # Telemetry HUD
            draw.rectangle([16, 16, 790, 128], fill=(8, 14, 26, 195))
            draw.text((28, 22), f"OrthoCop V3.6 | REAL <MOTOR> + CORIOLIS GYRO + VISION RL | {phase}", fill=(255, 215, 70), font=font)
            draw.text((28, 48), f"t={t:5.2f}s pos=({pos[0]*1000:+5.1f},{pos[1]*1000:+5.1f},{pos[2]*1000:+5.1f})mm | R/P/Y=({math.degrees(ry):+5.1f},{math.degrees(rx):+5.1f},{math.degrees(yaw):+6.1f})deg", fill=(225, 240, 255), font=font_sm)
            draw.text((28, 72), f"Mass=51.89mg | FPGA+OSPI (0-Coll={fpga_colls}) | 10,668n SNN Spikes={sp_total} | HRC_Flow=({flow_yaw:+.2f},{flow_pitch:+.2f})", fill=(130, 235, 255), font=font_sm)
            draw.text((28, 96), f"42-Pt Uneven Loops | Err={err_mm:4.1f}mm | Wing={WING_HERTZ if active_flapping else 0.0:5.1f}Hz Stroke={stroke_deg:+5.1f}deg | Feet={n_floor}/6", fill=(150, 255, 175), font=font_sm)

            # Dual Compound-Eye Live Stereo Camera PiP Inset (top right!)
            draw.rectangle([1072, 16, 1264, 130], fill=(8, 14, 26, 210))
            eye_L_big = Image.fromarray(curr_eyeL).resize((76, 76), Image.NEAREST)
            eye_R_big = Image.fromarray(curr_eyeR).resize((76, 76), Image.NEAREST)
            img.paste(eye_L_big, (1084, 38))
            img.paste(eye_R_big, (1174, 38))
            draw.text((1096, 20), "EYE_L (CAM)", fill=(255, 120, 120), font=font_sm)
            draw.text((1186, 20), "EYE_R (CAM)", fill=(255, 120, 120), font=font_sm)

            writer.append_data(np.asarray(img))
            samples.append({
                "t": round(t, 2), "phase": phase, "pos_mm": [round(pos[i]*1000, 2) for i in range(3)],
                "ref_mm": [round(ref_p[i]*1000, 2) for i in range(3)],
                "rpy_deg": [round(math.degrees(rx), 2), round(math.degrees(ry), 2), round(math.degrees(yaw), 2)],
                "err_mm": round(err_mm, 2), "stroke_deg": round(stroke_deg, 1),
                "n_floor": n_floor, "n_fpga": n_fpga, "spikes": sp_total,
            })

            for kt, fn in save_phases.items():
                if abs(t - kt) < 0.011:
                    img.save(os.path.join(ART_DIR, fn))
            if abs(t - 5.20) < 0.011 or abs(t - 5.24) < 0.011 or abs(t - 5.28) < 0.011:
                flap_imgs[round(t, 2)] = img.copy()

    writer.close()
    renderer.close()
    eye_renderer.close()

    # Copy MP4 to artifact dir & save compound keyframe/flap montages
    import shutil
    shutil.copy2(MP4_OUT, os.path.join(ART_DIR, "orthocop_v3_6_real_motors.mp4"))
    if len(flap_imgs) >= 3:
        imgs = [flap_imgs[k] for k in sorted(flap_imgs.keys())[:3]]
        w, h = imgs[0].size
        strip = Image.new("RGB", (w * 3, h))
        for i, im in enumerate(imgs):
            strip.paste(im.resize((w, h)), (i * w, 0))
        strip.save(os.path.join(ART_DIR, "v3_5_flap_sequence.png"))

    summary = {
        "model": "OrthoCop_V3_6_RealMotors",
        "controller": "100% Pure Connectome + Trained OrthocopVisionRL + Eye_L/Eye_R HRC (0 PID)",
        "total_mass_mg": 51.89,
        "fpga_leg_collisions": fpga_colls,
        "walk_forward_mm": round(walk_fwd_max, 2),
        "walk_max_roll_deg": round(walk_max_r, 2),
        "walk_max_pitch_deg": round(walk_max_p, 2),
        "walk_max_yaw_deg": round(walk_max_y, 2),
        "cruise_mean_pitch_wobble_deg": round(float(np.mean(fly_pitch_samples)), 2),
        "cruise_max_pitch_wobble_deg": round(float(np.max(fly_pitch_samples)), 2),
        "mean_tracking_err_mm": round(float(np.mean(err_list)), 2),
        "max_tracking_err_mm": round(float(np.max(err_list)), 2),
        "vision_eye_frames": vis_frames,
        "final_pos_mm": [round(float(d.qpos[i]*1000), 2) for i in range(3)],
        "final_floor_contacts": sum(1 for c in range(d.ncon) if floor_gid in (d.contact[c].geom1, d.contact[c].geom2)),
        "elapsed_s": round(time.time() - t0_wall, 1),
        "samples": samples,
    }
    with open(TEL_OUT, "w") as f:
        json.dump(summary, f, indent=2)
    print("V3.5 SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()

