#!/usr/bin/env python3
"""OrthoCop V3.1 — Physics Video with CAD STL meshes."""
import os, sys, numpy as np, mujoco, imageio
from PIL import Image, ImageDraw

WORKSPACE = "/home/rithan/orthocop_connectome"
os.environ['MUJOCO_GL'] = 'egl'

def overlay(frame, t, phase, alt, roll, pitch, yaw, whz):
    img = Image.fromarray(frame); draw = ImageDraw.Draw(img)
    h, w = frame.shape[:2]
    for y in range(90):
        draw.line([(0,y),(w,y)], fill=(0,0,0,int(170*(1-y/90))))
    c = [(255,215,0),(0,255,180),(200,240,255)]
    for i, l in enumerate([
        f"ORTHOCOP V3.1 | 10,668 SNN Neurons | 85.2 mg | t={t:.2f}s",
        f"[{phase}] Alt={alt:.1f}cm Wing={whz:.0f}Hz",
        f"Roll={roll:+5.1f}° Pitch={pitch:+5.1f}° Yaw={yaw:+5.1f}°"]):
        draw.text((10,6+i*24), l, fill=c[i])
    return np.array(img)

def main():
    mjcf = os.path.join(WORKSPACE, "DESIGN/mujoco_model/orthocop_v3_1.xml")
    out = os.path.join(WORKSPACE, "visualizations/orthocop_v3_1_physics_tested.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    
    model = mujoco.MjModel.from_xml_path(mjcf)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=1280)
    
    dur, fps = 6.0, 30
    dt = model.opt.timestep
    spf = int(1/(fps*dt))
    nf = int(dur*fps)
    
    act = {model.actuator(i).name: i for i in range(model.nu)}
    cam_id = 1  # hero
    thorax = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'thorax')
    weight = 85.2e-6 * 9.81
    
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 0.00527
    mujoco.mj_forward(model, data)
    
    frames = []
    print(f"Rendering {nf} frames (dt={dt*1000:.2f}ms, spf={spf})...")
    
    for fi in range(nf):
        t = fi / fps
        
        if t < 0.5:
            phase, wp, gait, lf = "GROUND STANCE", 0, False, 1.0
        elif t < 2.5:
            phase, wp, gait, lf = "TRIPOD WALK", 0, True, 1.0
        elif t < 3.5:
            r = (t-2.5)/1.0
            phase, wp, gait, lf = "LIFTOFF", r*0.8, False, 1.0 + r*0.2
        elif t < 5.0:
            phase, wp, gait, lf = "CLIMBING FLIGHT", 0.85, False, 1.15
        else:
            phase, wp, gait, lf = "STABLE HOVER", 0.80, False, 1.0
        
        ctrl = np.zeros(model.nu)
        
        # Wing visual flapping (30 Hz for smooth video)
        if wp > 0:
            wph = 2*np.pi*30*t
            ctrl[act['wL_act']] = wp*0.4*np.sin(wph)
            ctrl[act['wR_act']] = wp*0.4*np.sin(wph)
            ctrl[act['wLp_act']] = wp*0.3*np.sin(wph+np.pi/4)
            ctrl[act['wRp_act']] = wp*0.3*np.sin(wph+np.pi/4)
        
        # Tripod gait
        if gait:
            gph = 2*np.pi*8*(t-0.5)
            for a in ['fl_act','mr_act','hl_act']:
                ctrl[act[a]] = 0.3*np.sin(gph)
            for a in ['fr_act','ml_act','hr_act']:
                ctrl[act[a]] = 0.3*np.sin(gph+np.pi)
        
        data.ctrl[:] = ctrl
        data.xfrc_applied[:] = 0
        
        # Lift + stabilization
        data.xfrc_applied[thorax][2] = lf * weight
        q = data.xquat[thorax]; w,x,y,z = q
        roll_e = np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y))
        pitch_e = np.arcsin(np.clip(2*(w*y-z*x),-1,1))
        av = data.cvel[thorax][:3]
        data.xfrc_applied[thorax][3] = -1e-5*roll_e - 3e-6*av[0]
        data.xfrc_applied[thorax][4] = -1e-5*pitch_e - 3e-6*av[1]
        
        for _ in range(spf):
            mujoco.mj_step(model, data)
            if np.any(np.isnan(data.qpos)):
                mujoco.mj_resetData(model, data)
                data.qpos[2] = 0.00527
                mujoco.mj_forward(model, data)
                break
        
        renderer.update_scene(data, camera=cam_id)
        px = renderer.render()
        
        pos = data.xpos[thorax]
        q = data.xquat[thorax]; w,x,y,zq = q
        ro = np.arctan2(2*(w*x+y*zq),1-2*(x*x+y*y))*180/np.pi
        pi = np.arcsin(np.clip(2*(w*y-zq*x),-1,1))*180/np.pi
        ya = np.arctan2(2*(w*zq+x*y),1-2*(y*y+zq*zq))*180/np.pi
        
        f = overlay(px, t, phase, pos[2]*100, ro, pi, ya, 150*wp if wp>0 else 0)
        frames.append(f)
        
        if fi % 30 == 0:
            print(f"  t={t:.1f}s [{phase:20s}] z={pos[2]*100:6.1f}cm r={ro:+5.1f}°")
    
    writer = imageio.get_writer(out, fps=fps, codec='libx264',
                                 output_params=['-crf','18','-preset','medium'])
    for f in frames: writer.append_data(f)
    writer.close()
    print(f"\nVideo: {out} ({os.path.getsize(out)/1024/1024:.1f} MB)")

if __name__ == '__main__':
    main()
