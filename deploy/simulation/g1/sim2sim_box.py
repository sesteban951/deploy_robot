"""Headless sim2sim of the G1 box lift: the deploy BoxLift on the deploy box scene (simulation.py's PD at --sim-hz, policy at 50 Hz, a gantry band), no ROS."""

import argparse
import os
import subprocess
import sys

if "--video" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
import yaml

ROOT_DIR = os.getenv("DEPLOY_ROOT_DIR")
sys.path.append(ROOT_DIR)
from utils.box_lift import BoxLift, qapply, qconj, qmul  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="g1_29dof_box")
    p.add_argument("--policy", help="ONNX path (default: the config's)")
    p.add_argument("--mass", type=float, help="box mass [kg] (default: the scene's 2 kg)")
    p.add_argument("--hold", type=float, default=2.0, help="[s] at the clip's last frame before the release")
    p.add_argument("--stand", type=float, default=3.0, help="[s] after the release, or after an abort")
    p.add_argument("--box-shift", nargs=3, type=float, default=(0.0, 0.0, 0.0), metavar=("DX", "DY", "YAW_DEG"), help="resting box and stool moved (world frame, robot faces +x)")
    p.add_argument("--drop", nargs=2, type=float, metavar=("T0", "DUR"), help="box mocap lost from clip time T0 [s] for DUR [s]")
    p.add_argument("--lag", type=int, default=0, help="mocap latency [control steps]")
    p.add_argument("--knock", type=float, help="clip time [s] at which the box is teleported 2.5 m away")
    p.add_argument("--band-off", type=float, default=1.0, help="[s] into the policy stand when the gantry band lets go")
    p.add_argument("--stand-s", type=float, default=2.0, help="[s] the policy stands before 'track'")
    p.add_argument("--sim-hz", type=int, default=500)
    p.add_argument("--video", help="mp4 path (EGL, 25 fps)")
    p.add_argument("--log", help="npz path for the per-step log")
    a = p.parse_args()

    with open(f"{ROOT_DIR}/deploy/configs/g1/{a.config}.yaml") as f:
        c = yaml.safe_load(f)
    core = BoxLift(a.policy or f"{ROOT_DIR}/policy/g1/{c['policy_path']}", f"{ROOT_DIR}/models/{c['fk_xml_path']}")
    kp, kd = np.array(c["Kp"]), np.array(c["Kd"])
    m = mujoco.MjModel.from_xml_path(f"{ROOT_DIR}/models/{c['xml_path']}")
    m.opt.timestep = 1.0 / a.sim_hz
    d = mujoco.MjData(m)
    box_b, nj = m.body("box").id, len(core.joint_names)
    box_q, box_v = m.jnt_qposadr[m.body_jntadr[box_b]], m.jnt_dofadr[m.body_jntadr[box_b]]
    if a.mass is not None:
        m.body_inertia[box_b] *= a.mass / m.body_mass[box_b]
        m.body_mass[box_b] = a.mass
    dx, dy, dyaw = a.box_shift
    rz = np.array([np.cos(np.radians(dyaw) / 2), 0.0, 0.0, np.sin(np.radians(dyaw) / 2)])
    stool = m.geom("stool").id
    m.geom_pos[stool, :2] += (dx, dy)
    m.geom_quat[stool] = qmul(rz, m.geom_quat[stool])
    d.qpos[:7], d.qpos[7:7 + nj] = c["home_base_pos"], c["home_joint_pos"]
    d.qpos[box_q:box_q + 2] += (dx, dy)
    d.qpos[box_q + 3:box_q + 7] = qmul(rz, d.qpos[box_q + 3:box_q + 7])
    mujoco.mj_forward(m, d)
    plates = {m.geom("left_plate_collision").id, m.geom("right_plate_collision").id}
    box_g = m.geom("box").id
    sub = round(c["control_dt"] * a.sim_hz)
    q_des = np.array(c["home_joint_pos"])
    hist = []

    renderer = video = None
    if a.video:
        renderer = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type, cam.trackbodyid, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, 1, 2.6, 150, -15
        video = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x480", "-r", "25",
                                  "-i", "-", "-pix_fmt", "yuv420p", a.video], stdin=subprocess.PIPE)

    band = {"on": True, "anchor": d.xpos[1].copy()}

    def physics(n_ticks):
        for _ in range(n_ticks * sub):
            on = band["on"]
            d.xfrc_applied[1, :3] = 2000.0 * (band["anchor"] - d.xpos[1]) - 200.0 * d.cvel[1, 3:] if on else 0.0
            d.xfrc_applied[1, 3:] = 1000.0 * np.cross(d.xmat[1].reshape(3, 3)[:, 2], (0.0, 0.0, 1.0)) - 50.0 * d.cvel[1, :3] if on else 0.0
            d.ctrl[:] = kp * (q_des - d.qpos[7:7 + nj]) - kd * d.qvel[6:6 + nj]
            mujoco.mj_step(m, d)
            if video is not None and round(d.time * a.sim_hz) % (a.sim_hz // 25) == 0:
                renderer.update_scene(d, cam)
                video.stdin.write(renderer.render().tobytes())

    def sensors():
        return (d.qpos[7:7 + nj].copy(), d.qvel[6:6 + nj].copy(), d.sensor("torso_imu_quat_sensor").data.copy(),
                d.sensor("pelvis_imu_gyro_sensor").data.copy())

    def mocap():
        return (d.xpos[1].copy(), d.xquat[1].copy()), (d.xpos[box_b].copy(), d.xquat[box_b].copy())

    def plate_contacts():
        return sum(1 for i in range(d.ncon) if {d.contact[i].geom1, d.contact[i].geom2} & plates and box_g in (d.contact[i].geom1, d.contact[i].geom2))

    # [home] on the gantry band: PD on home (the clip's first frame); [control]: the policy stands, the band lets go after --band-off
    q_des = np.array(c["home_joint_pos"])
    for k in range(round(c["home_pos_duration"] / c["control_dt"])):
        physics(1)
    core.stand(*[sensors()[i] for i in (0, 2)])
    for k in range(round(max(a.stand_s, a.band_off) / c["control_dt"])):
        band["on"] = k < round(a.band_off / c["control_dt"])
        q, dq, tq, gyro = sensors()
        q_des = core.step(q, dq, tq, gyro, *mocap())
        physics(1)
    band["on"] = False
    q, dq, tq, gyro = sensors()
    print(f"stand: pelvis z {d.xpos[1][2]:.3f} m, joint RMS error to frame 0 {np.degrees(np.sqrt(np.mean((q - core.stand_joint_pos) ** 2))):.1f} deg")
    gate = core.gate(q, tq, *mocap())
    print(f"gate after the stand: box {100 * gate[0]:.1f} cm / {np.degrees(gate[1]):.1f} deg off -> {'OK' if gate[2] else 'FAIL (training would abort, the robot refuses)'}")

    # [track]: the clip, the hold, the release (box taken 0.2 s later), the stand-up
    core.start()
    lagged, end_k, taken_at, ab_at = [], None, None, None
    for k in range(100000):
        q, dq, tq, gyro = sensors()
        lagged.append(mocap())
        pel, box = lagged[max(0, len(lagged) - 1 - a.lag)]
        tc = core.t * c["control_dt"]
        if a.drop and core.abort_s is None and a.drop[0] <= tc + c["control_dt"] < a.drop[0] + a.drop[1]:
            box = None
        if a.knock is not None and core.abort_s is None and abs(tc - a.knock) < 1e-6:
            d.qpos[box_q:box_q + 3] = d.qpos[:3] + (2.5, 0.0, 0.0)
            d.qpos[box_q + 2] = m.geom_size[box_g, 2]
            d.qvel[box_v:box_v + 6] = 0.0
        q_des = core.step(q, dq, tq, gyro, pel, box)
        if core.abort_s == 0:
            ab_at = k
            print(f"step {k}: {'released' if core.released else 'ABORT (' + str(core.abort_cause) + ')'} at frame {core.t}")
        if core.t == core.T - 1 and core.abort_s is None and end_k is None:
            end_k = k
            box_end = d.xpos[box_b].copy()
        if end_k is not None and core.abort_s is None and k - end_k >= round(a.hold / c["control_dt"]):
            core.release()
        if core.released and taken_at is None and core.abort_s * c["control_dt"] >= 0.2:
            taken_at = k
            d.qpos[box_q:box_q + 3] = d.qpos[:3] + (2.5, 0.0, 0.0)
            d.qpos[box_q + 2] = m.geom_size[box_g, 2]
            d.qvel[box_v:box_v + 6] = 0.0
        hist.append(dict(k=k, t=core.t, s=-1 if core.abort_s is None else core.abort_s, pelvis=d.xpos[1].copy(), box=d.xpos[box_b].copy(),
                         box_b=qapply(qconj(d.xquat[1]), d.xpos[box_b] - d.xpos[1]),
                         contacts=plate_contacts(), valid=core.last["valid"], est=core.last["est_pos"].copy(), q=q, ref=core.last["obs"][:nj].copy()))
        physics(1)
        if ab_at is not None and k - ab_at >= round(a.stand / c["control_dt"]):
            break
        if d.xpos[1][2] < 0.3:
            print(f"step {k}: FELL (pelvis z {d.xpos[1][2]:.2f})")
            break
    if video is not None:
        video.stdin.close()
        video.wait()

    # summary
    pz = np.array([h["pelvis"][2] for h in hist])
    clip = [h for h in hist if h["s"] < 0]
    jerr = np.sqrt(np.mean([(h["q"] - h["ref"]) ** 2 for h in clip]))
    print(f"steps {len(hist)}, min pelvis z {pz.min():.3f} m, joint RMS error to the reference over the clip {np.degrees(jerr):.1f} deg")
    if end_k is not None:
        hold = [h for h in hist if end_k <= h["k"] < (ab_at if ab_at is not None else 10 ** 9)]
        print(f"clip end: box z {box_end[2]:.3f} m (plan {core.ref(core.T - 1, core.T - 1)['box_pos_w'][2]:.3f}), "
              f"over the {len(hold) * c['control_dt']:.1f} s hold: box z min {min(h['box'][2] for h in hold):.3f} m, "
              f"plate contacts min {min(h['contacts'] for h in hold)}")
    print(f"max box estimate position error (pelvis frame, before any abort): "
          f"{max((np.linalg.norm(h['est'] - h['box_b']) for h in hist if h['s'] < 0), default=0):.3f} m")
    print(f"end: pelvis z {pz[-1]:.3f} m, joint RMS error to the stand {np.degrees(np.sqrt(np.mean((hist[-1]['q'] - core.stand_joint_pos) ** 2))):.1f} deg")
    if a.log:
        np.savez(a.log, **{key: np.array([h[key] for h in hist]) for key in hist[0]})


if __name__ == "__main__":
    main()
