"""G1 box lift on the robot: the box ONNX's observation, box estimator, start gate and release (numpy port of mjlab g1_box)."""

import mujoco
import numpy as np
import onnx
import onnxruntime as ort

OBS_NAMES = ("command,motion_anchor_ori_b,base_ang_vel,joint_pos,joint_vel,actions,box_pose_b,"
             "plates_pos_box,box_ref_pose_b,box_ref_lin_vel_b,motion_phase,box_valid,abort")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
BOX_FLIPS = np.eye(4)  # a box's symmetries (wxyz): identity, 180 deg about x, y, z


def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], -1)


def qconj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def qapply(q, v):
    u, w = q[..., 1:], q[..., :1]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def frame_sub(p0, q0, p1, q1):
    """Pose 1 expressed in frame 0."""
    qi = qconj(q0)
    return qapply(qi, p1 - p0), qmul(qi, q1)


def frame_mul(p0, q0, p1, q1):
    """Pose 1 (given in frame 0) expressed in frame 0's parent."""
    return p0 + qapply(q0, p1), qmul(q0, q1)


def yaw_quat(q):
    w, x, y, z = q
    a = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([np.cos(0.5 * a), 0.0, 0.0, np.sin(0.5 * a)])


def angle(q):
    return 2.0 * np.arctan2(np.linalg.norm(q[1:]), abs(q[0]))


def rot6(q):
    """The rotation matrix's first two columns, row-major (mjlab matrix_from_quat(q)[..., :2])."""
    return np.stack([qapply(q, np.array([1.0, 0.0, 0.0])), qapply(q, np.array([0.0, 1.0, 0.0]))], -1).reshape(6)


def pose9(p, q):
    return np.concatenate([p, rot6(q)])


class BoxEstimator:
    """mjlab estimator.py for one robot: the measured box while valid, else the last estimate held rigid in the feet (box at rest) or the left wrist (carried)."""

    def __init__(self, dt):
        self.dt = dt
        self.reset(np.zeros(3), IDENTITY.copy())

    def reset(self, pos, quat):
        self.pos, self.quat = pos, quat
        self.prev = None
        self.fresh = True
        self.lost_s = 0.0

    def step(self, pos, quat, valid, rest_pos, rest_quat, wrist_pos, wrist_quat, carried):
        fp = np.concatenate([rest_pos, wrist_pos[None]])
        fq = np.concatenate([rest_quat, wrist_quat[None]])
        pp, pq = (fp, fq) if self.fresh or self.prev is None else self.prev
        hp, hq = frame_mul(fp, fq, *frame_sub(pp, pq, self.pos[None], self.quat[None]))
        rq = hq[:-1] * np.where((hq[:-1] * hq[:1]).sum(-1, keepdims=True) < 0.0, -1.0, 1.0)
        hold_p, hold_q = (hp[-1], hq[-1]) if carried else (hp[:-1].mean(0), rq.mean(0))
        self.pos, self.quat = (pos, quat) if valid else (hold_p, hold_q)
        self.quat = self.quat / np.linalg.norm(self.quat)
        self.lost_s = 0.0 if valid else self.lost_s + self.dt
        self.prev = (fp, fq)
        self.fresh = False
        return self.pos, self.quat, self.lost_s


class BoxLift:
    """The box policy for one robot: reference rows from the ONNX, FK in the pelvis frame, the estimator, and the 184-dim actor observation."""

    def __init__(self, onnx_path, fk_xml_path, pelvis_offset=None, box_offset=None, dt=0.02):
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.obs_size = self.sess.get_inputs()[0].shape[1]
        md = {p.key: p.value for p in onnx.load(onnx_path).metadata_props}
        vec = lambda k: np.array([float(x) for x in md[k].split(",")])  # noqa: E731
        assert md["observation_names"] == OBS_NAMES, f"unexpected observations: {md['observation_names']}"
        assert md["box_obs_body"] == "pelvis", f"box observed from {md['box_obs_body']}, this code assumes the pelvis"
        assert [i.name for i in self.sess.get_inputs()] == ["obs", "ref_idx", "time_step"], "not a box-lift ONNX"
        self.metadata = md
        self.joint_names = md["joint_names"].split(",")
        self.kp, self.kd = vec("joint_stiffness"), vec("joint_damping")
        self.default_joint_pos, self.action_scale = vec("default_joint_pos"), vec("action_scale")
        self.T, self.S = int(float(md["time_step_total"])), int(float(md["abort_steps"]))
        self.gate_pos, self.gate_rot = float(md["gate_pos"]), float(md["gate_rot"])
        self.hold_time_s = float(md["hold_time_s"])
        dap = md.get("drop_abort_pos", "none")
        self.drop_abort_pos = None if dap == "none" else float(dap)
        self.abort_enabled = bool(float(md["abort_enabled"])) if "abort_enabled" in md else "drop_abort_pos" in md
        self.plate_pos = vec("plate_pos")
        names = md["body_names"].split(",")
        self.i_pelvis, self.i_torso = names.index("pelvis"), names.index(md["anchor_body_name"])
        self.i_feet = [names.index(n) for n in md["foot_body_names"].split(",")]

        # FK with the pelvis at the origin: every pose below is in the robot's pelvis frame
        self.m = mujoco.MjModel.from_xml_path(fk_xml_path)
        self.d = mujoco.MjData(self.m)
        assert self.m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
        fk_joints = [self.m.joint(j).name for j in range(1, 1 + len(self.joint_names))]
        assert fk_joints == self.joint_names, f"FK joint order {fk_joints} != policy {self.joint_names}"
        self.b_torso = self.m.body(md["anchor_body_name"]).id
        self.b_feet = [self.m.body(n).id for n in md["foot_body_names"].split(",")]
        self.b_wrists = [self.m.body(n).id for n in md["wrist_body_names"].split(",")]
        self.b_motion = [self.m.body(n).id for n in names]

        # mocap rigid body -> link frame (pos, wxyz quat), from the calibration
        off = lambda o: (np.zeros(3), IDENTITY.copy()) if o is None else (np.array(o[:3], float), np.array(o[3:], float))  # noqa: E731
        self.pelvis_offset, self.box_offset = off(pelvis_offset), off(box_offset)

        self.est = BoxEstimator(dt)
        self.ref0 = self.ref(0, 0)
        self.stand_joint_pos = self.ref0["joint_pos"]
        self.stand_from = None
        self.start()

    def stand(self, q, torso_quat):
        """Stand before a run, as training's start-gate abort (frame 1): joints and tilt smoothstep from the current pose to frame 0's over S steps."""
        self.start()
        self.t = 1
        q, tq_w = np.asarray(q, float), np.asarray(torso_quat, float)
        _, Q = self.fk(q)
        pw = qmul(tq_w, qconj(Q[self.b_torso]))
        root0 = self.ref0["body_quat_w"][self.i_pelvis]
        root = qmul(yaw_quat(root0), qmul(qconj(yaw_quat(pw)), pw))  # the robot's tilt under frame 0's heading
        self.stand_from = (q, root if root @ root0 >= 0.0 else -root)
        self.abort_s = -1

    def _stand_ref(self, s):
        """Reference row s of the stand blend (s = S: frame 0 held)."""
        def row(s):
            a = min(s, self.S) / self.S
            a = a * a * (3.0 - 2.0 * a)
            q0, r0 = self.stand_from
            root = (1.0 - a) * r0 + a * self.ref0["body_quat_w"][self.i_pelvis]
            self.d.qpos[:3], self.d.qpos[3:7] = self.ref0["body_pos_w"][self.i_pelvis], root / np.linalg.norm(root)
            self.d.qpos[7:7 + len(q0)] = jp = (1.0 - a) * q0 + a * self.stand_joint_pos
            mujoco.mj_kinematics(self.m, self.d)
            return jp, self.d.xpos[self.b_motion].copy(), self.d.xquat[self.b_motion].copy()
        jp, pos, quat = row(s)
        ref = dict(self.ref0, joint_pos=jp, joint_vel=(row(s + 1)[0] - jp) / self.est.dt, body_pos_w=pos, body_quat_w=quat,
                   box_lin_vel_w=np.zeros(3))
        return ref

    def start(self):
        """A run from the clip's start with the robot standing at frame 0: the first step is frame 1, as after a training reset."""
        self.stand_from = None
        self.t, self.abort_s, self.release_req = 0, None, False
        self.box_flip = None
        self.released, self.abort_cause, self.first = False, None, True
        self.action = np.zeros(len(self.joint_names))
        self.init_quat = None
        self.est.reset(np.zeros(3), IDENTITY.copy())
        self.last = {}

    def release(self):
        """Stand up from the hold at the next step; ignored before the clip's last frame (training never releases earlier)."""
        self.release_req = True

    @property
    def ref_idx(self):
        """Reference row: clip frame t, or the stand-up from frame t once aborted (abort_s steps ago)."""
        return self.t if self.abort_s is None else self.T + self.t * (self.S + 1) + min(self.abort_s, self.S)

    def ref(self, r, t):
        feed = {"obs": np.zeros((1, self.obs_size), np.float32),
                "ref_idx": np.array([[r]], np.float32), "time_step": np.array([[t]], np.float32)}
        return {k: v[0].astype(np.float64) for k, v in zip(self.out_names, self.sess.run(None, feed))}

    def fk(self, q):
        self.d.qpos[:7] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        self.d.qpos[7:7 + len(q)] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos.copy(), self.d.xquat.copy()

    def measure(self, pelvis, box, quat_ref, keep=False):
        """The box in the pelvis link frame from two mocap poses ((pos, wxyz) or None); of the box's symmetric frames, the one closest to quat_ref (keep: fixed for the run at its first measurement)."""
        if pelvis is None or box is None:
            return None
        pp, pq = frame_mul(np.asarray(pelvis[0], float), np.asarray(pelvis[1], float), *self.pelvis_offset)
        bp, bq = frame_mul(np.asarray(box[0], float), np.asarray(box[1], float), *self.box_offset)
        p, q = frame_sub(pp, pq, bp, bq)
        flip = BOX_FLIPS[np.argmax(np.abs(qmul(q, BOX_FLIPS) @ quat_ref))] if self.box_flip is None else self.box_flip
        if keep:
            self.box_flip = flip
        return p, qmul(q, flip)

    def _plan(self, q, tq_w, ref, pelvis_mocap=None):
        """FK and the plan's box (reference ref) re-anchored on the robot like mjlab: the gate and drop target."""
        P, Q = self.fk(q)
        tp, tq = P[self.b_torso], Q[self.b_torso]
        dyaw = yaw_quat(qmul(tq_w, qconj(ref["body_quat_w"][self.i_torso])))
        bp = ref["body_pos_w"]
        # mjlab puts the target at the plan's torso height: the robot's torso height from the mocap pelvis + FK
        if pelvis_mocap is not None:
            pp, pq = frame_mul(np.asarray(pelvis_mocap[0], float), np.asarray(pelvis_mocap[1], float), *self.pelvis_offset)
            dz = bp[self.i_torso, 2] - (pp + qapply(pq, tp))[2]
        else:  # pelvis not tracked: the torso height above the lower ankle, as the plan's
            up = qapply(qmul(tq_w, qconj(tq)), np.concatenate([tp[None], P[self.b_feet]]))[:, 2]
            dz = (bp[self.i_torso, 2] - bp[self.i_feet, 2].min()) - (up[0] - up[1:].min())
        d_w = qapply(dyaw, ref["box_pos_w"] - bp[self.i_torso]) + np.array([0.0, 0.0, dz])
        rp, rq = frame_mul(tp, tq, qapply(qconj(tq_w), d_w), qmul(qconj(tq_w), qmul(dyaw, ref["box_quat_w"])))
        return P, Q, tq, dyaw, rp, rq

    def calib(self, q, torso_quat, pelvis_mocap, box_mocap):
        """Mocap sanity at the stand: (robot torso height above the floor by mocap - by ankle FK [m], box centre height by mocap - the plan's [m]); None without mocap."""
        P, Q = self.fk(np.asarray(q, float))
        if pelvis_mocap is None or box_mocap is None:
            return None
        pp, pq = frame_mul(np.asarray(pelvis_mocap[0], float), np.asarray(pelvis_mocap[1], float), *self.pelvis_offset)
        bp, _ = frame_mul(np.asarray(box_mocap[0], float), np.asarray(box_mocap[1], float), *self.box_offset)
        up = qapply(qmul(np.asarray(torso_quat, float), qconj(Q[self.b_torso])), np.concatenate([P[self.b_torso][None], P[self.b_feet]]))[:, 2]
        r = self.ref0["body_pos_w"]
        torso_fk = up[0] - up[1:].min() + r[self.i_feet, 2].min()  # the plan's ankle height above its floor
        return (pp + qapply(pq, P[self.b_torso]))[2] - torso_fk, bp[2] - self.ref0["box_pos_w"][2]

    def gate(self, q, torso_quat, pelvis_mocap, box_mocap):
        """Start gate: (pos error [m], rot error [rad], ok) of the measured box against the plan's resting box; None without a measurement."""
        _, _, _, _, rp, rq = self._plan(np.asarray(q, float), np.asarray(torso_quat, float), self.ref0, pelvis_mocap)
        meas = self.measure(pelvis_mocap, box_mocap, rq)
        if meas is None:
            return None
        gp, ga = np.linalg.norm(meas[0] - rp), angle(qmul(meas[1], qconj(rq)))
        return gp, ga, bool(gp <= self.gate_pos and ga <= self.gate_rot)

    def step(self, q, dq, torso_quat, pelvis_gyro, pelvis_mocap, box_mocap):
        """One 50 Hz policy step (advances the clip, holds its last frame, or runs the stand-up); returns joint targets."""
        q, dq, tq_w = np.asarray(q, float), np.asarray(dq, float), np.asarray(torso_quat, float)
        if self.abort_cause == "box dropped":  # untrained: a dropped box seen during the stand-up; shown as lost (trained)
            box_mocap = None
        if self.abort_s is not None:
            self.abort_s += 1
        elif self.t < self.T - 1:
            self.t += 1
        if self.release_req and self.abort_s is None and self.t == self.T - 1:
            self.abort_s, self.released = 0, True
        self.release_req = False
        t = self.t
        ref = self.ref(self.ref_idx, t) if self.stand_from is None else self._stand_ref(self.abort_s)
        P, Q, tq, dyaw, rp, rq = self._plan(q, tq_w, ref, pelvis_mocap)
        if self.init_quat is None:  # the plan's frame-0 heading onto the robot's
            self.init_quat = yaw_quat(qmul(tq_w, qconj(self.ref0["body_quat_w"][self.i_torso])))

        meas = self.measure(pelvis_mocap, box_mocap, rq, keep=True)
        if self.est.fresh:
            self.est.reset(rp, rq)
        ep, eq, lost = self.est.step(*(meas or (None, None)), meas is not None,
                                     P[self.b_feet], Q[self.b_feet], P[self.b_wrists[0]], Q[self.b_wrists[0]],
                                     carried=ref["box_rest"] < 0.5)

        # mjlab's aborts, from this frame with this step on the stand-up row: start gate, dropout, box off the plates
        if self.abort_enabled and self.abort_s is None and self.stand_from is None:
            dp, da = np.linalg.norm(ep - rp), angle(qmul(eq, qconj(rq)))
            causes = [("start gate", self.first and not (meas is not None and dp <= self.gate_pos and da <= self.gate_rot)),
                      ("box lost", lost > self.hold_time_s + 1e-6),
                      ("box dropped", self.drop_abort_pos is not None and ref["box_rest"] < 0.5 and dp > self.drop_abort_pos)]
            self.abort_cause = next((c for c, hit in causes if hit), None)
            if self.abort_cause is not None:
                self.abort_s = 0
                ref = self.ref(self.ref_idx, t)
        self.first = False

        r = self.ref_idx
        plan_p, plan_q = frame_sub(ref["body_pos_w"][self.i_pelvis], ref["body_quat_w"][self.i_pelvis],
                                   ref["box_pos_w"], ref["box_quat_w"])
        q_pt = ref["body_quat_w"][self.i_torso]
        plates = P[self.b_wrists] + qapply(Q[self.b_wrists], self.plate_pos)
        obs = np.concatenate([
            ref["joint_pos"], ref["joint_vel"],
            rot6(qmul(qconj(tq_w), qmul(self.init_quat, q_pt))),
            pelvis_gyro,
            q - self.default_joint_pos, dq, self.action,
            pose9(ep, eq),
            qapply(qconj(eq)[None], plates - ep[None]).reshape(6),
            pose9(plan_p, plan_q),
            qapply(qconj(qmul(tq_w, qconj(tq))), qapply(dyaw, ref["box_lin_vel_w"])),
            [t / (self.T - 1), float(meas is not None), float(self.abort_s is not None)],
        ]).astype(np.float32)
        assert obs.shape == (self.obs_size,)
        feed = {"obs": obs[None], "ref_idx": np.array([[r]], np.float32), "time_step": np.array([[t]], np.float32)}
        self.action = self.sess.run(["actions"], feed)[0][0].astype(np.float64)
        self.last = dict(obs=obs, ref_idx=r, valid=meas is not None, lost_s=lost, est_pos=ep, est_quat=eq, plan_pos=rp, plan_quat=rq)
        return self.action * self.action_scale + self.default_joint_pos
