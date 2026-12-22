"""Simulation node for the G1 box lift: simulation.py plus a gantry band, mocap poses of the pelvis and the box, and the box taken away after the release."""

# directory imports
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# other imports
import numpy as np
from std_msgs.msg import Float32MultiArray

import simulation

TAKE_S = 0.2   # [sec] after the release, as the operator takes the box


class BoxSimulationNode(simulation.SimulationNode):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        m = self.mj_model
        self.pelvis_id, self.box_id = m.body("pelvis").id, m.body("box").id
        self.box_qadr = m.jnt_qposadr[m.body_jntadr[self.box_id]]
        self.take_at, self.taken = np.inf, False
        self.band_anchor = self.mj_data.qpos[:3].copy()  # the pelvis spawn point
        self.band_until = np.inf
        # hold home on the gantry until the control node commands
        self.qpos_des, self.Kp, self.Kd = self.home_joints.copy(), np.array(self.config["Kp"]), np.array(self.config["Kd"])
        self.command_received = True
        self.mocap_pub = self.create_publisher(Float32MultiArray, 'deploy_robot/mocap', 10)
        self.create_subscription(Float32MultiArray, 'deploy_robot/box_state', self.box_state_callback, 10)

    # gantry: a spring-damper holding the pelvis at its spawn point and upright until sim_band_s after 'control' starts
    def compute_torque(self):
        d, i = self.mj_data, self.pelvis_id
        on = d.time < self.band_until
        d.xfrc_applied[i, :3] = 2000.0 * (self.band_anchor - d.xpos[i]) - 200.0 * d.cvel[i, 3:] if on else 0.0
        d.xfrc_applied[i, 3:] = 1000.0 * np.cross(d.xmat[i].reshape(3, 3)[:, 2], (0.0, 0.0, 1.0)) - 50.0 * d.cvel[i, :3] if on else 0.0
        return super().compute_torque()

    # the first message: 'control' started; msg.data[4]: released at the hold
    def box_state_callback(self, msg):
        if np.isinf(self.band_until):
            self.band_until = self.mj_data.time + self.config["sim_band_s"]
        if msg.data[4] > 0.5 and np.isinf(self.take_at):
            self.take_at = self.mj_data.time + TAKE_S

    # mocap [pelvis tracked, pos (3), quat wxyz (4), box tracked, pos (3), quat (4)] with the joint state, before the time
    def publish_joint_state(self):
        super().publish_joint_state()
        d = self.mj_data
        if d.time >= self.take_at and not self.taken:
            d.qpos[self.box_qadr:self.box_qadr + 2] = d.qpos[:2] + (2.5, 0.0)
            self.taken = True
        msg = Float32MultiArray()
        msg.data = [float(v) for i in (self.pelvis_id, self.box_id) for v in (1.0, *d.xpos[i], *d.xquat[i])]
        self.mocap_pub.publish(msg)


if __name__ == "__main__":
    simulation.SimulationNode = BoxSimulationNode  # simulation.main builds this node
    simulation.main()
