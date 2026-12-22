"""Control node for the G1 box lift (mjlab G1-Tracking-S2Box-DR): 'control' stands from home (the clip's first frame), 'track' stands until X lifts, Y releases at the hold."""

# standard imports
import argparse
import time

# other imports
import numpy as np
import yaml

# ROS2 imports
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float64, Float32MultiArray, String

# directory imports
import sys
import os
ROOT_DIR = os.getenv("DEPLOY_ROOT_DIR")
sys.path.append(ROOT_DIR)

# custom imports
from utils.box_lift import BoxLift
from utils.experiment_utils import publish_experiment_info


TRIGGER_OFFSET = 0.005  # [sec] half a hardware.py tick, so tick jitter can't move a policy step
JOY_Y, JOY_X = 8, 10    # deploy_robot/joystick: [connected, LS_Y, LS_X, RS_X, RS_Y, RB, U_DPAD, D_DPAD, Y, RT, X]
PRINT_DT = 1.0          # [sec] status line period


############################################################################
# CONTROLLER NODE
############################################################################

class BoxControlNode(Node):
    """'control' and 'track' both stand; in 'track' X runs the clip and holds its last frame, Y stands up again; track -> control is locked from X until Y and the stand-up."""

    core_class = BoxLift  # control_29dof_box_dry.py swaps in a virtual box

    def __init__(self, config_name: str, time_topic: str = 'deploy_robot/fsm_time', mocap_topic: bool = False):

        super().__init__('control_node')

        # config and policy
        name = config_name if config_name.endswith(".yaml") else config_name + ".yaml"
        with open(ROOT_DIR + "/deploy/configs/g1/" + name, 'r') as f:
            self.config = yaml.safe_load(f)
        c = self.config
        self.ctrl_dt = float(c["control_dt"])
        self.core = self.core_class(ROOT_DIR + "/policy/g1/" + c["policy_path"], ROOT_DIR + "/models/" + c["fk_xml_path"],
                                    c.get("mocap_pelvis_offset"), c.get("mocap_box_offset"), self.ctrl_dt)
        self.Kp = np.array(c["Kp"], dtype=np.float32)
        self.Kd = np.array(c["Kd"], dtype=np.float32)
        assert np.allclose(self.Kp, self.core.kp, atol=2e-3) and np.allclose(self.Kd, self.core.kd, atol=2e-3), \
            f"yaml Kp/Kd differ from the gains the policy trained with: {self.core.kp} / {self.core.kd}"
        assert np.allclose(c["home_joint_pos"], self.core.stand_joint_pos, atol=1e-3), \
            f"yaml home_joint_pos must be the clip's first frame (the policy starts there): {np.round(self.core.stand_joint_pos, 4).tolist()}"
        print(f"Loaded box policy [{c['policy_path']}]: {self.core.T} frames, stand-up {self.core.S} steps, "
              f"gate {100 * self.core.gate_pos:.0f} cm / {np.degrees(self.core.gate_rot):.0f} deg.")

        # mocap: the Motive client on hardware, the simulation's topic in sim
        self.mocap_timeout = float(c["mocap_timeout"])
        self.mocap = None
        self.mocap_msg, self.mocap_wall = None, -np.inf
        if mocap_topic:
            self.create_subscription(Float32MultiArray, 'deploy_robot/mocap', self.mocap_callback, 1)
        else:
            from deploy.mocap.mocap import MocapClient
            self.mocap = MocapClient(c["mocap_server"], [c["mocap_pelvis_body"], c["mocap_box_body"]])
            print(f"Mocap: pelvis [{c['mocap_pelvis_body']}], box [{c['mocap_box_body']}] from Motive [{c['mocap_server']}].")

        # publishers
        self.experiment_info_pub = publish_experiment_info(self, config_name, c, self.core)
        self.command_pub = self.create_publisher(Float32MultiArray, 'deploy_robot/command', 10)
        self.box_state_pub = self.create_publisher(Float32MultiArray, 'deploy_robot/box_state', 10)
        self.mocap_pub = None if mocap_topic else self.create_publisher(Float32MultiArray, 'deploy_robot/mocap', 10)
        self.lock_pub = self.create_publisher(Bool, 'deploy_robot/fsm_lock', 10)

        # subscribers (the time topic last, so this tick's sensors are taken first)
        self.create_subscription(String, 'deploy_robot/fsm', self.fsm_callback, 10)
        self.create_subscription(Float32MultiArray, 'deploy_robot/joystick', self.joystick_callback, 10)
        self.create_subscription(Float32MultiArray, 'deploy_robot/pelvis_imu_state', self.pelvis_imu_callback, 1)
        self.create_subscription(Float32MultiArray, 'deploy_robot/torso_imu_state', self.torso_imu_callback, 1)
        self.create_subscription(Float32MultiArray, 'deploy_robot/joint_state', self.joint_sensor_callback, 1)
        self.create_subscription(Float64, time_topic, self.time_callback, 1)

        # sensor state
        n = len(self.core.joint_names)
        self.q, self.dq = self.core.stand_joint_pos.copy(), np.zeros(n)
        self.torso_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.pelvis_gyro = np.zeros(3)
        self.y_pressed = self.x_pressed = False

        # FSM and run state
        self.fsm_state, self.fsm_time = "init", 0.0
        self.last_step = None
        self.prev_state = None
        self.pickup_req = False  # X in 'track', handled at the next step
        self.locked = False      # from X: the joystick FSM can't go track -> control
        self.y_ack = False       # Y since X: the lock opens once standing
        self.gate = None
        self.next_print = 0.0

        print("Box control node initialized. A: home (the clip's first frame), LMB: control (the policy stands), RMB: track (stand), X: pick up, Y: release at the hold.")


    #################################################################
    # CALLBACKS
    #################################################################

    def fsm_callback(self, msg):
        self.fsm_state = msg.data

    # steps the controller once per control_dt slot of the FSM time
    def time_callback(self, msg):
        self.tick(msg.data)

    def tick(self, fsm_time):
        prev_time = self.fsm_time
        self.fsm_time = fsm_time
        step = int((self.fsm_time + TRIGGER_OFFSET) // self.ctrl_dt)
        if self.last_step is None or step != self.last_step or self.fsm_time < prev_time:
            self.last_step = step
            self.control_callback()

    def joystick_callback(self, msg):
        on = lambda i: len(msg.data) > i and msg.data[0] > 0.5 and msg.data[i] > 0.5  # noqa: E731
        y, x = on(JOY_Y), on(JOY_X)
        if y and not self.y_pressed:
            self.request_release()
        if x and not self.x_pressed:
            self.request_pickup()
        self.y_pressed, self.x_pressed = y, x

    # the policy stands: the stand-up blend (from home, a release or an abort) is done
    @property
    def ready(self):
        return self.core.abort_s is not None and self.core.abort_s >= self.core.S

    def request_pickup(self):
        if self.fsm_state == "track":
            self.pickup_req = True

    def request_release(self):
        k = self.core
        if not self.locked:
            return
        if k.abort_s is None and k.t < k.T - 1:
            print(f"Release ignored: the clip is at frame {k.t}/{k.T - 1}, release works at the hold.")
            return
        if k.abort_s is None:
            k.release()
        self.y_ack = True

    def publish_lock(self):
        msg = Bool()
        msg.data = bool(self.locked)
        self.lock_pub.publish(msg)

    def mocap_callback(self, msg):
        self.mocap_msg, self.mocap_wall = np.array(msg.data, dtype=np.float64), time.monotonic()

    def pelvis_imu_callback(self, msg):
        self.pelvis_gyro = np.array(msg.data[7:10], dtype=np.float64)

    def torso_imu_callback(self, msg):
        self.torso_quat = np.array(msg.data[3:7], dtype=np.float64)

    def joint_sensor_callback(self, msg):
        n = len(self.core.joint_names)
        self.q = np.array(msg.data[:n], dtype=np.float64)
        self.dq = np.array(msg.data[n:2 * n], dtype=np.float64)


    #################################################################
    # MOCAP
    #################################################################

    # (pelvis, box) mocap poses ((pos, wxyz) or None each), None when stale or untracked
    def get_mocap(self):
        if self.mocap is None:
            m = self.mocap_msg
            if m is None or time.monotonic() - self.mocap_wall > self.mocap_timeout:
                return None, None
            return ((m[1:4], m[4:8]) if m[0] > 0.5 else None), ((m[9:12], m[12:16]) if m[8] > 0.5 else None)
        c = self.config
        poses = [self.mocap.get_pose(self.mocap_timeout, name) for name in (c["mocap_pelvis_body"], c["mocap_box_body"])]
        out = [None if p is None else (np.array(p[0]), np.array(p[1])) for p in poses]
        if self.mocap_pub is not None:
            msg = Float32MultiArray()
            msg.data = [float(v) for o in out for v in ([0.0] * 8 if o is None else [1.0, *o[0], *o[1]])]
            self.mocap_pub.publish(msg)
        return out[0], out[1]


    #################################################################
    # CONTROL
    #################################################################

    def publish_command(self, qpos_des):
        n = len(qpos_des)
        cmd_msg = Float32MultiArray()
        cmd_msg.data = np.concatenate([qpos_des, np.zeros(n), self.Kp, self.Kd, np.zeros(n)]).astype(np.float32).tolist()
        self.command_pub.publish(cmd_msg)

    # [lifting, t, ref_idx, aborted, released, valid, lost_s, gate_pos, gate_rot, est pos (3), est quat (4)]
    def publish_box_state(self):
        k, last = self.core, self.core.last
        g = self.gate if self.gate is not None else (np.nan, np.nan, False)
        est = list(last.get("est_pos", [np.nan] * 3)) + list(last.get("est_quat", [np.nan] * 4))
        msg = Float32MultiArray()
        msg.data = [float(v) for v in [k.stand_from is None and not self.ready, k.t, k.ref_idx, k.abort_s is not None, k.released, last.get("valid", 0.0),
                                       last.get("lost_s", 0.0), g[0], g[1], *est]]
        self.box_state_pub.publish(msg)

    def status(self, line):
        if self.fsm_time >= self.next_print or self.fsm_time < self.next_print - PRINT_DT:
            self.next_print = self.fsm_time + PRINT_DT
            print(line)

    def gate_text(self):
        if self.gate is None:
            return "gate: no pelvis or box measurement"
        return f"gate: box {100 * self.gate[0]:.1f} cm / {np.degrees(self.gate[1]):.1f} deg off the plan -> {'OK' if self.gate[2] else 'MOVE THE BOX'}"

    def control_callback(self):
        k = self.core
        pelvis, box = self.get_mocap()
        prev, self.prev_state = self.prev_state, self.fsm_state

        # idle states (init/damp/home): this node sends nothing
        if self.fsm_state not in ("control", "track"):
            self.locked = False
            self.publish_lock()
            return

        # stand from home, or when LMB returns from 'track'
        if prev not in ("control", "track") or (prev == "track" and self.fsm_state == "control"):
            k.stand(self.q, self.torso_quat)
            self.pickup_req = self.locked = False
            print("The policy stands. Slack the gantry.")

        # X: the start gate, then the clip
        if self.pickup_req:
            self.pickup_req = False
            self.gate = k.gate(self.q, self.torso_quat, pelvis, box)
            if not self.ready:
                print("Pickup ignored: X works once the policy stands.")
            elif self.gate is None or not self.gate[2]:
                print(f"Pickup refused, {self.gate_text()}.")
            else:
                k.start()
                self.locked, self.y_ack = True, False
                print(f"Pickup: lifting ({self.gate_text()}). LMB is locked until Y.")

        # one policy step per slot
        self.publish_command(k.step(self.q, self.dq, self.torso_quat, self.pelvis_gyro, pelvis, box))
        if k.stand_from is None and k.abort_s == 0:
            print("Released at the hold: standing up, take the box." if k.released
                  else f"ABORT ({k.abort_cause}) at frame {k.t}: standing up. Y unlocks LMB.")
        if self.locked and self.y_ack and self.ready:
            self.locked = False
            print("Standing again, LMB unlocked.")
        self.publish_lock()
        self.publish_box_state()

        # status: the lift's phase, or the start gate and the mocap calibration while standing
        if k.abort_s is None:
            phase = "HOLD (Y releases)" if k.t == k.T - 1 else f"frame {k.t}/{k.T - 1}"
            self.status(f"[{self.fsm_state}] {phase}, box {'measured' if k.last['valid'] else 'LOST'}")
            return
        self.gate = k.gate(self.q, self.torso_quat, pelvis, box)
        cal = k.calib(self.q, self.torso_quat, pelvis, box)
        cal = "" if cal is None else f", mocap check: torso height {100 * cal[0]:+.1f} cm vs FK, box height {100 * cal[1]:+.1f} cm vs plan"
        self.status(f"[{self.fsm_state}] standing{' (LMB locked: Y unlocks)' if self.locked else ''}, {self.gate_text()}{cal}")


############################################################################
# MAIN FUNCTION
############################################################################

def main(args=None):

    rclpy.init()
    parser = argparse.ArgumentParser(description='Control node for the G1 box lift policy.')
    parser.add_argument('--config', type=str, required=True, help='Config yaml. Example: "g1_29dof_box".')
    args = parser.parse_args()
    ctrl_node = BoxControlNode(args.config)
    try:
        rclpy.spin(ctrl_node)
    except KeyboardInterrupt:
        pass
    finally:
        ctrl_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
