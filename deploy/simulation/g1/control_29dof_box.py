"""Sim control node for the G1 box lift: the hardware node on simulation time, with mocap from simulation_box.py."""

# standard imports
import argparse

# ROS2 imports
import rclpy

# directory imports
import sys
import os
ROOT_DIR = os.getenv("DEPLOY_ROOT_DIR")
sys.path.append(ROOT_DIR)

# custom imports
from deploy.hardware.g1.control_29dof_box import BoxControlNode


class SimBoxControlNode(BoxControlNode):

    def __init__(self, config_name: str):
        super().__init__(config_name, time_topic='deploy_robot/simulation_time', mocap_topic=True)
        self.timed_state, self.state_start = None, 0.0

    # the time since the last FSM transition, as hardware.py publishes it
    def time_callback(self, msg):
        if self.fsm_state != self.timed_state:
            self.timed_state, self.state_start = self.fsm_state, msg.data
        self.tick(msg.data - self.state_start)


def main(args=None):
    rclpy.init()
    parser = argparse.ArgumentParser(description='Sim control node for the G1 box lift policy.')
    parser.add_argument('--config', type=str, required=True, help='Config yaml. Example: "g1_29dof_box".')
    args = parser.parse_args()
    node = SimBoxControlNode(args.config)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
