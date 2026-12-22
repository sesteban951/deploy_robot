"""Dry run of the G1 box lift with no box or stool: the same node and policy, fed a virtual box that follows the plan perfectly; --mocap only logs the real poses."""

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
from utils.box_lift import BoxLift


class VirtualBoxLift(BoxLift):
    """The measured box is always the plan's box on this robot, so the start gate passes and no box abort can fire."""

    def _plan(self, *args, **kwargs):
        out = super()._plan(*args, **kwargs)
        self.virtual_box = out[-2:]
        return out

    def measure(self, *args, **kwargs):
        return self.virtual_box


class DryBoxControlNode(BoxControlNode):

    core_class = VirtualBoxLift

    def __init__(self, config_name: str, log_mocap: bool = False):
        super().__init__(config_name, mocap_topic=not log_mocap)  # mocap_topic: no Motive connection
        print("DRY RUN: virtual box. Keep the real box and stool away; no box abort can fire, LB+RB (damp) is the stop.")

    # publishes the real poses for the log when Motive is connected; the policy never gets them
    def get_mocap(self):
        super().get_mocap()
        return None, None


def main(args=None):
    rclpy.init()
    parser = argparse.ArgumentParser(description='Dry run of the G1 box lift policy with a virtual box.')
    parser.add_argument('--config', type=str, required=True, help='Config yaml. Example: "g1_29dof_box".')
    parser.add_argument('--mocap', action='store_true', help='Connect to Motive and log the pelvis and box poses (the policy ignores them).')
    args = parser.parse_args()
    node = DryBoxControlNode(args.config, args.mocap)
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
