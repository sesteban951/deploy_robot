#!/usr/bin/env bash
# box lift on the robot without the box; --mocap logs the real poses, remove it to run without Motive
COMMANDS=(
  "python deploy/joystick/joystick_ros.py "
  "python deploy/logger/log.py --mode hw "
  "python deploy/hardware/g1/control_29dof_box_dry.py --config g1_29dof_box --mocap "
  "python deploy/hardware/g1/hardware.py --config g1_29dof_box --network enp86s0 "
)

source "$(dirname "${BASH_SOURCE[0]}")/launch.sh"
