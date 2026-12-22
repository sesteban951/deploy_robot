#!/usr/bin/env bash
# box lift in sim; start the log last (it only records topics that already have a publisher)
COMMANDS=(
  "python deploy/joystick/joystick_ros.py "
  "python deploy/logger/log.py --mode sim "
  "python deploy/simulation/g1/control_29dof_box.py --config g1_29dof_box "
  "python deploy/simulation/g1/simulation_box.py --config g1_29dof_box "
)

source "$(dirname "${BASH_SOURCE[0]}")/launch.sh"
