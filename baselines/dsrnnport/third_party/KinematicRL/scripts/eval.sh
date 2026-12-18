#!/bin/bash
WS_ROOT=$(dirname $(dirname $(realpath $0)))

LOG_DIR=$WS_ROOT/logs/kinematicrl_fast_robot_fixed_goal

python $WS_ROOT/eval.py --log_dir $LOG_DIR --render