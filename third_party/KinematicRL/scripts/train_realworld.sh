#!/bin/bash
WS_ROOT=$(dirname $(dirname $(realpath $0)))

LOGS_DIR=$WS_ROOT/logs/kinematicrl_realworld_lr_1
ENV_CONFIG=$WS_ROOT/configs/sim_realworld.yaml
TRAIN_CONFIG=$WS_ROOT/configs/train_realworld.yaml
POLICY_CONFIG=$WS_ROOT/configs/policy.yaml
ROBOT_ILQR_CONFIG=$WS_ROOT/configs/robot_ilqr_realworld.yaml

python $WS_ROOT/train.py --logs_dir $LOGS_DIR --env_config $ENV_CONFIG \
    --train_config $TRAIN_CONFIG --policy_config $POLICY_CONFIG \
    --robot_ilqr_config $ROBOT_ILQR_CONFIG
