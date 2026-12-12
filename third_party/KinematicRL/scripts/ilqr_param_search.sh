#!/bin/bash
WS_ROOT=$(dirname $(dirname $(realpath $0)))

ENV_CONFIG=$WS_ROOT/configs/sim_realworld.yaml
POLICY_CONFIG=$WS_ROOT/configs/policy.yaml
ROBOT_ILQR_CONFIG=$WS_ROOT/configs/robot_ilqr_realworld.yaml
LOG_FILE=$WS_ROOT/ilqr_weight_search.log

python $WS_ROOT/ilqr_param_search.py --env_config $ENV_CONFIG \
    --policy_config $POLICY_CONFIG \
    --robot_ilqr_config $ROBOT_ILQR_CONFIG \
    --log_file $LOG_FILE \
    --order 2
