set -e
source /opt/ros/foxy/setup.bash
export ROS_DOMAIN_ID=132 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://localhost:15432
export GAZEBO_MODEL_DATABASE_URI='' GAZEBO_MODEL_PATH=/home/abc/.gazebo/models:/opt/ros/foxy/share/turtlebot3_gazebo/models
export GAZEBO_PLUGIN_PATH=/home/abc/box_ws/install/actor_box_sync/lib:/opt/ros/foxy/lib:/usr/lib/x86_64-linux-gnu/gazebo-11/plugins
export HOME="$PWD/runtime" ROS_LOG_DIR="$PWD/runtime/log" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HOME"
exec /usr/bin/python3 probe.py
