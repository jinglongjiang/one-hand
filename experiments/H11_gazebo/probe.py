import json, os, signal, subprocess, time
from pathlib import Path
import rclpy
from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from rclpy.qos import qos_profile_sensor_data

world='/home/abc/gazebo/worlds/multi_actor_circle_cross.world'
rclpy.init()
node=rclpy.create_node('yi32_probe')
assert not node.get_publishers_info_by_topic('/model_states')
samples=[]; clocks=[]; odom=[]
def states(m):
    samples.append({name:[p.position.x,p.position.y] for name,p in zip(m.name,m.pose)})
node.create_subscription(ModelStates,'/model_states',states,qos_profile_sensor_data)
node.create_subscription(Odometry,'/odom',lambda m:odom.append(m.pose.pose.position.x),qos_profile_sensor_data)
node.create_subscription(Clock,'/clock',lambda m:clocks.append(m.clock.sec+m.clock.nanosec*1e-9),qos_profile_sensor_data)
proc=subprocess.Popen(['gzserver','--verbose',world,'-s','libgazebo_ros_init.so','-s','libgazebo_ros_factory.so'])
try:
    t=time.monotonic()
    while proc.poll() is None and time.monotonic()-t<35:
        rclpy.spin_once(node,timeout_sec=.2)
        if samples and odom and clocks and clocks[-1]-clocks[0]>=2: break
    names=sorted(k for k in samples[-1] if k.startswith('walker_')) if samples else []
    moved=[k for k in names if samples[0].get(k)!=samples[-1][k]]
    services=sorted(k for k,_ in node.get_service_names_and_types() if 'state' in k or 'reset' in k)
    result=dict(frames=len(samples),odom=len(odom),clock=clocks[-1:] or None,actors=names,moved=moved,services=services,
                cmd_vel=node.count_subscribers('/cmd_vel'),exit=proc.poll())
    Path('probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)
    assert len(names)==len(moved)==5 and odom and clocks and result['cmd_vel']
finally:
    if proc.poll() is None: proc.send_signal(signal.SIGINT)
    proc.wait()
    node.destroy_node()
    rclpy.shutdown()
