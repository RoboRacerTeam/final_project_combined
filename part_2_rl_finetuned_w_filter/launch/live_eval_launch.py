"""LIVE (real-time, ROS) evaluation of ONE arm in ONE condition, with optional RViz.
  ros2 launch robustness_eval_racer live_eval_launch.py condition:=monza_mu0.5 arm:=ftfilter_filterON
  (direction:=cw is the default for every map; use direction:=ccw or condition:=bodek_ccw to reverse)
Nodes: eval_bridge (copy of gym_bridge + mu + collision topics + /robustness_eval/reset), robustness_policy (copy of ppo_racer_node),
optional gap-follow opponent, robustness_episode_manager (resets / scores / writes CSV; the launch ends when it is done).
The numbers for the report come from the headless runner (run_eval); this is the same thing in the real ROS pipeline."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = [('condition', 'monza_cw'), ('direction', 'cw'), ('arm', 'ftfilter_filterON'), ('n_starts', '10'), ('episode_s', '60.0'),
        ('opponent', 'false'), ('opp_speed', '3.0'), ('opp_gap', '8.0'), ('max_speed', '6.0'), ('ckpt_dir', ''),
        ('rviz', 'false'), ('out_dir', os.path.join(os.path.expanduser('~'), 'robustness_eval_results', 'live'))]


def _setup(context):
    from robustness_eval_racer import tracks, checkpoints, core
    from ament_index_python.packages import get_package_share_directory
    a = {n: LaunchConfiguration(n).perform(context) for n, _ in ARGS}
    share = get_package_share_directory('robustness_eval_racer')
    base_cond, direction, label = tracks.resolve_condition(a['condition'], a['direction'])
    cond = tracks.CONDITIONS[base_cond]
    base, ext, cl_path, _ = tracks.map_files(cond['map'], direction)
    kind, use_filter = checkpoints.ARMS[a['arm']]
    found = checkpoints.find(a['ckpt_dir'] or os.path.join(share, 'checkpoints'))
    if kind not in found:
        raise RuntimeError(f'checkpoint for {kind} not found in {a["ckpt_dir"] or os.path.join(share, "checkpoints")}')
    opp = a['opponent'].lower() in ('1', 'true', 'yes')
    cl = core.Centerline(cl_path); e = cl.pose_at(0.0); o = cl.pose_at(float(a['opp_gap']))
    bridge = Node(package='robustness_eval_racer', executable='eval_bridge', name='bridge', output='screen',
                  parameters=[{'map_path': base, 'map_img_ext': ext, 'num_agent': 2 if opp else 1, 'mu': float(cond['mu']),
                               'sx': float(e[0]), 'sy': float(e[1]), 'stheta': float(e[2]),
                               'sx1': float(o[0]), 'sy1': float(o[1]), 'stheta1': float(o[2]), 'kb_teleop': False}])
    pol_args = ['--ros-args', '-p', 'sim:=true', '-p', 'pt_path:=' + found[kind], '-p', 'use_filter:=' + str(use_filter).lower(),
                '-p', 'max_speed:=' + str(float(a['max_speed'])), '-p', 'centerline_csv:=' + cl_path,
                '-p', 'use_opp_odom:=' + str(opp).lower()]
    policy = Node(package='robustness_eval_racer', executable='policy_node', name='robustness_policy', output='screen', arguments=pol_args)
    mgr = Node(package='robustness_eval_racer', executable='episode_manager', name='robustness_episode_manager', output='screen',
               parameters=[{'condition': label, 'direction': direction, 'arm': a['arm'], 'map': cond['map'], 'mu': float(cond['mu']),
                            'n_starts': int(a['n_starts']), 'episode_s': float(a['episode_s']), 'opponent': opp,
                            'opp_gap': float(a['opp_gap']), 'out_dir': a['out_dir']}])
    acts = [bridge, policy, mgr, RegisterEventHandler(OnProcessExit(target_action=mgr, on_exit=[Shutdown(reason='episodes done')]))]
    if opp:
        acts.append(Node(package='robustness_eval_racer', executable='gap_follow_node', name='opp_gap_follow', output='log',
                         arguments=['--ros-args', '-p', 'max_speed:=' + str(float(a['opp_speed']))]))
    if a['rviz'].lower() in ('1', 'true', 'yes'):
        acts += _rviz_nodes(base, opp)
    return acts


def _rviz_nodes(map_base, opp):
    """RViz + map_server + robot models, reusing f1tenth_gym_ros's rviz config and xacros (read only)."""
    from ament_index_python.packages import get_package_share_directory
    from launch.substitutions import Command
    gr = get_package_share_directory('f1tenth_gym_ros')
    nodes = [
        Node(package='rviz2', executable='rviz2', name='rviz', arguments=['-d', os.path.join(gr, 'launch', 'gym_bridge.rviz')]),
        Node(package='nav2_map_server', executable='map_server',
             parameters=[{'yaml_filename': map_base + '.yaml'}, {'topic': 'map'}, {'frame_id': 'map'}, {'use_sim_time': True}]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_localization',
             parameters=[{'use_sim_time': True}, {'autostart': True}, {'node_names': ['map_server']}]),
        Node(package='robot_state_publisher', executable='robot_state_publisher', name='ego_robot_state_publisher',
             parameters=[{'robot_description': Command(['xacro ', os.path.join(gr, 'launch', 'ego_racecar.xacro')])}],
             remappings=[('/robot_description', 'ego_robot_description')]),
    ]
    if opp:
        nodes.append(Node(package='robot_state_publisher', executable='robot_state_publisher', name='opp_robot_state_publisher',
                          parameters=[{'robot_description': Command(['xacro ', os.path.join(gr, 'launch', 'opp_racecar.xacro')])}],
                          remappings=[('/robot_description', 'opp_robot_description')]))
    return nodes


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(n, default_value=d) for n, d in ARGS] + [OpaqueFunction(function=_setup)])
